"""
Ground bake: MSFS blended ground layers -> draped photo tiles, per DSF tile.

MSFS ground-layer models (one big flat mesh per layer, e.g. Jetbeam KPHX
'GP_LAYER<n>') fade every concrete tile, asphalt patch, tyre mark and grime
overlay into the layers below with PER-VERTEX colour and alpha (COLOR_0,
float16 in a ushort accessor; KPHX: alpha 0.37..1, tint 0.02..1.6). OBJ8
has no vertex colours, so the converted overlays draw at full strength:
hard, repeating tiles that bury the paint. This module rasterises those
layers top-down in MSFS order with colour = texture x vertex colour and
alpha = texture alpha x vertex alpha into square textures laid on a grid
aligned with each DSF tile, and returns them as DSF draped polygons
(explicit per-vertex UVs) -- so nothing ever crosses a tile edge.

Paint (markings, lines, signs: see PAINT_RE) stays vector: vertex colour on
paint is only a slight fade, and vector keeps it sharp. Those draped OBJs are
cut per DSF tile too (split_cross_tile): X-Plane drapes an object only onto
the tile its DSF covers, so a ground layer anchored in one tile used to lose
everything past the tile edge.

Added in the shizumaat fork (XPAirportBuilder), MIT like the rest.
"""
import functools, json, math, os, pickle, re, struct
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter

import finish_pool
import geo_transform
import pol_writer
from mesh_convert import mesh_ir

PAINT_RE = re.compile(r'mark|paint|stripe|redline|gr_lines|sign|number|letter|arrow', re.I)
# Vertex RGB darkens the texture, in linear light, as brightness alone: its hue turned KPHX's aprons blue, unlike the MSFS shots. Without
# it EFHK's black dirt decals were baked in their texture's pale grey and its runways were as light as the taxiways (owner 2026-12-31).
TINT = os.environ.get('MSFS2XP_GROUND_TINT', '1') == '1'
FLAT_M = 0.6            # a ground model's vertical spread (m)
LAYER_MIN_M2 = 50000.0  # a ground layer without vertex blend covers at least this (m2): CYYC 0.3-3.9 km2, KDFW 0.2-5.6 km2;
                        # vehicle clutter areas (CYYC 'Clutter_Area_*') and bridges stay under 40,000
LAYER_GRADE = 0.0015    # its height spread at most this share of its length (CYYC: 0.075 %)
CT = {5120: np.int8, 5121: np.uint8, 5122: np.int16, 5123: np.uint16, 5125: np.uint32, 5126: np.float32}
NC = {'SCALAR': 1, 'VEC2': 2, 'VEC3': 3, 'VEC4': 4, 'MAT4': 16}


# ---------------------------------------------------------------- glTF ---
def _load_glb(path):
    b = Path(path).read_bytes(); jl = struct.unpack_from('<I', b, 12)[0]
    js = json.loads(b[20:20 + jl].rstrip(b'\x00 ').decode('utf-8', 'replace'))
    o = 20 + jl
    return js, (b[o + 8:o + 8 + struct.unpack_from('<I', b, o)[0]] if len(b) > o + 8 else b'')


def _acc(js, b, k):
    a = js['accessors'][k]; bv = js['bufferViews'][a['bufferView']]
    dt = np.dtype(CT[a['componentType']]); n = NC[a['type']]
    off = bv.get('byteOffset', 0) + a.get('byteOffset', 0); stride = bv.get('byteStride', dt.itemsize * n)
    raw = np.frombuffer(b, np.uint8, count=stride * (a['count'] - 1) + dt.itemsize * n, offset=off)
    return np.lib.stride_tricks.as_strided(raw, (a['count'], dt.itemsize * n), (stride, 1)).copy().view(dt).reshape(a['count'], n)


def _attr(js, b, k, kind):
    a = js['accessors'][k]; x = _acc(js, b, k)
    if a['componentType'] == 5126: return x.astype(np.float64)
    if a.get('normalized'): return x.astype(np.float64) / np.iinfo(x.dtype).max
    if kind in ('UV', 'COLOR') and a['componentType'] in (5122, 5123):        # MSFS 'VTX': float16 in SHORT
        return x.astype(np.uint16).view(np.float16).astype(np.float64)
    return x.astype(np.float64)


def _qmat(q):
    x, y, z, w = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def _world(js):
    W = {}
    def local(n):
        if 'matrix' in n: return np.array(n['matrix'], float).reshape(4, 4).T
        M = np.eye(4); M[:3, :3] = _qmat(n.get('rotation', [0, 0, 0, 1])) * np.array(n.get('scale', [1, 1, 1]))
        M[:3, 3] = n.get('translation', [0, 0, 0]); return M
    def walk(i, P):
        W[i] = P @ local(js['nodes'][i])
        for c in js['nodes'][i].get('children', []): walk(c, W[i])
    for r in (js['scenes'][js.get('scene', 0)]['nodes'] if js.get('scenes') else range(len(js.get('nodes', [])))):
        walk(r, np.eye(4))
    return W


def _image(js, tex):
    if not tex: return None
    t = js['textures'][tex['index']]; src = t.get('source')
    if src is None: src = t.get('extensions', {}).get('MSFT_texture_dds', {}).get('source')
    if src is None: return None
    return os.path.basename(js['images'][src].get('uri', '').replace('\\', '/')) or None


def primitives(glb):
    """-> [(material dict, P (n,3) glTF metres, UV (n,2), C (n,4), T (m,3))]"""
    js, b = _load_glb(glb); W = _world(js); out = []
    for i, n in enumerate(js.get('nodes', [])):
        if 'mesh' not in n or i not in W: continue
        R, t = W[i][:3, :3], W[i][:3, 3]
        for pr in js['meshes'][n['mesh']]['primitives']:
            A = pr['attributes']
            if 'indices' not in pr or 'POSITION' not in A or pr.get('mode', 4) != 4: continue
            P = _acc(js, b, A['POSITION'])[:, :3].astype(np.float64) @ R.T + t
            UV = _attr(js, b, A['TEXCOORD_0'], 'UV')[:, :2] if 'TEXCOORD_0' in A else np.zeros((len(P), 2))
            C = _attr(js, b, A['COLOR_0'], 'COLOR') if 'COLOR_0' in A else np.ones((len(P), 4))
            if C.shape[1] == 3: C = np.column_stack([C, np.ones(len(C))])
            I = _acc(js, b, pr['indices']).reshape(-1).astype(np.int64)
            ap = pr.get('extras', {}).get('ASOBO_primitive')
            if ap and 'PrimitiveCount' in ap:
                si = ap.get('StartIndex', 0); I = I[si:si + 3 * ap['PrimitiveCount']] + ap.get('BaseVertexIndex', 0)
            T = I.reshape(-1, 3)
            T = T[P[T][:, :, 1].max(1) > -30.0]                    # MSFS bounds helpers ~1.5 km down
            if not len(T): continue
            m = js['materials'][pr['material']] if 'material' in pr else {}
            p = m.get('pbrMetallicRoughness', {})
            mi = dict(name=m.get('name', ''), mode=m.get('alphaMode', 'OPAQUE'), cutoff=m.get('alphaCutoff', .5),
                      albedo=_image(js, p.get('baseColorTexture')), factor=p.get('baseColorFactor', [1, 1, 1, 1]),
                      model=_model_name(glb))
            out.append((mi, P, UV, C.astype(np.float32), T))
    return out


def is_paint(mi): return bool(PAINT_RE.search(mi['name'] or '')) or mi['mode'] == 'MASK'


# Overlay mode (default): X-Plane's own pavement (apt.dat, with its close-up detail, rain, puddles and snow) carries the base
# look, so the materials that ARE the pavement are left out of the bake and only grime, stains, cracks, wear and roads are
# draped on top. A base material: an opaque one (except roads), or one named/textured as the pavement itself.
# A material is one of: concrete or asphalt pavement (X-Plane draws it), open ground (gravel, dirt: stays in the bake,
# and cuts the pavement under it), or a detail layer (grime, cracks, roads, lines: stays in the bake).
CONCRETE_RE = re.compile(r'concrete ?(tile|base)|cement|pmdetail2|^concrete ?\d*(\.\d+)?$', re.I)
ASPHALT_RE = re.compile(r'^as?h?phalt( (dark|light|mid|medium))?(\.\d+)?$|asphalt ?detail(dark)?(?!.*crack)|tarmac', re.I)
GROUND_RE = re.compile(r'groundbase|gravel|dirt|sand|soil|grass', re.I)
ROAD_RE = re.compile(r'road', re.I)
# MK-STUDIOS' concrete slabs of the stands ('MK_EFHK_AZ_GP_Tiles_01', LIRF the same): opaque, so they are the pavement there. Baked at
# 15 cm they were a pale blur without joints under the parked aircraft (owner 2026-12-30, EFHK: "missing ground layers").
SLAB_RE = re.compile(r'(^|[ _])(gp|ground|apron|stands?)[ _](.*[ _])?tiles?([ _]|\d|$)', re.I)
PAVE_ASPHALT_RE = re.compile(r'as?h?phalt|tarmac|bitumen', re.I)
PAVE_CONCRETE_RE = re.compile(r'concrete|cement', re.I)
# A photo of the whole airfield (FSimStudios CYYC 'SAT_DIRT_Layer': opaque 4096 px satellite tiles under everything) and the
# shading made for it ('Sat_AO_Layer': black, 84 % over the grass): X-Plane's own terrain or orthophoto stands for them, so in
# overlay mode they are neither drawn nor baked, and they make no pavement.
PHOTO_RE = re.compile(r'(^|[^a-z])sat(ellite)?([^a-z]|$)|ortho|aerial|photoreal', re.I)
# A model that is the pavement base layer itself (CYYC 'AsphaltBase', 'Cement_Base'): each of its materials is that pavement,
# whatever the material is called and however translucent (CYYC's asphalt is a 40 % wash over the satellite photo).
BASE_MODEL_RE = re.compile(r'(asphalt|as?hphalt|cement|concrete|tarmac|pavement)[ _-]?base|base[ _-]?(asphalt|cement|concrete|tarmac|pavement)', re.I)


def _model_name(glb):
    """the model's name without msfs2xp's _<32-hex GUID> suffix"""
    return re.sub(r'_[0-9a-f]{32}$', '', Path(glb).stem)


def material_class(mi):
    n, t, mo = mi['name'] or '', Path(mi['albedo'] or '').name.split('.')[0], mi.get('model') or ''
    if PHOTO_RE.search(mo) or PHOTO_RE.search(n) or PHOTO_RE.search(t): return 'photo'
    if ROAD_RE.search(n) or ROAD_RE.search(t): return 'detail'
    if (b := BASE_MODEL_RE.search(mo)):
        return 'asphalt' if re.search(r'as?h?phalt|tarmac', b.group(0), re.I) else 'concrete'
    for cls, rx in (('ground', GROUND_RE), ('concrete', CONCRETE_RE), ('asphalt', ASPHALT_RE)):
        if rx.search(n) or rx.search(t): return cls
    if mi['mode'] == 'OPAQUE' or mi.get('solid'):   # an opaque pavement material is the pavement (KDFW 'ini_GEN_GP_4x4_Asphalt_01')
        if PAVE_ASPHALT_RE.search(n) or PAVE_ASPHALT_RE.search(t): return 'asphalt'
        if PAVE_CONCRETE_RE.search(n) or PAVE_CONCRETE_RE.search(t) or SLAB_RE.search(n): return 'concrete'
    return 'detail'


def is_base_layer(mi):
    """a material of a pavement base model: its triangles are pavement wherever they lie, at any alpha"""
    return bool(BASE_MODEL_RE.search(mi.get('model') or '')) and material_class(mi) in ('concrete', 'asphalt')


def is_base(mi):
    """left out of the overlay bake: X-Plane's pavement (concrete, asphalt) or its terrain (photo) stands for it"""
    return material_class(mi) in ('concrete', 'asphalt', 'photo')


def ground_model(glb):
    """the model's primitives if it is a flat ground layer whose look depends on vertex colour, else None"""
    try:
        js, _ = _load_glb(glb)
    except Exception:
        return None
    if not any('COLOR_0' in p['attributes'] for m in js.get('meshes', []) for p in m['primitives']): return None
    try:
        prims = primitives(glb)
    except Exception:
        return None
    if not prims: return None
    Y = np.concatenate([P[np.unique(T), 1] for _, P, _, _, T in prims])
    XZ = np.concatenate([P[np.unique(T)][:, [0, 2]] for _, P, _, _, T in prims])
    if Y.max() - Y.min() > max(FLAT_M, 0.01 * float(np.ptp(XZ, 0).max())): return None   # flat (MSFS ground follows a gentle grade)
    lossy = [mi for mi, P, UV, C, T in prims if not is_paint(mi) and np.abs(C[np.unique(T)] - 1).max() > 0.02]
    return prims if lossy else None


STAIN_SPAN_M = 800.0


def stain_sheet(glb):
    """the model's primitives, lowest first, if it is an airfield's stains and wear in one model of blended decals alone, stacked metres
    apart in height, else None. MK-STUDIOS orders its layers that way (EFHK: 2.3, 6.5, 12.3 and 13.9 m over the same aprons); the
    converter took them for decals floating over roofs and left all of them out (owner 2026-12-30). They lie on the ground."""
    try:
        js, _ = _load_glb(glb); ms = js.get('materials') or []
        if not ms or not all('decal' in (m.get('name') or '').lower() and m.get('alphaMode') == 'BLEND' for m in ms): return None
        prims = primitives(glb)
    except Exception:
        return None
    if not prims or any(is_paint(mi) for mi, *_ in prims): return None
    P = np.concatenate([P[np.unique(T)] for _, P, _, _, T in prims])
    if np.ptp(P[:, [0, 2]], 0).max() < STAIN_SPAN_M or np.ptp(P[:, 1]) <= max(FLAT_M, LAYER_GRADE * float(np.ptp(P[:, [0, 2]], 0).max())): return None
    up = total = 0.0; out = []
    for mi, P, UV, C, T in prims:
        n = np.cross(P[T[:, 1]] - P[T[:, 0]], P[T[:, 2]] - P[T[:, 0]]); a = np.linalg.norm(n, axis=1)
        total += a.sum(); up += a[np.abs(n[:, 1]) > .95 * a].sum(); h = np.round(P[T][:, :, 1].mean(1))
        out += [(float(v), (mi, P, UV, C, T[h == v])) for v in np.unique(h)]
    return [x for _, x in sorted(out, key=lambda q: q[0])] if total and up >= .95 * total else None


def layer_model(glb):
    """the model's primitives if it is an airfield-sized flat ground layer that blends by texture alpha alone, else None.
    FSimStudios CYYC (MSFS 2020, ModelConverterX: every vertex colour 1) and inibuilds KDFW ('ini_KDFW_GP_*_Layer<n>')
    lay their pavement like this: an opaque or washed base (CYYC 'Cement_Base'/'AsphaltBase', KDFW 'Main_Layer0'), a
    satellite photo under it (CYYC), and grime/edge/tile layers on top. Converted as they are, the base and the photo are
    draped OBJs over X-Plane's pavement; ground_model() misses them because nothing changes per vertex."""
    try:
        prims = primitives(glb)
    except Exception:
        return None
    area, Y, XZ = 0.0, [], []
    for mi, P, UV, C, T in prims:
        if is_paint(mi): continue
        a = P[T[:, 1]] - P[T[:, 0]]; b = P[T[:, 2]] - P[T[:, 0]]
        area += 0.5 * float(np.abs(a[:, 0] * b[:, 2] - a[:, 2] * b[:, 0]).sum())
        U = np.unique(T); Y.append(P[U, 1]); XZ.append(P[U][:, [0, 2]])
    if area < LAYER_MIN_M2: return None
    Y, XZ = np.concatenate(Y), np.concatenate(XZ)
    # flat: CYYC's layers follow a 4.4 m grade over 5.9 km; a sky-train path or a bridge rises far more for its length
    if np.ptp(Y) > max(FLAT_M, LAYER_GRADE * float(np.ptp(XZ, 0).max())): return None
    return prims


# Pavement drawn as a nearly solid blend (owner 2026-12-20, KMSP "has issues with pavement overlay layering"): Flightbeam lays an
# opaque concrete sheet, then blended ones of 85-98 % alpha over it (dark concrete, light concrete, asphalt, shoulders). They hid
# X-Plane's pavement wherever they lay. In a package whose base already gives way to X-Plane's pavement they do too, and so does
# a see-through layer the package draws under them: X-Plane's pavement lies in their place, and would show it.
SOLID_ALPHA, UNDER_SOLID = .8, .9
LAYER_RE = re.compile(r'layer_?(\d+)', re.I)


def _layer_no(stem):
    m = LAYER_RE.search(stem); return int(m.group(1)) if m else None


def solid_layers(models, texs):
    """Mark (mi['solid']) the blended pavement materials of flat layers {stem: primitives} that are nearly solid. Returns the
    stems that have one."""
    out = set()
    for st, prims in models.items():
        for mi, P, UV, C, T in prims:
            if mi['mode'] != 'BLEND' or not mi['albedo'] or is_paint(mi) or material_class(mi) not in ('detail', 'asphalt', 'concrete'): continue
            t = f"{mi['name']} {mi['albedo']}"; known = material_class(mi) != 'detail'
            if not known and not (PAVE_ASPHALT_RE.search(t) or PAVE_CONCRETE_RE.search(t)): continue
            tex = texs.get(mi['albedo'])
            if tex is None or float(tex[..., 3].mean()) * mi['factor'][3] < SOLID_ALPHA: continue
            mi['solid'] = True
            if not known: out.add(st)
    return out


def hidden_layers(models, placements, res=1.0):
    """{(stem, material name)} of blended pavement details the package draws under its own solid pavement (a higher layer number)
    over at least UNDER_SOLID of their area."""
    from PIL import ImageDraw
    over, under = [], []
    for st, lat, lon, hdg in placements:
        n = _layer_no(st)
        if n is None or st not in models: continue
        for mi, P, UV, C, T in models[st]:
            if material_class(mi) in ('asphalt', 'concrete') and (mi.get('solid') or mi['mode'] == 'OPAQUE'): over.append((n, lat, lon, hdg, P, T))
            elif mi['mode'] == 'BLEND' and not is_paint(mi) and material_class(mi) == 'detail' and \
                    (PAVE_ASPHALT_RE.search(t := f"{mi['name']} {mi['albedo']}") or PAVE_CONCRETE_RE.search(t)): under.append((n, st, mi, lat, lon, hdg, P, T))
    if not over or not under: return set()
    la0, lo0 = over[0][1:3]; m_lat, m_lon = geo_transform.metres_per_degree(la0); rng = np.random.default_rng(0)
    flat = lambda P, lat, lon, hdg: np.stack(_to_tile(P, lat, lon, hdg, la0, lo0, m_lat, m_lon), 1)
    cover = [(n, flat(P, la, lo, h)[T]) for n, la, lo, h, P, T in over]
    lo_ = np.min([t.min((0, 1)) for _, t in cover], 0); W, H = (np.ceil((np.max([t.max((0, 1)) for _, t in cover], 0) - lo_) / res) + 1).astype(int)
    seen = {}
    for n, st, mi, la, lo, h, P, T in under:
        im = Image.new('1', (int(W), int(H))); d = ImageDraw.Draw(im)
        for k, t in cover:
            if k > n:
                for q in (t - lo_) / res: d.polygon([tuple(p) for p in q.tolist()], fill=1)
        M = np.asarray(im); X = flat(P, la, lo, h)[T]
        a = X[:, 1] - X[:, 0]; b = X[:, 2] - X[:, 0]; area = np.abs(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0])
        if area.sum() <= 0: continue
        pick = rng.choice(len(X), 8000, p=area / area.sum()); r = rng.random((8000, 2)); s = np.sqrt(r[:, :1])
        w = np.concatenate([1 - s, s * (1 - r[:, 1:]), s * r[:, 1:]], 1)
        q = np.floor(((w[:, :, None] * X[pick]).sum(1) - lo_) / res).astype(int)
        ok = (q[:, 0] >= 0) & (q[:, 1] >= 0) & (q[:, 0] < W) & (q[:, 1] < H); hit = np.zeros(8000, bool); hit[ok] = M[q[ok, 1], q[ok, 0]]
        seen.setdefault((st, mi['name']), []).append(hit.mean())
    return {k for k, v in seen.items() if min(v) >= UNDER_SOLID}


# --------------------------------------------------------------- bake ---
class _Tex:
    def __init__(self, roots, scratch, cap=2048):
        self.c, self.cap, self.scratch = {}, cap, Path(scratch)
        self.files = {}
        for r in roots:
            for f in Path(r).rglob('*'):
                if f.suffix.lower() in ('.ktx2', '.dds', '.png'): self.files.setdefault(f.name.upper(), f)

    def get(self, name):
        if name in self.c: return self.c[name]
        f = self.files.get((name or '').upper()); a = None
        if f is not None:
            try:
                if f.suffix.lower() == '.ktx2':
                    from mesh_convert.convert import decode_ktx2_bytes_to_png
                    png = self.scratch / (f.name + '.png'); self.scratch.mkdir(parents=True, exist_ok=True)
                    if png.exists() or decode_ktx2_bytes_to_png(f.read_bytes(), png): a = Image.open(png)
                elif f.suffix.lower() == '.dds':
                    from mesh_convert.convert import decode_dds_bytes_to_png
                    png = self.scratch / (f.name + '.png'); self.scratch.mkdir(parents=True, exist_ok=True)
                    if png.exists() or decode_dds_bytes_to_png(f.read_bytes(), png): a = Image.open(png)
                else:
                    a = Image.open(f)
            except Exception:
                a = None
            if a is not None:
                a = np.asarray(a.convert('RGBA'), np.float32) / 255.0
                s = max(1, a.shape[0] // self.cap); a = np.ascontiguousarray(a[::s, ::s])
        self.c[name] = a
        return a


def _sample(tex, u, v):
    h, w = tex.shape[:2]
    x = (u % 1.0) * w - 0.5; y = (v % 1.0) * h - 0.5
    x0 = np.floor(x).astype(np.int64); y0 = np.floor(y).astype(np.int64); fx = (x - x0)[:, None]; fy = (y - y0)[:, None]
    x0 %= w; y0 %= h; x1 = (x0 + 1) % w; y1 = (y0 + 1) % h
    if tex.dtype == np.uint8: at = lambda b, a: tex[b, a].astype(np.float32) / 255.0      # a worker's: see _store
    else: at = lambda b, a: tex[b, a]
    return (at(y0, x0) * (1 - fx) + at(y0, x1) * fx) * (1 - fy) + (at(y1, x0) * (1 - fx) + at(y1, x1) * fx) * fy


def _raster(cv, X, Y, mi, tex, UV, C, T, over=None):
    """composite triangles (pixel coords X right, Y down) into cv (H, W, 4 straight alpha); over: see _bake_square"""
    H, Wd = cv.shape[:2]
    fac = np.array(mi['factor'], np.float32)
    for a, b, c in T:
        xs = X[[a, b, c]]; ys = Y[[a, b, c]]
        x0, x1 = max(int(math.floor(xs.min())), 0), min(int(math.ceil(xs.max())), Wd - 1)
        y0, y1 = max(int(math.floor(ys.min())), 0), min(int(math.ceil(ys.max())), H - 1)
        if x0 > x1 or y0 > y1: continue
        d = (ys[1] - ys[2]) * (xs[0] - xs[2]) + (xs[2] - xs[1]) * (ys[0] - ys[2])
        if abs(d) < 1e-9: continue
        gx, gy = np.meshgrid(np.arange(x0, x1 + 1) + 0.5, np.arange(y0, y1 + 1) + 0.5)
        l0 = ((ys[1] - ys[2]) * (gx - xs[2]) + (xs[2] - xs[1]) * (gy - ys[2])) / d
        l1 = ((ys[2] - ys[0]) * (gx - xs[2]) + (xs[0] - xs[2]) * (gy - ys[2])) / d
        l2 = 1 - l0 - l1
        m = (l0 >= -1e-6) & (l1 >= -1e-6) & (l2 >= -1e-6)
        if not m.any(): continue
        w = np.stack([l0[m], l1[m], l2[m]], 1)
        uv = w @ UV[[a, b, c]]; col = w @ C[[a, b, c]]
        s = _sample(tex, uv[:, 0], uv[:, 1]) if tex is not None else np.tile(np.ones(4, np.float32), (len(uv), 1))
        rgb = np.clip(s[:, :3] * fac[:3] * (np.clip(_lum(col), 0, None)[:, None] ** (1 / 2.2) if TINT else 1.0), 0, 1)
        if mi['mode'] == 'OPAQUE': al = np.ones(len(uv), np.float32)
        elif mi['mode'] == 'MASK': al = (s[:, 3] * col[:, 3] >= mi['cutoff']).astype(np.float32)
        else: al = np.clip(s[:, 3] * fac[3] * col[:, 3], 0, 1)
        yy, xx = np.nonzero(m); yy += y0; xx += x0
        if over is not None:                               # darkens X-Plane's pavement by the share it darkens the package's own
            v, l = _light(over[yy, xx]), _lum(_light(rgb)); k = (v > 0) & (l < v)
            al = np.where(k, al * (1 - l / np.maximum(v, 1e-6)), al); rgb = np.where(k[:, None], 0, rgb)
        dst = cv[yy, xx]; al = al[:, None]
        oa = al + dst[:, 3:4] * (1 - al)
        cv[yy, xx, :3] = (rgb * al + dst[:, :3] * dst[:, 3:4] * (1 - al)) / np.maximum(oa, 1e-6)
        cv[yy, xx, 3:4] = oa


def _to_tile(P, lat, lon, hdg, tile_lat, tile_lon, m_lat, m_lon):
    """glTF model metres -> (east, north) metres from the tile's SW corner.
    OBJ local = (-gx, -gz) as mesh_convert writes it; heading as placed."""
    lx, lz = -P[:, 0], -P[:, 2]; h = math.radians(hdg)
    rx = lx * math.cos(h) - lz * math.sin(h); rz = lx * math.sin(h) + lz * math.cos(h)
    pm_lat, pm_lon = geo_transform.metres_per_degree(lat)            # X-Plane scales an object at its own anchor
    return (lon + rx / pm_lon - tile_lon) * m_lon, (lat - rz / pm_lat - tile_lat) * m_lat


def _store(tex, path):
    """a texture as bytes in a file the worker processes map, so they all share one copy of it"""
    np.save(path, (tex * 255).round().astype(np.uint8)); return str(path)


@functools.lru_cache(maxsize=1)
def _load_tile(path):
    with open(path, 'rb') as f:
        placed, files, tone, routes = pickle.load(f)
    # each layer's triangles' boxes once, not for every square
    return [(E, N, mi, files.get(mi.get('smooth') or mi['albedo']), UV, C, T, E[T].min(1), E[T].max(1), N[T].min(1), N[T].max(1)) for E, N, mi, UV, C, T in placed], tone, routes


@functools.lru_cache(maxsize=None)
def _mapped(path):
    return np.load(path, mmap_mode='r')


# The author's asphalt (owner 2026-12-31, EFHK: "dirt overlays ... much fainter than the msfs version, you can barely see the dark tire
# wear"): much of that wear is in the asphalt itself, streaks along the way it was laid and strips painted lighter or darker, and it
# went when X-Plane's asphalt took its place. What differs from the plain tone (surface_classifier's tone()) is laid over X-Plane's
# asphalt, black or white. Its seams and grain are left out: X-Plane's asphalt has its own. A stain on MSFS's pale asphalt did little on
# X-Plane's darker one: it now darkens it by the same share.
WEAR_M_PX, WEAR_DARK_MAX, WEAR_LIGHT_MAX = .15, .8, .35


def _smooth_asphalt(tex, repeat_m):
    """the texture's brightness without its seams and grain, WEAR_M_PX a pixel, as an RGBA array (grey, solid)"""
    n = int(np.clip(round(repeat_m / WEAR_M_PX), 32, 1024))
    im = Image.fromarray((_lum(tex) * 255 + .5).astype(np.uint8), 'L').resize((n, n), Image.BOX)
    a = np.asarray(Image.fromarray(np.pad(np.asarray(im), 4, mode='wrap'), 'L').filter(ImageFilter.MedianFilter(5)), np.float32)[4:-4, 4:-4] / 255
    return np.dstack([a, a, a, np.ones_like(a)])


def _repeat_m(P, UV, T):
    """metres one repeat of the texture covers"""
    a, b = P[T[:, 1]] - P[T[:, 0]], P[T[:, 2]] - P[T[:, 0]]; u, v = UV[T[:, 1]] - UV[T[:, 0]], UV[T[:, 2]] - UV[T[:, 0]]
    A = np.abs(a[:, 0] * b[:, 2] - a[:, 2] * b[:, 0]).sum(); U = np.abs(u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]).sum()
    return float(math.sqrt(A / U)) if A > 0 and U > 0 else 20.0


def _light(c):
    """a picture's 0..1 values as light. Both simulators blend in light: at EFHK a stain of alpha .62 left 63 % of the slab's brightness
    on screen (owner 2027-01-01), not 38 %, so a share worked out on the picture's own values came out half as dark as the author's."""
    return np.clip(c, 0, None) ** 2.2


def _wear(own, ref):
    """(H, W, 4): what the package's asphalt (brightness own) adds to a plain one (ref); clear where either is 0"""
    k = (own > 0) & (ref > 0); own, ref = _light(own), _light(ref); r = np.where(k, ref, .5); d = np.where(k, own - r, 0)
    al = np.where(d < 0, np.minimum(-d / r, WEAR_DARK_MAX), np.minimum(d / (1 - r), WEAR_LIGHT_MAX))
    return np.dstack([np.repeat((d > 0).astype(np.float32)[..., None], 3, 2), al]).astype(np.float32)


# Tyre wear along the taxi routes. MSFS 2024 lays it itself, along every taxi path, whatever the package paints (docs: Airport Archetype
# Overrides, Taxiway Tire Stains; the pictured override is 13 m wide), so no file of the package holds it: EFHK's own sheets darken its
# taxi lanes by 6 %, MSFS shows them 17 % darker than the asphalt beside them (owner 2027-01-01: "clearly darker wear along taxiway
# centerlines"). ROUTE_DARK is that, as a share of the light. Only what the package's own wear lacks is added.
ROUTE_W_M, ROUTE_DARK, ROUTE_PX = 13.0, .34, 4


def taxi_routes(layout):
    """[(lat, lon, lat, lon)] of the paths aircraft taxi on (no runways, vehicle roads or closed ones), stand lead-ins among them"""
    out, pts = [], getattr(layout, 'taxi_points', None) or []
    for p in getattr(layout, 'taxi_paths', None) or []:
        ends = layout.parkings if p.kind == 3 else pts
        if p.kind not in (1, 3, 4) or not (0 <= p.start < len(pts) and 0 <= p.end < len(ends)): continue
        a, b = pts[p.start], ends[p.end]; out.append((a.lat, a.lon, b.lat, b.lon))
    return out


def _route_wear(cv, paved, routes, qe0, qn0, res):
    """Darken cv (H, W, 4) along the routes (n, 4: east, north of both ends, m) up to ROUTE_DARK where paved"""
    px = cv.shape[0]; S = px * res; h = ROUTE_W_M / 2
    r = routes[(np.maximum(routes[:, 0], routes[:, 2]) > qe0 - h) & (np.minimum(routes[:, 0], routes[:, 2]) < qe0 + S + h)
               & (np.maximum(routes[:, 1], routes[:, 3]) > qn0 - h) & (np.minimum(routes[:, 1], routes[:, 3]) < qn0 + S + h)]
    if not len(r): return
    n = px // ROUTE_PX; d = np.full((n, n), h, np.float32); step = S / n
    for x0, y0, x1, y1 in r - np.array([qe0, qn0] * 2):           # the distance to the nearest route: joints and crossings are no darker
        i0, i1 = (int(np.clip(v, 0, n)) for v in ((min(x0, x1) - h) / step, (max(x0, x1) + h) / step + 1))
        j0, j1 = (int(np.clip(v, 0, n)) for v in ((S - max(y0, y1) - h) / step, (S - min(y0, y1) + h) / step + 1))
        if i0 >= i1 or j0 >= j1: continue
        gx, gy = np.meshgrid((np.arange(i0, i1) + .5) * step, S - (np.arange(j0, j1) + .5) * step)
        ux, uy = x1 - x0, y1 - y0; t = np.clip(((gx - x0) * ux + (gy - y0) * uy) / max(ux * ux + uy * uy, 1e-9), 0, 1)
        d[j0:j1, i0:i1] = np.minimum(d[j0:j1, i0:i1], np.hypot(gx - x0 - t * ux, gy - y0 - t * uy))
    want = ROUTE_DARK * .5 * (1 + np.cos(np.pi * np.clip(d / h, 0, 1)))
    def size(a, k): return np.asarray(Image.fromarray(a.astype(np.float32)).resize((k, k), Image.BOX if k < a.shape[0] else Image.BILINEAR))
    dark = cv[..., 3] * (1 - _light(_lum(cv[..., :3])))
    has = size(np.where(paved, dark, 0), n // 8) / np.maximum(size(paved, n // 8), .05)           # the package's own, over about 5 m
    add = np.clip((want - size(has, n)) / np.maximum(1 - size(has, n), .05), 0, None)
    add = (size(add, px) * paved)[..., None]
    oa = add + cv[..., 3:4] * (1 - add)
    cv[..., :3] = cv[..., :3] * cv[..., 3:4] * (1 - add) / np.maximum(oa, 1e-6); cv[..., 3:4] = oa


def _bake_square(tile_file, qe0, qn0, res, px, out):
    """Paint one square of the ground (its south-west corner, m) into out; False when nothing is there"""
    S = res * px; cv = own = None; items, tone, routes = _load_tile(tile_file)
    for E, N, mi, tex, UV, C, T, e_lo, e_hi, n_lo, n_hi in items:       # the package's pavement comes first
        keep = (e_hi >= qe0) & (e_lo <= qe0 + S) & (n_hi >= qn0) & (n_lo <= qn0 + S)
        if not keep.any(): continue
        X, Y, tx = (E - qe0) / res, (qn0 + S - N) / res, _mapped(tex) if tex else None
        if mi.get('under'):
            if own is None: own = np.zeros((px, px, 4), np.float32)
            _raster(own, X, Y, mi, tx, UV, C, T[keep]); continue
        if cv is None: cv, v = _wear_square(own, tone, qe0, qn0, res, px)
        _raster(cv, X, Y, mi, tx, UV, C, T[keep], v if mi.get('stain') else None)
    if cv is None and own is not None: cv, _ = _wear_square(own, tone, qe0, qn0, res, px)
    if routes is not None and own is not None: _route_wear(cv, own[..., 3] > .5, routes, qe0, qn0, res)
    if cv is None or cv[..., 3].max() <= 0.004: return False
    Image.fromarray((np.clip(cv, 0, 1) * 255 + .5).astype(np.uint8), 'RGBA').save(out, compress_level=3)
    return True


def _no_slivers(w, px=7):
    """without light strips under a metre wide: where a slab's edge and the coarser tone map part, its rim came out as white specks"""
    light = Image.fromarray((w[..., 3] * (w[..., 0] > .5) * 255).astype(np.uint8))
    if light.getextrema()[1] == 0: return w
    o = np.asarray(light.filter(ImageFilter.MinFilter(px)).filter(ImageFilter.MaxFilter(px)), np.float32) / 255
    w[..., 3] = np.where(w[..., 0] > .5, np.minimum(w[..., 3], o), w[..., 3]); return w


def _wear_square(own, tone, qe0, qn0, res, px):
    """(the square's picture with the asphalt's own wear, the brightness of the package's pavement or None)"""
    if own is None: return np.zeros((px, px, 4), np.float32), None
    v = np.where(own[..., 3] > .5, _lum(own[..., :3]), 0)
    m, (ax, bx), (ay, by) = _mapped(tone['map']), tone['x'], tone['y']
    c = np.floor(ax * (qe0 + (np.arange(px) + .5) * res) + bx).astype(int); r = np.floor(ay * (qn0 + (px - np.arange(px) - .5) * res) + by).astype(int)
    ref = np.zeros((px, px), np.float32); ci, ri = (c >= 0) & (c < m.shape[1]), (r >= 0) & (r < m.shape[0])
    if ci.any() and ri.any(): ref[np.ix_(ri, ci)] = m[np.ix_(r[ri], c[ci])] / 255.0
    return _no_slivers(_wear(v, ref)), v


# X-Plane draws the pavement of apt.dat at 'taxiways 0', and layers at one level have no promised order: at 0 the baked stains lay under
# EFHK's traced aprons, which looked freshly laid (owner 2026-12-31: "almost no dirt or staining at all"). ground_wash uses 2 and 3.
OVER_PAVEMENT = 3


def over_runways(polygons_dir, runways, log=print):
    """Lift the bake over the runways too when the package paints every one itself: rubber and stains then show there. Where X-Plane
    paints a runway its paint is part of the surface, and a layer over it would cover it. Returns the number of .pol files changed."""
    if not runways or not all(getattr(r, 'painted', False) for r in runways): return 0
    n, old = 0, f'LAYER_GROUP taxiways {OVER_PAVEMENT}\n'
    for f in sorted(Path(polygons_dir).glob('ground_bake_*.pol')):
        s = f.read_text(encoding='utf-8')
        if old in s: f.write_text(s.replace(old, f'LAYER_GROUP runways {OVER_PAVEMENT}\n'), encoding='utf-8'); n += 1
    if n: log(f'Ground bake: {n} texture(s) lifted over the runways, which the package paints itself.', 'info')
    return n


def bake(ground, placements, tex_roots, tex_dir, polygons_dir, scratch, res=0.15, px=2048, log=print, skip=None, last=(), tone=None, routes=()):
    """routes: taxi_routes(), for the wear along them; last: stems drawn over all others (stains); tone: surface_classifier's tone(), for the wear in the pavement that is skipped. ground: {model stem: primitives}; placements: [(stem, lat, lon, hdg)].
    Writes textures and .pol files; returns {(tile_lat, tile_lon): [DSF polygon dicts]}"""
    tex_dir, polygons_dir = Path(tex_dir), Path(polygons_dir)
    texs = _Tex(tex_roots, scratch); S = res * px; out = {}
    order = sorted(ground, key=lambda s: (s in last, int(m.group(1)) if (m := re.search(r'LAYER(\d+)', s, re.I)) else 0, s))
    # every (layer, material) that gets baked, placed in world terms
    items, under, smooth = [], [], {}
    for stem in order:
        for (st, lat, lon, hdg) in placements:
            if st != stem: continue
            for mi, P, UV, C, T in ground[stem]:
                if is_paint(mi): continue
                if skip is not None and skip(mi):
                    kind = material_class(mi)
                    if tone is None or mi['mode'] != 'OPAQUE' or kind not in ('asphalt', 'concrete') or not mi['albedo'] or texs.get(mi['albedo']) is None: continue
                    name = f"{mi['albedo']}~{'flat' if kind == 'concrete' else round(_repeat_m(P, UV, T))}"
                    if name not in smooth:
                        t = texs.get(mi['albedo']); smooth[name] = _smooth_asphalt(t, _repeat_m(P, UV, T)) if kind == 'asphalt' else \
                            np.dstack([np.full((8, 8), np.median(_lum(t[::8, ::8])), np.float32)] * 3 + [np.ones((8, 8), np.float32)])
                    under.append((lat, lon, hdg, dict(mi, under=True, smooth=name), P, UV, C, T)); continue
                items.append((lat, lon, hdg, dict(mi, stain=True) if stem in last else mi, P, UV, C, T))
    items = under + items
    if not items: return out
    tiles = {}
    for it in items:
        lat, lon = it[0], it[1]
        for tl in {(math.floor(lat), math.floor(lon))} | {(math.floor(lat) + a, math.floor(lon) + b) for a in (-1, 0, 1) for b in (-1, 0, 1)}:
            tiles.setdefault(tl, None)
    n_tex = 0; stored = {}
    for (tl_lat, tl_lon) in sorted(tiles):
        m_lat, m_lon = geo_transform.metres_per_degree(tl_lat + 0.5)
        placed = []
        for lat, lon, hdg, mi, P, UV, C, T in items:
            E, N = _to_tile(P, lat, lon, hdg, tl_lat, tl_lon, m_lat, m_lon)
            if E.max() < 0 or E.min() > m_lon or N.max() < 0 or N.min() > m_lat: continue
            placed.append((E, N, mi, UV, C, T))
        if not placed: continue
        e0, e1 = max(0.0, min(p[0].min() for p in placed)), min(m_lon, max(p[0].max() for p in placed))
        n0, n1 = max(0.0, min(p[1].min() for p in placed)), min(m_lat, max(p[1].max() for p in placed))
        polys = []
        Path(scratch).mkdir(parents=True, exist_ok=True)
        for n in sorted({p[2].get('smooth') or p[2]['albedo'] or '' for p in placed} - stored.keys()):
            tex = smooth[n] if n in smooth else texs.get(n or None)
            stored[n] = None if tex is None else _store(tex, Path(scratch) / f'bake_{len(stored)}.npy')
        tile_file = Path(scratch) / f'bake_{tl_lat}_{tl_lon}.pkl'; at = None
        if under:                                              # where a place of this tile (m) lies in the tone map
            np.save(Path(scratch) / 'bake_tone.npy', tone['map']); r0 = tone['res']
            at = dict(map=str(Path(scratch) / 'bake_tone.npy'), x=(tone['m_lon'] / m_lon / r0, ((tl_lon - tone['lon0']) * tone['m_lon'] - tone['e0']) / r0),
                      y=(-tone['m_lat'] / m_lat / r0, (tone['n1'] - (tl_lat - tone['lat0']) * tone['m_lat']) / r0))
        with open(tile_file, 'wb') as f:
            way = (np.array(routes, float)[:, [1, 0, 3, 2]] - np.array([tl_lon, tl_lat] * 2)) * np.array([m_lon, m_lat] * 2) if len(routes) else None
            pickle.dump((placed, {n or None: q for n, q in stored.items()}, at, way), f, pickle.HIGHEST_PROTOCOL)
        squares = [(kx, kn) for kx in range(int(e0 // S), int(e1 // S) + 1) for kn in range(int(n0 // S), int(n1 // S) + 1)]
        names = [f'ground_bake_{tl_lat:+03d}{tl_lon:+04d}_{kx}_{kn}.png' for kx, kn in squares]
        drawn = finish_pool.each(_bake_square, [(str(tile_file), kx * S, kn * S, res, px, str(tex_dir / name))
                                                for (kx, kn), name in zip(squares, names)], least=4)
        for (kx, kn), name, there in zip(squares, names, drawn):
            if not there: continue
            qe0, qn0 = kx * S, kn * S
            pol = pol_writer.write_pol_for_texture(polygons_dir, name, layer_group='taxiways', layer_offset=OVER_PAVEMENT, size_m=S, px=px,
                                                    centre=(tl_lat + (qn0 + S / 2) / m_lat, tl_lon + (qe0 + S / 2) / m_lon))
            # the square, clipped to the tile (squares are aligned with it, so clipping is a rectangle)
            ce0, ce1 = max(qe0, 0.0), min(qe0 + S, m_lon); cn0, cn1 = max(qn0, 0.0), min(qn0 + S, m_lat)
            def pt(e, n):
                return (tl_lon + e / m_lon, tl_lat + n / m_lat, (e - qe0) / S, (n - qn0) / S)
            a, b, c, d = pt(ce0, cn0), pt(ce1, cn0), pt(ce1, cn1), pt(ce0, cn1)
            polys += [{'pol_path': pol, 'points': [a, b, c]}, {'pol_path': pol, 'points': [a, c, d]}]
            n_tex += 1
        if polys:
            out[(tl_lat, tl_lon)] = polys
            log(f'Ground bake: tile {tl_lat:+03d}{tl_lon:+04d}: {len(polys) // 2} texture(s) at {res:g} m/px', 'info')
    log(f'Ground bake: {n_tex} baked ground texture(s) from {len(ground)} blended ground model(s).', 'info')
    return out


ANGLE_NEAR, ANGLE_OWN_M2 = 4, 5000.0      # degrees that count as one direction; pavement in a second direction this large gets its own piece
# Asphalt too (owner 2026-12-31, EFHK: "should have its heading aligned with the runways/taxiways"): X-Plane's has seams along its heading,
# the package's along the strips it was laid in. A half turn is the same; for concrete, whose joints cross, a quarter turn is.
LINES_CLEAR = 1.5


def _tri_angles(E, N, UV, T):
    """whole degrees clockwise from north, 0-89, of the texture's axes on each triangle (255: no texture direction)"""
    X, U = np.stack([E, N], 1)[T], UV[T]
    d1, d2, e1, e2 = X[:, 1] - X[:, 0], X[:, 2] - X[:, 0], U[:, 1] - U[:, 0], U[:, 2] - U[:, 0]
    det = d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0]; ok = np.abs(det) > 1e-3; q = np.where(ok, det, 1)
    ge, gn = (e1[:, 0] * d2[:, 1] - e2[:, 0] * d1[:, 1]) / q, (e2[:, 0] * d1[:, 0] - e1[:, 0] * d2[:, 0]) / q
    ok &= np.hypot(ge, gn) > 1e-6
    return np.where(ok, np.round(np.degrees(np.arctan2(ge, gn))) % 90, 255).astype(np.uint8)


def _runs_along(tex):
    """0 or 1: the texture's lines (an asphalt's seams and streaks) run along u or v; None: neither way clearly"""
    L = _lum(tex[..., :3]); r, c = float(L.mean(1).std()), float(L.mean(0).std())
    return 0 if r > LINES_CLEAR * max(c, 1e-6) and r > .004 else 1 if c > LINES_CLEAR * max(r, 1e-6) and c > .004 else None


def _line_angles(E, N, UV, T, along):
    """whole degrees clockwise from north, 0-179, the texture's lines run on each triangle (255: no direction)"""
    X, U = np.stack([E, N], 1)[T], UV[T]; w = 1 - along          # along u, v stays the same: square to v's slope
    d1, d2, e1, e2 = X[:, 1] - X[:, 0], X[:, 2] - X[:, 0], U[:, 1, w] - U[:, 0, w], U[:, 2, w] - U[:, 0, w]
    det = d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0]; ok = np.abs(det) > 1e-3; q = np.where(ok, det, 1)
    ge, gn = (e1 * d2[:, 1] - e2 * d1[:, 1]) / q, (e2 * d1[:, 0] - e1 * d2[:, 0]) / q
    ok &= np.hypot(ge, gn) > 1e-6
    return np.where(ok, np.round(np.degrees(np.arctan2(ge, gn)) + 90) % 180, 255).astype(np.uint8)


def _fill_angles(ang, X, Y, T, A):
    """the triangles' angles into ang (H, W), pixel coords X right, Y down"""
    H, W = ang.shape
    for (a, b, c), v in zip(T, A):
        xs, ys = X[[a, b, c]], Y[[a, b, c]]
        x0, x1 = max(int(xs.min()), 0), min(int(math.ceil(xs.max())), W - 1); y0, y1 = max(int(ys.min()), 0), min(int(math.ceil(ys.max())), H - 1)
        d = (ys[1] - ys[2]) * (xs[0] - xs[2]) + (xs[2] - xs[1]) * (ys[0] - ys[2])
        if x0 > x1 or y0 > y1 or abs(d) < 1e-9: continue
        gx, gy = np.arange(x0, x1 + 1) + .5, (np.arange(y0, y1 + 1) + .5)[:, None]
        l0 = ((ys[1] - ys[2]) * (gx - xs[2]) + (xs[2] - xs[1]) * (gy - ys[2])) / d
        l1 = ((ys[2] - ys[0]) * (gx - xs[2]) + (xs[0] - xs[2]) * (gy - ys[2])) / d
        ang[y0:y1 + 1, x0:x1 + 1][(l0 >= -1e-6) & (l1 >= -1e-6) & (l0 + l1 <= 1 + 1e-6)] = v


def _directions(values, least, turn=90):
    """the directions (whole degrees under turn) the angles gather at, most first, each with at least this many values"""
    h = np.bincount(values[values < turn], minlength=turn).astype(float); out = []
    while True:
        near = sum(np.roll(h, k) for k in range(-ANGLE_NEAR, ANGLE_NEAR + 1)); k = int(near.argmax())
        if near[k] < max(least, 1): return out
        i = np.arange(k - ANGLE_NEAR, k + ANGLE_NEAR + 1); w = h[i % turn]; best = int(round(float((i * w).sum() / w.sum()))) % turn
        out.append(best); h[i % turn] = 0


SHADE_CODES, SHADE_M, SHADE_MIN_M2 = {3: 27, 4: 31, 5: 35}, 6.0, 3000.0        # labels of darker asphalt; the areas are smoothed this far and this large


def _asphalt_codes(m, lum, res):
    """1 (plain Asphalt) or a label of SHADE_CODES for every pixel, by how light the package's asphalt (mask m) is around it"""
    import ground_materials, pave_trace
    out = np.ones(m.shape, np.uint8)
    if not m.any(): return out
    r = max(1, int(round(SHADE_M / res))); mean = pave_trace.box_blur(np.where(m, lum, 0), r) / np.maximum(pave_trace.box_blur(m, r), 1e-6)
    v = np.clip(np.round(mean), 0, 255).astype(np.uint8); of = {c: k for k, c in SHADE_CODES.items()}
    out[m] = np.array([of.get(ground_materials.mesh_shade(x), 1) for x in range(256)], np.uint8)[v[m]]
    return np.where(m, pave_trace.settle(np.where(m, out, 0).astype(np.uint8), r=2, min_px=int(SHADE_MIN_M2 / res ** 2)), 1).clip(1).astype(np.uint8)


def surface_classifier(ground, placements, tex_roots, scratch, res=1.0, log=print):
    """A coarse top-down render of the ground's BASE materials; returns f(vertices [(lat, lon)]) -> X-Plane surface code
    (2 concrete, 1 asphalt) for the pavement those vertices enclose, or None where the package draws no pavement."""
    texs = _Tex(tex_roots, scratch); order = sorted(ground, key=lambda s: (int(m.group(1)) if (m := re.search(r'LAYER(\d+)', s, re.I)) else 0, s))
    items = [(lat, lon, hdg, mi, P, UV, C, T) for stem in order for (st, lat, lon, hdg) in placements if st == stem
             for mi, P, UV, C, T in ground[stem]
             if mi.get('sheet') or (not is_paint(mi) and material_class(mi) not in ('detail', 'photo'))]
    if not items: return lambda verts: None
    lat0 = sum(i[0] for i in items) / len(items); lon0 = sum(i[1] for i in items) / len(items)
    m_lat, m_lon = geo_transform.metres_per_degree(lat0)
    placed = [(_to_tile(P, lat, lon, hdg, lat0, lon0, m_lat, m_lon), mi, UV, C, T) for lat, lon, hdg, mi, P, UV, C, T in items]
    e0 = min(p[0][0].min() for p in placed); e1 = max(p[0][0].max() for p in placed)
    n0 = min(p[0][1].min() for p in placed); n1 = max(p[0][1].max() for p in placed)
    W, H = int((e1 - e0) / res) + 2, int((n1 - n0) / res) + 2
    # the topmost material class per pixel: 0 none / open ground, 1 asphalt, 2 concrete
    cls = np.zeros((H, W), np.uint8)
    lum = np.zeros((H, W), np.uint8)                       # how light the package's pavement is there
    segs = []                                              # the pavement mesh's own outline edges, for snapping traces
    sheet = np.zeros((H, W), bool)                         # pavement sheets (pavement_sheets)
    ang = np.full((H, W), 255, np.uint8)                   # which way the concrete's texture runs
    lines = np.full((H, W), 255, np.uint8)                 # and the asphalt's
    for (E, N), mi, UV, C, T in placed:
        if mi.get('sheet') or material_class(mi) in ('asphalt', 'concrete'):
            import pave_trace
            segs.append(pave_trace.boundary_edges((E - e0) / res, (n1 - N) / res, T))
        if mi.get('sheet'):
            for light in (False, True):                    # each piece of the sheet is concrete or asphalt as a whole
                if not (mi['light'] == light).any(): continue
                one = np.zeros((H, W, 4), np.float32)
                _raster(one, (E - e0) / res, (n1 - N) / res, mi, texs.get(mi['albedo']), UV, C, T[mi['light'] == light])
                k = (one[..., 3] > .5) & (one[..., :3].max(-1) > SHEET_BLACK)
                sheet |= k; cls[k] = 2 if light else 1; del one
                if light: _fill_angles(ang, (E - e0) / res, (n1 - N) / res, T[mi['light']], _tri_angles(E, N, UV, T[mi['light']]))
            continue
        one = np.zeros((H, W, 4), np.float32)
        _raster(one, (E - e0) / res, (n1 - N) / res, mi, texs.get(mi['albedo']), UV, C, T)
        # a translucent asphalt detail wash (Jetbeam's ASPHALT at ~50 %) tints what is under it; it is no surface of its own
        # a pavement base model's materials are pavement wherever they lie (CYYC: a 40 % asphalt wash)
        th = .05 if is_base_layer(mi) else .75 if material_class(mi) == 'asphalt' else .5
        k = one[..., 3] > th; cls[k] = {'asphalt': 1, 'concrete': 2}.get(material_class(mi), 3)
        lum[k] = np.clip(_lum(one[k, :3]) * 255, 0, 255)
        del one
        if material_class(mi) == 'concrete': _fill_angles(ang, (E - e0) / res, (n1 - N) / res, T, _tri_angles(E, N, UV, T))
        elif material_class(mi) == 'asphalt' and (tex := texs.get(mi['albedo'])) is not None and (along := _runs_along(tex)) is not None:
            _fill_angles(lines, (E - e0) / res, (n1 - N) / res, T, _line_angles(E, N, UV, T, along))
    log(f'Ground bake: pavement type read from the package ground ({W} x {H} px at {res:g} m).', 'info')

    def classify(verts):
        if len(verts) < 3: return None
        la = np.array([v[0] for v in verts]); lo = np.array([v[1] for v in verts])
        x = ((lo - lon0) * m_lon - e0) / res; y = (n1 - (la - lat0) * m_lat) / res
        x0, x1 = max(int(x.min()), 0), min(int(x.max()) + 1, W); y0, y1 = max(int(y.min()), 0), min(int(y.max()) + 1, H)
        if x0 >= x1 or y0 >= y1: return None
        gx, gy = np.meshgrid(np.arange(x0, x1) + .5, np.arange(y0, y1) + .5)
        inside = np.zeros(gx.shape, bool); j = len(x) - 1
        for i in range(len(x)):                                   # even-odd point in polygon
            c = ((y[i] > gy) != (y[j] > gy)) & (gx < (x[j] - x[i]) * (gy - y[i]) / (y[j] - y[i] + 1e-12) + x[i])
            inside ^= c; j = i
        c = cls[y0:y1, x0:x1][inside]
        if c.size == 0 or (c > 0).mean() < .3: return None     # not the package's mesh ground: the caller decides
        return TRANSPARENT_SURFACE      # under the package's mesh ground: its traced pavement (pavement()) stands for it

    traced = {}

    def pavement(exclude=()):
        """The package's own pavement mesh outline as X-Plane pavement: [(surface, outer ring, [holes], texture heading)] in (lat, lon),
        the concrete's joints as the package's texture runs (a second direction gets its own piece, first in the list: drawn on top),
        concrete where the base material is light, asphalt where dark; exclude: [(lat, lon) rings] cut out (runways)."""
        import pave_trace
        key = tuple(tuple((round(float(a), 9), round(float(b), 9)) for a, b in ring) for ring in exclude)
        if key in traced:                                  # asked twice: for msfs_terrain.geojson, then for apt.dat (100 s at KDFW)
            return list(traced[key])
        base = (cls == 1) | (cls == 2)
        for ring in exclude:
            base &= ~_ring_mask(ring)
        conc = pave_trace.box_blur(cls == 2, 2) > .5; codes = _asphalt_codes(base & (cls == 1), lum, res)
        index = pave_trace.EdgeIndex(np.vstack(segs)) if segs else None
        out = []
        # asphalt and concrete side by side: all of the pavement goes to one of them, and the edge between them is traced once
        kind = pave_trace.settle(np.where(base, np.where(conc, 2, codes), 0).astype(np.uint8), r=2, min_px=int(150 / res ** 2))
        pieces = pave_trace.polygons_shared(kind, index, **(dict(tol=0.3 / res, max_d=1.6 / res, loose=1.25 / res) if index is not None else dict(tol=0.6 / res)))
        for label in (1, *SHADE_CODES, 2):
            m = kind == label; surface = SHADE_CODES.get(label, label)
            trace = lambda m: (pave_trace.polygons_snapped(m, index, tol=0.3 / res, max_d=1.6 / res, loose=1.25 / res) if index is not None
                               else pave_trace.polygons(m, tol=0.6 / res))
            least = ANGLE_OWN_M2 / res ** 2; dirs, turn = (ang, 90) if surface == 2 else (lines, 180); ways = _directions(dirs[m], least, turn); whole = []; laid = np.full((H, W), 255, np.uint8) if len(ways) > 1 else None
            for outer, holes in pieces.get(label, ()):
                ring = [_ll(p) for p in outer]; own = ways[:1]
                if laid is not None:
                    k = _ring_mask(ring) & m; own = _directions(dirs[k], 1, turn)[:1]; laid[k] = own[0] if own else 0
                whole.append((surface, ring, [[_ll(p) for p in h] for h in holes], own[0] if own else 0))
            for way in ways if len(ways) > 1 else ():
                near = np.array([v < turn and abs((v - way + turn // 2) % turn - turn // 2) <= ANGLE_NEAR for v in range(256)])
                part = m & near[dirs] & ~near[laid]         # not where the piece under it is laid that way already
                part = pave_trace.clean(part, r=2, min_px=int(least))
                if part.any():
                    out += [(surface, [_ll(p) for p in o], [[_ll(p) for p in h] for h in hs], way) for o, hs in trace(part)]
            out += whole
        log(f'Ground bake: package pavement traced into {len(out)} X-Plane pavement polygon(s).', 'info')
        traced[key] = tuple(out)
        return out

    def _ll(p):
        x, y = p
        return (lat0 + (n1 - y * res) / m_lat, lon0 + (e0 + x * res) / m_lon)

    def _ring_mask(ring):
        la = np.array([v[0] for v in ring]); lo = np.array([v[1] for v in ring])
        x = ((lo - lon0) * m_lon - e0) / res; y = (n1 - (la - lat0) * m_lat) / res
        x0, x1 = max(int(x.min()), 0), min(int(x.max()) + 2, W); y0, y1 = max(int(y.min()), 0), min(int(y.max()) + 2, H)
        mk = np.zeros((H, W), bool)
        if x0 >= x1 or y0 >= y1: return mk
        gx, gy = np.meshgrid(np.arange(x0, x1) + .5, np.arange(y0, y1) + .5)
        ins = np.zeros(gx.shape, bool); j = len(x) - 1
        for i in range(len(x)):
            ins ^= ((y[i] > gy) != (y[j] > gy)) & (gx < (x[j] - x[i]) * (gy - y[i]) / (y[j] - y[i] + 1e-12) + x[i]); j = i
        mk[y0:y1, x0:x1] = ins
        return mk
    if sheet.any():
        def covers(quads):
            """whether the sheets carry the runways themselves (at least 90 % of each)"""
            ms = [_ring_mask(q) for q in quads]
            return all(m.any() and sheet[m].mean() >= .9 for m in ms)
        pavement.covers = covers
    def runway_surface(quad):
        """the X-Plane surface of the package's own mesh ground under a runway it covers (at least 90 %), else None"""
        m = _ring_mask(quad)
        if sheet.any() or not m.any(): return None
        c = cls[m]; paved = (c == 1) | (c == 2)
        x, y = np.array([(v[1] * m_lon, v[0] * m_lat) for v in quad]).T; x, y = x - x[0], y - y[0]
        area = abs(np.dot(x, np.roll(y, 1)) - np.dot(y, np.roll(x, 1))) / 2 / res ** 2                # the runway may run on past the ground
        if paved.sum() < .9 * max(len(c), area): return None
        if (c == 2).sum() > (c == 1).sum(): return 2
        import ground_materials
        return ground_materials.mesh_shade(float(lum[m][c == 1].mean()))
    pavement.runway_surface = runway_surface
    classify.pavement = pavement

    def tone():
        """the plain brightness of the package's asphalt around every pixel (0: none), one value for each X-Plane surface that stands for it"""
        m = cls == 1; codes = _asphalt_codes(m, lum, res); ref = np.zeros((H, W), np.uint8)
        for k in np.unique(codes[m]): q = m & (codes == k); ref[q] = int(np.median(lum[q]))
        return dict(map=ref, lat0=lat0, lon0=lon0, m_lat=m_lat, m_lon=m_lon, e0=e0, n1=n1, res=res)
    classify.tone = tone
    return classify


# -------------------------------------------------- package markings ---
MARK_RE = re.compile(r'mark|number|letter|legend', re.I)
MARKS_MIN_M2 = 2000.0


def paints_markings(model_files):
    """m2 of flat ground markings (numbers, legends, stand boxes) the package models itself. Where it does, the gateway airport's
    painted stand numbers and location signs are a second, displaced copy (LSGG stand 83: 1 m beside the package's own)."""
    total = 0.0
    for f in model_files:
        try:
            js, _ = _load_glb(f)
            if not any(MARK_RE.search(m.get('name') or '') for m in js.get('materials', [])): continue
            prims = primitives(f)
        except Exception:
            continue
        for mi, P, UV, C, T in prims:
            if not MARK_RE.search(mi['name'] or ''): continue
            a = P[T[:, 1]] - P[T[:, 0]]; b = P[T[:, 2]] - P[T[:, 0]]; n = np.cross(a, b)
            flat = (np.abs(n[:, 1]) > .95 * np.linalg.norm(n, axis=1)) & (np.abs(P[T][:, :, 1]).max(1) < FLAT_M)
            total += .5 * float(np.abs(n[flat, 1]).sum())
    return total


# --------------------------------------------------- pavement sheets ---
# Jetstream LSGG bakes its aprons, taxiways and runway into opaque grey photo sheets (jsd_lsgg_gr_1..7, 8-14 cm per pixel) under
# names that say nothing. Drawn as they are they bury X-Plane's pavement: no rain, snow or puddles, and a blur close up. Owner
# (LSGG, 2026-12-18): X-Plane's pavement is always to be seen under the overlays. So the sheets' outline becomes X-Plane pavement
# and each sheet becomes a see-through layer of what differs from plain pavement: tyre marks, stains, joints, patches.
SHEET_MIN_M2 = 20000.0
SHEET_BLACK = 8 / 255             # the atlas gutter
SHEET_CONCRETE_LUM = .6           # sRGB brightness: LSGG's concrete .69-.77, its asphalt .52
SHEET_DARK_MAX, SHEET_LIGHT_MAX = .8, .35


def _lum(rgb): return rgb[..., 0] * .2126 + rgb[..., 1] * .7152 + rgb[..., 2] * .0722


def _light_pieces(tex, UV, T, area):
    """per triangle: whether its piece of the sheet (connected triangles) is concrete (bright) by the median over the piece. One
    answer per piece, so a tyre-black strip stays concrete and the pavement changes only where the package's pieces do."""
    from draped_merge import _vertex_components
    comp = np.asarray(_vertex_components(len(UV), T.reshape(-1)))[T[:, 0]]
    h, w = tex.shape[:2]; out = np.zeros(len(T), bool); rng = np.random.default_rng(0)
    for c in np.unique(comp):
        k = np.nonzero(comp == c)[0]; n = 600
        pr = area[k] / area[k].sum() if area[k].sum() > 0 else None
        t = T[rng.choice(k, n, p=pr)]; r = rng.random((n, 2)); s = np.sqrt(r[:, :1])
        uv = (np.concatenate([1 - s, s * (1 - r[:, 1:]), s * r[:, 1:]], 1)[:, :, None] * UV[t]).sum(1)
        L = _lum(tex[(uv[:, 1] % 1 * h).astype(int) % h, (uv[:, 0] % 1 * w).astype(int) % w, :3])
        L = L[L > SHEET_BLACK]
        out[k] = len(L) > 0 and np.median(L) > SHEET_CONCRETE_LUM
    return out


def _uv_light(prims, size=1024):
    """(size, size) mask of the texture's parts that concrete pieces use"""
    from PIL import ImageDraw
    im = Image.new('L', (size, size), 0); d = ImageDraw.Draw(im)
    for UV, T, li in prims:
        for t in T[li]: d.polygon([(float(u) * size, float(v) * size) for u, v in UV[t]], fill=255, outline=255)
    return np.asarray(im) > 0


def _sheet_kind(tex, UV, T, area):
    """'sheet': opaque grey pavement; 'wash': an even grey see-through film over pavement; None: anything else (aerial photos
    hold grass, roofs and cars: LSGG's airport, road and landside photos are 2-40 % green, its pavement sheets under 1 %)."""
    rng = np.random.default_rng(0); n = 20000
    t = T[rng.choice(len(T), n, p=area / area.sum())]; r = rng.random((n, 2)); s = np.sqrt(r[:, :1])
    w = np.concatenate([1 - s, s * (1 - r[:, 1:]), s * r[:, 1:]], 1)
    uv = (w[:, :, None] * UV[t]).sum(1)
    h, wd = tex.shape[:2]
    c = tex[(uv[:, 1] % 1 * h).astype(int) % h, (uv[:, 0] % 1 * wd).astype(int) % wd] * 255
    rgb, al = c[:, :3], c[:, 3]
    k = al > 20
    if k.mean() < .95: return None
    rgb = rgb[k]
    green = ((rgb[:, 1] > rgb[:, 0] + 3) & (rgb[:, 1] > rgb[:, 2] + 8)).mean()
    if green > .015 or np.percentile(np.ptp(rgb, 1), 90) > 20: return None
    if (al > 127).mean() >= .95:
        return 'sheet' if (rgb.max(1) < 8).mean() <= .02 and 60 <= np.median(_lum(rgb)) <= 230 else None
    return 'wash' if np.percentile(al, 95) < 160 and al.std() < 30 else None


def pavement_sheets(model_files, texs):
    """{model stem: primitives} of the flat ground layers holding pavement sheets or washes, marked mi['sheet'] / mi['wash']"""
    out = {}
    for f in model_files:
        prims = layer_model(f)
        if not prims: continue
        hit = False
        for mi, P, UV, C, T in prims:
            if is_paint(mi) or not mi['albedo'] or material_class(mi) in ('photo', 'ground'): continue
            a = P[T[:, 1]] - P[T[:, 0]]; b = P[T[:, 2]] - P[T[:, 0]]
            area = .5 * np.abs(a[:, 0] * b[:, 2] - a[:, 2] * b[:, 0])
            if area.sum() < SHEET_MIN_M2: continue
            tex = texs.get(mi['albedo'])
            kind = _sheet_kind(tex, UV, T, area) if tex is not None else None
            if kind: mi[kind] = hit = True
            if kind == 'sheet': mi['light'] = _light_pieces(tex, UV, T, area)
        if hit: out[Path(f).stem] = prims
    return out if any(mi.get('sheet') for pr in out.values() for mi, *_ in pr) else {}


def wear_layer(rgba, tone, light):
    """A pavement sheet as a see-through layer: black where darker than plain pavement, white where lighter, clear where equal.
    tone: {True: concrete, False: asphalt} plain brightness (sRGB 0..1); light: square mask of the concrete parts"""
    a = rgba.astype(np.float32) / 255; L = _lum(a)
    valid = (a[..., 3] > .5) & (a[..., :3].max(-1) > SHEET_BLACK)
    n = light.shape[0]; H, W = L.shape
    light = light[np.arange(H) * n // H][:, np.arange(W) * n // W]
    ref = np.where(light, tone[True], tone[False]).astype(np.float32)
    dark = np.clip((ref - L) / ref, 0, SHEET_DARK_MAX); lite = np.clip((L - ref) / (1 - ref), 0, SHEET_LIGHT_MAX)
    al = np.where(L < ref, dark, lite) * valid
    out = np.zeros(rgba.shape, np.uint8)
    out[..., :3] = np.where(L < ref, 0, 255)[..., None]; out[..., 3] = (al * 255 + .5).astype(np.uint8)
    return out


JOINT_RE = re.compile(r'(conc|cement).*(tile|joint|slab|seam)|(tile|joint|slab|seam).*(conc|cement)', re.I)
JOINT_MAX_OPAQUE = .1             # LSGG's slab-joint cut-outs are 3 % lines, 97 % holes


def drop_slab_joints(dsf_tiles, stems, obj_dir, log=print):
    """Leave out a package's concrete slab-joint layer (a cut-out that is almost all holes) where X-Plane's concrete lies under
    it: that texture has its own joints, and the two grids cross (owner, LSGG 2026-12-18)."""
    drop = set()
    for o in stems:
        sc = mesh_ir.sidecar_path_for(Path(obj_dir) / f'{o}.obj')
        if not sc.exists(): continue
        ir = mesh_ir.load(sc); f = getattr(ir, 'texture_opaque_frac', None)
        if ir.draped and ir.alpha_mode == 'MASK' and f is not None and f < JOINT_MAX_OPAQUE and JOINT_RE.search(Path(ir.texture or '').name):
            drop.add(o)
    n = 0
    for k, entries in dsf_tiles.items():
        keep = [e for e in entries if e.get('name') not in drop]; n += len(entries) - len(keep); dsf_tiles[k] = keep
    if n: log(f'Pavement sheets: {n} concrete slab-joint layer(s) left out, X-Plane concrete draws its own joints.', 'info')
    return n


def _see_through(sheets, converted_stems_map, obj_dir, tex_dir, log):
    """Give the converted OBJs of the sheets their see-through texture, and sheets and washes the wear band."""
    import dataclasses
    obj_dir, tex_dir = Path(obj_dir), Path(tex_dir)
    key = lambda p: Path(p).name.split('.')[0].lower()
    uses = {}                                       # texture -> its (UV, T, concrete?) uses
    for prims in sheets.values():
        for mi, P, UV, C, T in prims:
            if mi.get('sheet'): uses.setdefault(key(mi['albedo']), []).append((UV, T, mi['light']))
    wash = {key(mi['albedo']) for pr in sheets.values() for mi, *_ in pr if mi.get('wash')}
    irs = []
    for st in sheets:
        for o in converted_stems_map.get(st, []):
            sc = mesh_ir.sidecar_path_for(obj_dir / f'{o}.obj')
            if not sc.exists(): continue
            ir = mesh_ir.load(sc)
            if ir.draped and ir.texture: irs.append((o, sc, ir, next((k for k in sorted(uses, key=len, reverse=True) if key(ir.texture).startswith(k)), None)))
    read = lambda ir: np.asarray(Image.open((obj_dir / ir.texture).resolve()).convert('RGBA'))
    pool = []
    for _o, _s, ir, k in irs:
        if k:
            s = read(ir)[::16, ::16].astype(np.float32) / 255
            pool.append(_lum(s)[(s[..., 3] > .5) & (s[..., :3].max(-1) > SHEET_BLACK)])
    if not pool: return 0
    L = np.concatenate(pool); hi = L > SHEET_CONCRETE_LUM
    tone = {True: float(np.median(L[hi])) if hi.any() else .75, False: float(np.median(L[~hi & (L > .3)])) if (~hi & (L > .3)).any() else .5}
    n = 0
    for o, sc, ir, k in irs:
        if k:
            im = read(ir); name = f'{Path(ir.texture).stem}_xpwear.png'
            if not (tex_dir / name).exists():
                Image.fromarray(wear_layer(im, tone, _uv_light(uses[k])), 'RGBA').save(tex_dir / name, compress_level=3)
            ir = dataclasses.replace(ir, texture=f'../textures/{name}', texture_lit=None, texture_normal=None, alpha_mode='BLEND',
                                     authored_alpha_mode='BLEND', texture_opaque_frac=None, ground_role='wear')
        elif key(ir.texture) in wash:
            ir = dataclasses.replace(ir, ground_role='wear')
        else: continue
        mesh_ir.write_obj8(ir, obj_dir / f'{o}.obj'); mesh_ir.save(ir, sc); n += 1
    log(f'Pavement sheets: {len(uses)} opaque pavement texture(s) made see-through wear over X-Plane pavement '
        f'(plain concrete {tone[True]:.2f}, asphalt {tone[False]:.2f}).', 'info')
    return n


CONCRETE_LUM = 0.33
TRANSPARENT_SURFACE = 15


# ------------------------------------------------- per-tile draped OBJs ---
def split_cross_tile(dsf_tiles, obj_dir, log=print):
    """Copy the part of every draped ground OBJ that reaches into another DSF tile into that tile, as its own OBJ anchored inside it."""
    obj_dir = Path(obj_dir); added = 0
    for (tl, tn), entries in list(dsf_tiles.items()):
        for e in list(entries):
            if e.get('library_path') or abs(e.get('agl', 0.0)) >= 0.01 or not e.get('name'): continue
            sc = mesh_ir.sidecar_path_for(obj_dir / f"{e['name']}.obj")
            if not sc.exists(): continue
            try:
                ir = mesh_ir.load(sc)
            except Exception:
                continue
            if not ir.draped or not len(ir.positions): continue
            m_lat, m_lon = geo_transform.metres_per_degree(e['lat'])
            h = math.radians(e['hdg']); lx, lz = ir.positions[:, 0], ir.positions[:, 2]
            rx = lx * math.cos(h) - lz * math.sin(h); rz = lx * math.sin(h) + lz * math.cos(h)
            lat = e['lat'] - rz / m_lat; lon = e['lon'] + rx / m_lon
            TL, TN = np.floor(lat).astype(int), np.floor(lon).astype(int)
            tris = ir.indices.reshape(-1, 3)
            for (a, b) in {(int(x), int(y)) for x, y in zip(TL, TN)} - {(tl, tn)}:
                inside = ((TL == a) & (TN == b))[tris].any(1)
                if not inside.any(): continue
                # new anchor: the nearest point inside tile (a, b), 1 m in from its edge
                na = min(max(e['lat'], a + 1e-5), a + 1 - 1e-5); no = min(max(e['lon'], b + 1e-5), b + 1 - 1e-5)
                dx, dz = geo_transform.latlon_offset_to_local(e['lat'], e['lon'], e['hdg'], na, no)
                used = np.unique(tris[inside]); remap = -np.ones(len(ir.positions), np.int64); remap[used] = np.arange(len(used))
                pos = ir.positions[used].copy(); pos[:, 0] -= dx; pos[:, 2] -= dz
                import dataclasses
                stem = f"{e['name']}__t{a:+03d}{b:+04d}"
                nir = dataclasses.replace(ir, name=stem, positions=pos, normals=ir.normals[used], uvs=ir.uvs[used],
                                          indices=remap[tris[inside]].reshape(-1))
                mesh_ir.write_obj8(nir, obj_dir / f'{stem}.obj'); mesh_ir.save(nir, mesh_ir.sidecar_path_for(obj_dir / f'{stem}.obj'))
                dsf_tiles.setdefault((a, b), []).append(dict(e, name=stem, lat=na, lon=no)); added += 1
    if added: log(f'Draped ground split at DSF tile edges: {added} piece(s) copied into the neighbouring tile.', 'info')
    return added


# ------------------------------------------------------------ pipeline ---
GROUND_MIN_M2 = 25.0      # a flat blended model smaller than this is a prop


def _plan_area(prims):
    """m2 of a model seen from above. KMRY's wheel chocks passed for the airport's mesh ground: its 1102 painted lines, every taxi
    line and stand marking of it, were then left out as drawn by that ground (owner 2026-12-21: "looks pretty plain")"""
    total = 0.0
    for _mi, P, _uv, _c, T in prims:
        a, b = P[T[:, 1]] - P[T[:, 0]], P[T[:, 2]] - P[T[:, 0]]
        total += .5 * float(np.abs(a[:, 0] * b[:, 2] - a[:, 2] * b[:, 0]).sum())
    return total


def run(model_files, all_placements, resolve_stem, converted_stems_map, dsf_tiles, obj_dir, tex_dir, pkg_roots,
        polygons_dir, scratch, res=0.15, log=print, mode='overlay', layout=None):
    """Bake the blended ground layers, drop their converted non-paint OBJs, split paint per tile.
    mode 'overlay': base pavement materials left out (X-Plane pavement under it), 'full': everything baked.
    Returns ({(tile_lat, tile_lon): [polygons]} to add to the DSF, surface classifier or None)."""
    overlay = mode == 'overlay'
    ground, layers, rest, stains = {}, {}, {}, {}
    for f in model_files:
        prims = ground_model(f)
        if prims and _plan_area(prims) < GROUND_MIN_M2:
            continue
        if prims:
            ground[Path(f).stem] = prims
        elif overlay and (prims := layer_model(f)):
            (layers if any(is_base(mi) for mi, *_ in prims if not is_paint(mi)) else rest)[Path(f).stem] = prims
        elif (prims := stain_sheet(f)):
            stains[Path(f).stem] = prims
    if ground or layers: ground.update(stains)             # with no mesh ground of the package there is no bake for them to join
    if not ground and not layers:
        sheets = pavement_sheets(model_files, _Tex(pkg_roots, scratch)) if overlay else {}
        if not sheets:
            split_cross_tile(dsf_tiles, obj_dir, log); return {}, None
        pl = [(st, p['lat'], p['lon'], p['hdg']) for p in all_placements if (st := resolve_stem(p)) in sheets]
        only = {st: [x for x in pr if x[0].get('sheet')] for st, pr in sheets.items()}
        classify = surface_classifier(only, pl, pkg_roots, scratch, log=log)
        if hasattr(classify, 'pavement'):
            _see_through(sheets, converted_stems_map, obj_dir, tex_dir, log)
            drop_slab_joints(dsf_tiles, {o for st in {resolve_stem(p) for p in all_placements} for o in converted_stems_map.get(st, [])},
                             obj_dir, log)
        split_cross_tile(dsf_tiles, obj_dir, log)
        return {}, classify if hasattr(classify, 'pavement') else None
    if ground:
        log(f'Ground bake: {len(ground)} blended ground model(s): ' + ', '.join(sorted(ground)[:8]) + (' ...' if len(ground) > 8 else ''), 'info')
    if layers:
        log(f'Ground layers: {len(layers)} texture-blended ground layer(s) with pavement or photo materials: '
            + ', '.join(sorted(layers)[:8]) + (' ...' if len(layers) > 8 else '')
            + '. Their pavement and photo materials give way to X-Plane pavement and terrain; their detail stays draped.', 'info')
    under = set()
    if layers:
        both = {**layers, **rest}; solid = solid_layers(both, _Tex(pkg_roots, scratch))
        if solid:
            layers.update({st: rest[st] for st in solid if st in rest})
            under = hidden_layers(both, [(st, p['lat'], p['lon'], p['hdg']) for p in all_placements if (st := resolve_stem(p)) in both])
            layers.update({st: rest[st] for st, _ in under if st in rest})
            names = sorted({mi['name'] for st in solid for mi, *_ in both[st] if mi.get('solid')})
            log(f'Ground layers: {len(names)} nearly solid blended pavement material(s) give way to X-Plane pavement too ({", ".join(names)[:200]})'
                + (f', with {len(under)} the package draws under them ({", ".join(sorted(n for _, n in under))[:200]}).' if under else '.'), 'info')
    pl = []
    for p in all_placements:
        st = resolve_stem(p)
        if st in ground or st in layers: pl.append((st, p['lat'], p['lon'], p['hdg']))
    classify = surface_classifier({**ground, **layers}, pl, pkg_roots, scratch, log=log) if overlay else None
    polys = bake(ground, [x for x in pl if x[0] in ground], pkg_roots, tex_dir, polygons_dir, scratch, res=res, log=log,
                 skip=is_base if overlay else None, last=stains, tone=classify.tone() if hasattr(classify, 'tone') else None,
                 routes=taxi_routes(layout)) if ground else {}
    # the converted OBJs of what the bake or X-Plane now draws come out of the DSF: every non-paint material of a blended
    # ground model (baked), the pavement and photo materials of a texture-blended layer (X-Plane pavement and terrain)
    def tex_of(mi): return Path(mi['albedo']).name.split('.')[0].lower()
    gone = {st: {tex_of(mi) for mi, *_ in g if not is_paint(mi) and mi['albedo']} for st, g in ground.items()}
    gone.update({st: {tex_of(mi) for mi, *_ in g if not is_paint(mi) and (is_base(mi) or (st, mi['name']) in under) and mi['albedo']} for st, g in layers.items()})
    drop = set()
    for st, texs in gone.items():
        for o in converted_stems_map.get(st, []):
            sc = mesh_ir.sidecar_path_for(Path(obj_dir) / f'{o}.obj')
            try:
                ir = mesh_ir.load(sc)
            except Exception:
                continue
            t = Path(ir.texture or '').name.split('.')[0].lower()
            if any(t.startswith(b) for b in texs): drop.add(o)
    n = 0
    for k, entries in dsf_tiles.items():
        keep = [e for e in entries if e.get('name') not in drop]; n += len(entries) - len(keep); dsf_tiles[k] = keep
    log(f'Ground bake: {n} converted draped object(s) replaced by the bake or by X-Plane pavement and terrain.', 'info')
    split_cross_tile(dsf_tiles, obj_dir, log)
    return polys, classify


# ------------------------------------------------------- bridge decks ---
DECK_NY, DECK_DY, DECK_RES, DECK_PX = 0.85, 0.2, 0.04, 4096


def _decal_names(js):
    return {m.get('name'): m.get('extensions', {}).get('ASOBO_material_draw_order', {}).get('drawOrderOffset', 0)
            for m in js.get('materials', []) if 'ASOBO_material_geometry_decal' in m.get('extensions', {})}


def _invisible(js):
    return {m.get('name') for m in js.get('materials', []) if 'ASOBO_material_invisible' in m.get('extensions', {})}


def _obj_tris(path):
    V, I = [], []
    for l in Path(path).read_text(errors='replace').splitlines():
        w = l.split()
        if w[:1] == ['VT']: V.append([float(x) for x in w[1:9]])
        elif w[:1] in (['IDX10'], ['IDX']): I += [int(x) for x in w[1:]]
    if not V or len(I) < 3: return None, None
    return np.array(V), np.array(I[:len(I) - len(I) % 3]).reshape(-1, 3)


def decal_decks(model_files, all_placements, resolve_stem, converted_stems_map, dsf_tiles, obj_dir, tex_dir, pkg_roots,
                scratch, log=print):
    """Owner (KPHX, 2026-12-16): paint that MSFS lays on a raised surface with geometry decals (a taxiway bridge's
    concrete, grime and taxi lines; roof grime) belongs to that surface. The converter drops such decals (they float
    above the file's ground, like projector quads). Here every up-facing surface a decal lies on is rendered top down
    with its decals, in MSFS draw order, into one texture, and a copy of those faces carrying it is written as
    '<model>_deckpaint' with the model's own placement: it moves with the model and cannot float or sink.
    Returns the number of models painted."""
    obj_dir, tex_dir = Path(obj_dir), Path(tex_dir)
    by_stem = {Path(f).stem: f for f in model_files}
    from mesh_convert import stand_ins; from mesh_convert.convert import clean_texture_stem
    texs = _Tex(pkg_roots, scratch); n = 0; done = {}
    for p in all_placements:
        st = resolve_stem(p)
        if st not in by_stem: continue
        if st not in done:
            done[st] = None
            try:
                js, _ = _load_glb(by_stem[st]); dec = _decal_names(js)
            except Exception:
                continue
            if not dec: continue
            prims = [x for x in primitives(by_stem[st]) if x[0]['name'] not in _invisible(js)]
            # only the decals the converter dropped (it keeps the ones it can place, e.g. shadow decals)
            kept = {o.lower() for o in converted_stems_map.get(st, [])}
            tag = lambda nm: re.sub(r'[^A-Za-z0-9]+', '_', nm or '').strip('_').lower()
            dprims = [x for x in prims if x[0]['name'] in dec and not any(o.endswith(tag(x[0]['name'])) for o in kept)]
            # a decal whose picture is in MSFS, not in the package, is unknown: it painted KMRY's roofs white
            dprims = [x for x in dprims if not x[0]['albedo'] or texs.get(x[0]['albedo']) is not None]
            if not dprims: continue
            ymin = min(float(P[T][:, :, 1].min()) for _, P, _, _, T in prims)
            dh = np.unique(np.round(np.concatenate([P[T][:, :, 1].mean(1) for _, P, _, _, T in dprims]), 1))
            dh = dh[dh > ymin + 1.0]                                  # decals on the ground are the ground bake's
            if not len(dh): continue
            # the surfaces the decals lie on: up-facing faces of the model's other materials at a decal's height
            targets = []
            for mi, P, UV, C, T in prims:
                if mi['name'] in dec: continue
                nrm = np.cross(P[T[:, 1]] - P[T[:, 0]], P[T[:, 2]] - P[T[:, 0]])
                ny = nrm[:, 1] / np.maximum(np.linalg.norm(nrm, axis=1), 1e-9)
                y = P[T][:, :, 1].mean(1)
                k = (np.abs(ny) > DECK_NY) & (np.abs(y[:, None] - dh[None, :]).min(1) < DECK_DY)
                if k.any(): targets.append((mi, P, UV, C, T[k]))
            if not targets: continue
            # OBJ frame = (-x, y, -z) of glTF, plus whatever offset the converter applied: measured on a converted part
            off = np.zeros(3)
            for o in converted_stems_map.get(st, []):
                tag = re.sub(r'[^A-Za-z0-9]+', '_', targets[0][0]['name']).strip('_')
                if not o.endswith(tag): continue
                V, _ = _obj_tris(obj_dir / f'{o}.obj')
                if V is None: break
                # each piece of the material has vertices of its own
                G = np.concatenate([P[np.unique(T)] for mi, P, UV, C, T in prims if mi['name'] == targets[0][0]['name']]) * (-1, 1, -1)
                off = V[:, :3].min(0) - G.min(0)
                break
            X = np.concatenate([-P[np.unique(T), 0] for _, P, _, _, T in targets]); Z = np.concatenate([-P[np.unique(T), 2] for _, P, _, _, T in targets])
            x0, x1, z0, z1 = X.min(), X.max(), Z.min(), Z.max()
            res = max(DECK_RES, max(x1 - x0, z1 - z0) / DECK_PX)
            W, H = int((x1 - x0) / res) + 1, int((z1 - z0) / res) + 1
            cv = np.zeros((H, W, 4), np.float32)
            order = targets + sorted(dprims, key=lambda d: dec.get(d[0]['name'], 0))
            for mi, P, UV, C, T in order:
                tex = texs.get(mi['albedo'])
                if tex is None and mi['albedo']: tex = np.asarray(stand_ins.colour(clean_texture_stem(mi['albedo'])), np.float32) / 255.0
                _raster(cv, (-P[:, 0] - x0) / res, (-P[:, 2] - z0) / res, mi, tex, UV, C, T)
            if cv[..., 3].max() <= 0.004: continue
            tw, th = 1 << max(3, (W - 1).bit_length()), 1 << max(3, (H - 1).bit_length())
            img = np.zeros((th, tw, 4), np.float32); img[:H, :W] = cv
            base = (converted_stems_map.get(st) or [st])[0]
            base = re.match(r'(.*_[0-9a-f]{32})', base).group(1) if re.match(r'(.*_[0-9a-f]{32})', base) else st
            tname = f'{base}_deckpaint.png'
            Image.fromarray((np.clip(img, 0, 1) * 255 + .5).astype(np.uint8), 'RGBA').save(tex_dir / tname, compress_level=3)
            vt, idx = [], []
            for mi, P, UV, C, T in targets:
                for t in T:
                    for v in t:
                        x, y, z = -P[v, 0] + off[0], P[v, 1] + off[1], -P[v, 2] + off[2]
                        vt.append('VT %.4f %.4f %.4f 0 1 0 %.6f %.6f' % (x, y, z, (-P[v, 0] - x0) / res / tw, 1.0 - (-P[v, 2] - z0) / res / th))
                        idx.append(len(idx))
            lines = ['I', '800', 'OBJ', '', f'TEXTURE ../textures/{tname}', f'POINT_COUNTS {len(vt)} 0 0 {len(idx)}', ''] + vt + ['']
            lines += ['IDX10 ' + ' '.join(map(str, idx[k:k + 10])) for k in range(0, len(idx) - len(idx) % 10, 10)]
            lines += [f'IDX {i}' for i in idx[len(idx) - len(idx) % 10:]]
            lines += ['', 'ATTR_poly_os 2', 'ATTR_no_shadow', 'ATTR_no_cull', f'TRIS 0 {len(idx)}', '']
            (obj_dir / f'{base}_deckpaint.obj').write_text('\n'.join(lines))
            done[st] = f'{base}_deckpaint'; n += 1
            log(f'Decal decks: {st}: {len(idx) // 3} surface face(s) with {sum(len(d[4]) for d in dprims)} decal triangle(s) baked at {res:.2f} m/px.', 'info')
        name = done.get(st)
        if not name: continue
        parts = set(converted_stems_map.get(st, []))
        for key, entries in dsf_tiles.items():
            host = next((e for e in entries if e.get('name') in parts and abs(e['lat'] - p['lat']) < 1e-7
                         and abs(e['lon'] - p['lon']) < 1e-7), None)
            if host:
                entries.append(dict(host, name=name)); break
    log(f'Decal decks: {n} model(s) with decals on raised surfaces painted as part of the model.', 'info')
    return n
