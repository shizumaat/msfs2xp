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
import json, math, os, re, struct
from pathlib import Path

import numpy as np
from PIL import Image

import geo_transform
import pol_writer
from mesh_convert import mesh_ir

PAINT_RE = re.compile(r'mark|paint|stripe|redline|gr_lines|sign|number|letter|arrow', re.I)
TINT = os.environ.get('MSFS2XP_GROUND_TINT', '0') == '1'   # vertex RGB as a tint: off -- KPHX aprons then turn blue,
                                                           # unlike the MSFS shots; vertex ALPHA is the blend that matters
FLAT_M = 0.6            # a ground model's vertical spread (m)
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
                      albedo=_image(js, p.get('baseColorTexture')), factor=p.get('baseColorFactor', [1, 1, 1, 1]))
            out.append((mi, P, UV, C.astype(np.float32), T))
    return out


def is_paint(mi): return bool(PAINT_RE.search(mi['name'] or '')) or mi['mode'] == 'MASK'


# Overlay mode (default): X-Plane's own pavement (apt.dat, with its close-up detail, rain, puddles and snow) carries the base
# look, so the materials that ARE the pavement are left out of the bake and only grime, stains, cracks, wear and roads are
# draped on top. A base material: an opaque one (except roads), or one named/textured as the pavement itself.
# A material is one of: concrete or asphalt pavement (X-Plane draws it), open ground (gravel, dirt: stays in the bake,
# and cuts the pavement under it), or a detail layer (grime, cracks, roads, lines: stays in the bake).
CONCRETE_RE = re.compile(r'concrete ?(tile|base)|cement|pmdetail2', re.I)
ASPHALT_RE = re.compile(r'^asphalt( dark)?$|asphalt ?detail(dark)?(?!.*crack)|tarmac', re.I)
GROUND_RE = re.compile(r'groundbase|gravel|dirt|sand|soil|grass', re.I)
ROAD_RE = re.compile(r'road', re.I)


def material_class(mi):
    n, t = mi['name'] or '', Path(mi['albedo'] or '').name.split('.')[0]
    if ROAD_RE.search(n) or ROAD_RE.search(t): return 'detail'
    for cls, rx in (('ground', GROUND_RE), ('concrete', CONCRETE_RE), ('asphalt', ASPHALT_RE)):
        if rx.search(n) or rx.search(t): return cls
    return 'detail'


def is_base(mi):
    return material_class(mi) in ('concrete', 'asphalt')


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
    return (tex[y0, x0] * (1 - fx) + tex[y0, x1] * fx) * (1 - fy) + (tex[y1, x0] * (1 - fx) + tex[y1, x1] * fx) * fy


def _raster(cv, X, Y, mi, tex, UV, C, T):
    """composite triangles (pixel coords X right, Y down) into cv (H, W, 4 straight alpha)"""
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
        rgb = np.clip(s[:, :3] * fac[:3] * (col[:, :3] if TINT else 1.0), 0, 1)
        if mi['mode'] == 'OPAQUE': al = np.ones(len(uv), np.float32)
        elif mi['mode'] == 'MASK': al = (s[:, 3] * col[:, 3] >= mi['cutoff']).astype(np.float32)
        else: al = np.clip(s[:, 3] * fac[3] * col[:, 3], 0, 1)
        yy, xx = np.nonzero(m); yy += y0; xx += x0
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


def bake(ground, placements, tex_roots, tex_dir, polygons_dir, scratch, res=0.15, px=2048, log=print, skip=None):
    """ground: {model stem: primitives}; placements: [(stem, lat, lon, hdg)].
    Writes textures and .pol files; returns {(tile_lat, tile_lon): [DSF polygon dicts]}"""
    tex_dir, polygons_dir = Path(tex_dir), Path(polygons_dir)
    texs = _Tex(tex_roots, scratch); S = res * px; out = {}
    order = sorted(ground, key=lambda s: (int(m.group(1)) if (m := re.search(r'LAYER(\d+)', s, re.I)) else 0, s))
    # every (layer, material) that gets baked, placed in world terms
    items = []
    for stem in order:
        for (st, lat, lon, hdg) in placements:
            if st != stem: continue
            for mi, P, UV, C, T in ground[stem]:
                if is_paint(mi) or (skip is not None and skip(mi)): continue
                items.append((lat, lon, hdg, mi, P, UV, C, T))
    if not items: return out
    tiles = {}
    for it in items:
        lat, lon = it[0], it[1]
        for tl in {(math.floor(lat), math.floor(lon))} | {(math.floor(lat) + a, math.floor(lon) + b) for a in (-1, 0, 1) for b in (-1, 0, 1)}:
            tiles.setdefault(tl, None)
    n_tex = 0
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
        for kx in range(int(e0 // S), int(e1 // S) + 1):
            for kn in range(int(n0 // S), int(n1 // S) + 1):
                qe0, qn0 = kx * S, kn * S
                cv = np.zeros((px, px, 4), np.float32)
                for E, N, mi, UV, C, T in placed:
                    TE, TN = E[T], N[T]
                    keep = (TE.max(1) >= qe0) & (TE.min(1) <= qe0 + S) & (TN.max(1) >= qn0) & (TN.min(1) <= qn0 + S)
                    if keep.any():
                        _raster(cv, (E - qe0) / res, (qn0 + S - N) / res, mi, texs.get(mi['albedo']), UV, C, T[keep])
                if cv[..., 3].max() <= 0.004: continue
                name = f'ground_bake_{tl_lat:+03d}{tl_lon:+04d}_{kx}_{kn}.png'
                Image.fromarray((np.clip(cv, 0, 1) * 255 + .5).astype(np.uint8), 'RGBA').save(tex_dir / name)
                pol = pol_writer.write_pol_for_texture(polygons_dir, name, layer_group='taxiways')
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


def surface_classifier(ground, placements, tex_roots, scratch, res=1.0, log=print):
    """A coarse top-down render of the ground's BASE materials; returns f(vertices [(lat, lon)]) -> X-Plane surface code
    (2 concrete, 1 asphalt) for the pavement those vertices enclose, or None where the package draws no pavement."""
    texs = _Tex(tex_roots, scratch); order = sorted(ground, key=lambda s: (int(m.group(1)) if (m := re.search(r'LAYER(\d+)', s, re.I)) else 0, s))
    items = [(lat, lon, hdg, mi, P, UV, C, T) for stem in order for (st, lat, lon, hdg) in placements if st == stem
             for mi, P, UV, C, T in ground[stem] if not is_paint(mi) and material_class(mi) != 'detail']
    if not items: return lambda verts: None
    lat0 = sum(i[0] for i in items) / len(items); lon0 = sum(i[1] for i in items) / len(items)
    m_lat, m_lon = geo_transform.metres_per_degree(lat0)
    placed = [(_to_tile(P, lat, lon, hdg, lat0, lon0, m_lat, m_lon), mi, UV, C, T) for lat, lon, hdg, mi, P, UV, C, T in items]
    e0 = min(p[0][0].min() for p in placed); e1 = max(p[0][0].max() for p in placed)
    n0 = min(p[0][1].min() for p in placed); n1 = max(p[0][1].max() for p in placed)
    W, H = int((e1 - e0) / res) + 2, int((n1 - n0) / res) + 2
    # the topmost material class per pixel: 0 none / open ground, 1 asphalt, 2 concrete
    cls = np.zeros((H, W), np.uint8)
    for (E, N), mi, UV, C, T in placed:
        one = np.zeros((H, W, 4), np.float32)
        _raster(one, (E - e0) / res, (n1 - N) / res, mi, texs.get(mi['albedo']), UV, C, T)
        # a translucent asphalt detail wash (Jetbeam's ASPHALT at ~50 %) tints what is under it; it is no surface of its own
        cls[one[..., 3] > (.75 if material_class(mi) == 'asphalt' else .5)] = {'asphalt': 1, 'concrete': 2}.get(material_class(mi), 3)
        del one
    cv = np.zeros((H, W, 4), np.float32); cv[..., 3] = (cls == 1) | (cls == 2)
    lum = np.where(cls == 2, 1.0, 0.0).astype(np.float32)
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

    def pavement(exclude=()):
        """The package's own pavement mesh outline as X-Plane pavement: [(surface, outer ring, [holes])] in (lat, lon),
        concrete where the base material is light, asphalt where dark; exclude: [(lat, lon) rings] cut out (runways)."""
        import pave_trace
        base = (cls == 1) | (cls == 2)
        for ring in exclude:
            base &= ~_ring_mask(ring)
        conc = pave_trace.box_blur(cls == 2, 2) > .5
        out = []
        for surface, m in ((1, base & ~conc), (2, base & conc)):
            m = pave_trace.clean(m, r=2, min_px=int(150 / res ** 2))
            for outer, holes in pave_trace.polygons(m, tol=0.6 / res):
                out.append((surface, [_ll(p) for p in outer], [[_ll(p) for p in h] for h in holes]))
        log(f'Ground bake: package pavement traced into {len(out)} X-Plane pavement polygon(s).', 'info')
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
    classify.pavement = pavement
    return classify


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
def run(model_files, all_placements, resolve_stem, converted_stems_map, dsf_tiles, obj_dir, tex_dir, pkg_roots,
        polygons_dir, scratch, res=0.15, log=print, mode='overlay'):
    """Bake the blended ground layers, drop their converted non-paint OBJs, split paint per tile.
    mode 'overlay': base pavement materials left out (X-Plane pavement under it), 'full': everything baked.
    Returns ({(tile_lat, tile_lon): [polygons]} to add to the DSF, surface classifier or None)."""
    ground = {}
    for f in model_files:
        prims = ground_model(f)
        if prims: ground[Path(f).stem] = prims
    if not ground:
        split_cross_tile(dsf_tiles, obj_dir, log); return {}, None
    log(f'Ground bake: {len(ground)} blended ground model(s): ' + ', '.join(sorted(ground)[:8]) + (' ...' if len(ground) > 8 else ''), 'info')
    pl = []
    for p in all_placements:
        st = resolve_stem(p)
        if st in ground: pl.append((st, p['lat'], p['lon'], p['hdg']))
    overlay = mode == 'overlay'
    polys = bake(ground, pl, pkg_roots, tex_dir, polygons_dir, scratch, res=res, log=log, skip=is_base if overlay else None)
    classify = surface_classifier(ground, pl, pkg_roots, scratch, log=log) if overlay else None
    # the baked materials' own converted OBJs come out of the DSF
    baked_tex = {Path(mi['albedo']).name.split('.')[0].lower() for g in ground.values() for mi, *_ in g
                 if not is_paint(mi) and mi['albedo']}
    drop = set()
    for st in ground:
        for o in converted_stems_map.get(st, []):
            sc = mesh_ir.sidecar_path_for(Path(obj_dir) / f'{o}.obj')
            try:
                ir = mesh_ir.load(sc)
            except Exception:
                continue
            t = Path(ir.texture or '').name.split('.')[0].lower()
            if any(t.startswith(b) for b in baked_tex): drop.add(o)
    n = 0
    for k, entries in dsf_tiles.items():
        keep = [e for e in entries if e.get('name') not in drop]; n += len(entries) - len(keep); dsf_tiles[k] = keep
    log(f'Ground bake: {n} converted draped object(s) replaced by the bake.', 'info')
    split_cross_tile(dsf_tiles, obj_dir, log)
    return polys, classify
