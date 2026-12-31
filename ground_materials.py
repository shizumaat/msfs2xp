"""MSFS 2024 material ground (fork, shizumaat/msfs2xp, MIT).

Packages like Sim Design Group's HECA draw their pavement with no mesh at all: the airport record's own ground polygons
(0x00D0/0x00D3) are shaded at run time with a material, a tint and a texture repeat. This module turns them into
X-Plane:
- pavement polygons -> apt.dat 110 with an X-Plane surface (concrete or asphalt), so X-Plane's own close-up detail,
  rain, puddles and snow apply;
- decal polygons (the package's own markings, hatching, painted zones) -> draped DSF polygons on top, with the package
  texture tiled at its own repeat and rotation.
"""
import math
import re
import uuid
import xml.etree.ElementTree as ET
from pathlib import Path

import geo_transform
import pol_writer

TRANSPARENT = 15
# Stock ground that is grass or soil wherever it is used, and stock ground used for both soil and car parks (soil where its tint
# is brown): read off the orthophoto under KMRY's polygons, 2026-12-20. Laid as pavement they put 58 ha of asphalt on the
# hillsides, and 53 ha of X-Plane's yellow paint where the tint is olive. X-Plane's own terrain shows the ground there.
EARTH = {'63f42c85', '074c02d0'}
EARTH_IF_BROWN = {'add9714a': 0.25, '253c5a3c': 0.3}    # {material: (max - min) / max of a tint from which it is soil}. 253c5a3c: KMRY's planting
#                            beds are (118, 92, 78), its paved strip behind a hangar (112, 95, 83), 5 ha of its pavement grey
BROWN = 0.25               # the same for olive tints of any material
CONCRETE_LUM = 97          # tint luminance (0-255) above which a stock pavement material is read as concrete
PAINT_SAT = 80             # tint saturation (max - min) above which the polygon is a painted zone, not pavement
PAINT_REL_SAT = 0.25       # ... or (max - min) / max above this with max - min >= PAINT_MIN_SAT: a dark but clearly coloured
PAINT_MIN_SAT = 20         # tint (KMFR's green-painted islands: 79, 110, 112 on stock asphalt), where greys stay under 0.2
_SURFACE_TYPE = {'CEMENT': 2, 'CONCRETE': 2, 'ASPHALT': 1, 'TARMAC': 1, 'BITUMINUS': 1, 'GRASS': 3,
                 'DIRT': 4, 'SAND': 4, 'GRAVEL': 5}


def load_libraries(pkg_roots):
    """{material GUID: {'name', 'surface', 'texture'}} from every MaterialLibs/*/Library.xml under the package roots."""
    mats = {}
    for root in pkg_roots:
        for lib in Path(root).glob('**/MaterialLibs/*/Library.xml'):
            try:
                tree = ET.parse(lib)
            except ET.ParseError:
                continue
            for m in tree.iter('Material'):
                try:
                    g = str(uuid.UUID(m.get('Guid', '').strip('{}')))
                except ValueError:
                    continue
                tex = None
                for t in m.iter('Texture'):
                    if 'DECAL0' in (t.get('Binding') or '') or 'ALBEDO' in (t.get('Binding') or '') or tex is None:
                        fn = (t.get('FileName') or '').replace('\\', '/')
                        cand = [p for p in lib.parent.glob('**/*') if p.name.lower() == Path(fn).name.lower()]
                        if cand:
                            tex = cand[0]
                mats[g] = {'name': m.get('Name', ''), 'surface': (m.get('SurfaceType') or '').upper(), 'texture': tex}
    return mats


# MSFS stock ground materials (GUIDs are the same in every package) -> X-Plane surface. MSFS's own material library
# isn't on this machine, so these were read off the orthophoto under the polygons that use them (KMFR, 2026-12-17:
# mean brightness 196-249 = concrete, 121-165 = asphalt) and the stands on them (gates on 8ca9d9d8). The tint only
# shades the texture: 13490acf at tint 68 is the GA apron's asphalt, 06c65325 at tint 148 a concrete pad.
STOCK_SURFACE = {
    '8ca9d9d8-de81-43f6-8dff-b2e4266b237e': 2, '37991caa-138b-4422-9359-1c8290605cc6': 2,
    '06c65325-bd2e-41f8-a062-710dc32e42e4': 2, 'abe131ae-68dd-4bb3-a271-0822051efde4': 2,
    'bc96e08e-86f6-4ed7-85c9-2847be14c27b': 2, '141fa97f-4b4f-477e-848d-989cc534031b': 2,
    'a98fafa4-2b6a-4f62-af27-e4448e313c40': 1, '13490acf-1472-4872-9c80-429ac7b52166': 1,
    '17804a30-01a2-4846-a4d5-a73aa6baaf05': 1, '85d02b2b-08a1-452e-ab07-6d5ae7f52884': 1,
    'fc1e106d-b615-4da2-bbb9-87b3681e4791': 1, 'abaf1b82-62ce-42d0-a79e-aa0b5ab368d4': 1,
    'd85957a3-1f2e-402d-88e4-c69a26a392ff': 1,
}


def asphalt_shade(lum):
    """X-Plane 12 asphalt (apt.dat 1200 codes, WED's names) for a tint luminance: MSFS darkens its stock asphalt with the
    tint, and plain 'Asphalt' (1) reads far lighter than MSFS's (KMFR GA apron). None: no tint, Asphalt D."""
    if lum is None:
        return 27                     # Asphalt D
    if lum <= 40:
        return 35                     # Asphalt D3
    if lum <= 65:
        return 31                     # Asphalt D2
    if lum <= 90:
        return 27                     # Asphalt D
    return 1


def mesh_shade(lum):
    """asphalt_shade() for a pavement mesh's own texture times its tint (mean 0..255): plain Asphalt starts later, since it reads lighter
    in the sim than its mean says. EFHK (owner 2026-12-31, "very light asphalt still"): runways 111, taxiways and shoulders 122."""
    return 27 if lum is not None and 90 < lum <= 117 else asphalt_shade(lum)


# X-Plane 12's own pavement textures: {mean luminance: apt.dat code}
XP_ASPHALT = {129: 20, 110: 1, 91: 27, 64: 31, 47: 35}             # Asphalt L, Asphalt, D, D2, D3
XP_CONCRETE = {180: 50, 145: 2, 125: 55, 101: 56}                  # Concrete L, Concrete, D, D Dirty
CLEAR_ALPHA = 200                                                  # a texture see-through on average is painted on, not pavement


def _texture_mean(mat):
    """mean (r, g, b, a) of a package material's texture, or None; kept on the material"""
    if 'mean' not in mat:
        mat['mean'] = None
        if mat.get('texture'):
            import tempfile
            try:
                from PIL import Image
                src = Path(mat['texture'])
                with tempfile.TemporaryDirectory() as d:
                    if src.suffix.lower() == '.ktx2':
                        from pipeline import decode_ktx2_to_png          # lazily: pipeline imports this module
                        if decode_ktx2_to_png(src, Path(d) / 't.png') is not True:
                            return None
                        src = Path(d) / 't.png'
                    with Image.open(src) as im:
                        mat['mean'] = im.convert('RGBA').resize((1, 1), Image.BOX).getpixel((0, 0))
            except (OSError, ValueError):
                pass
    return mat['mean']


def graded(surface, mat, tint):
    """asphalt (1) or concrete (2) -> the X-Plane shade nearest to the material's texture times its tint"""
    mean = _texture_mean(mat)
    if mean is None or surface not in (1, 2):
        return surface
    r, g, b, a = _bgra(tint)
    t = (r, g, b) if a else (255, 255, 255)
    lum = sum(w * m * k / 255 for w, m, k in zip((0.2126, 0.7152, 0.0722), mean, t))
    table = XP_ASPHALT if surface == 1 else XP_CONCRETE
    return table[min(table, key=lambda x: abs(x - lum))]


def _bgra(tint):
    b, g, r, a = tint if len(tint) == 4 else (0, 0, 0, 0)
    return r, g, b, a


def _earth(material, r, g, b, a):
    """is this stock ground grass or soil, not pavement or paint?"""
    m = str(material)[:8].lower(); hi, lo = max(r, g, b), min(r, g, b)
    if m in EARTH:
        return True
    rel = (hi - lo) / hi if a and hi else 0.0
    if rel >= EARTH_IF_BROWN.get(m, 2):
        return True
    # olive and dull green: green at least level with red, both well over blue, and not a paint's strong colour
    return rel >= BROWN and hi - lo <= PAINT_SAT and g >= r - 1 and lo == b and (r - b) >= 0.4 * (g - b)


def _painted(r, g, b, a):
    hi, lo = max(r, g, b), min(r, g, b)
    if a and r >= g >= b and hi - lo <= 100 and g - b >= 0.3 * (r - b):
        return False              # brown, however deep (KMRY's 147, 110, 55 is a dirt lot; its 168, 124, 55 is yellow curbs)
    if not a or hi - lo > PAINT_SAT:
        return bool(a)
    if b - g >= 8 and g > r and (hi - lo) / hi < 0.45:
        return False              # the blue-grey of old asphalt (KMRY: 82, 99, 115), not a blue zone
    # a warm tint (red >= green >= blue) below that is the tan or brown of weathered concrete and dirt, not paint: KDFW's
    # stands (105, 90, 74) and (127, 107, 81) were covered in X-Plane's yellow paint
    warm = r >= g >= b
    return not warm and hi - lo >= PAINT_MIN_SAT and (hi - lo) / hi > PAINT_REL_SAT


def classify(poly, mats, majority):
    """('pavement', surface) | ('decal', None) | ('earth', None) | (None, None) for one apron polygon."""
    m = mats.get(poly.material)
    if m is not None:
        s = _SURFACE_TYPE.get(m['surface'])
        if s is not None:
            mean = _texture_mean(m) if s in (1, 2) else None
            if mean is not None and mean[3] < CLEAR_ALPHA:
                return 'decal', None
            return 'pavement', graded(s, m, poly.tint)
        return ('decal', None) if m['texture'] else (None, None)
    r, g, b, a = _bgra(poly.tint)
    if _earth(poly.material, r, g, b, a):
        return 'earth', None
    stock = STOCK_SURFACE.get(poly.material)
    if stock is not None and not _painted(r, g, b, a):
        if stock == 1:
            return 'pavement', asphalt_shade(0.2126 * r + 0.7152 * g + 0.0722 * b if a else None)
        return 'pavement', stock
    if a == 0:
        return 'pavement', majority.get(poly.material, 2)          # untinted, unknown: aprons are mostly concrete
    if _painted(r, g, b, a):
        return 'decal', None
    return 'pavement', 2 if 0.2126 * r + 0.7152 * g + 0.0722 * b > CONCRETE_LUM else 1


def majority_surface(aprons, mats):
    """Stock materials with no tint on some records: the surface their tinted records mostly get."""
    votes = {}
    for p in aprons:
        if p.material in mats or len(p.tint) != 4 or p.tint[3] == 0:
            continue
        kind, s = classify(p, mats, {})
        if kind == 'pavement':
            votes.setdefault(p.material, {}).setdefault(s, 0)
            votes[p.material][s] += 1
    return {g: max(v, key=v.get) for g, v in votes.items()}


def apron_surface_fn(aprons, mats, blended=()):
    """f(polygon) -> X-Plane surface code for apt.dat (TRANSPARENT for decals, for what MSFS does not draw and for `blended`: the
    id()s of the layers ground_wash paints)."""
    maj = majority_surface(aprons, mats)
    paved = [(getattr(p, 'priority', 0), _box(p.vertices), p.vertices) for p in aprons
             if classify(p, mats, maj)[0] == 'pavement' and id(p) not in blended]

    def f(poly):
        if id(poly) in blended or getattr(poly, 'opacity', 255) == 0:
            return TRANSPARENT
        kind, s = classify(poly, mats, maj)
        if kind == 'earth' and _on_pavement(poly, paved):
            return DIRT if _brown(poly.tint) else GRASS
        return s if kind == 'pavement' else TRANSPARENT
    return f


GRASS, DIRT = 3, 4         # apt.dat: planters and islands laid over pavement, which would show without them


def _brown(tint):
    """bare soil: red well over green, green over blue (olive is grass, black no colour at all)"""
    r, g, b, a = _bgra(tint)
    return bool(a) and r > 0 and g >= b and r - g >= 0.12 * r


def _box(V):
    return min(v[0] for v in V), min(v[1] for v in V), max(v[0] for v in V), max(v[1] for v in V)


def _inside(y, x, V):
    n = False
    for (y0, x0), (y1, x1) in zip(V, V[1:] + V[:1]):
        if (y0 > y) != (y1 > y) and x < (x1 - x0) * (y - y0) / (y1 - y0) + x0:
            n = not n
    return n


def _on_pavement(poly, paved):
    """does most of this grass lie over pavement MSFS draws below it?"""
    V = [tuple(v[:2]) for v in poly.vertices]; top = getattr(poly, 'priority', 0); b = _box(V); on = total = 0.0
    under = [(q, [tuple(v[:2]) for v in W]) for pr, q, W in paved
             if pr < top and q[0] < b[2] and q[2] > b[0] and q[1] < b[3] and q[3] > b[1]]
    for tri in (getattr(poly, 'triangles', None) or ()) if under else ():
        p = [V[i] for i in tri]; y, x = sum(v[0] for v in p) / 3, sum(v[1] for v in p) / 3
        a = abs((p[1][0] - p[0][0]) * (p[2][1] - p[0][1]) - (p[2][0] - p[0][0]) * (p[1][1] - p[0][1])); total += a
        if any(q[0] <= y <= q[2] and q[1] <= x <= q[3] and _inside(y, x, W) for q, W in under):
            on += a
    return on > 0.5 * total


def _texture_png(mat, tex_dir, done):
    """the material's texture as a PNG in tex_dir. MSFS 2024 material libraries ship their textures as KTX2 (BC7 etc.), which
    Pillow cannot open: those go through the pipeline's own KTX2 decoder (the one the models' textures use). Raises when the
    texture cannot be decoded (the caller then draws that decal in X-Plane's painted-area colour)."""
    src = str(mat['texture'])
    name = 'msfsmat_' + re.sub(r'[^A-Za-z0-9_]+', '_', mat['name']).strip('_').lower() + '.png'
    if name not in done:
        out = Path(tex_dir) / name
        if src.lower().endswith('.ktx2'):
            from pipeline import decode_ktx2_to_png          # lazily: pipeline imports this module
            ok = decode_ktx2_to_png(Path(src), out)
            if ok is not True or not out.is_file():
                raise ValueError(f'cannot decode {Path(src).name}: {ok}')
            from PIL import Image
            Image.open(out).convert('RGBA').save(out)
        else:
            from PIL import Image
            Image.open(src).convert('RGBA').save(out)
        done.add(name)
    return name


def _faded(name, opacity, tex_dir, done):
    """the texture at a decal's own opacity, in sixteen steps"""
    step = max(1, round(opacity / 16))
    if step >= 16:
        return name
    faded = f'{name[:-4]}_o{step}.png'
    if faded not in done:
        from PIL import Image
        with Image.open(Path(tex_dir) / name) as im:
            im = im.convert('RGBA'); im.putalpha(im.getchannel('A').point(lambda a: a * step // 16)); im.save(Path(tex_dir) / faded)
        done.add(faded)
    return faded


LINE_SHEET_M = 5.0         # width of a line texture: its double edge line is two 15 cm stripes and a gap over 9 % of it


def _line_look(png):
    """(look, left, right) of a line texture: what its paint is, and the columns (0-1) of its first stripe"""
    import numpy as np
    from PIL import Image
    with Image.open(png) as im:
        im = im.convert('RGBA'); im.thumbnail((1024, 1024))
        a = np.asarray(im).astype(int)
    on = a[..., 3] > 100
    if not on.any():
        on = a[..., 3] > 25
    if not on.any():
        return 'seam', 0.0, 0.0
    p = a[on]; r, g, b = p[:, 0], p[:, 1], p[:, 2]; hi, lo = p[:, :3].max(1), p[:, :3].min(1)
    grey = hi - lo <= 0.25 * np.maximum(hi, 1)
    share = {'seam': grey & (hi < 140), 'white': grey & (hi >= 140), 'red': ~grey & (g < 0.6 * r) & (abs(g - b) < 0.2 * r),
             'yellow': ~grey & (g >= 0.55 * r) & (b < 0.75 * r) & (r >= g)}
    look = max(share, key=lambda k: share[k].mean())
    if share[look].mean() < 0.85:
        return '', 0.0, 1.0                          # a sheet of several paints: the style picks its own
    cols = np.flatnonzero(on.mean(0) > 0.02 if look == 'seam' else on.any(0))
    if not len(cols):
        cols = np.flatnonzero(on.any(0))
    gaps = np.flatnonzero(np.diff(cols) > 2)
    end = cols[gaps[0]] if len(gaps) else cols[-1]
    w = a.shape[1]
    return look, max(cols[0] - 1, 0) / w, min(end + 2, w) / w


def line_polygons(lines, mats, tex_dir, polygons_dir, log=print):
    """Gives every painted line with a package texture its `look`, and drapes the joints and curbs, which are no paint, as ribbons of
    their own texture (KMRY's bitumen seams and curbs, KPVD's slab joints were yellow taxi lines). {tile: [DSF polygon dicts]}"""
    out, done, looks, n = {}, set(), {}, 0
    for pl in lines:
        m = mats.get(pl.material)
        if m is None or not m.get('texture'):
            continue
        if pl.material not in looks:
            try:
                png = _texture_png(m, tex_dir, done)
                looks[pl.material] = (png,) + _line_look(Path(tex_dir) / png)
            except (OSError, ValueError) as e:
                looks[pl.material] = None
                log(f'Painted line material {m["name"]}: {e}; drawn as its MSFS style.', 'warning')
        if looks[pl.material] is None:
            continue
        png, pl.look, u0, u1 = looks[pl.material]
        if pl.look != 'seam' or u1 <= u0:
            continue
        n += 1
        pol = pol_writer.write_pol_for_texture(polygons_dir, png, layer_group='taxiways', layer_offset=3)
        m_lat, m_lon = geo_transform.metres_per_degree(pl.vertices[0][0])
        P = [(v[1] * m_lon, v[0] * m_lat) for v in pl.vertices]
        P = [p for k, p in enumerate(P) if k == 0 or math.dist(p, P[k - 1]) > 0.01]
        half, edge, run = (u1 - u0) * LINE_SHEET_M / 2, [], 0.0
        for k, p in enumerate(P):
            a, b = P[max(k - 1, 0)], P[min(k + 1, len(P) - 1)]; L = math.dist(a, b) or 1.0
            nx, ny = -(b[1] - a[1]) / L * half, (b[0] - a[0]) / L * half
            run += math.dist(p, P[k - 1]) / LINE_SHEET_M if k else 0.0
            edge.append(((p[0] + nx) / m_lon, (p[1] + ny) / m_lat, (p[0] - nx) / m_lon, (p[1] - ny) / m_lat, run))
        for a, b in zip(edge, edge[1:]):
            v = math.floor(a[4])
            q = [(a[2], a[3], u1, a[4] - v), (b[2], b[3], u1, b[4] - v), (b[0], b[1], u0, b[4] - v), (a[0], a[1], u0, a[4] - v)]
            tile = (math.floor((a[1] + b[3]) / 2), math.floor((a[0] + b[2]) / 2))
            out.setdefault(tile, []).extend({'pol_path': pol, 'points': t} for t in ([q[0], q[1], q[2]], [q[0], q[2], q[3]]))
    if n:
        log(f'MSFS painted lines: {n} joint(s) and curb(s) draped with their own texture.', 'info')
    return out


# X-Plane's own painted-area polygons (lib/airport/markings/colored_area_*.pol, Noah 2026-12-18) for a painted tint the
# package gives no texture of its own: the hue picks the colour. MSFS multiplies the tint over its warm asphalt albedo,
# which pulls a cyan tint green (KMFR's islands: tint hue 186, green-painted in imagery), so green runs to 195.
COLORED_AREA = 'lib/airport/markings/colored_area_%s.pol'


def colored_area(r, g, b):
    """The colored_area colour for a tint (0-255 RGB)."""
    import colorsys
    h, l, sat = colorsys.rgb_to_hls(r / 255.0, g / 255.0, b / 255.0)
    if sat < 0.15 or max(r, g, b) - min(r, g, b) < PAINT_MIN_SAT:
        return 'white' if l > 0.5 else 'black'
    h *= 360.0
    if h < 20 or h >= 330:
        return 'red'
    if h < 70:
        return 'yellow'
    if h < 195:
        return 'green'
    return 'blue'


def decal_polygons(aprons, mats, tex_dir, polygons_dir, log=print, skip=()):
    """{(tile_lat, tile_lon): [DSF polygon dicts]} for the decal aprons, one dict per triangle, drawn by priority; `skip`: ids
    of those X-Plane paints itself."""
    maj = majority_surface(aprons, mats)
    out, done, n = {}, set(), 0
    for poly in sorted(aprons, key=lambda p: getattr(p, 'priority', 0)):
        kind, _ = classify(poly, mats, maj)
        if kind != 'decal' or id(poly) in skip or not poly.triangles or getattr(poly, 'opacity', 255) == 0:
            continue
        m = mats.get(poly.material)
        tex = None
        if m is not None:
            try:
                tex = _faded(_texture_png(m, tex_dir, done), getattr(poly, 'opacity', 255), tex_dir, done)
                rep = poly.tiling_m if poly.tiling_m > 0.01 else 25.0
            except (OSError, ValueError) as e:                 # one bad texture: this decal tinted, not the whole ground lost
                log(f'MSFS material ground: {m["name"]}: {e}; drawn with X-Plane\'s painted-area colour.', 'warning')
        if tex is None:
            r, g, b, _a = _bgra(poly.tint)
            pol = COLORED_AREA % colored_area(r, g, b)
            done.add(pol)
            rep = 30.0
        else:
            pol = pol_writer.write_pol_for_texture(polygons_dir, tex, layer_group='markings')
        lat0, lon0 = poly.vertices[0]
        m_lat, m_lon = geo_transform.metres_per_degree(lat0)
        c, s = math.cos(poly.rotation), math.sin(poly.rotation)
        ou, ov = getattr(poly, 'uv_offset', (0.0, 0.0)) if tex is not None else (0.0, 0.0)

        flip = getattr(poly, 'flags', 0x80) & 0x80
        corner = {}
        if tex is not None and getattr(poly, 'stretched', False):       # once over the rectangle, whatever its tiling says
            corner = dict(zip(poly.vertices, ((0, 1), (1, 1), (1, 0), (0, 0)) if flip else ((0, 0), (1, 0), (1, 1), (0, 1))))

        def uv(v):
            if corner:
                return corner[v][0] - ou, corner[v][1] - ov
            e, nn = (v[1] - lon0) * m_lon, (v[0] - lat0) * m_lat
            t = (-s * e + c * nn) / rep
            return (c * e + s * nn) / rep - ou, (t if flip else -t) - ov
        # whole repeats moved so every coordinate is >= 0: the DSF writer clamps negative ones to 0, which
        # flattened KMFR's atlas labels (Q400, CRJ...) to one texel row
        _uvs = [uv(v) for v in poly.vertices]
        su, sv = math.floor(min(a for a, _ in _uvs)), math.floor(min(b for _, b in _uvs))

        def pt(v):
            a, b = uv(v)
            return (v[1], v[0], a - su, b - sv)
        for tri in poly.triangles:
            vs = [poly.vertices[i] for i in tri]
            tile = (math.floor(sum(v[0] for v in vs) / 3), math.floor(sum(v[1] for v in vs) / 3))
            out.setdefault(tile, []).append({'pol_path': pol, 'points': [pt(v) for v in vs]})
        n += 1
    if n:
        log(f'MSFS material ground: {n} decal polygon(s) draped ({len(done)} texture(s)).', 'info')
    return out
