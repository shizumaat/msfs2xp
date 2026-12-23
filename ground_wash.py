"""See-through pavement layers of an MSFS 2024 airport, painted over X-Plane's own pavement (shizumaat fork, owner 2026-12-21).

An apron record carries an opacity and an edge fade. Authors lay hundreds of such layers over their pavement: soft strips along taxi
lines, lighter and darker slabs, stains (KSLC 700, KMRY 900). Written as apt.dat pavement each was a solid shape with sharp edges, and
the pavement under it was lost. Here they are blended into see-through squares that X-Plane drapes over its pavement:
under the runways and the paint for the pavement layers, over the paint for the grime."""
import math
from pathlib import Path

import numpy as np

import geo_transform
import ground_materials as gm
import pol_writer

RES, PX = 0.3, 1024         # m per pixel, pixels per square: soft layers need no finer
FADE_M = 0.5                # an edge fade from this wide is a soft edge; shorter ones are the editor's default
FADE_MAX_M = 40.0
COVER = 0.85                # X-Plane's pavement always shows through a little (owner's rule)
STAIN, STAIN_COVER = 0.22, 0.4     # a stock stain's strength, one and overlapping: its picture is not in the package, this is its mean cover
WEAR = {'0c3a21c8', '7b079621', '7b7c23cd', 'b659ec26', 'e6c91014'}     # those pictures, by material: also laid in free shapes (KMRY's terminal)
WORN = 2.0, 32               # edge fade from, tint below
STAIN_LUM = 50              # a stock picture stretched over a rectangle and tinted this dark is grime
STAIN_SIDE_M = 8.0          # narrower dark rectangles are borders and seams
GREY = {1: 78, 2: 150}      # untinted stock asphalt, concrete


def _lum(poly):
    r, g, b, a = gm._bgra(poly.tint)
    return 0.2126 * r + 0.7152 * g + 0.0722 * b if a else None


def _sides(poly):
    m_lat, m_lon = geo_transform.metres_per_degree(poly.vertices[0][0])
    V = [(v[1] * m_lon, v[0] * m_lat) for v in poly.vertices]
    return [math.dist(a, b) for a, b in zip(V, V[1:] + V[:1])]


def is_stain(poly, mats):
    """a stock picture (not in the package) stretched over a rectangle: oil, rubber, dirt"""
    if poly.material in mats or not poly.stretched or len(poly.vertices) != 4 or min(_sides(poly)) < STAIN_SIDE_M:
        return False
    lum = _lum(poly)
    return lum <= STAIN_LUM or poly.opacity < 255 if lum is not None else poly.opacity < 255


def _soft(poly, mats):
    return poly.opacity < 255 or poly.fade_m >= FADE_M or _worn(poly, mats)


def split(aprons, mats):
    """{id(polygon): 'stain' | 'layer'} for the aprons to blend over pavement; the rest stay as they are. From the bottom up: a
    see-through layer with nothing but ground under it is the pavement itself. Among equal priorities MSFS promises no order, so
    solid pavement goes first: KSLC's soft strips come before their slab in the file, and 70 of them became hard-edged asphalt
    beside the taxi lines (owner 2026-12-22)."""
    maj = gm.majority_surface(aprons, mats)
    paved, out = [], {}
    for p in sorted(aprons, key=lambda q: (getattr(q, 'priority', 0), _soft(q, mats))):
        if gm.classify(p, mats, maj)[0] != 'pavement':
            continue
        if is_stain(p, mats):
            out[id(p)] = 'stain'
            continue
        if _soft(p, mats) and gm._on_pavement(p, paved):
            out[id(p)] = 'layer'
            continue
        paved.append((getattr(p, 'priority', 0) - 0.5, gm._box(p.vertices), p.vertices))        # an equal one laid later lies on it
    return out


def _edge_distance(q, shape, reach):
    """distance (pixels, at most reach) of every pixel from the outline q; the seam of an outline that runs in to a hole and back is no edge"""
    D = np.full(shape, reach, np.float32)
    ends = [tuple(v) for v in np.round(q, 3)]
    pairs = list(zip(ends, ends[1:] + ends[:1])); both = set(pairs)
    for (ax, ay), (bx, by) in pairs:
        if (ax, ay) == (bx, by) or ((bx, by), (ax, ay)) in both:
            continue
        x0, x1 = max(int(min(ax, bx) - reach), 0), min(int(max(ax, bx) + reach) + 2, shape[1])
        y0, y1 = max(int(min(ay, by) - reach), 0), min(int(max(ay, by) + reach) + 2, shape[0])
        if x1 <= x0 or y1 <= y0:
            continue
        X, Y = np.arange(x0, x1, dtype=np.float32)[None] - ax, np.arange(y0, y1, dtype=np.float32)[:, None] - ay
        dx, dy = bx - ax, by - ay
        t = np.clip((X * dx + Y * dy) / (dx * dx + dy * dy), 0, 1)
        D[y0:y1, x0:x1] = np.minimum(D[y0:y1, x0:x1], np.hypot(X - t * dx, Y - t * dy))
    return D


def _worn(poly, mats):
    """a stock wear picture laid in a free shape: one of WEAR, or near-black with a wide soft edge, which no pavement is"""
    return poly.material not in mats and (str(poly.material)[:8] in WEAR or poly.fade_m >= WORN[0] and (_lum(poly) or 255) < WORN[1])


def _strength(poly, kind, mats=()):
    return STAIN if kind == 'stain' or _worn(poly, mats) else 1


def _paint(cv, poly, kind, xy, texture, colour, x0, y1, paved=None):
    """blend one polygon (metres, east and north) into the square whose north-west corner is x0, y1. A layer's edge fade runs outward
    from its outline: eight authors lay 400 km of strips 1 to 4 m wide with fades of 15 to 25 m along their taxiways, which is a
    band of dirt that way and next to nothing the other (owner 2026-12-22: KSLC's taxiways looked clean). It stays on `paved`,
    the pavement of the square; a stain fades inward, to its rectangle's edge"""
    from PIL import Image, ImageDraw
    if kind == 'soil':                                         # a bed the author laid over these layers: they end at it
        im = Image.new('L', (PX, PX)); dr = ImageDraw.Draw(im); q = np.column_stack([(xy[:, 0] - x0) / RES, (y1 - xy[:, 1]) / RES])
        for t in poly.triangles or [range(len(q))]:
            dr.polygon([tuple(q[i]) for i in t], fill=1, outline=1)
        cv[np.asarray(im) > 0] = 0
        return
    d = np.roll(xy, -1, 0)
    area = abs(np.sum(xy[:, 0] * d[:, 1] - d[:, 0] * xy[:, 1])) / 2
    round_ = np.hypot(*(d - xy).T).sum()
    fade = 2 * area / max(round_, 1e-6) if kind == 'stain' else min(max(poly.fade_m, 0.0), FADE_MAX_M)
    pad = int(math.ceil(min(fade, 60.0) / RES)) + 2
    q = np.column_stack([(xy[:, 0] - x0) / RES, (y1 - xy[:, 1]) / RES])
    out = 0 if kind == 'stain' else pad
    lo = np.maximum(np.floor(q.min(0)).astype(int) - 1 - out, -pad); hi = np.minimum(np.ceil(q.max(0)).astype(int) + 2 + out, PX + pad)
    if (hi <= lo).any():
        return
    im = Image.new('L', tuple(int(v) for v in hi - lo)); dr = ImageDraw.Draw(im)
    for t in poly.triangles or [range(len(q))]:
        dr.polygon([tuple(q[i] - lo) for i in t], fill=1, outline=1)
    m = np.asarray(im)
    if not m.any():
        return
    al = m.astype(np.float32)
    if fade > RES and kind != 'stain':
        al = np.where(m > 0, 1, 1 - _edge_distance(q - lo - 0.5, m.shape, fade / RES) / (fade / RES)).astype(np.float32)
    elif fade > RES:
        al = np.where(m > 0, _edge_distance(q - lo - 0.5, m.shape, fade / RES) / (fade / RES), 0).astype(np.float32)
        al = al * al * (3 - 2 * al)
    a, b = np.maximum(lo, 0), np.minimum(hi, PX)
    if (b <= a).any():
        return
    al = al[a[1] - lo[1]:b[1] - lo[1], a[0] - lo[0]:b[0] - lo[0]] * min(poly.opacity / 255 * _strength(poly, kind, () if texture is None else (poly.material,)), COVER)
    if paved is not None and kind != 'stain':
        al = al * np.maximum(paved[a[1]:b[1], a[0]:b[0]], m[a[1] - lo[1]:b[1] - lo[1], a[0] - lo[0]:b[0] - lo[0]])
    if texture is not None:
        rep = poly.tiling_m if poly.tiling_m > 0.01 else 25.0
        gx, gy = np.meshgrid(np.arange(a[0], b[0]) * RES + x0, y1 - np.arange(a[1], b[1]) * RES)
        c, s = math.cos(poly.rotation), math.sin(poly.rotation); h, w = texture.shape[:2]
        tx = texture[((-s * gx + c * gy) / rep * h).astype(int) % h, ((c * gx + s * gy) / rep * w).astype(int) % w].astype(np.float32)
        rgb, al = tx[..., :3] * colour / 255, al * tx[..., 3] / 255
    else:
        rgb = np.broadcast_to(colour, al.shape + (3,))
    dst = cv[a[1]:b[1], a[0]:b[0]]; al = al[..., None]; oa = al + dst[..., 3:] * (1 - al)
    dst[..., :3] = (rgb * al + dst[..., :3] * dst[..., 3:] * (1 - al)) / np.maximum(oa, 1e-6)
    dst[..., 3:] = np.minimum(oa, STAIN_COVER if kind == 'stain' else COVER)


def _square(tile_items, x0, y1, out, paved=()):
    from PIL import Image, ImageDraw
    cv = np.zeros((PX, PX, 4), np.float32)
    ground = Image.new('L', (PX, PX)); dr = ImageDraw.Draw(ground)
    for xy, triangles in paved:
        q = np.column_stack([(xy[:, 0] - x0) / RES, (y1 - xy[:, 1]) / RES])
        if (q.max(0) < 0).any() or (q.min(0) > PX).any(): continue
        for t in triangles or [range(len(q))]:
            dr.polygon([tuple(q[i]) for i in t], fill=1, outline=1)
    ground = np.asarray(ground)
    for item in tile_items:
        _paint(cv, *item, x0, y1, ground)
    if cv[..., 3].max() < 0.03:
        return False
    cv[..., 3] *= 255
    Image.fromarray(np.clip(cv + .5, 0, 255).astype(np.uint8), 'RGBA').save(out, compress_level=3)
    return True


def _on_runway(quad, box, m_lat, m_lon, tla, tlo):
    """the part of a square (e0, n0, e1, n1; metres in its tile) on a runway [(lat, lon)], as triangles of (e, n)"""
    import shapely
    part = shapely.intersection(shapely.Polygon([((lo - tlo) * m_lon, (la - tla) * m_lat) for la, lo in quad]), shapely.box(*box))
    if part.geom_type != 'Polygon' or part.area < 0.5:
        return []
    q = list(shapely.geometry.polygon.orient(part).exterior.coords)[:-1]          # counter-clockwise, as the squares
    return [(q[0], q[i], q[i + 1]) for i in range(1, len(q) - 1)]            # a rectangle cut by a rectangle is convex


def polygons(aprons, mats, kinds, tex_dir, polygons_dir, log=print, runways=()):
    """Blend the split() layers; {(tile_lat, tile_lon): [DSF polygon dicts]}. X-Plane draws a runway over all pavement, so on the
    `runways` (rings of (lat, lon)) the pavement layers are draped a second time, over the runway and under its paint: the author's
    rubber and dirt lay hidden under KSLC's (owner 2026-12-22)."""
    from PIL import Image
    tex_dir, S, out, count, textures = Path(tex_dir), RES * PX, {}, 0, {}
    maj = gm.majority_surface(aprons, mats)

    def texture(p):
        if p.material not in mats:
            return None
        if p.material not in textures:
            textures[p.material] = None
            try:
                with Image.open(tex_dir / gm._texture_png(mats[p.material], tex_dir, set())) as im:
                    im = im.convert('RGBA'); im.thumbnail((256, 256), Image.BOX)
                    textures[p.material] = np.asarray(im)
            except (OSError, ValueError, TypeError) as e:
                log(f'Ground layer {mats[p.material]["name"]}: {e}; blended as a plain tint.', 'warning')
        return textures[p.material]

    def colour(p, tex):
        r, g, b, a = gm._bgra(p.tint)
        if a:
            return np.array([r, g, b], np.float32)
        if tex is not None:
            return np.full(3, 255, np.float32)
        kind = gm.classify(p, mats, maj)[1]
        return np.full(3, 60 if kinds[id(p)] == 'stain' else GREY[2 if kind in (2, 50, 55, 56) else 1], np.float32)

    solid = [p for p in aprons if id(p) not in kinds and gm.classify(p, mats, maj)[0] == 'pavement']; paved = {}

    def pavement(tla, tlo):
        if (tla, tlo) not in paved:
            m_lat, m_lon = geo_transform.metres_per_degree(tla + 0.5)
            paved[tla, tlo] = [(np.array([((v[1] - tlo) * m_lon, (v[0] - tla) * m_lat) for v in p.vertices]), p.triangles) for p in solid]
        return paved[tla, tlo]

    soil = {id(p) for p in aprons if getattr(p, 'opacity', 255) == 255 and gm.classify(p, mats, maj)[0] == 'earth'}
    for want, group, offset in (('layer', 'taxiways', 2), ('stain', 'markings', 1)):
        squares = {}
        for p in sorted((p for p in aprons if kinds.get(id(p)) == want and p.opacity > 0 or id(p) in soil), key=lambda q: getattr(q, 'priority', 0)):
            la, lo = [v[0] for v in p.vertices], [v[1] for v in p.vertices]
            bed = id(p) in soil; tex, col = (None, None) if bed else (texture(p), colour(p, texture(p)))
            for tla in range(math.floor(min(la)), math.floor(max(la)) + 1):
                for tlo in range(math.floor(min(lo)), math.floor(max(lo)) + 1):
                    m_lat, m_lon = geo_transform.metres_per_degree(tla + 0.5)
                    xy = np.array([((v[1] - tlo) * m_lon, (v[0] - tla) * m_lat) for v in p.vertices])
                    grow = 0 if want == 'stain' or bed else min(max(p.fade_m, 0.0), FADE_MAX_M)
                    e0, n0 = np.maximum(xy.min(0) - grow, 0); e1, n1 = np.minimum(xy.max(0) + grow, (m_lon, m_lat))
                    for kx in range(int(e0 // S), int(e1 // S) + 1):
                        for kn in range(int(n0 // S), int(n1 // S) + 1):
                            squares.setdefault((tla, tlo, kx, kn), []).append((p, 'soil' if bed else want, xy, tex, col))
        for (tla, tlo, kx, kn), items in sorted(squares.items(), key=lambda t: t[0]):
            name = f'ground_{want}_{tla:+03d}{tlo:+04d}_{kx}_{kn}.png'
            x0, y0 = kx * S, kn * S
            if all(i[1] == 'soil' for i in items):
                continue
            if not _square(items, x0, y0 + S, tex_dir / name, pavement(tla, tlo) if want == 'layer' else ()):
                continue
            pol = pol_writer.write_pol_for_texture(polygons_dir, name, layer_group=group, layer_offset=offset)
            m_lat, m_lon = geo_transform.metres_per_degree(tla + 0.5)
            ce, cn = min(x0 + S, m_lon), min(y0 + S, m_lat)
            a, b, c, d = [(tlo + e / m_lon, tla + n / m_lat, (e - x0) / S, (n - y0) / S)
                          for e, n in ((x0, y0), (ce, y0), (ce, cn), (x0, cn))]
            out.setdefault((tla, tlo), []).extend({'pol_path': pol, 'points': t} for t in ([a, b, c], [a, c, d]))
            for quad in runways if want == 'layer' else ():
                tris = _on_runway(quad, (x0, y0, ce, cn), m_lat, m_lon, tla, tlo)
                if tris:
                    over = pol_writer.write_pol_for_texture(polygons_dir, name, layer_group='runways', layer_offset=3)
                    out[tla, tlo].extend({'pol_path': over, 'points': [
                        (tlo + e / m_lon, tla + n / m_lat, (e - x0) / S, (n - y0) / S) for e, n in t]} for t in tris)
            count += 1
    if count:
        n = {k: sum(v == k for v in kinds.values()) for k in ('layer', 'stain')}
        log(f'MSFS material ground: {n["layer"]} see-through pavement layer(s) and {n["stain"]} stain(s) blended over X-Plane\'s '
            f'pavement ({count} texture(s) at {RES:g} m/px).', 'info')
    return out
