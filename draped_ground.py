"""The package's draped ground models, looked at where they lie, before they are merged (shizumaat fork).

clip_outside_photos (option exclude_outside_photos, owner 2026-12-22): aerial photos draped on the land around the airport are cut
off at the airport boundary, for a user whose terrain (XPTerrainBuilder, Ortho4XP) has its own imagery there.

mark_painted_runways: a runway whose whole paint the package drapes itself (KSLC 16L/34R, 16R/34L, 17/35: edges, dashes, threshold
stripes, numbers in one white cut-out model) gets no X-Plane markings, which would lie beside the package's."""
import dataclasses
import math
from pathlib import Path

import numpy as np

import geo_transform
from ground_bake import PHOTO_RE
from mesh_convert import mesh_ir

PHOTO_M = 60.0               # one texture across more ground than this is a photo or an atlas, not a repeating tile
# (opaque share, colours, green share) at least one of: a photo filling its sheet; one with parts cut out, which then has to show
# grass and trees. Measured on 11 packages, 2026-12-22: LSGG's airport photo .57-.85, 43-66, .13-.46, its road photos 1.0, 30-41;
# pavement, wear and grass sheets have 1-29 colours, markings (KSLC) 19
PHOTO_KINDS = ((0.9, 30, 0.0), (0.4, 40, 0.02))
PAINT_WHITE = 0.6            # share of a runway paint model's drawn texels that are white
END_M = 130.0                # runway numbers and threshold stripes lie this close to the runway end


def _load(obj_dir, name):
    sc = mesh_ir.sidecar_path_for(Path(obj_dir) / f'{name}.obj')
    try:
        ir = mesh_ir.load(sc) if sc.exists() else None
    except Exception:
        return None
    return ir if ir is not None and ir.draped and len(ir.indices) else None


def _metres(entry, ir, lat0, lon0):
    """east/north metres from (lat0, lon0) of every vertex"""
    m_lat, m_lon = geo_transform.metres_per_degree(lat0)
    h = math.radians(entry['hdg']); x, z = ir.positions[:, 0], ir.positions[:, 2]
    e = (entry['lon'] - lon0) * m_lon + x * math.cos(h) - z * math.sin(h)
    n = (entry['lat'] - lat0) * m_lat - x * math.sin(h) - z * math.cos(h)
    return np.stack([e, n], 1)


def _area(p):
    a, b = p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]
    return np.abs(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]) / 2


def _texture(ir, obj_dir, cache):
    if not ir.texture:
        return None
    if ir.texture not in cache:
        from PIL import Image
        cache[ir.texture] = None
        p = Path(ir.texture)
        for c in (p, Path(obj_dir) / p, Path(obj_dir).parent / 'textures' / p.name):
            for f in (c, c.with_suffix('.dds'), c.with_suffix('.png')):
                if cache[ir.texture] is None and f.is_file():
                    try:
                        with Image.open(f) as im:
                            im.draft(None, (512, 512)); cache[ir.texture] = np.asarray(im.convert('RGBA').resize((512, 512)))
                    except (OSError, ValueError, NotImplementedError):
                        pass
    return cache[ir.texture]


def _drawn(tex, uv, area, n=4000):
    """RGBA texels under random points of the triangles, by area"""
    if not area.sum() > 0:
        return np.zeros((0, 4))
    rng = np.random.default_rng(0)
    t = rng.choice(len(area), n, p=area / area.sum()); r = rng.random((n, 2)); s = np.sqrt(r[:, :1])
    q = (np.concatenate([1 - s, s * (1 - r[:, 1:]), s * r[:, 1:]], 1)[:, :, None] * uv[t]).sum(1) % 1
    return tex[(q[:, 1] * 512).astype(int) % 512, (q[:, 0] * 512).astype(int) % 512].astype(float)


def is_photo(name, ir, tex, uv, area):
    """an aerial photo: one picture spread over the ground, of many colours"""
    if PHOTO_RE.search(name) or PHOTO_RE.search(Path(ir.texture or '').stem):
        return True
    au = _area(uv).sum()
    if tex is None or au <= 0 or math.sqrt(area.sum() / au) < PHOTO_M:
        return False
    c = _drawn(tex, uv, area); o = c[c[:, 3] > 127, :3]
    if not len(o):
        return False
    n = np.unique((o // 16).astype(int) @ [256, 16, 1], return_counts=True)[1]
    colours = int((n > 0.002 * len(o)).sum())
    green = float(((o[:, 1] > o[:, 0] + 3) & (o[:, 1] > o[:, 2] + 8)).mean())
    return any(len(o) >= f * len(c) and colours >= k and green >= g for f, k, g in PHOTO_KINDS)


def _clip(tri, area_in):
    """triangles (each 3 x k, east/north first) of `tri` inside the polygon `area_in`"""
    import shapely
    left = shapely.intersection(shapely.Polygon(tri[:, :2]), area_in)
    a, u, v = tri[0], tri[1] - tri[0], tri[2] - tri[0]
    det = u[0] * v[1] - u[1] * v[0]
    if left.is_empty or abs(det) < 1e-9:
        return []
    out = []
    for p in shapely.get_parts(left):
        if p.geom_type != 'Polygon' or p.area < 0.01:
            continue
        for t in shapely.get_parts(shapely.constrained_delaunay_triangles(p)):
            q = np.asarray(t.exterior.coords)[:3] - a[:2]
            s, r = (q[:, 0] * v[1] - q[:, 1] * v[0]) / det, (u[0] * q[:, 1] - u[1] * q[:, 0]) / det
            w = a + s[:, None] * u + r[:, None] * v                         # uv, height and normal go with the place
            turn = (w[1, 0] - w[0, 0]) * (w[2, 1] - w[0, 1]) - (w[1, 1] - w[0, 1]) * (w[2, 0] - w[0, 0])
            if (turn > 0) != (det > 0):
                w = w[::-1]                                                 # faces the way its triangle did
            out.append(w)
    return out


def clip_outside_photos(dsf_tiles, obj_dir, ring, log=print):
    """Cut the draped aerial photos off at the airport boundary `ring` [(lat, lon)]. Returns (models changed, hectares gone)."""
    if len(ring) < 3:
        return 0, 0.0
    import shapely
    lat0, lon0 = ring[0]
    m_lat, m_lon = geo_transform.metres_per_degree(lat0)
    airport = shapely.make_valid(shapely.Polygon([((lo - lon0) * m_lon, (la - lat0) * m_lat) for la, lo in ring]))
    shapely.prepare(airport)
    times = {}
    for es in dsf_tiles.values():
        for e in es:
            times[e.get('name')] = times.get(e.get('name'), 0) + 1
    cache, n, gone_m2 = {}, 0, 0.0
    for key, entries in dsf_tiles.items():
        keep = []
        for e in entries:
            name = e.get('name'); ir = _load(obj_dir, name) if name else None
            if ir is None:
                keep.append(e); continue
            xy = _metres(e, ir, lat0, lon0); T = np.asarray(ir.indices, np.int64).reshape(-1, 3)
            tris = shapely.polygons(xy[T])
            inside, touch = shapely.covers(airport, tris), shapely.intersects(airport, tris)
            if inside.all():
                keep.append(e); continue
            area = _area(xy[T])
            if not is_photo(name, ir, _texture(ir, obj_dir, cache), ir.uvs[T], area):
                keep.append(e); continue
            full = np.concatenate([xy, ir.positions, ir.normals, ir.uvs], 1)
            pieces = [p for t in T[~inside & touch] for p in _clip(full[t], airport)]
            left = area[inside].sum() + sum(_area(p[None, :, :2])[0] for p in pieces)
            if left < 1.0:
                n += 1; gone_m2 += area.sum(); continue
            if times[name] > 1:                                 # one model in several places: only whole ones go
                keep.append(e); continue
            V = np.concatenate([full[T[inside]].reshape(-1, full.shape[1])] + pieces)
            V, idx = np.unique(V, axis=0, return_inverse=True)
            new = dataclasses.replace(ir, positions=V[:, 2:5], normals=V[:, 5:8], uvs=V[:, 8:10], indices=np.asarray(idx).reshape(-1))
            path = Path(obj_dir) / f'{name}.obj'
            mesh_ir.write_obj8(new, path); mesh_ir.save(new, mesh_ir.sidecar_path_for(path))
            n += 1; gone_m2 += area.sum() - left; keep.append(e)
        dsf_tiles[key] = keep
    if n:
        log(f'Aerial photos outside the airport boundary left out: {gone_m2 / 1e4:.0f} hectares of {n} ground model(s).', 'info')
    else:
        log('Aerial photos outside the airport boundary: the package has none.', 'info')
    return n, gone_m2 / 1e4


def mark_painted_runways(dsf_tiles, obj_dir, runways, log=print):
    """Set `painted` on every runway whose markings the package drapes itself. Returns their names."""
    cache, found = {}, []
    models = [(e, ir) for es in dsf_tiles.values() for e in es if e.get('name')
              for ir in (_load(obj_dir, e['name']),) if ir is not None and ir.alpha_mode != 'OPAQUE']
    for rw in runways:
        if not (rw.length_m > 1.0 and rw.width_m > 0.0):
            continue
        h = math.radians(rw.heading_true); s, c = math.sin(h), math.cos(h); half = rw.length_m / 2
        for e, ir in models:
            xy = _metres(e, ir, rw.lat, rw.lon); T = np.asarray(ir.indices, np.int64).reshape(-1, 3)
            al = (xy[:, 0] * s + xy[:, 1] * c)[T]; ac = (xy[:, 0] * c - xy[:, 1] * s)[T]
            on = (np.abs(ac) < rw.width_m / 2 + 4).all(1) & (np.abs(al) < half + 30).all(1)
            if not on.any():
                continue
            al, ac, a = al[on], ac[on], _area(xy[T[on]])
            mid = al.mean(1); wide = np.ptp(ac, axis=1)
            share = a.sum() / (rw.length_m * rw.width_m)
            # paint from end to end, and at each end something wide across the centre line: stripes or a number
            if not (0.03 < share < 0.4 and np.ptp(al) > 0.8 * rw.length_m):
                continue
            ends = [((np.sign(k) * mid > half - max(END_M, 0.08 * rw.length_m)) & (wide > 0.35 * rw.width_m)
                     & (np.abs(ac.mean(1)) < 0.25 * rw.width_m)).any() for k in (-1, 1)]
            tex = _texture(ir, obj_dir, cache) if all(ends) else None
            if tex is None:
                continue
            t = _drawn(tex, ir.uvs[T[on]], a); t = t[t[:, 3] > 127]
            if len(t) and (t[:, :3].min(1) > 170).mean() >= PAINT_WHITE:
                rw.painted = True; found.append(f'{rw.primary.name}/{rw.secondary.name}')
                # half of KSLC's paint sheet is opaque, so it passed for a base layer and lay under the runway (owner 2026-12-22)
                ir.ground_role = 'paint'
                mesh_ir.save(ir, mesh_ir.sidecar_path_for(Path(obj_dir) / f"{e['name']}.obj"))
                break
    if found:
        log(f"Runway markings: the package paints {', '.join(found)} itself; X-Plane's own are left off there.", 'info')
    return found
