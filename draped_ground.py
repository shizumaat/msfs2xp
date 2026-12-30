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
PAINT_TEX = 2048             # texels a side of a sheet read for runway paint
STRIPES_WITHIN = 0.25        # threshold stripes lie within this share of the runway's length (LPPT 20: 596 m of 3,805)
STRIPES_AFTER = 5            # metres from the threshold to its stripes (FAA and ICAO: 6; KDFW 13L states 192, stripes at 196)
DISPLACED_MIN = 50           # metres; less is an author's own spacing (CYXY: 25 to 39 m at all four ends), not a displaced threshold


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


def _texture(ir, obj_dir, cache, size=512):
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
                            k = min(size, max(im.size)) if size > 512 else size
                            im.draft(None, (k, k)); cache[ir.texture] = np.asarray(im.convert('RGBA').resize((k, k)))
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
    k = len(tex)                                                                      # v counts from the bottom of the picture (OBJ8)
    return tex[((1 - q[:, 1]) * k).astype(int) % k, (q[:, 0] * k).astype(int) % k].astype(float)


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


def _grid(models, obj_dir, rw, cache):
    """How white the package's draped ground is on the runway: rows are metres along it, columns half metres across it (first column
    at -width/2). Per place the whitest model counts, each by the average of its own texels there."""
    h = math.radians(rw.heading_true); s, c = math.sin(h), math.cos(h)
    n_al, n_ac = int(rw.length_m), int(rw.width_m * 2)
    best, rng, used = np.zeros((n_al, n_ac)), np.random.default_rng(0), []
    for e, ir in models:
        xy = _metres(e, ir, rw.lat, rw.lon); T = np.asarray(ir.indices, np.int64).reshape(-1, 3)
        al = (xy[:, 0] * s + xy[:, 1] * c + rw.length_m / 2)[T]; ac = (xy[:, 0] * c - xy[:, 1] * s + rw.width_m / 2)[T]
        on = (al.max(1) > 0) & (al.min(1) < n_al) & (ac.max(1) > 0) & (ac.min(1) < rw.width_m)
        tex = _texture(ir, obj_dir, cache, PAINT_TEX) if on.any() else None
        if tex is None:
            continue
        al, ac, uv, a = al[on], ac[on], ir.uvs[T[on]], _area(xy[T[on]])
        # only the ground near the runway counts for how many points a large triangle gets
        n = np.minimum(np.ceil(a * 8), 4e6).astype(np.int64)
        total, hits = np.zeros(n_al * n_ac), np.zeros(n_al * n_ac)
        ends = np.cumsum(n); at = 0
        while at < ends[-1]:                                                          # a million points at a time
            t = np.searchsorted(ends, np.arange(at, min(at + 1_000_000, ends[-1])), side='right'); at += 1_000_000
            r = rng.random((len(t), 2)); q = np.sqrt(r[:, 0]); w = np.stack([1 - q, q * (1 - r[:, 1]), q * r[:, 1]], 1)
            i, j = np.floor((w * al[t]).sum(1)).astype(int), np.floor((w * ac[t]).sum(1) * 2).astype(int)
            ok = (i >= 0) & (i < n_al) & (j >= 0) & (j < n_ac)
            if not ok.any():
                continue
            uvs = (w[ok, :, None] * uv[t[ok]]).sum(1) % 1
            k = tex.shape[0]; px = tex[np.minimum(((1 - uvs[:, 1]) * k).astype(int), k - 1), np.minimum((uvs[:, 0] * k).astype(int), k - 1)]
            white = px[:, :3].min(1) / 255.0 * (px[:, 3] / 255.0); cell = i[ok] * n_ac + j[ok]
            total += np.bincount(cell, white, n_al * n_ac); hits += np.bincount(cell, minlength=n_al * n_ac)
        if hits.any():
            own = (total / np.maximum(hits, 1)).reshape(n_al, n_ac).astype(np.float32)
            best = np.maximum(best, own); used.append((e, ir, al, ac, a, tex, uv, own))
    return best, used


def _runs(on):
    """[(first, past last)] of the true stretches of a row"""
    d = np.diff(np.concatenate([[0], on.astype(int), [0]]))
    return list(zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)))


def _bars(p):
    """a row across the runway against its own surroundings (4.5 m), the outer 2 m with the edge lines left out"""
    q = np.pad(p, (4, 4), mode='edge')
    return (p - np.convolve(q, np.ones(9) / 9, 'valid'))[4:-4]


def _like(a, b):
    a, b = a - a.mean(-1, keepdims=True), b - b.mean()
    return (a * b).sum(-1) / np.sqrt((a * a).sum(-1) * (b * b).sum() + 1e-9)


def _stripes(grid):
    """(contrast, metres from the start of `grid`) of the clearest threshold stripes: bars side by side over most of the width, with
    no wide gap (touchdown zone marks leave the middle free). None without any."""
    wide, best = grid.shape[1] / 2, None
    for i in range(0, int(min(len(grid) * STRIPES_WITHIN, len(grid) - 40)), 3):
        if grid[i:i + 16].max() < 0.3:
            continue
        p = grid[i:i + 16].mean(0); d = _bars(p); amp = np.percentile(np.abs(d), 90)
        if amp < 0.05 or best and amp <= best[0]:
            continue
        r = [(a, b) for a, b in _runs(d > 0.25 * amp) if b - a <= 7]                  # a bar is up to 3.5 m wide
        if (len(r) < 6 or (r[-1][1] - r[0][0]) / 2 < 0.5 * wide or not 3.0 < (r[-1][0] - r[0][0]) / 2 / (len(r) - 1) < 4.6 or max(b[0] - a[1] for a, b in zip(r, r[1:])) > 11
                or _like(_bars(grid[i:i + 8].mean(0)), _bars(grid[i + 8:i + 16].mean(0))) < 0.6):       # bars run on, noise does not
            continue
        ref = _bars(grid[i + 10:i + 26].mean(0)); first = max(i - 50, 0)              # where that pattern begins (stripes are 30 to 46 m long)
        rows = np.array([_like(_bars(grid[k:k + 3].mean(0)), ref) > 0.5 for k in range(first, i + 12)])
        k = len(rows) - 1
        while k > 0 and rows[max(k - 2, 0):k].any():
            k -= 1
        best = (amp, first + k + (1 if k else 0))
    return best


def _centre_line(grid):
    """share of the runway's middle half where a line near the centre is whiter than the ground 2 to 4 m beside it (the paint of
    KDFW 13R/31L and 17L/35R lies 2 to 3 m off the runway the record states)"""
    n, m = grid.shape; mid = grid[n // 4:n * 3 // 4]; c = m // 2
    return max(float((mid[:, k - 1:k + 1].mean(1) - np.maximum(mid[:, k - 8:k - 4].mean(1), mid[:, k + 4:k + 8].mean(1)) > 0.12).mean())
               for k in range(max(c - 10, 8), min(c + 11, m - 8)))


def mark_painted_runways(dsf_tiles, obj_dir, runways, log=print):
    """Set `painted` on every runway whose markings the package drapes itself: threshold stripes at both ends, wherever the author
    put them, and a centre line between. Judged by what all its ground models paint together (KDFW and KMSP spread it over several).
    A displaced threshold the author painted but did not state (KPDX 10L/28R, owner 2026-12-29) is taken from the stripes.
    Returns the runways' names."""
    cache, found = {}, []
    models = [(e, ir) for es in dsf_tiles.values() for e in es if e.get('name') for ir in (_load(obj_dir, e['name']),) if ir is not None]
    for rw in runways:
        if not (rw.length_m > 100.0 and rw.width_m > 12.0):
            continue
        grid, used = _grid(models, obj_dir, rw, cache)
        # all paint together first, then each model alone: at ESSA a pale wear sheet lies over the paint
        grids = [grid] + [u[-1] for u in used]
        at = [max(filter(None, map(_stripes, gs)), default=None) for gs in (grids, [g[::-1, ::-1] for g in grids])]
        if None in at or not any(_centre_line(g) >= 0.1 for g in grids):
            continue
        rw.painted = True; found.append(f'{rw.primary.name}/{rw.secondary.name}')
        for end, (_, m) in zip((rw.primary, rw.secondary), at):
            m -= STRIPES_AFTER
            if m >= DISPLACED_MIN and not end.displaced_m:
                end.displaced_m = float(m)
                log(f'Runway {end.name}: displaced threshold {m:.0f} m, from the paint; the package does not state it.', 'info')
        for e, ir, al, ac, a, tex, uv, _ in used:
            on = ((ac > -4) & (ac < rw.width_m + 4)).all(1) & ((al > -30) & (al < rw.length_m + 30)).all(1)
            if (ir.alpha_mode == 'OPAQUE' or not on.any() or np.ptp(al[on]) < 0.8 * rw.length_m
                    or not 0.03 < a[on].sum() / (rw.length_m * rw.width_m) < 0.4):
                continue
            t = _drawn(tex, uv[on], a[on]); t = t[t[:, 3] > 127]
            if len(t) and (t[:, :3].min(1) > 170).mean() >= PAINT_WHITE:
                # half of KSLC's paint sheet is opaque, so it passed for a base layer and lay under the runway (owner 2026-12-22)
                ir.ground_role = 'paint'
                mesh_ir.save(ir, mesh_ir.sidecar_path_for(Path(obj_dir) / f"{e['name']}.obj"))
    if found:
        log(f"Runway markings: the package paints {', '.join(found)} itself; X-Plane's own are left off there.", 'info')
    return found
