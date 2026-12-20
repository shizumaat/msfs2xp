"""The MSFS ground (msfs_terraform.authored_ground) as an Ortho4XP patch (shizumaat fork, owner 2026-12-19).

Ortho4XP wants shapes that never overlap: it holds one height per point and blends a patch into the terrain around it by itself. So
the MSFS falloffs are left out, the shape MSFS draws on top (the higher layer) cuts those under it, and every point two shapes meet
at is one shared point. Where the two differ in height, a bank BANK_M wide joins them, taken from the lower one. Shapes keep only the
points their heights need."""
import math
from pathlib import Path

import numpy as np
import shapely
from shapely import ops
from shapely.geometry import LineString, Point, Polygon

BANK_M, SAME_M = 2.0, 0.10          # a bank between two shapes whose heights differ by more than this where they meet
GRID_TOL_M, LINE_TOL_M = 0.15, 0.03      # how far the fewer points of a height grid / a ramp may be off its own heights
GRID_CELL_M = 8.0                   # a height grid's points, no closer than this
SNAP_M = 0.01
LEAST_M2, LEAST_WIDTH_M = 2.0, 0.3       # pieces smaller than this are left to the terrain


def _thin(t, v, tol):
    """indices of the fewest samples whose straight lines stay within tol of every v (one row per sample, or plain numbers)"""
    v = np.asarray(v, float).reshape(len(t), -1); t = np.asarray(t, float)
    keep, stack = {0, len(t) - 1}, [(0, len(t) - 1)]
    while stack:
        a, b = stack.pop()
        if b - a < 2:
            continue
        w = ((t[a + 1:b] - t[a]) / max(t[b] - t[a], 1e-9))[:, None]
        off = np.abs(v[a] + w * (v[b] - v[a]) - v[a + 1:b]).max(axis=1); k = int(off.argmax())
        if off[k] > tol:
            k += a + 1; keep.add(k); stack += [(a, k), (k, b)]
    return sorted(keep)


class _Shape:
    """area: what it covers; pieces: the polygons to draw it with; z(points) -> heights"""

    def __init__(self, kind, layer, pieces, z, area=None):
        self.kind, self.layer, self.pieces, self.z = kind, layer, pieces, z
        self.area = area if area is not None else shapely.union_all(pieces)


def _plate(xy, z):
    area = Polygon(xy).buffer(0)
    return [area], lambda q: np.full(len(q), z), area


def _ramp(xyz, width):
    """a line with heights, width wide and square at its ends"""
    xy = xyz[:, :2]; step = np.hypot(*np.diff(xy, axis=0).T); keep = np.r_[True, step > 0.05]; xyz = xyz[keep]; xy = xyz[:, :2]
    if len(xy) < 2 or width < 1.0:
        return None
    s = np.r_[0, np.cumsum(np.hypot(*np.diff(xy, axis=0).T))]; line = LineString(xy)
    area = line.buffer(width / 2, cap_style='square', join_style='mitre')
    z = lambda q: np.interp(shapely.line_locate_point(line, shapely.points(q)), s, xyz[:, 2])
    cuts = []
    for k in _thin(s, xyz[:, 2], LINE_TOL_M):
        d = xy[min(k + 1, len(xy) - 1)] - xy[max(k - 1, 0)]; n = np.array([-d[1], d[0]]) / max(np.hypot(*d), 1e-9) * width
        if abs(xyz[0, 2] - xyz[:, 2]).max() > SAME_M:
            cuts.append(LineString([xy[k] - n, xy[k] + n]))
    pieces = [area]
    for c in cuts:
        pieces = [g for p in pieces for g in ops.split(p, c).geoms]
    return pieces, z, area


def _grid(corners, Z):
    """a height grid over a rectangle: corners row 0 column 0, row 0 last column, last row last column, last row column 0"""
    o, right, along = corners[0], corners[1] - corners[0], corners[3] - corners[0]; nh, nw = Z.shape
    inv = np.linalg.inv(np.column_stack([right, along]))

    def z(q):
        u, v = np.clip(inv @ (np.asarray(q, float) - o).T, 0, 1); x, y = u * (nw - 1), v * (nh - 1)
        j, i = np.minimum(x.astype(int), nw - 2), np.minimum(y.astype(int), nh - 2); fx, fy = x - j, y - i
        return (Z[i, j] * (1 - fx) + Z[i, j + 1] * fx) * (1 - fy) + (Z[i + 1, j] * (1 - fx) + Z[i + 1, j + 1] * fx) * fy

    def some(n, length, v, tol):
        k = np.unique(np.linspace(0, n - 1, max(2, min(n, int(length / GRID_CELL_M) + 1))).round().astype(int))
        return k[_thin(k, v[k], tol)]
    cols = some(nw, np.hypot(*right), Z.T, GRID_TOL_M)
    rows = {j: some(nh, np.hypot(*along), Z[:, j], GRID_TOL_M) for j in cols}
    at = lambda i, j: o + right * j / (nw - 1) + along * i / (nh - 1)
    pieces = [Polygon([at(i, a) for i in rows[a]] + [at(i, b) for i in reversed(rows[b])]) for a, b in zip(cols, cols[1:])]
    return pieces, z, Polygon(corners)


def shapes(fc):
    """([_Shape], top one first; (lat, lon) of the local metres' origin)"""
    feats = fc['features']
    first = np.array(feats[0]['geometry']['coordinates'][0] if feats[0]['geometry']['type'] == 'Polygon'
                     else feats[0]['geometry']['coordinates'], float)[0]
    origin = (float(first[1]), float(first[0])); fwd, _ = metres(origin); out = []
    for f in feats:
        p, c = f['properties'], f['geometry']['coordinates']; made = None
        if p['kind'] == 'flatten':
            made = _plate(fwd(np.array(c[0], float)[:, :2]), p['z_m'])
        elif p['kind'] == 'ribbon':
            c = np.array(c, float); made = _ramp(np.column_stack([fwd(c[:, :2]), c[:, 2]]), p['width_m'])
        elif p['kind'] == 'heightmap' and p.get('footprint_confirmed') and min(p['rows'], p['cols']) > 1:
            made = _grid(fwd(np.array(c[0], float)[:4, :2]), np.array(p['z_m'], float).reshape(p['rows'], p['cols']))
        if made and made[2].area > LEAST_M2:
            layer = p.get('layer'); out.append(_Shape(p['kind'], layer if isinstance(layer, (int, float)) else 0, *made))
    return sorted(out, key=lambda s: -s.layer), origin


def metres(origin):
    lat0, lon0 = origin
    k = np.array([111412.84 * math.cos(math.radians(lat0)), 111132.954 - 559.822 * math.cos(2 * math.radians(lat0))])
    return lambda q: (np.asarray(q, float) - [lon0, lat0]) * k, lambda q: np.asarray(q, float) / k + [lon0, lat0]


def _polygons(g):
    """the polygons of a geometry that are worth drawing"""
    g = shapely.set_precision(g, SNAP_M)
    return [p for p in shapely.get_parts(g) if p.geom_type == 'Polygon' and p.area >= LEAST_M2
            and not p.buffer(-LEAST_WIDTH_M / 2).is_empty]


def _no_holes(p):
    """a patch's outline can't have holes: cut through the middle of each"""
    if not p.interiors:
        return [p]
    x = p.interiors[0].centroid.x; a, b, c, d = p.bounds
    return [q for half in (shapely.box(a, b, x, d), shapely.box(x, b, c, d)) for g in _polygons(p.intersection(half)) for q in _no_holes(g)]


def faces(stack):
    """[(polygon, shape, 'bank' or its kind)]: nothing overlaps. stack: shapes, top one first"""
    out, done, drawn = [], shapely.Polygon(), []
    for s in stack:
        area = s.area.difference(done)
        if area.is_empty:
            continue
        touching = [t for t in drawn if t.area.distance(s.area) < SNAP_M]
        edge = area.intersection(done.buffer(BANK_M, join_style='mitre')) if touching else shapely.Polygon()
        step = 0.0
        if not edge.is_empty:
            line = area.boundary.intersection(done.buffer(SNAP_M))
            if not line.is_empty:
                q = shapely.get_coordinates(shapely.segmentize(line, 10.0)); step = float(np.abs(_top(touching, q, s) - s.z(q)).max())
        if step > SAME_M:
            banks = _polygons(edge); area = area.difference(edge); out += [(g, s, 'bank') for p in banks for g in _no_holes(p)]
        for piece in (s.pieces if len(s.pieces) > 1 else [area]):
            out += [(g, s, s.kind) for p in _polygons(piece.intersection(area) if len(s.pieces) > 1 else piece) for g in _no_holes(p)]
        done = shapely.union_all([done, s.area]); drawn.append(s)
    return out


def _top(stack, q, default):
    """the heights at points q of the topmost of the shapes that reaches each, else of default"""
    z = default.z(q); left = np.ones(len(q), bool); pts = shapely.points(q)
    for s in stack:
        hit = left & (shapely.distance(s.area, pts) < 2 * SNAP_M)
        if hit.any():
            z[hit] = s.z(q[hit]); left &= ~hit
    return z


def rings(fc):
    """([ring of node numbers], their (kind, layer), node (lon, lat), node heights)"""
    stack, origin = shapes(fc)
    made = faces(stack)
    if not made:
        return [], [], np.zeros((0, 2)), np.zeros(0)
    # every corner of one face on another's side becomes a corner of that one too
    polys = [m[0] for m in made]; corners = np.unique(np.round(shapely.get_coordinates(polys), 2), axis=0)
    tree = shapely.STRtree(shapely.points(corners)); number, out, tags = {}, [], []
    for p, s, kind in made:
        xy = np.round(np.array(p.exterior.coords), 2); ring = []
        for a, b in zip(xy, xy[1:]):
            near = corners[tree.query(LineString([a, b]), predicate='dwithin', distance=2 * SNAP_M)] if tuple(a) != tuple(b) else np.zeros((0, 2))
            d = b - a; t = (near - a) @ d / max(d @ d, 1e-9); inside = (t > 1e-6) & (t < 1 - 1e-6)
            ring += [tuple(a)] + [tuple(q) for q in near[inside][np.argsort(t[inside])]]
        ring = [q for k, q in enumerate(ring) if q != ring[k - 1]]
        if len(ring) < 3 or not Polygon(ring).is_valid:
            ring = [tuple(q) for q in xy[:-1]]
        out.append([number.setdefault(q, len(number)) for q in ring]); tags.append((kind, s.layer))
    q = np.array(list(number)); z = np.full(len(q), np.nan); pts = shapely.points(q)
    for s in stack:
        near = np.isnan(z) & (shapely.distance(s.area, pts) < 2 * SNAP_M)
        if near.any():
            z[near] = s.z(q[near])
    for (kind, _), ring, m in zip(tags, out, made):              # a corner rounded just off every shape
        for n in ring:
            if np.isnan(z[n]):
                z[n] = m[1].z(q[n:n + 1])[0]
    return out, tags, metres(origin)[1](q), z


def write(fc, path, icao=''):
    """Returns the number of shapes written; no file without any"""
    out, tags, lonlat, z = rings(fc)
    if not out:
        return 0
    # a tag on a line of its own: Ortho4XP reads the file line by line
    lines = ["<?xml version='1.0' encoding='UTF-8'?>", f"<osm version='0.6' upload='false' generator='msfs2xp' o4_icao='{icao}'>"]
    for k, ((lon, lat), h) in enumerate(zip(lonlat, z), 1):
        lines += [f"  <node id='{-k}' visible='true' lat='{lat:.9f}' lon='{lon:.9f}'>", f"    <tag k='alt_abs' v='{h:.2f}' />", "  </node>"]
    for k, (ring, (kind, layer)) in enumerate(zip(out, tags), 1):
        lines.append(f"  <way id='{-1_000_000 - k}' visible='true'>")
        lines += [f"    <nd ref='{-n - 1}' />" for n in ring + ring[:1]]
        lines += [f"    <tag k='role' v='msfs_{kind}' />", f"    <tag k='msfs_layer' v='{layer}' />", "  </way>"]
    Path(path).write_text('\n'.join(lines + ["</osm>", ""]), encoding='utf-8')
    return len(out)
