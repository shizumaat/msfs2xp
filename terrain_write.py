"""Writes msfs_terrain.geojson, schema 2 (terrain_contract): which objects belong together, the ground they need, where pavement meets it."""
import collections
import concurrent.futures
import hashlib
import json
import math
import re
import os
from pathlib import Path

import numpy as np
import shapely
from shapely import ops
from shapely.geometry import LineString, Polygon

import msfs_patch as P
import terrain_contract as C
import terrain_models as M

ALONG_SHARE = 0.25        # a taxi route over this much of a ramp runs along it: a taxiway; less only crosses it: a road
STEEP_M = 0.5             # two of the author's shapes this far apart in height meet in a wall
EDGE_KEEP_M = 5.0         # the author's pavement kept beside the ground that stays
ROOF_M, CANOPY_M = 2.5, 35.0       # a roof's height over the ground; an A380's wheels are 32 m apart
APART_M = 1.0      # how far a contact keeps from the author's ground at another height
JOIN_M, NEAR_M, STRIP_M = 0.1, 2.0, 0.75     # pieces closer than this are one ground; an object touches ground this near; a wall's lowest strip
SPAN_SHARE, ROOM_M, HIGH_M = 0.15, 3.5, 14.0    # a model over two structures ties them; a deck's height over its road
DECK_M2, LAYER_SHARE, DECK_T_M, BODY_M2 = 400.0, 0.25, 1.2, 60.0
COMPLEX_M = 150.0
ONE_UNIT = True            # Noah 2026-12-20: first the author's airport exactly as designed, one shift for all of it
REACH_M = 90.0             # pavement further from every taxi route, stand and runway is a road or a car park, though it joins the apron
SAME_DECK_M, CLIMB_M = 0.12, 4.0      # faces of one surface; how far off the ground before it a bridge's deck may lie
KERB_M, CUT_M, BESIDE_M, UPPER_M = 1.0, 2.5, 3.0, 6.0
PLANE_M, KINK_M2, JOINT_M, JOINTS = 0.02, 20.0, 4.0, 20     # a floor's corners off its plane; floors that meet, searched round the guess
WALL_M, SIDE_M = 0.5, 0.4
LINE_M = 0.3
SPAN_M, TOUCHES_M, LONG_M = 50.0, 0.3, 250.0     # a bridge's spans; buildings that touch; a track
WALL_HIGH_M, BODY_CLOSE_M, BODY_M, LANE_M, DEEP_M = 2.0, 8.0, 3.0, 12.0, 8.0     # a building's walls, their gaps, its least half width; a taxiway's middle; foundations


def pavement(lines, fwd, every=False):
    """(taxiways, aprons and runways, taxi centrelines) of an apt.dat's lines, in fwd's metres. Pavement no aircraft reaches is left out,
    unless every"""
    rings, ring, polys, lineal, nodes, seeds = [], [], [], [], {}, []
    on = False

    def close():
        if rings:
            g = Polygon(rings[0]).buffer(0)
            for r in rings[1:]:
                g = g.difference(Polygon(r).buffer(0))
            polys.append(g)
        rings.clear()
    for l in lines:
        w = l.split()
        if not w:
            continue
        if w[0] in ('111', '112', '113', '114', '115', '116'):
            if on:
                ring.append((float(w[2]), float(w[1])))
                if w[0] in ('113', '114'):
                    if len(ring) > 2:
                        rings.append(fwd(np.array(ring)))
                    ring = []
            continue
        if on:
            close(); ring = []
        on = w[0] == '110'
        if w[0] == '100':
            a, b = fwd(np.array([[float(w[10]), float(w[9])], [float(w[19]), float(w[18])]]))
            g = LineString([a, b]).buffer(float(w[1]) / 2, cap_style='flat'); polys.append(g); seeds.append(g)
        elif w[0] == '1201':
            nodes[w[4]] = fwd(np.array([[float(w[2]), float(w[1])]]))[0]
        elif w[0] == '1202' and w[1] in nodes and w[2] in nodes:
            lineal.append(LineString([nodes[w[1]], nodes[w[2]]]))
        elif w[0] == '1300':
            seeds.append(shapely.Point(fwd(np.array([[float(w[2]), float(w[1])]]))[0]))
    close()
    g = shapely.union_all([p for p in polys if not p.is_empty], grid_size=0.01); reach = shapely.union_all(seeds + lineal)
    if not every:
        g = shapely.union_all([p for p in shapely.get_parts(g) if p.intersects(reach)])
    return g, lineal, reach


def _runways(lines, fwd):
    """the runways of an apt.dat's lines, as lines"""
    ends = [l.split() for l in lines if l.startswith('100 ')]
    return shapely.union_all([LineString(fwd(np.array([[float(w[10]), float(w[9])], [float(w[19]), float(w[18])]]))) for w in ends] or [Polygon()])


def _runway_areas(lines, fwd):
    """the runways of an apt.dat's lines, as their paved strips"""
    out = []
    for w in (l.split() for l in lines if l.startswith('100 ')):
        line = LineString(fwd(np.array([[float(w[10]), float(w[9])], [float(w[19]), float(w[18])]])))
        out.append(line.buffer(float(w[1]) / 2, cap_style='flat'))
    return shapely.union_all(out) if out else Polygon()


class _Groups:
    def __init__(self, n):
        self.up = list(range(n))

    def __call__(self, i):
        while self.up[i] != i:
            self.up[i] = self.up[self.up[i]]; i = self.up[i]
        return i

    def join(self, items):
        items = list(items)
        for i in items[1:]:
            self.up[self(i)] = self(items[0])


def _level(w, t):
    """(the triangles of a model that lie level, their areas), heights MSL"""
    T = w[t]; n = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]); a = np.linalg.norm(n, axis=1) / 2
    k = (np.abs(n[:, 2]) > 1.9 * a) & (a > 0.5)
    return T[k], a[k]


def _faces(T):
    """f(points) -> the height of the nearest of these faces, the largest where several are"""
    flat = shapely.polygons(T[:, :, :2]); order = np.argsort(-shapely.area(flat)); T, flat = T[order], flat[order]; tree = shapely.STRtree(flat)
    n = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0])

    def z(q):
        out = np.zeros(len(q))
        for k, p in enumerate(q):
            i = int(np.min(tree.query_nearest(shapely.Point(p))))
            on = shapely.get_coordinates(shapely.shortest_line(flat[i], shapely.Point(p)))[0]           # no slope beyond the face itself
            out[k] = T[i, 0, 2] - (n[i, 0] * (on[0] - T[i, 0, 0]) + n[i, 1] * (on[1] - T[i, 0, 1])) / n[i, 2]
        return out
    return z


def _flat(g, s):
    """[(part of g, a shape like s)]: cut until the heights of each lie in one plane, which is then its height. What is left of a
    kink (a ramp's sharp bend) is small, and its edge becomes a wall"""
    q = np.array(g.exterior.coords)[:-1]; h = s.z(q); m = q.mean(0); a = np.column_stack([q - m, np.ones(len(q))])
    c = np.linalg.lstsq(a, h, rcond=None)[0]
    if np.abs(a @ c - h).max() <= PLANE_M or g.area < KINK_M2:
        return [(g, P._Shape(s.kind, s.layer, [g], lambda p: (np.asarray(p, float)[:, :2] - m) @ c[:2] + c[2], feature=s.feature, cut=s.cut))]
    e = np.linalg.eigh(np.cov((q - m).T))[1][:, 1]; t = (q - m) @ e; o = m + e * (t.min() + t.max()) / 2; n = np.array([-e[1], e[0]]) * 1e4
    return [f for p in shapely.get_parts(ops.split(g, LineString([o - n, o + n]))) if p.area > P.SNAP_M for f in _flat(p, s)]


def _levels(ws):
    """{cell: heights of the level faces there}"""
    out = collections.defaultdict(set)
    for w, t in ws:
        T, _ = _level(w, t)
        for (x, y), h in zip(np.floor(T[:, :, :2].reshape(-1, 2) / P.CELL_M).astype(int).tolist(), np.repeat(T[:, :, 2].mean(1), 3).round(2).tolist()):
            out[x, y].add(h)
    return out


def _joint_level(loose, fixed, guess):
    """The ground's height under models that follow it, by the floors they share with models of fixed height: the one most places
    agree on near guess, or None"""
    a, b = _levels(loose), _levels(fixed); d = []
    for (x, y), hs in b.items():
        for c in ((x, y), (x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1)):
            d += [round(f - g, 1) for f in hs for g in a.get(c, ()) if abs(f - g - guess) < JOINT_M]
    n = collections.Counter(d); near = {k: n[k] + n[round(k - 0.1, 1)] + n[round(k + 0.1, 1)] for k in n}
    if not near:
        return None
    best = max(near, key=near.get); rest = max((c for k, c in near.items() if abs(k - best) > 0.35), default=0)
    if near[best] < JOINTS or near[best] < 1.5 * rest:
        return None
    return float(np.median([x for x in d if abs(x - best) < 0.15]))


_SPREAD = np.array([(a, b, 6 - a - b) for a in range(7) for b in range(7 - a)], float) / 6     # points over a triangle


def _decks(models, z_at, lanes, surface_at, shaped=None):
    """[(polygon, f(points) -> its top, f(points) -> its underside)]: what taxiways cross over ground the package shapes"""
    if not lanes:
        return []
    tree = shapely.STRtree(lanes); tris, room = [], []
    for w, t in models:
        if not len(tree.query(shapely.box(*w[:, :2].min(0), *w[:, :2].max(0)), predicate='intersects')):
            continue
        T, a = _level(w, t)
        if not len(T):
            continue
        q = np.einsum('sk,tkd->tsd', _SPREAD, T); over = (q[..., 2] - z_at(q[..., :2].reshape(-1, 2)).reshape(len(T), -1))
        k = ((over > ROOM_M) & (over < HIGH_M)).any(axis=1)          # a slab over a road only between its corners: KPHX TaxiwayBridgeC
        if shaped is not None:          # a face far larger than the author's strip under it (KPHX TaxiwayBridgeB: 2 faces, 10006 m2)
            for i in np.nonzero(~k)[0]:
                g = shapely.Polygon(T[i, :, :2]).intersection(shaped)
                if not g.is_empty and g.area > 1.0:
                    c = shapely.get_coordinates(shapely.segmentize(g.boundary, 5.0)); c = np.vstack([c, shapely.get_coordinates(g.representative_point())])
                    a = T[i]; n = np.cross(a[1] - a[0], a[2] - a[0])
                    if abs(n[2]) > 1e-9:
                        top = a[0, 2] - ((c - a[0, :2]) * n[:2]).sum(1) / n[2]; d = top - z_at(c)
                        k[i] = bool(((d > ROOM_M) & (d < HIGH_M)).any())
        if k.any():                     # its faces with room over the author's ground (all of them took KDFW's Skylink, 144 ha)
            tris.append(T[k]); room.append(k[k])
    tris = np.concatenate(tris) if tris else np.zeros((0, 3, 3)); room = np.concatenate(room) if room else np.zeros(0, bool)
    if not len(tris):
        return []
    flat = shapely.make_valid(shapely.polygons(tris[:, :, :2])); area = shapely.area(flat); n = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    # faces that run on into each other at one height are one surface, however it slopes: a deck, its underside, a kerb
    surface = _Groups(len(tris)); i, j = shapely.STRtree(flat).query(flat, predicate='dwithin', distance=0.3); k = i < j; i, j = i[k], j[k]
    ends = shapely.get_coordinates(shapely.shortest_line(flat[i], flat[j])).reshape(-1, 2, 2)
    at = lambda t, q: tris[t, 0, 2] - ((q - tris[t, 0, :2]) * n[t, :2]).sum(1) / n[t, 2]
    for x, y in zip(*(e[np.abs(at(i, ends[:, 0]) - at(j, ends[:, 1])) < SAME_DECK_M] for e in (i, j))):
        surface.join((x, y))
    of = np.array([surface(x) for x in range(len(tris))]); z = tris[:, :, 2].mean(1); found, out, done = [], [], Polygon()
    for g in np.unique(of):
        up = np.nonzero(of == g)[0]
        if area[up].sum() >= DECK_M2 and room[up].any():
            found.append((np.average(z[up], weights=area[up]), up))
    for _, up in sorted(found, key=lambda f: -f[0]):
        side = np.linalg.norm(tris[up] - np.roll(tris[up], 1, axis=1), axis=2).max(axis=1); road = up[2 * area[up] / side > KERB_M]      # no kerbs
        body = shapely.union_all(flat[up], grid_size=0.01).buffer(1.0, join_style='mitre').buffer(-1.0, join_style='mitre')
        body = shapely.difference(shapely.union_all(P._polygons(shapely.make_valid(body))), done, grid_size=0.01)
        top = _faces(tris[road if len(road) else up])
        for q in shapely.get_parts(body):
            if q.area < DECK_M2 or sum(lanes[i].intersection(q).length for i in tree.query(q, predicate='intersects')) < 15.0:
                continue
            ends = shapely.get_coordinates(shapely.union_all([lanes[i] for i in tree.query(q, predicate='intersects')]).intersection(q.buffer(BESIDE_M).exterior))
            step = np.abs(surface_at(ends) - top(ends)) if len(ends) else np.zeros(1)
            if np.nanmin(step, initial=math.inf) > CLIMB_M and not np.isnan(step).all():
                continue                                                     # no taxiway reaches it: a roof
            near = np.nonzero(shapely.intersects(flat, q) & (area > 20.0))[0]; under = near[z[near] < top(tris[near][:, :, :2].mean(1)) - 0.4] if len(near) else near
            out.append((Polygon(q.exterior).simplify(LINE_M), top, _faces(tris[under]) if len(under) else (lambda p, f=top: f(p) - DECK_T_M))); done = shapely.union_all([done, q], grid_size=0.01)
    return out


def _ends(f, fwd):
    """The two ends of a ramp, as lines across it: square, half its width beyond its line"""
    q = fwd(np.array(f['geometry']['coordinates'], float)[:, :2]); w = f['properties']['width_m'] / 2; out = []
    for a, b in ((q[0], q[1]), (q[-1], q[-2])):
        d = (a - b) / max(np.hypot(*(a - b)), 1e-9); n = np.array([-d[1], d[0]]) * w
        out.append(LineString([a + d * w - n, a + d * w + n]))
    return out


def _bodies(buildings, lanes):
    """[the area each building's walls enclose, or an empty one]. Packages draw the apron on under them, but no aircraft gets there.
    buildings: [[(points, triangles, f(points) -> the ground's height there)] of one building]"""
    street = shapely.union_all(lanes).buffer(LANE_M) if lanes else Polygon()

    def one(parts):
        walls, cells, top = [], [], 0.0
        for w, t, ground in parts:
            over = w[:, 2] - ground(w[:, :2]); low, high = (over < P.TOUCH_M) & (over > -DEEP_M), over > STRIP_M
            top = max(top, float(np.nanmax(over, initial=0.0))); k = low[t].any(axis=1) & high[t].any(axis=1)
            if not k.any():
                continue
            t = t[k]; m = low[t]; cells.append(np.unique(np.floor(w[t[m]][:, :2] / P.CELL_M).astype(int), axis=0))
            b = t[m.sum(axis=1) == 2]                                       # a wall is often two long triangles: the line between its feet
            if len(b):
                feet = w[b[low[b]].reshape(-1, 2)][:, :, :2]; walls.append(shapely.buffer(shapely.linestrings(feet), 0.5))
        if not cells or top < WALL_HIGH_M:
            return Polygon()
        c = np.unique(np.concatenate(cells), axis=0) * P.CELL_M; walls.append(shapely.box(c[:, 0], c[:, 1], c[:, 0] + P.CELL_M, c[:, 1] + P.CELL_M))
        g = shapely.union_all(np.concatenate(walls), grid_size=0.01).buffer(BODY_CLOSE_M, join_style='mitre').buffer(-BODY_CLOSE_M, join_style='mitre')
        g = shapely.union_all([Polygon(q.exterior) for q in shapely.get_parts(g) if q.geom_type == 'Polygon'])
        g = g.buffer(-BODY_M, join_style='mitre').buffer(BODY_M, join_style='mitre').simplify(0.7)
        return g.difference(street) if g.intersects(street) else g
    # shapely works outside Python's lock: 39 of the writer's 97 s at KDFW were here
    with concurrent.futures.ThreadPoolExecutor(os.cpu_count() or 4) as pool:
        return list(pool.map(one, buildings))


def _foot_level(parts):
    """The height most of a building's walls start at, by their length; None without walls"""
    run = collections.Counter()
    for w, t in parts:
        T = w[t]; z = T[:, :, 2]; high = np.ptp(z, axis=1) > STRIP_M
        T, z = T[high], z[high]
        for lo, size in zip((z.min(1) * 4).round().astype(int).tolist(), np.hypot(np.ptp(T[:, :, 0], axis=1), np.ptp(T[:, :, 1], axis=1)).tolist()):
            run[lo] += size
    return max(run, key=run.get) / 4 if run else None


def _parts(g):
    return [p for p in shapely.get_parts(g) if p.geom_type in ('LineString', 'LinearRing') and p.length > LINE_M]


def _chains(g):
    g = [p for p in shapely.get_parts(g) if p.geom_type in ('LineString', 'LinearRing')]
    return _parts(ops.linemerge(g)) if len(g) > 1 else _parts(shapely.union_all(g)) if g else []


def _side(q, g):
    """On which side of the line q the piece g lies, over the line's whole length"""
    q = shapely.get_coordinates(shapely.segmentize(shapely.LineString(q), 5.0)); d = np.diff(q, axis=0); size = np.hypot(*d.T); long = size > 1e-6
    m = (q[:-1] + q[1:])[long] / 2; n = np.column_stack([-d[:, 1], d[:, 0]])[long] / size[long, None] * SIDE_M
    left, right = (float(size[long][shapely.intersects(g, shapely.points(m + k * n))].sum()) for k in (1, -1))
    return 'left' if left > right else 'right'


def _level_with(q, z, g, z_at, lanes=None):
    """The runs of the line q (on the edge of g) where the ground just outside lies within CUT_M of z(points). Where the package
    shapes none there (KPHX: the gap between two taxiway bridges), the runs that cross a taxi route, not those along it"""
    q = shapely.get_coordinates(shapely.segmentize(LineString(q), 5.0)); d = np.diff(q, axis=0); size = np.maximum(np.hypot(*d.T), 1e-9)
    m = (q[:-1] + q[1:]) / 2; n = np.column_stack([-d[:, 1], d[:, 0]]) / size[:, None] * 1.5
    out = np.where(shapely.contains_xy(g, *(m + n).T)[:, None], m - n, m + n); beside = z_at(out); ok = ~(z(m) - beside > CUT_M)
    if lanes is not None and np.isnan(beside).any():
        tree = shapely.STRtree(lanes); i, j = tree.query_nearest(shapely.points(m), return_distance=False)
        j = j[np.unique(i, return_index=True)[1]]          # one route per point: equally near ones (KDFW) come as several
        a = np.array([shapely.get_coordinates(lanes[x])[[0, -1]] for x in j]); u = a[:, 1] - a[:, 0]
        along = np.abs((u * d).sum(1)) / np.maximum(np.hypot(*u.T) * size, 1e-9) > 0.5
        ok &= ~(np.isnan(beside) & along)
    runs, run = [], []
    for k in range(len(m)):
        if ok[k]:
            run = run or [q[k]]; run.append(q[k + 1])
        elif run:
            runs.append(np.array(run)); run = []
    return runs + ([np.array(run)] if run else [])


def _crossed(g, lanes):
    """The sides of a deck g that taxi routes cross, whole: pavement meets them at the deck's height, whatever lies below"""
    q = np.array(g.exterior.coords); out = []
    for k in range(len(q) - 1):
        side = LineString(q[k:k + 2]); d = q[k + 1] - q[k]; size = np.hypot(*d)
        if size < 1.0:
            continue
        for lane in lanes:
            x = lane.intersection(side)
            if x.is_empty:
                continue
            c = shapely.get_coordinates(lane); j = int(np.argmin(np.hypot(*(c[:-1] + c[1:] - 2 * shapely.get_coordinates(x)[0]).T)))
            u = c[min(j + 1, len(c) - 1)] - c[j]
            if abs(u @ d) < 0.7 * max(np.hypot(*u) * size, 1e-9):           # across the side, not along it
                out.append(q[k:k + 2]); break
    return out


def _on_ground(g, top, bottom, z_at, areas, cell=2.0):
    """[(deck, top, bottom)]: g without where the author's ground reaches up into the slab (KDFW: a bridge's end on its abutment
    pad), which is ground, not a deck over it"""
    x0, y0, x1, y1 = g.bounds; xs, ys = np.meshgrid(np.arange(x0 + cell / 2, x1, cell), np.arange(y0 + cell / 2, y1, cell))
    q = np.column_stack([xs.ravel(), ys.ravel()]); q = q[shapely.contains_xy(g, *q.T)]
    if not len(q):
        return [(g, top, bottom)]
    up = z_at(q) > bottom(q) + 0.05
    if not up.any():
        return [(g, top, bottom)]
    near = shapely.union_all(shapely.box(*(q[up] - cell / 2).T, *(q[up] + cell / 2).T)).buffer(1.5 * cell, join_style='mitre')
    pts = shapely.points(q[up]); solid = shapely.union_all([a for a in areas if shapely.intersects(a, pts).any()]).intersection(near)   # to the author's own edges
    return [(p, top, bottom) for p in P._polygons(g.difference(solid)) if p.area >= DECK_M2]


def _canopy(parts, z_at):
    """the ground under a roof on posts whose feet stand further apart than any aircraft's wheels (KPHX's BLD_42, 76 m, a taxi route
    under it), else nothing: it has no walls to know it by, and on sloping ground its feet would not all meet it"""
    feet, roof = [], []
    for w, t in parts:
        over = w[:, 2] - z_at(w[:, :2]); feet.append(w[np.abs(over) < P.TOUCH_M][:, :2]); high = t[(over[t] > ROOF_M).all(axis=1)]
        if len(high):
            f = shapely.polygons(w[high][:, :, :2]); roof.append(f[shapely.area(f) > 0.01])
    feet = np.concatenate(feet) if feet else np.zeros((0, 2))
    if not len(feet) or not roof or math.hypot(*np.ptp(feet, axis=0)) < CANOPY_M:
        return Polygon()
    g = shapely.union_all(np.concatenate(roof), grid_size=0.01).buffer(1.0, join_style='mitre').buffer(-1.0, join_style='mitre')
    g = shapely.union_all([p for p in shapely.get_parts(g) if p.area >= DECK_M2])
    return g if g.area and shapely.minimum_rotated_rectangle(shapely.multipoints(feet)).intersection(g).area > 0.5 * g.area else Polygon()


def _feet(parts, z_at):
    """the ground under the feet of a model too long to follow sloping ground, or nothing: its parts keep one height (KDFW's cargo ramp:
    145 m of stands and containers in one model, KPHX's shelters)"""
    p = [w[np.abs(w[:, 2] - z_at(w[:, :2])) < P.TOUCH_M][:, :2] for w, _ in parts]; p = np.concatenate(p) if p else np.zeros((0, 2))
    if not len(p) or math.hypot(*np.ptp(p, axis=0)) < CANOPY_M:
        return Polygon()
    c = np.unique(np.floor(p / P.CELL_M).astype(int), axis=0) * P.CELL_M
    return shapely.union_all(shapely.box(c[:, 0], c[:, 1], c[:, 0] + P.CELL_M, c[:, 1] + P.CELL_M))


def _steps(seen):
    """the lines where two of the author's shapes meet more than STEEP_M apart: a retaining wall, a terrace. seen: [(what shows of a shape, the shape)]"""
    polys = [g for a, _ in seen for g in P._polygons(a)]; own = [s for a, s in seen for _ in P._polygons(a)]; out = []
    for i, j in zip(*shapely.STRtree(polys).query(polys, predicate='dwithin', distance=JOIN_M)) if polys else ():
        if i < j:
            line = polys[i].boundary.intersection(polys[j].buffer(2 * JOIN_M))
            for l in _chains(line):
                q = shapely.get_coordinates(shapely.segmentize(l, 5.0)); d = np.abs(own[i].z(q) - own[j].z(q)) > STEEP_M
                out += [LineString(q[k:k + 2]) for k in np.nonzero(d[:-1] & d[1:])[0]]
    return shapely.union_all(out) if out else Polygon()


def _airside_only(stack, paved, strips, lanes, reach, cover, solid):
    """The author's ground that is only pavement for aircraft, which is left to XPTerrainBuilder: room to grade between the runways and
    the buildings (owner 2026-12-20). paved: apt.dat's pavement; strips: its runways; cover: decks; solid: what stands on the ground
    (buildings, decks). A shape that is mostly runway goes whole; of the others what aircraft reach. A road or a ramp that a taxi route
    only crosses stays, and so does pavement no route or stand reaches. Then what is left between: level ground without a building,
    a road or a bridge"""
    paved = shapely.union_all([paved, strips]).difference(solid); shapely.prepare(paved); used = reach.difference(cover.buffer(JOIN_M))
    way = shapely.union_all(lanes).difference(cover).buffer(LANE_M, cap_style='flat') if lanes else Polygon()
    done, gone, left, seen = Polygon(), [], [], []
    for s in stack:
        a = s.area.difference(done); done = shapely.union_all([done, s.area])
        if a.is_empty:
            continue
        seen.append((a, s))
        flat = s.kind == 'flatten' and not s.cut
        if s.area.intersection(strips).area > 0.5 * s.area.area:
            g = a.difference(solid)
        else:
            parts = [p for p in P._polygons(a.intersection(paved)) if p.intersects(used) and (flat or p.intersection(way).area > ALONG_SHARE * p.area)]
            g = shapely.union_all(parts) if parts else Polygon()
        gone.append(g); left += [(p, flat) for p in P._polygons(a.difference(g))]
    gone = shapely.union_all(gone); near = gone.buffer(JOIN_M)
    if gone.is_empty:
        return gone
    polys = [p for p, _ in left]; group = _Groups(len(polys))
    for i, j in zip(*shapely.STRtree(polys).query(polys, predicate='dwithin', distance=JOIN_M)) if polys else ():
        group.join((int(i), int(j)))
    held = {group(i) for i, (p, flat) in enumerate(left) if not flat or p.intersects(solid)}; beside = {group(i) for i, p in enumerate(polys) if p.intersects(near)}
    gone = shapely.union_all([gone, *[p for i, p in enumerate(polys) if group(i) in beside - held]])
    # a strip of it stays round all that is kept: the pavement meets a retaining wall or a building at the author's height (owner 2026-12-21)
    kept = shapely.union_all([solid, _steps(seen), *[p for i, p in enumerate(polys) if group(i) not in beside - held]], grid_size=0.01)
    return gone.difference(kept.buffer(EDGE_KEEP_M, join_style='mitre', mitre_limit=1.5))


def _facing(line, g, open_, out_m=1.5, least=1.0):
    """The runs of line (on g's edge), at least 1 m long, where the ground out_m beyond g lies in open_"""
    q = shapely.get_coordinates(shapely.segmentize(line, 1.0)); d = np.diff(q, axis=0); size = np.maximum(np.hypot(*d.T), 1e-9)
    m = (q[:-1] + q[1:]) / 2; n = np.column_stack([-d[:, 1], d[:, 0]]) / size[:, None] * out_m
    out = np.where(shapely.contains_xy(g, *(m + n).T)[:, None], m - n, m + n); ok = shapely.contains_xy(open_, *out.T)
    runs, run = [], []
    for k in range(len(m)):
        if ok[k]:
            run.append(k)
        if (not ok[k] or k == len(m) - 1) and run:
            r = LineString(q[run[0]:run[-1] + 2])
            if r.length >= least:
                runs.append(r)
            run = []
    return runs


def _edge(line, q, z, g, z_at, kind):
    """What _one_pavement needs of an edge where a piece g (kind) and aircraft pavement lie side by side"""
    p = shapely.get_coordinates(shapely.segmentize(line, 10.0)); m, d = (q[0] + q[1]) / 2, q[1] - q[0]; n = np.array([-d[1], d[0]]) / max(np.hypot(*d), 1e-9)
    left = _side(q, g) == 'left'; beyond = m + n * (-1.5 if left else 1.5)
    out = z_at(beyond[None])[0]; level = float(np.interp(0.5, np.linspace(0, 1, len(z)), z))
    weight = line.length * {'deck': 1000.0, 'pad': 1.0, 'floor': 0.2}[kind] * (10.0 if abs(out - level) < P.TOUCH_M else 0.1 if abs(out - level) > CUT_M else 1.0)
    return {'q': q, 'out': out, 'cut': kind == 'floor' and out - level > KERB_M, 'z': np.asarray(z, float), 'p': p, 'h': C._along(q, z, p), 'weight': weight, 'side': 'left' if left else 'right'}


def _one_pavement(lines):
    """(the edges of one structure that one pavement can meet without more than C.SLOPE between any two, [(another edge, the
    pavement's height along it)]). Where two disagree the one with the less to say goes; a road's floor in a cut never counts"""
    p = np.concatenate([e['p'] for e in lines]); h = np.concatenate([e['h'] for e in lines]); of = np.repeat(np.arange(len(lines)), [len(e['p']) for e in lines])
    w = np.array([e['weight'] for e in lines]); clash = np.zeros((len(lines), len(lines)), bool)
    for a in range(0, len(p), 500):
        dist = np.hypot(p[a:a + 500, None, 0] - p[None, :, 0], p[a:a + 500, None, 1] - p[None, :, 1])
        i, j = np.nonzero(np.abs(h[a:a + 500, None] - h[None]) > C.SLOPE * dist + C.STEP_M - 0.002); clash[of[a + i], of[j]] = True
    clash |= clash.T; inside = clash.diagonal().copy(); np.fill_diagonal(clash, False); left = ~(inside | np.array([e['cut'] for e in lines]))
    while True:
        against = (clash & left[None]) @ w * left
        if not against.any():
            break
        left[int(np.argmax(against / w))] = False
    good = np.isin(of, np.nonzero(left)[0]); out = []
    for k in np.nonzero(~left)[0]:
        e = lines[k]
        if good.any():
            out.append((e, h[good][np.argmin(np.hypot(e['q'][:, None, 0] - p[good][None, :, 0], e['q'][:, None, 1] - p[good][None, :, 1]), axis=1)]))
        elif e['cut']:
            out.append((e, np.full(len(e['q']), e['out'])))                  # no pavement to go by: the package's ground beside it
    return [lines[k] for k in np.nonzero(left)[0]], out


def _one_sided(q, a, b):
    """[(points, a, b)] of the line q with the heights a and b along it, parted where one passes the other (a ramp that climbs out of its cut), and of
    the parts those with a step. None where a, the pavement, itself jumps from one level to another on the way: which of them lies there nobody knows"""
    d = a - b; over = np.nonzero(d[:-1] * d[1:] < 0)[0]
    if len(over) and (np.abs(np.diff(a)) > C.SLOPE * np.hypot(*np.diff(q, axis=0).T) + C.STEP_M).any():
        return []
    if len(over):
        f = (d[over] / (d[over] - d[over + 1]))[:, None]; t = np.column_stack([q, a, b]); t = np.insert(t, over + 1, t[over] + (t[over + 1] - t[over]) * f, axis=0)
        cuts = [0, *(over + np.arange(1, len(over) + 1)), len(t) - 1]; parts = [t[i:j + 1] for i, j in zip(cuts, cuts[1:])]; parts = [(t[:, :2], t[:, 2], t[:, 3]) for t in parts]
    else:
        parts = [(q, a, b)]
    return [p for p in parts if len(p[0]) > 1 and np.abs(p[1] - p[2]).max() > C.STEP_M]


def _off_pavement(lines, meets):
    """[(edge, the pavement's height along it)] of those edges one pavement cannot meet together with the edges it does meet. They have no say themselves"""
    if not meets:
        return []
    p = np.concatenate([e['p'] for e in meets]); h = np.concatenate([e['h'] for e in meets]); out = []
    for e in lines:
        near = lambda q: np.hypot(q[:, None, 0] - p[None, :, 0], q[:, None, 1] - p[None, :, 1])
        if (np.abs(e['h'][:, None] - h[None]) > C.SLOPE * near(e['p']) + C.STEP_M - 0.002).any():
            out.append((e, h[np.argmin(near(e['q']), axis=1)]))
    return out


def _samples(parts, box):
    """Points every metre along the edges of a model's triangles within box"""
    out = []
    for w, t in parts:
        T = w[t]; k = (T[..., 0].max(1) >= box[0]) & (T[..., 0].min(1) <= box[2]) & (T[..., 1].max(1) >= box[1]) & (T[..., 1].min(1) <= box[3]); T = T[k]
        a, b = T.reshape(-1, 3), T[:, [1, 2, 0]].reshape(-1, 3)
        if not len(a):
            continue
        e = np.unique(np.sort(np.stack([a, b], 1).round(2).view([('', float)] * 3).reshape(-1, 2), axis=1), axis=0).view(float).reshape(-1, 2, 3)
        n = np.minimum(np.ceil(np.linalg.norm(e[:, 1] - e[:, 0], axis=1)).astype(int), 2000) + 1; i = np.repeat(np.arange(len(e)), n)
        f = (np.arange(n.sum()) - np.repeat(np.cumsum(n) - n, n)) / np.maximum(n[i] - 1, 1); q = e[i, 0] + (e[i, 1] - e[i, 0]) * f[:, None]
        out.append(q[(q[:, 0] >= box[0]) & (q[:, 0] <= box[2]) & (q[:, 1] >= box[1]) & (q[:, 1] <= box[3])])
    return np.concatenate(out) if out else np.zeros((0, 3))


def _neighbours(points, parts, stands, group, log):
    """Joins the ground of buildings that touch and of a bridge's spans (thin decks near each other at one height). What is long and narrow (a track,
    a viaduct) joins nothing by touching: its two ends are different places. Returns how many pairs it joined"""
    from scipy.spatial import cKDTree
    keys = [k for k, p in points.items() if stands[k] is not None and np.ptp(p[:, :2], axis=0).max() >= P.BIG_M]; box = []
    for k in keys:
        r = shapely.get_coordinates(shapely.MultiPoint(points[k][:, :2]).minimum_rotated_rectangle)
        if len(r) < 5:
            box.append(None); continue
        d = r[1:3] - r[:2]; e = np.hypot(*d.T); i = int(e.argmax()); box.append((shapely.Polygon(r), e[i], e[1 - i], d[i] / e[i], r[:4].mean(0)))
    keys, box = [k for k, b in zip(keys, box) if b], [b for b in box if b]; done = 0
    if not keys:
        return 0
    tree = shapely.STRtree([b[0] for b in box]); label = lambda k: str(k[0])[:40]
    for i, j in sorted(zip(*tree.query([b[0] for b in box], predicate='dwithin', distance=SPAN_M))):
        if i >= j or group(stands[keys[i]]) == group(stands[keys[j]]):
            continue
        (g, la, wa, da, ca), (h, lb, wb, db, cb) = box[i], box[j]; a, b = points[keys[i]], points[keys[j]]; why = None
        if all(l >= 3 * w and w >= 6 and np.ptp(p[:, 2]) <= 4.0 for l, w, p in ((la, wa, a), (lb, wb, b))) and abs(a[:, 2].max() - b[:, 2].max()) <= 2.0:
            why = 'is a span of one bridge with'                                # KPHX's east road: spans side by side in steps
        elif g.distance(h) < TOUCHES_M and not any(l >= LONG_M and l >= 4 * w for l, w in ((la, wa), (lb, wb))):
            x0, y0, x1, y1 = g.buffer(TOUCHES_M).intersection(h.buffer(TOUCHES_M)).bounds
            p, q = (_samples(parts[keys[k]], (x0, y0, x1, y1)) for k in (i, j))
            if len(p) and len(q) and (cKDTree(q).query(p, distance_upper_bound=TOUCHES_M)[0] <= TOUCHES_M).sum() >= 3:
                why = 'touches'
        if why:
            group.join((stands[keys[i]], stands[keys[j]])); done += 1
            log(f'MSFS terrain 2: {label(keys[i])} {why} {label(keys[j])}: one structure')
    return done


def _resting(fixed, models, houses, owner, stands, large):
    """Smaller objects whose underside lies on the level faces of a building (a trailer on a deck, the train on its track) take
    that building's structure"""
    big = set(large); T, of = [], []
    for k in houses:
        t, _ = _level(fixed[k], models[k][6]); T.append(t); of += [k] * len(t)
    if not of:
        return
    T = np.concatenate(T); n = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]); tree = shapely.STRtree(shapely.polygons(T[:, :, :2]))
    for key, w in fixed.items():
        if key in big or key in stands:
            continue
        low = w[w[:, 2] < w[:, 2].min() + 0.3]
        if not len(low):
            continue
        i, j = tree.query(shapely.points(low[:, :2]), predicate='intersects')
        if not len(i):
            continue
        z = T[j, 0, 2] - ((low[i, :2] - T[j, 0, :2]) * n[j, :2]).sum(1) / n[j, 2]; on = np.abs(z - low[i, 2]) < P.TOUCH_M
        if on.any() and len(set(i[on])) >= 0.5 * len(low):
            owner[key] = owner[of[collections.Counter(j[on]).most_common(1)[0][0]]]


def _corners(pieces):
    """Where two pieces at different heights meet in no more than a corner there is no room for a wall: the lower one loses it"""
    polys = [p[0] for p in pieces]; tree = shapely.STRtree(polys); cut = {}
    for i, j in zip(*tree.query(polys, predicate='dwithin', distance=2 * P.SNAP_M)):
        if i < j:
            both = polys[i].intersection(polys[j].buffer(2 * P.SNAP_M))
            for c in shapely.get_parts(both.buffer(LINE_M / 2)):
                a, b, x, y = c.bounds
                if max(x - a, y - b) < 3 * LINE_M:
                    q = np.array([[(a + x) / 2, (b + y) / 2]]); u, v = pieces[i][1].z(q)[0], pieces[j][1].z(q)[0]
                    if not abs(u - v) <= C.STEP_M:                          # or one has no height yet: that one
                        cut.setdefault(j if u > v or np.isnan(v) else i, []).append(shapely.box(a - LINE_M, b - LINE_M, x + LINE_M, y + LINE_M))
    out = []
    for k, (g, s, kind) in enumerate(pieces):
        out += [(q, s, kind) for p in P._polygons(g.difference(shapely.union_all(cut[k]))) for q in P._no_holes(p)] if k in cut else [(g, s, kind)]
    return out


def _walls(a, za, b, zb, others=None):
    """[(line, tops, feet, low side)] where two pieces that touch differ in height; not where others lie beyond a (KDFW)"""
    out = []; beyond = shapely.box(*a.buffer(5.0).bounds).difference(others.difference(b.buffer(2 * JOIN_M))) if others is not None and not others.is_empty else None
    for line in _chains(a.boundary.intersection(b.buffer(2 * P.SNAP_M))):
        q = shapely.get_coordinates(shapely.segmentize(line, 25.0)); d = za(q) - zb(q); over = np.nonzero(d[:-1] * d[1:] < 0)[0]; run = []
        if len(over):                                                        # the pieces cross: each side of that is a wall of its own
            q = np.insert(q, over + 1, q[over] + (q[over + 1] - q[over]) * (d[over] / (d[over] - d[over + 1]))[:, None], axis=0); d = za(q) - zb(q)
        sign = [0 if not max(abs(x), abs(y)) > C.STEP_M else (1 if x + y > 0 else -1) for x, y in zip(d, d[1:])]
        for k in range(len(sign) + 1):
            if k < len(sign) and sign[k] and (not run or sign[k] == sign[run[-1]]):
                run.append(k); continue
            if run:
                r = q[run[0]:run[-1] + 2]; s = sign[run[0]]; hi, lo = (za(r), zb(r)) if s > 0 else (zb(r), za(r))
                low = b if s > 0 else a
                for f in ([LineString(r)] if beyond is None else _facing(LineString(r), a, beyond, 3 * JOIN_M, 0.0)):    # only where b lies beyond, not a third piece (KDFW)
                    f = shapely.get_coordinates(f); h1, h2 = za(f), zb(f)
                    if np.isnan(h1).any() or np.isnan(h2).any():
                        f, h1, h2 = r, (hi if s > 0 else lo), (lo if s > 0 else hi)
                    out.append((f, np.maximum(h1, h2), np.minimum(h1, h2), _side(f, low)))
            run = [k] if k < len(sign) and sign[k] else []
    return out


def build(fc, icao, tiles, apt_lines, gates=(), log=print, terrain=None, facades=None, agp=None, converter='', kept=None, parts_of=None, bare=None):
    """tiles: {DSF path in the pack: [(kind, lat, lon, heading, height, vertices, triangles)] in the order of its rows}, kind 'ground',
    'agl' or 'msl'; vertices None for an object without a mesh. Returns the document, without the DSFs' sha256, the pavement pads stay off, as
    [lon, lat], and {(DSF, row): height over the ground} of the fixed rows that touch none of the ground and the taxi routes: the caller writes those rows
    OBJECT_AGL before anything else (the document counts them as such, at their place). terrain(lat, lon) -> the height X-Plane draws;
    facades, agp: {DSF: number}; kept: P.ground's answer, where it is known; parts_of: {(DSF, row): the model the row is a part of}"""
    apt_lines = list(apt_lines)
    stack, origin = P.shapes(fc); fwd, back = P.metres(origin); z_at = P._on_shapes(stack); air, lanes, reach = pavement(apt_lines, fwd); shapely.prepare(reach)
    rows = [(name, n, r) for name, rs in tiles.items() for n, r in enumerate(rs)]
    models = {}
    for name, n, (kind, la, lo, h, z, v, t) in rows:
        if v is not None and len(t):
            models[name, n] = (la, lo, h, z if kind == 'msl' else None, z if kind == 'agl' else 0.0, v, t)
    kept = P.ground(stack, origin, models.values(), gates) if kept is None else kept; fixed = {}
    for key, (la, lo, h, msl, above, v, t) in models.items():
        if msl is not None:
            fixed[key] = P._world(la, lo, h, v, fwd) + [0, 0, msl]
    big = [(w, models[k][6]) for k, w in fixed.items() if max(np.ptp(w[:, 0]), np.ptp(w[:, 1])) >= P.BIG_M]
    for la, lo, h, msl, above, v, t in models.values():                      # one that follows the terrain, on ground of the package
        if msl is None and max(np.ptp(v[:, 0]), np.ptp(v[:, 2])) >= P.BIG_M:
            z = z_at(fwd(np.array([[lo, la]])))[0]
            if not np.isnan(z):
                big.append((P._world(la, lo, h, v, fwd) + [0, 0, z + above], t))
    def surface_at(q):
        """the author's ground, else X-Plane's, else nothing"""
        z = z_at(q)
        for i in np.nonzero(np.isnan(z))[0] if terrain is not None else ():
            c = back(q[i:i + 1])[0]; h = terrain(c[1], c[0]); z[i] = math.nan if h is None else h
        return z
    decks = [d for g, top, bottom in _decks(big, z_at, lanes, surface_at, shapely.union_all([s.area for s in stack])) for d in _on_ground(g, top, bottom, z_at, [s.area for s in stack])]
    cover = shapely.union_all([d[0] for d in decks]) if decks else Polygon()
    # buildings (the parts of one model stand on one point) on the package's ground; on none, with a height; following the terrain
    sites = collections.defaultdict(list)
    for key, (la, lo, h, msl, above, v, t) in models.items():
        if max(np.ptp(v[:, 0]), np.ptp(v[:, 2])) >= P.BIG_M:
            w = fixed.get(key)
            sites[la, lo, h, msl].append((P._world(la, lo, h, v, fwd) + [0, 0, above] if w is None else w, t))
    shaped = shapely.union_all([s.area for s in stack]); shapely.prepare(shaped); level = lambda z: lambda q: np.full(len(q), z)
    plans = [(0, z_at, msl, ws) for (_, _, _, msl), ws in sites.items() if msl is not None] \
        + [(1, level(0.0), None, ws) for (_, _, _, msl), ws in sites.items() if msl is None] \
        + [(2, level(msl), msl, ws) for (_, _, _, msl), ws in sites.items() if msl is not None]
    made = list(zip(plans, _bodies([[(w, t, ground) for w, t in ws] for _, ground, _, ws in plans], lanes)))
    # a model hung from a point above its own ground: the height most of its walls start at
    low = [(i, _foot_level(ws)) for i, ((rank, _, _, ws), g) in enumerate(made) if rank == 2 and g.area < BODY_M2]
    again = [(i, (2, level(z), z, made[i][0][3])) for i, z in low if z is not None]
    for (i, plan), g in zip(again, _bodies([[(w, t, plan[1]) for w, t in plan[3]] for _, plan in again], lanes)):
        made[i] = (plan, g)
    body = shapely.union_all([g for (rank, *_), g in made if rank == 0], grid_size=0.01); extra = []
    taken = shapely.union_all([body, shaped])
    levels_taken = []
    for (rank, ground, msl, _), g in sorted(made, key=lambda m: (m[0][0], m[0][2] if m[0][2] is not None else 0.0)):
        if rank == 2 and not g.is_empty:                                     # an upper floor beside or over lower ground is no ground
            near = z_at(shapely.get_coordinates(shapely.segmentize(g.buffer(BESIDE_M), 10.0)))
            if np.nanmin(near, initial=math.inf) < msl - CUT_M or any(z < msl - CUT_M and b.distance(g) < BESIDE_M for b, z in levels_taken):
                continue
            if terrain is not None:
                c = back(shapely.get_coordinates(g.representative_point()))[0]; t = terrain(c[1], c[0])
                if t is not None and msl - t > UPPER_M:
                    continue
        g = g.difference(taken) if rank else Polygon()
        g = g.buffer(-1.0, join_style='mitre').buffer(1.0, join_style='mitre').difference(taken)
        if g.area >= BODY_M2:
            levels_taken.append((g, math.nan if msl is None else msl)); extra.append(P._Shape('building', -math.inf, [g], level(math.nan if msl is None else msl))); taken = shapely.union_all([taken, g])
    # a taxi route on the package's ground without a bridge (the slabs before a bridge, where apt.dat has no pavement) is pavement too
    ways = shapely.union_all(lanes).buffer(LANE_M, cap_style='flat').intersection(shapely.union_all([s.area for s in stack if s.kind != 'flatten' or s.cut])) if lanes else Polygon()
    air = shapely.union_all([air, ways], grid_size=0.01)
    if ONE_UNIT:                     # all the author's ground, under aprons and taxiways too; never on a runway
        strips = _runway_areas(apt_lines, fwd); author = shapely.union_all([s.area for s in stack])
        if author.intersection(strips).area > 1.0:
            c = back(shapely.get_coordinates(author.intersection(strips).representative_point()))[0]
            log(f'MSFS terrain 2: {author.intersection(strips).area:.0f} m2 of the package\'s ground lie on runways (e.g. {c[1]:.5f}, {c[0]:.5f}): left out')
        # a building a little off the author's ground (KPHX's BLD_42), or one that follows it, stands on it as well
        under = [g for (rank, _, msl, _), g in made if rank and g.area >= BODY_M2 and g.intersects(shaped)
                 and (rank == 1 or np.nanmin(np.abs(z_at(shapely.get_coordinates(shapely.segmentize(g, 10.0))) - msl), initial=math.inf) < CUT_M)]
        under += [c.difference(cover) for (_, _, msl, ws), g in made if msl is not None and g.area < BODY_M2 for c in [_canopy(ws, z_at)] if not c.is_empty]
        under += [c for (_, _, msl, ws), _ in made if msl is not None for c in [_feet(ws, z_at)] if not c.is_empty]
        solid = shapely.union_all([cover, body, *[s.area for s in extra]]); stood = shapely.union_all([solid, *under], grid_size=0.01); gone = _airside_only(stack, air, strips, lanes, reach, cover, stood)
        log(f'MSFS terrain 2: {gone.area:.0f} of {author.area:.0f} m2 of the package\'s ground are only runway, taxiway or apron: left to XPTerrainBuilder')
        gone = shapely.union_all([gone, strips]); off = air.difference(shapely.union_all([author.difference(gone), solid]))
        bare_air = air.difference(shapely.union_all([author.difference(gone), cover]))      # off, and on under the buildings, as apt.dat has it
        clip = lambda a: a.difference(gone)
    else:
        off = air.difference(shapely.union_all([cover, body, *[s.area for s in extra]]))
        clip = lambda a: a.intersection(kept).difference(off)
    pieces, done = [], Polygon()                                             # (polygon, shape, kind)
    for s in stack:
        area = s.area.difference(done); done = shapely.union_all([done, s.area])
        area = clip(area)
        for piece in s.pieces if len(s.pieces) > 1 else [area]:
            for q in (P._polygons(piece.intersection(area), P.STRIP_M2) if len(s.pieces) > 1 else P._polygons(piece)):
                for g in P._no_holes(q):
                    pieces += [(g, s, 'pad')] if s.kind == 'flatten' and not s.cut else [(g, s, 'floor')] if ONE_UNIT else [(h, t, 'floor') for h, t in _flat(g, s)]
    for s in extra:
        pieces += [(g, s, 'pad') for q in P._polygons(s.area) for g in P._no_holes(q)]
    pieces = [(P.noded(g, s) if ONE_UNIT and kind == 'floor' else g, s, kind) for g, s, kind in _corners(pieces)]; polys = [p[0] for p in pieces]; tree = shapely.STRtree(polys); group = _Groups(len(pieces) + len(decks))
    pairs = [(i, j) for i, j in zip(*tree.query(polys, predicate='dwithin', distance=JOIN_M)) if i < j]
    for i, j in pairs:
        group.join((i, j))
    for k, (g, *_rest) in enumerate(decks):
        group.join([len(pieces) + k, *tree.query(g, predicate='intersects')])
    foot, stands, tied = {}, {}, 0
    for key, w in fixed.items():
        hull = shapely.MultiPoint(w[::max(1, len(w) // 400), :2]).convex_hull.buffer(0.3); foot[key] = hull
        if max(np.ptp(w[:, 0]), np.ptp(w[:, 1])) < P.BIG_M:
            continue
        touch = np.abs(w[:, 2] - z_at(w[:, :2])) < P.TOUCH_M; hit = set()
        if touch.any():
            hit = set(tree.query(shapely.points(np.unique(w[touch][:, :2].round(1), axis=0)), predicate='dwithin', distance=0.6)[1].tolist())
            if hit:
                stands[key] = min(hit)
        else:
            share = collections.Counter()
            for i in tree.query(hull, predicate='intersects'):
                share[group(i)] += hull.intersection(polys[i]).area
            hit = {i for i, a in share.items() if a > SPAN_SHARE * hull.area}
        if len({group(i) for i in hit}) > 1:
            tied += 1; group.join(hit)
    # the parts of one model (an object for each material) never come apart
    whole = collections.defaultdict(list)
    for key in fixed:
        name, n = key; kind, la, lo, h, z, _, _ = tiles[name][n]; model = (parts_of or {}).get(key)
        whole[(model, round(la, 7), round(lo, 7), round(h, 2), round(z, 2)) if model else key].append(key)
    for keys in whole.values():
        group.join({stands[k] for k in keys if k in stands})
    joined = _neighbours({model: np.concatenate([fixed[k] for k in keys]) for model, keys in whole.items()},
                         {model: [(fixed[k], models[k][6]) for k in keys] for model, keys in whole.items()},
                         {model: next((stands[k] for k in keys if k in stands), None) for model, keys in whole.items()}, group, log)
    if ONE_UNIT:                     # the author's airport as designed: all its ground at a level, and the decks, move as one
        group.join([i for i, (_, sh, _) in enumerate(pieces) if not np.isnan(sh.z(np.zeros((1, 2)))[0])] + list(range(len(pieces), len(pieces) + len(decks))))
    # every object with a fixed height: the ground most of it stands over, else the nearest, else what it stands beside
    owner, loose = {}, []
    large = [k for k in foot if max(np.ptp(fixed[k][:, 0]), np.ptp(fixed[k][:, 1])) >= P.BIG_M]; rest = []
    for key, hull in foot.items():
        if key in stands:
            owner[key] = group(stands[key]); continue
        share = collections.Counter()
        for i in tree.query(hull, predicate='intersects'):
            share[group(i)] += hull.intersection(polys[i]).area
        if share:
            owner[key] = share.most_common(1)[0][0]
        else:
            rest.append(key)
    houses = [k for k in large if k in owner]; ht = shapely.STRtree([foot[k] for k in houses])
    for key in rest:                                                         # what stands inside a building goes with it
        hull = foot[key]; own = [k for k in ht.query(hull.centroid, predicate='within')]
        if own:
            owner[key] = owner[houses[min(own, key=lambda k: foot[houses[k]].area)]]; continue
        near = tree.query_nearest(hull, max_distance=NEAR_M) if len(polys) else []
        if len(near):
            owner[key] = group(near[0])
        else:
            loose.append(key)
    _resting(fixed, models, houses, owner, stands, large)
    for keys in whole.values():
        own = [k for k in keys if k in owner]
        if own and len(keys) > 1:
            g = owner[max(own, key=lambda k: (k in stands, foot[k].area))]
            for k in keys:
                owner[k] = g
    loose = [k for k in loose if k not in owner]
    follow, at_ground = {}, {}

    def over_ground(name, n):
        """a row's height over the author's ground at its point, else over X-Plane's"""
        _, la, lo, _, z, _, _ = tiles[name][n]; g = z_at(fwd(np.array([[lo, la]])))[0]
        if np.isnan(g) and terrain is not None:
            if (la, lo) not in at_ground:
                at_ground[la, lo] = terrain(la, lo)
            g = math.nan if at_ground[la, lo] is None else at_ground[la, lo]
        return 0.0 if np.isnan(g) or abs(z - g) < C.STEP_M else z - g
    if loose and houses:                                                     # beside a building, not only over its ground
        ft = shapely.STRtree([foot[k] for k in owner]); have = list(owner)
        for key in loose:
            near = ft.query_nearest(foot[key], max_distance=0.5)
            if len(near):
                owner[key] = owner[have[near[0]]]
        loose = [k for k in loose if k not in owner]
    points = {}                                                              # fixed rows without a mesh (lights): with the nearest model
    for key in loose:
        follow[key] = over_ground(*key)
    keys = list(owner); kt = shapely.STRtree([foot[k] for k in keys])
    for name, n, (kind, la, lo, h, z, v, t) in rows:
        if kind == 'msl' and (name, n) not in owner and (name, n) not in follow:
            near = kt.query_nearest(shapely.Point(fwd(np.array([[lo, la]]))[0]), max_distance=NEAR_M) if keys else ()
            if len(near):
                points[name, n] = owner[keys[near[0]]]
            else:
                follow[name, n] = over_ground(name, n)
    owner.update(points)
    if ONE_UNIT and owner:                                               # and every object of fixed height with it
        group.join(sorted({group(g) for g in owner.values()}) + [i for i, (_, sh, _) in enumerate(pieces) if not np.isnan(sh.z(np.zeros((1, 2)))[0])][:1])
    owner = {k: group(g) for k, g in owner.items()}
    # buildings that follow the terrain among objects of fixed height: their ground needs a height too, or the two come apart
    sources, mixed = collections.Counter(), collections.defaultdict(list)
    for i, (g, s, _) in enumerate(pieces):
        if np.isnan(s.z(np.zeros((1, 2)))[0]):
            mixed[group(i)].append(i)
    with_rows = set(owner.values()); levels = {}
    follows = [(key, P._world(la, lo, h, v, fwd) + [0, 0, above], t) for key, (la, lo, h, msl, above, v, t) in models.items()
               if msl is None and max(np.ptp(v[:, 0]), np.ptp(v[:, 2])) >= P.BIG_M]
    boxes = shapely.STRtree([shapely.box(*w[:, :2].min(0), *w[:, :2].max(0)) for _, w, _ in follows]); both = collections.defaultdict(list)
    for key, g in owner.items():
        if g in mixed and key in fixed:
            both[g].append((fixed[key], models[key][6]))
    for g, members in mixed.items():
        if g not in with_rows or ONE_UNIT:     # one unit: ground the author left unshaped gets no guessed height (KPHX's fire
            continue                           # station got the road's, 6 m under the apron it stands at)
        area = shapely.union_all([polys[i] for i in members]); c = back(shapely.get_coordinates(area.centroid))[0]
        ws = [(follows[k][1], follows[k][2]) for k in boxes.query(area, predicate='intersects')]
        beside = [float(np.median(pieces[j][1].z(shapely.get_coordinates(polys[j])))) for i in members
                  for j in tree.query(polys[i], predicate='dwithin', distance=JOIN_M) if not np.isnan(pieces[j][1].z(np.zeros((1, 2)))[0])]
        guess = float(np.median(beside)) if beside else terrain(c[1], c[0]) if terrain is not None else None
        if guess is None:
            guess = float(np.median([w[:, 2].min() for w, _ in both[g]])) if both[g] else 0.0
        z = _joint_level(ws, both[g], guess); how = 'joints' if z is not None else 'beside' if beside else 'terrain'; sources[how] += 1
        for i in members:
            levels[i] = (guess if z is None else z, how)
    for i, (z, how) in levels.items():
        g, s, kind = pieces[i]; s = P._Shape('building', -math.inf, [g], level(z)); s.how = how; pieces[i] = (g, s, kind)
    # terminals and the roads between them are one complex and move as one (owner 2026-12-20; apart, KDFW's terminals would end up
    # metres off their road): from each group with roads, whatever stands near it, and near that, with no runway between
    count = collections.Counter(owner.values()); parts_of = collections.defaultdict(list)
    for i, (g, s, _) in enumerate(pieces):
        if not np.isnan(s.z(np.zeros((1, 2)))[0]):
            parts_of[group(i)].append(polys[i])
    near = {g: shapely.union_all(p) for g, p in parts_of.items() if count[g]}; left = set(near)
    roads = {group(i) for i, (_, _, kind) in enumerate(pieces) if kind == 'floor'} & left; runways = _runways(apt_lines, fwd)
    for start in sorted(roads, key=lambda g: -count[g]):
        todo = [start] if start in left else []; left.discard(start)
        while todo:
            a = near[todo.pop()]
            for g in [g for g in left if a.distance(near[g]) < COMPLEX_M and not shapely.shortest_line(a, near[g]).intersects(runways)]:
                left.discard(g); todo.append(g); group.join((start, g))
    # ground no object of fixed height stands on: part of the complex beside it, else no level of the package's has to be kept there
    whole = collections.defaultdict(list)
    for i, (_, s, _) in enumerate(pieces):
        if not np.isnan(s.z(np.zeros((1, 2)))[0]):
            whole[group(i)].append(polys[i])
    full = {group(g) for g, n in count.items() if n}; ground_of = {g: shapely.union_all(p) for g, p in whole.items() if g in full}
    for g, p in whole.items():
        if g in full:
            continue
        p = shapely.union_all(p); d, n = min(((a.distance(p), n) for n, a in ground_of.items()), default=(math.inf, None))
        if d < COMPLEX_M and not shapely.shortest_line(p, ground_of[n]).intersects(runways):
            group.join((n, g))
        elif not ONE_UNIT and not any(group(i) == g and kind == 'floor' for i, (_, _, kind) in enumerate(pieces)):
            for i, (a, _, kind) in enumerate(pieces):
                if group(i) == g:
                    pieces[i] = (a, P._Shape('building', -math.inf, [a], level(math.nan)), kind)
    owner = {k: group(g) for k, g in owner.items()}
    if ONE_UNIT:                     # ground without a height that touches the unit stays apart from it: it follows the terrain
        unit = set(owner.values()); group_of = group
        free = [i for i in range(len(pieces)) if group_of(i) in unit and np.isnan(pieces[i][1].z(np.zeros((1, 2)))[0])]
        apart = _Groups(len(pieces)); ft = shapely.STRtree([polys[i] for i in free])
        for a_, b_ in zip(*ft.query(np.array([polys[i] for i in free], dtype=object), predicate='dwithin', distance=JOIN_M)) if free else ():
            apart.join((free[a_], free[b_]))                     # free pads that touch each other are one
        free = set(free)
        group = lambda i: ('free', apart(i)) if i in free else group_of(i)
    ids = {}; number = lambda g: ids.setdefault(g, len(ids) + 1)
    for i in range(len(pieces)):
        number(group(i))
    objects = {}
    for name, rs in tiles.items():
        runs = collections.defaultdict(list)
        for n in range(len(rs)):
            if (name, n) in owner:
                r = runs[str(number(owner[name, n]))]
                if r and r[-1][1] == n - 1:
                    r[-1][1] = n
                else:
                    r.append([n, n])
        objects[name] = {'sha256': '', 'rows': len(rs), 'msl_rows': sum(b - a + 1 for r in runs.values() for a, b in r), 'fixed': dict(runs),
                         'agp': (agp or {}).get(name, 0), 'facades': (facades or {}).get(name, 0)}
    feats = []

    def add(kind, owner_, q, hs=None, **p):
        if kind == 'contact':           # never meeting ground of another height: kept APART_M back from it (KPHX: a bridge end's corner on the road below)
            for r in _apart(np.asarray(q), np.asarray(hs, float)):
                add('contact2', owner_, r[:, :2], r[:, 2], **p)
            return
        kind = kind.replace('contact2', 'contact')
        c = [[round(float(a), 9), round(float(b), 9)] + ([] if hs is None else [round(float(h), 3)])
             for (a, b), h in zip(back(np.asarray(q)), hs if hs is not None else [0] * len(q))]
        poly = C.SHAPES[kind] == 'Polygon'
        feats.append({'type': 'Feature', 'geometry': {'type': C.SHAPES[kind], 'coordinates': [c] if poly else c},
                      'properties': {'kind': kind, 'structure': number(owner_), **p}})
    def _apart(q, hs):
        line = LineString(q); p = shapely.get_coordinates(shapely.segmentize(line, 0.5)); h = C._along(q, hs, p); ok = np.ones(len(p), bool)
        for k in tree.query(line, predicate='dwithin', distance=APART_M):
            inner = polys[k].buffer(-0.01); inner = inner if inner.area else polys[k]
            at = shapely.get_coordinates(shapely.shortest_line(inner, shapely.points(p)))[0::2]
            zk = pieces[k][1].z(at)
            near = shapely.distance(polys[k], shapely.points(p)) <= APART_M
            ok &= ~(near & (np.abs(np.nan_to_num(zk, nan=0.0) - h) > C.TOUCH_DZ) & ~np.isnan(zk))
        if ok.all():
            return [np.column_stack([q, hs])]
        runs, run = [], []
        for k in range(len(p)):
            if ok[k]:
                run.append(k)
            if (not ok[k] or k == len(p) - 1) and run:
                if len(run) > 1 and LineString(p[run]).length >= 1.0:
                    runs.append(np.column_stack([p[run], h[run]]))
                run = []
        return runs
    held = shapely.union_all([polys[i] for i in range(len(pieces)) if not isinstance(group(i), tuple)]).buffer(2 * JOIN_M) if ONE_UNIT else None
    # ground under a building where the author shaped none would be the converter's own idea, by the building's height: none is written
    # (KMRY's terminal had 2.5 m of it in its ground floor). msfs_structures.json says how high the building stands
    made_up = {i for i, (g, s, kind) in enumerate(pieces) if ONE_UNIT and s.kind == 'building' and not hasattr(s, 'how') and not np.isnan(s.z(np.zeros((1, 2)))[0])}
    if made_up:
        log(f'MSFS terrain 2: no ground written under {len(made_up)} buildings the package has none for')
    for i, (g, s, kind) in enumerate(pieces):
        if isinstance(group(i), tuple):          # free ground beside the unit: a gap between them, which the terrain fills
            for h in [h for p in P._polygons(g.difference(held)) for h in P._no_holes(p)]:
                add(kind, group(i), np.array(h.exterior.coords), None, z=None)
            continue
        q = np.array(g.exterior.coords); z = s.z(q)
        if i in made_up:
            continue
        add(kind, group(i), q, None, z=None if np.isnan(z[0]) else round(float(z[0]), 3), **({'z_from': s.how} if hasattr(s, 'how') else {})) if kind == 'pad' else add(kind, group(i), q, z)
    for i, j in pairs:
        if i in made_up or j in made_up:
            continue
        others = shapely.union_all([polys[k] for k in tree.query(polys[i].buffer(1.0)) if k not in (i, j)] or [Polygon()]) if ONE_UNIT else None
        for r, top, low, side in _walls(polys[i], pieces[i][1].z, polys[j], pieces[j][1].z, others):
            add('wall', group(i), r, top, foot=[round(float(x), 3) for x in low], low=side, thickness_m=WALL_M, flush=False)
    edge = off.boundary.buffer(0.05); wide = off.buffer(-1.0).buffer(0.9) if ONE_UNIT else off
    edges, inner = collections.defaultdict(list), collections.defaultdict(list)
    room = bare_air.buffer(-1.0).buffer(0.9) if ONE_UNIT else Polygon(); rim = bare_air.boundary.buffer(0.05) if ONE_UNIT else Polygon(); shapely.prepare(room)
    for i, (g, s, kind) in enumerate(pieces):
        if i in made_up or np.isnan(s.z(np.zeros((1, 2)))[0]):
            continue                                         # its level is not the package's, so neither is the pavement's there
        ends = [c for c in _chains(g.boundary.intersection(edge).difference(cover))]
        if ONE_UNIT:                     # only where pavement lies beyond: not a sliver of it between two of the author's pieces (KDFW)
            ends = [r for c in ends for r in _facing(c, g, wide, 0.3)]
        for line in ends:
            q = shapely.get_coordinates(line); edges[group(i)].append(_edge(line, q, s.z(q), g, z_at, kind))
        if not room.is_empty and room.dwithin(g, 1.0):                     # the author's ground ends under a building: nothing meets it there, but it still ends
            here = shapely.union_all(ends).buffer(0.05) if ends else Polygon()
            for c in _chains(g.boundary.intersection(rim).difference(cover)):
                for line in (l for r in _facing(c, g, room, 0.3) for l in _chains(r.difference(here)) if l.length >= 0.5):
                    q = shapely.get_coordinates(line); inner[group(i)].append(_edge(line, q, s.z(q), g, z_at, kind))
        if s.kind == 'ribbon':
            rest = shapely.union_all([polys[k] for k in tree.query(g, predicate='dwithin', distance=JOIN_M) if k != i] or [Polygon()])
            for end in _ends(fc['features'][s.feature], fwd):
                for line in _chains(g.boundary.intersection(end.buffer(0.05)).difference(rest.buffer(JOIN_M)).difference(edge)):
                    q = shapely.get_coordinates(line); add('contact', group(i), q, s.z(q), meets='road')
    for k, (g, top, bottom) in enumerate(decks):
        i = len(pieces) + k; q = np.array(g.exterior.coords); hs = top(q); ground = z_at(q)
        hs = np.where(np.abs(ground - hs) < P.TOUCH_M, ground, hs)           # where the slab lies on the ground, pavement meets that
        add('deck', group(i), q, hs, under=[round(float(x), 3) for x in np.minimum(bottom(q), hs - 0.1)])
        ends = [shapely.get_coordinates(l) for r in _crossed(g, lanes) for l in _chains(LineString(r).intersection((off if ONE_UNIT else air).buffer(0.5))) if l.length >= 1.0]
        for r in ends:
            edges[group(i)].append(_edge(LineString(r), r, C._along(q, hs, r), g, z_at, 'deck'))
        crossed = shapely.union_all([LineString(r).buffer(0.5) for r in ends]) if ends else Polygon()
        sides = _chains(g.boundary.intersection(air.buffer(-0.5)).intersection(off.buffer(0.3)).difference(crossed))      # not where a road runs beside it, below
        if ONE_UNIT:                     # nor where the author's ground lies beside it and pavement only begins at the corner (KDFW)
            sides = [r for c in sides for r in _facing(c, g, off, 0.5)]
        for line in sides:
            if line.length < 1.0:
                continue
            for r in _level_with(shapely.get_coordinates(line), lambda p: C._along(q, hs, p), g, z_at, lanes):    # not its long sides over a road
                edges[group(i)].append(_edge(LineString(r), r, C._along(q, hs, r), g, z_at, 'deck'))
        for j in tree.query(g, predicate='intersects'):
            if pieces[j][2] != 'floor':
                continue
            for line in (l for l in _chains(g.boundary.intersection(polys[j])) if l.length >= 1.0):
                r = shapely.get_coordinates(line); z = pieces[j][1].z(r)
                if (z < bottom(r) - 1.0).all():
                    add('portal', group(j), r, z, roof=[round(float(x), 3) for x in bottom(r)])
    for g, lines in edges.items():
        far = [reach.distance(shapely.LineString(e['q'])) > REACH_M for e in lines]
        for e in (e for e, x in zip(lines, far) if x):
            add('contact', g, e['q'], e['z'], meets='road')
        lines = [e for e, x in zip(lines, far) if not x]
        if not lines:
            continue
        meets, off_level = _one_pavement(lines)
        for e in meets:
            add('contact', g, e['q'], e['z'], meets='airside')
        under = [e for e in inner[g] if reach.distance(shapely.LineString(e['q'])) <= REACH_M]
        for e, z in off_level + _off_pavement(under, meets):   # a road beside the apron in its cut, a plate above it: a wall, not a way
            for q, z, own in _one_sided(e['q'], z, e['z']):
                d = z - own; below = d.max() > C.STEP_M; side = e['side'] if below else {'left': 'right', 'right': 'left'}[e['side']]
                add('wall', g, q, np.maximum(z, own), foot=[round(float(x), 3) for x in np.minimum(z, own)], low=side, thickness_m=WALL_M, flush=bool(below))
    if ONE_UNIT and bare is not None:            # X-Plane's own terrain, not a tile that may be graded from this very file
        at = collections.defaultdict(list)
        for key, w in fixed.items():
            if key in owner:
                la, lo, h, msl = models[key][:4]; at[la, lo, h, msl].append((w, models[key][6], key))
        def terrain_at(q):
            c = back(np.asarray(q, float)); z = [bare(b, a) for a, b in c]
            return np.array([math.nan if x is None else x for x in z], float)
        ends = [LineString(fwd(np.array(f['geometry']['coordinates'], float)[:, :2])) for f in feats if f['properties']['kind'] == 'contact']
        own = [Polygon(fwd(np.array(f['geometry']['coordinates'][0], float)[:, :2])).buffer(0) for f in feats if f['geometry']['type'] == 'Polygon']
        way = shapely.union_all([strips, *[l.buffer(LANE_M) for l in lanes]])     # not apt.dat's pavement, which at KMRY covers the hillside too
        taken = shapely.union_all([*own, way, author, *[e.buffer(APART_M) for e in ends]], grid_size=0.01)
        n, sites = 0, {}
        for g, z, site in M.ground({k: [(w, t) for w, t, _ in ps] for k, ps in at.items()}, terrain_at, taken, way):
            for q in P._polygons(g, P.STRIP_M2):
                for h in P._no_holes(q):
                    c = np.array(h.exterior.coords); add('floor', owner[at[site][0][2]], c, z(c), source='model'); n += 1; sites[site] = owner[at[site][0][2]]
        for site, own_ in sites.items():                                     # the walls between them, and beside ground nobody shapes
            for q, top, foot, low, below in M.walls([(w, t) for w, t, _ in at[site]]):
                add('wall', own_, q, top, foot=[round(float(x), 3) for x in foot], low=low, thickness_m=WALL_M, flush=False, source='model',
                    low_surface=[None if x is None else round(float(x), 3) for x in below])
        if n:
            log(f'MSFS terrain 2: {n} pieces of ground taken from models the package has no ground under (terraces), marked source: model')
    doc = {'type': 'FeatureCollection', 'schema': C.SCHEMA, 'converter': converter, 'icao': icao,
           'structures': [{'id': n, 'name': f'structure {n}'} for n in sorted(ids.values())], 'objects': objects, 'features': feats}
    log(f"MSFS terrain 2: {len(ids)} structures ({tied} models tie several grounds together, {joined} pairs touch or are spans of one bridge), {dict(collections.Counter(f['properties']['kind'] for f in feats))}, "
        f"{len(owner)} fixed objects, {len(follow)} off all ground now follow the terrain, "
        f"level of {sum(sources.values())} building groups by {dict(sources)}")
    # one unit: a taxi route over the author's floors is how the author made it (KDFW's taxiways up onto their bridges): not checked
    doc_routes = shapely.transform(shapely.union_all(lanes), back) if lanes and not ONE_UNIT else None
    return doc, shapely.transform(off, back), follow, doc_routes


def follow_terrain(doc, tiles, follow):
    """The rows in follow become OBJECT_AGL, or OBJECT where the height is nothing. Changes the numbers in doc
    to match; returns {DSF: [old row of each new one]}"""
    order = {}
    for name, rs in tiles.items():
        def rank(n):                                                        # dsf_compiler.build_dsf's order
            h = follow.get((name, n), rs[n][4] if rs[n][0] == 'agl' else None)
            return 1 if h is None and rs[n][0] == 'msl' else 0 if h is None or abs(h) < 0.01 else 2
        order[name] = sorted(range(len(rs)), key=lambda n: (rank(n), n)); at = {old: new for new, old in enumerate(order[name])}
        for key, runs in doc['objects'][name]['fixed'].items():
            new = []
            for n in sorted(at[n] for a, b in runs for n in range(a, b + 1)):
                if new and new[-1][1] == n - 1:
                    new[-1][1] = n
                else:
                    new.append([n, n])
            doc['objects'][name]['fixed'][key] = new
        _renumber(doc, name, at)
    return order


def put_stated(d, heights):
    """heights: {row: metres over the ground, or None where the package says nothing} into one DSF's entry"""
    d['stated_over_ground'] = {str(n): heights[n] for n in sorted(heights) if heights[n] is not None}; d.pop('height_unstated', None)
    unknown = sorted(n for n in heights if heights[n] is None)
    if unknown:
        d['height_unstated'] = unknown


def _renumber(doc, name, at):
    """The rows of the outlines and of the stated heights in one DSF, by {old row: new one}"""
    d = doc['objects'][name]
    if 'stated_over_ground' in d:
        put_stated(d, {at[int(n)]: v for n, v in d['stated_over_ground'].items()} | {at[n]: None for n in d.get('height_unstated', ())})
    for o in doc.get('model_outlines', ()):
        if o['tile'] == name:
            o['rows'] = sorted(at[n] for n in o['rows']); o['row'] = o['rows'][0]


def parts_of(dsf_tiles, names):
    """{(DSF, row): the MSFS model} for objects made of one model, one for each material: its name up to its id. names: rows' keys"""
    out = {}
    for name, objects in zip(names, dsf_tiles.values()):
        for n, o in enumerate(objects):
            m = re.match(r'.*?_[0-9a-f]{32}', Path(o.get('name') or '').name)
            if m:
                out[name, n] = m.group(0)
    return out


def meshes(obj_dir):
    """f(name) -> (vertices, the triangles that show) of a converted object, (None, None) without solid ones"""
    import structures
    import terrain_fit
    known = {}

    def mesh(name):
        if name not in known:
            ir = terrain_fit._load_ir(Path(obj_dir), name) if name else None
            known[name] = (None, None) if ir is None or ir.draped or not len(ir.indices) else \
                (np.asarray(ir.positions, float), structures.seen_index(ir.positions, np.asarray(ir.indices).reshape(-1, 3)))
        return known[name]
    return mesh


def rows(dsf_tiles, obj_dir):
    """The objects of a conversion's DSF tiles {(lat, lon): [object]} as build takes them, {DSF path in the pack: [row]}"""
    mesh = meshes(obj_dir)
    out = {}
    for (la, lo), objects in dsf_tiles.items():
        rs = out[f'Earth nav data/{math.floor(la / 10) * 10:+03d}{math.floor(lo / 10) * 10:+04d}/{la:+03d}{lo:+04d}.dsf'] = []
        for o in objects:
            kind, z = ('msl', o['msl']) if o.get('msl') is not None else ('agl', o['agl']) if abs(o.get('agl') or 0.0) >= 0.01 else ('ground', 0.0)
            rs.append((kind, o['lat'], o['lon'], o['hdg'], z, *mesh(o.get('name'))))
    return out


def _pairs(objects, rows):
    """For each row [lon, lat, height, heading] of a DSF the number of its object in objects (the same four), one to one and at the least
    distance in all: a DSF rounds by up to 0.15 m, and KDFW's seats stand 0.25 m apart, back to back. ValueError where that can't be done"""
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import min_weight_full_bipartite_matching
    from scipy.spatial import cKDTree
    if len(objects) != len(rows):
        raise ValueError('not as many')
    a, b = np.asarray(objects, float), np.asarray(rows, float); o = a[0, :3].copy(); m = [111320.0 * math.cos(math.radians(o[1])), 111132.0, 1.0]
    p, q = (a[:, :3] - o) * m, (b[:, :3] - o) * m
    near = cKDTree(p).query_ball_point(q, 0.5, p=np.inf); r = np.repeat(np.arange(len(q)), [len(n) for n in near]); k = np.array([x for n in near for x in n], int)
    turn = np.abs((a[k, 3] - b[r, 3] + 180.0) % 360.0 - 180.0) if len(k) else np.zeros(0)
    cost = np.abs(p[k] - q[r]).sum(axis=1) + turn / 20.0 + 1e-3                                        # never 0: a matrix leaves those out
    return min_weight_full_bipartite_matching(csr_matrix((cost, (r, k)), shape=(len(q), len(p))))[1].tolist()


def number_by_dsf(doc, names, tiles, texts):
    """The rows of doc's structures as the finished DSFs have them: a tool that adds polygons to a DSF writes its objects in another
    order. names: {DSF: [its objects' paths]} and tiles in build's order, texts: {DSF: DSFTool's text of it}"""
    for name, text in texts.items():
        of = {n: int(k) for k, runs in doc['objects'][name]['fixed'].items() for a, b in runs for n in range(a, b + 1)}; src = collections.defaultdict(list)
        for n in of:
            src[names[name][n]].append(n)
        defs, pols, runs, count, msl, agp, fac, place, seen = [], [], collections.defaultdict(list), 0, 0, 0, 0, {}, collections.defaultdict(list)
        for line in text:
            w = line.split(None, 1)
            if not w:
                continue
            if w[0] == 'OBJECT_DEF':
                defs.append(w[1].strip())
            elif w[0] == 'POLYGON_DEF':
                pols.append(w[1].strip())
            elif w[0] == 'BEGIN_POLYGON':
                fac += pols[int(w[1].split()[0])].endswith('.fac')
            elif w[0] in ('OBJECT', 'OBJECT_AGL', 'OBJECT_MSL'):
                f = w[1].split(); d = defs[int(f[0])]; agp += d.endswith('.agp')
                if w[0] == 'OBJECT_MSL':
                    seen[d].append((count, [float(x) for x in f[1:5]])); msl += 1
                count += 1
        for d, found in seen.items():
            ns = src.get(d, [])
            try:
                to = _pairs([[tiles[name][n][k] for k in (2, 1, 4, 3)] for n in ns], [q for _, q in found])
            except ValueError:
                raise ValueError(f'{name}: the {len(found)} fixed rows of {d} are not its {len(ns)} fixed objects') from None
            place.update((ns[k], found[r][0]) for r, k in enumerate(to))
        for n, c in sorted(place.items(), key=lambda q: q[1]):
            r = runs[str(of[n])]
            if r and r[-1][1] == c - 1:
                r[-1][1] = c
            else:
                r.append([c, c])
        if msl != len(of) or count != len(names[name]):
            raise ValueError(f'{name}: {count} rows, {msl} fixed, expected {len(names[name])} and {len(of)}')
        _renumber(doc, name, place)
        doc['objects'][name].update(rows=count, msl_rows=msl, fixed=dict(runs), agp=agp, facades=fac)


def finish(doc, pack, out_path):
    """Puts in the DSFs' sha256, once they are written, and writes the file"""
    for name, d in doc['objects'].items():
        d['sha256'] = hashlib.sha256((Path(pack) / name).read_bytes()).hexdigest()
    Path(out_path).write_text(json.dumps(doc))


def write(doc, air, routes, names, tiles, pack, log=print):
    """doc, numbered as the finished DSFs are and checked, as the pack's msfs_terrain.geojson"""
    import tempfile
    import gateway_fences
    tool, texts = gateway_fences.dsftool(), {}
    if tool is not None:
        with tempfile.TemporaryDirectory() as d:
            for name in doc['objects']:
                f = Path(d) / 'a.txt'
                if not gateway_fences._to_text(tool, Path(pack) / name, f):
                    raise OSError(f'DSFTool cannot read {name}')
                texts[name] = f.read_text(errors='replace').splitlines()
        number_by_dsf(doc, names, tiles, texts)
    finish(doc, pack, Path(pack) / 'msfs_terrain.geojson')
    air = air and shapely.make_valid(shapely.transform(air, C.metres(doc)))          # KDFW: an airside outline touching itself
    bad = [b for name, text in texts.items() for b in C.outside(name, text)] + C.check(doc, pack, air, routes and shapely.transform(routes, C.metres(doc)))
    for b in bad[:10]:
        log(f'msfs_terrain.geojson: {b}', 'warning')
    log(f"msfs_terrain.geojson: {len(doc['features'])} shapes, the ground of {len(doc['structures'])} complexes for XPTerrainBuilder, {len(bad)} problem(s)", 'info' if not bad else 'warning')
