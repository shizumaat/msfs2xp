"""Writes msfs_terrain.geojson, schema 2 (terrain_contract): which objects belong together, the ground they need, where pavement meets it."""
import collections
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import shapely
from shapely import ops
from shapely.geometry import LineString, Polygon

import msfs_patch as P
import terrain_contract as C

JOIN_M, NEAR_M = 0.1, 60.0                  # pieces closer than this are one ground; an object belongs to ground this near
SPAN_SHARE, ROOM_M, HIGH_M = 0.15, 3.5, 14.0    # a model over two structures ties them; a deck's height over its road
DECK_M2, LAYER_SHARE, DECK_T_M, BODY_M2 = 400.0, 0.25, 1.2, 60.0
WALL_M = 0.5
LINE_M = 0.3
WALL_HIGH_M, BODY_CLOSE_M, BODY_M, LANE_M, DEEP_M = 2.0, 8.0, 3.0, 12.0, 8.0     # a building's walls, their gaps, its least half width; a taxiway's middle; foundations


def pavement(lines, fwd):
    """(taxiways, aprons and runways, taxi centrelines) of an apt.dat's lines, in fwd's metres. Pavement no aircraft reaches is left out"""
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
    g = shapely.union_all([p for p in shapely.get_parts(g) if p.intersects(reach)])
    return g, lineal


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


def _decks(models, z_at, lanes):
    """[(polygon, f(points) -> its top, f(points) -> its underside)]: what taxiways cross over ground the package shapes"""
    if not lanes:
        return []
    tree = shapely.STRtree(lanes); tris = []
    for w, t in models:
        if not len(tree.query(shapely.box(*w[:, :2].min(0), *w[:, :2].max(0)), predicate='intersects')):
            continue
        T, a = _level(w, t)
        if not len(T):
            continue
        over = T[:, :, 2].mean(1) - z_at(T[:, :, :2].mean(1)); k = (over > ROOM_M) & (over < HIGH_M)
        tris.append(T[k])
    tris = np.concatenate(tris) if tris else np.zeros((0, 3, 3))
    if not len(tris):
        return []
    flat = shapely.polygons(tris[:, :, :2]); area = shapely.area(flat); z = tris[:, :, 2].mean(1); out = []
    whole = shapely.union_all(shapely.make_valid(flat), grid_size=0.01).buffer(0.5, join_style='mitre').buffer(-0.5, join_style='mitre')
    index = shapely.STRtree(shapely.centroid(flat))
    for g in shapely.get_parts(whole):
        if g.area < DECK_M2 or sum(lanes[i].intersection(g).length for i in tree.query(g, predicate='intersects')) < 15.0:
            continue
        i = index.query(g.buffer(0.1), predicate='contains')
        top = max((h for h in np.unique(z[i].round(1)) if area[i][np.abs(z[i] - h) < 0.4].sum() >= LAYER_SHARE * g.area), default=None)
        if top is None:
            continue
        up, low = i[np.abs(z[i] - top) < 0.4], i[z[i] < top - 0.4]
        body = shapely.union_all(flat[up], grid_size=0.01).buffer(1.0, join_style='mitre').buffer(-1.0, join_style='mitre')
        for q in shapely.get_parts(body):
            if q.area < DECK_M2:
                continue
            line = float(np.average(z[up], weights=area[up]))
            bottom = min([line - DECK_T_M] + [float(z[k]) for k in low if area[k] > 20.0 and flat[k].intersects(q)])
            out.append((Polygon(q.exterior).simplify(LINE_M), line, bottom))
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
    street = shapely.union_all(lanes).buffer(LANE_M) if lanes else Polygon(); out = []
    for parts in buildings:
        walls = []
        for w, t, ground in parts:
            over = w[:, 2] - ground(w[:, :2]); low, high = (over < P.TOUCH_M) & (over > -DEEP_M), over > WALL_HIGH_M
            k = low[t].any(axis=1) & high[t].any(axis=1)
            if not k.any():
                continue
            t = t[k]; m = low[t]; c = np.unique(np.floor(w[t[m]][:, :2] / P.CELL_M).astype(int), axis=0) * P.CELL_M
            walls.append(shapely.box(c[:, 0], c[:, 1], c[:, 0] + P.CELL_M, c[:, 1] + P.CELL_M))
            b = t[m.sum(axis=1) == 2]                                       # a wall is often two long triangles: the line between its feet
            if len(b):
                feet = w[b[low[b]].reshape(-1, 2)][:, :, :2]; walls.append(shapely.buffer(shapely.linestrings(feet), 0.5))
        if not walls:
            out.append(Polygon()); continue
        g = shapely.union_all(np.concatenate(walls), grid_size=0.01).buffer(BODY_CLOSE_M, join_style='mitre').buffer(-BODY_CLOSE_M, join_style='mitre')
        g = shapely.union_all([Polygon(q.exterior) for q in shapely.get_parts(g) if q.geom_type == 'Polygon'])
        g = g.buffer(-BODY_M, join_style='mitre').buffer(BODY_M, join_style='mitre').simplify(0.7)
        out.append(g.difference(street) if g.intersects(street) else g)
    return out


def _foot_level(parts):
    """The height most of a building's walls start at, by their length; None without walls"""
    run = collections.Counter()
    for w, t in parts:
        T = w[t]; z = T[:, :, 2]; high = np.ptp(z, axis=1) > WALL_HIGH_M
        T, z = T[high], z[high]
        for lo, size in zip((z.min(1) * 4).round().astype(int).tolist(), np.hypot(np.ptp(T[:, :, 0], axis=1), np.ptp(T[:, :, 1], axis=1)).tolist()):
            run[lo] += size
    return max(run, key=run.get) / 4 if run else None


def _parts(g):
    return [p for p in shapely.get_parts(g) if p.geom_type in ('LineString', 'LinearRing') and p.length > LINE_M]


def _chains(g):
    g = [p for p in shapely.get_parts(g) if p.geom_type in ('LineString', 'LinearRing')]
    return _parts(ops.linemerge(g)) if len(g) > 1 else _parts(shapely.union_all(g)) if g else []


def _corners(pieces):
    """Where two pieces at different heights meet in no more than a corner there is no room for a wall: the lower one loses it"""
    polys = [p[0] for p in pieces]; tree = shapely.STRtree(polys); cut = {}
    for i, j in zip(*tree.query(polys, predicate='dwithin', distance=2 * P.SNAP_M)):
        if i < j:
            both = polys[i].intersection(polys[j].buffer(2 * P.SNAP_M))
            for c in shapely.get_parts(both.buffer(LINE_M / 2)):
                a, b, x, y = c.bounds
                if max(x - a, y - b) < 3 * LINE_M:
                    q = np.array([[(a + x) / 2, (b + y) / 2]]); d = pieces[i][1].z(q)[0] - pieces[j][1].z(q)[0]
                    if abs(d) > C.STEP_M:
                        cut.setdefault(j if d > 0 else i, []).append(shapely.box(a - LINE_M, b - LINE_M, x + LINE_M, y + LINE_M))
    out = []
    for k, (g, s, kind) in enumerate(pieces):
        out += [(q, s, kind) for p in P._polygons(g.difference(shapely.union_all(cut[k]))) for q in P._no_holes(p)] if k in cut else [(g, s, kind)]
    return out


def _walls(a, za, b, zb):
    """[(line, tops, feet, low side)] where two pieces that touch differ in height"""
    out = []
    for line in _chains(a.boundary.intersection(b.buffer(2 * P.SNAP_M))):
        q = shapely.get_coordinates(shapely.segmentize(line, 25.0)); d = za(q) - zb(q); run = []
        sign = [0 if not max(abs(x), abs(y)) > C.STEP_M else (1 if x + y > 0 else -1) for x, y in zip(d, d[1:])]
        for k in range(len(sign) + 1):
            if k < len(sign) and sign[k] and (not run or sign[k] == sign[run[-1]]):
                run.append(k); continue
            if run:
                r = q[run[0]:run[-1] + 2]; s = sign[run[0]]; hi, lo = (za(r), zb(r)) if s > 0 else (zb(r), za(r))
                low = b if s > 0 else a; m = (r[0] + r[1]) / 2; n = np.array([-(r[1] - r[0])[1], (r[1] - r[0])[0]]); n /= max(np.hypot(*n), 1e-9)
                side = 'left' if low.distance(shapely.Point(m + n * 0.2)) < low.distance(shapely.Point(m - n * 0.2)) else 'right'
                out.append((r, np.maximum(hi, lo), np.minimum(hi, lo), side))
            run = [k] if k < len(sign) and sign[k] else []
    return out


def build(fc, icao, tiles, apt_lines, gates=(), log=print):
    """tiles: {DSF path in the pack: [(kind, lat, lon, heading, height, vertices, triangles)] in the order of its rows}, kind 'ground',
    'agl' or 'msl'; vertices None for an object without a mesh. Returns the document, without the DSFs' sha256, and the pavement pads stay off, as [lon, lat]"""
    stack, origin = P.shapes(fc); fwd, back = P.metres(origin); z_at = P._on_shapes(stack); air, lanes = pavement(apt_lines, fwd)
    rows = [(name, n, r) for name, rs in tiles.items() for n, r in enumerate(rs)]
    models = {}
    for name, n, (kind, la, lo, h, z, v, t) in rows:
        if v is not None and len(t):
            models[name, n] = (la, lo, h, z if kind == 'msl' else None, z if kind == 'agl' else 0.0, v, t)
    kept = P.ground(stack, origin, models.values(), gates); fixed = {}
    for key, (la, lo, h, msl, above, v, t) in models.items():
        if msl is not None:
            fixed[key] = P._world(la, lo, h, v, fwd) + [0, 0, msl]
    decks = _decks([(w, models[k][6]) for k, w in fixed.items() if max(np.ptp(w[:, 0]), np.ptp(w[:, 1])) >= P.BIG_M], z_at, lanes)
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
    for (rank, ground, msl, _), g in made:
        g = g.difference(taken) if rank else Polygon()
        g = g.buffer(-1.0, join_style='mitre').buffer(1.0, join_style='mitre').difference(taken)
        if g.area >= BODY_M2:
            extra.append(P._Shape('building', -math.inf, [g], level(math.nan if msl is None else msl))); taken = shapely.union_all([taken, g])
    off = air.difference(shapely.union_all([cover, body, *[s.area for s in extra]])); pieces, done = [], Polygon()     # (polygon, shape, kind)
    for s in stack:
        area = s.area.difference(done); done = shapely.union_all([done, s.area])
        area = area.intersection(kept).difference(off)
        for piece in s.pieces if len(s.pieces) > 1 else [area]:
            for q in P._polygons(piece.intersection(area) if len(s.pieces) > 1 else piece):
                pieces += [(g, s, 'pad' if s.kind == 'flatten' and not s.cut else 'floor') for g in P._no_holes(q)]
    for s in extra:
        pieces += [(g, s, 'pad') for q in P._polygons(s.area) for g in P._no_holes(q)]
    pieces = _corners(pieces); polys = [p[0] for p in pieces]; tree = shapely.STRtree(polys); group = _Groups(len(pieces) + len(decks))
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
    points = {}                                                              # fixed rows without a mesh (lights): with the nearest model
    if loose:
        lt = shapely.STRtree([foot[k] for k in loose]); own = _Groups(len(loose))
        for i, j in zip(*lt.query([foot[k] for k in loose], predicate='dwithin', distance=2.0)):
            own.join((i, j))
        for i, k in enumerate(loose):
            owner[k] = ('own', own(i))
    keys = list(foot); kt = shapely.STRtree([foot[k] for k in keys])
    for name, n, (kind, la, lo, h, z, v, t) in rows:
        if kind == 'msl' and (name, n) not in owner:
            points[name, n] = owner[keys[int(kt.nearest(shapely.Point(fwd(np.array([[lo, la]]))[0])))]] if keys else ('own', 'points')
    owner.update(points)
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
        objects[name] = {'sha256': '', 'rows': len(rs), 'fixed': dict(runs)}
    feats = []

    def add(kind, owner_, q, hs=None, **p):
        c = [[round(float(a), 9), round(float(b), 9)] + ([] if hs is None else [round(float(h), 3)])
             for (a, b), h in zip(back(np.asarray(q)), hs if hs is not None else [0] * len(q))]
        poly = C.SHAPES[kind] == 'Polygon'
        feats.append({'type': 'Feature', 'geometry': {'type': C.SHAPES[kind], 'coordinates': [c] if poly else c},
                      'properties': {'kind': kind, 'structure': number(owner_), **p}})
    for i, (g, s, kind) in enumerate(pieces):
        q = np.array(g.exterior.coords); z = s.z(q)
        add(kind, group(i), q, None, z=None if np.isnan(z[0]) else round(float(z[0]), 3)) if kind == 'pad' else add(kind, group(i), q, z)
    for i, j in pairs:
        for r, top, low, side in _walls(polys[i], pieces[i][1].z, polys[j], pieces[j][1].z):
            add('wall', group(i), r, top, foot=[round(float(x), 3) for x in low], low=side, thickness_m=WALL_M, flush=False)
    edge = off.boundary.buffer(0.05)
    for i, (g, s, kind) in enumerate(pieces):
        if np.isnan(s.z(np.zeros((1, 2)))[0]):
            continue                                         # its level is not the package's, so neither is the pavement's there
        ends = [c for c in _chains(g.boundary.intersection(edge).difference(cover))]
        for line in ends:
            q = shapely.get_coordinates(line); add('contact', group(i), q, s.z(q), meets='airside')
        if s.kind == 'ribbon':
            rest = shapely.union_all([polys[k] for k in tree.query(g, predicate='dwithin', distance=JOIN_M) if k != i] or [Polygon()])
            for end in _ends(fc['features'][s.feature], fwd):
                for line in _chains(g.boundary.intersection(end.buffer(0.05)).difference(rest.buffer(JOIN_M)).difference(edge)):
                    q = shapely.get_coordinates(line); add('contact', group(i), q, s.z(q), meets='road')
    for k, (g, top, bottom) in enumerate(decks):
        i = len(pieces) + k; q = np.array(g.exterior.coords); add('deck', group(i), q, np.full(len(q), top), under=[round(bottom, 3)] * len(q))
        for line in _chains(g.boundary.intersection(air.buffer(-0.5))):
            r = shapely.get_coordinates(line); add('contact', group(i), r, np.full(len(r), top), meets='airside')
        for j in tree.query(g, predicate='intersects'):
            if pieces[j][2] != 'floor' or not bottom > pieces[j][1].z(np.array(g.centroid.coords))[0] + 1.0:
                continue
            for line in _chains(g.boundary.intersection(polys[j])):
                r = shapely.get_coordinates(line); z = pieces[j][1].z(r)
                if (z < bottom).all():
                    add('portal', group(j), r, z, roof=[round(bottom, 3)] * len(r))
    where = collections.defaultdict(collections.Counter)
    for k, g in owner.items():
        where[ids[g]]['objects'] += 1
    doc = {'type': 'FeatureCollection', 'schema': C.SCHEMA, 'icao': icao,
           'structures': [{'id': n, 'name': f'structure {n}'} for n in sorted(ids.values())], 'objects': objects, 'features': feats}
    log(f"MSFS terrain 2: {len(ids)} structures ({tied} models tie several grounds together), {dict(collections.Counter(f['properties']['kind'] for f in feats))}, "
        f"{len(owner)} fixed objects, {len(loose)} off all ground")
    return doc, shapely.transform(off, back)


def finish(doc, pack, out_path):
    """Puts in the DSFs' sha256, once they are written, and writes the file"""
    for name, d in doc['objects'].items():
        d['sha256'] = hashlib.sha256((Path(pack) / name).read_bytes()).hexdigest()
    Path(out_path).write_text(json.dumps(doc))
