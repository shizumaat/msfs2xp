"""The MSFS ground (msfs_terraform.authored_ground) as an Ortho4XP patch (shizumaat fork, owner 2026-12-19).

Ortho4XP wants shapes that never overlap: it holds one height per point and blends a patch into the terrain around it by itself. So
the MSFS falloffs are left out, the shape MSFS draws on top (the higher layer) cuts those under it, and every point two shapes meet
at is one shared point. Where the two differ in height, a bank joins them, taken from the
lower one: as wide as the upper one's MSFS falloff, within BANK_M. Shapes keep only the
points their heights need.

With ground() only the parts of those shapes that models stand on are kept (owner 2026-12-20). MSFS levels far more than that, and blends
it into its own terrain: at KDFW 825 hectares of flat plates, up to 6 m off the real ground that Ortho4XP draws beside them, stood
in it as steps 72 km long. Under the terminals and hangars the ground must be the author's; everywhere else the real one is better.
The package's ramps (its ribbons) that a model spans or stands on are kept whole: the road under a bridge and the way up to it. Nothing is
drawn to lead back to the terrain around: Ortho4XP's triangulation joins them (owner 2026-12-20)."""
import math
from pathlib import Path

import numpy as np
import shapely
from shapely import ops
from shapely.geometry import LineString, Point, Polygon

BANK_M, SAME_M = (2.0, 20.0), 0.10  # a bank between two shapes whose heights differ by more than this where they meet
GRID_TOL_M, LINE_TOL_M = 0.03, 0.03      # how far the fewer points of a height grid / a ramp may be off its own heights
EDGE_M = 0.5                        # a cut edge is compared with its ground this often
SNAP_M = 0.01
BIG_M, TOUCH_M, CELL_M = 16.0, 0.6, 2.0     # a model this long is stood on its own ground; within this of the ground it touches it
CLOSE_M, GATE_M, LEAST_PAD_M2 = 15.0, 35.0, 60.0    # gaps between touching parts are filled; ground kept round a jetway
LEAST_M2, LEAST_WIDTH_M = 2.0, 0.3       # pieces smaller than this are left to the terrain
STRIP_M2 = 0.1                      # but the strips of one height grid are small by nature
BANKS = False       # owner 2026-12-20: no slopes between shapes; Ortho4XP's triangulation slopes the ground between them
WHOLE = True        # owner 2026-12-20: all the author's ground is kept, not only what models stand on (ground() is then unused)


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

    def __init__(self, kind, layer, pieces, z, area=None, bank=BANK_M[0], feature=None, cut=False):
        self.feature, self.cut = feature, cut      # its number in the file; a cutting (open_cuts)
        self.kind, self.layer, self.pieces, self.z, self.bank = kind, layer, pieces, z, bank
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
    # ends exactly where the author's line ends: nothing added past them (owner 2026-12-20, after square ends of half the width
    # covered KPHX's deck level with a 210 m wide road strip)
    area = line.buffer(width / 2, cap_style='flat', join_style='mitre')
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

    def some(k, v, tol):
        return k[_thin(k, v[k], tol)]       # of every point of the author's grid: none skipped before thinning (KDFW's ramp, 3.7 m off)
    # columns bound the strips, which narrower than LEAST_WIDTH_M would be dropped (KMRY: a grid with 0.17 m between its columns)
    every = max(1, math.ceil(1.2 * LEAST_WIDTH_M / (np.hypot(*right) / (nw - 1)))); k = np.arange(0, nw, every)
    k = k if k[-1] == nw - 1 else np.r_[k[:-1] if len(k) > 1 else k, nw - 1]
    cols = some(k, Z.T, GRID_TOL_M)
    rows = {j: some(np.arange(nh), Z[:, j], GRID_TOL_M) for j in cols}
    at = lambda i, j: o + right * j / (nw - 1) + along * i / (nh - 1)
    pieces = [Polygon([at(i, a) for i in rows[a]] + [at(i, b) for i in reversed(rows[b])]) for a, b in zip(cols, cols[1:])]
    return pieces, z, Polygon(corners)


def shapes(fc):
    """([_Shape], top one first; (lat, lon) of the local metres' origin)"""
    feats = fc['features']
    first = np.array(feats[0]['geometry']['coordinates'][0] if feats[0]['geometry']['type'] == 'Polygon'
                     else feats[0]['geometry']['coordinates'], float)[0]
    origin = (float(first[1]), float(first[0])); fwd, _ = metres(origin); out = []
    for number, f in enumerate(feats):
        p, c = f['properties'], f['geometry']['coordinates']; made = None
        if p['kind'] == 'flatten':
            made = _plate(fwd(np.array(c[0], float)[:, :2]), p['z_m'])
        elif p['kind'] == 'ribbon':
            c = np.array(c, float); made = _ramp(np.column_stack([fwd(c[:, :2]), c[:, 2]]), p['width_m'])
        elif p['kind'] == 'heightmap' and p.get('footprint_confirmed') and min(p['rows'], p['cols']) > 1:
            made = _grid(fwd(np.array(c[0], float)[:4, :2]), np.array(p['z_m'], float).reshape(p['rows'], p['cols']))
        if made and made[2].area > LEAST_M2:
            layer = p.get('layer'); out.append(_Shape(p['kind'], layer if isinstance(layer, (int, float)) else 0, *made,
                              min(max(p.get('falloff_m') or 0.0, BANK_M[0]), BANK_M[1]), number, bool(p.get('cut'))))
    return sorted(out, key=lambda s: -s.layer), origin


def metres(origin):
    lat0, lon0 = origin
    k = np.array([111412.84 * math.cos(math.radians(lat0)), 111132.954 - 559.822 * math.cos(2 * math.radians(lat0))])
    return lambda q: (np.asarray(q, float) - [lon0, lat0]) * k, lambda q: np.asarray(q, float) / k + [lon0, lat0]


def _polygons(g, least=LEAST_M2):
    """the polygons of a geometry that are worth drawing"""
    # the precision is taken off again: with it GEOS calls one whole rectangle in six empty when shrunk by 0.15 m (KMRY lost two ramps)
    g = shapely.set_precision(shapely.set_precision(g, SNAP_M), 0)
    return [p for p in shapely.get_parts(g) if p.geom_type == 'Polygon' and p.area >= least
            and not p.buffer(-LEAST_WIDTH_M / 2).is_empty]


def _no_holes(p):
    """a patch's outline can't have holes: cut through the middle of each"""
    if not p.interiors:
        return [p]
    x = p.interiors[0].centroid.x; a, b, c, d = p.bounds
    return [q for half in (shapely.box(a, b, x, d), shapely.box(x, b, c, d)) for g in _polygons(p.intersection(half)) for q in _no_holes(g)]


def noded(g, s):
    """g, cut from the shape s, with a point on its outline wherever the ground of s leaves the straight line between two corners:
    a cut through a height grid runs along nobody's points (KMRY: 68 m with none, 1.5 m off)"""
    if s.kind == 'flatten' or g.interiors:
        return g
    ring = np.array(g.exterior.coords); out = []
    for a, b in zip(ring, ring[1:]):
        n = max(int(np.ceil(np.hypot(*(b - a)) / EDGE_M)), 1); t = np.linspace(0, 1, n + 1); q = a + t[:, None] * (b - a)
        out += [q[k] for k in _thin(t, s.z(q), LINE_TOL_M)[:-1]]
    p = Polygon(out)
    return p if p.is_valid else g


def faces(stack):
    """[(polygon, shape, 'bank' or its kind)]: nothing overlaps. stack: shapes, top one first"""
    out, done, drawn = [], shapely.Polygon(), []
    for s in stack:
        area = s.area.difference(done)
        if area.is_empty:
            continue
        touching = [t for t in drawn if t.area.distance(s.area) < SNAP_M]
        edge = area.intersection(shapely.union_all([t.area.buffer(t.bank, join_style='mitre') for t in touching])) if touching else shapely.Polygon()
        step = 0.0
        if not edge.is_empty:
            line = area.boundary.intersection(done.buffer(SNAP_M))
            if not line.is_empty:
                q = shapely.get_coordinates(shapely.segmentize(line, 10.0)); step = float(np.abs(_top(touching, q, s) - s.z(q)).max())
        if BANKS and step > SAME_M:
            banks = _polygons(edge); area = area.difference(edge); out += [(g, s, 'bank') for p in banks for g in _no_holes(p)]
        for piece in (s.pieces if len(s.pieces) > 1 else [area]):
            out += [(g, s, s.kind) for p in (_polygons(piece.intersection(area), STRIP_M2) if len(s.pieces) > 1 else _polygons(piece)) for g in _no_holes(p)]
        done = shapely.union_all([done, s.area]); drawn.append(s)
    return [(noded(g, s) if kind == s.kind else g, s, kind) for g, s, kind in out]


def _top(stack, q, default):
    """the heights at points q of the topmost of the shapes that reaches each, else of default"""
    z = default.z(q); left = np.ones(len(q), bool); pts = shapely.points(q)
    for s in stack:
        hit = left & (shapely.distance(s.area, pts) < 2 * SNAP_M)
        if hit.any():
            z[hit] = s.z(q[hit]); left &= ~hit
    return z


def ground(stack, origin, models, gates=()):
    """The parts of the shapes that models stand on, in local metres: where a model longer than BIG_M comes within TOUCH_M of the
    ground (its walls and floors, a bridge's ends and its feet below), gaps and interiors filled, and the ground at the gates.
    models: (lat, lon, heading, height MSL of its origin or None and the height over the ground there, vertices, triangles)"""
    fwd, _ = metres(origin); z_at = _on_shapes(stack); cells, spanned = [], []

    def under(w, e):
        """the cells the edges e of the points w pass over, each as one number"""
        a, b = w[e[:, 0]], w[e[:, 1]]; n = np.minimum(np.hypot(*(b - a).T) // CELL_M + 2, 500).astype(int)
        k = np.repeat(np.arange(len(e)), n); t = ((np.arange(len(k)) - np.repeat(np.cumsum(n) - n, n)) / np.repeat(n - 1, n))[:, None]
        c = np.floor((a[k] + (b - a)[k] * t) / CELL_M).astype(np.int64) + HALF
        return np.unique(c[:, 0] * 2 * HALF + c[:, 1])

    def places(found):
        c = np.unique(np.concatenate(found)) if found else np.zeros(0, np.int64)
        return np.column_stack([c // (2 * HALF) - HALF, c % (2 * HALF) - HALF]).astype(float)
    HALF = 1 << 30
    for lat, lon, hdg, msl, above, v, tri in models:
        if len(tri) == 0 or max(np.ptp(v[:, 0]), np.ptp(v[:, 2])) < BIG_M:
            continue
        if msl is None:
            z = z_at(fwd(np.array([[lon, lat]])))[0]
            if np.isnan(z):
                continue
            msl = z + above
        w = _world(lat, lon, hdg, v, fwd)[:, :2]
        touch = np.abs(v[:, 1] + msl - z_at(w)) < TOUCH_M
        e = np.sort(np.concatenate([tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]]).astype(np.int64), axis=1)
        e = np.unique(e[:, 0] * len(w) + e[:, 1]); e = np.column_stack([e // len(w), e % len(w)])
        spanned.append(under(w, e)); cells.append(under(w, e[touch[e].all(axis=1)]))
    parts = [shapely.Point(p).buffer(GATE_M, 8) for p in (fwd(np.array([(lo, la) for la, lo in gates])) if len(gates) else ())]
    cells, spanned = places(cells), places(spanned)
    if len(cells):
        c = cells * CELL_M
        parts += shapely.box(c[:, 0], c[:, 1], c[:, 0] + CELL_M, c[:, 1] + CELL_M).tolist()
    touched = shapely.union_all(parts); out, done = [], shapely.Polygon()
    over = shapely.STRtree(shapely.points((spanned + 0.5) * CELL_M)) if len(spanned) else None
    for s in stack:
        seen = s.area.difference(done); done = shapely.union_all([done, s.area])
        if s.cut:
            out.append(seen); continue                           # whole: what is left out stands as a wall across the road
        if s.kind == 'ribbon' and over is not None and len(over.query(seen, predicate='contains')) * CELL_M ** 2 >= LEAST_PAD_M2:
            out.append(seen); continue
        p = touched.intersection(seen)
        if p.area < 1.0:
            continue
        p = p.buffer(CLOSE_M, join_style='mitre').buffer(-CLOSE_M + 1.0, join_style='mitre').simplify(0.7)
        out += [Polygon(q.exterior).intersection(seen) for q in shapely.get_parts(p) if q.area > LEAST_PAD_M2]
    return shapely.union_all(out)


def _on_shapes(stack):
    """f(points N x 2) -> the MSFS height there, NaN off every shape"""
    tree = shapely.STRtree([s.area for s in stack])

    def z_at(q):
        z = np.full(len(q), np.nan); i, j = tree.query(shapely.points(q), predicate='intersects')
        for k in sorted(set(j.tolist()), reverse=True):                 # the top shape is first, so it is set last
            m = i[j == k]; z[m] = stack[k].z(q[m])
        return z
    return z_at


def _world(lat, lon, hdg, v, fwd):
    """Vertices of a model in local metres, heights as they are"""
    o = fwd(np.array([[lon, lat]]))[0]; h = math.radians(hdg); c, s = math.cos(h), math.sin(h)
    return np.column_stack([v[:, 0] * c - v[:, 2] * s + o[0], -(v[:, 0] * s + v[:, 2] * c) + o[1], v[:, 1]])


class Seats:
    """The height of the ground a model's own height counts from, where the package shapes none at its origin: there it is MSFS's own
    terrain, which no file holds and X-Plane's only resembles. A bridge's origin lies over the cutting it spans: KDFW's taxiway
    bridge 07/08 stood 11 m over its taxiway. But its deck runs on into ground the package does shape, so the height at which
    most of the model's level faces lie in that ground is the one it was built for."""
    SPAN_M, STEP_M, SAME_M = 15.0, 0.1, 0.25    # searched either side of the terrain's height; faces this close agree
    LEAST_M2, SHARE, CLEAR = 50.0, 0.3, 2.0     # a clear answer: so much area, of all the faces over shapes, against the next best
    FEET_M, FEET_NEAR_M = 0.3, 3.0              # the lowest points, the spread of the ground under them; no further from the terrain
    ENDS_M = 1.0                                # or an answer both ends of the deck give too
    FEET_N = 3                                  # base points on one height that tell the ground (feet())
    FAR_M, ROUND_M, BESIDE_M, AGREE_M = 3.0, 200.0, 50.0, 0.5       # so far from the terrain only a height the package shapes round the origin counts

    def __init__(self, fc):
        self.stack, origin = shapes(fc); self.fwd = metres(origin)[0]; self.z_at = _on_shapes(self.stack)

    def _round(self, parts, reach):
        """The heights of the shaped ground round a model's origin"""
        o = self.fwd(np.array([[parts[0][1], parts[0][0]]]))[0]; way = np.arange(0, 2 * math.pi, math.pi / 24); way = np.column_stack([np.cos(way), np.sin(way)])
        z = self.z_at(np.concatenate([o[None], *[o + way * r for r in np.arange(5.0, reach + 1, 5.0)]]))
        return z[~np.isnan(z)]

    def feet(self, parts):
        """The ground's height MSL from the model's own lowest points: where most of those that lie over the author's shapes find one
        height (within SAME_M), that is the ground the model was built on. KPHX's taxiway bridges stand on the road under them, their
        origins beside it, off every shape (owner 2026-12-20: the author's shapes exactly, nothing extended to reach them). None else."""
        w = np.concatenate([_world(la, lo, h, v, self.fwd) + [0, 0, above] for la, lo, h, above, v, t in parts if len(t)] or [np.zeros((0, 3))])
        if not len(w):
            return None
        low = w[w[:, 2] < w[:, 2].min() + self.FEET_M]; z = self.z_at(low[:, :2]); k = ~np.isnan(z)
        g = np.sort(z[k] - low[k, 2])                    # the lowest ground its base covers at FEET_N points: a bridge's base on
        for c in g:                                      # the road it spans, the ramps beside rising into its abutments
            near = g[(g >= c) & (g <= c + self.SAME_M)]
            if len(near) >= self.FEET_N:
                return float(np.median(near))
        return None

    def ground(self, parts, guess):
        """parts: [(lat, lon, heading, height over the ground, vertices, triangles)] of one model; guess: the terrain's height
        at its origin. The ground's height MSL, or None where the model does not tell. A track's deck 8 m up met a plateau far off, and
        KPHX's Sky Train stood 8.7 m in the ground: a height far from the terrain has to be one the package gives the ground round the origin."""
        self.sure = False                                                    # the decks themselves told
        tris = [np.take(_world(la, lo, h, v, self.fwd) + [0, 0, above], t, axis=0) for la, lo, h, above, v, t in parts if len(t)]
        if not tris:
            return None
        w = np.concatenate(tris); n = np.cross(w[:, 1] - w[:, 0], w[:, 2] - w[:, 0]); area = np.linalg.norm(n, axis=1) / 2
        level = np.abs(n[:, 2]) > 1.9 * area; w, area = w[level & (area > 0)], area[level & (area > 0)]
        if not len(w) or max(np.ptp(w[..., 0]), np.ptp(w[..., 1])) < BIG_M:
            return None
        q = np.concatenate([w.mean(1), w[:, 0], w[:, 1], w[:, 2]]); a = np.tile(np.minimum(area, 25.0) / 4, 4)
        d = self.z_at(q[:, :2]) - q[:, 2]; over = float(a[~np.isnan(d)].sum()); near = np.abs(d - guess) < self.SPAN_M; d, a = d[near], a[near]
        if a.sum() >= self.LEAST_M2:
            order = np.argsort(d); d = d[order]; run = np.r_[0, np.cumsum(a[order])]
            at = np.arange(guess - self.SPAN_M, guess + self.SPAN_M, self.STEP_M)
            score = run[np.searchsorted(d, at + self.SAME_M)] - run[np.searchsorted(d, at - self.SAME_M)]
            round_ = np.unique(self._round(parts, self.ROUND_M).round(1)); known = np.abs(at - guess) <= self.FAR_M
            if len(round_):
                known |= np.abs(at[:, None] - round_[None]).min(1) <= self.AGREE_M
            ends = self._ends(w.mean(1), area); ends = sum(ends) / 2 if len(ends) == 2 else math.nan
            if known[score.argmax()] or not len(round_) or abs(ends - at[score.argmax()]) < self.ENDS_M:
                known[:] = True                                              # the plainest answer stands
            score = np.where(known, score, 0.0); best = at[score.argmax()]; rest = score[np.abs(at - best) > 1.0].max()
            if score.max() >= self.LEAST_M2 and (score.max() >= self.CLEAR * rest and score.max() >= self.SHARE * a.sum() or abs(ends - best) < self.ENDS_M):
                self.sure = True; k = np.abs(d - best) <= self.SAME_M; run = np.cumsum(a[order][k])          # best is only where the search first held them all
                return float(d[k][np.searchsorted(run, run[-1] / 2)])
        z = self._feet(tris, guess)
        if z is None and over >= self.LEAST_M2:                              # one height all round the origin, far from X-Plane's terrain
            beside = self._round(parts, self.BESIDE_M)
            if len(beside) >= 24 and np.ptp(np.percentile(beside, [5, 95])) < 1.0 and abs(np.median(beside) - guess) > self.FAR_M:
                z = float(np.median(beside))
        return z

    def _feet(self, tris, guess):
        """The shaped ground under the model's lowest points, where they stand on its zero height and that ground is level: KPHX's
        bridge B has its origin between two roads, its twin A over one"""
        p = np.concatenate(tris).reshape(-1, 3); p = p[p[:, 2] < p[:, 2].min() + self.FEET_M]
        z = self.z_at(p[:, :2]); z = z[~np.isnan(z)]
        if abs(p[:, 2].min()) > self.FEET_M or len(z) < max(3, 0.2 * len(p)):
            return None
        low, mid, high = np.percentile(z, [10, 50, 90])
        return float(mid) if high - low < self.FEET_M and abs(mid - guess) < self.FEET_NEAR_M else None

    def _ends(self, c, a):
        """The ground's height by the deck's level at each end of the model's length, where shaped ground goes on from it"""
        if len(c) < 3:
            return []
        m = np.average(c[:, :2], axis=0, weights=a); e = np.linalg.eigh(np.cov((c[:, :2] - m).T, aweights=a))[1][:, 1]
        t = (c[:, :2] - m) @ e; out = []
        for sign in (-1, 1):
            at = t * sign > (t * sign).max() - 4.0; z = self.z_at((m + e * sign * ((t * sign).max() + 3.0))[None])[0]
            if np.isnan(z):
                continue
            y = np.round(c[at, 2]); deck = max(set(y.tolist()), key=lambda v: a[at][y == v].sum())
            out.append(z - np.average(c[at, 2][y == deck], weights=a[at][y == deck]))
        return out


JOINT_REACH_M, JOINT_ALIKE, JOINT_MAX_M, JOINT_M2, JOINT_BIN_M = 6.0, 0.8, 15.0, 100.0, 0.2


def level_faces(tris):
    """(centres, areas) of the level triangles of a model, world metres"""
    t = np.concatenate(tris); n = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]); a = np.linalg.norm(n, axis=1) / 2; k = (np.abs(n[:, 2]) > 1.9 * a) & (a > 0.3)
    return t[k].mean(1), a[k]


def same_section(loose, fixed, reach=40.0, gap=8.0, least=5, same=0.12):
    """How far a model has to rise to run on in another of the same cross-section: where the two meet, every level of the one (rail
    beds, kerbs, undersides) is a level of the other, all by one step. KPHX's Sky Train goes on from tracks_5 to tracks_6 with six levels,
    3.6 m lower. None for anything less than all of them."""
    (c, a), (d, b) = loose, fixed
    if len(a) < least or len(b) < least:
        return None
    (i, _), far = shapely.STRtree(shapely.points(d[:, :2])).query_nearest(shapely.points(c[:, :2]), return_distance=True, all_matches=False)
    if far.min() > gap:
        return None
    o = c[i[far.argmin()], :2]; found = []
    for p, w in (loose, fixed):
        k = np.hypot(*(p[:, :2] - o).T) < reach; z, w = p[k, 2], w[k]; h = np.round(z / 0.1).astype(int); levels = []
        for q in np.unique(h):
            if w[h == q].sum() > 0.01 * w.sum() and (not levels or z[h == q].mean() - levels[-1] > 0.15):
                levels.append(z[h == q].mean())
        found.append(np.array(levels))
    u, v = found
    if len(u) != len(v) or len(u) < least:
        return None
    step = float(np.median(v - u)); other = np.unique((v[None] - u[:, None]).round(2)); other = other[np.abs(other - step) > 0.35]
    if np.abs(v - u - step).max() > same or any((np.abs(u[:, None] + x - v[None]).min(1) < same).sum() > len(u) / 2 for x in other):
        return None
    return step


def joint_step(loose, fixed):
    """How far a model has to rise (negative: sink) to meet models of known height it runs on into, by the level faces of one size
    lying beside each other: a track's deck, its kerbs and its underside all step by the same height. None where they do not say
    so plainly. loose, fixed: level_faces()."""
    c, a = loose; d, b = fixed
    if len(a) < 3 or len(b) < 3:
        return None
    i, j = shapely.STRtree(shapely.points(d[:, :2])).query(shapely.points(c[:, :2]), predicate='dwithin', distance=JOINT_REACH_M)
    step = d[j, 2] - c[i, 2]; k = (np.abs(step) < JOINT_MAX_M) & (a[i] > JOINT_ALIKE * b[j]) & (b[j] > JOINT_ALIKE * a[i])
    step, w = step[k], np.minimum(a[i], b[j])[k]
    if not len(step):
        return None
    o = np.argsort(step); step, run = step[o], np.r_[0, np.cumsum(w[o])]
    at = np.arange(-JOINT_MAX_M, JOINT_MAX_M, JOINT_BIN_M); near = run[np.searchsorted(step, at + 0.4)] - run[np.searchsorted(step, at - 0.4)]
    best = at[near.argmax()]; rest = near[np.abs(at - best) > 1.0].max()
    if near.max() < JOINT_M2 or near.max() < 2 * rest:
        return None
    k = np.abs(step - best) < 0.4
    return float(np.average(step[k], weights=w[o][k]))


CUT_M, ROOM_M, FLOOR_M, CUT_SHARE, CUT_M2 = 2.5, 3.5, 2.5, 0.25, 200.0


def open_cuts(fc, models):
    """The package's layers fill some of its own cuttings: at KDFW (32.88505, -97.04126) the raised ground of two taxiways (layer 10)
    lies over the plate of the road under their bridge (layer 8). The models tell: where one has a floor on the lower shape (a road,
    within FLOOR_M over it) and one a deck with ROOM_M of air over that shape, on CUT_SHARE of the deck, the lower shape goes on top.
    Changes the layers in fc. models: see ground(). Returns the features raised."""
    stack, origin = shapes(fc); fwd, _ = metres(origin); pairs = []
    for i, up in enumerate(stack):
        for low in stack[i + 1:]:
            g = up.area.intersection(low.area)
            if g.area < CUT_M2:
                continue
            q = shapely.get_coordinates(shapely.segmentize(g, 10.0))
            if np.median(up.z(q) - low.z(q)) > CUT_M:
                pairs.append((up, low, g, set(), set()))
    if not pairs:
        return []
    boxes = shapely.STRtree([p[2] for p in pairs])
    for lat, lon, hdg, msl, above, v, tri in models:
        if msl is None or len(tri) == 0 or max(np.ptp(v[:, 0]), np.ptp(v[:, 2])) < BIG_M:
            continue
        w = _world(lat, lon, hdg, v, fwd) + [0, 0, msl]
        hit = boxes.query(shapely.box(*w[:, :2].min(0), *w[:, :2].max(0)), predicate='intersects')
        if not len(hit):
            continue
        t = w[tri]; n = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]); size = np.linalg.norm(n, axis=1)
        t = t[(np.abs(n[:, 2]) > 0.95 * size) & (size > 1.0)]
        if not len(t):
            continue
        flat = shapely.polygons(t[:, :, :2]); z = t[:, :, 2].mean(1); tree = shapely.STRtree(flat)
        for k in hit:
            up, low, g, floor, deck = pairs[k]; x0, y0, x1, y1 = g.bounds
            c = np.stack(np.meshgrid(np.arange(x0, x1, CELL_M * 2), np.arange(y0, y1, CELL_M * 2)), -1).reshape(-1, 2)
            c = c[shapely.contains_xy(g, c)]
            if not len(c):
                continue
            a, b = tree.query(shapely.points(c), predicate='intersects'); over = z[b] - low.z(c[a]); top = up.z(c[a]) - z[b]
            floor |= set(map(tuple, c[a[(np.abs(over - FLOOR_M / 2) < FLOOR_M / 2 + TOUCH_M) & (top > CUT_M / 2)]].round(2).tolist()))
            deck |= set(map(tuple, c[a[(over > ROOM_M) & (top > -CUT_M)]].round(2).tolist()))
    top = {}
    for up, low, _, floor, deck in pairs:
        if len(floor & deck) * (2 * CELL_M) ** 2 >= CUT_M2 and len(floor & deck) >= CUT_SHARE * len(deck):
            top[low.feature] = max(top.get(low.feature, -math.inf), up.layer)
    for rank, k in enumerate(sorted(top, key=lambda k: fc['features'][k]['properties']['layer']), 1):
        fc['features'][k]['properties'].update(layer=top[k] + rank / 1000, cut=True)
    return sorted(top)


def object_ground(fc, models, gates=()):
    """(ground() of the shapes of fc, f(lat, lon) -> whether a point is on it)"""
    stack, origin = shapes(fc); fwd = metres(origin)[0]
    kept = shapely.union_all([s.area for s in stack]) if WHOLE else ground(stack, origin, models, gates)
    shapely.prepare(kept)
    return kept, lambda lat, lon: bool(shapely.contains_xy(kept, *fwd(np.array([[lon, lat]]))[0]))


def rings(fc, kept=None):
    """([ring of node numbers], their (kind, layer), node (lon, lat), node heights). kept: the only ground to keep (ground())"""
    stack, origin = shapes(fc)
    made = faces(stack)
    if kept is not None:
        made = [(q, s, kind) for p, s, kind in made if p.intersects(kept)
                for g in _polygons(p.intersection(kept)) for q in _no_holes(g)]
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


def write(fc, path, icao='', kept=None):
    """Returns the number of shapes written; no file without any"""
    out, tags, lonlat, z = rings(fc, kept)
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
