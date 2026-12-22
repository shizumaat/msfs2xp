"""msfs_structures.json (schema xptb.structures/1): what the author built as one piece, for XPTerrainBuilder to seat as one (2026-12-21).

The converter reads no terrain for this file. A structure is every fixed object that has to move together: what counts its height from one
point, stands on one another, touches, or runs on into one another. Its zero is one height; each member's `up` is how far its own zero
(the ground its author counted from) lies over that, stated by the author where the package shapes the ground at both points or both count from
one point, else derived from the geometry, else null. `contacts` are the places where visible geometry stands on ground. With `shape`
(a feature of msfs_terrain.geojson), `up` is the author's own ground there over the structure's zero; without, it is the foot's height.
`decides` is false for a foot that may be under the ground (piers, deep walls): it says nothing about where the ground is meant to be.
XPTerrainBuilder seats a structure by the median, over its contacts that decide, of finished ground minus `up`.
Every object row of the DSFs is in exactly one of `structures` and `follow`: check()."""
import collections
import hashlib
import json
import math
from pathlib import Path

import numpy as np

SCHEMA = 'xptb.structures/1'
SAME_M = 0.05               # joint tolerance: two answers this close are one
WELD_M = 0.02               # points this close are one point of a surface
FOOT_M = 0.3                # a foot: this near the lowest point of what stands there
CELL_M = 8.0                # one contact in each square this wide
CLEAR_M, STEP_M, CLIMB = 40.0, 1.5, 0.08    # not a foot: something of the structure stands lower, so near, by more than this and a road's climb
TALL_M = 0.3                # a flat sheet is no foot
NEAR_M, SLOPE = 2.0, 0.05   # the author's word is that the ground at a model's origin is its height 0: feet stay so close to that, more with distance
AGREE_M, AGREE_N, AGREE_SHARE = 0.3, 3, 0.5      # feet over the author's shapes that tell a structure's height: so close, so many, that share of them
REST_M, REST_N = 0.6, 0.5   # a smaller object rests on a level face this near under its lowest points, that share of them
REST_REACH_M = 6.0          # a deck this far from where two different grounds would put the object is another storey
BIG_M = 16.0
LONG_M = 80.0
HOST = 1.5                  # a row of cars stands on what is so much longer
SHEET_M, SHEET_M2 = 400.0, 100.0        # helper geometry: one face longer than this (KPHX's trains: 1288 m), or a level sheet so large by itself, deep under its model
END_M, END_N, END_SHARE = 1.5, 12, 0.9   # two models that end in one outline: their corners so near, so many, that share of them by one step
HOUSE_M, HOUSE_NEAR_M = 150.0, 10.0      # a model this small, its origin so near its own outline: the author's word on the ground there beats its feet
POINT_M, HAND_M = 0.5, 11.0  # origins this near are one point; models put by hand on a raised one miss it by so much (KDFW's ramps: 4 m)
DEEP_M = 3.0                # walls go no deeper under a floor that lies on the ground
FEET_MANY = 7               # feet on one height that need no other word
WHOLE_N, WHOLE_SHARE = 20, 0.55  # feet of a whole complex that tell its height: so many, any other answer no more than that share of them
CLEAR_ANSWER = 0.8          # an answer is clear when no other has this share of its votes (car parks repeat every storey)
RUN_M, RUN_WIDE_M, RUN_OFF_M, RUN_SHARE = 1.5, 15.0, 0.75, 0.7     # a track or road runs on into another: its last metres, no wider there (a hall is), so near the other sideways, that share of them on one step
JOINT_FAR_M = 3.0           # two models' own grounds may differ by so much
ROOF_REACH_M, ROOF_M = 80.0, 0.5       # a road is a ceiling for filled ground where the author's ground so near is as high as this under it
ROAD_M2 = 20.0              # the smallest piece of one


def source(p, model, lift, airport_alt):
    """What the package says of one placement: its own origin, the point its height counts from (a container's, for what is attached to
    one), and that height: over MSFS's ground there ('agl'), or MSL. lift: how far its converted object's zero is over the model's own.
    stated: 'agl' or 'msl' as the record's own flag has it, None where nothing said so (kind is then taken for 'agl')"""
    height = float(p.get('height_offset') or 0.0); msl = p.get('is_agl') is False and airport_alt is not None
    return {'model': model, 'at': (p['lat'], p['lon']), 'ground_at': (p.get('ground_lat', p['lat']), p.get('ground_lon', p['lon'])), 'hdg': p.get('hdg', 0.0),
            'kind': 'msl' if msl else 'agl', 'height': height + (airport_alt if msl else 0.0), 'lift': lift, 'stated': 'msl' if msl else 'agl' if p.get('is_agl') else None}


class _Member:
    """One placement: its rows and its solid triangles, heights over the ground its author counted from"""
    __slots__ = ('src', 'rows', 'T', 'path', 'fixed', 'point', 'known', 'size', 'far', 'shaped', 'stands')


def _members(entries, rows, fwd, z_at):
    """[_Member] of everything placed; rows without a placement (added by the converter itself) are members of their own"""
    import distance_models
    import msfs_patch as P
    of = {}
    for name, es in entries.items():
        for n, (e, r) in enumerate(zip(es, rows[name])):
            s = e.get('_src'); key = id(s) if s else (name, n)
            m = of.get(key)
            if m is None:
                m = of[key] = _Member(); m.src, m.rows, m.T, m.path, m.fixed = s, [], [], False, False
                m.far = bool(s) and distance_models.is_far(s['model'])
            m.rows.append((name, n)); m.path |= bool(e.get('_path')); m.fixed |= e.get('msl') is not None or r[0] == 'msl' and bool(s) and s['height'] >= 1.0      # (lifted: no object on the ground)
            if s and r[5] is not None and not m.far and len(r[6]):
                m.T.append((P._world(r[1], r[2], r[3], r[5], fwd) + [0, 0, s['height'] + s['lift']])[r[6]])
    out = [m for m in of.values()]; q = np.array([m.src['ground_at'][::-1] if m.src else (np.nan, np.nan) for m in out], float).reshape(-1, 2)
    xy = fwd(q); z = np.full(len(out), np.nan); k = ~np.isnan(xy[:, 0]); z[k] = z_at(xy[k])
    for m, p, g in zip(out, xy, z):
        m.T = _seen(np.concatenate(m.T), m.src['height']) if m.T else np.zeros((0, 3, 3))
        m.point = None if m.src is None else ('msl', *np.round(p, 1).tolist()) if m.src['kind'] == 'msl' else tuple(np.round(p, 1).tolist())
        m.shaped = None if np.isnan(g) else float(g)                     # the author's ground there
        m.stands = None; m.known = None if m.src is None else 0.0 if m.src['kind'] == 'msl' else None if np.isnan(g) else float(g)
        m.size = float(np.ptp(m.T[..., :2].reshape(-1, 2), axis=0).max()) if len(m.T) else 0.0
        # a hall of 300 m is no thing to lie on the terrain wherever its origin happens to be (KPHX's Terminal 3 connector): it is a structure, its height unknown
        m.fixed |= m.size >= LONG_M and m.src is not None and not m.path and not m.far
    _one_point([m for m in out if m.fixed and m.point and m.point[0] != 'msl' and m.known is None])
    return out


def _one_point(ms):
    """Members whose origins are one point but for the rounding, or for the hand that put them there, on ground the author does not shape"""
    from scipy.spatial import cKDTree
    raised = [m for m in ms if m.size >= BIG_M and m.src['height'] >= 1.0]; count = collections.Counter(m.point for m in raised); heads = []
    for q in sorted(count, key=lambda q: -count[q]):
        if not heads or np.hypot(*(np.array(heads) - q).T).min() > HAND_M:
            heads.append(q)
    rest = sorted({m.point for m in ms}); to = {}
    if heads:
        d, k = cKDTree(heads).query(rest); to = {q: heads[int(j)] for q, x, j in zip(rest, d, k) if x <= HAND_M}
    alone = [q for q in rest if q not in to]
    if alone:
        for k, near in enumerate(cKDTree(alone).query_ball_point(alone, POINT_M)):
            j = min(near); to[alone[k]] = to.get(alone[j], alone[j]) if j < k else alone[k]
    for m in ms:
        if m.point in heads or m.src['height'] >= 1.0 or to[m.point] not in heads or np.hypot(*np.subtract(m.point, to[m.point])) <= POINT_M:
            m.point = to[m.point]


class _Tied:
    """Groups whose members' heights over each other are known: up(i) is over the group's zero"""

    def __init__(self, n):
        self.to, self.off, self.ties = list(range(n)), [0.0] * n, []; self.zero = [None] * n        # zero: a group's, by its largest member of known height

    def find(self, i):
        d = 0.0
        while self.to[i] != i:
            d += self.off[i]; i = self.to[i]
        return i, d

    def tie(self, i, j, up, why=None):
        """i's zero is `up` over j's. False when both already are of one group. why: how it was worked out, None where the author says so"""
        (a, da), (b, db) = self.find(i), self.find(j)
        if a == b:
            return False
        self.to[a], self.off[a] = b, up + db - da
        if self.zero[b] is None and self.zero[a] is not None:
            self.zero[b] = self.zero[a] - self.off[a]
        if why:
            self.ties.append((i, j, why))
        return True


def _surfaces(T):
    """The number of the connected surface each triangle belongs to"""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    p = np.round(T.reshape(-1, 3) / WELD_M).astype(np.int64); _, v = np.unique(p, axis=0, return_inverse=True); v = v.reshape(-1, 3); n = v.max() + 1
    i = np.concatenate([v[:, 0], v[:, 1]]); j = np.concatenate([v[:, 1], v[:, 2]])
    return connected_components(coo_matrix((np.ones(len(i), bool), (i, j)), shape=(n, n)), directed=False)[1][v[:, 0]]


def seen_index(v, t):
    """The triangles t of the points v without a model's helper sheets, whose faces are longer than anything built"""
    q = np.asarray(v)[t]
    return t[np.ptp(q[..., [0, 2]], axis=1).max(1) < SHEET_M] if len(t) else t


def _seen(T, floor):
    """T without the faces a package lays under or round a model to keep it drawn from afar (mesh_convert/lod_sheet.py takes out the plain ones). floor: the
    height of the model's own zero"""
    T = T[np.ptp(T[..., :2], axis=1).max(1) < SHEET_M]
    n = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]); a = np.linalg.norm(n, axis=1) / 2; k = (np.abs(n[:, 2]) > 1.99 * a) & (a > SHEET_M2 / 8) & (T[..., 2].max(1) < floor - DEEP_M)
    if not k.any():
        return T
    s = _surfaces(T); drop = [g for g in np.unique(s[k]) if np.ptp(T[s == g][..., 2]) < TALL_M and a[s == g].sum() > SHEET_M2]
    return T[~np.isin(s, drop)]


def _lowest(q):
    """Which of the points have none much lower beside them"""
    from scipy.spatial import cKDTree
    return np.array([(q[k, 2] <= q[near, 2] + STEP_M + CLIMB * np.hypot(*(q[near, :2] - q[k, :2]).T)).all() for k, near in enumerate(cKDTree(q[:, :2]).query_ball_point(q[:, :2], CLEAR_M))], bool)


def feet(T, origin=None):
    """[x, y, height] where the triangles T stand on something: the lowest points of each connected surface, one in each CELL_M square.
    Not flat sheets, nothing that hangs over a lower part, and nothing the author's own word puts under the ground or in the air:
    origin: (x, y), where the ground is at height 0"""
    if not len(T):
        return np.zeros((0, 3))
    s = _surfaces(T); q = T.reshape(-1, 3); of = np.repeat(s, 3); n = s.max() + 1
    lo, hi = np.full(n, np.inf), np.full(n, -np.inf); np.minimum.at(lo, of, q[:, 2]); np.maximum.at(hi, of, q[:, 2]); solid = hi - lo >= TALL_M
    q, of = q[solid[of]], of[solid[of]]
    if not len(q):
        return np.zeros((0, 3))
    if origin is not None:
        room = NEAR_M + SLOPE * np.hypot(*(q[:, :2] - origin).T); q, of, room = (x[q[:, 2] >= -room] for x in (q, of, room))
        if not len(q):
            return np.zeros((0, 3))
    c = np.floor(q[:, :2] / CELL_M).astype(np.int64); key = np.column_stack([c, of]); o = np.lexsort((q[:, 2], key[:, 2], key[:, 1], key[:, 0]))
    first = np.r_[True, (np.diff(key[o], axis=0) != 0).any(1)]; low = q[o][first]          # each surface's lowest point in each square
    o = np.lexsort((low[:, 2], low[:, 1] // CELL_M, low[:, 0] // CELL_M)); low = low[o]
    c = np.floor(low[:, :2] / CELL_M); low = low[np.r_[True, (np.diff(c, axis=0) != 0).any(1)]]             # and the lowest of them
    low = low[_lowest(low)]
    if origin is not None:
        low = low[low[:, 2] <= NEAR_M + SLOPE * np.hypot(*(low[:, :2] - origin).T)]
    return low


def agreed(heights):
    """(their height, how many, their spread) where so many of these answers are one, else None"""
    g = np.sort(np.asarray(heights, float))
    if len(g) < AGREE_N:
        return None
    n = np.searchsorted(g, g + AGREE_M, 'right') - np.arange(len(g)); b = int(n.argmax()); near = g[b:b + n[b]]
    return (float(np.median(near)), int(n[b]), round(float(np.ptp(near)), 3)) if n[b] >= AGREE_N and n[b] >= AGREE_SHARE * len(g) else None


def _level(T):
    """(level triangles that face up or down, areas)"""
    n = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]); a = np.linalg.norm(n, axis=1) / 2; k = (np.abs(n[:, 2]) > 1.9 * a) & (a > 0.3)
    return T[k], a[k]


def _points(q):
    import shapely
    return shapely.points(q)


def _decks(ms, big):
    """(level triangles of the big ones, whose each is, their normals, a tree of their outlines), or None"""
    import shapely
    faces = [_level(ms[i].T)[0] for i in big]; of = np.repeat(big, [len(f) for f in faces]).astype(int) if big else np.zeros(0, int)
    if not len(of):
        return None
    F = np.concatenate(faces); n = np.cross(F[:, 1] - F[:, 0], F[:, 2] - F[:, 0]); k = np.abs(n[:, 2]) > 1e-9
    return F[k], of[k], n[k], shapely.STRtree(shapely.polygons(F[k][:, :, :2]))


def _carried(ms, decks):
    """{point: (the height of its ground, how it is told)}: where the author shapes none at a building's origin, but does at the origins of the cars and
    people he put on it, their heights say how high its floors lie. Every storey is an answer to one car; one fits them all"""
    if decks is None:
        return {}
    F, of, n, tree = decks; cars = [m for m in ms if m.size < BIG_M and len(m.T) and not m.far and m.known is not None and not m.stands and m.src['kind'] == 'agl' and m.src['height'] >= 1.0]
    if not cars:
        return {}
    q = np.array([(lambda p: p[p[:, 2].argmin()])(m.T.reshape(-1, 3)) for m in cars]); mid = np.array([m.T[..., :2].reshape(-1, 2).mean(0) for m in cars]); known = np.array([m.known for m in cars])
    a, b = tree.query(_points(mid), predicate='intersects'); k = n[b, 2] < 0; a, b = a[k], b[k]          # a car stands on a face's front, not on a ceiling
    z = F[b, 0, 2] - ((mid[a] - F[b, 0, :2]) * n[b, :2]).sum(1) / n[b, 2]; votes = collections.defaultdict(set)
    for c, h, v in zip(a.tolist(), of[b].tolist(), (known[a] + q[a, 2] - z).tolist()):
        if ms[h].known is None and ms[h].point:
            votes[ms[h].point].add((c, round(v, 2)))
    out = {}
    for point, vs in votes.items():
        who, v = np.array([c for c, _ in vs]), np.array([x for _, x in vs]); o = np.argsort(v); who, v = who[o], v[o]; total = len(set(who.tolist()))
        i, j = np.arange(len(v)), np.searchsorted(v, v + AGREE_M, 'right'); score = np.array([len(set(who[x:y].tolist())) for x, y in zip(i, j)]); k = int(score.argmax()); best = v[k:j[k]]; at = float(np.median(best))
        rival = max((int(x) for x, w in zip(score, v) if abs(w - at) > 1.0), default=0)
        if score[k] >= AGREE_N and score[k] >= AGREE_SHARE * total and rival < CLEAR_ANSWER * score[k]:
            out[point] = (at, {'rule': 'carries', 'n': int(score[k]), 'of': total, 'next_best': rival, 'spread_m': round(float(np.ptp(best)), 3)})
    return out


def _rest(ms, big, tied, decks):
    """Ties each smaller object that stands on a big one's level faces to it. Both grounds given by the author: his heights stay.
    Returns the points whose own ground does not tell the height of what they stand on"""
    stood = set()
    if decks is None:
        return stood
    F, of, n, tree = decks; bigs = set(big); at_big = {ms[i].point for i in big}
    for i, m in enumerate(ms):
        if i in bigs or not len(m.T) or not m.src or m.src['kind'] == 'msl' or m.point in at_big:       # (a piece of a big one stands as that does)
            continue
        q = m.T.reshape(-1, 3); q = np.unique(q[q[:, 2] < q[:, 2].min() + FOOT_M].round(2), axis=0); q = q[::max(1, len(q) // 60)]
        a, b = tree.query(_points(q[:, :2]), predicate='intersects')
        if not len(a):
            continue
        z = F[b, 0, 2] - ((q[a, :2] - F[b, 0, :2]) * n[b, :2]).sum(1) / n[b, 2]; d = z - q[a, 2]; best = None
        for h in np.unique(of[b]):
            k = of[b] == h; same = tied.find(i)[0] == tied.find(int(h))[0]; both = m.known is not None and ms[h].known is not None
            guess = ms[h].known - m.known if both else 0.0                       # what this object's zero is over the host's, by the author
            x = d[k] if not both else d[k] + guess
            y = x[np.abs(x) < (REST_M if both or same else REST_REACH_M)]
            if not len(y) and both and ms[h].stands:                                 # the building's own height is worked out, the car's ground is not under it
                both, y = False, x[np.abs(x) < REST_REACH_M]
            x = y
            if not len(x):
                continue
            at = float(x[np.argmin(np.abs(x))]); on = len(np.unique(a[k][np.abs(d[k] + guess - at) < REST_M])) / len(q)
            if on >= REST_N and (best is None or abs(at) < abs(best[1])):
                best = (int(h), at, both, on, guess)
        # only what the author lifted off his ground: what stands on it stands on the ground beside, or under, a building
        if best and (m.src['height'] >= 1.0 or m.known is None and m.fixed):
            h, at, both, on, guess = best; up = m.known - ms[h].known if both else at - guess
            if not both:
                stood.add(m.point)
            tied.tie(i, h, up, None if both else {'rule': 'rests_on', 'n': int(round(on * len(q))), 'spread_m': round(abs(at), 3)})
    # rows of cars and trains, as large as a building: the ground at their origin is unknown, the deck under them is not (KPHX's garage and its Sky Train)
    there = collections.defaultdict(list)
    for i in big:
        m = ms[i]
        if m.known is not None or m.src['height'] < 1.0 and collections.Counter(ms[k].point for k in big)[m.point] < 2:
            continue
        q = m.T.reshape(-1, 3); q = np.unique(q[q[:, 2] < q[:, 2].min() + FOOT_M].round(2), axis=0); q = q[::max(1, len(q) // 60)]
        a, b = tree.query(_points(q[:, :2]), predicate='intersects'); k = (n[b, 2] < 0) & np.array([ms[h].size > HOST * m.size and ms[h].point != m.point for h in of[b].tolist()], bool); a, b = a[k], b[k]
        d = F[b, 0, 2] - ((q[a, :2] - F[b, 0, :2]) * n[b, :2]).sum(1) / n[b, 2] - q[a, 2]; best = None
        for h in np.unique(of[b]):
            x, w = d[of[b] == h], a[of[b] == h]; near = np.abs(x) < REST_REACH_M
            for at in np.unique(x[near].round(1)):
                on = len(np.unique(w[np.abs(x - at) < AGREE_M])) / len(q)
                if on >= CLEAR_ANSWER and (best is None or (on > best[2] + 0.05) or on > best[2] - 0.05 and abs(at) < abs(best[1])):
                    best = (int(h), float(np.median(x[np.abs(x - at) < AGREE_M])), on)
        if best:
            there[m.point].append((i, *best))
    for point, found in there.items():
        all_ = [i for i in big if ms[i].point == point]; i, h, at, on = min(found, key=lambda f: abs(f[2]))
        if len(all_) > len(found) and len([f for f in found if f[1] == h and abs(f[2] - at) < AGREE_M]) < AGREE_N:
            continue                                                                                 # one of many things there is no word for the others
        tied.tie(i, h, at, {'rule': 'rests_on', 'n': int(round(on * 60)), 'spread_m': round(abs(at), 3)})
    return stood


def _same_end(p, q):
    """How far the zero of a model lies over that of the next, where both end in one outline: every corner of the one's end has the other's beside it, all
    by one step (KPHX's Sky Train: 46 of 46 corners at each joint). p, q: their points. (step, corners) or None"""
    from scipy.spatial import cKDTree
    lo = np.maximum(p[:, :2].min(0), q[:, :2].min(0)) - END_M; hi = np.minimum(p[:, :2].max(0), q[:, :2].max(0)) + END_M
    p, q = (np.unique(w[((w[:, :2] >= lo) & (w[:, :2] <= hi)).all(1)].round(3), axis=0) for w in (p, q))
    if min(len(p), len(q)) < END_N:
        return None
    a, b = cKDTree(p[:, :2]), cKDTree(q[:, :2])
    for reach in (0.05, 0.3, END_M):
        pairs = a.query_ball_tree(b, reach); i = np.repeat(np.arange(len(p)), [len(x) for x in pairs]); j = np.array([y for x in pairs for y in x], int); n = len(np.unique(i))
        if n < END_N:
            continue
        d = q[j, 2] - p[i, 2]; o = np.argsort(d); d, i = d[o], i[o]; e = np.searchsorted(d, d + SAME_M, 'right'); score = np.zeros(len(d), int)
        for k in range(len(d)):
            if e[k] - k > score.max():                                       # no more corners than pairs
                score[k] = len(np.unique(i[k:e[k]]))
        k = int(score.argmax()); step = float(np.median(d[k:e[k]])); rest = np.abs(d - step) > 2 * SAME_M
        if score[k] < END_SHARE * n:
            return None
        v = d[rest]; w = i[rest]; other = max((len(np.unique(w[x:y])) for x, y in enumerate(np.searchsorted(v, v + SAME_M, 'right'))), default=0)
        return (step, int(score[k])) if other <= score[k] / 2 else None
    return None


def _one_ground(ms, big, tied, entries):
    """Where the joints of long pieces show that the ground at many origins, far apart, is one height, what touches them and is counted from ground nobody
    knows either has the same (KPHX: six origins of the Sky Train over 5 km; Terminal 3's connector). Not what now stands on another level: a taxiway
    bridge touches the track too, its origin down in the road's cutting"""
    import shapely
    here = collections.defaultdict(list)
    for m in ms:
        if m.src:
            here[m.point].append(m)

    def drawn(i):
        z = [entries[name][n]['msl'] - m.src['height'] - m.src['lift'] for m in here[ms[i].point] for name, n in m.rows if entries[name][n].get('msl') is not None]
        return float(np.median(z)) if z else math.nan
    group = collections.defaultdict(list)
    for a, b, w in tied.ties:
        if w['rule'] == 'same_end':
            group[tied.find(a)[0]] += [a, b]
    for root, its in group.items():
        its = sorted(set(its)); z = [tied.find(i)[1] for i in its]; at = [ms[i].point for i in its]
        if len(set(at)) < 4 or np.ptp(z) > 2 * AGREE_M or tied.zero[root] is not None:
            continue
        now = np.nanmedian([drawn(i) for i in its]) if any(drawn(i) == drawn(i) for i in its) else math.nan
        there = shapely.STRtree([shapely.Polygon(t) for i in its for t in ms[i].T[..., :2]]); alike = {'rule': 'one_ground', 'n': len(set(at)), 'spread_m': round(float(np.ptp(z)), 3)}
        for i in big:
            if ms[i].known is None and tied.zero[tied.find(i)[0]] is None and tied.find(i)[0] != tied.find(root)[0] and abs(drawn(i) - now) < JOINT_FAR_M:
                p = ms[i].T.reshape(-1, 3); p = np.unique(p[:, :2].round(1), axis=0)
                if len(there.query(_points(p), predicate='dwithin', distance=0.3)[0]) >= AGREE_N:
                    tied.tie(i, its[0], float(np.median(z)) - z[0], alike)


def _plan(T):
    """The top of a model over the plan: (x, y of the first cell, heights by rows, cell size)"""
    import terrain_models as M
    T = T[np.abs(np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0])[:, 2]) > 1e-3]
    if not len(T):
        return 0.0, 0.0, np.zeros((0, 0)), M.CELL_M
    lo, hi = T[:, :, :2].min((0, 1)), T[:, :, :2].max((0, 1)); u, v = np.floor(lo); nx, ny = (np.ceil((hi - [u, v]) / M.CELL_M) + 1).astype(int)
    return u, v, M._raster(T, u, v, nx, ny) if nx * ny < 6e7 else np.zeros((0, 0)), M.CELL_M


def _through(a, b, origin):
    """How far the track a has to rise to run through the building b on its floor: its top inside b against the one height nearly all of
    b's feet are on (KDFW's Skylink depot). None where it does not run through, or the feet do not say"""
    import shapely
    f = feet(b, origin)
    if not len(f):
        return None
    low = f[:, 2].min(); u, v, Z, cell = _plan(a)
    if (f[:, 2] <= low + SAME_M).sum() < max(FEET_MANY, 0.5 * len(f)) or not Z.size:
        return None
    y, x = np.nonzero(np.isfinite(Z)); q = np.column_stack([u + (x + 0.5) * cell, v + (y + 0.5) * cell]); hull = shapely.MultiPoint(b.reshape(-1, 3)[:, :2]).convex_hull; shapely.prepare(hull); k = shapely.contains_xy(hull, q)
    return float(low - np.median(Z[y[k], x[k]])) if k.sum() * cell ** 2 > RUN_WIDE_M * LONG_M / 2 else None


def _runs_on(a, b, z_max=15.0):
    """How far the long model a has to rise to run on into b where a ENDS: the surfaces of its last metres are b's, right there, by one
    step. What a only passes over or under is no joint (KDFW's Skylink branch ends at the lower of two rails and passes under the upper
    one, 5.5 m higher and of the same section). a, b: triangles. (step, share) or None"""
    from scipy.spatial import cKDTree
    p = a.reshape(-1, 3); mid = p[:, :2].mean(0); axis = np.linalg.svd(p[:, :2][::max(1, len(p) // 20000)] - mid, full_matrices=False)[2]; along, across = ((p[:, :2] - mid) @ axis.T).T
    if np.ptp(along) < LONG_M or _plan(a)[2].size == 0 or np.isfinite(_plan(a)[2]).sum() * _plan(a)[3] ** 2 > 2 * RUN_WIDE_M * np.hypot(np.ptp(along), np.ptp(across)):
        return None                                                              # a hall, not a track
    best = None
    for s in (1.0, -1.0):
        k = along * s > (along * s).max() - RUN_M; tip = p[k]
        if np.ptp(across[k]) > RUN_WIDE_M:
            continue
        lo, hi = tip[:, :2].min(0) - 0.01, tip[:, :2].max(0) + 0.01
        A = _dense(a, lo, hi, 0.25, 2); A = A[((A[:, :2] - mid) @ axis[0]) * s > (along * s).max() - RUN_M] if len(A) else A
        B = _dense(b, lo - RUN_OFF_M, hi + RUN_OFF_M, 0.25, 2)
        if len(A) < 20 or len(B) < 20:
            continue
        steps, ks = [], []
        for k, near in enumerate(cKDTree(B[:, :2]).query_ball_point(A[:, :2], RUN_OFF_M)):
            d = np.unique((B[near, 2] - A[k, 2]).round(2)) if near else np.zeros(0); d = d[np.abs(d) < z_max]; steps += d.tolist(); ks += [k] * len(d)
        if not steps:
            continue
        steps, ks = np.array(steps), np.array(ks); at = np.unique(steps.round(1)); share = np.array([len(np.unique(ks[np.abs(steps - x) < 0.15])) for x in at]) / len(A)
        n = share.argmax(); other = share[np.abs(at - at[n]) > 1.0].max(initial=0.0)
        if share[n] >= RUN_SHARE and other < CLEAR_ANSWER * share[n] and (best is None or share[n] > best[1]):
            step = at[n]
            for _ in range(4):
                step = np.median(steps[np.abs(steps - step) < 0.15])
            best = (float(step), float(share[n]))
    return best


def _joints(ms, big, tied):
    """Ties big models that touch or run on into one another: by the author's grounds where he gives both, else by the level faces they
    share (msfs_patch.joint_step, same_section), each counted from its own ground"""
    import shapely
    from scipy.spatial import cKDTree
    import msfs_patch as P
    boxes = [shapely.multipoints(ms[i].T.reshape(-1, 3)[:, :2]).minimum_rotated_rectangle for i in big]          # all points: a long track's very end counts
    tree = shapely.STRtree(boxes); level = {}; edge = []

    def faces(i):
        if i not in level:
            t, a = _level(ms[i].T); level[i] = (t.mean(1), a)
        return level[i]
    for x, y in sorted({(min(a, b), max(a, b)) for a, b in zip(*tree.query(boxes, predicate='dwithin', distance=P.JOINT_REACH_M)) if a != b}):
        i, j = big[x], big[y]; a, b = ms[i], ms[j]
        if a.known is not None and b.known is not None:
            step, how = a.known - b.known, 'author' if not (a.stands or b.stands) else 'stands_on'
        else:
            (c, u), (d, v) = faces(i), faces(j); step, how = None, None
            end = _same_end(a.T.reshape(-1, 3), b.T.reshape(-1, 3))
            if end and min(a.size, b.size) < LONG_M and a.src and b.src:              # one row of cars like another, a storey higher, is no joint: grounds so near one another are alike
                (p, q) = (np.array(m.src['ground_at']) * [111132.0, 111132.0 * math.cos(math.radians(m.src['ground_at'][0]))] for m in (a, b))
                if abs(end[0]) > AGREE_M + min(SLOPE * np.hypot(*(p - q)), STEP_M):
                    continue
            run = None if end else max(filter(None, (_runs_on(a.T, b.T), (lambda e: e and (-e[0], e[1]))(_runs_on(b.T, a.T)))), key=lambda e: e[1], default=None)
            if end:
                step, how = end[0], 'same_end'
            elif run:
                fine = P.joint_step((c, u), (d, v)) if len(u) and len(v) else None
                step, how = (fine, 'joint') if fine is not None and abs(fine - run[0]) < 2 * SAME_M else (run[0], 'runs_on')
            elif len(u) and len(v):
                step, how = P.same_section((c, u), (d, v)), 'same_section'
                if step is None:
                    step, how = P.joint_step((c, u), (d, v)), 'joint'
                if step is not None and abs(step) > JOINT_FAR_M:
                    step = None
            if step is None:
                continue
        # they have to touch once they stand so, not only their outlines
        lo = np.maximum(a.T.reshape(-1, 3)[:, :2].min(0), b.T.reshape(-1, 3)[:, :2].min(0)) - 1.0; hi = np.minimum(a.T.reshape(-1, 3)[:, :2].max(0), b.T.reshape(-1, 3)[:, :2].max(0)) + 1.0
        p, q = (_dense(m.T, lo, hi) for m in (a, b))
        if not len(p) or not len(q):
            continue
        near = cKDTree(q).query(p + [0, 0, step], distance_upper_bound=0.6 if how in ('author', 'stands_on') else P.JOINT_REACH_M)[0]; n = int(np.isfinite(near).sum())
        if n >= 3:
            edge.append((0 if how == 'author' else 1 if how == 'same_end' else 2, -n, i, j, step, how, n))
    ends = {i for *_, i, j, _, how, _ in edge if how == 'runs_on'}; ends |= {j for *_, i, j, _, how, _ in edge if how == 'runs_on' and ms[j].size < ms[i].size}
    ends -= {i for *_, i, j, _, how, _ in edge if how == 'runs_on' and ms[j].size < ms[i].size}
    kept = []
    for e in edge:                                                               # where a track goes is told by its end, not by what it passes
        i, j = e[2], e[3]
        if e[5] == 'joint' and {i, j} & ends:
            t, b = (i, j) if i in ends else (j, i); step = None if ms[b].known is not None or b in ends else _through(ms[t].T, ms[b].T, None)
            if step is not None:
                kept.append((*e[:4], step if t == i else -step, 'runs_through', e[6]))
        else:
            kept.append(e)
    edge = kept
    size, sure = collections.defaultdict(float), collections.defaultdict(bool)
    for i, m in enumerate(ms):
        root = tied.find(i)[0]; size[root] = max(size[root], m.size); sure[root] |= m.known is not None and not m.stands
    for _, _, i, j, step, how, n in sorted(edge):
        (g, dg), (h, dh) = tied.find(i), tied.find(j)
        if g == h:
            continue
        # a bridge whose height is only worked out does not tell a larger complex the complex's (KDFW's terminals, by a road bridge)
        if how not in ('author', 'stands_on') and any(tied.zero[x] is not None and not sure[x] and tied.zero[y] is None and size[x] < size[y] for x, y in ((g, h), (h, g))):
            continue
        # a group of known height keeps it, whatever a joint says
        if how not in ('author', 'stands_on') and tied.zero[g] is not None and tied.zero[h] is not None:
            tied.tie(i, j, (tied.zero[g] + dg) - (tied.zero[h] + dh))
        else:
            tied.tie(i, j, step, None if how == 'author' else {'rule': how, 'n': n, 'spread_m': SAME_M})
        to = tied.find(i)[0]; size[to] = max(size[g], size[h]); sure[to] = sure[g] or sure[h]


def _dense(T, lo, hi, step=1.0, digits=1):
    """Points along the triangles' edges in a box, `step` apart"""
    k = (T[..., :2].max(1) >= lo).all(1) & (T[..., :2].min(1) <= hi).all(1); T = T[k]
    if not len(T):
        return np.zeros((0, 3))
    a, b = T.reshape(-1, 3), T[:, [1, 2, 0]].reshape(-1, 3)
    n = np.minimum(np.ceil(np.linalg.norm(b - a, axis=1) / step).astype(int), 400) + 1; i = np.repeat(np.arange(len(a)), n)
    f = (np.arange(n.sum()) - np.repeat(np.cumsum(n) - n, n)) / np.maximum(n[i] - 1, 1); q = a[i] + (b[i] - a[i]) * f[:, None]
    return np.unique(q[(q[:, :2] >= lo).all(1) & (q[:, :2] <= hi).all(1)].round(digits), axis=0)


def build(entries, rows, fc, doc, log=lambda m: None, solved=None):
    """[structure], and {(DSF, row): its member's number, or None for what follows the ground}. entries: {DSF: [the objects the converter
    places]}, rows: terrain_write.rows() of them, fc: the author's ground, doc: msfs_terrain.geojson's"""
    import shapely
    import msfs_patch as P
    stack, origin = P.shapes(fc); fwd, back = P.metres(origin); z_at = P._on_shapes(stack)
    ms = [m for m in _members(entries, rows, fwd, z_at)]; follow = [m for m in ms if not m.fixed]; ms = [m for m in ms if m.fixed]
    big = [i for i, m in enumerate(ms) if m.size >= BIG_M]; tied = _Tied(len(ms)); first = {}
    # solved: {(lat, lon) of a container: its ground's height, from the jetways that must meet its terminals} (jetway_mounts.container_grounds)
    for (la, lo), z in (solved or {}).items():
        at = {m.point for m in ms if m.src and m.src['kind'] == 'agl' and m.src['height'] >= 1.0 and m.known is None and abs(m.src['ground_at'][0] - la) < 1e-4 and abs(m.src['ground_at'][1] - lo) < 1e-4}
        for m in ms:
            if m.point in at and m.known is None:
                m.known, m.stands = float(z), {'rule': 'gates'}
    decks = _decks(ms, big)
    for point, (z, why) in _carried(ms, decks).items():                            # many cars, each on the author's ground, before one deck that looks level with it (KMRY's terminal)
        for m in ms:
            if m.point == point and m.known is None:
                m.known, m.stands = z, why
    seats = P.Seats(fc)
    for point, js in _by_point(ms, big).items():
        if all(ms[i].known is None for i in js):
            z, why = _told(ms, js, seats, fwd)
            for m in ms if z is not None else ():
                if m.point == point:
                    m.known, m.stands = z, why

    def zero(root):
        """a group's zero, by its members on the author's ground"""
        z = [ms[i].known - tied.find(i)[1] for i in inside[root] if ms[i].known is not None]
        return float(np.median(z)) if z else None
    inside = collections.defaultdict(list)
    for i, m in enumerate(ms):
        tied.zero[i] = m.known
    for i in sorted(range(len(ms)), key=lambda i: -ms[i].size):                   # the largest of a point carries its group
        if ms[i].point:
            j = first.setdefault(ms[i].point, i)
            if i != j:
                tied.tie(i, j, 0.0)
    _joints(ms, big, tied); _one_ground(ms, big, tied, entries); stood = _rest(ms, big, tied, decks)
    for m in ms:
        if m.point in stood and m.size < BIG_M:
            m.known = None
    bare = [i for i, m in enumerate(ms) if not len(m.T)]; lost = {}               # lights and the like, on a point nobody shares
    over = [i for i in big if ms[i].src and ms[i].src['kind'] == 'agl']                  # one given in MSL has no ground to count from
    if over and bare:
        hull = shapely.STRtree([shapely.MultiPoint(ms[i].T.reshape(-1, 3)[::max(1, len(ms[i].T) // 300), :2]).convex_hull for i in over])
        for i in bare:
            if any(tied.find(k)[0] == tied.find(i)[0] for k in range(len(ms)) if k != i) if ms[i].known is None else True:
                continue
            la, lo = _place(rows, ms[i]); near = hull.query_nearest(shapely.Point(fwd(np.array([[lo, la]]))[0]), max_distance=30.0)
            if len(near):
                tied.tie(i, over[int(near[0])], 0.0); lost[i] = over[int(near[0])]
    inside.clear()
    for i in range(len(ms)):
        inside[tied.find(i)[0]].append(i)
    ground = [(k, shapely.Polygon(fwd(np.array(f['geometry']['coordinates'][0], float)[:, :2])).buffer(0)) for k, f in enumerate(doc['features'])
              if f['properties']['kind'] in ('pad', 'floor') and 'source' not in f['properties']]
    tree = shapely.STRtree([g for _, g in ground])

    def feature(q):
        out = [None] * len(q)
        for a, b in zip(*tree.query(shapely.points(q), predicate='dwithin', distance=0.1)) if len(q) else ():
            out[a] = ground[b][0]
        return out
    out, of = [], {}
    for root in sorted(inside, key=lambda r: -max(ms[i].size for i in inside[r])):
        number = len(out); members, points, origins = [], [], []; z0 = zero(root); ev = None; at_shape = []
        own = sorted(inside[root], key=lambda i: -ms[i].size); said = lambda i: 'known' if ms[i].known is not None and not ms[i].stands else ms[i].point or i
        main = 'known' if any(said(i) == 'known' for i in own if ms[i].size >= BIG_M or ms[own[0]].size < BIG_M) else said(own[0])                           # whose heights the author gives over one another
        src = 'unknown' if z0 is None else 'author' if main == 'known' else 'derived'; ev = ms[own[0]].stands if src == 'derived' else None
        for k, i in enumerate(own):
            m, up = ms[i], tied.find(i)[1]; how, e = 'author', None
            if m.src is None:
                how = 'unknown'
            elif i in lost:                                                      # a light on its own: counted from the ground of the model it is at
                how, e = 'derived', {'rule': 'at_model', 'n': 1, 'spread_m': None, 'with': lost[i]}
            elif said(i) != main:
                how = 'derived'; e = next(({**w, 'with': b if said(a) == said(i) else a} for a, b, w in tied.ties if said(i) in (said(a), said(b)) and said(a) != said(b)), ms[i].stands)
            here = {'id': f's{number}m{k}', 'path': m.path, 'n': i, 'evidence': e, 'source': how, 'up': None if how == 'unknown' else up + m.src['height'] + m.src['lift'],
                    'src': m.src, 'known': m.known}
            members.append(here)
            for r in m.rows:
                of[r] = (number, k)
            if len(m.T) and how != 'unknown':
                g = fwd(np.array([m.src['ground_at'][::-1]]))[0] if m.src['kind'] == 'agl' else None
                f = feet(m.T, g) if m.size >= BIG_M else m.T.reshape(-1, 3)[[int(m.T.reshape(-1, 3)[:, 2].argmin())]]
                if len(f):
                    points.append(np.column_stack([f + [0, 0, up], np.full(len(f), k)]))
                # walls go on under the ground (KMRY's hangars 0.95 m under the author's own flat pads), by nobody knows how much
                if g is not None and m.known is None and BIG_M <= m.size < HOUSE_M and shapely.MultiPoint(m.T.reshape(-1, 3)[:, :2]).convex_hull.distance(shapely.Point(g)) < HOUSE_NEAR_M:
                    origins.append((*g, up, k, float(f[np.hypot(*(f[:, :2] - g).T).argmin(), 2]) + up if len(f) else None))
            if m.shaped is not None and i not in lost:
                at_shape.append((k, m.shaped, m.src['ground_at']))
        ids = {m['n']: m['id'] for m in members}
        for m in members:
            if m['evidence'] and 'with' in m['evidence']:
                m['evidence'] = {**m['evidence'], 'with': ids.get(m['evidence']['with'])}
        contacts, off = [], 0; at_origin = {o[3] for o in origins}; points = [p for p in points if len(p) and p[0, 3] not in at_origin]
        for x, y, h, k, foot in origins:
            lon, lat = back(np.array([[x, y]]))[0]
            contacts.append({'member': members[k]['id'], 'at': [round(float(lon), 8), round(float(lat), 8)], 'up': round(float(h), 3), 'kind': 'origin', 'foot': None if foot is None else round(foot, 3), 'foot_over_ground': None if foot is None else round(foot - float(h), 3),
                             'ground_msl': {'value': None, 'source': 'unknown'}, 'shape': None})
        if points:
            w = np.concatenate(points); w = w[_lowest(w)]
            o = np.lexsort((w[:, 2], w[:, 1] // CELL_M, w[:, 0] // CELL_M)); w = w[o]; w = w[np.r_[True, (np.diff(np.floor(w[:, :2] / CELL_M), axis=0) != 0).any(1)]]
            z = z_at(w[:, :2]); d = z - w[:, 2]
            if z0 is None and members[0]['source'] != 'unknown':                        # many feet of the whole, on the author's ground (KPHX's Sky Train: 77, the next best 39)
                e = np.sort(d[~np.isnan(d)]); n = np.searchsorted(e, e + AGREE_M, 'right') - np.arange(len(e))
                if len(e) and n.max() >= WHOLE_N:
                    at = int(n.argmax()); at_z = float(np.median(e[at:at + n[at]])); rival = int(max(n[np.abs(e + AGREE_M / 2 - at_z) > 1.0], default=0))
                    if rival <= WHOLE_SHARE * n[at]:
                        z0, src = at_z, 'derived'; ev = {'rule': 'whole_stands_on', 'n': int(n[at]), 'of': len(e), 'next_best': rival, 'spread_m': round(float(np.ptp(e[at:at + n[at]])), 3)}
            for (x, y, h, k), g, s in zip(w, z, feature(w[:, :2])):
                touch = z0 is not None and not np.isnan(g) and abs(g - z0 - h) < P.TOUCH_M
                off += z0 is not None and not np.isnan(g) and not touch
                if z0 is not None and not np.isnan(g) and not touch:
                    continue                                                            # over the author's ground, or under it: it stands on none of it
                lon, lat = back(np.array([[x, y]]))[0]
                contacts.append({'member': members[int(k)]['id'], 'at': [round(float(lon), 8), round(float(lat), 8)], 'up': round(float(g - z0 if touch else h), 3), 'kind': 'stands',
                                 'foot': round(float(h), 3), 'foot_over_ground': round(float(h - g + z0), 3) if touch else None, 'ground_msl': {'value': round(float(g), 3) if touch else None, 'source': 'author' if touch else 'unknown'}, 'shape': s if touch else None})
        if not contacts and z0 is None:                                             # all in the air: the ground at its largest member's origin
            m, up = ms[own[0]], tied.find(own[0])[1]; lat, lon = m.src['ground_at'] if m.src else _place(rows, m)
            contacts.append({'member': members[0]['id'], 'at': [round(lon, 8), round(lat, 8)], 'up': round(up, 3), 'kind': 'origin', 'foot': None, 'foot_over_ground': None, 'ground_msl': {'value': None, 'source': 'unknown'}, 'shape': None})
        if z0 is not None and not any(c['ground_msl']['value'] is not None for c in contacts):       # hangs from, or only counts from, the author's ground
            for (k, g, (la, lo)), s in zip(at_shape, feature(fwd(np.array([a[2][::-1] for a in at_shape]))) if at_shape else ()):
                contacts.append({'member': members[k]['id'], 'at': [round(lo, 8), round(la, 8)], 'up': round(g - z0, 3), 'kind': 'origin', 'foot': None, 'foot_over_ground': None,
                                 'ground_msl': {'value': round(g, 3), 'source': 'author'}, 'shape': s})
        zeros = {m['id']: tied.find(m['n'])[1] for m in members}
        if z0 is None:
            have = {c['member'] for c in contacts if c['kind'] == 'origin'}; points = set()
            for k, i in enumerate(own):
                m = ms[i]
                if m.size >= BIG_M and m.src and m.src['kind'] == 'agl' and members[k]['source'] != 'unknown' and members[k]['id'] not in have and m.point not in points and m.shaped is None:
                    points.add(m.point); g = fwd(np.array([m.src['ground_at'][::-1]]))[0]; f = feet(m.T, g); f = f[np.hypot(*(f[:, :2] - g).T).argmin()][2] + tied.find(i)[1] if len(f) else None
                    contacts.append({'member': members[k]['id'], 'at': [round(m.src['ground_at'][1], 8), round(m.src['ground_at'][0], 8)], 'up': round(tied.find(i)[1], 3), 'kind': 'origin', 'foot': None if f is None else round(float(f), 3),
                                     'foot_over_ground': None if f is None else round(float(f - tied.find(i)[1]), 3), 'ground_msl': {'value': None, 'source': 'unknown'}, 'shape': None})
        # which of them say where the ground is meant to be: the author's ground, his height 0, a foot at it. A pier or a wall goes on under the ground, nobody knows how far
        for c in contacts:
            c['decides'] = c['ground_msl']['value'] is not None or c['kind'] == 'origin' or abs(c['up'] - zeros[c['member']]) <= FOOT_M
        if not any(c['decides'] for c in contacts):                                 # something has to: the author's height 0, at the origin of its largest member
            k = next((k for k, i in enumerate(own) if ms[i].src and ms[i].src['kind'] == 'agl' and members[k]['source'] != 'unknown'), None)
            if k is not None:
                la, lo = ms[own[k]].src['ground_at']
                contacts.append({'member': members[k]['id'], 'at': [round(lo, 8), round(la, 8)], 'up': round(tied.find(own[k])[1], 3), 'kind': 'origin', 'foot': None, 'foot_over_ground': None,
                                 'ground_msl': {'value': None, 'source': 'unknown'}, 'shape': None, 'decides': True})
        told = [c['up'] for c in contacts if c['ground_msl']['value'] is not None]; residual = [c['ground_msl']['value'] - c['up'] - z0 for c in contacts if c['ground_msl']['value'] is not None]
        shapes_ = feature(fwd(np.array([a[2][::-1] for a in at_shape]))) if at_shape else []
        out.append({'id': f's{number}', 'kind': 'structure', 'zero_msl': {'value': None if z0 is None else round(z0, 3), 'source': src, **({'evidence': ev} if ev else {})},
                    'members': members, 'contacts': contacts, 'off_feet': int(off), 'spread_m': round(float(np.ptp(residual)), 3) if told else None, 'tolerance_m': SAME_M,
                    'origins_on_shapes': [{'member': members[k]['id'], 'shape': s, 'ground_msl': round(g, 3), 'source': 'author'} for (k, g, _), s in zip(at_shape, shapes_)]})
    return out, of, ms


def _told(ms, js, seats, fwd):
    """(the height of the ground the models js count from, how they tell it): the author shapes none at their one point. By the decks that run on
    into his ground; else by the feet that stand on it; (None, None) where neither says so. No terrain is asked"""
    T = np.concatenate([ms[i].T for i in js]); ident = np.arange(3 * len(T)).reshape(-1, 3); lat, lon = ms[js[0]].src['ground_at']; big = ms[max(js, key=lambda i: ms[i].size)]
    # as msfs_patch.Seats takes a model: from its point, east, up, south
    o = fwd(np.array([[lon, lat]]))[0]; v = (T - [*o, 0.0]).reshape(-1, 3)[:, [0, 2, 1]] * [1, 1, -1]; parts = [(lat, lon, 0.0, 0.0, v, ident)]; near = seats._round(parts, 200.0); told = []
    for guess in sorted({round(float(q)) for q in np.percentile(near, [5, 50, 95])}) if len(near) else ():
        z = seats.ground(parts, guess); told += [z] if z is not None and seats.sure else []
    answers = []                                                                 # a bridge's decks and a building's feet may each tell
    if told and np.ptp(told) < AGREE_M:                                          # the same wherever the search begins
        answers.append((float(np.median(told)), {'rule': 'meets', 'n': len(told), 'spread_m': round(float(np.ptp(told)), 3)}))
    f = np.concatenate([feet(ms[i].T, o) for i in js]); ground = seats.z_at(f[:, :2]); d = ground - f[:, 2]; on = ~np.isnan(d); g = agreed(d[on])
    if g:
        k = np.abs(d[on] - g[0]) <= AGREE_M; deep = big.src['height'] - float(f[on][k, 2].max()); why = {'rule': 'stands_on', 'n': g[1], 'spread_m': g[2], 'buried_up_to_m': round(max(0.0, deep), 2)}
        # walls that go on under the ground: the floor (the model's own zero) lies on the highest of it
        foot = (min(g[0], float(ground[on][k].max()) - big.src['height']), {**why, 'rule': 'floor_on_ground'}) if deep > FOOT_M else (g[0], why)
        # a few feet may lie on another level than the one meant (KDFW's bridge 55, a ramp's side walls): their answer has to be the author's ground round the point too
        beside = seats._round(parts, 50.0); lo, hi = np.percentile(beside, [5, 95]) if len(beside) else (np.nan, np.nan); out_ = lambda z: max(lo - z, z - hi, 0.0) if len(beside) else np.nan
        many = g[1] >= FEET_MANY
        if deep <= DEEP_M and (many or out_(foot[0]) < 0.5) and not _misled(ms, big, seats, fwd):
            if not answers or abs(foot[0] - answers[0][0]) < 1.0:
                return foot
            # a hangar's roof level with the ground beside it is no deck (KMRY)
            if many or out_(answers[0][0]) > 1.0:
                return foot[0], {**foot[1], 'against': {'rule': 'meets', 'value': round(answers[0][0], 3)}}
    return answers[0] if answers else (None, None)


def _misled(ms, big, seats, fwd):
    """Whether the feet of this model tell another height than the author gives, where it stands on ground he shapes"""
    for m in [m for m in ms if m.src and m.src['model'] == big.src['model'] and m.known is not None and not m.stands and len(m.T)][:12]:
        f = feet(m.T, fwd(np.array([m.src['ground_at'][::-1]]))[0]); d = seats.z_at(f[:, :2]) - f[:, 2] if len(f) else np.zeros(0); g = agreed(d[~np.isnan(d)])
        if g and abs(g[0] - m.known) > 1.0:
            return True
    return False


def _by_point(ms, big):
    out = collections.defaultdict(list)
    for i in big:
        if ms[i].point:
            out[ms[i].point].append(i)
    return out


def _place(rows, m):
    name, n = m.rows[0]; r = rows[name][n]
    return r[1], r[2]


def drawn_zero(structure, ms, entries):
    """The height the DSFs now give the structure's zero: by its largest member with a fixed height, not by what stands on it
    nor by a light beside it"""
    for m in sorted((m for m in structure['members'] if m['up'] is not None and (m['evidence'] or {}).get('rule') != 'at_model'), key=lambda m: -ms[m['n']].size):
        z = [entries[name][n]['msl'] for name, n in ms[m['n']].rows if entries[name][n].get('msl') is not None]
        if z:
            return float(np.median(z)) - m['up']
    return None


def seat(built, entries, log=print):
    """Gives every member the height the structure's zero and its `up` make: the author's where his ground tells the zero, else that of
    the structure's largest member, so that what stands on it stands on it. Returns how many rows moved"""
    structures, _, ms = built; count, far = 0, []
    for s in structures:
        loose = collections.defaultdict(lambda: ([], []))                           # of unknown height in it: a lamp stays with the model it lights
        for m in s['members']:
            if m['up'] is None and m['src']:
                for name, n in ms[m['n']].rows:
                    e = entries[name][n]; up = m['src']['height'] + m['src']['lift']; fixed, free = loose[ms[m['n']].point]
                    fixed.append(e['msl'] - up) if e.get('msl') is not None else free.append((e, up))
        for fixed, free in loose.values():
            for e, up in free if fixed else ():
                e.pop('agl', None); e['msl'] = float(np.median(fixed)) + up; count += 1
        zero = s['zero_msl']['value']; was = drawn_zero(s, ms, entries); zero = was if zero is None else zero
        if zero is None:
            continue
        if was is not None and abs(zero - was) > 1.0:
            far.append((zero - was, s))
        for m in s['members']:
            for name, n in ms[m['n']].rows if m['up'] is not None else ():
                e = entries[name][n]
                if e.get('msl') is None:                                            # what belongs to a structure stands with it, not on the terrain
                    e.pop('agl', None); e['msl'] = -math.inf
                if e.get('msl') is not None and abs(e['msl'] - zero - m['up']) > 0.005:
                    e['msl'] = zero + m['up']; count += 1
    for d, s in sorted(far, key=lambda f: -abs(f[0]))[:15]:
        log(f"MSFS structures: {(s['members'][0]['src'] or {}).get('model')} and what goes with it: moved {d:+.2f} m to the author's ground ({s['zero_msl'].get('evidence', {}).get('rule', 'stated')})", 'info')
    log(f'MSFS structures: {count} objects at another height than before, {len(far)} structures by more than 1 m', 'info')
    return count


def ceilings(structures, ms, entries, fc, taken=None):
    """[(outline [lon, lat], heights, the lowest height near each corner, structure's number)] of the road and ramp surfaces the structures draw off
    the author's ground, as they stand in the DSFs: ground filled in between has to stay under them. Only what is seen from above, and only
    where the author's ground nearby is high enough to bury it. taken: more ground, in local metres, where there is no filling"""
    import shapely
    import msfs_patch as P
    import terrain_models as M
    stack, origin = P.shapes(fc); fwd, back = P.metres(origin); z_at = P._on_shapes(stack); author = shapely.union_all([s.area for s in stack])
    taken = author if taken is None else shapely.union_all([author, taken]); shapely.prepare(taken)
    x0, y0, x1, y1 = author.bounds; size = 10.0; reach = int(ROOF_REACH_M / size); x0, y0 = x0 - 2 * ROOF_REACH_M, y0 - 2 * ROOF_REACH_M
    nx, ny = int((x1 - x0 + 2 * ROOF_REACH_M) / size) + 1, int((y1 - y0 + 2 * ROOF_REACH_M) / size) + 1
    i, j = np.meshgrid(np.arange(nx), np.arange(ny)); high = z_at(np.column_stack([x0 + (i.ravel() + 0.5) * size, y0 + (j.ravel() + 0.5) * size])).reshape(ny, nx)
    from scipy.ndimage import maximum_filter
    high = maximum_filter(np.where(np.isnan(high), -np.inf, high), size=2 * reach + 1, mode='constant', cval=-np.inf)
    parts = []                                                               # (level faces MSL, structure) of every model
    for number, s in enumerate(structures):
        z = drawn_zero(s, ms, entries)
        for m in s['members']:
            T = ms[m['n']].T
            if z is None or m['up'] is None or not len(T):
                continue
            T = T + [0, 0, z + m['up'] - m['src']['height'] - m['src']['lift']]; n = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]); a = np.linalg.norm(n, axis=1)
            T = T[(np.abs(n[:, 2]) > M.LEVEL * a) & (a > 0.1) & (np.ptp(T[:, :, :2], axis=1).max(1) < M.LONG_M)]
            if len(T):
                parts.append((T, number, ms[m['n']].size))
    if not parts:
        return []
    every = np.concatenate([p[0] for p in parts]); lo, hi = every[:, :, :2].min(1), every[:, :, :2].max(1); out = []; done = []
    for T, number, wide in parts:
        if wide < BIG_M:
            continue
        c = T.mean(1); a, b = ((c[:, k] - o) // size for k, o in ((0, x0), (1, y0))); ok = (a >= 0) & (a < nx) & (b >= 0) & (b < ny)
        T, c, a, b = T[ok], c[ok], a[ok].astype(int), b[ok].astype(int); T = T[(c[:, 2] < high[b, a] + ROOF_M)]
        if len(T):
            T = T[~shapely.contains(taken, shapely.polygons(T[:, :, :2]))]
        if not len(T) or _flat_area(T) < ROAD_M2:
            continue
        u0, v0 = np.floor(T[:, :, 0].min()), np.floor(T[:, :, 1].min()); mx, my = (int((T[:, :, k].max() - o) / M.CELL_M) + 1 for k, o in ((0, u0), (1, v0)))
        if mx * my > 6e7:
            continue
        near = every[(hi >= [u0, v0]).all(1) & (lo <= [u0 + mx * M.CELL_M, v0 + my * M.CELL_M]).all(1)]
        Z = M._raster(T, u0, v0, mx, my); top = M._raster(near, u0, v0, mx, my); Z = np.where(top > Z + SAME_M, np.nan, Z)
        jj, ii = np.nonzero(~np.isnan(Z)); q = np.column_stack([u0 + (ii + 0.5) * M.CELL_M, v0 + (jj + 0.5) * M.CELL_M]); k = shapely.contains_xy(taken, *q.T); Z[jj[k], ii[k]] = np.nan
        for cells in M._terraces(Z):
            if len(cells) * M.CELL_M ** 2 < ROAD_M2:
                continue
            z = Z[cells[:, 0], cells[:, 1]]; pieces = M._parts(cells, z); boxes = []
            for e in pieces:
                x, y = u0 + e[:, 1] * M.CELL_M, v0 + e[:, 0] * M.CELL_M; boxes.append(shapely.union_all(shapely.box(x, y, x + M.CELL_M, y + M.CELL_M)))
            boxes = shapely.coverage_simplify(np.array(boxes, dtype=object), 1.5 * M.CELL_M); w = np.column_stack([u0 + (cells[:, 1] + 0.5) * M.CELL_M, v0 + (cells[:, 0] + 0.5) * M.CELL_M])
            tree = shapely.STRtree(shapely.points(w))
            for g in boxes:
                for p in (h for r in P._polygons(g, ROAD_M2) for h in P._no_holes(r)):
                    r = np.array(shapely.segmentize(p, 10.0).exterior.coords); at = [tree.query(shapely.Point(e), predicate='dwithin', distance=2.0) for e in r]
                    tops = [float(z[e].max()) if len(e) else float(z[tree.query_nearest(shapely.Point(x))[0]]) for e, x in zip(at, r)]
                    out.append((back(r), tops, [float(z[e].min()) if len(e) else t for e, t in zip(at, tops)], number))
    return out


def add_ceilings(doc, built, entries, fc, log=print):
    """Puts ceilings() into msfs_terrain.geojson's document as decks with source 'derived'; of: the structure in msfs_structures.json, zero: the
    height of its zero as the DSFs now draw it. When the structure moves, they move with it"""
    structures, _, ms = built; found = ceilings(structures, ms, entries, fc); main = collections.Counter(f['properties']['structure'] for f in doc['features']).most_common(1)
    zero = {n: round(drawn_zero(structures[n], ms, entries), 3) for n in {f[3] for f in found}}
    for ring, top, under, n in found if main else ():
        doc['features'].append({'type': 'Feature', 'geometry': {'type': 'Polygon', 'coordinates': [[[round(float(x), 9), round(float(y), 9), round(t, 3)] for (x, y), t in zip(ring, top)]]},
                                'properties': {'kind': 'deck', 'structure': main[0][0], 'source': 'derived', 'under': [round(u, 3) for u in under], 'of': structures[n]['id'], 'zero': zero[n]}})
    log(f"MSFS terrain 2: {len(found)} surfaces of roads and ramps that filled ground has to stay under", 'info')


def _flat_area(T):
    d, e = T[:, 1, :2] - T[:, 0, :2], T[:, 2, :2] - T[:, 0, :2]
    return float(np.abs(d[:, 0] * e[:, 1] - d[:, 1] * e[:, 0]).sum() / 2)


def dump_rows(text):
    """[(object, lon, lat, heading, kind, value)] of DSFTool's text of a DSF, as it prints them; value None for OBJECT"""
    defs, out = [], []
    for line in text:
        w = line.split(None, 1)
        if len(w) == 2 and w[0] == 'OBJECT_DEF':
            defs.append(w[1].strip())
        elif w and w[0] in ('OBJECT', 'OBJECT_AGL', 'OBJECT_MSL'):
            f = w[1].split(); high = w[0] != 'OBJECT'
            out.append((defs[int(f[0])], f[1], f[2], f[4 if high else 3], w[0], f[3] if high else None))
    return out


def number_rows(entries, refs, texts):
    """{DSF: [the converter's own number of each row of the finished DSF]}: by object, kind and place. refs: {DSF: [each object's path]}"""
    from scipy.spatial import cKDTree
    out = {}
    for name, text in texts.items():
        by = collections.defaultdict(list)
        for n, (e, ref) in enumerate(zip(entries[name], refs[name])):
            z = e.get('msl'); kind = 'OBJECT_MSL' if z is not None else 'OBJECT_AGL' if abs(e.get('agl') or 0.0) >= 0.01 else 'OBJECT'
            by[ref, kind].append((n, (e['lon'], e['lat'], e['hdg'] % 360, z if z is not None else e.get('agl') or 0.0)))
        k = 111132.0 * math.cos(math.radians(int(Path(name).stem[:3]))), 111132.0
        point = lambda x, y, h, z: (x * k[0], y * k[1], z, 0.05 * math.cos(math.radians(h)), 0.05 * math.sin(math.radians(h)))
        trees = {key: (cKDTree([point(*p) for _, p in v]), [n for n, _ in v]) for key, v in by.items()}; mine = []; used = collections.Counter()
        for obj, x, y, h, kind, z in dump_rows(text):
            tree, ns = trees.get((obj, kind), (None, None)); d, i = tree.query(point(float(x), float(y), float(h), float(z or 0.0)), k=min(8, len(ns))) if tree else (math.inf, 0)
            d, i = np.atleast_1d(d), np.atleast_1d(i)
            if d[0] > 1.5:                                                         # in a pool as wide as its tile two places are 1.5 m apart (KDFW's fence)
                raise ValueError(f'{name}: row {len(mine)} ({obj} at {y}, {x}) is none of the converter\'s objects')
            i = min((int(b) for a, b in zip(d, i) if a <= d[0] + 1e-3), key=lambda b: used[ns[b]]); used[ns[i]] += 1; mine.append(ns[i])
        out[name] = mine
    return out


def document(structures, of, ms, entries, refs, texts, pack, fc, terrain_doc, converter=''):
    """msfs_structures.json for the finished DSFs in the folder `pack`; texts: {DSF: the lines of DSFTool's text of it}"""
    import msfs_patch as P
    number = number_rows(entries, refs, texts); rows = collections.defaultdict(collections.Counter); objects = {}
    for name, text in texts.items():
        dump = dump_rows(text); objects[name] = {'sha256': hashlib.sha256((Path(pack) / name).read_bytes()).hexdigest(), 'rows': len(dump)}
        for r, n in zip(dump, number[name]):
            rows[of.get((name, n), ('follow', name, n))][Path(name).stem, *r] += 1
    # one row drawn twice, of two placements: one entry, with the first
    seen = {}
    for key in list(rows):
        for r in list(rows[key]):
            if seen.setdefault(r, key) != key:
                rows[seen[r]][r] += rows[key].pop(r)

    def written(key):
        return [{'tile': t, 'object': o, 'at': [float(x), float(y)], 'hdg': float(h), 'kind': k, 'value': None if v is None else float(v), 'count': c} for (t, o, x, y, h, k, v), c in rows.get(key, {}).items()]
    out, source_n, spread = [], collections.Counter(), 0
    for number_, s in enumerate(structures):
        members = []
        for k, m in enumerate(s['members']):
            src = m['src']; w = written((number_, k)); source_n[m['source']] += 1
            members.append({'id': m['id'], 'model': src and src['model'], 'at': [round(src['at'][1], 9), round(src['at'][0], 9)] if src else None, 'hdg': src and round(src['hdg'], 3),
                            'ground_at': [round(src['ground_at'][1], 9), round(src['ground_at'][0], 9)] if src else None, 'stated': {src['kind']: round(src['height'], 3)} if src else None,
                            'up': {'value': None if m['up'] is None else round(m['up'], 3), 'source': m['source'], **({'evidence': m['evidence']} if m['evidence'] else {})},
                            'path': m['path'], 'has_row': bool(w), 'rows': w})
        spread += (s['spread_m'] or 0.0) > s['tolerance_m']
        out.append({**{k: v for k, v in s.items() if k != 'members'}, 'tiles': sorted({r['tile'] for m in members for r in m['rows']}), 'members': members})
    follow = [{'model': (entries[key[1]][key[2]].get('_src') or {}).get('model'), 'rows': written(key)} for key in rows if key[0] == 'follow' and rows[key]]
    # how far the feet are from the author's ground, for people to check: most of a structure's feet, and those that miss it altogether
    miss = [(max([abs(c['foot_over_ground']) for c in s['contacts'] if c['foot_over_ground'] is not None], default=0.0), s['off_feet'], s) for s in out]
    worst = [{'id': s['id'], 'model': s['members'][0]['model'], 'off_feet': o, 'most_foot_over_ground': m, 'buried_up_to_m': s['zero_msl'].get('evidence', {}).get('buried_up_to_m')}
             for m, o, s in sorted(miss, key=lambda e: (-e[1], -e[0]))[:10]]
    n = sum(source_n.values()); told = Path(pack) / 'msfs_terrain.geojson'
    return {'schema': SCHEMA, 'converter': converter, 'terrain_read': False, 'terrain_sha256': hashlib.sha256(told.read_bytes()).hexdigest() if told.is_file() else None,
            'precision': {'at_deg': 1e-9, 'hdg_deg': 1e-6, 'value_m': 1e-6, 'note': 'at, hdg and value are the numbers DSFTool prints for the finished DSF'},
            'fallback': {'provisional': True, 'note': 'the heights in the DSFs are for use without XPTerrainBuilder, never the author\'s word: `source` and `zero_msl` say what he states'},
            'objects': objects, 'structures': out, 'follow': follow,
            'counts': {'structures': len(out), 'members': n, 'up': dict(source_n), 'unknown_share': round(source_n['unknown'] / max(n, 1), 4), 'spread_over_tolerance': spread, 'worst': worst, 'follow': len(follow)},
            'blends_info': [{'shape': s.feature, 'blend_m': f} for s in P.shapes(fc)[0] for f in [fc['features'][s.feature]['properties'].get('falloff_m')] if f]}


def check(doc, texts, features):
    """What is wrong with a file, as sentences; [] when nothing is. texts: {DSF: DSFTool's text of it}; features: how many msfs_terrain.geojson has"""
    bad = []; want, have = collections.Counter(), collections.Counter(); where = collections.defaultdict(set)
    if doc.get('schema') != SCHEMA:
        return [f"the schema is {doc.get('schema')!r}, not {SCHEMA!r}"]
    if set(texts) != set(doc['objects']):
        bad.append('the DSFs are not those the file names')
    key = lambda t, o, x, y, h, k, v: (t, o, float(x), float(y), float(h), k, None if v is None else float(v))
    for name, text in texts.items():
        dump = dump_rows(text); want.update(key(Path(name).stem, *r) for r in dump)
        if len(dump) != doc['objects'].get(name, {}).get('rows'):
            bad.append(f"{name}: {len(dump)} rows, the file says {doc['objects'].get(name, {}).get('rows')}")
    for owner, rows in [((s['id'], m['id']), m['rows']) for s in doc['structures'] for m in s['members']] + [(('follow', n), f['rows']) for n, f in enumerate(doc['follow'])]:
        for r in rows:
            k = key(r['tile'], r['object'], *r['at'], r['hdg'], r['kind'], r['value']); have[k] += r['count']; where[k].add(owner)
    bad += [f'{k[1]} at {k[3]}, {k[2]} ({k[0]}) is in no structure and not in follow' for k in want if not have[k]]
    bad += [f'{k[1]} at {k[3]}, {k[2]} ({k[0]}) is listed {have[k]} times, the DSF has {want[k]}' for k in have if have[k] and have[k] != want[k] and k in want]
    bad += [f'{k[1]} at {k[3]}, {k[2]} ({k[0]}) is not in the DSF' for k in have if k not in want]
    bad += [f'{k[1]} at {k[3]}, {k[2]} ({k[0]}) is in {len(w)} places of the file' for k, w in where.items() if len(w) > 1]
    for s in doc['structures']:
        ids = {m['id'] for m in s['members']}
        if s['zero_msl']['value'] is None and not any(c.get('decides') for c in s['contacts']) and any(m['stated'] and 'agl' in m['stated'] and m['up']['value'] is not None for m in s['members']):
            bad.append(f"{s['id']}: neither a height nor a contact that decides it")
        for m in s['members']:
            if (m['up']['value'] is None) != (m['up']['source'] == 'unknown'):
                bad.append(f"{m['id']}: a height without a source, or the other way round")
            if m['has_row'] != bool(m['rows']):
                bad.append(f"{m['id']}: has_row is wrong")
        for c in s['contacts']:
            if not isinstance(c.get('decides'), bool):
                bad.append(f"{s['id']}: a contact of {c['member']} does not say whether it decides")
            if c['member'] not in ids or not math.isfinite(c['up']) or c['shape'] is not None and not 0 <= c['shape'] < features:
                bad.append(f"{s['id']}: a contact of {c['member']} with shape {c['shape']}")
    return bad


def write(built, entries, refs, fc, pack, converter='', log=print):
    """msfs_structures.json beside the finished DSFs and msfs_terrain.geojson. built: build()'s answer. Returns what check() finds"""
    import tempfile
    import gateway_fences
    tool, texts = gateway_fences.dsftool(), {}
    if tool is None:
        raise OSError('DSFTool is missing')
    with tempfile.TemporaryDirectory() as d:
        for name in entries:
            f = Path(d) / 'a.txt'
            if not gateway_fences._to_text(tool, Path(pack) / name, f):
                raise OSError(f'DSFTool cannot read {name}')
            texts[name] = f.read_text(errors='replace').splitlines()
    terrain = json.loads((Path(pack) / 'msfs_terrain.geojson').read_text()); doc = document(*built, entries, refs, texts, pack, fc, terrain, converter); bad = check(doc, texts, len(terrain['features']))
    (Path(pack) / 'msfs_structures.json').write_text(json.dumps(doc))
    for b in bad[:10]:
        log(f'msfs_structures.json: {b}', 'warning')
    log(f"msfs_structures.json: {doc['counts']}, {len(bad)} problem(s)", 'info' if not bad else 'warning')
    return bad
