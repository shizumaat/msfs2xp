"""Did connected objects keep the heights over one another that the author gave them? The untouched pack stands on one ground, so there the step between
two models is that of their stated heights. Every pair of large models that touch or overlap in plan and no longer keep that step is listed, with what
the converter gives as its reason (Noah 2026-12-21: "the objects have to stay connected all at the authors intended relative height").

    python pair_check.py <finished scenery pack> [least change in m] [--tile <terrain DSF>] [--xplane <X-Plane folder>]

What the pack writes over the ground is held to X-Plane's default terrain at its origin, or to the tile given (one XPTerrainBuilder built).
changes(models) does the work on [Model], from a finished pack (of_pack), from its DSF rows alone where it has no msfs_structures.json (of_rows) or from
structures.build()'s answer (of_built)."""
import collections
import csv
import json
import re
import sys
from pathlib import Path

import numpy as np

import structures as S

LEAST_M = 0.3              # a change of the step between two models that counts
TOUCH_M = 0.3              # surfaces this near in plan touch
SAMPLE_M = 2.0             # along the edges of a model's triangles
CELL_M = 1.0               # squares in which level faces are held against each other
LEVEL, FACE_M2 = 0.99, 1.0
PASSED_M2 = 20.0           # a floor that passes one of the other model by so much area is a new overlap
MANY = 4000                # points of one model held against another

# how well a rule tells a model's ground: 0 the author says it, or two ends are one outline; 1 read off his shaped ground or the surface it lies on; 2 less
AUTHOR, READ, WEAK = 0, 1, 2
RULES = {'same_end': AUTHOR, 'runs_on': AUTHOR, 'stands_on': READ, 'floor_on_ground': READ, 'meets': READ, 'carries': READ, 'gates': READ, 'whole_stands_on': READ, 'rests_on': READ}
PROOF = {AUTHOR: 'the author or an end joint', READ: "read off the author's ground or a surface", WEAK: 'NO PROOF'}


class Model:
    """One placement. ground: the height of the ground its stated height counts from, as the pack now stands. T: its triangles, heights over that ground.
    way: [(how good, words, member)] the joints its ground hangs on, each leading to another member of its structure; zero: what the last of them hangs on"""
    __slots__ = ('id', 'structure', 'name', 'at', 'ground', 'stated', 'T', 'way', 'zero')

    def __init__(self, id, structure, name, at, ground, stated, T, way=(), zero=(WEAK, 'unknown')):
        self.id, self.structure, self.name, self.at, self.ground, self.stated, self.T, self.way, self.zero = id, structure, name, at, ground, stated, T, list(way), zero


def _short(name):
    return re.sub(r'_[0-9a-f]{32}', '', str(name))


def _ways(members, zero):
    """{member: ([(how good, words, the member it leads to)], how good and in words what its end hangs on)}. members: {id: (evidence, author's ground at its
    origin fits its height, given with the others by the author)}; zero: (source, evidence) of the structure"""
    words = lambda e: ' '.join(f'{k} {e[k]}' for k in ('rule', 'n', 'of', 'with') if e.get(k) is not None)
    src, ev = zero; rule = (ev or {}).get('rule')
    end = (AUTHOR, "the author's height") if src == 'author' else (RULES.get(rule, WEAK), f'structure: {words(ev)}') if ev else (WEAK, 'structure of unknown height')
    out = {}
    for m in members:
        way, at, seen = [], m, set()
        while True:
            e, shaped = members[at]; seen.add(at)
            if shaped:
                out[m] = way, (AUTHOR, "the author's ground at its origin"); break
            if not e:
                out[m] = way, end; break
            how = RULES.get(e.get('rule'), WEAK); to = e.get('with')
            if to not in members or to in seen:                               # stands by itself; or in a ring of two, whose height the structure gives
                out[m] = (way, end) if to in seen else (way, (how, words(e))); break
            way.append((how, words(e), to)); at = to
    return out


def _proof(a, b):
    """(how good the step between two models is known, in words): what both hang on in common does not matter"""
    pa, pb = [a.id, *(w[2] for w in a.way)], [b.id, *(w[2] for w in b.way)]; common = next((x for x in pa if x in pb), None) if a.structure == b.structure else None
    if common is not None:
        parts = [(a, w) for w in a.way[:pa.index(common)]] + [(b, w) for w in b.way[:pb.index(common)]]
    else:
        parts = [(a, w) for w in [*a.way, a.zero]] + [(b, w) for w in [*b.way, b.zero]]
    if not parts:
        return AUTHOR, 'the author'
    how = max(w[0] for _, w in parts)
    return how, '; '.join(dict.fromkeys(f'{_short(m.name)}: {w[1]}' for m, w in parts if w[0] == how))


def _samples(T):
    """Points along the edges of triangles, once each"""
    e = np.concatenate([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]]); n = np.clip(np.ceil(np.linalg.norm(e[:, 1] - e[:, 0], axis=1) / SAMPLE_M).astype(int), 1, 200)
    k = np.repeat(np.arange(len(e)), n); t = (np.arange(n.sum()) - np.repeat(np.cumsum(n) - n, n)) / n[k]
    p = np.concatenate([T.reshape(-1, 3), e[k, 0] + (e[k, 1] - e[k, 0]) * t[:, None]]); return np.unique(p.round(2), axis=0)


def _touch(A, B):
    """(how many points of one lie within TOUCH_M of the other in plan, where they lie in the middle)"""
    import shapely
    out = []
    for P, Q in ((A, B), (B, A)):
        box = lambda T: (T[..., :2].min((0, 1)) - TOUCH_M, T[..., :2].max((0, 1)) + TOUCH_M)
        lo, hi = box(Q); p = _samples(P[((P[..., :2].min(1) <= hi) & (P[..., :2].max(1) >= lo)).all(1)]) if len(P) else P.reshape(-1, 3)
        p = p[((p[:, :2] >= lo) & (p[:, :2] <= hi)).all(1)]; p = p[::max(1, len(p) // MANY)]
        if not len(p):
            continue
        lo, hi = p[:, :2].min(0) - TOUCH_M, p[:, :2].max(0) + TOUCH_M; q = Q[((Q[..., :2].min(1) <= hi) & (Q[..., :2].max(1) >= lo)).all(1)]
        if len(q):
            ring = shapely.polygons(q[..., :2]); hit = np.unique(shapely.STRtree(ring).query(shapely.points(p[:, :2]), predicate='dwithin', distance=TOUCH_M)[0]); out.append(p[hit])
    p = np.concatenate(out) if out else np.zeros((0, 3)); return len(p), (np.median(p[:, :2], axis=0) if len(p) else None)


def _floors(T):
    """(square, height) of the level faces of a model, each pair once"""
    n = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]); a = np.linalg.norm(n, axis=1); T = T[(np.abs(n[:, 2]) > LEVEL * a) & (a > 2 * FACE_M2)]; out = []
    for t in T:
        lo, hi = np.floor(t[:, :2].min(0) / CELL_M), np.floor(t[:, :2].max(0) / CELL_M)
        if (hi - lo).max() > 400:
            continue                                                                  # a sheet under half the airport is no floor
        x, y = (g.ravel() for g in np.meshgrid(np.arange(lo[0], hi[0] + 1), np.arange(lo[1], hi[1] + 1))); q = (np.column_stack([x, y]) + 0.5) * CELL_M
        side = [(t[(k + 1) % 3, 0] - t[k, 0]) * (q[:, 1] - t[k, 1]) - (t[(k + 1) % 3, 1] - t[k, 1]) * (q[:, 0] - t[k, 0]) for k in range(3)]
        on = np.logical_or(np.min(side, axis=0) >= 0, np.max(side, axis=0) <= 0)
        out.append(np.column_stack([x[on], y[on], np.full(on.sum(), t[:, 2].mean())]))
    return np.unique(np.concatenate(out).round(1), axis=0) if out else np.zeros((0, 3))


def _passed(fa, fb, step):
    """m2 where a floor of the first model, raised by `step` over the second, now lies on the other side of one of its floors: they were apart, and one
    went through the other"""
    if not len(fa) or not len(fb):
        return 0.0
    key = lambda f: f[:, 0].astype(np.int64) * 10 ** 7 + f[:, 1].astype(np.int64); ka, kb = key(fa), key(fb); o = np.argsort(kb, kind='stable'); kb, zb = kb[o], fb[o, 2]
    lo, hi = np.searchsorted(kb, ka, 'left'), np.searchsorted(kb, ka, 'right'); n = hi - lo; i = np.repeat(np.arange(len(ka)), n)
    j = np.arange(n.sum()) - np.repeat(np.cumsum(n) - n, n) + np.repeat(lo, n); before = fa[i, 2] - zb[j]; now = before + step
    through = (np.abs(before) > S.SAME_M) & (np.abs(now) > S.SAME_M) & (before * now < 0); return len(np.unique(ka[i[through]])) * CELL_M ** 2


def changes(models, least=LEAST_M):
    """[{a, b, at (plan), stated, final, change, proof, why, touch, passed_m2}], the largest change first. stated: a's height 0 over b's as the author states
    them, over one ground; final: as the pack stands"""
    ms = [m for m in models if m.ground is not None and len(m.T)]; box = np.array([[*m.T[..., :2].min((0, 1)), *m.T[..., :2].max((0, 1))] for m in ms]).reshape(-1, 4); out = []; floors = {}
    for i, a in enumerate(ms):
        near = np.nonzero((box[i + 1:, :2] <= box[i, 2:] + TOUCH_M).all(1) & (box[i + 1:, 2:] >= box[i, :2] - TOUCH_M).all(1))[0] + i + 1
        for j in near:
            b = ms[j]; d = a.ground - b.ground
            if abs(d) <= least:
                continue
            n, at = _touch(a.T, b.T)
            if not n:
                continue
            for k, m in ((i, a), (j, b)):
                if k not in floors:
                    floors[k] = _floors(m.T)
            how, why = _proof(a, b)
            out.append({'a': a, 'b': b, 'at': at, 'stated': a.stated - b.stated, 'final': a.stated - b.stated + d, 'change': d, 'proof': how, 'why': why, 'touch': n,
                        'passed_m2': _passed(floors[i], floors[j], d)})
    return sorted(out, key=lambda r: (-r['proof'], -abs(r['change'])))


def _large(T):
    return len(T) and np.ptp(T[..., :2].reshape(-1, 2), axis=0).max() >= S.BIG_M


def of_built(built, entries):
    """([Model], how many large ones the author gives in MSL, or without a height) of structures.build()'s answer"""
    sts, _, ms = built; out, left = [], collections.Counter()
    for s in sts:
        z = s['zero_msl']['value']; z = S.drawn_zero(s, ms, entries) if z is None else z; by = {m['id']: m for m in s['members']}
        ground = {k: None if z is None or m['up'] is None or m['src'] is None else z + m['up'] - m['src']['height'] - m['src']['lift'] for k, m in by.items()}
        ways = _ways({k: (m['evidence'], ms[m['n']].shaped is not None and ground[k] is not None and abs(ground[k] - ms[m['n']].shaped) <= S.AGREE_M / 2) for k, m in by.items()},
                     (s['zero_msl']['source'], s['zero_msl'].get('evidence')))
        for k, m in by.items():
            t = ms[m['n']]
            if not _large(t.T) or t.far:
                continue
            if m['src']['kind'] != 'agl' or ground[k] is None:
                left['given in MSL' if m['src']['kind'] != 'agl' else 'of unknown height'] += 1; continue
            out.append(Model(k, s['id'], m['src']['model'], m['src']['at'], ground[k], m['src']['height'] + m['src']['lift'], t.T, *ways[k]))
    return out, left


def _obj(path):
    """Solid triangles of an OBJ8 as they stand at rest: neither what is draped on the ground nor what an animation moves"""
    v, idx, runs, draped, moved = [], [], [], False, 0
    for l in Path(path).read_text(errors='replace').splitlines():
        if l.startswith('VT '):
            v.append(l[3:].split(None, 3)[:3])
        elif l.startswith('IDX'):
            idx += l.split()[1:]
        elif l.startswith('TRIS'):
            if not draped and not moved:
                runs.append(tuple(map(int, l.split()[1:3])))
        elif l.startswith('ATTR_draped'):
            draped = True
        elif l.startswith('ATTR_no_draped'):
            draped = False
        elif l.startswith('ANIM_begin'):
            moved += 1
        elif l.startswith('ANIM_end'):
            moved -= 1
    if not runs or not v:
        return np.zeros((0, 3)), np.zeros((0, 3), int)
    i = np.array(idx, int); return np.array(v, float), np.concatenate([i[a:a + n // 3 * 3] for a, n in dict.fromkeys(runs)]).reshape(-1, 3)


def of_pack(pack):
    """The same of a finished scenery pack: its msfs_structures.json and its objects"""
    import msfs_patch as P
    pack = Path(pack); doc = json.loads((pack / 'msfs_structures.json').read_text()); meshes, out, left, fwd, back = {}, [], collections.Counter(), None, None
    for s in doc['structures']:
        shaped = {o['member']: o['ground_msl'] for o in s['origins_on_shapes']}; by = {m['id']: m for m in s['members']}
        drawn = lambda m: [r['value'] for r in m['rows'] if r['kind'] == 'OBJECT_MSL']
        z = s['zero_msl']['value']
        if z is None:                                                                  # where the DSFs put it now, by its largest member
            z = next((float(np.median(drawn(m))) - m['up']['value'] for m in s['members'] if m['up']['value'] is not None and drawn(m) and (m['up'].get('evidence') or {}).get('rule') != 'at_model'), None)
        agl = {k: (m['stated'] or {}).get('agl') for k, m in by.items()}
        ground = {k: None if z is None or m['up']['value'] is None or agl[k] is None else z + m['up']['value'] - agl[k] for k, m in by.items()}
        ways = _ways({k: (m['up'].get('evidence'), k in shaped and ground[k] is not None and abs(ground[k] - shaped[k]) <= S.AGREE_M / 2) for k, m in by.items()},
                     (s['zero_msl']['source'], s['zero_msl'].get('evidence')))
        for k, m in by.items():
            if not m['rows'] or m['model'] is None or '_FAR_' in m['model']:
                continue
            T = []
            for r in m['rows']:
                f = r['object']
                if f not in meshes:
                    meshes[f] = _obj(pack / f) if (pack / f).is_file() else (np.zeros((0, 3)), np.zeros((0, 3), int))
                v, t = meshes[f]
                if len(t) and '_FAR_' not in f:
                    lon, lat = r['at']; (fwd, back) = (fwd, back) if fwd else P.metres((lat, lon))
                    w = P._world(lat, lon, r['hdg'], v, fwd); up = r['value'] - z if r['kind'] == 'OBJECT_MSL' and z is not None else (m['up']['value'] or 0.0)
                    T.append((w + [0, 0, up - (m['up']['value'] or 0.0) + (agl[k] or 0.0)])[t])
            T = np.concatenate(T) if T else np.zeros((0, 3, 3))
            T = S._seen(T, agl[k] or 0.0) if _large(T) else T
            if not _large(T):
                continue
            if agl[k] is None or ground[k] is None:
                left['given in MSL' if agl[k] is None else 'of unknown height'] += 1; continue
            out.append(Model(k, s['id'], m['model'], m['at'][::-1], ground[k], agl[k], T, *ways[k]))
    return out, left, back


def _dsf_rows(pack):
    """[(object's file, latitude, longitude, heading, command, height or None)] of all DSFs of a pack, as DSFTool reads them"""
    import tempfile

    import gateway_fences
    out = []
    with tempfile.TemporaryDirectory() as d:
        for dsf in sorted((Path(pack) / 'Earth nav data').glob('*/*.dsf')):
            text = Path(d) / (dsf.stem + '.txt'); defs = []
            if not gateway_fences._to_text(gateway_fences.dsftool(), dsf, text):
                raise RuntimeError(f'DSFTool cannot read {dsf}')
            for line in text.read_text(errors='replace').splitlines():
                w = line.split(None, 1)
                if len(w) == 2 and w[0] == 'OBJECT_DEF':
                    defs.append(w[1].strip())
                elif len(w) == 2 and w[0] in ('OBJECT', 'OBJECT_AGL', 'OBJECT_MSL'):
                    v = w[1].split(); k = int(v[0]); up = float(v[3]) if w[0] != 'OBJECT' else None
                    out.append((defs[k], float(v[2]), float(v[1]), float(v[3 if up is None else 4]), w[0], up))
    return out


FAR_M = 2.0                # a row this near a placement of the table is a part of it


def of_rows(pack, terrain_at):
    """The same of a pack that only ports the author's heights, without msfs_structures.json: a model's ground is its DSF rows' height less the height its table
    (msfs2xp_placements.csv) gives them over the ground. Rows written over the ground stand on terrain_at(lat, lon)"""
    import msfs_patch as P
    pack = Path(pack); by, meshes, out, left, fwd, back = collections.defaultdict(list), {}, [], collections.Counter(), None, None
    for row in _dsf_rows(pack):
        by[Path(row[0]).stem].append(row)
    with open(pack / 'msfs2xp_placements.csv', encoding='utf-8', newline='') as f:
        table = list(csv.DictReader(f))
    for n, c in enumerate(table):
        la, lo = float(c['lat']), float(c['lon']); T, grounds = [], []; k = _metres(la); stated = float(c['height_above_ground_m']) + float(c['recenter_lift_m'] or 0)
        for part in (c.get('final_parts') or '').split():
            stem = part.partition('@')[0]; q = by.get(stem)
            if not q or '_FAR_' in stem:
                continue
            row = min(q, key=lambda r: np.hypot((r[2] - lo) * k[0], (r[1] - la) * k[1]))
            if np.hypot((row[2] - lo) * k[0], (row[1] - la) * k[1]) > FAR_M:
                continue
            if row[0] not in meshes:
                v, t = _obj(pack / row[0]) if (pack / row[0]).is_file() else (np.zeros((0, 3)), np.zeros((0, 3), int)); meshes[row[0]] = v, t
            v, t = meshes[row[0]]; kind = row[4]
            base = row[5] - stated if kind == 'OBJECT_MSL' else terrain_at(row[1], row[2])
            if base is None or not len(t):
                continue
            base += 0.0 if kind == 'OBJECT_MSL' else (row[5] or 0.0) - stated; T.append((row, v, t)); grounds.append((base, kind))
        if not T:
            continue
        lo_, hi = np.min([v[np.unique(t)][:, [0, 2]].min(0) for _, v, t in T], 0), np.max([v[np.unique(t)][:, [0, 2]].max(0) for _, v, t in T], 0)
        if (hi - lo_).max() < S.BIG_M:
            continue
        if c['msfs_alt_is_agl'] != 'yes':
            left['given in MSL'] += 1; continue
        fwd, back = (fwd, back) if fwd else P.metres((la, lo)); first = grounds[0][0]
        A = np.concatenate([(P._world(r[1], r[2], r[3], v, fwd) + [0, 0, stated])[t] for r, v, t in T]); A = S._seen(A, stated)
        if not _large(A):
            continue
        fixed = sum(g[1] == 'OBJECT_MSL' for g in grounds); how = (AUTHOR, 'at a fixed height') if fixed else (WEAK, "over the terrain at its origin")
        if fixed not in (0, len(grounds)):
            left['partly fixed'] += 1
        out.append(Model(f'p{n}', 'pack', c['model'], (la, lo), first, stated, A, (), how))
    return out, left, back


def _metres(lat):
    return 111412.84 * np.cos(np.radians(lat)), 111132.954 - 559.822 * np.cos(2 * np.radians(lat))


def terrain(xplane=None, tile=None):
    """height(lat, lon) or None, in metres: of the terrain DSF `tile`, else of X-Plane's default terrain. Never of an installed tile by itself"""
    import functools

    import terrain_dem as D
    if tile:
        mesh = D._mesh_for(Path(tile))
        if mesh is None:
            raise ValueError(f'{tile} has no terrain mesh')
        return functools.lru_cache(None)(mesh.elevation)
    return functools.lru_cache(None)(lambda la, lo: D.get_elevation(xplane, la, lo, levelled=False))


def report(found, back, log=print, most=30):
    """The list in words: together what has the same reason, first where floors went through each other"""
    n = collections.Counter(r['proof'] for r in found); log(f"{len(found)} pairs of touching large models do not keep the author's step: " + ', '.join(f'{n[k]} {PROOF[k]}' for k in (WEAK, READ, AUTHOR)))
    groups = collections.defaultdict(list)
    for r in found:
        groups[r['proof'], r['why']].append(r)
    weight = lambda r: (r['passed_m2'], abs(r['change'])); order = sorted(groups.items(), key=lambda t: (-t[0][0], *(-w for w in max(map(weight, t[1])))))
    for (how, why), rs in order[:most]:
        log(f'{PROOF[how]}: {why} ({len(rs)} pairs)'); kinds = collections.defaultdict(list)
        for r in rs:
            kinds[_short(r['a'].name), _short(r['b'].name)].append(r)
        rows = sorted(kinds.items(), key=lambda t: tuple(-w for w in max(map(weight, t[1]))))
        for (x, y), q in rows[:4]:
            r = max(q, key=weight); lon, lat = back(r['at'][None])[0]
            log(f"    {x} over {y}: stated {r['stated']:+.2f}, now {r['final']:+.2f} ({r['change']:+.2f}) at {lat:.6f},{lon:.6f}" + (f' and {len(q) - 1} more' if len(q) > 1 else '')
                + (f"; floors went through each other on {r['passed_m2']:.0f} m2" if r['passed_m2'] >= PASSED_M2 else ''))
        if len(rows) > 4:
            log(f'    ... and {len(rows) - 4} more kinds')
    if len(order) > most:
        log(f'... and {len(order) - most} more reasons')


def main(argv):
    import argparse
    import os
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0]); p.add_argument('pack'); p.add_argument('least', nargs='?', type=float, default=LEAST_M)
    p.add_argument('--tile'); p.add_argument('--xplane', default=os.environ.get('MSFS2XP_XPLANE_ROOT') or str(Path.home() / 'X-Plane 12')); a = p.parse_args(argv)
    if (Path(a.pack) / 'msfs_structures.json').is_file():
        models, left, back = of_pack(a.pack)
    else:
        models, left, back = of_rows(a.pack, terrain(a.xplane, a.tile))
    n = sum(m.zero[1] == 'at a fixed height' for m in models); print(f'{len(models)} large models compared' + (f' ({n} at a fixed height)' if n else '') + f'; left out: {dict(left)}')
    found = changes(models, a.least); report(found, back); return any(r['proof'] == WEAK for r in found)


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
