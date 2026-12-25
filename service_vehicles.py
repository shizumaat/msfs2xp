"""Parking for X-Plane's own service vehicles (shizumaat fork, owner 2026-12-19: "living ramps").

A converted airport has its service roads (1206) but no 1400 row, so X-Plane's fuel, food, baggage and crew vehicles have nowhere to
start and none ever comes. spots() gives them places: X-Plane's own for the airport where they are still free, and free ground next to
the package's parked vehicles of the same kind (which stay). Every spot is on pavement (a
street below the apron has none), near a service road, clear of all objects, and off the taxiways."""
import collections
import csv
import math
import re

import numpy as np
import shapely

import finish_pool
import geo_transform
import obj_numbers
import terrain_write

# what the package calls its vehicles -> X-Plane's truck type and how many baggage carts it pulls
KINDS = ((re.compile(r'cater|food', re.I), 'food', 0), (re.compile(r'fuel|tanker|refuel|bowser', re.I), 'fuel_liners', 0),
         (re.compile(r'belt|baggage_?(lift|load)', re.I), 'baggage_loader', 0), (re.compile(r'pushback|push_back|towbar(less|_tug)', re.I), 'pushback', 0),
         (re.compile(r'(^|_)gpu|ground_?power', re.I), 'gpu', 0), (re.compile(r'baggage_?(train|tug|tractor)|(^|_)tugs?(_|\d|$)|cart_?set', re.I), 'baggage_train', 3),
         (re.compile(r'service_?car|follow_?me|crew|ops_?car', re.I), 'crew_car', 0))
SIZE = dict(food=(8.5, 2.6), fuel_liners=(11, 3), fuel_jets=(9, 2.8), fuel_props=(8, 2.6), baggage_loader=(8, 2.4), pushback=(7, 3), gpu=(5, 2.2),
            baggage_train=(16, 2), crew_car=(5, 2), crew_limo=(7, 2.2), crew_ferrari=(5, 2), ground_power_unit=(5, 2.2))
ROAD_M, TAXI_M, STAND_M, CELL = 70.0, 14.0, 9.0, 0.5
PER_STANDS = dict(baggage_loader=4, baggage_train=4, food=8, fuel_liners=8, gpu=6, pushback=6, crew_car=8)      # one per this many stands
LOW_M, HIGH_M = 0.25, 3.5


def read_apt(lines):
    """(nodes, service road edges, taxi edges, stands, trucks) of an apt.dat's lines"""
    nodes, road, taxi, stands, trucks = {}, [], [], [], []
    for l in lines:
        w = l.split()
        if w[:1] == ['1201'] and len(w) > 4: nodes[w[4]] = (float(w[1]), float(w[2]))
        elif w[:1] == ['1206'] and len(w) > 2: road.append((w[1], w[2]))
        elif w[:1] == ['1202'] and len(w) > 2: taxi.append((w[1], w[2]))
        elif w[:1] == ['1300'] and len(w) > 3: stands.append((float(w[1]), float(w[2])))
        elif w[:1] == ['1400'] and len(w) > 4: trucks.append(l)
    return nodes, road, taxi, stands, trucks


def under_aircraft(lines):
    """points along each stand's aircraft: the startup location is at its nose"""
    out = []
    for l in lines:
        w = l.split()
        if w[:1] == ['1300'] and len(w) > 3:
            lat, lon, a = float(w[1]), float(w[2]), math.radians(float(w[3])); ky, kx = geo_transform.metres_per_degree(lat)
            out += [(lat - d * math.cos(a) / ky, lon - d * math.sin(a) / kx) for d in (0, 9, 18)]
    return out


def main_road(road):
    """the edges of the largest connected piece of the service roads"""
    parent = {}
    def find(a):
        while parent.setdefault(a, a) != a:
            parent[a] = parent[parent[a]]; a = parent[a]
        return a
    for a, b in road:
        parent[find(a)] = find(b)
    size = collections.Counter(find(a) for a, _ in road)
    return [e for e in road if find(e[0]) == size.most_common(1)[0][0]] if road else []


def _near(p, A, B):
    """metres from p to the nearest of the segments A-B"""
    if not len(A):
        return 1e9
    d = B - A; t = np.clip(((p - A) * d).sum(1) / np.maximum((d * d).sum(1), 1e-9), 0, 1)
    return float(np.linalg.norm(A + d * t[:, None] - p, axis=1).min())


class Ground:
    """where something stands, in half-metre cells, around the places asked about"""
    def __init__(self, origin):
        self.lat, self.lon = origin; self.ky, self.kx = geo_transform.metres_per_degree(self.lat); self.full = set()       # cells as single numbers: see cell()

    def xy(self, lat, lon):
        return np.array([(lon - self.lon) * self.kx, (lat - self.lat) * self.ky])

    @staticmethod
    def cell(p):
        c = np.floor(p / CELL).astype(np.int64); return c[..., 0] * (1 << 32) + c[..., 1]

    def put(self, segments, at, heading, busy=None):
        """model-frame wall pieces (n, 2, 2: x east, z south at heading 0) of an object"""
        h = math.radians(heading); R = np.array([[math.cos(h), -math.sin(h)], [-math.sin(h), -math.cos(h)]])
        s = segments @ R.T + at
        if busy is not None and len(s):                                # only what is near a place asked about (20 m cells)
            c = np.floor(s.mean(1) / 20).astype(int); long = np.linalg.norm(s[:, 1] - s[:, 0], axis=1) > 20
            u, inv = np.unique(c, axis=0, return_inverse=True); s = s[np.array([tuple(x) in busy for x in u])[inv.reshape(-1)] | long]
        n = int(min(400, np.linalg.norm(s[:, 1] - s[:, 0], axis=1).max() / CELL + 2)) if len(s) else 0
        if n:
            self.full.update(np.unique(np.concatenate([np.unique(self.cell(s[:, 0] + (s[:, 1] - s[:, 0]) * t))
                                                       for t in np.linspace(0, 1, n)])).tolist())

    def free(self, at, heading, size, gap=0.6):
        h = math.radians(heading); f, r = np.array([math.sin(h), math.cos(h)]), np.array([math.cos(h), -math.sin(h)])
        a, b = size[0] / 2 + gap, size[1] / 2 + gap
        return not any(int(self.cell(at + f * x + r * y)) in self.full
                       for x in np.arange(-a, a + .01, CELL) for y in np.arange(-b, b + .01, CELL))


def paved(lines, ground):
    """the airport's pavement in ground's metres, or None where the apt.dat draws none"""
    if not any(l.split()[:1] == ['110'] for l in lines):
        return None
    g = terrain_write.pavement(lines, lambda p: np.stack([(p[:, 0] - ground.lon) * ground.kx, (p[:, 1] - ground.lat) * ground.ky], 1), every=True)[0]
    shapely.prepare(g); return g


def outline(text):
    """(n, 2, 2) edges of what an object has between LOW_M and HIGH_M over the ground"""
    if 'ATTR_draped' in text:
        return np.zeros((0, 2, 2))
    V = obj_numbers.vt(text)[:, :3]; I = obj_numbers.idx(text); I = I[:len(I) // 3 * 3].reshape(-1, 3)
    if not len(V) or not len(I) or I.max() >= len(V):
        return np.zeros((0, 2, 2))
    T = V[I]; T = T[(T[:, :, 1].max(1) > LOW_M) & (T[:, :, 1].min(1) < HIGH_M)]
    E = np.concatenate([T[:, [a, b]][:, :, [0, 2]] for a, b in ((0, 1), (1, 2), (2, 0))]) if len(T) else np.zeros((0, 2, 2))
    return np.unique(E.round(2), axis=0)


def _stands_on(path, places, origin, busy):
    """the cells an object fills at each of its places [(place, heading)]"""
    try:
        s = outline(path.read_text(errors='replace'))
    except OSError:
        return []
    g = Ground(origin)
    for at, hdg in places if len(s) else ():
        g.put(s, at, hdg, busy)
    return np.fromiter(g.full, np.int64, len(g.full))


def spots(lines, placed, ground, stock=()):
    """[1400 rows]. placed: [(model, lat, lon, heading)] of the package; stock: 1400 rows of X-Plane's own airport"""
    nodes, road, taxi, stands, have = read_apt(lines)
    road = main_road([e for e in road if e[0] in nodes and e[1] in nodes])
    if not road or have:
        return []
    seg = lambda E: tuple(np.array([ground.xy(*nodes[e[k]]) for e in E if e[0] in nodes and e[1] in nodes]).reshape(-1, 2) for k in (0, 1))
    R, T = seg(road), seg(taxi); S = np.array([ground.xy(*s) for s in under_aircraft(lines)]).reshape(-1, 2)
    taken, out, pave = [], [], paved(lines, ground)

    def take(at, hdg, kind, cars):
        size = SIZE.get(kind, (8, 3))
        if _near(at, *R) > ROAD_M or _near(at, *T) < TAXI_M or (len(S) and np.linalg.norm(S - at, axis=1).min() < STAND_M):
            return False
        h = math.radians(hdg); f, r = np.array([math.sin(h), math.cos(h)]) * size[0] / 2, np.array([math.cos(h), -math.sin(h)]) * size[1] / 2
        if pave is not None and not pave.covers(shapely.Polygon([at + f + r, at + f - r, at - f - r, at - f + r])):
            return False
        if any(np.linalg.norm(at - q) < (size[0] + z) / 2 + 1 for q, z in taken) or not ground.free(at, hdg, size):
            return False
        taken.append((at, size[0])); lat, lon = ground.lat + at[1] / ground.ky, ground.lon + at[0] / ground.kx
        out.append((kind, f"1400 {lat:.8f} {lon:.8f} {hdg % 360:.1f} {kind} {cars} {kind}_{len(out) + 1}")); return True

    for l in stock:
        w = l.split()
        take(ground.xy(float(w[1]), float(w[2])), float(w[3]), w[4], int(w[5]) if len(w) > 5 and w[5].isdigit() else 0)
    want = {k: max(2, math.ceil(len(stands) / n)) for k, n in PER_STANDS.items()}; by = collections.defaultdict(list)
    for model, lat, lon, hdg in placed:
        k = next(((kind, cars) for rx, kind, cars in KINDS if rx.search(model)), None)
        if k: by[k].append((ground.xy(lat, lon), hdg))
    every = [x for L in by.values() for x in L]                       # a kind the package has none of stands by the others
    # two of each kind first, so the last kinds still find room
    for most, kind, cars in ((m, k, next((c for _, n, c in KINDS if n == k), 0)) for m in (2, 10 ** 6) for k in PER_STANDS):
        L = by.get((kind, cars)) or every
        if not L:
            continue
        have_n = sum(k == kind for k, _ in out); got = [q for q, _ in taken]
        # the next one is always the farthest from those there are, so they spread over the airport
        P = np.array([p for p, _ in L]); d = np.array([min((np.linalg.norm(p - q) for q in got), default=1e6) for p in P]); tried = set()
        while have_n < min(most, want[kind]) and len(tried) < len(L):
            i = int(np.argmax([-1 if j in tried else x for j, x in enumerate(d)])); tried.add(i); at, hdg = L[i]; h = math.radians(hdg)
            side = np.array([math.cos(h), -math.sin(h)]); ahead = np.array([math.sin(h), math.cos(h)]); w, n = SIZE[kind][1] + 2, SIZE[kind][0] + 2
            if any(take(at + q, hdg, kind, cars) for q in (side * w, -side * w, side * 2 * w, -side * 2 * w, ahead * n, -ahead * n)):
                have_n += 1; d = np.minimum(d, np.linalg.norm(P - at, axis=1))
    return [r for _, r in out]


def apply(pack, stock_block=(), log=lambda m, lvl='info': print(m)):
    """Add the rows to the pack's apt.dat; returns how many"""
    apt = pack / 'Earth nav data' / 'apt.dat'; lines = apt.read_text(errors='replace').splitlines()
    nodes, road, _, stands, have = read_apt(lines)
    if have or not road or not stands:
        return 0
    rows = []
    with open(pack / 'msfs2xp_placements.csv', newline='', errors='replace') as f:
        for r in csv.DictReader(f):
            try:
                rows.append((r['model'], float(r['lat']), float(r['lon']), float(r['heading']), (r.get('final_parts') or '').split()))
            except (KeyError, ValueError):
                continue
    stock = [l for l in stock_block if l.startswith('1400 ')]
    g = Ground(stands[0]); near = [g.xy(a, b) for m, a, b, *_ in rows if any(rx.search(m) for rx, *_ in KINDS)]
    near += [g.xy(*map(float, l.split()[1:3])) for l in stock]
    if not near:
        return 0
    busy = {tuple(np.floor(p / 20).astype(int) + (i, j)) for p in near for i in (-1, 0, 1) for j in (-1, 0, 1)}
    places = collections.defaultdict(list)
    for m, lat, lon, hdg, parts in rows:
        for part in parts if '_FAR_' not in m else ():
            places[part.split('@')[0]].append((g.xy(lat, lon), hdg))
    jobs = [(pack / 'objects' / (n + '.obj'), P[k:k + 50], stands[0], busy) for n, P in sorted(places.items()) for k in range(0, len(P), 50)]
    for cells in finish_pool.each(_stands_on, jobs):
        g.full.update(cells if isinstance(cells, list) else cells.tolist())
    new = spots(lines, [r[:4] for r in rows], g, stock)
    if new:
        end = max(i for i, l in enumerate(lines) if l.split()[:1] and l.split()[0] == '1206') + 1
        apt.write_text('\n'.join(lines[:end] + new + lines[end:]) + '\n')
        c = collections.Counter(r.split()[4] for r in new)
        log("Service vehicles: X-Plane's own get " + ', '.join(f'{n} {k}' for k, n in c.most_common()) + ' parking spot(s).')
    return len(new)
