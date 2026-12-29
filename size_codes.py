"""Aircraft size letters (ICAO A-F) of stands and taxi routes, and the runway facts a size is worked out from (owner 2026-12-23).

MSFS has no size letter: a taxi path has a width (the editor's default is 30 m whatever the taxiway; KSLC's say 1 m) and a stand
a radius. X-Plane's traffic control takes the letter as a wingspan limit, and XPTerrainBuilder grades the strip beside a taxiway by
it, so neither too small nor too large will do. In order:
  1. what X-Plane's own airport says of the stand or taxiway in the same place ('xplane');
  2. a stand's size from its radius ('radius'), and its lead-in the stand's size ('stand');
  3. a taxiway goes on in the size of the piece it continues ('continued');
  4. else the largest stand with a sensible way to a runway over it ('stand'), else its largest neighbour's ('neighbour').
No guess is larger than the widest runway takes, and no guess is F: that comes from X-Plane's airport only. apt_native then raises the
pieces that would shut a stand in ('access')."""
import heapq
import math

LETTERS = "ABCDEF"
LARGEST_GUESS = "E"
DEFAULT = "C"                       # no stand, neighbour or X-Plane taxiway to go by

# Radius a stand of each letter stays under. Authors leave room round the aircraft: these fit X-Plane's own letters for the 720 stands
# that nine converted airports share with it (76 % the same; a bare wingspan test 17 %, as a 737's 18.0 m radius is not "under 36 m" across)
_STAND_RADIUS_M = ((8.5, "A"), (14.5, "B"), (24.5, "C"), (28.0, "D"))
# Widest runway of each letter's aerodromes; a 45 m runway is an E one
_RUNWAY_WIDTH_M = ((18.8, "A"), (23.4, "B"), (31.0, "C"), (44.0, "D"))

SAME_STAND_M = 20.0
SAME_TAXIWAY_M = 15.0
SAME_DIRECTION = math.cos(math.radians(30.0))
DETOUR, DETOUR_M = 1.3, 60.0        # a way to a runway end is sensible up to this much longer than the shortest


def stand_letter(radius_m):
    """The letter of a stand by its radius alone"""
    return next((c for limit, c in _STAND_RADIUS_M if radius_m < limit), LARGEST_GUESS)


def runway_letter(width_m):
    """The largest letter guessed at an airport whose widest runway is width_m"""
    return next((c for limit, c in _RUNWAY_WIDTH_M if width_m <= limit), LARGEST_GUESS)


class Stock:
    """What X-Plane's own airport block says of sizes: stands [(xy, letter)], taxiways [(xy, xy, letter)],
    runways {frozenset of end names: (width_m, {end: (xy, marking code)})}"""

    def __init__(self, block, xy, norm=str):
        self.stands, self.taxiways, self.runways = [], [], {}
        nodes, edges, at = {}, [], None
        for line in block or ():
            f = line.split()
            code = f[0] if f else ""
            try:
                if code == "1300":
                    at = xy(float(f[1]), float(f[2]))
                elif code == "1301":
                    if at is not None and f[1] in tuple(LETTERS):
                        self.stands.append((at, f[1]))
                    at = None
                elif code == "1201":
                    nodes[f[4]] = xy(float(f[1]), float(f[2]))
                elif code == "1202" and f[4].startswith("taxiway_") and f[4][8:] in tuple(LETTERS):
                    edges.append((f[1], f[2], f[4][8:]))
                elif code == "100":
                    ends = {norm(f[k]): (xy(float(f[k + 1]), float(f[k + 2])), int(f[k + 5])) for k in (8, 17)}
                    self.runways[frozenset(ends)] = (float(f[1]), ends)
            except (IndexError, ValueError):
                continue
        self.taxiways = [(nodes[a], nodes[b], c) for a, b, c in edges
                         if a in nodes and b in nodes and math.dist(nodes[a], nodes[b]) > 0.5]
        self._grid = {}
        for seg in self.taxiways:
            (x0, y0), (x1, y1), _c = seg
            for gx in range(int(min(x0, x1) // 100) - 1, int(max(x0, x1) // 100) + 2):
                for gy in range(int(min(y0, y1) // 100) - 1, int(max(y0, y1) // 100) + 2):
                    self._grid.setdefault((gx, gy), []).append(seg)

    def taxiway(self, a, b):
        """The letter of X-Plane's taxiway along a-b (nearest one beside its middle that runs the same way), else None"""
        length = math.dist(a, b)
        if length < 0.5:
            return None
        m = ((a[0] + b[0]) / 2, (a[1] + b[1]) / 2)
        best = None
        for p, q, letter in self._grid.get((int(m[0] // 100), int(m[1] // 100)), ()):
            vx, vy = q[0] - p[0], q[1] - p[1]
            seg = math.hypot(vx, vy)
            if abs(vx * (b[0] - a[0]) + vy * (b[1] - a[1])) < SAME_DIRECTION * seg * length:
                continue
            t = max(0.0, min(1.0, ((m[0] - p[0]) * vx + (m[1] - p[1]) * vy) / seg ** 2))
            d = math.dist(m, (p[0] + t * vx, p[1] + t * vy))
            if d < SAME_TAXIWAY_M and (best is None or d < best[0]):
                best = (d, letter)
        return best and best[1]


def stand_sizes(stands, stock, cap=LARGEST_GUESS):
    """[(letter, source)] for stands [(xy, radius_m)]; each stand of X-Plane's airport answers for the one nearest to it"""
    out = [(min(stand_letter(r), cap), "radius") for _p, r in stands]
    near = sorted((math.dist(p, q), i, j) for i, (p, _r) in enumerate(stands) for j, (q, _c) in enumerate(stock.stands)
                  if math.dist(p, q) < SAME_STAND_M)
    used_i, used_j = set(), set()
    for _d, i, j in near:
        if i not in used_i and j not in used_j:
            used_i.add(i)
            used_j.add(j)
            out[i] = (stock.stands[j][1], "xplane")
    return out


def _distances(start, adj, usable):
    dist, heap = {n: 0.0 for n in start}, [(0.0, n) for n in start]
    heapq.heapify(heap)
    while heap:
        d, n = heapq.heappop(heap)
        if d > dist[n]:
            continue
        for m, length, e in adj.get(n, ()):
            if usable[e] and d + length < dist.get(m, math.inf):
                dist[m] = d + length
                heapq.heappush(heap, (d + length, m))
    return dist


def route_sizes(edges, xy, stands, runway_ends, stock, cap=LARGEST_GUESS):
    """[(letter, source)] for each of edges [(a, b, kind, name, ...)], None for runway edges.
    xy: position of each node; stands: {node: letter}; runway_ends: [xy]"""
    adj, taxi = {}, [e[2] != "runway" for e in edges]
    for i, (a, b, *_r) in enumerate(edges):
        length = math.dist(xy[a], xy[b])
        adj.setdefault(a, []).append((b, length, i))
        adj.setdefault(b, []).append((a, length, i))
    out = [None] * len(edges)
    for i, (a, b, *_r) in enumerate(edges):
        if not taxi[i]:
            continue
        ends = [stands[n] for n in (a, b) if n in stands and len(adj[n]) == 1]
        if ends:
            out[i] = (max(ends), "stand")
        else:
            letter = stock.taxiway(xy[a], xy[b])
            if letter:
                out[i] = (letter, "xplane")

    def spread(front, source, goes_on):
        while front:
            got = {}
            for i in front:
                for n in edges[i][:2]:
                    for _m, _l, j in adj[n]:
                        if taxi[j] and out[j] is None and goes_on(i, j, n):
                            got[j] = max(got.get(j, "A"), out[i][0])
            for j, letter in got.items():
                out[j] = (letter, source)
            front = list(got)

    # the same taxiway: its name goes on, or there is no other way to go
    spread([i for i, o in enumerate(out) if o and o[1] == "xplane"], "continued",
           lambda i, j, n: len(adj[n]) == 2 or bool(edges[i][3]) and edges[i][3] == edges[j][3])

    open_edges = [i for i, o in enumerate(out) if o is None and taxi[i]]
    if open_edges:
        runway_nodes = sorted({n for i, e in enumerate(edges) if not taxi[i] for n in e[:2]})
        to_end = []
        for p in runway_ends:
            if not runway_nodes:
                break
            near = min(math.dist(p, xy[n]) for n in runway_nodes)
            if near < 400.0:
                to_end.append(_distances([n for n in runway_nodes if math.dist(p, xy[n]) <= near + 60.0], adj, taxi))
        best = {}
        for node, letter in stands.items():
            if node not in adj:
                continue
            letter = min(letter, cap)
            todo = [i for i in open_edges if best.get(i, "") < letter]
            if not todo:
                continue
            here = _distances([node], adj, taxi)
            for there in to_end:
                if node not in there:
                    continue
                most = max(there[node] * DETOUR, there[node] + DETOUR_M)
                for i in todo:
                    a, b = edges[i][:2]
                    if a in here and a in there and b in here and b in there and \
                            min(here[a] + there[b], here[b] + there[a]) + math.dist(xy[a], xy[b]) <= most:
                        best[i] = letter
        for i, letter in best.items():
            out[i] = (letter, "stand")
        spread([i for i, o in enumerate(out) if o], "neighbour", lambda i, j, n: True)
        for i in open_edges:
            letter, source = out[i] or (DEFAULT, "default")
            out[i] = (min(letter, cap), source)
    return out
