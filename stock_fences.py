"""MSFS's stock chain-link fences as X-Plane's own (fork, owner 2026-12-22: KMRY's perimeter fence was missing, 1,105 pieces).

MSFS places such a fence piece by piece, each a stock object no package holds. Pieces that meet end to end become one X-Plane fence facade,
which follows the ground, and a gate piece the facade's own gate. data/stock_fences.json lists the pieces."""
import json
import math

import geo_transform
import own_plants

JOIN_M = 1.0                    # ends this near each other are the same post
MAX_POINTS = 200                # of one facade


def _ends(p, piece):
    """[(east, north)] of a piece's two ends from its middle, metres"""
    h = math.radians(p["hdg"] + piece["along"]); r = piece["length"] * float(p.get("scale", 1.0) or 1.0) / 2
    return [(k * r * math.sin(h), k * r * math.cos(h)) for k in (-1, 1)]


def chains(pieces):
    """[((x, y), (x, y), wall)] -> [[(x, y, wall), ...]]: pieces walked from a free end, or round a ring; a wall belongs to the stretch after it"""
    posts, at = [], {}

    def post(q):
        c = (math.floor(q[0] / JOIN_M), math.floor(q[1] / JOIN_M))
        near = [i for a in (-1, 0, 1) for b in (-1, 0, 1) for i in at.get((c[0] + a, c[1] + b), ()) if math.dist(posts[i][:2], q) <= JOIN_M]
        if near:
            i = min(near, key=lambda k: math.dist(posts[k][:2], q)); x, y, n = posts[i]; posts[i] = ((x * n + q[0]) / (n + 1), (y * n + q[1]) / (n + 1), n + 1); return i
        posts.append((*q, 1)); at.setdefault(c, []).append(len(posts) - 1); return len(posts) - 1
    links = {}
    for a, b, wall in pieces:
        i, j = post(a), post(b)
        if i != j:
            links.setdefault(i, {})[j] = wall; links.setdefault(j, {})[i] = wall
    out = []

    def walk(i):
        path = [i]; walls = []
        while links[i] and len(path) < MAX_POINTS:
            back = path[-2] if len(path) > 1 else None
            turn = lambda j: 0 if back is None else -((posts[i][0] - posts[back][0]) * (posts[j][0] - posts[i][0]) + (posts[i][1] - posts[back][1]) * (posts[j][1] - posts[i][1]))
            j = min(links[i], key=turn); walls.append(links[i].pop(j)); del links[j][i]; path.append(j); i = j
        out.append([(*posts[k][:2], w) for k, w in zip(path, walls + [walls[-1]])])
    for free in (True, False):                                 # first from the ends and forks, then what is left: rings
        for i in list(links):
            while links[i] and (not free or len(links[i]) != 2):
                walk(i)
    return out


def _straight(c, off=.12):
    """a chain without the posts in the middle of a straight stretch of one wall"""
    keep = [c[0]]; start = 0
    for i in range(1, len(c) - 1):
        a, b = c[start], c[i + 1]; L = math.hypot(b[0] - a[0], b[1] - a[1]) or 1
        far = max(abs((b[0] - a[0]) * (q[1] - a[1]) - (b[1] - a[1]) * (q[0] - a[0])) / L for q in c[start + 1:i + 1])
        if c[i][2] != c[i - 1][2] or far > off:
            keep.append(c[i]); start = i
    return keep + [c[-1]]


def take(placements, listing, picks=(), centre=None, log=print):
    """(placements without the fence pieces, [(facade, height, [(lat, lon, wall)])], [(lat, lon)] where a piece stood). The user's own pick for
    a piece comes first. centre: the airport's middle; the barbed wire's arms lean away from it (inferred: MSFS's side is not known)."""
    try:
        d = json.loads(listing.read_text(encoding="utf-8")); known = {own_plants.key(g): v for g, v in d["pieces"].items()}
    except (OSError, ValueError, KeyError):
        return placements, [], []
    chosen = {own_plants.key(k) for k in picks}; mine = [p for p in placements if own_plants.key(p.get("guid")) in known and own_plants.key(p.get("guid")) not in chosen]
    if not mine:
        return placements, [], []
    lat0, lon0 = mine[0]["lat"], mine[0]["lon"]; m_lat, m_lon = geo_transform.metres_per_degree(lat0); pieces = []
    for p in mine:
        k = known[own_plants.key(p["guid"])]; x, y = (p["lon"] - lon0) * m_lon, (p["lat"] - lat0) * m_lat
        a, b = [(x + e, y + n) for e, n in _ends(p, k)]; pieces.append((a, b, k["wall"]))
    out = []; c0 = ((centre[1] - lon0) * m_lon, (centre[0] - lat0) * m_lat) if centre else None
    for c in chains(pieces):
        c = _straight(c)
        if c0 and sum((a[0] - c0[0]) * (b[1] - c0[1]) - (a[1] - c0[1]) * (b[0] - c0[0]) for a, b in zip(c, c[1:])) < 0:
            c = [(q[0], q[1], w) for q, w in zip(c[::-1], [q[2] for q in c[-2::-1]] + [c[0][2]])]                 # the airport on its left
        out.append((d["facade"], d["height"], [(lat0 + y / m_lat, lon0 + x / m_lon, w) for x, y, w in c]))
    gone = {id(p) for p in mine}; log(f"{len(mine)} stock fence piece(s) laid as {len(out)} X-Plane fence(s).", "info")
    return [p for p in placements if id(p) not in gone], out, [(p["lat"], p["lon"]) for p in mine]
