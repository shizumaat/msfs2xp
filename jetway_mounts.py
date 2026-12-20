"""
Where a terminal model's own jetway mount stands (shizumaat fork, MIT).

Noah, KMFR 2026-12-17: the X-Plane jetways that stand in for stock MSFS jetways did not join the terminal where the
model has its mount. MSFS terminals often model the building end of each jetway themselves: a round drum (the
rotunda shell) on a short fixed stub, drawn with a material or texture named for jetways. This finds those drums in
the converted models placed near a jetway, so the X-Plane jetway's rotunda can stand on them.

A drum is a vertical cylinder: vertices that repeat at two or more heights (its walls) and lie on a circle of radius
DRUM_R_MIN..DRUM_R_MAX m. Found by a small RANSAC over those wall vertices.
"""
import math
import random
from pathlib import Path

DRUM_R_MIN, DRUM_R_MAX = 1.2, 4.5
SEARCH_M = 40.0
MIN_ON_CIRCLE = 8


def _read_obj(path):
    vs = []
    try:
        with open(path, errors="replace") as f:
            for line in f:
                if line.startswith("VT "):
                    p = line.split()
                    vs.append((float(p[1]), float(p[2]), float(p[3])))
    except OSError:
        pass
    return vs


# Where a terminal's corridors end: within END_M of the rotunda, and their openings between these heights over the gate's ground.
END_M, OPENING_LOW_M, OPENING_HIGH_M = 3.2, 2.0, 7.3
MIN_GATES, SAME_M, MAX_GUESS_OFF_M = 4, 0.1, 6.0


def container_grounds(gates, models, authored, guess, log=None):
    """{(lat, lon) of a container's ground: its height} for containers standing where the package shapes no ground, from the
    jetways that must join their terminals.

    MSFS counts an attached model's height from the ground under its container. Where no record of the package shapes that
    ground it is MSFS's own terrain, which X-Plane's only resembles: KDFW's terminals A and D hang from a point between the
    concourses whose height read 176.8 m on X-Plane's default terrain, 172.6 m on one build of a custom tile and 171.3 m on the
    next. The corridors tell it: gates of the same package whose terminal stands on known ground show how high the corridor
    openings are over the gate's ground, and the same must hold at the container's own gates. (Over the gate's ground and not
    from the jetway's hinge: one package's jetway models differ by 1.2 m in that, its corridors by a few centimetres.)

    gates: [(lat, lon)] of the rotundas; models: [(container point or None, lat, lon, heading,
    height over that ground, or MSL without a container, vertices (N x 3, object frame))]; guess(lat, lon) -> a first height for a container's ground."""
    import numpy as np
    ends = []           # per model with corridor ends: (container or None, [(gate, ground MSL, vertex heights over the model's base)])
    spots = []
    for lat, lon in gates:
        c = authored.core_at(lat, lon)
        if c is not None:
            spots.append((lat, lon, c[2]))
    if len(spots) < MIN_GATES:
        return {}
    for container, lat, lon, hdg, above, verts in models:
        if not len(verts):
            continue
        reach = float(np.abs(verts[:, [0, 2]]).max()) * 1.5 + END_M
        m_lat, m_lon = 111132.0, 111320.0 * math.cos(math.radians(lat))
        h = math.radians(hdg)
        east = verts[:, 0] * math.cos(h) - verts[:, 2] * math.sin(h)
        north = -(verts[:, 0] * math.sin(h) + verts[:, 2] * math.cos(h))
        here = []
        for k, (g_lat, g_lon, ground) in enumerate(spots):
            e, n = (g_lon - lon) * m_lon, (g_lat - lat) * m_lat
            if math.hypot(e, n) < reach:
                near = verts[(east - e) ** 2 + (north - n) ** 2 < END_M ** 2, 1]
                if len(near):
                    here.append((k, ground, near + above))
        if here:
            ends.append((container, lat, lon, here))

    def openings(rows, base):
        """[(gate, lowest, highest edge near it over its ground)], one per model part"""
        found = []
        for row in rows:
            for k, ground, ys in row[3]:
                d = ys + base - ground
                d = d[(d > OPENING_LOW_M) & (d < OPENING_HIGH_M)]
                if len(d):
                    found.append((k, float(d.min()), float(d.max())))
        return found

    known = openings([r for r in ends if r[0] is None], 0.0)
    if not known:
        return {}
    pairs = np.array([v[1:] for v in known])            # the commonest opening: parts of other kinds end near gates too
    alike = max((np.abs(pairs - q).max(axis=1) < SAME_M for q in pairs), key=lambda m: int(m.sum()))
    if len({v[0] for v, a in zip(known, alike) if a}) < MIN_GATES:
        return {}
    floor, top = np.median(pairs[alike], axis=0)
    out = {}
    for container in {r[0] for r in ends} - {None}:
        rows = [r for r in ends if r[0] == container]
        first = guess(*container)
        if first is None:
            continue
        tried = []
        for step in np.arange(-MAX_GUESS_OFF_M, MAX_GUESS_OFF_M + 0.01, SAME_M / 2):      # the height at which most gates join
            z = first + step
            fit = {}
            for k, lo, hi in openings(rows, z):
                if abs(lo - floor) < SAME_M and abs(hi - top) < SAME_M:
                    fit[k] = (lo - floor + hi - top) / 2
            if fit:
                tried.append((len(fit), z - float(np.median(list(fit.values())))))
        best = max(tried, default=(0, 0.0))
        if best[0] >= MIN_GATES and all(n * 1.5 <= best[0] for n, z in tried if abs(z - best[1]) > 2 * SAME_M):
            out[container] = best[1]
            if log:
                log(f"MSFS container ground at {container[0]:.5f}, {container[1]:.5f}: {best[1]:.2f} m, where {best[0]} "
                    f"gate(s) join their jetways (X-Plane's terrain there: {first:.2f} m).", "info")
    return out


def _circle(a, b, c):
    ax, ay = a; bx, by = b; cx, cy = c
    d = 2 * (ax * (by - cy) + bx * (cy - ay) + cx * (ay - by))
    if abs(d) < 1e-9:
        return None
    ux = ((ax * ax + ay * ay) * (by - cy) + (bx * bx + by * by) * (cy - ay) + (cx * cx + cy * cy) * (ay - by)) / d
    uy = ((ax * ax + ay * ay) * (cx - bx) + (bx * bx + by * by) * (ax - cx) + (cx * cx + cy * cy) * (bx - ax)) / d
    return ux, uy, math.hypot(ax - ux, ay - uy)


def drums_in(vertices, seed=1):
    """[(x, z, r, top_y)] vertical cylinders among OBJ vertices (x east, z south, y up, object frame)."""
    heights = {}
    for x, y, z in vertices:
        heights.setdefault((round(x, 2), round(z, 2)), set()).add(round(y, 1))
    wall = [k for k, ys in heights.items() if len(ys) >= 2]
    out = []
    rng = random.Random(seed)
    pts = list(wall)
    while len(pts) >= MIN_ON_CIRCLE:
        best = None
        for _ in range(400):
            a = rng.choice(pts)
            near = [p for p in pts if math.dist(p, a) <= 2 * DRUM_R_MAX]
            if len(near) < 3:
                continue
            b, c = rng.sample(near, 2)
            fit = _circle(a, b, c)
            if not fit or not (DRUM_R_MIN <= fit[2] <= DRUM_R_MAX):
                continue
            on = [p for p in near if abs(math.dist(p, fit[:2]) - fit[2]) < 0.08]
            # a real drum: points spread round the circle, not just on one arc
            angs = sorted(math.atan2(p[1] - fit[1], p[0] - fit[0]) for p in on)
            gaps = [b2 - a2 for a2, b2 in zip(angs, angs[1:])] + ([angs[0] + 2 * math.pi - angs[-1]] if angs else [])
            if len(on) >= MIN_ON_CIRCLE and max(gaps) < math.pi and (best is None or len(on) > len(best[1])):
                best = (fit, on)
        if best is None:
            break
        (cx, cz, r), on = best
        top = max(y for x, y, z in vertices if abs(math.hypot(x - cx, z - cz) - r) < 0.1)
        out.append((cx, cz, r, top))
        pts = [p for p in pts if math.hypot(p[0] - cx, p[1] - cz) > r + 0.5]
    return out


def find(jetway_latlon, dsf_tiles, obj_dir, search_m=SEARCH_M):
    """(lat, lon, radius_m, top_m) of the nearest jetway drum in a converted model placed near jetway_latlon, or None.
    Models whose part name says jetway (the converter names parts after their MSFS material) are searched."""
    lat0, lon0 = jetway_latlon
    m_lat = 111132.0
    m_lon = 111320.0 * math.cos(math.radians(lat0))
    best = None
    seen = set()
    for objs in dsf_tiles.values():
        for o in objs:
            name = o.get("name") or ""
            if "jetway" not in name.lower() or o.get("library_path"):
                continue
            dx, dy = (o["lon"] - lon0) * m_lon, (o["lat"] - lat0) * m_lat
            if math.hypot(dx, dy) > 300.0:
                continue
            key = (name, round(o["lat"], 7), round(o["lon"], 7))
            if key in seen:
                continue
            seen.add(key)
            h = math.radians(o.get("hdg", 0.0))
            for x, z, r, top in drums_in(_read_obj(Path(obj_dir) / f"{name}.obj")):
                e = x * math.cos(h) - z * math.sin(h)
                n = -x * math.sin(h) - z * math.cos(h)
                ex, ny = dx + e, dy + n
                d = math.hypot(ex, ny)
                if d <= search_m and (best is None or d < best[0]):
                    best = (d, lat0 + ny / m_lat, lon0 + ex / m_lon, r, top)
    return best[1:] if best else None


NEAR_M, CORRIDOR_LOW, CORRIDOR_HIGH = 1.5, 4.0, 7.5


def corridor_headings(dsf_tiles, obj_dir):
    """f(lat, lon) -> heading from a jetway's rotunda to the corridor it joins, or None. Many terminals have a small piece of
    their own standing at each rotunda (KDFW's "nubs": the column and the frame of the opening): where that piece has its walls
    at corridor height is where the corridor is."""
    small = {}
    for objs in dsf_tiles.values():
        for o in objs:
            if o.get("name") and not o.get("library_path"):
                small.setdefault((round(o["lat"], 4), round(o["lon"], 4)), []).append(o)
    frames = {}

    def frame(name):
        """(x, z) mean of a small model's walls at corridor height, object frame, or None"""
        if name not in frames:
            frames[name] = None
            path = Path(obj_dir) / f"{name}.obj"
            vs = _read_obj(path) if path.is_file() and path.stat().st_size < 4_000_000 else []
            if vs and max(math.hypot(x, z) for x, _, z in vs) < 6.0:
                high = [(x, z) for x, y, z in vs if CORRIDOR_LOW < y < CORRIDOR_HIGH]
                if high:
                    cx, cz = ((min(v[k] for v in high) + max(v[k] for v in high)) / 2 for k in (0, 1))
                    if math.hypot(cx, cz) > 0.3:
                        frames[name] = cx, cz
        return frames[name]

    def at(lat, lon):
        m_lat, m_lon = 111132.0, 111320.0 * math.cos(math.radians(lat))
        best = None
        for i in (-1, 0, 1):
            for j in (-1, 0, 1):
                for o in small.get((round(round(lat, 4) + i * 1e-4, 4), round(round(lon, 4) + j * 1e-4, 4)), ()):
                    dx, dy = (o["lon"] - lon) * m_lon, (o["lat"] - lat) * m_lat
                    d = math.hypot(dx, dy)
                    if d > NEAR_M or (best is not None and d >= best[0]):
                        continue
                    c = frame(o["name"])
                    if c is not None:
                        h = math.radians(o.get("hdg", 0.0))
                        e, n = dx + c[0] * math.cos(h) - c[1] * math.sin(h), dy - c[0] * math.sin(h) - c[1] * math.cos(h)
                        best = d, math.degrees(math.atan2(e, n)) % 360.0
        return best and best[1]
    return at


def wall_normal(lat, lon, footprints, reach_m=12.0):
    """(east, north) unit normal of the building wall nearest (lat, lon), pointing out of the building, or None.
    footprints: [[(lat, lon) x4]] (gateway_fences.features)."""
    m_lat = 111132.0
    m_lon = 111320.0 * math.cos(math.radians(lat))
    best = None
    for ring in footprints:
        pts = [((lo - lon) * m_lon, (la - lat) * m_lat) for la, lo in ring]
        cx = sum(p[0] for p in pts) / len(pts); cy = sum(p[1] for p in pts) / len(pts)
        for a, b in zip(pts, pts[1:] + pts[:1]):
            dx, dy = b[0] - a[0], b[1] - a[1]
            L = math.hypot(dx, dy)
            if L < 2.0:
                continue
            t = max(0.0, min(1.0, (-a[0] * dx - a[1] * dy) / (L * L)))
            d = math.hypot(a[0] + t * dx, a[1] + t * dy)
            if d <= reach_m and (best is None or d < best[0]):
                nx, ny = dy / L, -dx / L
                mx, my = (a[0] + b[0]) / 2, (a[1] + b[1]) / 2
                if (mx - cx) * nx + (my - cy) * ny < 0:
                    nx, ny = -nx, -ny
                best = (d, nx, ny)
    return best[1:] if best else None
