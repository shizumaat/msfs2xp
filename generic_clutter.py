"""
Generic airport clutter for a converted MSFS airport (shizumaat fork, MIT).

MSFS packages lean on the sim's own library for ground equipment, vehicles and props; those objects have no names
here, so a conversion can't place them (KMFR: about 840 placements of 200 unknown objects). Noah (2026-12-17): offer
"general airport clutter like at KMSO" instead, done by the converter itself, randomized so nothing repeats visibly.

Placed from X-Plane's own library (lib/airport/...), seeded by the airport ident so every rebuild places the same:
  stands   by MSFS stand type: airline gates (tug, belt loader, baggage carts, GPU, cones), GA ramps (chocks, sometimes
           a tug and tow bar), cargo ramps (ULD dollies, loader). Staged ahead of and beside the parked aircraft, never
           on the stand itself.
  hangars  converted buildings with a wall facing an apron: a few items 4-14 m out from that wall (tug, tow bar, GPU,
           maintenance stairs, pickup or van, fuel trailer).
  sides    every converted building: now and then a dumpster or trash bin against a wall that does not face an apron.
Every item stays on an apron polygon (sides: off the aprons), clear of taxiways (12 m of their centre lines), of the
runway strips, of other objects and of each other. Nothing is placed where the package already has objects close by; painted
ground (a flat model) is no obstacle. A stand the author has equipped (EQUIPPED_N pieces around it) gets nothing more.
"""
import hashlib
import math
import random
from pathlib import Path

import obj_numbers

RE = "lib/airport/Ramp_Equipment/"
CE = "lib/airport/Common_Elements/"
K = {
    "tug": [RE + "Tow_Tractor_1.obj", RE + "Tow_Tractor_2.obj"],
    "towbar": [RE + "Towbar_1.obj", RE + "towbars/10ft_blue.obj"],
    "belt loader": [RE + "Belt_Loader.obj"],
    "bag cart": [RE + "Luggage_Cart.obj", RE + "baggage/cart_10ft_1.obj"],
    "bag train": [RE + "Lugg_Train_Straight2.obj", RE + "Lugg_Train_Straight3.obj"],
    "GPU": [RE + "GPU_1.obj", RE + "GPU_2.obj"],
    "cones": [RE + "traffic_cone_stack_1.obj", RE + "Traffic_Cone_1.obj"],
    "chocks": [RE + "Chocks_1.obj", RE + "Chocks_2.obj", RE + "Chocks_3.obj"],
    "stairs": [RE + "Stair_Maint_1.obj"],
    "ULD dolly": [RE + "cargo/dolly_LD3_1.obj"],
    "ULD loader": [RE + "cargo/loader_ch70w.obj"],
    "air start": [RE + "Air_Start_1.obj"],
    "pickup": [CE + "Vehicles/airside_operations/pickup_01.obj", CE + "Vehicles/airside_operations/pickup_02.obj"],
    "van": [CE + "Vehicles/airside_operations/van_01.obj", CE + "Vehicles/airside_operations/van_02.obj"],
    "fuel truck": [CE + "Vehicles/Small_Fuel_Truck.obj"],
    "dumpster": [CE + "Miscellaneous/Blue_Dumpster.obj"],
    "bin": [CE + "Miscellaneous/Barrel_Trash_Can.obj", CE + "Miscellaneous/Square_Trash_Can.obj"],
}
R = {"tug": 2.5, "towbar": 2.5, "belt loader": 4.5, "bag cart": 2.5, "bag train": 6.0, "GPU": 2.0, "cones": .6,
     "chocks": .6, "stairs": 2.5, "ULD dolly": 2.5, "ULD loader": 5.0, "air start": 2.0, "pickup": 3.0, "van": 3.0,
     "fuel truck": 4.5, "dumpster": 1.5, "bin": .6}
# (item, chance, count range) per stand family
STAND = {
    "gate": [("tug", 1.0, (1, 1)), ("belt loader", .8, (1, 1)), ("bag cart", .9, (2, 4)), ("GPU", .7, (1, 1)),
             ("cones", .8, (1, 2)), ("bag train", .3, (1, 1)), ("air start", .15, (1, 1))],
    "ga": [("chocks", .7, (1, 1)), ("tug", .2, (1, 1)), ("towbar", .2, (1, 1)), ("GPU", .1, (1, 1))],
    "cargo": [("ULD dolly", .9, (2, 4)), ("ULD loader", .5, (1, 1)), ("tug", .8, (1, 1)), ("cones", .5, (1, 2))],
}
HANGAR = [("tug", .5), ("towbar", .4), ("GPU", .3), ("stairs", .35), ("pickup", .35), ("van", .2), ("fuel truck", .15),
          ("cones", .3)]
TAXI_CLEAR_M = 12.0
FLAT_M = 0.15          # a model no higher than this is painted ground: things stand on it
# this many pieces of the author's equipment within this of a stand's radius: it is equipped. They wait under the terminal, off any
# apron record (KPHX has none at its gates); 15 m on aprons only saw 76 of KDFW's 169 gates and none of KPHX's 129
EQUIPPED_N, EQUIPPED_M = 3, 25.0
STRIP_M = 75.0
CAR_CLEAR_M = 25.0     # nothing within this of a parked car (car parks are landside)
BIN_APART_M = 80.0     # dumpsters and bins at least this far apart: one building is often many models (KMRY: 156 dumpsters)
RAMP_REACH_M = 45.0    # apron items stand at most this far from a stand or a taxi path


def _family(kind):
    """MSFS stand type -> STAND family (8-10 gates, 5-6 cargo ramps, 1-4 and 7 GA/military ramps)."""
    if kind in (8, 9, 10):
        return "gate"
    if kind in (5, 6):
        return "cargo"
    if kind in (1, 2, 3, 4, 7, 11):
        return "ga"
    return None


class _Plane:
    def __init__(self, lat, lon):
        self.lat, self.lon = lat, lon
        self.m_lat = 111132.92 - 559.82 * math.cos(2 * math.radians(lat))
        self.m_lon = 111412.84 * math.cos(math.radians(lat))

    def xy(self, lat, lon):
        return (lon - self.lon) * self.m_lon, (lat - self.lat) * self.m_lat

    def latlon(self, x, y):
        return self.lat + y / self.m_lat, self.lon + x / self.m_lon


def _inside(p, poly):
    x, y = p
    inside = False
    for (x1, y1), (x2, y2) in zip(poly, poly[1:] + poly[:1]):
        if (y1 > y) != (y2 > y) and x < (x2 - x1) * (y - y1) / (y2 - y1) + x1:
            inside = not inside
    return inside


def _seg_d(p, a, b):
    ax, ay = a; bx, by = b; px, py = p
    dx, dy = bx - ax, by - ay
    L2 = dx * dx + dy * dy
    t = 0.0 if L2 == 0 else max(0.0, min(1.0, ((px - ax) * dx + (py - ay) * dy) / L2))
    return math.hypot(px - ax - t * dx, py - ay - t * dy)


class _Grid:
    """occupied discs, bucketed"""
    def __init__(self, cell=20.0):
        self.cell, self.b = cell, {}

    def add(self, x, y, r):
        self.b.setdefault((int(x // self.cell), int(y // self.cell)), []).append((x, y, r))

    def free(self, x, y, r):
        cx, cy = int(x // self.cell), int(y // self.cell)
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for ox, oy, orad in self.b.get((cx + dx, cy + dy), ()):
                    if math.hypot(x - ox, y - oy) < r + orad + .5:
                        return False
        return True


def _obj_box(path, cache):
    """(x0, x1, z0, z1, ymax) of an OBJ8's vertices, or None"""
    if path in cache:
        return cache[path]
    box = obj_numbers.boxes([path])[path]; box = box and (box[0], box[1], box[4], box[5], box[3])
    cache[path] = box
    return box


WIDE_M, CELL_M, BLOCK_M, GATE_WALL_M = 40.0, 3.0, 120.0, 90.0


def _plan(path, box, cache):
    """A model wider than WIDE_M as seen from above: (the middles of the CELL_M squares it covers, the boxes (x0, x1, z0, z1) of its
    BLOCK_M blocks). Its own box is no guide: KSLC's terminals, whole buildings since models are no longer cut, blocked nearly every
    gate between their arms (126 items of ramp equipment instead of 515, 2026-12-22)."""
    if path in cache:
        return cache[path]
    import numpy as np
    from PIL import Image, ImageDraw
    from xp_rules import _obj_tris
    x0, x1, z0, z1 = box[:4]
    im = Image.new("1", (int((x1 - x0) / CELL_M) + 1, int((z1 - z0) / CELL_M) + 1)); d = ImageDraw.Draw(im)
    T = _obj_tris(path)
    for t in ((np.asarray(T)[:, :, [0, 2]] - (x0, z0)) / CELL_M if len(T) else ()):
        d.polygon([(float(a), float(b)) for a, b in t], fill=1, outline=1)
    m = np.asarray(im); r, c = np.nonzero(m); blocks = []
    n = max(1, round(BLOCK_M / CELL_M))
    for k in sorted(set(zip((r // n).tolist(), (c // n).tolist()))):
        q = (r // n == k[0]) & (c // n == k[1])
        blocks.append((x0 + c[q].min() * CELL_M, x0 + (c[q].max() + 1) * CELL_M, z0 + r[q].min() * CELL_M, z0 + (r[q].max() + 1) * CELL_M))
    cache[path] = [(x0 + (b + .5) * CELL_M, z0 + (a + .5) * CELL_M) for a, b in zip(r.tolist(), c.tolist())], blocks
    return cache[path]


def _is_equipment(box):
    """the size of a cart, tug, loader or truck; not a person, a fence, a post or an aircraft"""
    w, d = sorted((box[1] - box[0], box[3] - box[2]))
    return w >= 0.8 and 1.2 <= d <= 14.0 and 0.8 <= box[4] <= 5.0


def _rot(x, z, hdg):
    """object frame (x east at hdg 0, z south) -> local east/north"""
    h = math.radians(hdg)
    e, n = x, -z
    return e * math.cos(h) + n * math.sin(h), -e * math.sin(h) + n * math.cos(h)


def plan(layout, dsf_tiles, obj_dir, ident="", log=print):
    """Library entries {"library_path", "lat", "lon", "hdg", "agl"} to add, by tile: {(tile_lat, tile_lon): [...]}"""
    plane = _Plane(layout.lat, layout.lon)
    rng_root = int(hashlib.sha1((ident or layout.ident or "airport").encode()).hexdigest()[:8], 16)
    aprons = [[plane.xy(*v) for v in a.vertices] for a in layout.aprons if len(a.vertices) >= 3]
    nodes = layout.taxi_nodes
    taxi = []
    for p in layout.taxi_paths:
        if p.kind in (1, 2):            # taxiways and runway paths (stand lead-ins, kind 3, may pass close)
            a, b = p.start, layout.path_end_node(p)
            if a < len(nodes) and b < len(nodes):
                taxi.append((plane.xy(*nodes[a]), plane.xy(*nodes[b]), (p.width_m or 15.0) / 2 if p.kind == 1 else STRIP_M))
    rw_lines = []
    try:
        from apt_native import runway_ends
        for rw in layout.runways:
            e1, e2 = runway_ends(rw)
            rw_lines.append((plane.xy(*e1), plane.xy(*e2)))
    except Exception:
        pass

    # airside aprons only: the ones a taxi path or stand reaches (MSFS car parks are aprons too)
    reach = [(plane.xy(*nodes[p.start]), plane.xy(*nodes[layout.path_end_node(p)])) for p in layout.taxi_paths
             if p.kind in (1, 3) and p.start < len(nodes) and layout.path_end_node(p) < len(nodes)]
    stands = [plane.xy(s.lat, s.lon) for s in layout.parkings]

    def _airside(poly):
        # a stand on it, or a taxi path running onto it (an end or its middle inside): a car park only touching a
        # taxiway edge or lying beside a stand is not airside (Noah, KMFR: tow bars in the Million Air car park)
        if any(_inside(st, poly) for st in stands):
            return True
        for a, b in reach:
            mid = ((a[0] + b[0]) / 2, (a[1] + b[1]) / 2)
            if _inside(a, poly) or _inside(b, poly) or _inside(mid, poly):
                return True
        return False
    aprons = [a for a in aprons if _airside(a)]

    ramp = [(a, b) for a, b in reach] + [(st, st) for st in stands]
    try:
        from apt_native import airside_boundary
        ring = [plane.xy(la, lo) for la, lo in airside_boundary(layout)]
    except Exception:
        ring = []

    def on_apron(x, y):
        # on an airside apron, and near where aircraft actually move or park (a ramp, not a car park beside it)
        return (any(_inside((x, y), a) for a in aprons)
                and any(_seg_d((x, y), a, b) < RAMP_REACH_M for a, b in ramp))

    def airside(x, y):
        return not ring or _inside((x, y), ring)

    def clear_of_traffic(x, y, r):
        if not cars.free(x, y, r + CAR_CLEAR_M):    # parked cars nearby: a car park, not the ramp
            return False
        for a, b, half in taxi:
            if _seg_d((x, y), a, b) < max(TAXI_CLEAR_M, half + 3.0) + r:
                return False
        return all(_seg_d((x, y), a, b) >= STRIP_M for a, b in rw_lines)

    occ = _Grid()
    cars = _Grid(40.0)
    equipment = {}                                   # where the package has something the size of ramp equipment on the ground
    buildings = []
    cache, plans = {}, {}
    obj_numbers.boxes([Path(obj_dir) / f"{o['name']}.obj" for objs in dsf_tiles.values() for o in objs if o.get("name") and not o.get("library_path")])
    for (_tl, _tn), objs in dsf_tiles.items():
        for o in objs:
            x, y = plane.xy(o["lat"], o["lon"])
            if o.get("library_path"):
                occ.add(x, y, 2.0)
                if o["library_path"].startswith("lib/cars/"):
                    cars.add(x, y, 2.0)
                continue
            box = _obj_box(Path(obj_dir) / f"{o.get('name')}.obj", cache)
            if box is None:
                occ.add(x, y, 2.0)
                continue
            x0, x1, z0, z1, ymax = box
            if ymax <= FLAT_M:                       # KDFW's merged ground layers covered all 246 stands (2026-12-22)
                continue
            if _is_equipment(box) and abs(o.get("agl") or 0.0) < 1.0:
                equipment[round(x), round(y)] = (x, y)
            if max(x1 - x0, z1 - z0) > WIDE_M:
                cells, blocks = _plan(Path(obj_dir) / f"{o.get('name')}.obj", box, plans)
                for px, pz in cells:
                    ex, ez = _rot(px, pz, o.get("hdg", 0.0)); occ.add(x + ex, y + ez, CELL_M / 2 + 1.0)
                for bx0, bx1, bz0, bz1 in blocks if ymax >= 4.0 else ():
                    if (bx1 - bx0) * (bz1 - bz0) >= 150.0:
                        cs = [_rot(cx, cz, o.get("hdg", 0.0)) for cx, cz in ((bx0, bz0), (bx1, bz0), (bx1, bz1), (bx0, bz1))]
                        buildings.append(([(x + ex, y + ez) for ex, ez in cs], CELL_M / 2 + 1.0))
                continue
            corners = [_rot(cx, cz, o.get("hdg", 0.0)) for cx, cz in ((x0, z0), (x1, z0), (x1, z1), (x0, z1))]
            corners = [(x + cx, y + cz) for cx, cz in corners]
            w, d = x1 - x0, z1 - z0
            for t in range(0, 11):                       # cover the footprint with discs
                for u in range(0, 11):
                    px, pz = x0 + w * t / 10, z0 + d * u / 10
                    ex, ez = _rot(px, pz, o.get("hdg", 0.0))
                    occ.add(x + ex, y + ez, max(w, d) / 20 + 1.0)
            if ymax >= 4.0 and w * d >= 150.0:
                buildings.append((corners, max(w, d) / 20 + 1.0))

    out = {}
    counts = {}
    bins = []

    def put(item, x, y, hdg):
        lib = rng.choice(K[item])
        occ.add(x, y, R[item])
        if item in ("dumpster", "bin"):
            bins.append((x, y))
        la, lo = plane.latlon(x, y)
        out.setdefault((math.floor(la), math.floor(lo)), []).append(
            {"name": None, "library_path": lib, "lat": la, "lon": lo, "hdg": hdg % 360.0, "agl": 0.0})
        counts[item] = counts.get(item, 0) + 1

    def try_place(item, cands, hdg_of, apron=True):
        for (x, y) in cands:
            r = R[item]
            if (on_apron(x, y) == apron) and airside(x, y) and clear_of_traffic(x, y, r) and occ.free(x, y, r):
                put(item, x, y, hdg_of(x, y))
                return True
        return False

    # stands
    own = 0
    for i, s in enumerate(layout.parkings):
        fam = _family(s.kind)
        if fam is None:
            continue
        rng = random.Random(rng_root ^ (i * 7919))
        sx, sy = plane.xy(s.lat, s.lon)
        reach_m = max(s.radius_m or 10.0, 5.0) + EQUIPPED_M
        if sum(1 for x, y in equipment.values() if math.hypot(x - sx, y - sy) < reach_m) >= EQUIPPED_N:
            own += 1
            continue
        h = math.radians(s.heading)
        fx, fy = math.sin(h), math.cos(h)          # aircraft nose direction
        rx, ry = fy, -fx
        rad = max(s.radius_m or 10.0, 5.0)
        for item, chance, (lo_n, hi_n) in STAND[fam]:
            if rng.random() > chance:
                continue
            for _ in range(rng.randint(lo_n, hi_n)):
                cands = []
                for _k in range(24):
                    if item == "chocks":
                        f, sd = rng.uniform(-.2, .2) * rad, rng.choice((-1, 1)) * rng.uniform(.15, .3) * rad
                    elif rng.random() < .55:                       # ahead of the nose, toward the building
                        f, sd = rad + rng.uniform(2, 9), rng.uniform(-.8, .8) * rad
                    else:                                         # beside the wing tips
                        f, sd = rng.uniform(-.6, .6) * rad, rng.choice((-1, 1)) * (rad + rng.uniform(2, 7))
                    cands.append((sx + fx * f + rx * sd, sy + fy * f + ry * sd))
                base = s.heading + rng.choice((0, 90, 180, 270)) + rng.uniform(-12, 12)
                if item == "chocks":
                    # chocks sit at the stand: only the apron test applies, not the object spacing to the aircraft
                    for x, y in cands:
                        if on_apron(x, y) and occ.free(x, y, R[item]):
                            put(item, x, y, base); break
                    continue
                try_place(item, cands, lambda x, y, b=base: b)

    # hangars: the wall facing an apron
    gates = [plane.xy(s.lat, s.lon) for s in layout.parkings if _family(s.kind) == "gate"]
    for j, (corners, disc) in enumerate(buildings):
        rng = random.Random(rng_root ^ (100003 + j * 104729))
        sides = list(zip(corners, corners[1:] + corners[:1]))
        best = None
        for a, b in sides:
            L = math.dist(a, b)
            if L < 8.0:
                continue
            mx, my = (a[0] + b[0]) / 2, (a[1] + b[1]) / 2
            nx, ny = (b[1] - a[1]) / L, -(b[0] - a[0]) / L
            cx = sum(c[0] for c in corners) / 4; cy = sum(c[1] for c in corners) / 4
            if (mx - cx) * nx + (my - cy) * ny < 0:
                nx, ny = -nx, -ny
            # the wall must face the ramp: the nearest stand or taxi path lies ahead of it, not off to a side
            # (a side wall looking onto a car park between two buildings is landside)
            near = None
            for ra, rb in ramp:
                dd = _seg_d((mx, my), ra, rb)
                if near is None or dd < near[0]:
                    ax_, ay_ = ra; bx_, by_ = rb
                    vx, vy = bx_ - ax_, by_ - ay_
                    L2 = vx * vx + vy * vy
                    t = 0.0 if L2 == 0 else max(0.0, min(1.0, ((mx - ax_) * vx + (my - ay_) * vy) / L2))
                    near = (dd, ax_ + t * vx, ay_ + t * vy)
            if near is None or near[0] > 120.0:
                continue
            tx, ty = near[1] - mx, near[2] - my
            tl = math.hypot(tx, ty) or 1e-9
            if (tx * nx + ty * ny) / tl < 0.7:
                continue
            if on_apron(mx + nx * 10, my + ny * 10) and (best is None or L > best[2]):
                best = (a, b, L, nx, ny)
        if best is not None and any(_seg_d(g, best[0], best[1]) < GATE_WALL_M for g in gates):
            best = None                          # a terminal's wall at its gates: they have their own equipment
        wall_hdg = None
        if best is not None:
            a, b, L, nx, ny = best
            wall_hdg = math.degrees(math.atan2(b[0] - a[0], b[1] - a[1]))
            for item, chance in HANGAR:
                if rng.random() > chance:
                    continue
                cands = []
                for _k in range(20):
                    t, off = rng.uniform(.1, .9), rng.uniform(4, 14)
                    cands.append((a[0] + (b[0] - a[0]) * t + nx * off, a[1] + (b[1] - a[1]) * t + ny * off))
                try_place(item, cands, lambda x, y, wh=wall_hdg: wh + rng.choice((0, 90, 180, 270)) + rng.uniform(-10, 10))
        # a dumpster or bins against another wall, off the apron
        if rng.random() < .35:
            others = [(a, b) for a, b in sides if best is None or (a, b) != best[:2]]
            rng.shuffle(others)
            for a, b in others[:2]:
                L = math.dist(a, b)
                if L < 6.0:
                    continue
                nx, ny = (b[1] - a[1]) / L, -(b[0] - a[0]) / L
                cx = sum(c[0] for c in corners) / 4; cy = sum(c[1] for c in corners) / 4
                mx, my = (a[0] + b[0]) / 2, (a[1] + b[1]) / 2
                if (mx - cx) * nx + (my - cy) * ny < 0:
                    nx, ny = -nx, -ny
                item = "dumpster" if rng.random() < .6 else "bin"
                cands = []
                for _k in range(10):
                    t = rng.uniform(.15, .85)
                    off = disc + R[item] + .6
                    cands.append((a[0] + (b[0] - a[0]) * t + nx * off, a[1] + (b[1] - a[1]) * t + ny * off))
                cands = [c for c in cands if all(math.dist(c, q) >= BIN_APART_M for q in bins)]
                hdg = math.degrees(math.atan2(b[0] - a[0], b[1] - a[1]))
                if try_place(item, cands, lambda x, y, hh=hdg: hh, apron=False):
                    break
    if own:
        log(f"{own} of {len(layout.parkings)} stand(s) have the package's own ramp equipment: none added there.", "info")
    if counts:
        log("Generic airport clutter from X-Plane's library (for MSFS objects that have no names): "
            + ", ".join(f"{v} {k}" for k, v in sorted(counts.items())) + ".", "info")
    return out
