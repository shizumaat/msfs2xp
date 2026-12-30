"""
Fences from the X-Plane Global Airports (gateway) scenery added to a converted tile (shizumaat fork, MIT).

MSFS draws an airport's perimeter fence from stock library objects whose names are not known here, so a conversion
has no fence at all (Noah, KMFR 2026-12-17). When the gateway airport is the same airport (runways matched by
apt_native), its fence facades (lib/airport/Common_Elements/Fence_Facades/*.fac) near the airport are copied into the
converted DSF tile: the tile is turned to text with Laminar's DSFTool, the fence polygons appended, and encoded again.
Nothing changes when DSFTool or the gateway tile can't be found.

Fitted to the converted scenery (Noah, KMFR 2026-12-17):
  gates   small signs MSFS hangs on its fence gates (about a metre across, floating a metre or more up, often one on
          each face) are found among the converted placements (features()). A fence passing within GATE_SNAP_M of one
          is bent through the sign and given a gate there: a GATE_W_M segment drawn with the facade's common_gate
          wall (Fence.fac wall 4).
  cuts    a fence stops at the walls of a converted building instead of running through it.
"""
import math
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import obj_numbers

FENCE_PREFIX = "lib/airport/Common_Elements/Fence_Facades/"
# Painted ground markings the gateway drapes on the pavement: its painted stand numbers and location signs
# (DrapedLocSigns.pol, KMFR: at the head of each stand's lead-in), which MSFS paints from the parking records.
MARKING_PREFIXES = ("lib/airport/signs/Draped",)
GATE_WALL = {"lib/airport/Common_Elements/Fence_Facades/Fence.fac": 4}   # facade -> its gate wall index
GATE_SNAP_M = 8.0
OWN_M, LEAST_M = 40.0, 60.0         # a gateway fence this near the package's own stands for the same one; a shorter remainder is no fence
THIN_M = 1.5                        # a fence model is no thicker
GATE_W_M = 6.0
SIGN_MAX_M, SIGN_MIN_AGL_M = 1.6, 0.8
BUILDING_MIN_H_M, BUILDING_MIN_AREA_M2 = 2.5, 25.0


def _obj_box(path, cache):
    if path not in cache:
        box = obj_numbers.boxes([path])[path]
        cache[path] = box
    return cache[path]


def features(dsf_tiles, obj_dir):
    """(signs [(lat, lon)], footprints [[(lat, lon) x4]]) from the converted placements of one build.
    A sign: a whole placement (all its parts at one point) under SIGN_MAX_M across and tall, AGL SIGN_MIN_AGL_M up.
    A footprint: one part's box at least BUILDING_MIN_H_M tall and BUILDING_MIN_AREA_M2 in plan."""
    cache, groups, feet = {}, {}, []
    obj_numbers.boxes([Path(obj_dir) / f"{o['name']}.obj" for objs in dsf_tiles.values() for o in objs if o.get("name")])      # all at once
    for objs in dsf_tiles.values():
        for o in objs:
            if o.get("library_path") or not o.get("name"):
                continue
            box = _obj_box(Path(obj_dir) / f"{o['name']}.obj", cache)
            if box is None:
                continue
            groups.setdefault((round(o["lat"], 7), round(o["lon"], 7)), []).append((o, box))
            x0, x1, y0, y1, z0, z1 = box
            if y1 - max(y0, 0.0) >= BUILDING_MIN_H_M and (x1 - x0) * (z1 - z0) >= BUILDING_MIN_AREA_M2:
                h = math.radians(o.get("hdg", 0.0))
                m_lat, m_lon = 111132.0, 111320.0 * math.cos(math.radians(o["lat"]))
                ring = []
                for x, z in ((x0, z0), (x1, z0), (x1, z1), (x0, z1)):
                    e = x * math.cos(h) - z * math.sin(h)
                    n = -x * math.sin(h) - z * math.cos(h)
                    ring.append((o["lat"] + n / m_lat, o["lon"] + e / m_lon))
                feet.append(ring)
    signs = []
    for (lat, lon), parts in groups.items():
        x0 = min(b[0] for _o, b in parts); x1 = max(b[1] for _o, b in parts)
        y0 = min(b[2] for _o, b in parts); y1 = max(b[3] for _o, b in parts)
        z0 = min(b[4] for _o, b in parts); z1 = max(b[5] for _o, b in parts)
        agl = max(o.get("agl", 0.0) for o, _b in parts) + y0
        if max(x1 - x0, z1 - z0) <= SIGN_MAX_M and y1 - y0 <= SIGN_MAX_M and agl >= SIGN_MIN_AGL_M:
            signs.append((lat, lon))
    # one sign on each face of a gate: one gate
    merged = []
    for la, lo in signs:
        for k, (a, b, n) in enumerate(merged):
            if abs(la - a) * 111132.0 < 3.0 and abs(lo - b) * 111320.0 * math.cos(math.radians(la)) < 3.0:
                merged[k] = ((a * n + la) / (n + 1), (b * n + lo) / (n + 1), n + 1)
                break
        else:
            merged.append((la, lo, 1))
    return [(a, b) for a, b, _n in merged], feet


def own_models(dsf_tiles, obj_dir):
    """[(lat, lon)] every 5 m along the package's own fence models: thin ones called a fence (KMRY's apron fence is 134 placements of two)"""
    objs = [o for objs in dsf_tiles.values() for o in objs if "fence" in str(o.get("name") or "").lower() and not o.get("library_path")]
    cache, out = {}, []
    for o in objs:
        box = _obj_box(Path(obj_dir) / f"{o['name']}.obj", cache)
        if box is None or min(box[1] - box[0], box[5] - box[4]) > THIN_M:
            continue                                                # a whole perimeter in one model: its box says nothing of where it runs
        x0, x1, _, _, z0, z1 = box; n = max(1, math.ceil(max(x1 - x0, z1 - z0) / 5.0))
        h = math.radians(o.get("hdg", 0.0)); m_lon = 111320.0 * math.cos(math.radians(o["lat"]))
        for i in range(n + 1):
            x, z = (x0 + (x1 - x0) * i / n, (z0 + z1) / 2) if x1 - x0 >= z1 - z0 else ((x0 + x1) / 2, z0 + (z1 - z0) * i / n)
            out.append((o["lat"] - (x * math.sin(h) + z * math.cos(h)) / 111132.0, o["lon"] + (x * math.cos(h) - z * math.sin(h)) / m_lon))
    return out


def _inside(p, poly):
    x, y = p
    c = False
    for (x1, y1), (x2, y2) in zip(poly, poly[1:] + poly[:1]):
        if (y1 > y) != (y2 > y) and x < (x2 - x1) * (y - y1) / (y2 - y1) + x1:
            c = not c
    return c


def fit(points, gate_wall, signs_xy, feet_xy, step=0.5):
    """points [(x, y, wall)] of one open fence -> (list of fences, gates made). Gates at signs within GATE_SNAP_M,
    and pieces inside a building footprint removed."""
    pts = [list(p) for p in points]
    gates = 0
    if gate_wall is not None:
        # signs a few metres apart mark one wide gate (KMFR: a sign each side of a double gate)
        groups = []
        for sx, sy in signs_xy:
            for g in groups:
                if any(math.dist((sx, sy), q) < GATE_W_M + 2.0 for q in g):
                    g.append((sx, sy)); break
            else:
                groups.append([(sx, sy)])
        for g in groups:
            sx, sy = sum(q[0] for q in g) / len(g), sum(q[1] for q in g) / len(g)
            span = max((math.dist(a, b) for a in g for b in g), default=0.0)
            best = None
            for i in range(len(pts) - 1):
                ax, ay, _w = pts[i]; bx, by, _w2 = pts[i + 1]
                dx, dy = bx - ax, by - ay
                L2 = dx * dx + dy * dy
                if L2 < 1e-6:
                    continue
                t = max(0.0, min(1.0, ((sx - ax) * dx + (sy - ay) * dy) / L2))
                d = math.hypot(ax + t * dx - sx, ay + t * dy - sy)
                if best is None or d < best[0]:
                    best = (d, i, dx, dy, math.sqrt(L2))
            if best is None or best[0] > GATE_SNAP_M:
                continue
            _d, i, dx, dy, L = best
            ux, uy = dx / L, dy / L
            half = max(GATE_W_M, span + 3.0) / 2
            p1 = [sx - ux * half, sy - uy * half, gate_wall]
            p2 = [sx + ux * half, sy + uy * half, pts[i][2]]
            # fence corners inside the gate's span go: the gate is one straight piece
            before = [q for q in pts[:i + 1] if math.dist(q[:2], (sx, sy)) > half + 0.5]
            after = [q for q in pts[i + 1:] if math.dist(q[:2], (sx, sy)) > half + 0.5]
            if before:
                before[-1] = [before[-1][0], before[-1][1], pts[i][2]]
            pts = before + [p1, p2] + after      # the fence bends through the sign: p1..p2 is the gate
            gates += 1
    # cut where the fence runs inside a building: walk each segment in `step` m, end a piece at the last point
    # outside, start the next at the first point outside again
    def inb(x, y):
        return any(_inside((x, y), f) for f in feet_xy)
    pieces, cur, last_out = [], [], None
    for i in range(len(pts) - 1):
        ax, ay, w = pts[i]; bx, by, _ = pts[i + 1]
        n = max(1, int(math.hypot(bx - ax, by - ay) / step))
        for k in range(n + (1 if i == len(pts) - 2 else 0)):
            t = k / n
            x, y = ax + (bx - ax) * t, ay + (by - ay) * t
            if inb(x, y):
                if cur:
                    if last_out and cur[-1][:2] != last_out[:2]:
                        cur.append(last_out)
                    if len(cur) >= 2:
                        pieces.append(cur)
                    cur = []
                last_out = None
            else:
                pt = [x, y, w]
                if not cur or k == 0:
                    cur.append(pt)
                last_out = pt
    if cur:
        if last_out and cur[-1][:2] != last_out[:2]:
            cur.append(last_out)
        if len(cur) >= 2:
            pieces.append(cur)
    # drop slivers left between a building and a gate or a corner
    pieces = [p for p in pieces if sum(math.dist(a[:2], b[:2]) for a, b in zip(p, p[1:])) >= 2.0]
    return pieces, gates


def dsftool():
    """Laminar's DSFTool: $DSFTOOL, the copy inside the packaged app, XPTerrainBuilder's, then PATH. None if missing."""
    sub, exe = {"darwin": ("mac", "DSFTool"), "win32": ("win", "DSFTool.exe")}.get(sys.platform, ("lin", "DSFTool"))
    for p in (os.environ.get("DSFTOOL"),
              getattr(sys, "_MEIPASS", None) and os.path.join(sys._MEIPASS, "tools", sub, exe),
              os.path.join(os.environ.get("XPTB_ROOT") or os.path.expanduser("~/XPTerrainBuilder"), "Ortho4XP", "Utils", sub, exe),
              shutil.which(exe)):
        if p and os.path.isfile(p):
            return p
    return None


def _to_text(tool, dsf, txt):
    r = subprocess.run([tool, "--dsf2text", str(dsf), str(txt)], capture_output=True, text=True)
    return r.returncode == 0 and Path(txt).is_file()


def fence_polygons(text, box, prefixes=(FENCE_PREFIX,)):
    """[(def path, [lines of one BEGIN_POLYGON..END_POLYGON block])] for fence facades (or polygons under prefixes)
    with a point inside box (lat0, lat1, lon0, lon1)."""
    defs, out, cur = [], [], None
    for line in text.splitlines():
        f = line.split()
        if not f:
            continue
        if f[0] == "POLYGON_DEF":
            defs.append(f[1])
        elif f[0] == "BEGIN_POLYGON":
            d = defs[int(f[1])]
            cur = [d, [line], False] if d.startswith(tuple(prefixes)) else None
        elif cur is not None:
            cur[1].append(line)
            if f[0] == "POLYGON_POINT":
                lon, lat = float(f[1]), float(f[2])
                if box[0] <= lat <= box[1] and box[2] <= lon <= box[3]:
                    cur[2] = True
            elif f[0] == "END_POLYGON":
                if cur[2]:
                    out.append((cur[0], cur[1]))
                cur = None
    return out


def _refit(fences, signs, feet):
    """fences [(def, block lines)] -> (new list, gates made, fences cut)"""
    if not signs and not feet:
        return fences, 0, 0
    lat0 = sum(b[0] for b in signs) / len(signs) if signs else feet[0][0][0]
    lon0 = sum(b[1] for b in signs) / len(signs) if signs else feet[0][0][1]
    m_lat, m_lon = 111132.0, 111320.0 * math.cos(math.radians(lat0))
    xy = lambda la, lo: ((lo - lon0) * m_lon, (la - lat0) * m_lat)
    signs_xy = [xy(*p) for p in signs]
    feet_xy = [[xy(*p) for p in f] for f in feet]
    out, gates, cut = [], 0, 0
    for d, block in fences:
        head = block[0].split()
        if head[3] not in ("2", "3"):            # curved (bezier) fences: copied as they are
            out.append((d, block)); continue
        windings, cur = [], None
        for line in block[1:]:
            f = line.split()
            if f[0] == "BEGIN_WINDING":
                cur = []
            elif f[0] == "POLYGON_POINT" and cur is not None:
                x, y = xy(float(f[2]), float(f[1]))
                cur.append((x, y, int(float(f[3])) if len(f) > 3 else 0))
            elif f[0] == "END_WINDING" and cur is not None:
                windings.append(cur); cur = None
        if len(windings) != 1:
            out.append((d, block)); continue
        pieces, g = fit(windings[0], GATE_WALL.get(d), signs_xy, feet_xy)
        gates += g
        cut += len(pieces) != 1
        for piece in pieces:
            lines = [" ".join(["BEGIN_POLYGON", head[1], head[2], "3"]), "BEGIN_WINDING"]
            for x, y, w in piece:
                lines.append(f"POLYGON_POINT {lon0 + x / m_lon:.9f} {lat0 + y / m_lat:.9f} {w:.9f}")
            lines += ["END_WINDING", "END_POLYGON"]
            out.append((d, lines))
    return out, gates, cut


def without_own(fences, own):
    """The gateway's fences less the stretches the package fences itself: own [(lat, lon)] its fence panels. Whatever runs within OWN_M of
    them goes (KMRY: the gateway's line crossed a car park the author fenced on its other side), the rest of the same fence stays where it is
    LEAST_M long or more (4 km of KMRY's perimeter has no fence of the author's). A curved fence goes or stays whole, by its larger part."""
    if not own:
        return fences
    kx = 111320.0 * math.cos(math.radians(own[0][0]))
    grid = {}
    for la, lo in own:
        grid.setdefault((int(la * 111320 // OWN_M), int(lo * kx // OWN_M)), []).append((la * 111320, lo * kx))

    def near(lo, la):
        y, x = la * 111320, lo * kx; a, b = int(y // OWN_M), int(x // OWN_M)
        return any(math.hypot(y - v, x - u) <= OWN_M for i in (a - 1, a, a + 1) for j in (b - 1, b, b + 1) for v, u in grid.get((i, j), ()))
    size = lambda R: sum(math.hypot((q[0] - p[0]) * kx, (q[1] - p[1]) * 111320) for p, q in zip(R, R[1:]))
    out = []
    for d, block in fences:
        P = [tuple(float(v) for v in f[1:]) for f in (l.split() for l in block) if f and f[0] == "POLYGON_POINT"]
        runs, run, gone = [], [], 0.0
        for p, q in zip(P, P[1:]):
            n = max(1, int(size([p, q]) // 5))
            at = lambda t: (p[0] + (q[0] - p[0]) * t, p[1] + (q[1] - p[1]) * t, *p[2:])        # a stretch's wall is its first point's
            for i in range(n):
                a, b = at(i / n), at((i + 1) / n)
                if near(*at((i + .5) / n)[:2]):
                    gone += size([a, b])
                    if run:
                        runs.append(run); run = []
                else:
                    if not run:
                        run = [a]
                    if len(run) > 1 and i:
                        run.pop()                                 # still on the same straight
                    run.append((*b[:2], *(q[2:] if i == n - 1 else p[2:])))
        if run:
            runs.append(run)
        head = block[0].split() if block else []
        plain = len(head) > 3 and head[3] in ("2", "3") and sum(l.startswith("BEGIN_WINDING") for l in block) == 1
        if not gone:
            out.append((d, block))
        elif not plain:
            if gone < size(P) / 2:
                out.append((d, block))
        else:
            out += [(d, [block[0], "BEGIN_WINDING", *("POLYGON_POINT " + " ".join(f"{v:.9f}" for v in v_) for v_ in R), "END_WINDING", "END_POLYGON"])
                    for R in runs if size(R) >= LEAST_M]
    return out


def add(dsf_path, xplane_root, box, log=print, signs=(), feet=(), own=()):
    """Copy the gateway's fences inside box into dsf_path (one converted tile), with gates at signs and cut at
    building footprints (features()). Returns the count added."""
    tool = dsftool()
    if tool is None or not xplane_root:
        return 0
    dsf_path = Path(dsf_path)
    gw = Path(xplane_root) / "Global Scenery" / "Global Airports" / "Earth nav data" / dsf_path.parent.name / dsf_path.name
    if not gw.is_file() or not dsf_path.is_file():
        return 0
    with tempfile.TemporaryDirectory() as td:
        gtxt, mtxt, out = Path(td) / "gw.txt", Path(td) / "mine.txt", Path(td) / "new.dsf"
        if not (_to_text(tool, gw, gtxt) and _to_text(tool, dsf_path, mtxt)):
            return 0
        fences = without_own(fence_polygons(gtxt.read_text(errors="replace"), box), list(own))
        if not fences:
            return 0
        n_gw = len(fences)
        fences, gates, cut = _refit(fences, list(signs), list(feet))
        lines = mtxt.read_text(errors="replace").splitlines()
        defs = [l.split()[1] for l in lines if l.startswith("POLYGON_DEF ")]
        new_defs = []
        for d, _b in fences:
            if d not in defs and d not in new_defs:
                new_defs.append(d)
        index = {d: i for i, d in enumerate(defs + new_defs)}
        last_def = max((i for i, l in enumerate(lines) if l.startswith(("POLYGON_DEF ", "OBJECT_DEF ",
                                                                         "TERRAIN_DEF ", "NETWORK_DEF ", "RASTER_DEF "))),
                       default=None)
        if last_def is None:
            return 0
        # DSFTool wants every POLYGON_DEF after the OBJECT_DEFs, in index order
        lines[last_def + 1:last_def + 1] = [f"POLYGON_DEF {d}" for d in new_defs]
        for d, block in fences:
            f = block[0].split()
            lines.append(" ".join(["BEGIN_POLYGON", str(index[d])] + f[2:]))
            lines += block[1:]
        mtxt.write_text("\n".join(lines) + "\n")
        r = subprocess.run([tool, "--text2dsf", str(mtxt), str(out)], capture_output=True, text=True)
        if r.returncode != 0 or not out.is_file() or out.stat().st_size == 0:
            log(f"Gateway fences not added to {dsf_path.name} (DSFTool: {(r.stderr or r.stdout).strip()[-300:]}).", "warning")
            return 0
        shutil.copyfile(out, dsf_path)
    log(f"{n_gw} fence(s) from the X-Plane gateway airport added to {dsf_path.name}"
        + (f" ({gates} gate(s) under the package's {len(signs)} gate sign(s)"
           f"; {len(fences)} fence piece(s) after stopping at building walls)" if signs or feet else "") + ".", "info")
    return len(fences)


def append_polygons(dsf_path, polys, log=print, what="Facades"):
    """Add facade chains to a built DSF tile: polys [(def path, height param, [(lat, lon, wall), ...])],
    or forests: [(def path, density, [(lat, lon), ...])].
    Returns the count added (0 when DSFTool is missing or the tile can't be rewritten)."""
    tool = dsftool()
    dsf_path = Path(dsf_path)
    if tool is None or not polys or not dsf_path.is_file():
        return 0
    with tempfile.TemporaryDirectory() as td:
        mtxt, out = Path(td) / "mine.txt", Path(td) / "new.dsf"
        if not _to_text(tool, dsf_path, mtxt):
            return 0
        lines = mtxt.read_text(errors="replace").splitlines()
        defs = [l.split()[1] for l in lines if l.startswith("POLYGON_DEF ")]
        new_defs = [d for d in dict.fromkeys(p[0] for p in polys) if d not in defs]
        index = {d: i for i, d in enumerate(defs + new_defs)}
        last_def = max((i for i, l in enumerate(lines) if l.startswith(("POLYGON_DEF ", "OBJECT_DEF ", "TERRAIN_DEF ",
                                                                         "NETWORK_DEF ", "RASTER_DEF "))), default=None)
        if last_def is None:
            return 0
        lines[last_def + 1:last_def + 1] = [f"POLYGON_DEF {d}" for d in new_defs]
        for d, param, pts in polys:
            lines += [f"BEGIN_POLYGON {index[d]} {int(param)} {len(pts[0])}", "BEGIN_WINDING"]
            lines += [" ".join([f"POLYGON_POINT {lo:.9f} {la:.9f}"] + [f"{w:.9f}" for w in rest]) for la, lo, *rest in pts]
            lines += ["END_WINDING", "END_POLYGON"]
        mtxt.write_text("\n".join(lines) + "\n")
        r = subprocess.run([tool, "--text2dsf", str(mtxt), str(out)], capture_output=True, text=True)
        if r.returncode != 0 or not out.is_file() or out.stat().st_size == 0:
            log(f"{what} not added to {dsf_path.name} (DSFTool: {(r.stderr or r.stdout).strip()[-300:]}).", "warning")
            return 0
        shutil.copyfile(out, dsf_path)
    return len(polys)


def add_markings(dsf_path, xplane_root, box, log=print):
    """Copy the gateway's draped ground markings (MARKING_PREFIXES) inside box into dsf_path as they are.
    Returns the count added."""
    tool = dsftool()
    if tool is None or not xplane_root:
        return 0
    dsf_path = Path(dsf_path)
    gw = Path(xplane_root) / "Global Scenery" / "Global Airports" / "Earth nav data" / dsf_path.parent.name / dsf_path.name
    if not gw.is_file() or not dsf_path.is_file():
        return 0
    with tempfile.TemporaryDirectory() as td:
        gtxt, mtxt, out = Path(td) / "gw.txt", Path(td) / "mine.txt", Path(td) / "new.dsf"
        if not (_to_text(tool, gw, gtxt) and _to_text(tool, dsf_path, mtxt)):
            return 0
        marks = fence_polygons(gtxt.read_text(errors="replace"), box, MARKING_PREFIXES)
        if not marks:
            return 0
        lines = mtxt.read_text(errors="replace").splitlines()
        defs = [l.split()[1] for l in lines if l.startswith("POLYGON_DEF ")]
        new_defs = [d for d in dict.fromkeys(d for d, _b in marks) if d not in defs]
        index = {d: i for i, d in enumerate(defs + new_defs)}
        last_def = max((i for i, l in enumerate(lines) if l.startswith(("POLYGON_DEF ", "OBJECT_DEF ", "TERRAIN_DEF ",
                                                                         "NETWORK_DEF ", "RASTER_DEF "))), default=None)
        if last_def is None:
            return 0
        lines[last_def + 1:last_def + 1] = [f"POLYGON_DEF {d}" for d in new_defs]
        for d, block in marks:
            head = block[0].split()
            head[1] = str(index[d])
            lines.append(" ".join(head))
            lines += block[1:]
        mtxt.write_text("\n".join(lines) + "\n")
        r = subprocess.run([tool, "--text2dsf", str(mtxt), str(out)], capture_output=True, text=True)
        if r.returncode != 0 or not out.is_file() or out.stat().st_size == 0:
            log(f"Gateway markings not added to {dsf_path.name} (DSFTool: {(r.stderr or r.stdout).strip()[-300:]}).",
                "warning")
            return 0
        shutil.copyfile(out, dsf_path)
    log(f"{len(marks)} painted ground marking(s) (stand numbers, location signs) from the X-Plane gateway airport "
        f"added to {dsf_path.name}.", "info")
    return len(marks)
