"""A complete apt.dat airport built from the package's own BGL airport record.

Input is an airport_layout.AirportLayout (decoded from the MSFS package);
output is the list of apt.dat rows for one airport, ready for
apt_dat.write_airport_lines. Everything X-Plane needs to operate the
airport comes from MSFS: runway ends, displaced thresholds, approach
lighting, VASI/PAPI, frequencies, taxiway signs, windsocks, the ATC taxi
network (with runway edges, taxiway names, width classes and hot zones),
and the ramp starts with their heading, type, size class and airlines.

The VISUAL ground stays this project's own: runways and apron polygons are
written with surface 15 (transparent) by default, so the converted MSFS
pavement drawn as draped geometry is what shows, while X-Plane still gets
the hard surface and the lights. `runway_surface="native"` draws real
X-Plane runways with markings instead, for packages that ship no runway
geometry of their own; `painted_lines=True` adds the MSFS painted-line
records as apt.dat lines (off by default -- packages whose draped models
already carry their markings would show them twice).

A matched stock Global Airports block, when there is one, contributes what
MSFS has no equivalent for: ATC runway-use flows, airport metadata (city,
country, IATA code...), the rotating beacon, and ground-vehicle routes when
the package defines none.
"""

import math
import re
from collections import deque

import numpy as np

import apt_dat
import size_codes
from airport_layout import is_aircraft_stand
from geo_transform import metres_per_degree

TRANSPARENT = 15
FEET_PER_M = 3.2808399

# MSFS surface code -> X-Plane surface code.
_SURFACE = {
    0x00: 2, 0x03: 2, 0x10: 2, 0x12: 2, 0x14: 2,  # concrete, cement, steel mats, brick, planks
    0x04: 1, 0x0F: 1, 0x11: 1, 0x13: 1, 0x17: 1,  # asphalt, oil-treated, bituminous, macadam, tarmac
    0x01: 3,  # grass
    0x07: 4, 0x0C: 4, 0x0D: 4, 0x15: 4, 0x16: 4,  # clay, dirt, coral, sand, shale
    0x0E: 5,  # gravel
    0x08: 12, 0x09: 12,  # snow, ice -> dry lakebed is the nearest "white" X-Plane has
    0x02: 13,  # water
    0x3F: TRANSPARENT,
}
_WATER = 0x02

# MSFS approach lighting system -> apt.dat code.
_PRECISION_ALS = (1, 2, 3, 4, 5, 8)  # X-Plane ALSF-I/II, Calvert I/II, SSALR, MALSR
_ALS = {1: 11, 2: 9, 3: 8, 4: 6, 5: 5, 6: 1, 7: 2, 8: 12, 9: 3, 10: 4, 11: 10, 12: 7, 13: 7, 14: 7}

# MSFS COM type -> apt.dat 8.33 kHz frequency row.
_FREQ_ROW = {1: 1050, 12: 1050, 13: 1050, 2: 1051, 3: 1051, 4: 1051, 7: 1052, 14: 1052, 15: 1052,
             5: 1053, 6: 1054, 8: 1055, 9: 1056}

# MSFS parking types.
_GATES = (0x08, 0x09, 0x0A, 0x0F, 0x10)
_CARGO = (0x05, 0x06)
_MILITARY = (0x06, 0x07)

# MSFS painted-line style index -> (apt.dat line code, light code when lit).
_PAINTED = {
    # The style index as MSFS 2024 packages store it. It is not the SDK
    # docs' table order (that page is alphabetical): at KMFR, 2 traces every taxiway edge, 3 the white
    # service-road and helipad lines, 19 (lit) the runway holds 79 m off the
    # centre line, and 12 the enhanced centre lines into them. 11..20 match
    # the SDK table; 1..4 are its edge styles (dashed, solid, service solid,
    # service dashed, checked against the package's own screenshots).
    # 5, 6, 9, 10 from KSLC, KRNO, KRDU and CYYJ (2026-12-21): 5 and 6 cross the taxiways 60-112 m off the runway beside the
    # runway signs, the runway right of all 116 lines of style 5 and left of all 37 of style 6; 9 lies at KSLC's ILS signs;
    # 10 is the wide yellow line of taxiway centres and stand lead-ins (KSLC 1557 of them).
    0: (1, 101), 8: (1, 101), 10: (1, 101), 12: (1, 101),  # centre lines
    1: (9, 102),  # dashed edge
    2: (3, 102), 15: (3, 102), 16: (3, 102),  # solid edge
    3: (20, 0), 13: (20, 0),  # white solid (3: service-road edges and helipad circles, solid in MSFS)
    4: (22, 0), 7: (22, 0),  # white broken (4: service-road centre lines, dashed in MSFS)
    5: (4, 103), 6: (4, 103), 19: (4, 103), 20: (4, 103),  # runway hold short
    9: (6, 105),  # ILS hold short
    11: (2, 0), 14: (2, 0),  # non-movement boundary
    18: (30, 0), 17: (32, 0),  # red
}
# drawn the other way round: X-Plane has the runway left of a hold line (4545 of 4717 in its own airports), as 6 and 19 do
_PAINTED_REVERSED = (5, 14, 20)
_DASHED = (1, 4, 7, 17)
# a line the package paints with its own texture: {what it shows: (solid, dashed) line code}
_LOOKS = {"yellow": (1, 2), "white": (20, 22), "red": (30, 32)}
_PLAIN_STYLES = (0, 1, 2, 3, 4, 7, 8, 10, 12, 13, 15, 16, 17, 18)     # not the holds and boundaries


# X-Plane's plain single yellow line. Where none of these show in the sim, another scenery pack replaces the library line:
# KLGB (Skyline Simulations) did so at every airport, with a damaged file (confirmed by the owner 2026-12-22).
_CENTRE_LINE = 1


def _line_code(pl):
    """(apt.dat line code, light code when lit) of a painted line, or None"""
    code = _PAINTED.get(pl.style)
    if code is None or pl.look == "seam":            # a joint or curb: ground_materials draws its texture
        return None
    line, light = code
    if pl.look in _LOOKS and pl.style in _PLAIN_STYLES and not (pl.look == "yellow" and line in _YELLOW_LINES):
        line = _LOOKS[pl.look][pl.style in _DASHED]
        light = light if pl.look == "yellow" else 0
    if line < 15 and pl.outline:
        line += 50                                   # the same line with a black border
    return line, light

_UNSIZED = "taxiway_"               # a route until size_codes gives it a letter
# A taxi edge further than this from a runway's centreline is never in its hot zone.
_HOT_ZONE_BAND_M = 150.0


# --- geometry -----------------------------------------------------------------


class _Plane:
    """Local east/north metres around a reference point (WGS84 scale)."""

    def __init__(self, lat, lon):
        self.lat, self.lon = lat, lon
        self.m_lat, self.m_lon = metres_per_degree(lat)

    def xy(self, lat, lon):
        return (lon - self.lon) * self.m_lon, (lat - self.lat) * self.m_lat

    def latlon(self, x, y):
        return self.lat + y / self.m_lat, self.lon + x / self.m_lon


def _move(lat, lon, bearing_deg, dist_m):
    m_lat, m_lon = metres_per_degree(lat)
    b = math.radians(bearing_deg)
    return lat + dist_m * math.cos(b) / m_lat, lon + dist_m * math.sin(b) / m_lon


def runway_ends(rw):
    """(primary, secondary) threshold positions. MSFS stores the centre,
    true heading and length; the primary end is the one the heading points
    away from."""
    half = rw.length_m / 2.0
    return _move(rw.lat, rw.lon, rw.heading_true + 180.0, half), _move(rw.lat, rw.lon, rw.heading_true, half)


FULL_LENGTH_MIN_M = 30.0
FULL_LENGTH_TOL_M = 15.0


def full_length_runways(layout, stock_block, log=lambda *_a: None):
    """Some packages record a runway only from landing threshold to landing threshold, and the pavement before it as overrun (KMSP
    04/22: 678 and 430 m) or not at all (NZAA 05R), though they paint the arrows of a displaced threshold there. X-Plane's row 100
    takes the full length with the thresholds displaced (owner 2026-12-29). An end moves out to X-Plane's own runway end where that
    runway's landing threshold lies on the package's end; the landing threshold stays the package's. A taxi path or an overrun past
    the end alone says nothing (NZWN, LIRF 25, KMSP 12R). Returns [(end name, metres)]."""
    plane, out, stock = _Plane(layout.lat, layout.lon), [], {}
    for line in _stock_rows(stock_block, {"100"}):
        f = line.split()
        try:
            ends = {_norm_rwy(f[k]): (plane.xy(float(f[k + 1]), float(f[k + 2])), float(f[k + 3])) for k in (8, 17)}
        except (IndexError, ValueError):
            continue
        stock[frozenset(ends)] = ends
    for rw in layout.runways:
        ends = stock.get(frozenset(_norm_rwy(e.name) for e in (rw.primary, rw.secondary)))
        if not ends or rw.surface == _WATER or not rw.length_m > 1.0:
            continue
        p, s = (plane.xy(*q) for q in runway_ends(rw))
        more = []
        for end, own, far in ((rw.primary, p, s), (rw.secondary, s, p)):
            (x, y), displaced = ends[_norm_rwy(end.name)]
            length = math.dist(own, far)
            ux, uy = (own[0] - far[0]) / length, (own[1] - far[1]) / length
            ext, aside = (x - own[0]) * ux + (y - own[1]) * uy, abs((x - own[0]) * uy - (y - own[1]) * ux)
            more.append(ext if not end.displaced_m and ext >= FULL_LENGTH_MIN_M and aside <= FULL_LENGTH_TOL_M
                        and abs(displaced - ext) <= FULL_LENGTH_TOL_M else 0.0)
        if not any(more):
            continue
        shift = (more[1] - more[0]) / 2.0                                          # of the middle, towards the secondary end
        rw.lat, rw.lon = _move(rw.lat, rw.lon, rw.heading_true, shift)
        rw.length_m += sum(more)
        for end, ext, towards in ((rw.primary, more[0], -shift), (rw.secondary, more[1], shift)):
            for v in end.vasi:
                v.bias_z -= towards                                                # measured from the middle, which has moved
            if ext:
                end.displaced_m = ext
                end.overrun_m, end.blast_pad_m = max(end.overrun_m - ext, 0.0), max(end.blast_pad_m - ext, 0.0)
                out.append((end.name, ext))
                log(f"Runway {end.name}: {ext:.0f} m longer than the package records, with that much displaced threshold, as X-Plane's own "
                    "airport has it.", "info")
    return out


def _dist_to_segment(p, a, b):
    dx, dy = b[0] - a[0], b[1] - a[1]
    l2 = dx * dx + dy * dy
    t = 0.0 if l2 < 1e-9 else max(0.0, min(1.0, ((p[0] - a[0]) * dx + (p[1] - a[1]) * dy) / l2))
    return math.hypot(p[0] - a[0] - t * dx, p[1] - a[1] - t * dy)


def _convex_hull(points):
    pts = sorted(set(points))
    if len(pts) < 3:
        return []

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    lower, upper = [], []
    for p in pts:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], p) <= 0:
            lower.pop()
        lower.append(p)
    for p in reversed(pts):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], p) <= 0:
            upper.pop()
        upper.append(p)
    hull = lower[:-1] + upper[:-1]
    return hull if len(hull) >= 3 else []


def _token(s, fallback):
    t = "".join(c for c in str(s) if not c.isspace())
    return t or fallback


def _text(s):
    return " ".join(str(s).split())


# --- signs -----------------------------------------------------------------------

_SIGN_GLYPHS = {">": "{^r}", "<": "{^l}", "^": "{^u}", "v": "{^d}", "'": "{^ru}", "`": "{^lu}",
                "/": "{^ld}", "\\": "{^rd}", "_": "_", " ": "_", "|": "|", "-": "-"}
_SIGN_COLOURS = {"l": "{@L}", "d": "{@Y}", "i": "{@Y}", "u": "{@Y}", "m": "{@R}", "r": "{@R}"}


def translate_sign(label):
    """MSFS sign label -> X-Plane sign text, or None if it can't be drawn.
    MSFS: a lower-case letter picks the panel colour for what follows
    (l location, d/i/u direction or information, m/r mandatory), brackets
    draw a border, punctuation draws arrows. X-Plane: {@L} {@Y} {@R} pick
    the colour (a colour change starts a new panel), {^r} etc. are arrows,
    borders are automatic -- so brackets are dropped."""
    out = []
    pending = None
    glyphs = 0
    for c in label:
        if c in _SIGN_COLOURS:
            pending = _SIGN_COLOURS[c]
            continue
        if c in "[]":
            continue
        if c.isupper() or c.isdigit():
            glyph = c
        elif c in _SIGN_GLYPHS:
            glyph = _SIGN_GLYPHS[c]
        else:
            return None
        if pending and (not out or out[-1] != pending):
            out.append(pending)
        pending = None
        out.append(glyph)
        glyphs += 1
    if not glyphs:
        return None
    if not out[0].startswith("{@"):
        out.insert(0, "{@Y}")
    return "".join(out)


# --- the airport ------------------------------------------------------------------


def _stock_rows(stock_block, codes):
    return [line for line in (stock_block or []) if line.split(None, 1)[:1] and line.split(None, 1)[0] in codes]


def _airport_name(layout, stock_block, ident):
    """The airport's name. MSFS 2024 packages may store only a key into the simulator's own translations there
    ('TT:AIRPORT.KPDX.name', Flightbeam KPDX; the package holds no text for it), which X-Plane showed as it stands (owner
    2026-12-18). Such a key counts as no name: X-Plane's own name for the airport is used, else its identifier."""
    name = _text(layout.name or "")
    if name and not re.match(r"TT:", name, re.I):
        return name
    head = next((line.split() for line in (stock_block or []) if line.split()[:1] in (["1"], ["16"], ["17"])), [])
    return _text(" ".join(head[5:])) or ident


def _header(layout, stock_block):
    water = [rw for rw in layout.runways if rw.surface == _WATER]
    if not layout.runways and layout.helipads:
        kind = 17
    elif layout.runways and len(water) == len(layout.runways):
        kind = 16
    else:
        kind = 1
    ident = layout.ident
    stock_head = next((line.split() for line in (stock_block or []) if line.split()[:1] in (["1"], ["16"], ["17"])), None)
    if stock_head and len(stock_head) >= 5:
        ident = ident or stock_head[4]
    ident = _token(ident, "XXXX")
    has_tower = 1 if layout.tower else 0
    return [f"{kind} {round(layout.alt_m * FEET_PER_M)} {has_tower} 0 {ident} {_airport_name(layout, stock_block, ident)}"], ident, kind


def _metadata(layout, stock_block, ident, flatten):
    meta = {}
    for line in _stock_rows(stock_block, {"1302"}):
        parts = line.split(None, 2)
        if len(parts) >= 2:
            meta[parts[1]] = parts[2] if len(parts) > 2 else ""
    # flatten 1 levels the terrain inside the airport boundary (row 130),
    # which is what MSFS does under its airports. Off unless asked for: a
    # stock block's own flatten is dropped too, so X-Plane's terrain is
    # kept (models are fitted onto it instead, ground_grid.py).
    meta.pop("flatten", None)
    if flatten:
        meta["flatten"] = "1"
    if len(ident) == 4 and ident.isalpha() and ident.isupper():
        meta["icao_code"] = ident
    meta["datum_lat"] = f"{layout.lat:.6f}"
    meta["datum_lon"] = f"{layout.lon:.6f}"
    if len(layout.region) == 2 and "region_code" not in meta:
        meta["region_code"] = layout.region
    return [f"1302 {k} {v}".rstrip() for k, v in meta.items()]


def _marking_code(flags):
    alternate = bool(flags & ((1 << 13) | (1 << 14) | (1 << 15)))
    if flags & (1 << 6):  # precision
        return 7 if alternate else 3
    if flags & ((1 << 3) | (1 << 2)):  # touchdown / fixed distance
        return 6 if alternate else 2
    if flags & ((1 << 1) | (1 << 5) | (1 << 0) | (1 << 4)):  # threshold / ident / edges / dashes
        return 1
    return 0


_SHOULDER_BIT = 1 << 7                               # edge pavement: says nothing about paint
_THRESHOLD_AND_NUMBER = (1 << 1) | (1 << 5)


def _end_marks(rw):
    """The marking code of each runway end by the package's record, whoever paints it.
    fork: MSFS 2024 records (KMFR, Jetbeam KPHX) leave every marking flag clear, and the sim still paints the runway's standard
    markings, which no package draws itself: precision where the end has a precision approach light system, non-precision
    otherwise (the edge pavement bit alone is no marking)"""
    if rw.marking_flags & ~_SHOULDER_BIT:
        return (_marking_code(rw.marking_flags),) * 2
    return tuple(3 if _ALS.get(end.approach_system, 0) in _PRECISION_ALS else 2 for end in (rw.primary, rw.secondary))


def runway_facts(layout, stock_block=None):
    """[{ends, width_m, recorded_width_m, markings: [code, code], from: 'xplane' or 'package'}] for XPTerrainBuilder to size runways by
    (msfs_terrain.geojson). Row 100 alone can mislead it: some records count the shoulders in the width (KMSP: 81 m for 61 m), and a runway whose
    paint the package draws itself is written with no markings, which hides its precision approach. X-Plane's own row for the same
    runway answers where there is one."""
    plane = _Plane(layout.lat, layout.lon)
    known = size_codes.Stock(stock_block, plane.xy, _norm_rwy).runways
    out = []
    for rw in layout.runways:
        if rw.surface == _WATER or not (rw.length_m > 1.0 and rw.width_m > 0.0):
            continue
        names = [rw.primary.name, rw.secondary.name]
        width, marks, source = rw.width_m, list(_end_marks(rw)), "package"
        row = known.get(frozenset(map(_norm_rwy, names)))
        if row and all(math.dist(row[1][_norm_rwy(n)][0], plane.xy(*pos)) < 400.0 for n, pos in zip(names, runway_ends(rw))):
            width, marks, source = row[0], [row[1][_norm_rwy(n)][1] for n in names], "xplane"
        out.append({"ends": names, "width_m": round(width, 2), "recorded_width_m": round(rw.width_m, 2), "markings": marks, "from": source})
    return out


def _sizes(layout, stock_block):
    """(what X-Plane's own airport says of sizes, the largest letter to guess, [(letter, source)] of each parking)"""
    plane = _Plane(layout.lat, layout.lon)
    stock = size_codes.Stock(stock_block, plane.xy, _norm_rwy)
    cap = size_codes.runway_letter(max((r["width_m"] for r in runway_facts(layout, stock_block)), default=math.inf))
    ours = [k for k, p in enumerate(layout.parkings) if is_aircraft_stand(p.kind)]
    got = size_codes.stand_sizes([(plane.xy(layout.parkings[k].lat, layout.parkings[k].lon), layout.parkings[k].radius_m) for k in ours], stock, cap)
    return stock, cap, dict(zip(ours, got))


def runway_paint_twice(layout, is_decal):
    """ids of the aprons that are the package's own threshold stripes and runway numbers, on runways whose record asks the
    sim for other markings but not for those two (KSLC 14/32). X-Plane's marking codes always include both, so the
    package's would lie beside X-Plane's."""
    out = set()
    for rw in layout.runways:
        paint = rw.marking_flags & ~_SHOULDER_BIT
        if not paint or paint & _THRESHOLD_AND_NUMBER or not (rw.length_m > 1.0 and rw.width_m > 0.0):
            continue
        plane, h = _Plane(rw.lat, rw.lon), math.radians(rw.heading_true)
        s, c = math.sin(h), math.cos(h)
        for poly in layout.aprons:
            at = [(x * s + y * c, x * c - y * s) for x, y in (plane.xy(*v) for v in poly.vertices)]
            if not at:
                continue
            along, across = [a for a, _ in at], [b for _, b in at]
            wide = max(across) - min(across)
            if (abs(max(across) + min(across)) < 6.0 and 0.35 * rw.width_m < wide <= 1.05 * rw.width_m
                    and max(along) - min(along) < 70.0
                    and min(abs(a) for a in along) > rw.length_m / 2.0 - 130.0
                    and max(abs(a) for a in along) < rw.length_m / 2.0 + 5.0 and is_decal(poly)):
                out.add(id(poly))
    return out


def _stock_surface(rw):
    import ground_materials
    return ground_materials.STOCK_SURFACE.get(getattr(rw, "material", ""))


def _runway_rows(layout, transparent, report, markings=True, mesh_surface=None):
    rows, lights = [], []
    for rw in layout.runways:
        if not (rw.length_m > 1.0 and rw.width_m > 0.0):
            continue
        p, s = runway_ends(rw)
        if rw.surface == _WATER:
            rows.append(f"101 {rw.width_m:.2f} 1 {rw.primary.name} {p[0]:.8f} {p[1]:.8f} "
                        f"{rw.secondary.name} {s[0]:.8f} {s[1]:.8f}")
            report["water runways"] = report.get("water runways", 0) + 1
            continue
        surface = TRANSPARENT if transparent else _SURFACE.get(rw.surface, 1)
        if not transparent and getattr(rw, "material", ""):
            import ground_materials  # fork: MSFS 2024 runways take their look from a stock material (KMFR: asphalt)
            surface = ground_materials.STOCK_SURFACE.get(rw.material, surface)
            if surface == 1 and len(getattr(rw, "tint", ())) == 4 and rw.tint[3]:
                b_, g_, r_ = rw.tint[:3]
                surface = ground_materials.asphalt_shade(0.2126 * r_ + 0.7152 * g_ + 0.0722 * b_)
        if not transparent and mesh_surface is not None and not _stock_surface(rw):
            # fork: a material of the package's own says nothing here, and the record's surface is then often 0, "concrete"; the
            # package's mesh ground lies over it in MSFS (EFHK: three asphalt runways came out pale, their paint hard to read)
            surface = mesh_surface(_runway_quad(rw)) or surface
        bare = transparent or not markings or getattr(rw, "painted", False)
        shoulder = 0 if transparent or not (rw.marking_flags & (1 << 7)) else (2 if surface == 2 else 1)
        row = (f"100 {rw.width_m:.2f} {surface} {shoulder} 0.25 {1 if rw.centre_lights else 0} "
               f"{min(rw.edge_lights, 3)} 0")
        for end, pos, mark in zip((rw.primary, rw.secondary), (p, s), (0, 0) if bare else _end_marks(rw)):
            row += (f" {end.name} {pos[0]:.8f} {pos[1]:.8f} {min(end.displaced_m, rw.length_m * 0.9):.2f} "
                    f"{max(end.blast_pad_m, end.overrun_m):.2f} "
                    f"{mark} "
                    f"{_ALS.get(end.approach_system, 0)} "
                    f"{1 if end.touchdown_lights else 0} {1 if end.reil else 0}")
        rows.append(row)
        report["runways"] = report.get("runways", 0) + 1

        # VASI/PAPI: one row per unit, beside the touchdown zone, facing the approach.
        for end, pos, landing in ((rw.primary, p, rw.heading_true), (rw.secondary, s, rw.heading_true + 180.0)):
            threshold = _move(pos[0], pos[1], landing, end.displaced_m)
            for v in end.vasi:
                if v.kind in (7, 8, 12, 13):
                    code = 2 if v.side == "L" else 3
                elif v.kind == 9:
                    code = 5
                elif 1 <= v.kind <= 11:
                    code = 1
                else:
                    continue
                # MSFS measures bias_z from the middle of the runway (KPDX, KSLC, KDFW: that puts every unit 150 to 420 m past
                # its threshold; read as the distance from the threshold they stood up to 1,400 m down the runway)
                along = rw.length_m / 2.0 - v.bias_z - end.displaced_m
                along = along if 30.0 <= along <= 1000.0 else 300.0
                lateral = abs(v.bias_x) if rw.width_m / 2.0 < abs(v.bias_x) < 200.0 else rw.width_m / 2.0 + 15.0
                at = _move(*threshold, landing, along)
                at = _move(*at, landing + (-90.0 if v.side == "L" else 90.0), lateral)
                lights.append(f"21 {at[0]:.8f} {at[1]:.8f} {code} {landing % 360.0:.2f} {v.pitch:.2f} "
                              f"{end.name} {'PAPI' if code in (2, 3) else 'VASI'}")
                report["glideslope indicators"] = report.get("glideslope indicators", 0) + 1
    for i, h in enumerate(layout.helipads):
        if h.length_m <= 0 or h.width_m <= 0:
            continue
        surface = TRANSPARENT if (transparent or h.transparent) else _SURFACE.get(h.surface, 2)
        rows.append(f"102 H{i + 1} {h.lat:.8f} {h.lon:.8f} {h.heading % 360.0:.2f} {h.length_m:.2f} "
                    f"{h.width_m:.2f} {surface} 0 0 0.25 0")
        report["helipads"] = report.get("helipads", 0) + 1
    return rows, lights


def _linear_feature(name, points, line, light, closed=False):
    """One 120 feature. Node style tokens: the line code then the light
    code; a light-only node carries just the light code (the form this
    project already uses for lights kept from stock blocks)."""
    if len(points) < 2:
        return []
    rows = [f"120 {_text(name) or 'line'}"]
    styles = " ".join(str(c) for c in ((line, light) if line else (light,) if light else ()))
    for i, (lat, lon) in enumerate(points):
        last = i == len(points) - 1
        if last and not closed:
            rows.append(f"115 {lat:.8f} {lon:.8f}")
        else:
            code = 113 if (last and closed) else 111
            rows.append(f"{code} {lat:.8f} {lon:.8f} {styles}".rstrip())
    return rows


def _closed(vertices):
    if len(vertices) >= 4:
        a, b = vertices[0], vertices[-1]
        if abs(a[0] - b[0]) < 1e-9 and abs(a[1] - b[1]) < 1e-9:
            return vertices[:-1], True
    return vertices, False


def _counter_clockwise(vertices):
    """[(lat, lon), ...] as an outer ring wound counter-clockwise seen from
    above, which apt.dat requires of pavement and boundary rings (WED:
    "Taxiway ... is wound clock wise"). MSFS keeps apron outlines in
    either direction."""
    area = 0.0
    n = len(vertices)
    for i in range(n):
        lat0, lon0 = vertices[i]
        lat1, lon1 = vertices[(i + 1) % n]
        area += lon0 * lat1 - lon1 * lat0
    return list(reversed(vertices)) if area < 0 else list(vertices)



_CENTRE_STYLES = (0, 8, 10, 12)  # painted styles that are taxiway centre lines


def _point_seg_dist(px, py, ax, ay, bx, by):
    dx, dy = bx - ax, by - ay
    l2 = dx * dx + dy * dy
    t = 0.0 if l2 < 1e-9 else max(0.0, min(1.0, ((px - ax) * dx + (py - ay) * dy) / l2))
    return math.hypot(px - (ax + t * dx), py - (ay + t * dy))


def _path_centre_lines(layout, plane, report, also=(), tol=3.0):
    """Taxi paths flagged for a centre line: MSFS paints those itself, so
    packages carry no painted line for them (KMFR: 125 such paths, most of
    the taxiways). Written as yellow centre lines (lit where the path's
    centre lights are on), except where a painted centre line already runs
    along the path."""
    painted = []
    for pl in layout.painted_lines:
        if pl.style in _CENTRE_STYLES:
            xy = [plane.xy(*v) for v in pl.vertices]
            painted += list(zip(xy, xy[1:]))
    for poly in also:  # the gateway's lines, where its markings are adopted
        painted += list(zip(poly, poly[1:]))
    nodes = layout.taxi_nodes
    rows = []
    for p in layout.taxi_paths:
        if not p.centre_line or p.kind not in (1, 3, 4):
            continue
        a, b = p.start, layout.path_end_node(p)
        if a >= len(nodes) or b >= len(nodes) or a == b:
            continue
        xa, ya = plane.xy(*nodes[a])
        xb, yb = plane.xy(*nodes[b])
        length = math.hypot(xb - xa, yb - ya)
        if length < 1.0:
            continue
        samples = [(xa + (xb - xa) * f, ya + (yb - ya) * f) for f in (0.25, 0.5, 0.75)]
        covered = sum(1 for (x, y) in samples
                      if any(_point_seg_dist(x, y, *s0, *s1) <= tol for s0, s1 in painted))
        if covered >= 2:
            report["centre lines already painted"] = report.get("centre lines already painted", 0) + 1
            continue
        rows += _linear_feature(p.name or "Taxiway centre line", [nodes[a], nodes[b]], _CENTRE_LINE, 101 if p.centre_lit else 0)
        report["taxi path centre lines"] = report.get("taxi path centre lines", 0) + 1
    return rows


# Yellow taxiway marking codes (plain and black-bordered): centre lines, edges, hold shorts, ILS areas, boundaries.
_YELLOW_LINES = set(range(1, 15)) | set(range(51, 65))


def _stock_line_features(stock_block):
    """The stock block's 120 line features: [(rows, [(lat, lon)...], codes)]."""
    feats, cur = [], None
    for line in stock_block or []:
        parts = line.split()
        if not parts:
            continue
        if parts[0] == "120":
            cur = ([line], [], set())
            feats.append(cur)
            continue
        if cur is None:
            continue
        if parts[0] in ("111", "112", "113", "114", "115", "116"):
            cur[0].append(line)
            cur[1].append((float(parts[1]), float(parts[2])))
            k = 5 if parts[0] in ("112", "114", "116") else 3
            cur[2].update(int(t) for t in parts[k:] if t.isdigit() and int(t) < 100)
            if parts[0] in ("113", "114", "115", "116"):
                cur = None
        else:
            cur = None
    return feats


def _stock_pavement_edges(stock_block):
    """The stock block's painted pavement edges (line codes on 110 boundary nodes: KMFR's Gateway draws its taxiway
    edge lines that way) as standalone line features: [(rows, [(lat, lon)...], codes)], one per run of nodes with the
    same yellow codes. A node's codes paint the side that starts at it."""
    rings, cur, in_pave = [], None, False
    for line in stock_block or []:
        f = line.split()
        if not f:
            continue
        if f[0] in ("110", "120", "130"):
            in_pave, cur = f[0] == "110", None
            continue
        if not in_pave or f[0] not in ("111", "112", "113", "114", "115", "116"):
            in_pave = in_pave and f[0] in ("111", "112", "113", "114", "115", "116")
            continue
        bez = f[0] in ("112", "114", "116")
        k = 5 if bez else 3
        node = (float(f[1]), float(f[2]), (float(f[3]), float(f[4])) if bez else None,
                frozenset(int(t) for t in f[k:] if t.isdigit() and int(t) in _YELLOW_LINES))
        if cur is None:
            cur = []
            rings.append(cur)
        cur.append(node)
        if f[0] in ("113", "114", "115", "116"):
            cur = None
    feats = []
    for ring in rings:
        n = len(ring)
        if n < 2:
            continue
        start = next((i for i in range(n) if ring[i][3] != ring[i - 1][3]), 0 if ring[0][3] else None)
        if start is None:
            continue
        i = 0
        while i < n:
            codes = ring[(start + i) % n][3]
            j = i
            while j + 1 < n and ring[(start + j + 1) % n][3] == codes:
                j += 1
            if codes:
                run = [ring[(start + t) % n] for t in range(i, j + 2)]   # through the node that ends the last side
                rows, pts = ["120 Taxiway edge"], []
                for t, (la, lo, h, _c) in enumerate(run):
                    last = t == len(run) - 1
                    tail = "" if last else " " + " ".join(str(c) for c in sorted(codes))
                    if h:
                        rows.append(f"{116 if last else 112} {la:.9f} {lo:.9f} {h[0]:.9f} {h[1]:.9f}{tail}")
                    else:
                        rows.append(f"{115 if last else 111} {la:.9f} {lo:.9f}{tail}")
                    pts.append((la, lo))
                feats.append((rows, pts, set(codes)))
            i = j + 1
    return feats


def _stock_runways_match(layout, stock_block, tol_m=60.0):
    """The stock block's runways are this layout's (same ends within tol_m), so its markings fit."""
    ends = []
    for line in _stock_rows(stock_block, {"100"}):
        f = line.split()
        ends.append({(_norm_rwy(f[8]), float(f[9]), float(f[10])), (_norm_rwy(f[17]), float(f[18]), float(f[19]))})
    if not ends or len(ends) != len([rw for rw in layout.runways if rw.surface != _WATER]):
        return False
    plane = _Plane(layout.lat, layout.lon)
    stock = {n: plane.xy(la, lo) for e in ends for n, la, lo in e}
    for rw in layout.runways:
        if rw.surface == _WATER:
            continue
        for end, pos in zip((rw.primary, rw.secondary), runway_ends(rw)):
            xy = stock.get(_norm_rwy(end.name))
            if xy is None or math.dist(xy, plane.xy(*pos)) > tol_m:
                return False
    return True


OWN_LINES_SHARE = 0.5


def _paints_own_taxi_lines(layout, plane, tol=2.0):
    """The package paints yellow lines of its own along at least OWN_LINES_SHARE of its taxi paths. KSLC, KRNO, KRDU, KMRY, KPVD, CYYJ and
    HECA do on 80 to 95 %, KMFR on a fraction. Their dirt, signs and stand lead-ins are laid to those lines."""
    grid = {}
    for pl in layout.painted_lines:
        code = _line_code(pl)
        if code is None or code[0] not in _YELLOW_LINES:
            continue
        xy = [plane.xy(*v[:2]) for v in pl.vertices]
        for p, q in zip(xy, xy[1:]):
            n = int(math.dist(p, q) / 10.0) + 1
            for c in {(int((p[0] + (q[0] - p[0]) * i / n) // 20), int((p[1] + (q[1] - p[1]) * i / n) // 20)) for i in range(n + 1)}:
                grid.setdefault(c, []).append((p, q))
    near = lambda x, y: any(_point_seg_dist(x, y, *p, *q) <= tol for i in (-1, 0, 1) for j in (-1, 0, 1)
                            for p, q in grid.get((int(x // 20) + i, int(y // 20) + j), ()))
    nodes, total, own = layout.taxi_nodes, 0.0, 0.0
    for p in layout.taxi_paths:
        a, b = p.start, layout.path_end_node(p)
        if p.kind not in (1, 4) or a >= len(nodes) or b >= len(nodes) or a == b:
            continue
        u, v = plane.xy(*nodes[a][:2]), plane.xy(*nodes[b][:2]); d = math.dist(u, v); n = max(1, int(d / 5.0)); total += d
        own += d * sum(near(u[0] + (v[0] - u[0]) * (i + .5) / n, u[1] + (v[1] - u[1]) * (i + .5) / n) for i in range(n)) / n
    return total > 0 and own >= OWN_LINES_SHARE * total


def _gateway_markings(layout, plane, stock_block, report):
    """fork (Noah, 2026-12-17: adopt X-Plane's markings where the MSFS package relies on the sim's defaults): when the
    matched Global Airports block has the same runways, its yellow taxiway markings (hand-drawn to the real airport,
    curves included) replace what MSFS paints procedurally from the taxi paths and the package's own yellow lines,
    which at KMFR cover a fraction of the taxiways. Returns (rows, polylines in local metres) or (None, None)."""
    if not stock_block or not _stock_runways_match(layout, stock_block):
        return None, None
    if _paints_own_taxi_lines(layout, plane):
        # both sets at once cut KSLC's stand lead-ins short and set its lines metres beside their dirt (owner 2026-12-22)
        report["taxi lines are the package's own, gateway's left out"] = 1
        return None, None
    rows, polys = [], []
    for feat_rows, pts, codes in _stock_line_features(stock_block) + _stock_pavement_edges(stock_block):
        if codes and codes <= _YELLOW_LINES:
            # lights stay the package's own (its light strings), not the gateway's as well
            rows += [r if r.split()[0] == "120" else
                     " ".join(t for i, t in enumerate(r.split())
                              if i < (5 if r.split()[0] in ("112", "114", "116") else 3) or int(t) < 100)
                     for r in feat_rows]
            polys.append([plane.xy(*p) for p in pts])
            report["gateway taxiway markings"] = report.get("gateway taxiway markings", 0) + 1
    return (rows, polys) if rows else (None, None)


def _away_from(pts, plane, polys, tol, step=1.0, min_len=4.0):
    """The stretches of the (lat, lon) polyline pts farther than tol metres from every one of polys (local metres), as
    (lat, lon) polylines of at least min_len metres; [pts] when all of it is."""
    segs = [(p, q) for poly in polys for p, q in zip(poly, poly[1:])]
    xy = [plane.xy(*v[:2]) for v in pts]
    far = lambda x, y: all(_point_seg_dist(x, y, *p, *q) > tol for p, q in segs)
    if all(far(*v) for v in xy) and all(far((a[0] + b[0]) / 2, (a[1] + b[1]) / 2) for a, b in zip(xy, xy[1:])):
        return [pts]
    out, cur = [], []
    for (a, b), (la, lb) in zip(zip(xy, xy[1:]), zip(pts, pts[1:])):
        n = max(1, int(math.dist(a, b) / step))
        for i in range(n + 1):
            t = i / n
            x, y = a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t
            if far(x, y):
                p = (la[0] + (lb[0] - la[0]) * t, la[1] + (lb[1] - la[1]) * t)
                if not cur or cur[-1] != p:
                    cur.append(p)
            elif cur:
                out.append(cur); cur = []
    if cur:
        out.append(cur)
    keep = []
    for c in out:
        cxy = [plane.xy(*v) for v in c]
        if len(c) >= 2 and sum(math.dist(p, q) for p, q in zip(cxy, cxy[1:])) >= min_len:
            keep.append(_simplify_ll(c))
    return keep


def _simplify_ll(c):
    """drop the in-line points the resampling added"""
    if len(c) <= 2:
        return c
    out = [c[0]]
    for i in range(1, len(c) - 1):
        a, b, d = out[-1], c[i], c[i + 1]
        cross = (b[0] - a[0]) * (d[1] - a[1]) - (b[1] - a[1]) * (d[0] - a[0])
        if abs(cross) > 1e-13:
            out.append(b)
    out.append(c[-1])
    return out


def _covered_by(pts_xy, polys, tol=2.5, share=0.6):
    """Most of a polyline lies within tol metres of one of polys."""
    if len(pts_xy) < 2:
        return False
    samples = []
    for a, b in zip(pts_xy, pts_xy[1:]):
        n = max(1, int(math.dist(a, b) / 2.0))
        samples += [(a[0] + (b[0] - a[0]) * i / n, a[1] + (b[1] - a[1]) * i / n) for i in range(n)]
    segs = [(p, q) for poly in polys for p, q in zip(poly, poly[1:])]
    near = sum(1 for x, y in samples if any(_point_seg_dist(x, y, *p, *q) <= tol for p, q in segs))
    return near >= share * len(samples)

# A package yellow line this close to a gateway yellow one is the same marking drawn a little apart (KMFR: 31 centre
# lines 3-8 m off the gateway's); farther ones are markings the gateway lacks (stand lead-ins, stop bars) and stay.
GATEWAY_YELLOW_TOL_M = 6.0


def _line_rows(layout, plane, painted_lines, report, stock_block=None):
    rows = []
    gateway, gateway_xy = _gateway_markings(layout, plane, stock_block, report) if painted_lines else (None, None)
    for ls in layout.light_strings:
        pts, closed = _closed(ls.vertices)
        rows += _linear_feature(ls.name or "Taxiway lights", pts, 0, ls.light_type, closed)
        report["light strings"] = report.get("light strings", 0) + 1

    if painted_lines:
        for pl in layout.painted_lines:
            code = _line_code(pl)
            if code is None:
                continue
            if gateway and _covered_by([plane.xy(*v) for v in pl.vertices], gateway_xy,
                                       tol=GATEWAY_YELLOW_TOL_M if code[0] in _YELLOW_LINES else 2.5):
                # the gateway's yellow markings stand in where they run (white tie-down Ts under its yellow ones go
                # too); the package's own lines where the gateway has none stay: KMFR's stand lead-ins with their
                # stop bars and its taxiway edges (Noah, 2026-12-18)
                report["package lines under gateway markings"] = report.get("package lines under gateway markings", 0) + 1
                continue
            pts, closed = _closed(list(pl.vertices))
            if pl.style in _PAINTED_REVERSED:
                pts = pts[::-1]
            pieces = [pts]
            if gateway and code[0] in _YELLOW_LINES:
                # partly beside a gateway line (KMFR: an edge line 4.5 m inside the gateway's, which is the one on the
                # paint in imagery): keep only the stretches the gateway has no line for
                pieces = _away_from(pts, plane, gateway_xy, GATEWAY_YELLOW_TOL_M)
                if len(pieces) != 1 or len(pieces[0]) != len(pts):
                    closed = False
                    report["package lines cut where gateway markings run"] = \
                        report.get("package lines cut where gateway markings run", 0) + 1
            for piece in pieces:
                rows += _linear_feature("Painted line", piece, code[0], code[1] if pl.lit else 0, closed)
                report["painted lines"] = report.get("painted lines", 0) + 1

    if gateway:
        rows += gateway
        # paths MSFS paints a centre line on where the gateway has none: KMFR's terminal stand lead-ins
        # (Noah, 2026-12-18)
        rows += _path_centre_lines(layout, plane, report, also=gateway_xy, tol=GATEWAY_YELLOW_TOL_M)
    elif painted_lines:
        rows += _path_centre_lines(layout, plane, report)

    # No light strings: light the taxiways from the taxi path flags, the way
    # MSFS does procedurally for airports without explicit light strings.
    if not layout.light_strings:
        nodes = layout.taxi_nodes
        for p in layout.taxi_paths:
            if p.kind not in (1, 3, 4):
                continue
            a, b = p.start, layout.path_end_node(p)
            if a >= len(nodes) or b >= len(nodes) or a == b:
                continue
            (la, lo_a), (lb, lo_b) = nodes[a], nodes[b]
            if p.centre_lit:
                rows += _linear_feature(p.name or "Taxiway", [(la, lo_a), (lb, lo_b)], 0, 101)
                report["taxiway centre lights"] = report.get("taxiway centre lights", 0) + 1
            if p.left_edge_lit or p.right_edge_lit:
                xa, ya = plane.xy(la, lo_a)
                xb, yb = plane.xy(lb, lo_b)
                length = math.hypot(xb - xa, yb - ya)
                if length < 0.5:
                    continue
                half = max(p.width_m, 10.0) / 2.0
                nx, ny = -(yb - ya) / length * half, (xb - xa) / length * half
                for lit, sign in ((p.left_edge_lit, 1.0), (p.right_edge_lit, -1.0)):
                    if lit:
                        rows += _linear_feature(p.name or "Taxiway", [plane.latlon(xa + sign * nx, ya + sign * ny),
                                                                    plane.latlon(xb + sign * nx, yb + sign * ny)],
                                                0, 102)
                        report["taxiway edge lights"] = report.get("taxiway edge lights", 0) + 1
    return rows


def _runway_quad(rw):
    """The runway's paved rectangle (with blast pads and overruns) as a (lat, lon) ring."""
    p, s = runway_ends(rw)
    ext_p = max(rw.primary.blast_pad_m, rw.primary.overrun_m)
    ext_s = max(rw.secondary.blast_pad_m, rw.secondary.overrun_m)
    a = _move(p[0], p[1], rw.heading_true + 180.0, ext_p)
    b = _move(s[0], s[1], rw.heading_true, ext_s)
    h = rw.width_m / 2.0
    return [_move(*a, rw.heading_true - 90, h), _move(*b, rw.heading_true - 90, h),
            _move(*b, rw.heading_true + 90, h), _move(*a, rw.heading_true + 90, h)]


def _traced_rows(polys, report):
    """apt.dat 110 rows for traced pavement: [(surface, outer, [holes], texture heading)], rings as (lat, lon)."""
    rows = []
    for surface, outer, holes, *way in polys:
        outer = _counter_clockwise(outer)
        rows.append(f"110 {surface} 0.25 {way[0] if way else 0:.2f} Pavement")
        for ring, ccw in [(outer, True)] + [(h, False) for h in holes]:
            r = _counter_clockwise(ring)
            if not ccw:
                r = r[::-1]
            for lat, lon in r[:-1]:
                rows.append(f"111 {lat:.8f} {lon:.8f}")
            rows.append(f"113 {r[-1][0]:.8f} {r[-1][1]:.8f}")
        report["pavement traced from the package ground"] = report.get("pavement traced from the package ground", 0) + 1
    return rows


SLIVER_M2 = 0.5          # a loop smaller than this is the tangle itself, not pavement


def _first_crossing(q):
    """(i, j, point): the first two edges i < j of ring q (n x 2, metres) that cross, or None."""
    d = np.roll(q, -1, 0) - q
    n, length = len(q), np.hypot(d[:, 0], d[:, 1]) + 1e-9
    for i in range(n - 2):
        a = q[i + 2:n - 1 if i == 0 else n]                # not the neighbours: they share a point
        e = d[i + 2:i + 2 + len(a)]
        if not len(a):
            continue
        s0 = (d[i, 0] * (a[:, 1] - q[i, 1]) - d[i, 1] * (a[:, 0] - q[i, 0])) / length[i]
        s1 = s0 + (d[i, 0] * e[:, 1] - d[i, 1] * e[:, 0]) / length[i]
        t0 = (e[:, 0] * (q[i, 1] - a[:, 1]) - e[:, 1] * (q[i, 0] - a[:, 0])) / length[i + 2:i + 2 + len(a)]
        t1 = t0 + (e[:, 0] * d[i, 1] - e[:, 1] * d[i, 0]) / length[i + 2:i + 2 + len(a)]
        hit = np.flatnonzero((s0 * s1 < -1e-12) & (t0 * t1 < -1e-12))
        if len(hit):
            k = hit[0]
            return i, i + 2 + int(k), a[k] + e[k] * (s0[k] / (s0[k] - s1[k]))
    return None


def _inside(p, q):
    """Is point p inside ring q (n x 2)?"""
    a, b = q, np.roll(q, -1, 0)
    up = (a[:, 1] > p[1]) != (b[:, 1] > p[1])
    if not up.any():
        return False
    x = a[up, 0] + (p[1] - a[up, 1]) * (b[up, 0] - a[up, 0]) / (b[up, 1] - a[up, 1])
    return bool((x > p[0]).sum() % 2)


def _simple_rings(verts):
    """A (lat, lon) outline as [(outer, [holes])] that do not cross themselves. X-Plane draws no pavement at all for an outline that does:
    Flightbeam KPDX has six, one of 247,000 m2 round runway 10R/28L (two small tangles among its 592 points), and the taxiways
    there showed the ground photo (owner 2026-12-18). Cut at each crossing, the ring falls into loops; slivers go. These outlines
    wind round a grass island and back, so a loop that runs the other way inside another is a hole, not pavement."""
    lat0, lon0 = verts[0]
    k_lat, k_lon = 111132.0, 111320.0 * math.cos(math.radians(lat0))
    todo, out = [np.array([((lo - lon0) * k_lon, (la - lat0) * k_lat) for la, lo in verts])], []
    cut = False
    while todo:
        q = todo.pop()
        x = _first_crossing(q) if len(q) > 3 and len(out) + len(todo) < 200 else None
        if x is None:
            out.append(q)
            continue
        cut = True
        i, j, p = x
        todo += [np.vstack([p, q[i + 1:j + 1]]), np.vstack([p, q[j + 1:], q[:i + 1]])]
    if not cut:
        return [(verts, [])]
    area = lambda q: float(np.sum(q[:, 0] * np.roll(q[:, 1], -1) - q[:, 1] * np.roll(q[:, 0], -1))) / 2.0
    loops = sorted((q for q in out if len(q) > 2 and abs(area(q)) >= SLIVER_M2), key=lambda q: -abs(area(q)))
    made = []                                              # [(ring, [holes])]
    for q in loops:
        # its first point is the crossing it shares with its neighbour: any other tells where the loop lies
        home = next((m for m in made if _inside(np.median(q[1:4], axis=0) if len(q) > 3 else q.mean(0), m[0])), None)
        if home is None:
            made.append((q, []))
        elif area(q) * area(home[0]) < 0 and len(q) > 3:
            home[1].append(q[1:])                          # without that point it does not touch the outline
    ll = lambda q: [(lat0 + y / k_lat, lon0 + x / k_lon) for x, y in q]
    return [(ll(q), [ll(h) for h in holes]) for q, holes in made]


def _texture_heading(poly):
    """X-Plane's pavement texture heading, so its concrete joints run the way the author laid the package's. MSFS turns the texture
    counter-clockwise (radians), X-Plane clockwise from true north: the edges of KPDX's and KDFW's aprons follow the first 167 to 2,
    those of 110 rows in X-Plane airports the second 35,173 to 847 (owner 2026-12-20)."""
    r = getattr(poly, "rotation", 0.0)
    return round(-math.degrees(r) % 360.0, 2) % 360.0 if math.isfinite(r) else 0.0


def _pavement_rows(layout, report, apron_surface=None):
    rows = []
    # X-Plane draws the first 110 of the file on top (KPDX, owner screenshot 2026-12-19); MSFS the highest priority
    for poly in sorted(layout.aprons, key=lambda p: -getattr(p, "priority", 0)):
        verts, _ = _closed(list(poly.vertices))
        if len(verts) < 3:
            continue
        surface = (apron_surface(poly) if apron_surface else None) or TRANSPARENT
        rings = _simple_rings(verts)
        if rings != [(verts, [])]:
            report["apron polygons that crossed themselves, untangled"] = report.get(
                "apron polygons that crossed themselves, untangled", 0) + 1
        for outer, holes in rings:
            rows.append(f"110 {surface} 0.25 {_texture_heading(poly):.2f} Apron")
            if surface != TRANSPARENT:
                report["apron polygons, X-Plane surface"] = report.get("apron polygons, X-Plane surface", 0) + 1
            for ring in [_counter_clockwise(outer)] + [_counter_clockwise(h)[::-1] for h in holes]:
                for lat, lon in ring[:-1]:
                    rows.append(f"111 {lat:.8f} {lon:.8f}")
                rows.append(f"113 {ring[-1][0]:.8f} {ring[-1][1]:.8f}")
            report["apron polygons"] = report.get("apron polygons", 0) + 1
    return rows


BOUNDARY_MARGIN_M = 60.0


BOUNDARY_REACH_M = 300.0


def _layout_points(layout):
    pts = []
    for rw in layout.runways:
        pts += runway_ends(rw)
    for poly in layout.aprons:
        pts += [tuple(v) for v in poly.vertices]
    pts += [(p.lat, p.lon) for p in layout.taxi_points]
    pts += [(p.lat, p.lon) for p in layout.parkings]
    pts += [(h.lat, h.lon) for h in layout.helipads]
    return pts


def points_near_airport(layout, points, reach_m=BOUNDARY_REACH_M):
    """The (lat, lon) `points` within `reach_m` of the airport's runways,
    aprons, taxi network, stands or helipads -- e.g. the terminal's
    furnishings, to take into the boundary so the ground under the whole
    terminal is flattened, not just its apron side."""
    plane = _Plane(layout.lat, layout.lon)
    cells = {}
    for lat, lon in _layout_points(layout):
        x, y = plane.xy(lat, lon)
        cells.setdefault((int(x // reach_m), int(y // reach_m)), []).append((x, y))
    out = []
    for lat, lon in points:
        x, y = plane.xy(lat, lon)
        cx, cy = int(x // reach_m), int(y // reach_m)
        if any(math.hypot(x - ax, y - ay) <= reach_m
               for dx in (-1, 0, 1) for dy in (-1, 0, 1)
               for ax, ay in cells.get((cx + dx, cy + dy), ())):
            out.append((lat, lon))
    return out


def airport_boundary(layout, extra_points=(), margin_m=BOUNDARY_MARGIN_M):
    """The airport boundary ring [(lat, lon), ...]: the convex hull of the
    runways, aprons, taxi network, stands, helipads and `extra_points`,
    pushed out by `margin_m`. Empty if there is nothing to enclose. This
    is also the area X-Plane flattens (see _metadata)."""
    plane = _Plane(layout.lat, layout.lon)
    pts = [plane.xy(lat, lon) for lat, lon in list(_layout_points(layout)) + list(extra_points)]
    hull = _convex_hull([(round(x, 2), round(y, 2)) for x, y in pts])
    if not hull:
        return []
    cx = sum(p[0] for p in hull) / len(hull)
    cy = sum(p[1] for p in hull) / len(hull)
    ring = []
    for x, y in hull:
        d = max(math.hypot(x - cx, y - cy), 1e-9)
        ring.append(plane.latlon(x + (x - cx) / d * margin_m, y + (y - cy) / d * margin_m))
    return ring



AIRSIDE_CELL_M = 5.0        # raster cell of the airside boundary
AIRSIDE_MARGIN_M = 25.0     # how far the boundary stands off the airside pavement and its buildings
AIRSIDE_BUILDING_M = 30.0   # each nearby building placement counts as a disc this wide (its footprint is not known here)
AIRSIDE_RUNWAY_STRIP_M = 120.0   # the runway strip each side of the pavement stays inside (no autogen trees or houses there)


def _simplify(pts, tol):
    """Douglas-Peucker on an open polyline."""
    if len(pts) < 3:
        return pts
    a, b = pts[0], pts[-1]
    dx, dy = b[0] - a[0], b[1] - a[1]
    L = math.hypot(dx, dy) or 1e-9
    i, dmax = 0, -1.0
    for k in range(1, len(pts) - 1):
        d = abs((pts[k][0] - a[0]) * dy - (pts[k][1] - a[1]) * dx) / L
        if d > dmax:
            i, dmax = k, d
    if dmax <= tol:
        return [a, b]
    return _simplify(pts[:i + 1], tol)[:-1] + _simplify(pts[i:], tol)


def _trace_outline(mask):
    """Outer boundary (pixel corners, clockwise in image rows) of the set cells of a 2-D bool numpy array whose border
    is clear: the edges between a set cell and a clear one, chained."""
    import numpy as np
    h, w = mask.shape
    nxt = {}
    ys, xs = np.nonzero(mask)
    for y, x in zip(ys.tolist(), xs.tolist()):
        if not mask[y - 1, x]:
            nxt[(x, y)] = (x + 1, y)
        if not mask[y, x + 1]:
            nxt[(x + 1, y)] = (x + 1, y + 1)
        if not mask[y + 1, x]:
            nxt[(x + 1, y + 1)] = (x, y + 1)
        if not mask[y, x - 1]:
            nxt[(x, y + 1)] = (x, y)
    if not nxt:
        return []
    start = min(nxt)
    ring, cur = [start], nxt[start]
    while cur != start and len(ring) <= len(nxt):
        ring.append(cur)
        cur = nxt.get(cur)
        if cur is None:
            break
    return ring


def airside_boundary(layout, extra_points=(), margin_m=AIRSIDE_MARGIN_M):
    """fork (Noah, KMFR 2026-12-17: let X-Plane fill the landside with its own roads, lots and trees): the airport
    boundary drawn round the airside only -- runways, taxiways, stands, helipads, the aprons they touch and the
    buildings in extra_points -- instead of the convex hull, which swallowed the car parks and roads. X-Plane draws no
    autogen inside an airport boundary. [(lat, lon), ...] counter-clockwise, or [] (then the convex hull is used)."""
    try:
        import numpy as np
        from PIL import Image, ImageDraw, ImageFilter
    except ImportError:
        return []
    plane = _Plane(layout.lat, layout.lon)
    pts = [plane.xy(la, lo) for la, lo in _layout_points(layout)] + [plane.xy(la, lo) for la, lo in extra_points]
    if not pts:
        return []
    c = AIRSIDE_CELL_M
    pad = margin_m + AIRSIDE_BUILDING_M + 4 * c
    x0, y0 = min(p[0] for p in pts) - pad, min(p[1] for p in pts) - pad
    W = int((max(p[0] for p in pts) + pad - x0) / c) + 1
    H = int((max(p[1] for p in pts) + pad - y0) / c) + 1
    if W * H > 25_000_000:
        return []
    px = lambda x, y: ((x - x0) / c, (y - y0) / c)
    seed = Image.new("L", (W, H), 0)
    d = ImageDraw.Draw(seed)
    for rw in layout.runways:
        (la1, lo1), (la2, lo2) = runway_ends(rw)
        d.line([px(*plane.xy(la1, lo1)), px(*plane.xy(la2, lo2))], fill=255,
               width=max(1, int(((getattr(rw, "width_m", 45.0) or 45.0) + 2 * AIRSIDE_RUNWAY_STRIP_M) / c)))
    nodes = layout.taxi_nodes
    for p in layout.taxi_paths:
        if p.kind in (6, 7):                     # vehicle roads are landside-ish: they don't pull the boundary out
            continue
        a, b = p.start, layout.path_end_node(p)
        if a < len(nodes) and b < len(nodes) and a != b:
            d.line([px(*plane.xy(*nodes[a])), px(*plane.xy(*nodes[b]))], fill=255,
                   width=max(1, int((p.width_m or 15.0) / c)))
    for la, lo in [(s.lat, s.lon) for s in layout.parkings] + [(h.lat, h.lon) for h in layout.helipads]:
        x, y = px(*plane.xy(la, lo)); r = 15.0 / c
        d.ellipse([x - r, y - r, x + r, y + r], fill=255)
    near = seed.filter(ImageFilter.MaxFilter(2 * int(10.0 / c) + 1))
    nb = np.asarray(near) > 0
    mask = Image.new("L", (W, H), 0)
    m = ImageDraw.Draw(mask)
    for poly in layout.aprons:
        xy = [px(*plane.xy(*v)) for v in poly.vertices]
        if len(xy) < 3:
            continue
        one = Image.new("L", (W, H), 0)
        ImageDraw.Draw(one).polygon(xy, fill=255)
        if (np.asarray(one).astype(bool) & nb).any():     # an apron the airside reaches (not a car park)
            m.polygon(xy, fill=255)
    mask = Image.fromarray(np.maximum(np.asarray(mask), np.asarray(seed)))
    m = ImageDraw.Draw(mask)
    for la, lo in extra_points:
        x, y = px(*plane.xy(la, lo)); r = AIRSIDE_BUILDING_M / 2 / c
        m.ellipse([x - r, y - r, x + r, y + r], fill=255)
    k = 2 * int(margin_m / c) + 1
    mask = mask.filter(ImageFilter.MaxFilter(min(k, 99)))
    if k > 99:
        for _ in range((k - 99) // 98 + 1):
            mask = mask.filter(ImageFilter.MaxFilter(99))
    # one piece, no holes: fill from the border, keep what the fill doesn't reach
    border = mask.copy()
    ImageDraw.floodfill(border, (0, 0), 128)
    solid = np.asarray(border) != 128
    def pieces(lab):
        from collections import deque as _dq
        seen = np.zeros_like(lab, bool); out = []
        for y0_, x0_ in zip(*np.nonzero(lab)):
            if seen[y0_, x0_]:
                continue
            q = _dq([(y0_, x0_)]); seen[y0_, x0_] = True; cells = []
            while q:
                y, x = q.popleft(); cells.append((y, x))
                for yy, xx in ((y + 1, x), (y - 1, x), (y, x + 1), (y, x - 1)):
                    if 0 <= yy < H and 0 <= xx < W and lab[yy, xx] and not seen[yy, xx]:
                        seen[yy, xx] = True; q.append((yy, xx))
            out.append(cells)
        return sorted(out, key=len, reverse=True)
    parts = pieces(solid)
    if len(parts) > 1:
        # buildings standing apart (a hangar row across a road): a corridor joins each to the main piece, so the
        # boundary stays one ring and still takes them in
        img = Image.fromarray((solid * 255).astype("uint8"))
        dr = ImageDraw.Draw(img)
        main = np.array(parts[0][::max(1, len(parts[0]) // 4000)])
        for cells in parts[1:]:
            a = np.array(cells[::max(1, len(cells) // 200)])
            d2 = ((a[:, None, :] - main[None, :, :]) ** 2).sum(-1)
            i, j = np.unravel_index(d2.argmin(), d2.shape)
            dr.line([(int(a[i][1]), int(a[i][0])), (int(main[j][1]), int(main[j][0]))], fill=255,
                    width=max(3, int(2 * margin_m / c)))
        ImageDraw.floodfill(img, (0, 0), 128)
        solid = np.asarray(img) != 128
        parts = pieces(solid)
    lab = solid
    best = parts[0] if parts else None
    keep = np.zeros_like(lab, bool)
    ys, xs = zip(*best)
    keep[list(ys), list(xs)] = True
    keep[0, :] = keep[-1, :] = False
    keep[:, 0] = keep[:, -1] = False
    ring = _trace_outline(keep)
    if len(ring) < 4:
        return []
    far = max(range(len(ring)), key=lambda k: (ring[k][0] - ring[0][0]) ** 2 + (ring[k][1] - ring[0][1]) ** 2)
    ring = _simplify(ring[:far + 1], 2.0)[:-1] + _simplify(ring[far:] + [ring[0]], 2.0)[:-1]   # 2 cells = 10 m
    out = [plane.latlon(x0 + x * c, y0 + y * c) for x, y in ring]
    return _counter_clockwise(out) if len(out) >= 3 else []

def written_boundary(layout, extra_points=()):
    """the boundary ring apt.dat gets, [(lat, lon), ...]"""
    return airside_boundary(layout, extra_points) or airport_boundary(layout, extra_points)


def _boundary_rows(layout, extra_points=()):
    ring = written_boundary(layout, extra_points)
    if not ring:
        return []
    ring = _counter_clockwise(ring)
    rows = ["130 Airport Boundary"]
    for lat, lon in ring[:-1]:
        rows.append(f"111 {lat:.8f} {lon:.8f}")
    rows.append(f"113 {ring[-1][0]:.8f} {ring[-1][1]:.8f}")
    return rows


def _point_rows(layout, stock_block, kind, report):
    rows = []
    if layout.tower:
        lat, lon, alt = layout.tower
        height_ft = max((alt - layout.alt_m) * FEET_PER_M, 10.0)
        # draw 0: the package's own tower model comes across with the buildings.
        rows.append(f"14 {lat:.8f} {lon:.8f} {height_ft:.1f} 0 Tower")
    beacons = _stock_rows(stock_block, {"18"})
    rows += beacons
    if layout.windsocks:
        for lat, lon in layout.windsocks:
            rows.append(f"19 {lat:.8f} {lon:.8f} 1 Windsock")
        report["windsocks"] = len(layout.windsocks)
    else:
        rows += _stock_rows(stock_block, {"19"})
    for s in layout.signs:
        text = translate_sign(s.label)
        if not text:
            report["signs dropped (untranslatable)"] = report.get("signs dropped (untranslatable)", 0) + 1
            continue
        size = 1 if s.size <= 2 else 2 if s.size == 3 else 3
        rows.append(f"20 {s.lat:.8f} {s.lon:.8f} {s.heading % 360.0:.2f} 0 {size} {text}")
        report["taxiway signs"] = report.get("taxiway signs", 0) + 1
    return rows


def _frequency_rows(layout, stock_block, ident):
    rows = []
    for c in layout.coms:
        code = _FREQ_ROW.get(c.kind)
        if code and 108000 <= c.freq_khz <= 137000:
            rows.append(f"{code} {c.freq_khz} {_text(c.name) or ident}")
    if not rows:
        rows = _stock_rows(stock_block, {"50", "51", "52", "53", "54", "55", "56",
                                         "1050", "1051", "1052", "1053", "1054", "1055", "1056"})
    return rows


def _stock_flow_rows(stock_block):
    """the flow rows of X-Plane's own airport, as they are"""
    return _stock_rows(stock_block, {"1000", "1001", "1002", "1003", "1004", "1100", "1101", "1110"})


def _flow_rows(layout, stock_block):
    """ATC runway-use flows. MSFS has no flows at all: they come from the stock block. A flow (a 1000 row and the rule
    rows under it) is dropped when one of its runway rules names a runway this airport doesn't have; the other flows are
    kept. When X-Plane's airport has no flows at all (ESSA, NZAA, CYXY, LIRF), they are made from the runways
    (default_flows)."""
    rows = _stock_flow_rows(stock_block)
    if not rows:
        return default_flows(layout, stock_block)[0]
    names = {_norm_rwy(e.name) for rw in layout.runways for e in (rw.primary, rw.secondary)}
    flows, cur = [], None
    for line in rows:
        parts = line.split()
        if parts[0] == "1000" or cur is None:
            cur = []
            flows.append(cur)
        cur.append(line)
    out = []
    for flow in flows:
        rules = [ln.split() for ln in flow]
        if any(r[0] == "1100" and len(r) > 1 and _norm_rwy(r[1]) not in names for r in rules):
            continue
        out += flow
    return out


FLOW_TYPES = "heavy|jets|turboprops|props|helos|fighters"
FLOW_PARALLEL_DEG = 15.0         # runways this close in heading are parallel
FLOW_SPLIT_M = 760.0             # parallels at least this far apart land on one and depart from the other
FLOW_CROSSWIND_KT = 20           # beyond this crosswind on the main runways, a crosswind runway takes over
FLOW_CALM_KT = 5                 # calm: the preferred direction whatever the wind direction


def _flow_frequency(freq_rows):
    """kHz of the tower (else CTAF, approach, any) for 1110 rows; 1050-1056 rows are kHz, 50-56 10 kHz"""
    found = {}
    for r in freq_rows:
        f = r.split()
        try:
            code, khz = int(f[0]), int(f[1])
        except (IndexError, ValueError):
            continue
        khz = khz if code >= 1000 else khz * 10
        found.setdefault(code % 50, khz)
    for kind in (4, 1, 5, 6, 3):
        if kind in found:
            return found[kind]
    return next(iter(found.values()), 122800)


def _end_heading(rw, end):
    """the end's heading as its number says (magnetic, as the flows' wind rules are), else from the geometry"""
    if 1 <= end.number <= 36:
        return end.number * 10 % 360
    return round(rw.heading_true + (0.0 if end is rw.primary else 180.0)) % 360


def _wind_range(h, half):
    """'lo hi' degrees within `half` of heading h (lo from h - half + 1, so that two opposite halves share no degree)"""
    return f"{(h - half + 1) % 360:03d} {(h + half) % 360:03d}"


def default_flows(layout, stock_block):
    """(rows, summary) of ATC flows made from the runways, for an airport X-Plane's own has none of. The main runway is
    the longest, counting precision approach lights and ILS hold-short points for it; parallels within FLOW_PARALLEL_DEG
    and at least 60% as long go with it. One flow per direction of the main runway(s), by wind (the direction with
    the better approach lighting first, which also takes calm wind); parallels FLOW_SPLIT_M or more apart land on one
    (the better lit) and depart from the other. A crosswind runway (another direction, at least 1000 m and 40% of the
    main one) takes winds with more than FLOW_CROSSWIND_KT across the main runway. Last a flow without rules, so that no
    wind closes the airport."""
    rws = [rw for rw in layout.runways if rw.surface != _WATER and rw.length_m > 0]
    if not rws:
        return [], ""
    ident = _header(layout, stock_block)[1]
    freq = _flow_frequency(_frequency_rows(layout, stock_block, ident))
    plane = _Plane(layout.lat, layout.lon)
    ends = {id(rw): [plane.xy(*q) for q in runway_ends(rw)] for rw in rws}
    ils = {id(rw): 0 for rw in rws}
    for p in layout.taxi_points:
        if p.is_ils_hold:
            xy = plane.xy(p.lat, p.lon)
            near = min(rws, key=lambda rw: _dist_to_segment(xy, *ends[id(rw)]))
            if _dist_to_segment(xy, *ends[id(near)]) < 400.0:
                ils[id(near)] += 1

    def end_score(rw, end):
        als = _ALS.get(end.approach_system, 0)
        return (2 if als in _PRECISION_ALS else 1 if als else 0) + (1 if end.touchdown_lights else 0)

    def score(rw):
        precision = any(end_score(rw, e) >= 2 for e in (rw.primary, rw.secondary))
        return rw.length_m * (1.0 + 0.15 * precision + (0.1 if ils[id(rw)] else 0.0))

    def angle(a, b):
        d = abs(a.heading_true - b.heading_true) % 180.0
        return min(d, 180.0 - d)

    def apart(a, b):
        (x0, y0), (x1, y1) = ends[id(a)]
        (u0, v0), (u1, v1) = ends[id(b)]
        L = math.hypot(x1 - x0, y1 - y0) or 1.0
        cx, cy = (u0 + u1) / 2.0, (v0 + v1) / 2.0
        return abs((cx - x0) * (y1 - y0) - (cy - y0) * (x1 - x0)) / L

    order = sorted(rws, key=score, reverse=True)
    main = order[0]
    partner = next((rw for rw in order[1:] if angle(rw, main) <= FLOW_PARALLEL_DEG
                    and rw.length_m >= 0.6 * main.length_m and apart(main, rw) >= FLOW_SPLIT_M), None)
    cross = next((rw for rw in order[1:] if angle(rw, main) > 2 * FLOW_PARALLEL_DEG
                  and rw.length_m >= max(1000.0, 0.4 * main.length_m)), None)

    def same_way(rw, h):
        return min((rw.primary, rw.secondary), key=lambda e: abs((_end_heading(rw, e) - h + 180) % 360 - 180))

    def use(end, ops, h, types=FLOW_TYPES):
        return f"1110 {end.name} {freq} {ops} {types} 000359 {h:03d}{h:03d}"

    def main_uses(end):
        """(rows, words) for landing and taking off towards the main end `end`"""
        h = _end_heading(main, end)
        if partner is None:
            return [use(end, "arrivals|departures", h)], f"lands and departs {end.name}"
        other = same_way(partner, h)
        land, dep = (end, other) if (end_score(main, end), main.length_m) >= (end_score(partner, other), partner.length_m) \
            else (other, end)
        land_rw, dep_rw = (main, partner) if land is end else (partner, main)
        rows = [use(land, "arrivals", h), use(dep, "departures", h)]
        words = f"lands {land.name}, departs {dep.name}"
        if dep_rw.length_m < 0.8 * land_rw.length_m:
            rows.append(use(land, "departures", h, "heavy"))
            words += f" (heavies also depart {land.name})"
        return rows, words

    first, second = sorted((main.primary, main.secondary), key=lambda e: -end_score(main, e))
    rows, said = [], []
    for k, end in enumerate((first, second)):
        h = _end_heading(main, end)
        uses, words = main_uses(end)
        names = [end.name] + ([same_way(partner, h).name] if partner else [])
        rows.append(f"1000 {'/'.join(names)} flow")
        winds = []
        if k == 0:
            rows.append(f"1001 {ident} 000 359 {FLOW_CALM_KT}")
            winds.append(f"calm (to {FLOW_CALM_KT} kt)")
        if cross is None:
            rows.append(f"1001 {ident} {_wind_range(h, 90)} 999")
            winds.append(f"winds from {_wind_range(h, 90).replace(' ', '-')}")
        else:
            rows.append(f"1001 {ident} {_wind_range(h, 90)} {FLOW_CROSSWIND_KT}")
            rows.append(f"1001 {ident} {_wind_range(h, 45)} 999")
            winds.append(f"winds from {_wind_range(h, 90).replace(' ', '-')} up to {FLOW_CROSSWIND_KT} kt, "
                         f"from {_wind_range(h, 45).replace(' ', '-')} at any speed")
        rows += uses
        said.append(f"{'/'.join(names)} flow ({', '.join(winds)}): {words}")
    if cross is not None:
        for end in sorted((cross.primary, cross.secondary), key=lambda e: -end_score(cross, e)):
            h = _end_heading(cross, end)
            rows += [f"1000 {end.name} crosswind flow", f"1001 {ident} {_wind_range(h, 90)} 999",
                     use(end, "arrivals|departures", h)]
            said.append(f"{end.name} crosswind flow (winds from {_wind_range(h, 90).replace(' ', '-')} too strong "
                        f"across the main runway): lands and departs {end.name}")
    uses, words = main_uses(first)
    names = [first.name] + ([same_way(partner, _end_heading(main, first)).name] if partner else [])
    rows += [f"1000 {'/'.join(names)} catch-all"] + uses
    said.append(f"catch-all without rules (any other weather): {words}")
    return rows, "; ".join(said)


def _norm_rwy(name):
    """'08R' and '8R' name the same runway end."""
    n = str(name or "").strip().upper()
    digits = n.rstrip("LCRWSGUT")
    return (digits.lstrip("0") or "0") + n[len(digits):]


def _join_near_misses(edges, nodes, plane, join_m=2.0):
    """MSFS routes that were meant to join but stop just short: weld nodes
    closer than `join_m`, then join a dead end lying within `join_m` of
    another route to it (splitting that route there). Without this they are
    islands ATC can't use. A runway route's node keeps its place: a taxi
    node welded to it joins the runway (KMSP H: a node the crossing split
    made 1.9 m from the route's own)."""
    xy = [plane.xy(*n) for n in nodes]
    used = sorted({n for e in edges for n in e[:2]})
    keep = {n for e in edges if e[2] == "runway" for n in e[:2]}
    cell = {}
    for n in used:
        cell.setdefault((int(xy[n][0] // join_m), int(xy[n][1] // join_m)), []).append(n)
    parent = {}

    def find(n):
        while parent.get(n, n) != n:
            n = parent[n]
        return n
    for (cx, cy), ns in cell.items():
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for m in cell.get((cx + dx, cy + dy), ()):
                    for n in ns:
                        if n < m and math.dist(xy[n], xy[m]) < join_m:
                            ra, rb = find(n), find(m)
                            if ra != rb:
                                win, lose = sorted((ra, rb), key=lambda k: (k not in keep, k))
                                parent[lose] = win
    out, seen = [], {}
    for a, b, kind, name, ri in edges:
        a, b = find(a), find(b)
        key = (min(a, b), max(a, b))
        if a == b:
            continue
        if key in seen:
            if kind == "runway" and out[seen[key]][2] != "runway":
                out[seen[key]] = (a, b, kind, name, ri)      # a taxi route welded onto a runway's: the runway's stays
            continue
        seen[key] = len(out)
        out.append((a, b, kind, name, ri))
    # dead ends close to another route's middle
    degree = {}
    for a, b, *_r in out:
        degree[a] = degree.get(a, 0) + 1
        degree[b] = degree.get(b, 0) + 1
    grid = {}
    G = 100.0
    for e, (a, b, *_r) in enumerate(out):
        (x0, y0), (x1, y1) = xy[a], xy[b]
        for gx in range(int((min(x0, x1) - join_m) // G), int((max(x0, x1) + join_m) // G) + 1):
            for gy in range(int((min(y0, y1) - join_m) // G), int((max(y0, y1) + join_m) // G) + 1):
                grid.setdefault((gx, gy), []).append(e)
    cuts = {}
    for n, deg in degree.items():
        if deg != 1:
            continue
        p = xy[n]
        best = None
        for e in grid.get((int(p[0] // G), int(p[1] // G)), ()):
            a, b = out[e][:2]
            if n in (a, b):
                continue
            d, t = _seg_dist(p, xy[a], xy[b])
            L = math.dist(xy[a], xy[b])
            if d < join_m and 0.0 < t < 1.0 and min(t, 1 - t) * L > 0.5 and (best is None or d < best[0]):
                best = (d, e, t)
        if best:
            cuts.setdefault(best[1], []).append((best[2], n))
    if not cuts:
        return out
    final = []
    for e, (a, b, kind, name, ri) in enumerate(out):
        if e not in cuts:
            final.append((a, b, kind, name, ri))
            continue
        chain = [a] + [k for _t, k in sorted(cuts[e])] + [b]
        final += [(chain[i], chain[i + 1], kind, name, ri) for i in range(len(chain) - 1) if chain[i] != chain[i + 1]]
    return final


def _bridge_islands(edges, nodes, plane, layout, reach_m=30.0, step_m=2.0):
    """A small piece of network the author left unconnected (KDFW: stands
    9-30 m short of the taxiway) is an island ATC can't use. Join it to the
    nearest point of the network that reaches a runway, when that gap is
    under `reach_m` (beyond 20 m only when the link lies mostly on drawn pavement)."""
    xy = [plane.xy(*n) for n in nodes]
    parent = {}

    def find(n):
        while parent.get(n, n) != n:
            n = parent[n]
        return n
    for a, b, *_r in edges:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb
    with_runway = {find(a) for a, b, kind, *_r in edges if kind == "runway"}
    if not with_runway:
        return edges
    groups = {}
    for a, b, *_r in edges:
        groups.setdefault(find(a), set()).update((a, b))
    islands = [ns for root, ns in groups.items() if root not in with_runway]
    if not islands:
        return edges
    polys = []
    for poly in layout.aprons:
        ring = [plane.xy(lat, lon) for lat, lon in poly.vertices]
        if len(ring) >= 3:
            xs, ys = [p[0] for p in ring], [p[1] for p in ring]
            polys.append((min(xs), min(ys), max(xs), max(ys), ring))

    def on_pavement(p):
        for x0, y0, x1, y1, ring in polys:
            if x0 <= p[0] <= x1 and y0 <= p[1] <= y1 and _point_in_ring(p, ring):
                return True
        return False
    main = [e for e, (a, *_r) in enumerate(edges) if find(a) in with_runway]
    edges = list(edges)
    for ns in islands:
        best = None
        for n in ns:
            p = xy[n]
            for e in main:
                a, b = edges[e][:2]
                d, t = _seg_dist(p, xy[a], xy[b])
                if d < reach_m and (best is None or d < best[0]):
                    best = (d, n, e, t)
        if best is None:
            continue
        d, n, e, t = best
        a, b, kind, name, ri = edges[e]
        q = (xy[a][0] + t * (xy[b][0] - xy[a][0]), xy[a][1] + t * (xy[b][1] - xy[a][1]))
        steps = max(1, int(d // step_m))
        # mostly on drawn pavement (MSFS pavement is many polygons, with seams
        # and some ground drawn by models instead)
        on = sum(on_pavement((xy[n][0] + (q[0] - xy[n][0]) * i / steps, xy[n][1] + (q[1] - xy[n][1]) * i / steps))
                 for i in range(steps + 1))
        if d > 20.0 and on < 0.6 * (steps + 1):
            continue  # a short link (under 20 m) needs no pavement check: some packs draw their pavement as models
        L = math.dist(xy[a], xy[b])
        if t * L < 1.0:
            m = a
        elif (1 - t) * L < 1.0:
            m = b
        else:
            nodes.append(plane.latlon(*q)); xy.append(q)
            m = len(nodes) - 1
            edges[e] = (a, m, kind, name, ri)
            edges.append((m, b, kind, name, ri))
            main.append(len(edges) - 1)
        link = kind if kind != "runway" else _UNSIZED
        edges.append((n, m, link, "", None))
    return edges


def _point_in_ring(p, ring):
    x, y = p
    inside = False
    j = len(ring) - 1
    for i in range(len(ring)):
        xi, yi = ring[i]
        xj, yj = ring[j]
        if (yi > y) != (yj > y) and x < (xj - xi) * (y - yi) / (yj - yi) + xi:
            inside = not inside
        j = i
    return inside


def _seg_dist(p, a, b):
    """(distance from p to segment a-b, t along it from 0 to 1)."""
    vx, vy = b[0] - a[0], b[1] - a[1]
    L2 = vx * vx + vy * vy
    t = 0.0 if L2 == 0 else max(0.0, min(1.0, ((p[0] - a[0]) * vx + (p[1] - a[1]) * vy) / L2))
    return math.dist(p, (a[0] + t * vx, a[1] + t * vy)), t


def _runway_users(layout, stock_block):
    """{normal runway end name: traffic types} the written ATC flows land or depart on it; {} without flows."""
    users = {}
    for row in _flow_rows(layout, stock_block):
        f = row.split()
        if f[0] in ("1100", "1110") and len(f) >= 5:
            users.setdefault(_norm_rwy(f[1]), set()).update(f[4].split("|"))
    return users


def _widen_for_stands(edges, layout, nodes, plane, stands, runways=(), users=None):
    """X-Plane's traffic control keeps an aircraft off a route of a smaller
    size, so a stand whose only way to a runway includes one would be shut
    in (KDFW: a 9 m path past four D stands; KSLC: two short 'M'
    paths cut every D stand off from runway 17/35). For each stand and each
    runway its traffic uses (`users`, from _runway_users; every runway without
    flows), widen the narrow paths on the shortest way between them (fewest
    narrow metres first) to the stand's size. `runways`: the runways that the
    edges' runway numbers count. `stands`: {parking index: (letter, source)}."""
    import heapq
    n_points = len(layout.taxi_points)
    xy = [plane.xy(*n) for n in nodes]
    adj = {}
    for e, (a, b, *_r) in enumerate(edges):
        adj.setdefault(a, []).append(e)
        adj.setdefault(b, []).append(e)
    runway_nodes = {}
    for a, b, kind, _name, ri in edges:
        if kind == "runway":
            runway_nodes.setdefault(ri, set()).update((a, b))
    traffic = {}   # runway number -> traffic types, None for any
    for ri in runway_nodes:
        if users and ri is not None and ri < len(runways):
            rw = runways[ri]
            types = users.get(_norm_rwy(rw.primary.name), set()) | users.get(_norm_rwy(rw.secondary.name), set())
            if types:
                traffic[ri] = types
    if not traffic:
        traffic = {ri: None for ri in runway_nodes}
    edges = list(edges)

    def size_ok(kind, cls):
        return kind == "runway" or not kind.startswith("taxiway_") or kind[-1] >= cls
    by_size = {}
    for k, stand in enumerate(layout.parkings):
        if n_points + k in adj and k in stands:
            by_size.setdefault(stands[k][0], []).append(
                (n_points + k, set(_stand_traffic(stand).split("|"))))
    # biggest first: what they open serves the smaller ones too
    for cls in sorted(by_size, reverse=True):
        for ri, types in sorted(traffic.items(), key=lambda t: (t[0] is None, t[0] or 0)):
            starts = [n for n, own in by_size[cls] if types is None or own & types]
            if not starts:
                continue
            dist, prev = {n: 0.0 for n in runway_nodes[ri]}, {}
            pq = [(0.0, n) for n in sorted(dist)]
            while pq:
                d, x = heapq.heappop(pq)
                if d > dist[x]:
                    continue
                for e in adj.get(x, ()):
                    a, b, kind, *_r = edges[e]
                    y = b if a == x else a
                    L = math.dist(xy[x], xy[y])
                    c = d + L + (0.0 if size_ok(kind, cls) else 1000.0 * L)
                    if c < dist.get(y, float("inf")):
                        dist[y], prev[y] = c, e
                        heapq.heappush(pq, (c, y))
            for y in starts:
                while y in prev:
                    e = prev[y]
                    a, b, kind, name, r = edges[e]
                    if not size_ok(kind, cls):
                        edges[e] = (a, b, f"taxiway_{cls}", name, r)
                    y = a if b == y else b
    return edges


def _split_crossings(edges, nodes, plane, cell_m=200.0):
    """Two aircraft routes that cross with no shared node: ATC never sees the
    crossing (and a taxiway crossing a runway is never cleared across). Add a
    node where they cross and split both edges there. `nodes` (a list of
    (lat, lon)) gains the new nodes."""
    xy = [plane.xy(*n) for n in nodes]
    grid = {}
    for e, (a, b, *_r) in enumerate(edges):
        (x0, y0), (x1, y1) = xy[a], xy[b]
        for gx in range(int(min(x0, x1) // cell_m), int(max(x0, x1) // cell_m) + 1):
            for gy in range(int(min(y0, y1) // cell_m), int(max(y0, y1) // cell_m) + 1):
                grid.setdefault((gx, gy), []).append(e)
    cuts = {}  # edge -> [(t, node)]
    done = set()
    for cell in grid.values():
        for i in range(len(cell)):
            for j in range(i + 1, len(cell)):
                e, f = cell[i], cell[j]
                if (e, f) in done:
                    continue
                done.add((e, f))
                a, b = edges[e][:2]
                c, d = edges[f][:2]
                if len({a, b, c, d}) < 4:
                    continue
                hit = _proper_cross(xy[a], xy[b], xy[c], xy[d])
                if hit is None:
                    continue
                t, u = hit
                le = math.dist(xy[a], xy[b]); lf = math.dist(xy[c], xy[d])
                near_e = min(t, 1 - t) * le < 1.0
                near_f = min(u, 1 - u) * lf < 1.0
                if near_e and near_f:
                    continue  # ends overlapping by under 1 m each: a join, left as drawn
                if near_e or near_f:
                    # one route overshoots the other by under 1 m: join it there (a T)
                    if near_e:
                        cuts.setdefault(f, []).append((u, a if t < 0.5 else b))
                    else:
                        cuts.setdefault(e, []).append((t, c if u < 0.5 else d))
                    continue
                px = xy[a][0] + t * (xy[b][0] - xy[a][0]); py = xy[a][1] + t * (xy[b][1] - xy[a][1])
                nodes.append(plane.latlon(px, py)); xy.append((px, py))
                k = len(nodes) - 1
                cuts.setdefault(e, []).append((t, k))
                cuts.setdefault(f, []).append((u, k))
    if not cuts:
        return edges
    out = []
    for e, (a, b, kind, name, ri) in enumerate(edges):
        if e not in cuts:
            out.append((a, b, kind, name, ri))
            continue
        chain = [a]
        for _t, k in sorted(cuts[e]):
            if k != chain[-1]:
                chain.append(k)
        if chain[-1] != b:
            chain.append(b)
        out += [(chain[i], chain[i + 1], kind, name, ri) for i in range(len(chain) - 1)]
    return _one_edge_per_pair(out)


def _one_edge_per_pair(edges):
    """Each pair of nodes joined once (a runway edge before a taxi edge), no edge from a node to itself: a split can
    join two nodes that a link already joins (CYYC: a bridging link that overshot a route by under 1 m)."""
    seen, out = {}, []
    for e in edges:
        if e[0] == e[1]:
            continue
        key = (min(e[:2]), max(e[:2]))
        if key in seen:
            if e[2] == "runway" and out[seen[key]][2] != "runway":
                out[seen[key]] = e
            continue
        seen[key] = len(out)
        out.append(e)
    return out


def _proper_cross(p, q, r, s):
    """(t, u) where segment p-q crosses r-s strictly inside both, else None."""
    d = (q[0] - p[0]) * (s[1] - r[1]) - (q[1] - p[1]) * (s[0] - r[0])
    if abs(d) < 1e-9:
        return None
    t = ((r[0] - p[0]) * (s[1] - r[1]) - (r[1] - p[1]) * (s[0] - r[0])) / d
    u = ((r[0] - p[0]) * (q[1] - p[1]) - (r[1] - p[1]) * (q[0] - p[0])) / d
    if 0.0 < t < 1.0 and 0.0 < u < 1.0:
        return t, u
    return None


def _one_runway_chain(edges, runway_geo, nodes, plane, merge_m=1.0):
    """MSFS can lay two overlapping paths along one runway (its runway path
    and a taxi path for backtracking, each with exits attached). Rebuild
    each runway as ONE chain through all of its centreline nodes in order,
    merging nodes closer than `merge_m`; every other edge is re-pointed at
    the merged nodes."""
    merged = {}
    chains = []
    keep = []
    by_runway = {}
    for e in edges:
        if e[4] is None:
            keep.append(e)
        else:
            by_runway.setdefault(e[4], []).append(e)
    for ri, rs in by_runway.items():
        _rw, ra, rb = runway_geo[ri]
        ux, uy = rb[0] - ra[0], rb[1] - ra[1]
        rl = math.hypot(ux, uy) or 1.0
        ux, uy = ux / rl, uy / rl
        pts = sorted({n for e in rs for n in e[:2]},
                     key=lambda n: (plane.xy(*nodes[n])[0] - ra[0]) * ux + (plane.xy(*nodes[n])[1] - ra[1]) * uy)
        order = []
        for n in pts:
            if order:
                q, r = plane.xy(*nodes[order[-1]]), plane.xy(*nodes[n])
                if math.hypot(q[0] - r[0], q[1] - r[1]) < merge_m:
                    merged[n] = order[-1]
                    continue
            order.append(n)
        name, kind = rs[0][3], rs[0][2]
        chains += [(order[i], order[i + 1], kind, name, ri) for i in range(len(order) - 1)]
    out = []
    seen = set()
    for a, b, kind, name, ri in keep:
        a, b = merged.get(a, a), merged.get(b, b)
        if a == b or (min(a, b), max(a, b)) in seen:
            continue
        seen.add((min(a, b), max(a, b)))
        out.append((a, b, kind, name, ri))
    return chains + out


def _clip_runway_chains(edges, runway_geo, nodes, plane, tol_m=5.0):
    """A runway route belongs on its runway, between the ends X-Plane is given (row 100). MSFS can run the runway path on
    past an end (LIRF 25: 62 m, NZWN 34 and 16: 56 and 80 m, into the overrun or turn pad; X-Plane's ATC then has a
    runway route off its runway) or put a node of it beside the runway (more than `tol_m` past an end, or more than half
    the runway's width off its centreline). Such a node leaves the chain: the chain stops
    at the runway's end (a node there, unless one lies within `tol_m`), and what lay past it is joined to that end
    by taxi routes, in the order it had; a node beside the runway is joined to its own spot on the centreline. The taxi
    routes at those nodes stay where they were. `nodes` gains the new nodes."""
    by_runway = {}
    for e in edges:
        if e[2] == "runway" and e[4] is not None:
            by_runway.setdefault(e[4], []).append(e)
    if not by_runway:
        return edges
    out, rest = [], [e for e in edges if not (e[2] == "runway" and e[4] is not None)]
    for ri, chain in by_runway.items():
        rw, ra, rb = runway_geo[ri]
        rl = math.dist(ra, rb)
        if rl < 1.0:
            out += chain
            continue
        ux, uy = (rb[0] - ra[0]) / rl, (rb[1] - ra[1]) / rl
        half = (getattr(rw, "width_m", 0.0) or 0.0) / 2.0 or 10.0
        place = {}
        for n in {n for e in chain for n in e[:2]}:
            x, y = plane.xy(*nodes[n])
            place[n] = ((x - ra[0]) * ux + (y - ra[1]) * uy, (x - ra[0]) * uy - (y - ra[1]) * ux)
        before = sorted((n for n, (s, _d) in place.items() if s < -tol_m), key=lambda n: place[n][0])
        after = sorted((n for n, (s, _d) in place.items() if s > rl + tol_m), key=lambda n: -place[n][0])
        beside = [n for n, (s, d) in place.items() if -tol_m <= s <= rl + tol_m and abs(d) > half]
        if not (before or after or beside):
            out += chain
            continue
        on = {n: s for n, (s, _d) in place.items() if -tol_m <= s <= rl + tol_m and abs(_d) <= half}
        links = []

        def spot(s):
            """a chain node at `s` metres along the centreline: one already within tol_m, else a new one"""
            s = min(max(s, 0.0), rl)
            near = min(on, key=lambda n: abs(on[n] - s), default=None)
            if near is not None and abs(on[near] - s) <= tol_m:
                return near
            nodes.append(plane.latlon(ra[0] + s * ux, ra[1] + s * uy))
            on[len(nodes) - 1] = s
            return len(nodes) - 1
        for past, s in ((before, 0.0), (after, rl)):
            if past:
                end = spot(s)
                links += [(past[i], past[i + 1]) for i in range(len(past) - 1)] + [(past[-1], end)]
        for n in beside:
            links.append((n, spot(place[n][0])))
        line = sorted(on, key=on.get)
        kind, name = chain[0][2], chain[0][3]
        out += [(line[i], line[i + 1], kind, name, ri) for i in range(len(line) - 1)]
        rest += [(a, b, _UNSIZED, "", None) for a, b in links if a != b]
    return out + rest


def _runway_crossings(edges, runway_geo, nodes, plane):
    """A taxi route that crosses a runway's centreline (row 100) with neither end on a runway route: X-Plane's ATC never
    clears that crossing (KMSP H, CYXY 02/20: the runway route lies a metre or two beside the centreline, so the
    route crosses the line but not the route). Cut the route where it crosses, at a node of that runway's route: the
    route's nearest point when it lies within half the runway's width, else a node on the centreline that the route is
    run on to. The hot zones then follow from the runway route as for every other join. `nodes` gains the new nodes."""
    edges = list(edges)
    xy = [plane.xy(*n) for n in nodes]

    def new_node(q):
        nodes.append(plane.latlon(*q))
        xy.append(q)
        return len(nodes) - 1

    def one():
        """repair the first such crossing found; False when there is none"""
        rnodes = {n for e in edges if e[2] == "runway" for n in e[:2]}
        for ri, (rw, ra, rb) in enumerate(runway_geo):
            rl = math.dist(ra, rb)
            chain = [j for j, e in enumerate(edges) if e[2] == "runway" and e[4] == ri]
            if rl < 1.0 or not chain:
                continue
            half = max((getattr(rw, "width_m", 0.0) or 0.0) / 2.0, 5.0)
            for k, (a, b, kind, name, r) in enumerate(edges):
                if kind == "runway" or a in rnodes or b in rnodes:
                    continue
                hit = _proper_cross(xy[a], xy[b], ra, rb)
                if hit is None:
                    continue
                t = hit[0]
                X = (xy[a][0] + t * (xy[b][0] - xy[a][0]), xy[a][1] + t * (xy[b][1] - xy[a][1]))
                d, u, j = min(_seg_dist(X, xy[edges[i][0]], xy[edges[i][1]]) + (i,) for i in chain)
                c, f, ck, cn, cr = edges[j]
                L = math.dist(xy[c], xy[f])
                if d <= half:
                    if u * L < 1.0:
                        m = c
                    elif (1.0 - u) * L < 1.0:
                        m = f
                    else:
                        m = new_node((xy[c][0] + u * (xy[f][0] - xy[c][0]), xy[c][1] + u * (xy[f][1] - xy[c][1])))
                        edges[j] = (c, m, ck, cn, cr)
                        edges.append((m, f, ck, cn, cr))
                else:
                    # the runway route stops short of the crossing: run it on, along the centreline, to there
                    ux, uy = (rb[0] - ra[0]) / rl, (rb[1] - ra[1]) / rl
                    sx = (X[0] - ra[0]) * ux + (X[1] - ra[1]) * uy
                    end = min({n for i in chain for n in edges[i][:2]},
                              key=lambda n: abs((xy[n][0] - ra[0]) * ux + (xy[n][1] - ra[1]) * uy - sx))
                    m = new_node(X)
                    edges.append((end, m, ck, cn, cr))
                near = next((n for n in (a, b) if math.dist(xy[n], xy[m]) < 0.5), None)
                if near is not None:
                    # the route's end lies on that node: the runway's node takes its place
                    edges[:] = [(m if x == near else x, m if y == near else y, *rest) for x, y, *rest in edges]
                else:
                    edges[k] = (a, m, kind, name, r)
                    edges.append((m, b, kind, name, r))
                return True
        return False
    for _ in range(len(edges)):
        if not one():
            break
    return _one_edge_per_pair(edges)


def _chains_to_crossings(edges, runway_geo, nodes, plane):
    """A route may cross a runway between its end and the first node of its chain (KPDX 10R: 15 m from the end, the chain starts
    at the first exit): the chain then runs on to the runway's end, so that _split_crossings finds the two. nodes gains the ends."""
    out = list(edges)
    for ri, (_rw, ra, rb) in enumerate(runway_geo):
        chain = [e for e in edges if e[4] == ri]
        if not chain:
            continue
        rl = math.dist(ra, rb) or 1.0; ux, uy = (rb[0] - ra[0]) / rl, (rb[1] - ra[1]) / rl
        along = lambda n: (plane.xy(*nodes[n])[0] - ra[0]) * ux + (plane.xy(*nodes[n])[1] - ra[1]) * uy
        ends = sorted({n for e in chain for n in e[:2]}, key=along)
        for n, end in ((ends[0], ra), (ends[-1], rb)):
            p = plane.xy(*nodes[n])
            if (along(n) if end is ra else rl - along(n)) < 1.0:
                continue
            if any(e[4] is None and n not in e[:2] and _proper_cross(p, end, plane.xy(*nodes[e[0]]), plane.xy(*nodes[e[1]])) is not None for e in edges):
                nodes.append(plane.latlon(*end)); k = len(nodes) - 1
                out.append(((k, n) if end is ra else (n, k)) + tuple(chain[0][2:]))
    return out


def _on_runway_centreline(xa, xb, runway_geo, lateral_m=5.0, max_angle_deg=10.0, beyond_m=5.0):
    """Index of the runway whose centreline this edge lies on (both ends
    within `lateral_m` of it, between its ends or `beyond_m` past one (KPDX 21), and parallel to it), else None."""
    ex, ey = xb[0] - xa[0], xb[1] - xa[1]
    elen = math.hypot(ex, ey)
    if elen < 1e-6:
        return None
    for ri, (_rw, p, q) in enumerate(runway_geo):
        rx, ry = q[0] - p[0], q[1] - p[1]
        rlen = math.hypot(rx, ry)
        if rlen < 1e-6:
            continue
        ux, uy = rx / rlen, ry / rlen
        if abs(ex * uy - ey * ux) / elen > math.sin(math.radians(max_angle_deg)):
            continue
        ok = True
        for x, y in (xa, xb):
            dx, dy = x - p[0], y - p[1]
            along = dx * ux + dy * uy
            if abs(dx * uy - dy * ux) > lateral_m or along < -beyond_m or along > rlen + beyond_m:
                ok = False
                break
        if ok:
            return ri
    return None


def _drop_route_islands(edge_rows, report):
    """Taxi route edges in a part of the network that reaches no runway edge go (with their 1204 rows): X-Plane 12 logs
    "Taxiway ... connects to a non-existing runway. X-Plane cannot build the taxi net" for such an island (KMFR: one
    two-node stub south of the GA apron) and then builds no taxi net at all. Kept when the airport has no runway edges."""
    groups, cur = [], None
    for row in edge_rows:
        if row.startswith("1202 "):
            cur = [row]
            groups.append(cur)
        elif cur is not None:
            cur.append(row)
    parent = {}

    def find(n):
        while parent.setdefault(n, n) != n:
            parent[n] = parent[parent[n]]
            n = parent[n]
        return n
    for g in groups:
        f = g[0].split()
        parent[find(f[1])] = find(f[2])
    live = {find(g[0].split()[1]) for g in groups if g[0].split()[4:5] == ["runway"]}
    if not live:
        return edge_rows
    kept = [g for g in groups if find(g[0].split()[1]) in live]
    if len(kept) < len(groups):
        report["taxi route island edges dropped"] = len(groups) - len(kept)
    return [row for g in kept for row in g]

def _network_rows(layout, plane, stock_block, airport_name, report):
    nodes = layout.taxi_nodes
    n_nodes = len(nodes)
    ids = {}
    node_rows = []

    def node_id(i):
        if i not in ids:
            ids[i] = len(ids)
            lat, lon = nodes[i]
            node_rows.append(f"1201 {lat:.8f} {lon:.8f} both {ids[i]} n{ids[i]}")
        return ids[i]

    runway_of_end = {}
    runway_geo = []
    for k, rw in enumerate(layout.runways):
        if rw.surface == _WATER:
            continue
        p, s = runway_ends(rw)
        runway_geo.append((rw, plane.xy(*p), plane.xy(*s)))
        for e in (rw.primary, rw.secondary):
            runway_of_end[e.name] = len(runway_geo) - 1

    edges = []  # (a, b, kind_token, name, runway_index or None)
    truck = []
    seen = set()
    for p in layout.taxi_paths:
        a, b = p.start, layout.path_end_node(p)
        if a == b or a >= n_nodes or b >= n_nodes or not (p.is_aircraft_route or p.is_vehicle_route):
            continue
        xa, xb = plane.xy(*nodes[a]), plane.xy(*nodes[b])
        if math.hypot(xa[0] - xb[0], xa[1] - xb[1]) < 0.5:
            continue
        key = (min(a, b), max(a, b), p.is_vehicle_route)
        if key in seen:
            continue
        seen.add(key)
        if p.is_vehicle_route:
            truck.append((a, b, p.name))
        elif p.kind == 2:
            ri = runway_of_end.get(p.name)
            rname = f"{runway_geo[ri][0].primary.name}/{runway_geo[ri][0].secondary.name}" if ri is not None else p.name
            edges.append((a, b, "runway", rname, ri))
        else:
            ri = _on_runway_centreline(xa, xb, runway_geo)
            if ri is not None:
                # MSFS often types the runway's own centreline path as a taxi
                # path; X-Plane's ATC needs it as a runway edge.
                rw = runway_geo[ri][0]
                edges.append((a, b, "runway", f"{rw.primary.name}/{rw.secondary.name}", ri))
            else:
                edges.append((a, b, _UNSIZED, p.name, None))
    if not edges and not truck:
        return []
    edges = _one_runway_chain(edges, runway_geo, nodes, plane)
    nodes = list(nodes)
    edges = _clip_runway_chains(edges, runway_geo, nodes, plane)
    edges = _chains_to_crossings(edges, runway_geo, nodes, plane)
    edges = _join_near_misses(edges, nodes, plane)
    edges = _split_crossings(edges, nodes, plane)
    edges = _join_near_misses(edges, nodes, plane)      # a node the split made next to another (KMSP H)
    edges = _bridge_islands(edges, nodes, plane, layout)
    edges = _runway_crossings(edges, runway_geo, nodes, plane)
    edges = _split_crossings(edges, nodes, plane)        # a link the bridging made across a route (CYYC)
    stock, cap, stands = _sizes(layout, stock_block)
    sizes = size_codes.route_sizes(edges, [plane.xy(*n) for n in nodes], {len(layout.taxi_points) + k: v[0] for k, v in stands.items()},
                                   [q for _rw, *ends in runway_geo for q in ends], stock, cap)
    edges = [e if z is None else (*e[:2], f"taxiway_{z[0]}", *e[3:]) for e, z in zip(edges, sizes)]
    given = edges
    edges = _widen_for_stands(edges, layout, nodes, plane, stands, [g[0] for g in runway_geo], _runway_users(layout, stock_block))
    sizes = [z and (e[2][-1], z[1] if e[2] == g[2] else "access") for e, g, z in zip(edges, given, sizes)]
    n_nodes = len(nodes)

    # Hot zones: from each runway's own edges, walk the network until a
    # hold-short node, staying within a band around the runway.
    adjacency = {}
    for e, (a, b, *_rest) in enumerate(edges):
        adjacency.setdefault(a, []).append(e)
        adjacency.setdefault(b, []).append(e)
    zones = [dict() for _ in edges]  # edge -> {"departure": set(), "arrival": set(), "ils": set()}
    n_points = len(layout.taxi_points)
    for ri, (rw, ra, rb) in enumerate(runway_geo):
        pair = f"{rw.primary.name},{rw.secondary.name}"
        queue = deque()
        visited_nodes = set()
        for e, edge in enumerate(edges):
            if edge[4] == ri:
                zones[e].setdefault("departure", set()).add(pair)
                zones[e].setdefault("arrival", set()).add(pair)
                for n in edge[:2]:
                    if n not in visited_nodes:
                        visited_nodes.add(n)
                        queue.append(n)
        visited_edges = set()
        while queue:
            n = queue.popleft()
            for e in adjacency.get(n, ()):
                if edges[e][4] is not None or e in visited_edges:
                    continue
                visited_edges.add(e)
                other = edges[e][1] if edges[e][0] == n else edges[e][0]
                if _dist_to_segment(plane.xy(*nodes[other]), ra, rb) > _HOT_ZONE_BAND_M:
                    continue
                zones[e].setdefault("departure", set()).add(pair)
                zones[e].setdefault("arrival", set()).add(pair)
                point = layout.taxi_points[other] if other < n_points else None
                if point is not None and point.is_hold_short:
                    if point.is_ils_hold:
                        zones[e].setdefault("ils", set()).add(pair)
                    continue
                if other not in visited_nodes:
                    visited_nodes.add(other)
                    queue.append(other)

    rows = []
    edge_rows = []
    hot = 0
    for e, (a, b, kind, name, _ri) in enumerate(edges):
        ia, ib = node_id(a), node_id(b)
        edge_rows.append(f"1202 {ia} {ib} twoway {kind} {_token(name, '')}".rstrip())
        if zones[e] and kind != "runway":
            hot += 1
        for phase in ("departure", "arrival", "ils"):
            if phase in zones[e]:
                edge_rows.append(f"1204 {phase} {','.join(sorted(zones[e][phase]))}")
    truck_rows = []
    for a, b, name in truck:
        truck_rows.append(f"1206 {node_id(a)} {node_id(b)} twoway {_token(name, '')}".rstrip())
    if not truck_rows and stock_block:
        # MSFS defined no vehicle roads: carry the stock ground-vehicle
        # topology over onto this network by nearest node.
        used = sorted(ids, key=ids.get)
        native_positions = [nodes[i] for i in used]
        for new_a, new_b, direction in apt_dat._remap_truck_edges(
                apt_dat._parse_stock_taxi_nodes(stock_block), apt_dat._parse_stock_truck_edges(stock_block),
                native_positions):
            truck_rows.append(f"1206 {new_a} {new_b} {direction}")
    edge_rows = _drop_route_islands(edge_rows, report)
    # each written route with its size and where that came from, for msfs_terrain.geojson
    size_of = {(str(ids[e[0]]), str(ids[e[1]])): (e, z) for e, z in zip(edges, sizes) if z}
    layout.route_sizes = [{"name": e[3], "line": [[round(x, 8) for x in nodes[n][::-1]] for n in e[:2]], "size": z[0], "size_from": z[1]}
                          for e, z in (size_of[tuple(r.split()[1:3])] for r in edge_rows if r.startswith("1202 ") and r.split()[4] != "runway")]
    for z in layout.route_sizes:
        report[f"taxi routes size {z['size']}"] = report.get(f"taxi routes size {z['size']}", 0) + 1
    # a node no taxi or vehicle edge uses any more (island dropped above): WED drops it on import, so leave it out
    used_ids = set()
    for r in edge_rows + truck_rows:
        f = r.split()
        if f[0] in ("1202", "1206"):
            used_ids.update(f[1:3])
    n_before = len(node_rows)
    node_rows = [r for r in node_rows if r.split()[4] in used_ids]
    if len(node_rows) < n_before:
        report["unused taxi nodes left out"] = n_before - len(node_rows)
        # X-Plane finds a 1202/1206 row's nodes by their place in the 1201 list, so the kept nodes are numbered
        # 0..n-1 again ("Road edge has bad dst node" in Log.txt otherwise, CYYC 2026-12-18)
        renum = {}
        for k, r in enumerate(node_rows):
            f = r.split()
            renum[f[4]] = str(k)
            f[4] = str(k)
            if len(f) > 5 and f[5].startswith("n") and f[5][1:].isdigit():
                f[5] = f"n{k}"
            node_rows[k] = " ".join(f)

        def _remap(rs):
            out = []
            for r in rs:
                f = r.split()
                if f[0] in ("1202", "1206"):
                    f[1], f[2] = renum[f[1]], renum[f[2]]
                    r = " ".join(f)
                out.append(r)
            return out
        edge_rows, truck_rows = _remap(edge_rows), _remap(truck_rows)
    rows.append(f"1200 {_text(airport_name)}".rstrip())
    rows += node_rows + edge_rows + truck_rows
    report["taxi network nodes"] = len(node_rows)
    report["taxi network edges"] = len(edges)
    report["hot-zone taxi edges"] = hot
    report["ground vehicle edges"] = len(truck_rows)
    return rows


GATE_AIRLINES_DIRS = []   # fork: extra folders searched first (set from PipelineOptions.gate_airlines_dir / XPAB_GATE_AIRLINES)


def _gate_airlines(ident):
    """fork: {name regex: [ICAO airline codes]} from data/gate_airlines/<ICAO>.json, for packages whose parking records
    carry no airlines (Jetbeam KPHX: 212 of 249 empty)."""
    import json as _json
    from pathlib import Path as _P
    import os as _os
    dirs = list(GATE_AIRLINES_DIRS) + [d for d in _os.environ.get("XPAB_GATE_AIRLINES", "").split(_os.pathsep) if d]
    dirs.append(str(_P(__file__).parent / "data" / "gate_airlines"))
    f = next((_P(d) / f"{(ident or '').upper()}.json" for d in dirs if (_P(d) / f"{(ident or '').upper()}.json").exists()), None)
    if f is None:
        return []
    return [(re.compile(k), v) for k, v in _json.loads(f.read_text()).items() if not k.startswith("_")]


def _stand_traffic(p):
    """X-Plane's traffic types for an MSFS stand (row 1300)."""
    if p.kind == 0x07:
        return "fighters"
    if p.kind == 0x0B:
        return "props"
    for least, types in ((26.0, "heavy|jets"), (16.0, "jets|turboprops"), (9.0, "turboprops|props")):
        if p.radius_m >= least:
            return types
    return "props|helos"


def _ramp_rows(layout, report, stock_block=None):
    rows = []
    sizes = _sizes(layout, stock_block)[2]
    layout.stand_sizes = []
    by_name = _gate_airlines(getattr(layout, "ident", ""))
    names = {}
    other, other_name = getattr(layout, "other_pack_airlines", None) or ({}, "")      # xplane_gate_airlines.py
    for k, p in enumerate(layout.parkings):
        if not is_aircraft_stand(p.kind):
            continue
        base = p.display_name or "Stand"
        names[base] = names.get(base, 0) + 1
        name = base if names[base] == 1 else f"{base}-{names[base]}"
        if p.kind in _GATES:
            location, ops = "gate", "airline"
        elif p.kind in _MILITARY:
            location, ops = "misc", "military"
        elif p.kind in _CARGO:
            location, ops = "misc", "cargo"
        else:
            location, ops = "tie_down", "general_aviation"
        r = p.radius_m
        types = _stand_traffic(p)
        rows.append(f"1300 {p.lat:.8f} {p.lon:.8f} {p.heading % 360.0:.2f} {location} {types} {_text(name)}")
        # XXX: MSFS authors' "any airline" (mkstudios EFHK)
        airlines = " ".join(a.lower() for a in p.airlines if len(a) == 3 and a.isalpha() and a.isascii() and a.upper() != "XXX")
        if not airlines and ops == "airline":
            airlines = next((" ".join(c.lower() for c in codes) for rx, codes in by_name if rx.search(name)), "")
            if airlines:
                report["gates given airlines"] = report.get("gates given airlines", 0) + 1
        if not airlines and ops in ("airline", "cargo") and other.get(k):
            airlines = " ".join(other[k])
            _r = f"gates given the airlines of {other_name}"
            report[_r] = report.get(_r, 0) + 1
        rows.append(f"1301 {sizes[k][0]} {ops} {airlines}".rstrip())
        layout.stand_sizes.append({"name": name, "at": [round(p.lon, 8), round(p.lat, 8)], "recorded_radius_m": round(r, 2), "size": sizes[k][0], "size_from": sizes[k][1]})
        report["ramp starts"] = report.get("ramp starts", 0) + 1
    return rows


def build_native_airport(layout, stock_block=None, runway_surface="transparent", painted_lines=False,
                         flatten=False, boundary_points=(), apron_surface=None, traced_pavement=None):
    """apt.dat rows for one airport from its decoded MSFS layout. Returns
    (rows, report) where report counts what was written, by kind.
    flatten: level the terrain inside the airport boundary (a fallback;
    X-Plane's own terrain is kept by default).
    boundary_points: more (lat, lon) the boundary must enclose (see
    points_near_airport)."""
    report = {}
    plane = _Plane(layout.lat, layout.lon)
    rows, ident, kind = _header(layout, stock_block)
    boundary = _boundary_rows(layout, boundary_points)
    rows += _metadata(layout, stock_block, ident, flatten and bool(boundary))
    # fork: with apron_surface (the ground bake's overlay mode) runways get X-Plane's own surface too, and its
    # markings: MSFS paints runway markings itself from the runway record, so packages don't drape their own
    quads = [_runway_quad(rw) for rw in layout.runways if rw.surface != _WATER]
    # the package bakes the runway's own surface and paint too (LSGG): X-Plane pavement goes under it as traced pavement
    # and the runway record stays transparent, so its markings are not drawn twice and the wear is not covered
    paved = getattr(traced_pavement, "covers", None)
    under = bool(paved and quads and paved(quads))
    runway_rows, light_objects = _runway_rows(layout, runway_surface != "native" and (apron_surface is None or under), report,
                                              markings=True, mesh_surface=getattr(traced_pavement, "runway_surface", None))
    rows += runway_rows
    rows += _pavement_rows(layout, report, apron_surface)
    if traced_pavement is not None:
        rows += _traced_rows(traced_pavement([] if under else quads), report)
    rows += _line_rows(layout, plane, painted_lines, report, stock_block)
    rows += boundary
    rows += _point_rows(layout, stock_block, kind, report)
    rows += light_objects
    rows += _frequency_rows(layout, stock_block, ident)
    rows += _flow_rows(layout, stock_block)
    layout.generated_flows = ""
    if not _stock_flow_rows(stock_block):
        flows, layout.generated_flows = default_flows(layout, stock_block)
        if flows:
            report["ATC flows made from the runways (X-Plane's airport has none)"] = sum(r.startswith("1000 ") for r in flows)
    rows += _network_rows(layout, plane, stock_block, _airport_name(layout, stock_block, ident), report)
    rows += _ramp_rows(layout, report, stock_block)
    return rows, report


def is_usable(layout):
    """X-Plane rejects an airport without a runway or helipad."""
    return layout is not None and bool(layout.runways or layout.helipads)
