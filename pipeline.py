"""
MSFS -> X-Plane conversion pipeline, independent of any UI.

main.py (the Tk GUI) and cli.py (headless) both call run_pipeline() with a
PipelineOptions and a PipelineHooks; nothing in here imports tkinter, so
the pipeline and its helpers can be imported and tested anywhere.
"""
import collections
import contextlib
import functools
import os
import sys
import re
import math
import shutil
import tempfile
import struct
import json
import hashlib
import logging
import pickle
import dataclasses
import datetime
import time
from pathlib import Path
from glob import escape as glob_escape
from dataclasses import dataclass
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
from PIL import Image, ImageDraw
import texture2ddecoder

import bgl_extractor
import dsf_compiler
import apt_dat
import apt_native
import obj_scale
import own_plants
import stock_fences
import texture_budget
import mesh_convert
import app_paths
import cache_utils
import gpu_accel
import structures
import terrain_dem
import terrain_fit
import ground_grid
import distance_models
import jetway_rig
import lamp_posts
import runway_clutter
import draped_merge
import scenery_viewer
import geo_transform
from mesh_convert import mesh_ir
from mesh_convert.convert import dds_file_is_xplane_loadable, decode_dds_bytes_to_png
from mesh_convert.convert import DEFAULT_GLASS_OPACITY as mesh_convert_glass_default
from mesh_convert.convert import flag_stray_vertices

# CONFIRMED REAL BUG this fixes: mesh_convert/convert.py (and any other
# module using logging.getLogger(__name__)) calls logger.info/warning
# throughout, but nothing in the real app ever configured a handler for
# the standard logging module -- Python's logging defaults to WARNING
# with no handler at all, so every info-level message (including ones
# describing exactly why a piece of content was dropped or reclassified)
# was silently discarded, in every real run, GUI or headless. Module-
# level (not inside a function) so it also re-runs in every
# ProcessPoolExecutor worker: Windows multiprocessing always uses
# "spawn", which re-imports this module fresh in each worker process
# before calling into cached_convert/mesh_convert.convert() there, so
# each worker independently gets its own configured handler too --
# without this, a handler set up only in the main process would still
# never see logger calls made inside a worker. Level and format match
# the one place this was already done, convert.py's own standalone
# __main__ block, so behavior there doesn't change.
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

# Scratch space next to the program, not the system temp drive (an
# extraction runs into GBs), or the per-user cache folder when the
# program's folder is read-only -- see app_paths.py. _SCRIPT_DIR is where
# the program is launched from (read-only lookups only).
_SCRIPT_DIR = app_paths.program_dir()
_LOCAL_TEMP_ROOT = app_paths.temp_dir()

# Last-resort library substitution for placements with no real MSFS model
# available at all (nothing extracted/converted to fall back to) -- never
# applied to anything we could actually convert, since the real geometry
# is always better than a stand-in. Matched by keyword against the
# normalized placement title (titles for the same object class vary by
# package/author, so no single exact string covers them all). Paths are
# real EXPORT declarations from an X-Plane 11 install's own library.txt.
LIBRARY_SUBSTITUTION_KEYWORDS = [
    ("windsock", "lib/airport/landscape/windsock_lit.obj"),
    ("wind_sock", "lib/airport/landscape/windsock_lit.obj"),
    ("wind sock", "lib/airport/landscape/windsock_lit.obj"),
    ("floodlight", "lib/airport/Common_Elements/Lighting/com_Flood_36m.obj"),
    ("flood_light", "lib/airport/Common_Elements/Lighting/com_Flood_36m.obj"),
    ("flood light", "lib/airport/Common_Elements/Lighting/com_Flood_36m.obj"),
    ("apronlight", "lib/airport/Common_Elements/Lighting/com_DownLight.obj"),
    ("apron_light", "lib/airport/Common_Elements/Lighting/com_DownLight.obj"),
    ("apron light", "lib/airport/Common_Elements/Lighting/com_DownLight.obj"),
    ("ramplight", "lib/airport/Common_Elements/Lighting/Dir_Ramp_Lit_Med.obj"),
    ("ramp_light", "lib/airport/Common_Elements/Lighting/Dir_Ramp_Lit_Med.obj"),
    ("ramp light", "lib/airport/Common_Elements/Lighting/Dir_Ramp_Lit_Med.obj"),
]

_COPY_SUFFIX_RE = re.compile(r"\s*\(copy\s*\d*\)\s*$", re.IGNORECASE)


def normalize_placement_title(title):
    if not title:
        return None
    return _COPY_SUFFIX_RE.sub("", title).strip().lower()


# Library-object stem <-> placement-title matching, for the GUID-miss
# fallback in the DSF step. MCX names a converted model file with an
# 8-hex library prefix and an MSFS _LOD<n> / _Static[_<32hex>] suffix
# that a placement's plain title never carries. Stripping both lets a
# titled placement resolve to a converted model even when a container/
# cache/library quirk broke its GUID path.
_LIB_STEM_PREFIX_RE = re.compile(r'^[0-9a-fA-F]{8}_')
_LIB_STEM_SUFFIX_RE = re.compile(r'(?:_Static(?:_[0-9a-fA-F]{32})?|_LOD\d+)+$', re.IGNORECASE)


def _model_stem_basename(name):
    if not name:
        return ""
    s = _LIB_STEM_PREFIX_RE.sub("", str(name).strip())
    s = _LIB_STEM_SUFFIX_RE.sub("", s)
    return s.strip("_").lower()


def build_title_stem_index(converted_stems_map):
    """{normalized basename -> converted-model stem}. On a collision,
    prefer a _Static (closed-pose) variant, then the shortest stem."""
    idx = {}
    for stem in converted_stems_map:
        key = _model_stem_basename(stem)
        if not key:
            continue
        cur = idx.get(key)
        if cur is None:
            idx[key] = stem
            continue
        cur_static, new_static = "static" in cur.lower(), "static" in stem.lower()
        if (new_static and not cur_static) or (new_static == cur_static and len(stem) < len(cur)):
            idx[key] = stem
    return idx


SKIP_SUBSTITUTION = "__SKIP__"  # sentinel: user explicitly chose to place nothing for this object


REPLACEMENT_MIN_HEIGHT = {}
REPLACEMENT_UNLESS_POLE = {}   # fork: key -> (radius m, height m); not placed where converted geometry rises that high that close


REPLACEMENT_AIM_AT_STAND = set()
AIM_STAND_REACH_M = 150.0


def _aim_lib_at_stands(dsf_tiles, stands):
    """Library flood masts marked "_aim_stand" (X-Plane's directional masts shine along their heading) are turned to face
    the nearest stand within AIM_STAND_REACH_M (owner 2026-12-18, CYYC: "they all point the same way, they should be aimed
    at their respective gates"). `stands`: [(lat, lon)]. Returns entries turned."""
    turned = 0
    for v in dsf_tiles.values():
        for e in v:
            if not e.pop("_aim_stand", False) or not stands:
                continue
            best = None
            for la, lo in stands:
                dn = (la - e["lat"]) * 111320.0
                de = (lo - e["lon"]) * 111320.0 * math.cos(math.radians(e["lat"]))
                d = math.hypot(de, dn)
                if d <= AIM_STAND_REACH_M and (best is None or d < best[0]):
                    best = (d, de, dn)
            if best and best[0] > 1.0:
                e["hdg"] = math.degrees(math.atan2(best[1], best[2])) % 360.0
                turned += 1
    return turned


def _drop_lib_on_own_poles(dsf_tiles, obj_dir, log=print):
    """A stock MSFS mast the package places on one of its own poles (FSimStudios CYYC: Asobo's apron light mast, on the old
    concourses' dark masts) would stand twice once its X-Plane stand-in goes in. Library entries marked "_unless_pole_m"
    (radius, height) are dropped where a converted object's geometry rises that high within that radius; the height keeps a
    concourse roof beside the mast from counting (CYYC: roofs ~14 m, the pack's poles 21 m). Returns entries dropped."""
    import numpy as _np
    conv = [e for v in dsf_tiles.values() for e in v if e.get("name")]
    cache, dropped = {}, 0

    def verts(name, top):
        if (name, top) not in cache:
            V = []
            try:
                for l in (Path(obj_dir) / f"{name}.obj").read_text(errors="replace").splitlines():
                    if l.startswith("VT "):
                        w = l.split(); V.append((float(w[1]), float(w[2]), float(w[3])))
            except (OSError, ValueError, IndexError):
                pass
            A = _np.array(V) if V else _np.zeros((0, 3))
            cache[(name, top)] = A[A[:, 1] >= top] if len(A) else A
        return cache[(name, top)]

    for k, v in dsf_tiles.items():
        keep = []
        for e in v:
            rt = e.pop("_unless_pole_m", None)
            if rt is None:
                keep.append(e); continue
            r, top = rt
            hit = False
            for c in conv:
                dn = (e["lat"] - c["lat"]) * 111320.0
                de = (e["lon"] - c["lon"]) * 111320.0 * math.cos(math.radians(c["lat"]))
                if abs(dn) > 600 or abs(de) > 600:
                    continue
                V = verts(c["name"], top)
                if not len(V):
                    continue
                h = math.radians(c["hdg"]); ch, sh = math.cos(h), math.sin(h)
                lx, lnz = de * ch - dn * sh, de * sh + dn * ch          # into the object's frame: x east, z = -north
                if (((V[:, 0] - lx) ** 2 + (V[:, 2] + lnz) ** 2) <= r * r).any():
                    hit = True; break
            if hit:
                dropped += 1
            else:
                keep.append(e)
        dsf_tiles[k] = keep
    return dropped


def load_object_replacements(*dirs):
    """Load the user's saved "this missing object -> that X-Plane library
    path" picks (written by pick_replacements.py, see message from the
    user asking for a browser to map unresolved ASOBO taxiway/runway/PAPI
    lights etc.). Looked for as object_replacements.json in each of `dirs`
    in turn (typically the source package dir, then the app dir), merged
    with later dirs winning. Keys are matched case-insensitively against
    a placement's GUID (braces and case irrelevant) and its normalized
    title. Value is an X-Plane 'lib/...' path, or "SKIP"/"" to
    deliberately place nothing (and stop re-reporting it as unresolved).
    A missing or unparseable file just contributes nothing."""
    out = {}
    for d in dirs:
        if not d:
            continue
        try:
            raw = json.loads((Path(d) / "object_replacements.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        entries = raw.get("replacements", raw) if isinstance(raw, dict) else {}
        if not isinstance(entries, dict):
            continue
        for k, v in entries.items():
            key = str(k).strip().strip("{}").lower()
            if isinstance(v, dict):
                if key and v.get("min_height_m") is not None:   # fork: only placed this high (rooftop items)
                    REPLACEMENT_MIN_HEIGHT[key] = float(v["min_height_m"])
                if key and v.get("aim_at_stand"):              # fork: a directional flood mast, turned to its stand
                    REPLACEMENT_AIM_AT_STAND.add(key)
                if key and v.get("unless_pole_m") is not None:  # fork: not on the package's own pole
                    REPLACEMENT_UNLESS_POLE[key] = (float(v["unless_pole_m"]), float(v.get("pole_min_height_m", 6.0)))
                v = v.get("library_path") or v.get("lib") or ""
            if not isinstance(v, str):
                continue
            if not key:
                continue
            v = v.strip()
            if not v or v.upper() == "SKIP":
                out[key] = SKIP_SUBSTITUTION
            else:
                out[key] = v
    return out


def _msguid_unswap(disp):
    """{AA78743D-9045-4885-BAAE-F910506C950C} -> the 32-hex-no-dash form
    bgl_extractor stores in a placement's 'guid' field. MS GUID text form
    is little-endian for its first 3 groups, so those bytes reverse."""
    x = str(disp).strip().strip("{}").replace("-", "")
    try:
        b = bytes.fromhex(x)
    except ValueError:
        return ""
    if len(b) != 16:
        return ""
    return (b[0:4][::-1] + b[4:6][::-1] + b[6:8][::-1] + b[8:16]).hex()


def load_simprop_names(pkg):
    """{placement-guid (32 hex) -> friendly name} from the package's own
    SimPropContainers/simPropContainers.json. That file lists every
    building-interior / attached-prop container the package defines, each
    with a readable 'descr' (LHBP_Terminal_Int_1_SimPropContainer,
    SHS_Clutter_ApronLight_001, ...) -- used to give the replacement
    picker a real name instead of a bare GUID for placements whose own
    title is blank. Missing/broken file -> {}."""
    out = {}
    try:
        raw = json.loads((Path(pkg) / "SimPropContainers" / "simPropContainers.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return out
    for e in (raw.get("content", []) if isinstance(raw, dict) else []):
        if not isinstance(e, dict):
            continue
        g = _msguid_unswap(e.get("guid", ""))
        d = (e.get("descr") or "").strip()
        if g and d:
            out[g] = d
    return out


def resolve_library_substitution(title, guid=None, approximate=False, replacements=None):
    """Returns a library_path to substitute for a missing placement, the
    SKIP_SUBSTITUTION sentinel (user chose to place nothing), or None.

    `replacements` (from load_object_replacements) is checked FIRST and
    wins over everything -- an explicit user pick for this exact object,
    keyed by GUID or normalized title. Then the built-in exact keyword
    (substring) match against LIBRARY_SUBSTITUTION_KEYWORDS, checked
    regardless of `approximate`. Only when both find nothing AND
    `approximate` is explicitly enabled (the GUI's "Approximate name-
    matching" toggle, off by default) does this fall back to a fuzzy
    (difflib, standard-library -- not a hosted/external AI service)
    string-similarity match against the same keyword list."""
    normalized = normalize_placement_title(title)
    if replacements:
        for key in (guid, normalized):
            if not key:
                continue
            hit = replacements.get(str(key).strip().strip("{}").lower())
            if hit:
                return SKIP_SUBSTITUTION if hit.upper() in ("SKIP", SKIP_SUBSTITUTION) else hit
    if not normalized:
        return None
    for keyword, lib_path in LIBRARY_SUBSTITUTION_KEYWORDS:
        if keyword in normalized:
            return lib_path
    if not approximate:
        return None
    import difflib
    keywords = [k for k, _ in LIBRARY_SUBSTITUTION_KEYWORDS]
    matches = difflib.get_close_matches(normalized, keywords, n=1, cutoff=0.6)
    if not matches:
        return None
    matched_keyword = matches[0]
    return next(lib_path for keyword, lib_path in LIBRARY_SUBSTITUTION_KEYWORDS if keyword == matched_keyword)


def _dilate_mask(mask, r):
    """Binary dilation of a 2-D bool array by `r` cells, 8-connected
    (includes diagonals) so a single occupied cell grows to a (2r+1)
    square. Used to give the road-exclusion footprint a skirt past the
    outermost placed object."""
    if r <= 0:
        return mask
    out = mask
    for _ in range(int(r)):
        m = out
        d = m.copy()
        d[:-1, :] |= m[1:, :]
        d[1:, :] |= m[:-1, :]
        d[:, :-1] |= m[:, 1:]
        d[:, 1:] |= m[:, :-1]
        d[:-1, :-1] |= m[1:, 1:]
        d[1:, 1:] |= m[:-1, :-1]
        d[:-1, 1:] |= m[1:, :-1]
        d[1:, :-1] |= m[:-1, 1:]
        out = d
    return out


def _greedy_rects_from_mask(mask):
    """Cover every True cell of a 2-D bool array with a small set of
    axis-aligned rectangles (greedy: grab the widest run on a row, then
    grow it downward as far as the whole span stays True and unclaimed).
    Returns a list of (row0, col0, row1, col1) inclusive tuples. Not a
    minimal cover, but blobby airport footprints decompose into only a
    few dozen rectangles, which is what matters for the emitted
    sim/exclude_net prop count."""
    ny, nx = mask.shape
    used = np.zeros_like(mask)
    rects = []
    for y in range(ny):
        x = 0
        while x < nx:
            if mask[y, x] and not used[y, x]:
                x1 = x
                while x1 + 1 < nx and mask[y, x1 + 1] and not used[y, x1 + 1]:
                    x1 += 1
                y1 = y
                while (y1 + 1 < ny and mask[y1 + 1, x:x1 + 1].all()
                       and not used[y1 + 1, x:x1 + 1].any()):
                    y1 += 1
                used[y:y1 + 1, x:x1 + 1] = True
                rects.append((y, x, y1, x1))
                x = x1 + 1
            else:
                x += 1
    return rects


def _built_up_exclusion_rects(lats, lons, cell_m=200.0, dilate=1, min_points=5, max_rects=80):
    """Axis-aligned lat/lon rectangles that cover ONLY where this
    conversion actually placed objects -- for the roads/rail
    (sim/exclude_net / sim/exclude_str) exclusion, so default X-Plane car
    roads get suppressed over the airport's real built-up footprint but
    NOT out in the surrounding fields (the user's note: the old single
    4.5km radius box was "a bit too big").

    Rasterises every placement onto a ~`cell_m` grid, dilates it
    `dilate` cell(s) so a road hugging the outermost building's edge is
    still covered, then greedy-rectangles the occupied mask. Coarsens the
    grid and retries if the result needs more than `max_rects` rects.
    Returns [] (caller falls back to the fixed-radius box) when there are
    fewer than `min_points` placements, a stray far-flung coordinate
    would blow the grid up, or even the coarsest grid stays too
    fragmented."""
    pts = [(la, lo) for la, lo in zip(lats, lons) if la is not None and lo is not None]
    if len(pts) < min_points:
        return []
    arr = np.asarray(pts, dtype=np.float64)
    lat0, lon0 = float(arr[:, 0].min()), float(arr[:, 1].min())
    ref_lat = float(arr[:, 0].mean())
    m_per_deg_lat, m_per_deg_lon = geo_transform.metres_per_degree(ref_lat)
    m_per_deg_lon = max(m_per_deg_lon, 1e-6)

    chosen = None
    for _cell in (cell_m, cell_m * 2, cell_m * 4, cell_m * 8, cell_m * 16):
        xs = (arr[:, 1] - lon0) * m_per_deg_lon
        ys = (arr[:, 0] - lat0) * m_per_deg_lat
        gx = np.floor(xs / _cell).astype(np.int64)
        gy = np.floor(ys / _cell).astype(np.int64)
        nx = int(gx.max()) + 1
        ny = int(gy.max()) + 1
        if nx * ny > 4_000_000:      # pathological -- would allocate >0.5 GB; stop entirely
            return []
        if max(nx, ny) > 1200:       # spans >200km at this cell size -- not a real airport footprint; try coarser
            continue
        occ = np.zeros((ny, nx), dtype=bool)
        occ[gy, gx] = True
        occ = _dilate_mask(occ, dilate)
        rects = _greedy_rects_from_mask(occ)
        if len(rects) <= max_rects:
            chosen = (_cell, rects)
            break
    if chosen is None:  # too few points survived, or a stray coordinate kept every grid too big/fragmented
        return []

    _cell, rects = chosen
    pad_lat = 5.0 / m_per_deg_lat
    pad_lon = 5.0 / m_per_deg_lon
    out = []
    for (gy0, gx0, gy1, gx1) in rects:
        out.append({
            "west":  lon0 + (gx0 * _cell) / m_per_deg_lon - pad_lon,
            "east":  lon0 + ((gx1 + 1) * _cell) / m_per_deg_lon + pad_lon,
            "south": lat0 + (gy0 * _cell) / m_per_deg_lat - pad_lat,
            "north": lat0 + ((gy1 + 1) * _cell) / m_per_deg_lat + pad_lat,
        })
    return out


def _points_in_polygon(px, py, poly_x, poly_y):
    """Vectorized ray-casting point-in-polygon test (crossing-number
    algorithm). px/py: 1-D arrays of query points. poly_x/poly_y: the
    polygon's own vertices, in order (implicitly closed -- the last
    vertex connects back to the first). Returns a bool array, one per
    query point. No external geometry library in this project (numpy +
    Pillow only), so this is a from-scratch, dependency-free
    implementation of the standard algorithm."""
    n = len(poly_x)
    inside = np.zeros(len(px), dtype=bool)
    j = n - 1
    for i in range(n):
        xi, yi = poly_x[i], poly_y[i]
        xj, yj = poly_x[j], poly_y[j]
        # Edge (j -> i) crosses the horizontal ray from (px, py) iff its
        # two endpoints straddle py, and the edge's own X at that Y is
        # to the right of px -- each qualifying crossing flips "inside".
        straddles = (yi > py) != (yj > py)
        with np.errstate(divide="ignore", invalid="ignore"):
            x_at_y = xj + (py - yj) * (xi - xj) / (yi - yj)
        crosses = straddles & (px < x_at_y)
        inside ^= crosses
        j = i
    return inside


def _polygon_interior_exclusion_rects(boundary_points, cell_m=100.0, max_rects=80):
    """Axis-aligned lat/lon rectangles that tightly cover a REAL boundary
    ring's own INTERIOR shape -- not just its bounding box. A long, thin
    runway-shaped boundary (or an L-shaped/irregular airport perimeter)
    has a bounding box far larger than the ring itself; rasterizing the
    ring's actual interior and greedy-rectangling that mask (same
    pattern as _built_up_exclusion_rects) stays tight to the real shape
    instead. boundary_points: [(lat, lon), ...] ring vertices (as
    apt_dat.extract_boundary_ring returns them). Returns [] for a
    degenerate ring (fewer than 3 points) or if the rasterized grid would
    be pathologically large."""
    if len(boundary_points) < 3:
        return []
    arr = np.asarray(boundary_points, dtype=np.float64)
    lats, lons = arr[:, 0], arr[:, 1]
    lat0, lon0 = float(lats.min()), float(lons.min())
    ref_lat = float(lats.mean())
    m_per_deg_lat, m_per_deg_lon = geo_transform.metres_per_degree(ref_lat)
    m_per_deg_lon = max(m_per_deg_lon, 1e-6)

    poly_x = (lons - lon0) * m_per_deg_lon
    poly_y = (lats - lat0) * m_per_deg_lat

    chosen = None
    for _cell in (cell_m, cell_m * 2, cell_m * 4, cell_m * 8):
        nx = int(np.ceil(float(poly_x.max()) / _cell)) + 1
        ny = int(np.ceil(float(poly_y.max()) / _cell)) + 1
        if nx * ny > 4_000_000:
            return []
        if max(nx, ny) > 1200:
            continue
        gy, gx = np.meshgrid(np.arange(ny), np.arange(nx), indexing="ij")
        cell_cx = (gx.ravel() + 0.5) * _cell
        cell_cy = (gy.ravel() + 0.5) * _cell
        inside = _points_in_polygon(cell_cx, cell_cy, poly_x, poly_y)
        mask = inside.reshape(ny, nx)
        if not mask.any():
            continue
        mask = _dilate_mask(mask, 1)
        rects = _greedy_rects_from_mask(mask)
        if len(rects) <= max_rects:
            chosen = (_cell, rects)
            break
    if chosen is None:
        return []

    _cell, rects = chosen
    pad_lat = 5.0 / m_per_deg_lat
    pad_lon = 5.0 / m_per_deg_lon
    out = []
    for (gy0, gx0, gy1, gx1) in rects:
        out.append({
            "west":  lon0 + (gx0 * _cell) / m_per_deg_lon - pad_lon,
            "east":  lon0 + ((gx1 + 1) * _cell) / m_per_deg_lon + pad_lon,
            "south": lat0 + (gy0 * _cell) / m_per_deg_lat - pad_lat,
            "north": lat0 + ((gy1 + 1) * _cell) / m_per_deg_lat + pad_lat,
        })
    return out


def _convex_hull_2d(points):
    """Andrew's monotone chain, from scratch (no external geometry
    library, matching this project's own convention -- see
    _points_in_polygon). points: Nx2 array of (x, z). Returns hull
    vertices in CCW order as an (M, 2) array; M can be 1 or 2 for a
    degenerate (single point / collinear) input."""
    pts = np.unique(np.asarray(points, dtype=np.float64), axis=0)
    if len(pts) < 3:
        return pts
    order = np.lexsort((pts[:, 1], pts[:, 0]))
    pts = pts[order]

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    lower = []
    for p in pts:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], p) <= 0:
            lower.pop()
        lower.append(p)
    upper = []
    for p in pts[::-1]:
        while len(upper) >= 2 and cross(upper[-2], upper[-1], p) <= 0:
            upper.pop()
        upper.append(p)
    return np.array(lower[:-1] + upper[:-1])


def _rasterize_footprint_mask(xz, tris, cell_m, max_cells=2_000_000):
    """Rasterizes a 2-D footprint onto a cell_m-resolution boolean grid.
    xz: (N, 2) local X/Z vertex positions. tris: (M, 3) int array of
    triangle indices into xz, or None/empty. Fills every real triangle via
    Pillow's polygon fill (measured ~3us/triangle -- even a combined
    multi-part placement with a few hundred thousand triangles rasterizes
    in well under a second, so this is cheap enough to run per placement).
    Falls back to filling just the convex hull as one solid polygon when
    tris is empty (a lights-only/point-cloud sidecar with no faces, or a
    test fixture that only supplies corner positions) -- still a real
    filled area, not per-edge boxes.

    Escalates cell_m (doubling, same retry pattern as
    _built_up_exclusion_rects/_polygon_interior_exclusion_rects) if the
    grid would exceed max_cells. Returns (mask, x_min, z_min, actual_cell)
    or (None, None, None, None) if nothing usable was rasterized."""
    x_min, z_min = float(xz[:, 0].min()), float(xz[:, 1].min())
    x_max, z_max = float(xz[:, 0].max()), float(xz[:, 1].max())
    span_x, span_z = max(x_max - x_min, 1e-6), max(z_max - z_min, 1e-6)

    _cell = cell_m
    for _cell in (cell_m, cell_m * 2, cell_m * 4, cell_m * 8, cell_m * 16):
        nx = max(1, int(math.ceil(span_x / _cell)) + 1)
        nz = max(1, int(math.ceil(span_z / _cell)) + 1)
        if nx * nz <= max_cells:
            break
    else:
        return None, None, None, None

    img = Image.new("L", (nx, nz), 0)
    draw = ImageDraw.Draw(img)
    if tris is not None and len(tris):
        px = (xz[:, 0] - x_min) / _cell
        pz = (xz[:, 1] - z_min) / _cell
        for a, b, c in tris:
            draw.polygon([(px[a], pz[a]), (px[b], pz[b]), (px[c], pz[c])], fill=255)
    else:
        hull = _convex_hull_2d(xz)
        if len(hull) >= 3:
            poly = [((hx - x_min) / _cell, (hz - z_min) / _cell) for hx, hz in hull]
            draw.polygon(poly, fill=255)
        elif len(hull) == 2:
            (hx0, hz0), (hx1, hz1) = hull
            draw.line([((hx0 - x_min) / _cell, (hz0 - z_min) / _cell),
                       ((hx1 - x_min) / _cell, (hz1 - z_min) / _cell)], fill=255, width=1)
        else:
            return None, None, None, None

    mask = np.asarray(img, dtype=bool)
    if not mask.any():
        return None, None, None, None
    return mask, x_min, z_min, _cell


def _placement_world_footprints(obj_dir, footprint_candidates):
    """For each placement in footprint_candidates ([(generated_stems,
    base_lat, base_lon, heading_deg), ...]): (base_lat, base_lon, pts,
    tris) -- pts the placement's real geometry turned into the world frame
    (metres east, metres south of its anchor), tris its triangles as
    indices into pts (None when the sidecars carry no faces). Placements
    with no sidecar or no geometry are skipped.

    All of a placement's stems (per-material siblings of one model) form
    one footprint. Stray vertices (flag_stray_vertices) are dropped with
    every triangle using them, so one corrupt point far from the model
    doesn't stretch its footprint. Terrain-fit copies aren't needed: they
    don't change an object's footprint."""
    sidecar_cache = {}
    for generated_stems, base_lat, base_lon, heading_deg in footprint_candidates:
        xz_parts = []
        tri_parts = []
        offset = 0
        for stem in generated_stems:
            if stem in sidecar_cache:
                positions, indices = sidecar_cache[stem]
            else:
                sidecar = mesh_ir.sidecar_path_for(obj_dir / f"{stem}.obj")
                positions, indices = None, None
                if sidecar.exists():
                    try:
                        ir = mesh_ir.load(sidecar)
                        if len(ir.positions):
                            not_stray = ~flag_stray_vertices(ir.positions)
                            if not_stray.all():
                                positions = ir.positions[:, [0, 2]]
                                indices = ir.indices
                            elif not_stray.any():
                                positions = ir.positions[not_stray][:, [0, 2]]
                                new_index = np.cumsum(not_stray) - 1
                                tri = np.asarray(ir.indices, dtype=np.int64).reshape(-1, 3)
                                keep = not_stray[tri].all(axis=1)
                                indices = new_index[tri[keep]].ravel()
                    except (OSError, EOFError, pickle.UnpicklingError):
                        positions, indices = None, None
                sidecar_cache[stem] = (positions, indices)
            if positions is None:
                continue
            xz_parts.append(positions)
            if indices is not None and len(indices) >= 3:
                tri_parts.append(np.asarray(indices, dtype=np.int64).reshape(-1, 3) + offset)
            offset += len(positions)
        if not xz_parts:
            continue
        xz = np.concatenate(xz_parts, axis=0)
        tris = np.concatenate(tri_parts, axis=0) if tri_parts else None
        # The object's local x/z turned by its heading: x east, z south.
        # Exclusions are always north/south/east/west boxes, so footprints
        # are cut into rectangles in this frame, never the object's own.
        h = math.radians(heading_deg)
        cos_h, sin_h = math.cos(h), math.sin(h)
        world = np.column_stack((xz[:, 0] * cos_h - xz[:, 1] * sin_h,
                                 xz[:, 0] * sin_h + xz[:, 1] * cos_h))
        yield base_lat, base_lon, world, tris


def _close_mask(mask, r):
    """Morphological closing by `r` cells: gaps up to ~2r cells wide
    between occupied areas are filled, outer edges stay where they were."""
    if r <= 0:
        return mask
    return ~_dilate_mask(~_dilate_mask(mask, r), r)


def _merge_rects_with_slack(rects, mask, slack):
    """Fewer, larger rectangles: two touching rectangles are replaced by
    the box around both whenever at most `slack` of that box is empty
    (False in mask). Rectangles are (row0, col0, row1, col1) inclusive."""
    if slack <= 0 or len(rects) < 2:
        return rects
    ny, nx = mask.shape
    sat = np.zeros((ny + 1, nx + 1), dtype=np.int64)
    sat[1:, 1:] = mask.astype(np.int64).cumsum(axis=0).cumsum(axis=1)

    def filled(y0, x0, y1, x1):
        return int(sat[y1 + 1, x1 + 1] - sat[y0, x1 + 1] - sat[y1 + 1, x0] + sat[y0, x0])

    bucket = 16
    rects = list(rects)
    changed = True
    while changed:
        changed = False
        alive = [True] * len(rects)
        cells = {}
        for i, (y0, x0, y1, x1) in enumerate(rects):
            for by in range(y0 // bucket, y1 // bucket + 1):
                for bx in range(x0 // bucket, x1 // bucket + 1):
                    cells.setdefault((by, bx), []).append(i)
        for i in range(len(rects)):
            if not alive[i]:
                continue
            y0, x0, y1, x1 = rects[i]
            near = set()
            for by in range(max(y0 - 1, 0) // bucket, (y1 + 1) // bucket + 1):
                for bx in range(max(x0 - 1, 0) // bucket, (x1 + 1) // bucket + 1):
                    near.update(cells.get((by, bx), ()))
            for j in sorted(near):
                if j == i or not alive[j]:
                    continue
                s0, t0, s1, t1 = rects[j]
                if s0 > y1 + 1 or y0 > s1 + 1 or t0 > x1 + 1 or x0 > t1 + 1:
                    continue
                b = (min(y0, s0), min(x0, t0), max(y1, s1), max(x1, t1))
                area = (b[2] - b[0] + 1) * (b[3] - b[1] + 1)
                if area - filled(*b) <= slack * area:
                    y0, x0, y1, x1 = rects[i] = b
                    alive[j] = False
                    changed = True
        rects = [r for r, a in zip(rects, alive) if a]
    return rects


def _join_aligned_rects(rects):
    """Joins rectangles (row0, col0, row1, col1) that continue each other
    exactly -- same rows and touching columns, or the reverse -- as happens
    where a block boundary cut one area in two."""
    rects = list(rects)
    changed = True
    while changed:
        changed = False
        for along_rows in (True, False):
            groups = {}
            for r in rects:
                groups.setdefault((r[0], r[2]) if along_rows else (r[1], r[3]), []).append(r)
            out = []
            for group in groups.values():
                group.sort(key=lambda r: r[1] if along_rows else r[0])
                cur = group[0]
                for r in group[1:]:
                    if (r[1] == cur[3] + 1) if along_rows else (r[0] == cur[2] + 1):
                        cur = (min(cur[0], r[0]), min(cur[1], r[1]), max(cur[2], r[2]), max(cur[3], r[3]))
                        changed = True
                    else:
                        out.append(cur)
                        cur = r
                out.append(cur)
            rects = out
    return rects


# How the pipeline draws exclusions (see _per_object_exclusion_rects):
# 3 m cells, gaps up to ~10 m between objects closed, objects under 3 m
# across left out, rectangles joined where at most 30% of the joined box
# is empty ground, 1 m margin. On a busy test airport this cut ~9000
# rectangles to ~320 for ~3% more excluded area.
EXCLUSION_GRID = {"cell_m": 3.0, "close_m": 10.0, "min_side_m": 3.0, "slack": 0.3, "pad_m": 1.0}
_EXCLUSION_BLOCK_CELLS = 1024
_EXCLUSION_MAX_RECT_BLOCKS = 64  # a package rectangle larger than this many blocks is kept as given


def _per_object_exclusion_rects(obj_dir, footprint_candidates, pad_m=0.5, cell_m=1.0,
                                close_m=0.0, min_side_m=0.0, slack=0.0, extra_rects=(), stats=None):
    """Exclusion rectangles covering the ground the converted objects
    stand on, and not the empty ground between them.

    Every placement's real triangles (_placement_world_footprints) are
    drawn into one shared grid of cell_m cells in the world frame, along
    with extra_rects (the package's own exclusion boxes, {west, east,
    south, north}). Then:

    - close_m: gaps up to about this wide between neighbouring objects
      are filled (morphological closing), so a cluster of buildings and
      their props becomes one area instead of dozens of islands;
    - min_side_m: objects smaller than this across (a bench, a sign) are
      not drawn on their own: default scenery around them doesn't clash;
    - the area is cut into north/south/east/west rectangles
      (_greedy_rects_from_mask), and touching rectangles are joined where
      the box around them is at most `slack` empty ground
      (_merge_rects_with_slack);
    - each rectangle is padded by pad_m on every side, in the world frame,
      so the margin is the same at any heading.

    The grid is processed in blocks of _EXCLUSION_BLOCK_CELLS cells, so a
    scenery with objects kilometres apart doesn't allocate one huge grid.
    Returns [] when nothing has a usable footprint. stats (a dict), if
    given, gets "footprints": how many placements were drawn.
    """
    shapes = []
    found = 0
    for base_lat, base_lon, world, tris in _placement_world_footprints(obj_dir, footprint_candidates):
        found += 1
        span = world.max(axis=0) - world.min(axis=0)
        if min_side_m > 0 and float(span.max()) < min_side_m:
            continue
        shapes.append((base_lat, base_lon, world, tris))
    if stats is not None:
        stats["footprints"] = found
    boxes = []
    for r in extra_rects or ():
        w, e = sorted((r["west"], r["east"]))
        s, n = sorted((r["south"], r["north"]))
        if e > w and n > s:
            boxes.append((w, e, s, n))
    if not shapes and not boxes:
        return []

    if shapes:
        ref_lat, ref_lon = shapes[0][0], shapes[0][1]
    else:
        ref_lat, ref_lon = (boxes[0][2] + boxes[0][3]) / 2.0, (boxes[0][0] + boxes[0][1]) / 2.0
    m_lat, m_lon = geo_transform.metres_per_degree(ref_lat)
    m_lon = max(m_lon, 1e-6)

    # Everything in one frame: metres east and metres south of ref.
    items = []  # (kind, data, e0, e1, s0, s1)
    for base_lat, base_lon, world, tris in shapes:
        pts = world + np.array([(base_lon - ref_lon) * m_lon, -(base_lat - ref_lat) * m_lat])
        lo, hi = pts.min(axis=0), pts.max(axis=0)
        items.append(("mesh", (pts, tris), lo[0], hi[0], lo[1], hi[1]))
    kept_as_given = []
    block_m = cell_m * _EXCLUSION_BLOCK_CELLS
    for w, e, s, n in boxes:
        e0, e1 = (w - ref_lon) * m_lon, (e - ref_lon) * m_lon
        s0, s1 = -(n - ref_lat) * m_lat, -(s - ref_lat) * m_lat
        if (e1 - e0) * (s1 - s0) > _EXCLUSION_MAX_RECT_BLOCKS * block_m * block_m:
            kept_as_given.append({"west": w, "east": e, "south": s, "north": n})
            continue
        items.append(("box", None, e0, e1, s0, s1))

    close_r = int(math.ceil(close_m / (2.0 * cell_m))) if close_m > 0 else 0
    margin = close_r + 2
    margin_m = margin * cell_m
    blocks = {}
    for idx, (_kind, _data, e0, e1, s0, s1) in enumerate(items):
        for bx in range(int(math.floor((e0 - margin_m) / block_m)), int(math.floor((e1 + margin_m) / block_m)) + 1):
            for by in range(int(math.floor((s0 - margin_m) / block_m)), int(math.floor((s1 + margin_m) / block_m)) + 1):
                blocks.setdefault((by, bx), []).append(idx)

    n_cells = _EXCLUSION_BLOCK_CELLS
    grid_rects = []
    for (by, bx), members in sorted(blocks.items()):
        origin_e = bx * block_m - margin_m
        origin_s = by * block_m - margin_m
        size = n_cells + 2 * margin
        img = Image.new("L", (size, size), 0)
        draw = ImageDraw.Draw(img)
        for idx in members:
            kind, data, e0, e1, s0, s1 = items[idx]
            if kind == "box":
                draw.rectangle([(e0 - origin_e) / cell_m, (s0 - origin_s) / cell_m,
                                (e1 - origin_e) / cell_m, (s1 - origin_s) / cell_m], fill=255)
                continue
            pts, tris = data
            px = (pts[:, 0] - origin_e) / cell_m
            py = (pts[:, 1] - origin_s) / cell_m
            if tris is not None and len(tris):
                t = np.asarray(tris); X, Y = px[t], py[t]
                here = (X.max(1) >= -2) & (X.min(1) <= size + 2) & (Y.max(1) >= -2) & (Y.min(1) <= size + 2)     # the others draw nothing
                for xy in np.stack([X[here], Y[here]], 2).reshape(-1, 6).tolist():
                    draw.polygon(xy, fill=255)
            else:
                hull = _convex_hull_2d(np.column_stack((px, py)))
                if len(hull) >= 3:
                    draw.polygon([(float(x), float(y)) for x, y in hull], fill=255)
                elif len(hull) == 2:
                    draw.line([tuple(map(float, hull[0])), tuple(map(float, hull[1]))], fill=255, width=1)
                elif len(hull) == 1:
                    draw.point([tuple(map(float, hull[0]))], fill=255)
        mask = np.asarray(img, dtype=bool)
        if not mask.any():
            continue
        mask = _close_mask(mask, close_r)[margin:margin + n_cells, margin:margin + n_cells]
        if not mask.any():
            continue
        rects = _merge_rects_with_slack(_greedy_rects_from_mask(mask), mask, slack)
        row0, col0 = by * n_cells, bx * n_cells
        grid_rects.extend((y0 + row0, x0 + col0, y1 + row0, x1 + col0) for y0, x0, y1, x1 in rects)

    out = []
    for gy0, gx0, gy1, gx1 in _join_aligned_rects(grid_rects):
        east0 = gx0 * cell_m - pad_m
        east1 = (gx1 + 1) * cell_m + pad_m
        south0 = gy0 * cell_m - pad_m
        south1 = (gy1 + 1) * cell_m + pad_m
        out.append({
            "west": ref_lon + east0 / m_lon,
            "east": ref_lon + east1 / m_lon,
            "south": ref_lat - south1 / m_lat,
            "north": ref_lat - south0 / m_lat,
        })
    return out + kept_as_given


# Vulkan Format Mapping for KTX2
VK_FORMAT_BC1_RGB_UNORM_BLOCK  = 131
VK_FORMAT_BC1_RGBA_UNORM_BLOCK = 133
VK_FORMAT_BC3_UNORM_BLOCK      = 137
VK_FORMAT_BC4_UNORM_BLOCK      = 139
VK_FORMAT_BC5_UNORM_BLOCK      = 141
VK_FORMAT_BC5_SNORM_BLOCK      = 142
VK_FORMAT_BC7_UNORM_BLOCK      = 145
VK_FORMAT_R8G8B8A8_UNORM       = 37
VK_FORMAT_ASTC_4x4_UNORM_BLOCK = 157
VK_FORMAT_ASTC_4x4_SRGB_BLOCK  = 158

try:
    import zstandard
except ImportError:
    zstandard = None

try:
    import zlib as _zlib_module
except ImportError:
    _zlib_module = None

# KTX2 supercompressionScheme values (KTX2 spec)
_KTX2_SUPERCOMPRESSION_NONE   = 0
_KTX2_SUPERCOMPRESSION_BASIS  = 1  # true ETC1S+BasisLZ -- needs the real Basis transcoder, not decodable here
_KTX2_SUPERCOMPRESSION_ZSTD   = 2
_KTX2_SUPERCOMPRESSION_ZLIB   = 3


def _build_dds_bytes(width, height, level_bytes_list, fourcc, dxgi_format=None, block_size=16):
    """Builds a DDS file (magic + DDS_HEADER, with a DDS_HEADER_DXT10
    extension when dxgi_format is given) wrapping level_bytes_list
    UNCHANGED -- a pure container rewrap, not a recompress: the GPU-
    native block data X-Plane's own DDS loader reads is bit-for-bit
    identical to what the source KTX2 already had. level_bytes_list is
    every mip level's own bytes, level 0 (base/highest-res) first,
    concatenated in that order after the header -- DDS has no per-level
    framing of its own, just a flat byte stream at the sizes implied by
    width/height halving each level, so all this does is concatenate
    them in the right order with the right header fields.

    Sets DDSD_MIPMAPCOUNT/DDSCAPS_MIPMAP/DDSCAPS_COMPLEX and a real
    dwMipMapCount when there's more than one level -- CONFIRMED REAL
    BUG this fixes: X-Plane 11's own DDS loader rejects a single-level
    file outright ("missing texture" in its own Log.txt, even with
    fully valid magic bytes and a correct legacy FourCC), confirmed by
    a byte-for-byte header comparison against a different, real,
    working MSFS->X-Plane converter's own DDS output for the exact same
    source texture (dwMipMapCount=11 for a 1024x1024 texture, all three
    of those flags/caps set -- this project's single-level output had
    none of them).

    Byte offsets (fourCC at 84, level-0 data starting at 128, or 148
    with a DX10 header) match mesh_convert.convert.decode_dds_bytes_to_
    png's own reader exactly -- it only reads level 0, which is
    correct: any further mip data after it is simply extra trailing
    bytes that reader never looks at."""
    DDSD_CAPS = 0x1
    DDSD_HEIGHT = 0x2
    DDSD_WIDTH = 0x4
    DDSD_PIXELFORMAT = 0x1000
    DDSD_LINEARSIZE = 0x80000
    DDSD_MIPMAPCOUNT = 0x20000
    DDSCAPS_TEXTURE = 0x1000
    DDSCAPS_COMPLEX = 0x8
    DDSCAPS_MIPMAP = 0x400000
    DDPF_FOURCC = 0x4

    blocks_w = max(1, (width + 3) // 4)
    blocks_h = max(1, (height + 3) // 4)
    linear_size = blocks_w * blocks_h * block_size  # level 0's own size only, regardless of mip count
    flags = DDSD_CAPS | DDSD_HEIGHT | DDSD_WIDTH | DDSD_PIXELFORMAT | DDSD_LINEARSIZE
    caps = DDSCAPS_TEXTURE
    mip_count = 0
    n_levels = len(level_bytes_list)
    if n_levels > 1:
        flags |= DDSD_MIPMAPCOUNT
        caps |= DDSCAPS_COMPLEX | DDSCAPS_MIPMAP
        mip_count = n_levels

    header_pre_pf = struct.pack("<7I11I", 124, flags, height, width, linear_size, 0, mip_count, *([0] * 11))
    pixelformat = struct.pack("<2I4s5I", 32, DDPF_FOURCC, fourcc, 0, 0, 0, 0, 0)
    caps_block = struct.pack("<5I", caps, 0, 0, 0, 0)
    out = b"DDS " + header_pre_pf + pixelformat + caps_block
    if dxgi_format is not None:
        out += struct.pack("<5I", dxgi_format, 3, 0, 1, 0)  # resourceDimension=3 (TEXTURE2D)
    return out + b"".join(level_bytes_list)


def _bc5_snorm_to_unorm_bytes(data):
    """See the identical helper in mesh_convert/convert.py for the full
    explanation: texture2ddecoder.decode_bc5 only implements the UNORM
    (unsigned) endpoint convention, so BC5_SNORM normal-map data needs its
    two endpoint bytes per 8-byte half-block bias-flipped (XOR 0x80) before
    decoding, or you get garish rainbow noise instead of a normal map."""
    arr = np.frombuffer(data, dtype=np.uint8)
    n_blocks = len(arr) // 16
    if n_blocks == 0:
        return data
    blocks = arr[: n_blocks * 16].reshape(n_blocks, 16).copy()
    blocks[:, 0] ^= 0x80
    blocks[:, 1] ^= 0x80
    blocks[:, 8] ^= 0x80
    blocks[:, 9] ^= 0x80
    tail = data[n_blocks * 16:]
    return blocks.tobytes() + bytes(tail)


def _decompress_supercompressed(raw_bytes, scheme):
    """Undo container-level supercompression (Zstd/ZLIB) on a KTX2 level's
    payload. This is independent of the block format (BC7/ASTC/etc) that's
    compressed *inside* it -- it's just generic byte compression layered on
    top to shrink the package on disk. Returns None if it can't be handled."""
    if scheme == _KTX2_SUPERCOMPRESSION_ZSTD:
        if zstandard is None:
            return None
        return zstandard.ZstdDecompressor().decompress(raw_bytes)
    if scheme == _KTX2_SUPERCOMPRESSION_ZLIB:
        if _zlib_module is None:
            return None
        return _zlib_module.decompress(raw_bytes)
    return raw_bytes


def _clean_texture_stem(file_path):
    """Shared by clean_texture_name and decode_or_repackage_ktx2: the
    stem (no extension) after stripping MSFS's compound source
    extensions. Must stay in sync with
    mesh_convert.convert.clean_texture_stem (the compound-extension list
    is duplicated, not shared, since this one runs standalone during
    Step 2's bulk pre-decode pass before mesh_convert is even involved).
    Includes .tif/.tif.ktx2/.tif.dds since some packages (e.g. iniBuilds'
    EGLC) ship source textures as .TIF."""
    name = Path(file_path).name.lower()
    for ext in ['.png.ktx2', '.png.dds', '.tif.ktx2', '.tif.dds',
                '.jpg.ktx2', '.jpg.dds', '.jpeg.ktx2', '.jpeg.dds', '.tga.ktx2', '.tga.dds', '.bmp.ktx2', '.bmp.dds',
                '.ktx2', '.dds', '.tga', '.tiff', '.tif', '.jpg', '.jpeg', '.png']:
        if name.endswith(ext):
            return name[:-len(ext)]
    return name


def clean_texture_name(file_path):
    """Strips MSFS compound extensions to return a clean .png filename for
    X-Plane. See _clean_texture_stem for the actual stripping logic."""
    return _clean_texture_stem(file_path) + ".png"


def _available_memory_gb():
    """Currently-available physical RAM in GB, or None if it can't be
    determined (never raises)."""
    if sys.platform != "win32":
        return None
    try:
        import ctypes

        class MEMORYSTATUSEX(ctypes.Structure):
            _fields_ = [
                ("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                ("sullAvailExtendedVirtual", ctypes.c_ulonglong),
            ]

        stat = MEMORYSTATUSEX()
        stat.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat))
        return stat.ullAvailPhys / (1024 ** 3)
    except Exception:
        return None


def pool_worker_count():
    """os.cpu_count(), capped down when available RAM is tight. GPU fork
    note: unlike the original thread pools (which shared one process's
    memory), each process-pool worker carries its own full Python+numpy+
    PIL interpreter plus whatever a large/complex model (e.g. a multi-part
    terminal building) peaks at while converting -- on a memory-modest
    machine, running a full os.cpu_count() of those simultaneously can hit
    MemoryError where the single-process thread version wouldn't have.
    Budgets ~1.5GB of currently-available RAM per worker (generous for the
    overwhelming majority of models) and only pulls the worker count down
    when that's actually tight; well-specced machines are unaffected."""
    cpu_workers = os.cpu_count() or 1
    avail_gb = _available_memory_gb()
    if avail_gb is None:
        return cpu_workers
    mem_workers = max(1, int(avail_gb / 1.5))
    return max(1, min(cpu_workers, mem_workers))


PLACEMENT_REPORT_NAME = "msfs2xp_placements.csv"


def _fixed_from(entry):
    """What the height of a row at a fixed height counts from, in words"""
    src = entry.get("_src") or {}
    return {"flatten": "author's ground", "ribbon": "author's ground", "heightmap": "author's ground", "seated": "solved from the model on the author's ground",
            "terrain": "a container's ground solved from its gates, or X-Plane's default terrain"}.get(entry.get("_from")) or ("MSL as the package states it" if src.get("kind") == "msl" else "not recorded")


def _write_placement_report(path, cands, obj_dir, dsf_tiles, airport_alt):
    """One CSV row per converted placement: where its height came from and
    what each step did to it -- for tracking down an object that floats or
    sinks (open it in a spreadsheet, filter by model name or position)."""
    import csv
    placed = {id(o) for objects in dsf_tiles.values() for o in objects}
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["model", "title", "source", "lat", "lon", "heading", "msfs_alt_m", "msfs_alt_is_agl",
                    "airport_alt_m", "height_above_ground_m", "recenter_lift_m", "agl_before_fixes_m",
                    "model_height_m", "solid_parts", "draped_parts", "terrain_fit", "ground_lift_m",
                    "final_parts"])
        for c in cands:
            entries = c["stem_entries"]
            solid = [s for s, (_e, _fa, d, _r) in entries.items() if not d]
            draped = [s for s, (_e, _fa, d, _r) in entries.items() if d]
            ys = []
            for s in solid:
                ir = terrain_fit._load_ir(obj_dir, s)
                if ir is not None and len(ir.positions):
                    ys += [float(ir.positions[:, 1].min()), float(ir.positions[:, 1].max())]
            final = []
            for s, (e, _fa, _d, _r) in entries.items():
                if id(e) not in placed:
                    final.append(f"{s}=removed")
                else:
                    final.append(f"{e.get('name')}@{e.get('agl', 0.0):+.2f}")
            reasons = sorted({r for (_e, _fa, _d, r) in entries.values()})
            w.writerow([
                c.get("model", ""), c.get("title", ""), c.get("source", ""),
                f"{c['abs_lat']:.7f}", f"{c['abs_lon']:.7f}", f"{c.get('hdg', 0.0):.1f}",
                "" if c.get("alt") is None else f"{c['alt']:.3f}",
                "" if c.get("is_agl") is None else ("yes" if c["is_agl"] else "no (MSL)"),
                "" if airport_alt is None else f"{airport_alt:.3f}",
                f"{c.get('height_offset', 0.0):+.3f}", f"{-c.get('mid_y', 0.0):+.3f}",
                f"{c.get('agl', 0.0):+.3f}", f"{max(ys) - min(ys):.2f}" if ys else "",
                len(solid), len(draped), " ".join(reasons), f"{c.get('ground_lift', 0.0):+.3f}",
                " ".join(final),
            ])
        # what stands on a library object or was added beside the placements above: its stated height, for every row at a fixed height
        told = {id(c["src"]) for c in cands if c.get("src") is not None}
        for objects in dsf_tiles.values():
            for o in objects:
                s = o.get("_src")
                if s is None or id(s) in told:
                    continue
                told.add(id(s)); msl = s["kind"] == "msl"
                w.writerow([s["model"], "", "library", f"{s['at'][0]:.7f}", f"{s['at'][1]:.7f}", f"{s['hdg']:.1f}", "", "no (MSL)" if msl else "yes",
                            "" if airport_alt is None else f"{airport_alt:.3f}", f"{s['height'] - (airport_alt or 0.0 if msl else 0.0):+.3f}", f"{s['lift']:+.3f}",
                            "", "", 0, 0, "", "", str(o.get("name") or o.get("lib") or s["model"])])


_TFIT_SUFFIX = re.compile(r"_tfit_[0-9a-f]+$")


def _attach_bare_lights(dsf_tiles, obj_dir, converted_stems_map):
    """lamp_posts.attach_to_lamps over the placed objects: a bare light is
    a placed model that converted into a lights-only object and nothing
    else."""
    light_only = {stems[0] for stems in converted_stems_map.values()
                  if len(stems) == 1 and stems[0].endswith("_lights")}
    bare = {o["name"] for objects in dsf_tiles.values() for o in objects
            if o.get("name") and _TFIT_SUFFIX.sub("", o["name"]) in light_only}
    if not bare:
        return 0, 0
    cache = {}

    def load(name):
        if name not in cache:
            sidecar = mesh_ir.sidecar_path_for(obj_dir / f"{name}.obj")
            try:
                cache[name] = mesh_ir.load(sidecar) if sidecar.exists() else None
            except (OSError, EOFError, pickle.UnpicklingError):
                cache[name] = None
        return cache[name]

    # a mesh part can be named '..._lights' too, from its material (KPDX's 'iby_lights'): that model is no bare light
    bare = {n for n in bare if (ir := load(n)) is None or not len(ir.positions)}
    return lamp_posts.attach_to_lamps(dsf_tiles, load, bare)


BUILDING_MIN_SIDE_M = 10.0    # a placed model this long...
BUILDING_MIN_HEIGHT_M = 3.0   # ...and this tall counts as a building others can stand in


def _buildings(cands, obj_dir):
    """inside(lat, lon, own) -> True when the point is within the footprint
    of a placed building other than the candidate `own`."""
    cell = 100.0
    index = {}
    for c in cands:
        ext = terrain_fit.model_extent(obj_dir, [s for s, v in c["stem_entries"].items() if not v[2]])
        if ext is None or ext.get("rigid") is None:
            continue
        if (max(ext["x1"] - ext["x0"], ext["z1"] - ext["z0"]) < BUILDING_MIN_SIDE_M
                or ext["rigid"][1] - ext["rigid"][0] < BUILDING_MIN_HEIGHT_M):
            continue
        m_lat, m_lon = geo_transform.metres_per_degree(c["abs_lat"])
        r = math.hypot(max(abs(ext["x0"]), abs(ext["x1"])), max(abs(ext["z0"]), abs(ext["z1"])))
        n, e = c["abs_lat"] * m_lat, c["abs_lon"] * m_lon
        for i in range(int((n - r) // cell), int((n + r) // cell) + 1):
            for j in range(int((e - r) // cell), int((e + r) // cell) + 1):
                index.setdefault((i, j), []).append((c, ext))

    def inside(lat, lon, own):
        m_lat, m_lon = geo_transform.metres_per_degree(lat)
        for c, ext in index.get((int(lat * m_lat // cell), int(lon * m_lon // cell)), ()):
            if c is own:
                continue
            x, z = geo_transform.latlon_offset_to_local(c["abs_lat"], c["abs_lon"], c["hdg"], lat, lon)
            if ext["x0"] <= x <= ext["x1"] and ext["z0"] <= z <= ext["z1"]:
                return True
        return False
    return inside


def _settle_flat_airport_objects(cands, obj_dir, dsf_tiles, ground):
    """runway_clutter.py: for every placement standing on the airport
    ground (not inside a building), drop the solid parts of small flat
    clutter and drape large flat sheets onto the terrain. Returns
    (dropped, draped) placement counts."""
    if not ground:
        return 0, 0
    drop = set()
    dropped = draped = 0
    in_building = _buildings(cands, obj_dir)
    for c in cands:
        if in_building(c["abs_lat"], c["abs_lon"], c):
            continue
        stems = [s for s, (_e, _fa, is_draped, _r) in c["stem_entries"].items() if not is_draped]
        if not stems or not ground.contains(c["abs_lat"], c["abs_lon"]):
            continue
        irs = [terrain_fit._load_ir(obj_dir, s) for s in stems]
        kind = runway_clutter.classify(irs, c.get("agl"))
        if kind == "drop":
            drop.update(id(c["stem_entries"][s][0]) for s in stems)
            dropped += 1
        elif kind == "drape":
            for s, ir in zip(stems, irs):
                entry = c["stem_entries"][s][0]
                if ir is None or not len(ir.positions):
                    drop.add(id(entry))
                    continue
                name = f"{s}_drp"
                path = obj_dir / f"{name}.obj"
                if not path.exists():
                    flat = ir.positions.copy()
                    flat[:, 1] = 0.0
                    sheet = dataclasses.replace(
                        ir, name=name, positions=flat, draped=True, tilted=False, lod_far=None,
                        draped_layer_group=runway_clutter.DRAPED_LAYER_GROUP,
                        draped_layer_offset=runway_clutter.DRAPED_LAYER_OFFSET)
                    mesh_ir.write_obj8(sheet, path)
                    mesh_ir.save(sheet, mesh_ir.sidecar_path_for(path))
                entry["name"] = name
                entry["agl"] = 0.0
            draped += 1
    if drop:
        for key, objects in dsf_tiles.items():
            dsf_tiles[key] = [o for o in objects if id(o) not in drop]
    return dropped, draped


_PATH_BLOCK = "ANIM_trans_begin sim/time/total_running_time_sec"


def _paths_on_terrain(dsf_tiles, obj_dir, ground_at):
    """An object driving a looping path (a bus round the airport) was
    animated at its anchor's ground height all the way round. Each placed
    one gets a copy whose path keys are raised or lowered to the ground
    under each point of the path (convert() records the path in an
    .autoplay.json beside the object). ground_at(lat, lon): the height
    every other object is fitted to there (see _ground_at). Returns how
    many were adjusted."""
    adjusted = 0
    for objects in dsf_tiles.values():
        for e in objects:
            name = e.get("name")
            if not name:
                continue
            side = obj_dir / f"{name}.autoplay.json"
            if not side.is_file():
                continue
            try:
                path = json.loads(side.read_text(encoding="utf-8"))
                lines = (obj_dir / f"{name}.obj").read_text(encoding="utf-8").splitlines(keepends=True)
            except (OSError, ValueError):
                continue
            ground = ground_at(e["lat"], e["lon"])
            if ground is None:
                continue
            px, _py, pz = path["pivot"]
            dys = []
            for _t, dx, _dy, dz in path["keys"]:
                lat, lon = geo_transform.local_offset_to_latlon(e["lat"], e["lon"], e.get("hdg", 0.0), px + dx, pz + dz)
                g = ground_at(lat, lon)
                dys.append(0.0 if g is None else g - ground)
            try:
                start = next(i for i, l in enumerate(lines) if l.startswith(_PATH_BLOCK))
            except StopIteration:
                continue
            k = 0
            for i in range(start + 1, len(lines)):
                if not lines[i].startswith("ANIM_trans_key"):
                    break
                parts = lines[i].split()
                if k < len(dys):
                    parts[3] = f"{float(parts[3]) + dys[k]:.5f}"
                lines[i] = " ".join(parts) + "\n"
                k += 1
            key = "%.7f_%.7f_%.2f" % (e["lat"], e["lon"], e.get("hdg", 0.0))
            new = f"{name}_rt_{hashlib.md5(key.encode()).hexdigest()[:10]}"
            (obj_dir / f"{new}.obj").write_text("".join(lines), encoding="utf-8")
            e["name"] = new
            e["_path"] = True
            adjusted += 1
    return adjusted


def _ground_at(grid, xplane_root):
    """lat, lon -> the height objects are fitted to there: the shared
    ground grid's, or X-Plane's terrain outside it."""
    def at(lat, lon):
        h = grid.height(lat, lon) if grid is not None else None
        return h if h is not None else terrain_dem.get_elevation(xplane_root, lat, lon)
    return at


def _converter_version():
    """The commit of this converter: the app says it, else git, else ''"""
    if os.environ.get("MSFS2XP_COMMIT"):
        return os.environ["MSFS2XP_COMMIT"]
    if getattr(sys, "frozen", False):                        # XPAirportBuilder lists there what it was built from
        try:
            return str(json.loads((Path(sys._MEIPASS) / "BUILD_INFO").read_text()).get("msfs2xp") or "")[:10]
        except (AttributeError, OSError, ValueError):
            return ""
    try:
        import subprocess
        return subprocess.run(["git", "-C", str(Path(__file__).resolve().parent), "rev-parse", "--short=10", "HEAD"],
                              capture_output=True, text=True, timeout=5).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return ""


def _worker_terrain_setup(flat_zones, area):
    """A spawned worker (Windows) starts without the parent's terrain
    settings."""
    if flat_zones is not None and terrain_dem.flat_zones() != flat_zones:
        terrain_dem.set_flat_zones(flat_zones)
    if area is not None and terrain_dem.area() != tuple(round(float(v), 3) for v in area):
        terrain_dem.set_area(area)


class _StandingModels:
    """Every placed model for msfs_patch.ground: (lat, lon, heading, height MSL or None, height over the ground, vertices, triangles).
    Can be gone through more than once: the cuttings are looked for first, the ground after that"""

    def __init__(self, dsf_tiles, obj_dir):
        self.args = dsf_tiles, obj_dir

    def __iter__(self):
        return _standing_models(*self.args)


def _standing_models(dsf_tiles, obj_dir):
    """Every placed model for msfs_patch.ground: (lat, lon, heading, height MSL or None, height over the ground, vertices, triangles)"""
    models = {}
    for objects in dsf_tiles.values():
        for o in objects:
            if o.get("name") and not distance_models.is_far(o["name"]):
                models.setdefault((o["lat"], o["lon"], o["hdg"], o.get("msl"), o.get("agl", 0.0)), []).append(o["name"])
    for key, names in models.items():
        v, t, n = [], [], 0
        for ir in (terrain_fit._load_ir(Path(obj_dir), name) for name in names):
            if ir is not None and not ir.draped and len(ir.indices):
                v.append(np.asarray(ir.positions)); t.append(np.asarray(ir.indices).reshape(-1, 3) + n); n += len(ir.positions)
        if v:
            yield (*key, np.concatenate(v), np.concatenate(t))


def _small_ones_on_terrain(dsf_tiles, obj_dir, authored, on_kept):
    """Small objects standing on ground the patch leaves to the real terrain (msfs_patch.ground) go from a fixed height to their
    height over the ground: on the author's plate they stood on it, on the terrain drawn there they would hang or sink."""
    import msfs_patch
    groups = {}
    for objects in dsf_tiles.values():
        for o in objects:
            if o.get("msl") is not None and not o.get("_rigid"):
                groups.setdefault((o["lat"], o["lon"], o["hdg"], o["msl"]), []).append(o)
    count = 0
    for (lat, lon, _, msl), objects in groups.items():
        core = authored.core_at(lat, lon)
        if core is None or not -1.0 < msl - core[2] < 1.5 or on_kept(lat, lon):
            continue
        e = terrain_fit.model_extent(obj_dir, [o["name"] for o in objects if o.get("name")])
        if e is not None and max(e["x1"] - e["x0"], e["z1"] - e["z0"]) >= msfs_patch.BIG_M:
            continue
        for o in objects:
            del o["msl"]
            o["agl"] = 0.0 if abs(msl - core[2]) < 0.01 else msl - core[2]
            count += 1
    return count


def _seat_on_shapes(placements, authored, stem_of, stems_map, offsets, obj_dir, containers, terrain, log=None):
    """Sets p["ground_z"] on the placements of large models whose origin no shape of the package covers, where the model itself tells
    the ground's height (msfs_patch.Seats). What stands on one point (a split model's pieces, its distant version, its clutter) has one
    ground. Returns how many points."""
    import msfs_patch
    whole, seats, count, loose, free = {}, None, 0, [], []
    for p in placements:
        if p.get("lat") is None or p.get("is_agl") is False or "ground_lat" in p:
            continue
        stem = stem_of(p)
        if stem and stem in stems_map:
            whole.setdefault((round(p["lat"], 5), round(p["lon"], 5)), []).append((stem, p))
    extents = {}

    def large(stem):
        if stem not in extents:
            e = terrain_fit.model_extent(obj_dir, stems_map[stem])
            extents[stem] = e is not None and max(e["x1"] - e["x0"], e["z1"] - e["z0"]) >= msfs_patch.BIG_M
        return extents[stem]

    def meshes(rows):
        parts = []
        for stem, p in rows:
            if distance_models.is_far(stem):
                continue
            mx, my, mz = offsets.get(stem.lower(), (0.0, 0.0, 0.0)); hdg = p["hdg"]
            la, lo = geo_transform.local_offset_to_latlon(p["lat"], p["lon"], hdg, mx, mz)
            for ir in (terrain_fit._load_ir(Path(obj_dir), s) for s in stems_map[stem]):
                if ir is not None and not ir.draped and len(ir.indices):
                    parts.append((la, lo, hdg, (p.get("height_offset") or 0.0) + my, np.asarray(ir.positions), structures.seen_index(ir.positions, np.asarray(ir.indices).reshape(-1, 3))))
        return parts
    for rows in whole.values():
        if not any(p.get("_split") or large(stem) for stem, p in rows):
            continue
        lat, lon, above = rows[0][1]["lat"], rows[0][1]["lon"], max(p.get("height_offset") or 0.0 for _, p in rows)
        if authored.core_at(lat, lon) is not None:
            continue
        if above >= authored.RAISED_M and any(abs(a - lat) < 1e-4 and abs(o - lon) < 1e-4 for a, o in containers):
            continue                                         # over a container's ground, solved from the gates
        guess = terrain(lat, lon)
        if guess is None:
            continue
        parts = meshes(rows)
        seats = seats or msfs_patch.Seats(authored.fc)
        z = seats.ground(parts, guess)
        if z is None:
            z = seats.feet(parts)                            # its lowest points on the author's shapes
        free.append((rows, parts, guess if z is None else z, seats.sure, z is not None))
        if z is not None:
            count += 1
            for _, p in rows:
                p["ground_z"] = z
        elif above >= authored.RAISED_M:
            loose.append((rows, parts, guess))
    count += _join_raised(loose, whole, authored, seats, containers, large, meshes)
    return count + _join_sections(free, seats, log)


LONG_M = 80.0


def _join_sections(free, seats, log=None):
    """Two models over ground no shape covers that run on into each other with one cross-section (msfs_patch.same_section) get one
    height: the one whose decks told its ground keeps it, then one seated another way, then the larger. Only long ones of different models:
    copies side by side (car rows, corridors) are alike without joining. free: [(rows, parts, ground, its decks told, seated)]."""
    import msfs_patch
    items = []
    for rows, parts, ground, sure, seated in free:
        ground = rows[0][1].get("ground_z", ground)
        tris = [np.take(msfs_patch._world(la, lo, h, v, seats.fwd) + [0, 0, above + ground], t, axis=0) for la, lo, h, above, v, t in parts if len(t)]
        c, a = msfs_patch.level_faces(tris) if tris else (np.zeros((0, 3)), np.zeros(0))
        if len(a) and np.ptp(c[:, :2], axis=0).max() > LONG_M:
            items.append((sure, seated or "ground_z" in rows[0][1], float(a.sum()), rows, ground, c, a))
    items.sort(key=lambda i: i[:3], reverse=True); count = 0
    for k, (_, seated, _, rows, ground, c, a) in enumerate(items):
        for _, _, _, first, _, d, b in items[:k]:
            if first[0][0] == rows[0][0] or (c[:, :2].min(0) > d[:, :2].max(0) + 8).any() or (d[:, :2].min(0) > c[:, :2].max(0) + 8).any():
                continue
            step = msfs_patch.same_section((c, a), (d, b))
            if step is not None and abs(step) > 0.05:
                for _, p in rows:
                    p["ground_z"] = ground + step
                c[:, 2] += step; count += not seated
                if log:
                    log(f"{rows[0][0]} runs on into {first[0][0]}: moved {step:+.2f} m to meet it.", "info")
                break
    return count


def _join_raised(loose, whole, authored, seats, containers, large, meshes):
    """Sets p["ground_z"] on raised models over ground no shape covers, from the models of known ground they run on into
    (msfs_patch.joint_step). KDFW's Skylink track counts its 15 m from a point 145 m beside it, where X-Plane's terrain lay 7 m over the
    author's. The joint alone does not tell, garages side by side step by a storey: the height has to be what the package gives
    the ground beside that point too, or be no more off than terrains differ. Returns how many."""
    if not loose:
        return 0
    import msfs_patch
    import numpy as np

    def faces(parts, ground):
        tris = [np.take(msfs_patch._world(la, lo, h, v, seats.fwd) + [0, 0, above + ground], t, axis=0) for la, lo, h, above, v, t in parts if len(t)]
        return msfs_patch.level_faces(tris) if tris else None
    waiting = [(rows, f, guess) for rows, parts, guess in loose if (f := faces(parts, guess)) is not None and len(f[0])]
    boxes = [(f[0][:, :2].min(0) - msfs_patch.JOINT_REACH_M, f[0][:, :2].max(0) + msfs_patch.JOINT_REACH_M) for _, f, _ in waiting]
    mine = {id(rows) for rows, _, _ in waiting}; known = []
    for rows in whole.values():
        if id(rows) in mine or not any(large(stem) for stem, _ in rows):
            continue
        p = rows[0][1]; core = authored.core_at(p["lat"], p["lon"]); ground = p["ground_z"] if "ground_z" in p else core[2] if core else None
        if ground is None:
            ground = next((z for (a, o), z in containers.items() if abs(a - p["lat"]) < 1e-4 and abs(o - p["lon"]) < 1e-4), None)
        f = faces(meshes(rows), ground) if ground is not None else None
        if f is not None and len(f[0]) and any((f[0][:, :2].min(0) < hi).all() and (f[0][:, :2].max(0) > lo).all() for lo, hi in boxes):
            known.append(f)
    count = 0
    while waiting and known:
        c, a = (np.concatenate(x) for x in zip(*known)); found = None
        for k, (rows, f, guess) in enumerate(waiting):
            step = msfs_patch.joint_step(f, (c, a))
            if step is None:
                continue
            p = rows[0][1]; beside = seats._round([(p["lat"], p["lon"])], 50.0)
            if abs(step) < 1.5 or len(beside) and np.abs(beside - guess - step).min() < 0.5:
                found = k, step
                break
        if found is None:
            break
        k, step = found; rows, f, guess = waiting.pop(k); known.append((f[0] + [0, 0, step], f[1])); count += 1
        for _, p in rows:
            p["ground_z"] = guess + step
    return count


def _corridor_models(gates, placements, authored, stem_of, stems_map, offsets, obj_dir):
    """The models that may end at a gate, for jetway_mounts.container_grounds: those on ground the package shapes (container
    None) and those attached to a container where it shapes none. Nothing when no such container is there."""
    def container_of(p):
        if "ground_lat" not in p or authored.core_at(p["ground_lat"], p["ground_lon"]) is not None:
            return None
        # (containers of one airport stand on one point to within millimetres: KDFW's terminals A and D)
        return (round(p["ground_lat"], 5), round(p["ground_lon"], 5)) if (p.get("height_offset") or 0.0) >= authored.RAISED_M else False
    rows = [(container_of(p), p) for p in placements if not (p.get("is_agl") is False)]
    if not any(c for c, _ in rows):
        return []
    extents, verts, out = {}, {}, []
    for container, p in rows:
        stem = stem_of(p)
        if container is False or not stem or stem not in stems_map:
            continue
        stems = tuple(stems_map[stem])
        if stems not in extents:
            extents[stems] = terrain_fit.model_extent(obj_dir, stems)
        e = extents[stems]
        if e is None or e["rigid"] is None or max(e["x1"] - e["x0"], e["z1"] - e["z0"]) < 10.0:
            continue
        mx, my, mz = offsets.get(stem.lower(), (0.0, 0.0, 0.0))
        lat, lon = geo_transform.local_offset_to_latlon(p["lat"], p["lon"], p["hdg"], mx, mz)
        reach = math.hypot(max(-e["x0"], e["x1"]), max(-e["z0"], e["z1"])) + 5.0
        m_lon = 111320.0 * math.cos(math.radians(lat))
        if not any(math.hypot((g[0] - lat) * 111132.0, (g[1] - lon) * m_lon) < reach for g in gates):
            continue
        if stems not in verts:
            verts[stems] = [ir.positions for ir in (terrain_fit._load_ir(Path(obj_dir), s) for s in stems)
                            if ir is not None and len(ir.positions) and not ir.draped]
        above = p.get("height_offset") or 0.0
        if container is None:
            base = authored.under(p, lat, lon, above)
            if base is None:
                continue
            above += base[2]
        out += [(container, lat, lon, p["hdg"], above + my, v) for v in verts[stems]]
    return out


def _model_extent_worker(obj_stems, obj_dir_str):
    """Process-pool worker: terrain_fit.model_extent of one model."""
    try:
        return tuple(obj_stems), terrain_fit.model_extent(Path(obj_dir_str), list(obj_stems))
    except Exception:
        return tuple(obj_stems), None


def _grid_block_worker(blocks, lat0, lon0, dlat, dlon, xplane_root_str, flat_zones=None, area=None):
    """Process-pool worker: samples the terrain at the posts of some
    ground-grid blocks. Returns {(bi, bj): heights}."""
    _worker_terrain_setup(flat_zones, area)
    grid = ground_grid.Grid(lat0, lon0, dlat, dlon)
    root = Path(xplane_root_str)
    grid.cover_blocks(blocks, lambda a, o: terrain_dem.get_elevation(root, a, o))
    return grid.blocks


def _terrain_fit_group_worker(obj_stems, base_lat, base_lon, heading_deg, skip_draped, obj_dir_str,
                              xplane_root_str, flat_zones, area, grid_path, skirt_level, agl):
    """Process-pool worker for one placement group's terrain fit (see
    terrain_fit.get_or_create_fitted_group): loading each sub-object's
    MeshIR, warping it onto the shared ground grid and writing the
    `*_tfit_*` copy is CPU-bound, so it runs across processes. Returns
    (group key, {stem: (result_stem, applied, reason)}, lift), or
    (group key, None, 0.0) if the fit raised."""
    _worker_terrain_setup(flat_zones, area)
    key = terrain_fit.group_key(obj_stems, base_lat, base_lon, heading_deg, skip_draped)
    try:
        res = terrain_fit.get_or_create_fitted_group(
            Path(obj_dir_str), list(obj_stems), base_lat, base_lon, heading_deg, Path(xplane_root_str),
            skip_draped_positions=bool(skip_draped), grid=ground_grid.load_cached(grid_path),
            skirt_level=skirt_level, agl=agl)
        return key, res, terrain_fit.group_lift(key)
    except Exception:
        return key, None, 0.0


# Matches the TEXTURE/TEXTURE_NORMAL/TEXTURE_LIT lines mesh_convert.convert
# writes into each .obj it produces, e.g. "TEXTURE ../textures/foo.png" --
# used by cached_convert() below to know exactly which texture files a
# cached model's .obj output depends on, without guessing.
_OBJ_TEXTURE_LINE_RE = re.compile(r'^(?:TEXTURE(?:_NORMAL|_LIT)?|DECAL_PARAMS)\s+(?:[-\d.]+\s+)*\.\./textures/(.+)$', re.MULTILINE)

# Sidecars a single convert() call can produce alongside each .obj, that a
# cache hit needs to restore too -- .meshir.pkl (mesh_convert.mesh_ir) is
# what terrain_fit.py/draped_merge.py consume instead of regex-parsing the
# .obj text; without restoring it on a cache hit, those two would see the
# .obj but no sidecar and have nothing to correct/merge for that model.
_CONVERT_SIDECAR_SUFFIXES = (".proximity.json", ".footprint.json", ".meshir.pkl", ".autoplay.json")


def _is_valid_texture(path):
    """True only if path opens and fully decodes as an image -- guards
    cached_convert()'s own disk cache against permanently perpetuating a
    corrupted texture (a cache hit skips mesh_convert.convert() entirely,
    so a bad file already in the cache would otherwise keep getting
    replayed forever via a plain shutil.copy2). img.load(), not just the
    lazy Image.open(), forces the real decode."""
    try:
        with Image.open(path) as img:
            img.load()
        return True
    except Exception:
        return False


def _package_version(package_module):
    """Like cache_utils.module_version, but for a PACKAGE (mesh_convert is
    a directory of .py files, not one file) -- combines the content hash
    of every .py file under the package's own directory so an edit to ANY
    of them (materials, flatness, animation, lights, draped_ranking,
    mesh_ir, convert.py itself) invalidates the cache, not just edits to
    __init__.py."""
    pkg_dir = Path(package_module.__file__).resolve().parent
    hashes = sorted(cache_utils.module_version(p) for p in [*pkg_dir.glob("*.py"), Path(__file__).with_name("under_roof.py")])
    return hashlib.blake2b("".join(hashes).encode("utf-8"), digest_size=8).hexdigest()


def _model_xml_identity(glb_path):
    xml = Path(glb_path).parent / f"{re.sub(r'_LOD[0-9]+$', '', Path(glb_path).stem, flags=re.IGNORECASE)}.xml"
    try:
        return cache_utils.file_identity(xml) if xml.is_file() else "noxml"
    except OSError:
        return "noxml"


def cached_convert(glb_path, obj_dir, tex_dir, ext_tex_dir, pitch, yaw, roll, disable_cache=False,
                    static_doors=False, glass_opacity=mesh_convert_glass_default, lamp_glow=True, flood_ref=None):
    """Disk-cached wrapper around mesh_convert.convert -- this is the
    picklable function submitted to the mesh-conversion process pool. On a
    cache hit it skips the actual GLTF parse/vertex processing/OBJ write
    entirely and just copies previously-produced files into place; on a
    miss it converts normally, then captures the .obj(s), any sidecars
    (see _CONVERT_SIDECAR_SUFFIXES), and exactly the texture files those
    .obj files reference (parsed out of their own TEXTURE* lines, so
    there's no reliance on guessing or on snapshotting tex_dir under
    concurrent workers) into the cache for next time.

    Safe under re-runs even after the source package changes: the cache key
    includes the .glb's own path+size+mtime, so a re-exported/updated model
    simply misses and reconverts. Safe across bug-fixing edits to the
    mesh_convert package too: the key also includes a combined content hash
    of every .py file in it (see _package_version), so any edit there
    invalidates every entry that depended on the old conversion logic.

    Also keys on bgl_extractor.py's own content hash, not just
    mesh_convert's: for an install-sourced SimObject, bgl_extractor.py
    (_copy_simobject_model) is what stages the model's referenced texture
    files next to it in models_dir BEFORE this ever runs -- an implicit
    on-disk input to convert() that isn't part of glb_path itself, so a fix
    there (e.g. widening the search for where a model's textures actually
    live) would otherwise leave every already-cached model silently
    pointing at whatever fallback/stub result the OLD staging produced,
    with nothing forcing a reconvert to pick the fix up.
    """
    key_parts = (
        cache_utils.file_identity(glb_path), str(pitch), str(yaw), str(roll),
        _package_version(mesh_convert),
        cache_utils.module_version(bgl_extractor.__file__),
        # external_textures_dir is a real input to convert() (extract_
        # image's package/base-game texture fallback search), not just an
        # output location -- changing it must invalidate a cached "texture
        # not found" result. Accepts a single path or a list (source
        # package root, then MSFS install root); stringified per-item
        # rather than relying on repr().
        "|".join(str(p) for p in ext_tex_dir) if isinstance(ext_tex_dir, (list, tuple)) else (str(ext_tex_dir) if ext_tex_dir else ""),
        str(static_doors),
        f"glass{int(glass_opacity)}",
        f"glow{int(bool(lamp_glow))}", f"detail-{mesh_convert.detail_bake.MODE}",
        f"floodref{flood_ref:.3f}" if flood_ref else "floodref-",
        # the model's XML (behaviours, self-playing animations) is an input too
        _model_xml_identity(glb_path),
    )
    obj_dir = Path(obj_dir)
    tex_dir = Path(tex_dir)

    cached = None if disable_cache else cache_utils.get("mesh_convert", *key_parts)
    if cached is not None:
        obj_names, sidecar_names, tex_names = cached
        src_dir = cache_utils.entry_dir("mesh_convert", *key_parts)
        if (all((src_dir / name).exists() for name in obj_names)
                and all(_is_valid_texture(src_dir / name) for name in tex_names if (src_dir / name).exists())):
            result_paths = []
            for name in obj_names:
                dst = obj_dir / name
                shutil.copy2(src_dir / name, dst)
                result_paths.append(dst)
            for name in sidecar_names:
                src = src_dir / name
                if src.exists():
                    shutil.copy2(src, obj_dir / name)
            for name in tex_names:
                src = src_dir / name
                dst = tex_dir / name
                if src.exists() and not dst.exists():
                    shutil.copy2(src, dst)
            return result_paths
        # Cache entry incomplete/pruned -- fall through and reconvert.

    result_paths = mesh_convert.convert(glb_path, obj_dir, tex_dir, ext_tex_dir, pitch, yaw, roll,
                                         disable_proximity_animation=static_doors,
                                         glass_opacity=glass_opacity, lamp_glow=lamp_glow, flood_ref=flood_ref)

    if result_paths and not disable_cache:
        try:
            dest_dir = cache_utils.entry_dir("mesh_convert", *key_parts)
            obj_names, sidecar_names, tex_names = [], [], set()
            for p in result_paths:
                obj_names.append(p.name)
                shutil.copy2(p, dest_dir / p.name)
                try:
                    text = p.read_text(encoding="utf-8")
                except OSError:
                    text = ""
                tex_names.update(m.group(1).strip() for m in _OBJ_TEXTURE_LINE_RE.finditer(text))
                for suffix in _CONVERT_SIDECAR_SUFFIXES:
                    sidecar = p.with_name(p.stem + suffix)
                    if sidecar.exists():
                        sidecar_names.append(sidecar.name)
                        shutil.copy2(sidecar, dest_dir / sidecar.name)
            # Unlike the sidecars above, originoffset.json is keyed per
            # MODEL (glb_path's own stem), not per generated .obj stem --
            # convert() writes exactly one, shared across every sibling
            # .obj this model produced. Without caching it too, a cache
            # HIT would restore every .obj but never this file, silently
            # leaving main.py's placement-offset lookup with nothing to
            # find and the object un-recentered -- the recentering fix
            # would appear to stop working the moment a model is re-run
            # from cache instead of freshly converted.
            origin_sidecar = obj_dir / f"{Path(glb_path).stem}.originoffset.json"
            if origin_sidecar.exists():
                sidecar_names.append(origin_sidecar.name)
                shutil.copy2(origin_sidecar, dest_dir / origin_sidecar.name)
            for name in tex_names:
                src = tex_dir / name
                # _is_valid_texture guard: convert() itself should never
                # produce a broken file, but this is the one spot that
                # decides what gets locked into the PERSISTENT disk cache
                # for every future run -- worth the cheap decode check so
                # nothing here can start a corrupted texture's cache
                # lifetime in the first place (see _is_valid_texture's
                # docstring for why a bad entry, once cached, would
                # otherwise never get fixed by any later code change).
                if src.exists() and _is_valid_texture(src):
                    shutil.copy2(src, dest_dir / name)
            cache_utils.set("mesh_convert", (obj_names, sidecar_names, list(tex_names)), *key_parts)
        except OSError:
            pass  # Caching is a pure speed optimization -- never fail the conversion over it.

    return result_paths


# --- PURE PYTHON KTX2 DECODER ---
def parse_ktx2_header(file_path):
    with open(file_path, "rb") as f:
        magic = f.read(12)
        if magic != b"\xabKTX 20\xbb\r\n\x1a\n":
            raise ValueError(f"Not a valid KTX2 file: {file_path}")

        header_data = f.read(17 * 4)
        unpacked = struct.unpack("<17I", header_data)
        
        vk_format = unpacked[0]
        pixel_width = unpacked[2]
        pixel_height = unpacked[3]
        level_count = unpacked[7]
        supercompression_scheme = unpacked[8]

        level_index_data = f.read(level_count * 24)
        offset, length, _ = struct.unpack("<3Q", level_index_data[:24])

        f.seek(offset)
        compressed_bytes = f.read(length)

    return {
        "width": pixel_width,
        "height": pixel_height,
        "vk_format": vk_format,
        "supercompression": supercompression_scheme,
        "compressed_bytes": compressed_bytes,
    }


def parse_ktx2_all_levels(file_path):
    """Like parse_ktx2_header, but returns EVERY mip level's own raw
    (still supercompressed) bytes, not just level 0 -- needed to build a
    DDS with a REAL mip chain. CONFIRMED REAL BUG this exists to fix:
    X-Plane 11's own DDS loader rejects a single-level DDS outright
    ("missing texture" in its own Log.txt, even with fully valid magic
    bytes and a correct legacy FourCC) -- confirmed by a byte-for-byte
    header comparison against a different, real, working MSFS->X-Plane
    converter's own DDS output for the exact same source texture: theirs
    had a real dwMipMapCount (11, for a 1024x1024 texture) with
    DDSD_MIPMAPCOUNT/DDSCAPS_MIPMAP/DDSCAPS_COMPLEX all set; this
    project's repackaged output had none of those. KTX2 level index
    entry 0 is level 0 (the base/highest-resolution level, same
    convention parse_ktx2_header already relies on), ascending index =
    smaller mip, matching DDS's own level ordering exactly -- no
    reordering needed, just reading every entry instead of only the
    first."""
    with open(file_path, "rb") as f:
        magic = f.read(12)
        if magic != b"\xabKTX 20\xbb\r\n\x1a\n":
            raise ValueError(f"Not a valid KTX2 file: {file_path}")

        header_data = f.read(17 * 4)
        unpacked = struct.unpack("<17I", header_data)

        vk_format = unpacked[0]
        pixel_width = unpacked[2]
        pixel_height = unpacked[3]
        level_count = unpacked[7]
        supercompression_scheme = unpacked[8]

        level_index_data = f.read(level_count * 24)
        level_spans = [struct.unpack_from("<3Q", level_index_data, i * 24)[:2] for i in range(level_count)]

        levels = []
        for offset, length in level_spans:
            f.seek(offset)
            levels.append(f.read(length))

    return {
        "width": pixel_width,
        "height": pixel_height,
        "vk_format": vk_format,
        "supercompression": supercompression_scheme,
        "levels": levels,
    }


def decode_ktx2_to_png(input_path, output_path):
    try:
        info = parse_ktx2_header(input_path)

        scheme = info["supercompression"]
        if scheme == _KTX2_SUPERCOMPRESSION_BASIS:
            return "Skipped: true ETC1S/BasisLZ supercompression requires the Basis Universal transcoder."

        width = info["width"]
        height = info["height"]
        vk_fmt = info["vk_format"]

        raw_data = _decompress_supercompressed(info["compressed_bytes"], scheme)
        if raw_data is None:
            name = {2: "Zstd", 3: "ZLIB"}.get(scheme, str(scheme))
            return f"Skipped: {name}-supercompressed KTX2 but the '{name.lower()}' module isn't installed."

        if vk_fmt in (VK_FORMAT_BC1_RGB_UNORM_BLOCK, VK_FORMAT_BC1_RGBA_UNORM_BLOCK):
            decoded = texture2ddecoder.decode_bc1(raw_data, width, height)
        elif vk_fmt == VK_FORMAT_BC3_UNORM_BLOCK:
            decoded = texture2ddecoder.decode_bc3(raw_data, width, height)
        elif vk_fmt == VK_FORMAT_BC4_UNORM_BLOCK:
            decoded = texture2ddecoder.decode_bc4(raw_data, width, height)
        elif vk_fmt in (VK_FORMAT_BC5_UNORM_BLOCK, VK_FORMAT_BC5_SNORM_BLOCK):
            bc5_data = raw_data
            if vk_fmt == VK_FORMAT_BC5_SNORM_BLOCK:
                bc5_data = _bc5_snorm_to_unorm_bytes(bc5_data)
            decoded = texture2ddecoder.decode_bc5(bc5_data, width, height)
        elif vk_fmt == VK_FORMAT_BC7_UNORM_BLOCK:
            decoded = texture2ddecoder.decode_bc7(raw_data, width, height)
        elif vk_fmt in (VK_FORMAT_ASTC_4x4_UNORM_BLOCK, VK_FORMAT_ASTC_4x4_SRGB_BLOCK):
            # UASTC textures are plain ASTC 4x4 blocks -- no Basis transcoder needed here.
            decoded = texture2ddecoder.decode_astc(raw_data, width, height, 4, 4)
        elif vk_fmt == VK_FORMAT_R8G8B8A8_UNORM:
            decoded = raw_data
        else:
            return f"Unsupported VkFormat: {vk_fmt}"

        img = Image.frombytes("RGBA", (width, height), decoded, "raw", "BGRA")

        # FIX: Only run normal map math on _norm textures. Do not touch _comp textures.
        if "_norm" in Path(input_path).name.lower():
            image_data = np.array(img)
            if len(image_data.shape) >= 3 and image_data.shape[2] >= 2:
                x = image_data[..., 0].astype(np.float32) / 127.5 - 1.0
                y = image_data[..., 1].astype(np.float32) / 127.5 - 1.0
                z = np.sqrt(np.clip(1.0 - x*x - y*y, 0.0, 1.0))
                
                new_image = np.zeros((image_data.shape[0], image_data.shape[1], 3), dtype=np.uint8)
                new_image[..., 0] = image_data[..., 0]
                new_image[..., 1] = image_data[..., 1]
                new_image[..., 2] = np.clip(z * 255.0, 0, 255).astype(np.uint8)
                img = Image.fromarray(new_image)

        # Atomic write, not a direct save to output_path: this runs under
        # a ProcessPoolExecutor, one worker per .ktx2 file, and two
        # different SOURCE .ktx2 files can legitimately clean to the
        # SAME stem (the exact same collision class already fixed once
        # for decode_or_repackage_ktx2's cross-format cleanup -- see its
        # own docstring). CONFIRMED REAL CRASH: two workers both calling
        # Image.save() straight to the SAME output_path concurrently
        # interleaved their writes into a corrupted PNG (IDAT CRC
        # error), which is a hard X-Plane crash ("THREAD FATAL ASSERT"),
        # not just a bad-looking texture -- writing to a per-call unique
        # temp path first and renaming into place only after the write
        # is complete means whichever worker finishes last always leaves
        # a fully-intact file, never a partial/interleaved one.
        temp_path = output_path.with_name(f"{output_path.name}.tmp_{os.getpid()}_{id(output_path)}")
        img.save(temp_path, "PNG")
        os.replace(temp_path, output_path)
        return True
    except Exception as e:
        return str(e)


def repackage_ktx2_to_dds(input_path, output_path):
    """Wraps a KTX2 file's own GPU-native block-compressed payload
    directly in a DDS container instead of fully decoding to raw pixels
    and re-encoding as PNG -- same bytes, different header, so X-Plane's
    DDS loader reads the identical GPU data with zero quality loss and
    none of the decode+encode cost or size/VRAM penalty. Returns True on
    success, or a message string explaining why repackaging wasn't
    possible -- same calling convention as decode_ktx2_to_png, and the
    caller (decode_or_repackage_ktx2) falls back to that full decode in
    that case.

    ONLY BC1 and BC3 are repackaged (legacy "DXT1"/"DXT5" FourCC, no
    DDS_HEADER_DXT10 extension) -- CONFIRMED REAL REGRESSION: an earlier
    version of this also repackaged BC4/BC5/BC7 via a DX10-header DDS,
    which round-tripped fine through this project's OWN reader but made
    "almost everything" grey with "Some scenery textures could not be
    loaded" in real X-Plane 11. X-Plane's own official DDSTool manual
    (developer.x-plane.com/docs/scenery/ddstool-manual) documents ONLY
    DXT1/DXT3/DXT5 support and never mentions BC4/BC5/BC7 or a DX10
    header anywhere -- X-Plane 11's DDS loader appears to predate that
    extension entirely. BC7 in particular is the common format for
    modern MSFS albedo/PBR textures, so this cost most of the real-world
    win the earlier version measured; still correctly skips ahead of the
    "Unsupported VkFormat" fallback to the safe, proven full-decode path
    for every format it can't safely handle, rather than guessing again.

    MUST NOT be used for a normal map: BC5-compressed normal maps only
    carry 2 channels (X/Y) -- decode_ktx2_to_png's own Z-channel
    reconstruction (sqrt(1 - x^2 - y^2), a few lines above) has to
    actually run and bake a real 3rd channel in. A raw block-data
    passthrough would skip that entirely and silently produce broken
    lighting in-sim. The caller is responsible for routing "_norm"
    textures to decode_ktx2_to_png instead, using the same filename
    convention decode_ktx2_to_png itself already keys its own
    reconstruction on.

    Includes EVERY mip level the source KTX2 has, not just level 0 --
    see _build_dds_bytes's own docstring for the confirmed real bug
    (X-Plane 11 rejects a single-level DDS outright) this fixes."""
    try:
        info = parse_ktx2_all_levels(input_path)
    except Exception as e:
        return str(e)

    scheme = info["supercompression"]
    if scheme == _KTX2_SUPERCOMPRESSION_BASIS:
        return "Skipped: true ETC1S/BasisLZ supercompression requires the Basis Universal transcoder."

    width, height, vk_fmt = info["width"], info["height"], info["vk_format"]
    # CONFIRMED REAL BUG: X-Plane 11's DDS loader rejects a DDS whose
    # width or height isn't a power of 2 outright ("the texture ... is
    # DDS but its size is not power of 2", TEX_obj.cpp:568), even with
    # a correct FourCC and a real mip chain -- confirmed on a real
    # 1048x1048 source texture (not a power of 2; the nearest one, 1024,
    # is). KTX2/BC-compressed textures don't have this constraint
    # themselves (block compression only needs 4x4 alignment, not
    # power-of-2 dimensions), so a source can legitimately be this size
    # -- PNG has no such restriction either, so falling back there is
    # always safe.
    if width & (width - 1) or height & (height - 1):
        return f"Skipped: {width}x{height} is not power-of-2 (X-Plane 11's DDS loader requires it)"
    level_bytes_list = []
    for raw_level in info["levels"]:
        decompressed = _decompress_supercompressed(raw_level, scheme)
        if decompressed is None:
            name = {2: "Zstd", 3: "ZLIB"}.get(scheme, str(scheme))
            return f"Skipped: {name}-supercompressed KTX2 but the '{name.lower()}' module isn't installed."
        level_bytes_list.append(decompressed)

    if vk_fmt in (VK_FORMAT_BC1_RGB_UNORM_BLOCK, VK_FORMAT_BC1_RGBA_UNORM_BLOCK):
        dds_bytes = _build_dds_bytes(width, height, level_bytes_list, b"DXT1", block_size=8)
    elif vk_fmt == VK_FORMAT_BC3_UNORM_BLOCK:
        dds_bytes = _build_dds_bytes(width, height, level_bytes_list, b"DXT5", block_size=16)
    else:
        return f"Unsupported VkFormat for repackaging (X-Plane 11's DDS loader has no confirmed DX10/BC4-7 support): {vk_fmt}"

    try:
        # Atomic write -- same reasoning as decode_ktx2_to_png's own
        # temp-then-rename (see its comment): two different source
        # .ktx2 files can legitimately clean to the same stem and race
        # on writing the SAME output_path concurrently.
        temp_path = output_path.with_name(f"{output_path.name}.tmp_{os.getpid()}_{id(output_path)}")
        temp_path.write_bytes(dds_bytes)
        os.replace(temp_path, output_path)
    except OSError as e:
        return str(e)
    return True


def decode_or_repackage_ktx2(input_path, out_dir):
    """Picklable ProcessPoolExecutor entry point for Step 2's bulk KTX2
    pass. Repackages to .dds (near-zero cost, zero quality loss) for
    every texture EXCEPT a normal map ("_norm" in the name, the same
    convention decode_ktx2_to_png itself already keys its Z-channel
    reconstruction on), which still needs the real decode+reconstruct+
    re-encode -- a raw passthrough would silently break its lighting.
    Falls back to the full decode-to-PNG path for anything
    repackage_ktx2_to_dds can't handle (true Basis/ETC1S
    supercompression, an unsupported VkFormat, or a missing
    decompression module).

    Also deletes a stale FILE OF THE OTHER FORMAT for this same stem, if
    one exists -- CONFIRMED REAL BUG this fixes: the output textures
    folder isn't cleared between runs (run_convert_resume.py is
    deliberately resumable), so a .dds this function wrote under an
    OLDER version of repackage_ktx2_to_dds (before BC4/BC5/BC7 were
    excluded) can still be sitting there from a previous run even after
    an upgrade makes this run correctly choose .png instead for the same
    stem. extract_image's own "prefer an existing .dds" check (see
    mesh_convert.convert) has no way to know that stale file is invalid
    -- it just finds a same-stem .dds and uses it, reintroducing the
    exact DX10-header breakage that was supposedly fixed. Real symptom
    confirmed in X-Plane's own Log.txt: "we are missing the texture"
    for several ini_gp_gen_*_albd.dds files that had both a stale bad
    .dds AND a fresh, correct .png sitting side by side.

    unlink(missing_ok=True), not exists()-then-unlink(): this runs under
    a ProcessPoolExecutor (one worker per .ktx2 file), and two different
    SOURCE .ktx2 files can legitimately clean to the SAME stem (e.g. two
    differently-pathed copies of one shared character texture) and race
    on cleaning up the SAME stale file concurrently -- CONFIRMED REAL
    CRASH: an exists()-then-unlink() TOCTOU window let a second worker's
    unlink() raise FileNotFoundError after a first worker already removed
    the same file, an unhandled exception that silently aborted the
    ENTIRE pipeline mid-Step-2 (before model conversion ever started),
    while run_convert_resume.py's own top-level try/except only printed
    the traceback -- no "[error]"-tagged log line, exit code 0."""
    stem = _clean_texture_stem(input_path)
    dds_path = out_dir / f"{stem}.dds"
    png_path = out_dir / f"{stem}.png"
    if "_norm" not in stem:
        if repackage_ktx2_to_dds(input_path, dds_path) is True:
            png_path.unlink(missing_ok=True)
            return True
    dds_path.unlink(missing_ok=True)
    return decode_ktx2_to_png(input_path, png_path)



def wipe_cache_and_temp(log_fn):
    """Deletes cache_utils' persistent disk cache and every leftover
    _temp/ scratch folder (a hard-killed/crashed run skips the
    finally: block that normally self-cleans _temp/py-msfs-*, which
    can leave multi-GB orphans behind). Never raises -- both a "clean
    run" and the standalone Clear Cache button treat a failed delete
    as a warning, not a reason to abort."""
    cache_root = cache_utils.cache_root()
    if cache_root.exists():
        try:
            shutil.rmtree(cache_root)
            log_fn(f"Cleared disk cache: {cache_root}", "info")
        except OSError as e:
            log_fn(f"Could not fully clear disk cache {cache_root}: {e}", "warning")

    if _LOCAL_TEMP_ROOT.exists():
        removed = 0
        for entry in _LOCAL_TEMP_ROOT.iterdir():
            try:
                if entry.is_dir():
                    shutil.rmtree(entry)
                else:
                    entry.unlink()
                removed += 1
            except OSError as e:
                log_fn(f"Could not remove leftover temp entry {entry}: {e}", "warning")
        if removed:
            log_fn(f"Cleared {removed} leftover _temp/ entr{'y' if removed == 1 else 'ies'}.", "info")


# What a previous run of this pipeline leaves in an output pack, by
# folder. Only these get removed -- never anything else a user may keep
# in the pack folder.
_GENERATED_OUTPUT = {
    "objects": (".obj", ".json", ".pkl"),
    "polygons": (".pol",),
    "textures": (".png", ".dds", ".jpg", ".jpeg", ".tga"),
}


def clean_previous_output(out, log):
    """Remove what an earlier conversion wrote into `out`, so this run's
    pack holds only this run's results: stale DSF tiles (a tile this run
    no longer produces would otherwise keep loading), an apt.dat from a
    run that matched an airport when this one doesn't, objects/polygons
    no placement references any more, and textures that would otherwise
    never be refreshed (the step-2 copy skips names that already exist).
    Returns the number of files removed."""
    removed = 0

    def _rm(path):
        nonlocal removed
        try:
            path.unlink()
            removed += 1
        except OSError as e:
            log(f"Could not remove stale output {path}: {e}", "warning")

    nav = out / "Earth nav data"
    if nav.is_dir():
        for tile_dir in nav.iterdir():
            if tile_dir.is_dir():
                for f in tile_dir.glob("*.dsf"):
                    _rm(f)
                try:
                    tile_dir.rmdir()  # only succeeds once empty
                except OSError:
                    pass
        for name in ("apt.dat", "apt.dat.xp11"):
            if (nav / name).is_file():
                _rm(nav / name)
    for name in (LOG_FILE_NAME, NO_AUTODGS_NAME):
        if (out / name).is_file():
            _rm(out / name)
    for folder, suffixes in _GENERATED_OUTPUT.items():
        d = out / folder
        if d.is_dir():
            for f in d.iterdir():
                if f.is_file() and (f.suffix.lower() in suffixes or ".tmp_" in f.name):
                    _rm(f)
    manifest = out / "plugin_data" / "msfs2xp_proximity.dat"
    if manifest.is_file():
        _rm(manifest)
    return removed


@dataclass
class PipelineOptions:
    """Everything one conversion run needs -- what the GUI's form fields
    and the CLI's flags both fill in."""
    pkg_dir: str
    out_dir: str
    msfs_install_dir: str = ""
    propdefs_dir: str = ""
    xp_version: str = "xp12"
    clean_run: bool = False
    disable_cache: bool = False
    static_doors: bool = True
    approximate_substitution: bool = False
    generic_clutter: bool = True      # fork: X-Plane library clutter where the package's MSFS objects have no names
    scan_terrain_vectors: bool = True
    pol_polygons: bool = False
    xplane_jetways: bool = False      # fork: jetways where the package has them, but X-Plane's own look
    # fork (owner 2026-12-19): X-Plane's roads / forests removed over the whole airport area; off: forests only under what
    # is converted, roads nowhere. package_trees: the package's tree polygons as X-Plane forests (package_forests.py)
    exclude_roads: bool = False
    exclude_vegetation: bool = False
    exclude_outside_photos: bool = False   # fork: draped aerial photos end at the airport boundary (draped_ground.py)
    package_trees: bool = False
    mapped_trees: bool | None = None  # fork: the trees MSFS grows by itself, from a public tree map (mapped_trees.py); None = as package_trees
    parked_cars: str = 'convert'      # fork: 'xplane' = X-Plane's own cars for the package's block cars (parked_cars.py)
    service_vehicles: bool = True     # fork: parking for X-Plane's own fuel, food and baggage vehicles (service_vehicles.py)
    close_detail: bool = True         # fork: a fine grain over coarse wall and roof textures (close_detail.py)
    xp_rules: bool = True             # fork: kit glass + night rules on the output (xp_rules.py)
    ground_bake: bool = True          # fork: bake blended MSFS ground layers (ground_bake.py)
    ground_bake_res: float = 0.15     # metres per pixel
    ground_mode: str = 'overlay'      # fork: 'overlay' = X-Plane pavement + baked grime; 'full' = everything baked
    prompt_replacements: bool = False
    # apt.dat built from the package's own airport record: runways drawn as
    # transparent hard surface under the converted MSFS pavement
    # ("transparent", default) or as real X-Plane runways with markings
    # ("native", for packages that ship no runway geometry of their own).
    runway_surface: str = "transparent"
    # Add the MSFS painted-line records as apt.dat lines (off by default:
    # draped models usually already carry the markings).
    native_painted_lines: bool = False
    # How opaque blended MSFS glass is drawn, percent (100 = solid).
    glass_opacity: int = mesh_convert_glass_default
    # Largest texture side for the biggest buildings; smaller objects get
    # less (texture_budget). 0 = keep every texture at its source size.
    max_texture: int = 4096
    # Fallback, off by default: level the terrain inside the airport
    # boundary ("1302 flatten 1"), as MSFS does, so every model there stands
    # on flat ground. Normally X-Plane's terrain is kept and every model is
    # fitted onto it through one shared ground grid (ground_grid.py).
    flatten_airport: bool = False
    # Flat objects on the airport ground: drop small ones, drape large
    # sheets (runway_clutter.py).
    remove_runway_clutter: bool = True
    # Exclusion zones (default X-Plane objects, forests, roads... removed
    # under the converted scenery). Off: none at all are written, not even
    # the package's own.
    exclusions: bool = True
    # Also write the run's log to a .log file in the output folder.
    write_log_file: bool = False
    # An empty no_autodgs.txt in the pack: the openSAM plugin then adds no
    # docking guidance or marshaller of its own at the airport.
    no_autodgs: bool = True
    # The package's rigged jetways become working X-Plane 12 jetways with
    # their own look (jetway_rig.py) instead of static objects.
    usable_jetways: bool = True
    distance_models: bool = True        # fork: the packages' lighter levels of detail, drawn far away
    # Small emissive lamps without a light source get a night halo.
    lamp_glow: bool = True
    # A lights-only model placed near a lamp post is attached to its lamp.
    attach_bare_lights: bool = True
    # fork: convert only these models (file stems or fnmatch patterns, case-insensitive); empty converts all
    models: tuple = ()
    # fork: extra folder of <ICAO>.json gate-airline tables, read before the fork's own data/gate_airlines
    gate_airlines_dir: str = ""


class PipelineHooks:
    """How run_pipeline talks back to whoever started it. The defaults
    print to stdout and ignore progress, which is what a headless/CLI run
    wants; the GUI subclasses this to drive its log area and bars.
    `step` is one of "overall", "step1".."step4"."""

    def log(self, text, level="info"):
        print(f"[{level}] {text}" if level not in ("info", "header") else text, flush=True)

    def progress(self, step, value, maximum=100):
        pass

    def indeterminate(self, step):
        pass

    def stop_indeterminate(self, step):
        pass

    def mark_complete(self):
        pass

    def stage(self, name):
        """the finishing pass about to run once the tiles are compiled ("apt", "textures", "xp_rules", "pow2", "cleanup"):
        none of them reports progress, and together they can take minutes (fork: XPAirportBuilder labels its bar with it)"""
        pass

    def prompt_replacements(self, pkg, xplane_root):
        """Show the replacement picker and block until it's closed. No-op
        by default (nothing to show it on)."""


def file_missing(shaped, name, error, log):
    """The conversion goes on without the file `name` XPTerrainBuilder needs: said as an error now, and kept in shaped['missing'] to be said again as
    the log's last word (KDFW 2026-12-21: a pack without msfs_structures.json passed for a finished one, its only trace a warning among 4,000 lines)"""
    needs = {"msfs_structures.json": "XPTerrainBuilder does not know which objects belong together and may move connected buildings apart",
             "msfs_terrain.geojson": "XPTerrainBuilder has none of the author's ground and grades this airport as any other"}
    text = f"ERROR: {name} is MISSING from this scenery pack ({type(error).__name__}: {error}). Without it {needs[name]}. Do not use this pack with XPTerrainBuilder."
    shaped.setdefault("missing", {})[name] = text
    log(text, "error")


# owner 2026-12-21: a straight port. Objects keep the heights the package gives them, and XPTerrainBuilder gets the author's ground (terrain_patch.py), nothing
# worked out from it. True: structures.py and terrain_write.build as before, which seat what touches at one height and write msfs_structures.json
WORK_OUT_STRUCTURES = False
# True: a row off the author's ground is written over the ground as he states it, nothing solved and no terrain read. The one exception is what hangs from a
# container's point, whose stated height counts from the ground there and not where it stands (KDFW's terminals). False: large models off his ground are seated
# where their decks and feet meet it (msfs_patch.Seats), and raised ones count from X-Plane's default terrain
STATED_HEIGHTS_ONLY = True
LOG_FILE_NAME = "msfs2xp_conversion.log"
NO_AUTODGS_NAME = "no_autodgs.txt"


class _LogFileHooks:
    """Passes everything on to `inner` and keeps a copy of every log line,
    for PipelineOptions.write_log_file."""

    def __init__(self, inner):
        self.inner = inner
        self.lines = []

    def log(self, text, level="info"):
        stamp = datetime.datetime.now().strftime("%H:%M:%S")
        tag = "" if level in ("info", "header") else f"[{level}] "
        self.lines.append(f"{stamp} {tag}{text}")
        self.inner.log(text, level)

    def __getattr__(self, name):
        return getattr(self.inner, name)

    def write(self, path, opts):
        head = [f"MSFS2XP {app_version()} -- conversion log, "
                f"{datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
                f"Package: {opts.pkg_dir}", f"Output:  {opts.out_dir}",
                "Options: " + ", ".join(f"{f.name}={getattr(opts, f.name)!r}"
                                        for f in dataclasses.fields(opts)
                                        if f.name not in ("pkg_dir", "out_dir")), ""]
        Path(path).write_text("\n".join(head + self.lines) + "\n", encoding="utf-8")


def app_version():
    """The release version (packaging/VERSION, bundled next to the code in
    the packaged builds), or "dev" when it can't be found."""
    roots = [Path(__file__).resolve().parent]
    if getattr(sys, "_MEIPASS", None):
        roots.insert(0, Path(sys._MEIPASS))
    for root in roots:
        for candidate in (root / "VERSION", root / "packaging" / "VERSION"):
            try:
                text = candidate.read_text(encoding="utf-8").strip()
            except OSError:
                continue
            if text:
                return text
    return "dev"


def run_pipeline(opts, hooks):
    out = Path(opts.out_dir)
    if out.name.lower() in ("custom scenery", "global scenery") or out.resolve() == Path(out.resolve().anchor):
        raise ValueError(f"Output folder {out} must be a scenery pack folder of its own "
                         f"(e.g. 'Custom Scenery/My Airport'), not {out.name or out}.")
    if not opts.write_log_file:
        return _run_pipeline(opts, hooks)
    file_hooks = _LogFileHooks(hooks)
    try:
        return _run_pipeline(opts, file_hooks)
    except Exception as e:
        file_hooks.lines.append(f"[error] Pipeline failed: {e}")
        raise
    finally:
        try:
            out.mkdir(parents=True, exist_ok=True)
            file_hooks.write(out / LOG_FILE_NAME, opts)
            hooks.log(f"Log written to {out / LOG_FILE_NAME}", "info")
        except OSError as e:
            hooks.log(f"Could not write the log file ({e}).", "warning")


def _run_pipeline(opts, hooks):
    pkg = Path(opts.pkg_dir)
    out = Path(opts.out_dir)

    if opts.clean_run:
        hooks.log("Clean run requested -- wiping disk cache and leftover temp files first...", "info")
        wipe_cache_and_temp(hooks.log)

    _LOCAL_TEMP_ROOT.mkdir(parents=True, exist_ok=True)
    temp_dir = Path(tempfile.mkdtemp(prefix="py-msfs-", dir=str(_LOCAL_TEMP_ROOT)))

    stale = clean_previous_output(out, hooks.log)
    if stale:
        hooks.log(f"Removed {stale} file(s) left in the output pack by a previous run.", "info")

    obj_dir = out / "objects"
    tex_dir = out / "textures"

    obj_dir.mkdir(parents=True, exist_ok=True)
    tex_dir.mkdir(parents=True, exist_ok=True)

    # Read once up front (not re-read per placement/tile below): whether
    # this run converts draped ground content to real .pol DSF polygons
    # instead of OBJ8 .obj files -- gates both terrain_fit (a real
    # DRAPED_POLYGON has no elevation field of its own, so per-vertex
    # terrain warping draped content is skipped entirely in this mode --
    # see terrain_fit.get_or_create_fitted_group's own docstring) and
    # draped_merge (which content actually becomes polygons).
    use_pol_polygons = opts.pol_polygons

    all_placements = []
    guid_map = {}
    all_exclusions = []
    airport_ref_lat = None
    airport_ref_lon = None
    native_airport_layout = None
    msfs_install_root = None

    hooks.log(gpu_accel.describe(), "info")
    hooks.log(f"Disk cache: {cache_utils.cache_root()}", "info")

    try:
        # --- STEP 1: BGL Extraction ---
        hooks.log(f"\n{'='*50}\n1. EXTRACTING BGL FILES\n{'='*50}", "header")
        hooks.indeterminate("step1")

        try:
            msfs_install_root = opts.msfs_install_dir.strip() or None
            propdefs_dir = opts.propdefs_dir.strip() or None
            placements, guids, exclusions, airport_ref_lat, airport_ref_lon, native_airport_layout = bgl_extractor.extract(
                pkg, temp_dir, log_callback=hooks.log, msfs_install_root=msfs_install_root,
                scan_terrain_vectors=opts.scan_terrain_vectors, propdefs_dir=propdefs_dir)
            all_placements.extend(placements)
            guid_map.update(guids)
            all_exclusions.extend(exclusions)
        except Exception as e:
            hooks.log(f"Fatal error parsing BGL directory: {e}", "error")

        # The airport's apt.dat (step 5) flattens the terrain inside its
        # boundary, so inside it terrain fit (step 4) must see that flat
        # ground, not the raw elevation raster's bumps -- otherwise a
        # building gets shifted to match ground X-Plane no longer draws
        # while the props standing in and around it don't.
        # The boundary also takes in the airport's own furnishings near
        # it (objects of the airport record and SimProp containers --
        # terminal interiors, jetways, apron gear), so a terminal is level
        # all the way through, not just on its apron side.
        terrain_dem.set_flat_zones([])
        # the drawn terrain mesh is kept only around the scenery (+~2 km)
        _plats = [p["lat"] for p in all_placements if p.get("lat") is not None]
        _plons = [p["lon"] for p in all_placements if p.get("lon") is not None]
        terrain_dem.set_area((min(_plats) - 0.02, max(_plats) + 0.02, min(_plons) - 0.03, max(_plons) + 0.03)
                             if _plats and _plons else None)
        airport_boundary_points = []
        if apt_native.is_usable(native_airport_layout):
            airport_boundary_points = apt_native.points_near_airport(native_airport_layout, [
                (p["lat"], p["lon"]) for p in all_placements
                if p.get("lat") is not None and p.get("lon") is not None
                and str(p.get("source", "")) in ("Airport-Embedded", "SPB-SimPropContainer")])
        if opts.flatten_airport and apt_native.is_usable(native_airport_layout):
            _ring = apt_native.airport_boundary(native_airport_layout, airport_boundary_points)
            if _ring:
                terrain_dem.set_flat_zones([(_ring, native_airport_layout.alt_m)])
                hooks.log(f"Airport terrain is flattened to {native_airport_layout.alt_m:.1f} m inside its "
                          f"boundary; models there are not terrain-fitted.", "info")

        # Look up the matching real-world airport's complete apt.dat
        # block once, right after we have the BGL's airport reference
        # point -- it's reused twice: to carve out an exclusion
        # rectangle over the airport's own boundary (needed before DSF
        # compilation, below) and to actually write apt.dat in Step 5,
        # so the ~300MB default database only gets scanned once.
        # This match also gates the airport-wide exclusion rectangle
        # below (Step 4) -- every precondition here fails silently by
        # design elsewhere in the codebase (returns None, no exception),
        # which previously meant "exclusion isn't covering the airport"
        # had no visible explanation anywhere in the log. Each branch
        # below now logs exactly which precondition didn't hold.
        matched_apt_block = None
        matched_apt_ident = None
        # MSFS2XP_XPLANE_ROOT lets a headless/CI run (or any run whose
        # output folder isn't literally inside the target X-Plane's own
        # "Custom Scenery") point at the real install so Step 5's apt.dat
        # reuse and the airport-boundary exclusion still work. Falls back
        # to walking up from the output path as before.
        xplane_root_override = os.environ.get("MSFS2XP_XPLANE_ROOT", "").strip()
        if xplane_root_override and Path(xplane_root_override).is_dir():
            xplane_root = Path(xplane_root_override)
            hooks.log(f"Using X-Plane root from MSFS2XP_XPLANE_ROOT: {xplane_root}", "info")
        else:
            if xplane_root_override:
                hooks.log(f"MSFS2XP_XPLANE_ROOT is set to '{xplane_root_override}' but that isn't a "
                         f"directory -- falling back to the output-path search.", "warning")
            xplane_root = apt_dat.find_xplane_root(out)
        os.environ["MSFS2XP_XPLANE_FOUND"] = str(xplane_root or "")        # fork: the stand-in textures' (xp_materials)
        if xplane_root is None:
            hooks.log(
                "No real-world airport match: the output folder isn't nested inside a "
                "\"Custom Scenery\" directory, so the X-Plane install root (and its default "
                "Global Airports apt.dat) couldn't be located. Set MSFS2XP_XPLANE_ROOT to the "
                "X-Plane install path if it's elsewhere. The airport-boundary exclusion "
                "and the real apt.dat reuse in Step 5 both depend on this and will be skipped.",
                "warning")
        elif airport_ref_lat is None:
            hooks.log(
                "No real-world airport match: no airport reference point was found while "
                "parsing the BGL files (Step 1), so there's no coordinate to match against "
                "the default Global Airports apt.dat. The airport-boundary exclusion and the "
                "real apt.dat reuse in Step 5 both depend on this and will be skipped.",
                "warning")
        else:
            global_apt_dat = apt_dat.find_global_airports_apt_dat(xplane_root)
            if global_apt_dat is None:
                hooks.log(
                    f"No real-world airport match: no Global Airports apt.dat found under "
                    f"{xplane_root} (checked both the X-Plane 11 and 12 default locations). "
                    f"The airport-boundary exclusion and the real apt.dat reuse in Step 5 both "
                    f"depend on this and will be skipped.",
                    "warning")
            else:
                result = apt_dat.find_nearest_airport_block(
                    global_apt_dat, airport_ref_lat, airport_ref_lon, log_callback=hooks.log)
                if result is None:
                    hooks.log(
                        f"No real-world airport match: {global_apt_dat} had no parseable "
                        f"airport blocks at all. The airport-boundary exclusion and the real "
                        f"apt.dat reuse in Step 5 both depend on this and will be skipped.",
                        "warning")
                elif result[2] > 15.0:
                    hooks.log(
                        f"No real-world airport match: the nearest airport in the default "
                        f"database ({result[1]}) is {result[2]:.1f}km from this package's BGL "
                        f"airport reference point -- too far to be the same airport (15km "
                        f"limit). The airport-boundary exclusion and the real apt.dat reuse in "
                        f"Step 5 both depend on this and will be skipped.",
                        "warning")
                else:
                    matched_apt_block, matched_apt_ident, _ = result

        hooks.stop_indeterminate("step1")
        hooks.progress("step1", 100, 100)
        hooks.progress("overall", 25, 100)

        # --- STEP 2: Textures ---
        hooks.log(f"\n{'='*50}\n2. EXTRACTING TEXTURES\n{'='*50}", "header")
        pkg_files = list(pkg.rglob("*"))
        
        valid_exts = {'.png', '.dds', '.jpg', '.jpeg', '.tga'}
        standard_textures = [p for p in pkg_files if p.is_file() and p.suffix.lower() in valid_exts and p.suffix.lower() != '.ktx2']
        
        copied_count = 0
        decoded_dds_count = 0
        for p in standard_textures:
            raw_name = p.name.lower()
            actual_ext = p.suffix.lower()

            clean_base = raw_name
            for ext in ['.png.dds', '.dds', '.jpg', '.jpeg', '.tga', '.png']:
                if clean_base.endswith(ext):
                    clean_base = clean_base[:-len(ext)]
                    break

            # A DDS X-Plane can't load as-is (BC7/BC5 in a DX10 file, odd
            # sizes, no mips -- most MSFS 2020 .PNG.DDS textures) is
            # decoded to PNG here instead of copied, so nothing downstream
            # can pick the unloadable file up by name.
            if actual_ext == ".dds" and not dds_file_is_xplane_loadable(p):
                target = tex_dir / f"{clean_base}.png"
                if target.exists():
                    continue
                try:
                    if decode_dds_bytes_to_png(p.read_bytes(), target):
                        decoded_dds_count += 1
                except OSError:
                    pass
                continue

            target = tex_dir / (clean_base + actual_ext)
            # First one wins within a run; the output folder is cleared of
            # last run's textures up front, so this never keeps a stale file.
            if not target.exists():
                try:
                    shutil.copy2(p, target)
                    copied_count += 1
                except Exception:
                    pass
        if decoded_dds_count:
            hooks.log(f"Decoded {decoded_dds_count} DDS texture(s) X-Plane can't load as-is "
                      f"(DX10/BC7/BC5, non-power-of-2 or no mips) to PNG.", "info")
        hooks.log(f"Copied {copied_count} standard textures into 'textures' folder.", "success")

        ktx2_files = [p for p in pkg_files if p.is_file() and p.suffix.lower() == '.ktx2']
        # Case-insensitive (see bgl_extractor.glob_ci's own docstring --
        # same real gap: files copied out of a SimObject's own source
        # folder (_copy_simobject_model) keep their original on-disk
        # extension case, and a plain rglob("*.ktx2") silently misses an
        # uppercase ".KTX2" one on any case-sensitive filesystem).
        ktx2_files += [p for p in bgl_extractor.glob_ci(temp_dir, ".ktx2") if p not in ktx2_files]
        total_ktx = len(ktx2_files)
        
        if total_ktx > 0:
            hooks.log(f"Decoding {total_ktx} KTX2 texture files into PNG...", "info")
            decoded_success = 0
            # GPU fork: ProcessPoolExecutor instead of threads -- true
            # parallelism across CPU cores instead of GIL-bound threads,
            # since KTX2 decode/decompress is heavy Python+C-extension work.
            with ProcessPoolExecutor(max_workers=pool_worker_count()) as pool:
                futures = {
                    pool.submit(decode_or_repackage_ktx2, ktx, tex_dir): ktx
                    for ktx in ktx2_files
                }
                for i, future in enumerate(as_completed(futures), 1):
                    res = future.result()
                    if res is True:
                        decoded_success += 1
                    else:
                        hooks.log(f"Failed decoding {futures[future].name}: {res}", "warning")
                        
                    hooks.progress("step2", i, total_ktx)
                    hooks.progress("overall", 25 + (25 * (i / total_ktx)), 100)
                    
                    if i % max(1, (total_ktx // 5)) == 0 or i == total_ktx: 
                        hooks.log(f"Processed KTX2 batch {i}/{total_ktx}", "info")
            hooks.log(f"Successfully decoded {decoded_success}/{total_ktx} KTX2 files.", "success")
        else:
            hooks.progress("step2", 100, 100)
            hooks.progress("overall", 50, 100)

        # --- STEP 3: Mesh Conversion ---
        # Case-insensitive -- same real gap as bgl_extractor.glob_ci
        # (see its docstring): a SimObject-sourced model copied by
        # _copy_simobject_model keeps whatever extension case the
        # source package shipped it with.
        model_files = bgl_extractor.glob_ci(temp_dir, ".glb") + bgl_extractor.glob_ci(temp_dir, ".gltf")
        if opts.models:
            import fnmatch
            _pats = [m.lower() for m in opts.models]

            def _named(f, pats):
                s = Path(f).stem.lower()
                return any(fnmatch.fnmatch(s, q) or s == q or s.split('_lod')[0] == q for q in pats)
            _in, _out = [q for q in _pats if not q.startswith('!')], [q[1:] for q in _pats if q.startswith('!')]   # '!name': all but it
            model_files = [f for f in model_files if (not _in or _named(f, _in)) and not _named(f, _out)]
            hooks.log(f"Model subset: {len(model_files)} model(s) match {len(_pats)} name(s)/pattern(s).")
        total_models = len(model_files)
        hooks.log(f"\n--- 3. Converting {total_models} 3D Meshes (Multi-process) ---")
        offsets = {}
        converted_stems_map = {}
        completed_models = 0   # fork: also defined for a package with no 3D models
        failed_models = 0

        if total_models > 0:

            # extract_image's own texture search list (mesh_convert/
            # convert.py): the source package root FIRST (a texture can
            # be genuinely shipped but unreachable via the model's own
            # relative URI or the normal sibling-folder search, e.g. a
            # stale dev-machine path), THEN the real MSFS install root
            # when configured, so a package's own bundled texture always
            # wins over a same-named base-game one, with base-game as
            # fallback when the package doesn't ship it.
            external_textures_root = [pkg] + ([Path(msfs_install_root)] if msfs_install_root else [])

            # GPU fork: ProcessPoolExecutor instead of threads -- escapes
            # the GIL for the non-numpy portions of conversion (GLTF/JSON
            # parsing, struct unpacking, string formatting).
            # fork: the package's own flood brightness scale (mesh_convert.convert.flood_reference): smaller fixtures than
            # its masts get proportionally less candela
            from mesh_convert.convert import flood_reference
            flood_ref = flood_reference(model_files)
            if flood_ref:
                hooks.log(f"Flood lights: package reference intensity {flood_ref:g}; dimmer fixtures scaled down from mast strength")
            with ProcessPoolExecutor(max_workers=pool_worker_count()) as executor:
                futures = {
                    executor.submit(
                        cached_convert,
                        m, obj_dir, tex_dir, external_textures_root, "0.0", "180.0", "0.0",
                        opts.disable_cache, opts.static_doors, opts.glass_opacity, opts.lamp_glow, flood_ref
                    ): m.stem for m in model_files
                }
                
                for future in as_completed(futures):
                    name = futures[future]
                    try:
                        result_paths = future.result(timeout=60.0)
                        if result_paths:
                            completed_models += 1
                            converted_stems_map[name] = [p.stem for p in result_paths]
                            # convert() re-centers this model around its own XZ
                            # footprint (and re-zeroes its lowest Y point to 0,
                            # whichever direction it started on) and records the
                            # removed offset in a sidecar
                            # next to the .obj files it wrote -- read it back
                            # so the placement loop below (the "offsets"
                            # lookup) can compensate, keeping the object's
                            # final rendered position unchanged despite the
                            # re-centered local geometry.
                            offset_sidecar = obj_dir / f"{name}.originoffset.json"
                            if offset_sidecar.exists():
                                try:
                                    data = json.loads(offset_sidecar.read_text(encoding="utf-8"))
                                    offsets[name.lower()] = (data["x"], data["y"], data["z"])
                                except (OSError, ValueError, KeyError):
                                    pass
                            hooks.log(f"Successfully converted model [{completed_models}/{total_models}]: {name} (split into {len(result_paths)} parts)")
                        else:
                            failed_models += 1
                            hooks.log(f"Failed converting model {name}: Returned None", "warning")
                    except TimeoutError:
                        failed_models += 1
                        hooks.log(f"[TIMEOUT WARNING] Conversion for model '{name}' exceeded 60s limit and was skipped.", "warning")
                    except Exception as e:
                        failed_models += 1
                        hooks.log(f"Error converting model '{name}': {e}", "error")
                        
                    hooks.progress("step3", completed_models + failed_models, total_models)
                    hooks.progress("overall", 50 + (25 * ((completed_models + failed_models) / total_models)), 100)

        hooks.log(f"Mesh conversion finished. Successfully converted {completed_models}/{total_models} models.")

        # GUID-miss fallback: resolve a placement to a converted model
        # by its TITLE when guid_map doesn't. Used by BOTH the
        # terrain-fit pre-warm and the placement loop so a title-
        # resolved object gets the same treatment a guid-resolved one
        # would (pre-warmed fit, offsets, AGL) instead of silently
        # disappearing. A scaled placement resolves to its scaled copy
        # (see the scaled-variant pass just below).
        title_stem_index = build_title_stem_index(converted_stems_map)

        def _resolve_original_stem(pl):
            if pl.get("_scaled_stem"):
                return pl["_scaled_stem"]
            st = guid_map.get(pl["guid"])
            if st and st in converted_stems_map:
                return st
            tk = _model_stem_basename(pl.get("title"))
            if tk:
                cand = title_stem_index.get(tk)
                if cand:
                    return cand
            return st  # None or an unconverted stem -> falls through to the picker

        # fork: the packages' own lighter levels beyond a distance (distance_models.py)
        if opts.distance_models and total_models:
            try:
                import distance_models
                import level_look

                def _convert_far(paths):
                    with ProcessPoolExecutor(max_workers=pool_worker_count()) as ex:
                        jobs = [ex.submit(cached_convert, g, obj_dir, tex_dir, external_textures_root, "0.0", "180.0", "0.0",
                                          opts.disable_cache, opts.static_doors, opts.glass_opacity, False, flood_ref)
                                for g in paths]
                        for g, job in zip(paths, jobs):
                            try:
                                yield job.result(timeout=120.0)
                            except Exception as e:
                                hooks.log(f"Distance model {g.stem} not converted ({e}).", "warning")
                                yield None

                def _look(jobs):
                    with ProcessPoolExecutor(max_workers=pool_worker_count()) as ex:
                        for job in [ex.submit(level_look.levels, j) for j in jobs]:
                            try:
                                yield job.result(timeout=600.0)
                            except Exception as e:
                                hooks.log(f"A model keeps its close-up version at every distance ({e!r}).", "warning")
                                yield None
                distance_models.attach(temp_dir, obj_dir, converted_stems_map, offsets, all_placements, _resolve_original_stem,
                                       _convert_far, log=hooks.log, look=_look)
            except Exception as e:
                hooks.log(f"Distance models skipped ({e}).", "warning")

        # fork: stock plants X-Plane has nothing like become our own trees and planters, stock fence pieces X-Plane's fence, unless the user
        # picked something for them. Trees and fences are DSF polygons, laid with the package's forests below.
        _picks = load_object_replacements(pkg, _SCRIPT_DIR); _laid, _panels = [], []
        if all_placements:
            _mid = tuple(sorted(p[k] for p in all_placements)[len(all_placements) // 2] for k in ("lat", "lon"))
            all_placements, _fences, _panels = stock_fences.take(all_placements, _SCRIPT_DIR / "data" / "stock_fences.json", _picks, _mid, hooks.log)
            all_placements, _laid = own_plants.plant(all_placements, _SCRIPT_DIR / "data" / "plants", out, _picks, hooks.log); _laid += _fences
        own_plants.register(all_placements, _SCRIPT_DIR / "data" / "plants", obj_dir, tex_dir, converted_stems_map, guid_map,
                            _resolve_original_stem, picks=_picks, log=hooks.log)

        # Scaled placements: a DSF placement can't scale an object, so every
        # (model, scale) actually placed gets its own copy with the scale
        # baked in, registered like a converted model of its own. Its
        # recentering offset scales with it. Done before the sidecar scans
        # below so the copies' sidecars are picked up like any other.
        scaled_variants = 0
        for _p in all_placements:
            _s = float(_p.get("scale", 1.0) or 1.0)
            if abs(_s - 1.0) < 1e-3:
                continue
            _st = _resolve_original_stem(_p)
            if not (_st and _st in converted_stems_map):
                continue
            _key = _st + obj_scale.scale_suffix(_s)
            if _key not in converted_stems_map:
                converted_stems_map[_key] = [obj_scale.make_scaled_variant(obj_dir, _x, _s)
                                             for _x in converted_stems_map[_st]]
                _mx, _my, _mz = offsets.get(_st.lower(), (0.0, 0.0, 0.0))
                offsets[_key.lower()] = (_mx * _s, _my * _s, _mz * _s)
                scaled_variants += 1
            _p["_scaled_stem"] = _key
        if scaled_variants:
            hooks.log(f"Wrote {scaled_variants} scaled object variant(s) for placements MSFS scales "
                      f"(DSF placements can't scale an object).", "info")

        # Proximity-triggered animations (MSFS's Z:VisibleRadiusBox
        # pattern -- doors/barriers/gates that open when the aircraft
        # gets close) have no equivalent stock X-Plane dataref, so
        # mesh_convert keys their ANIM_ blocks to a custom
        # "msfs2xp/proximity/<model>" dataref instead and drops a small
        # "<obj_stem>.proximity.json" sidecar next to each animated
        # .obj it writes. This converter has no idea where any of those
        # objects actually get PLACED (that's decided below, per-tile,
        # from all_placements) -- so cross-referencing happens here:
        # every matched placement whose generated .obj has a sidecar
        # gets recorded into a manifest the companion FlyWithLua plugin
        # reads at runtime to know which datarefs to drive from where.
        proximity_sidecars = {}
        for sidecar in obj_dir.glob("*.proximity.json"):
            try:
                proximity_sidecars[Path(sidecar.stem).stem] = json.loads(sidecar.read_text(encoding="utf-8"))["dataref"]
            except (OSError, ValueError, KeyError):
                pass
        proximity_objects = []

        # Same sidecar pattern, for draped ground-marking footprint
        # area (see mesh_convert.convert.compute_file_flatness_and_reference's
        # footprint_area docstring) -- used below to sort each DSF
        # tile's objects so smaller/more specific marking layers (text,
        # painted lines) draw after, and so land visually on top of,
        # broader ones (a background color fill, base asphalt).
        footprint_sidecars = {}
        for sidecar in obj_dir.glob("*.footprint.json"):
            try:
                footprint_sidecars[Path(sidecar.stem).stem] = json.loads(sidecar.read_text(encoding="utf-8"))["area_m2"]
            except (OSError, ValueError, KeyError):
                pass

        # Which .obj parts are DRAPED (carry ATTR_draped). Needed below to
        # force agl=0 on them: a draped part conforms to terrain per-
        # vertex, so a vertical placement offset is meaningless AND routes
        # it through the DSF 4-plane AGL pool, which X-Plane reads as
        # "explicit height, NOT terrain-draped" -- silently un-draping the
        # markings. .footprint.json alone is NOT this signal (convert only
        # writes it for a draped builder that also accrued per-block
        # footprint areas), so scan the written .obj text directly.
        draped_stems = set()
        for objf in obj_dir.glob("*.obj"):
            try:
                if "\nATTR_draped\n" in objf.read_text(encoding="utf-8", errors="replace"):
                    draped_stems.add(objf.stem)
            except OSError:
                pass

        # --- STEP 4: DSF Compilation ---
        hooks.log(f"\n{'='*50}\n4. COMPILING DSF TILES\n{'='*50}", "header")

        # Clear last run's terrain-fit copies. terrain_fit names each
        # *_tfit_<digest>.obj (own-group fit) or *_tfitlink_<digest>.obj
        # (retroactive shared-rotation link) purely from the placement's
        # lat/lon/hdg, NOT the source .obj's content, and skips the
        # write when a file of that name already exists -- so after the
        # source .obj changes (a new light format, a geometry fix) but
        # the placement doesn't move, the DSF keeps pulling in the STALE
        # copy from a previous run (confirmed: every one of 1217
        # *_tfit_* files survived a full re-convert, silently undoing
        # the LIGHT_SPILL / wig-wag / down-light fixes for every
        # terrain-fitted placement). Also clears the orphans left when
        # a placement DOES move. terrain_fit regenerates what this run
        # needs; its in-process group cache still de-dupes the work.
        #
        # CONFIRMED REAL BUG: this used to glob "*_tfit_*" only, which
        # does NOT match "*_tfitlink_*" (no "_tfit_" substring inside
        # "_tfitlink_" -- "link" follows "tfit" with no underscore) --
        # found a real *_tfitlink_* file a full day stale sitting next
        # to today's fresh geometry for the same object on a real EGLC
        # run. Widened to "*_tfit*" so both variants are always cleared.
        _tfit_cleared = 0
        for _tf in list(obj_dir.glob("*_tfit*")):
            try:
                _tf.unlink()
                if _tf.suffix == ".obj":
                    _tfit_cleared += 1
            except OSError:
                pass
        if _tfit_cleared:
            hooks.log(f"Cleared {_tfit_cleared} terrain-fit copy(ies) from a previous run "
                     f"so this run's source-.obj fixes actually reach the DSF.", "info")

        # Jetways: an MSFS jetway model with a readable rig becomes a
        # working X-Plane 12 jetway with its own look (jetway_rig.py) --
        # placed by an apt.dat 1500 row naming its object, not as a static
        # object. Needs the package's own airport record (the apt.dat it
        # goes in) and an X-Plane 12 apt.dat; otherwise it stays static.
        jetway_models = {}
        jetway_instances = []
        if (opts.usable_jetways and opts.xp_version != "xp11"
                and apt_native.is_usable(native_airport_layout) and total_models):
            _model_by_stem = {m.stem: m for m in model_files}
            _ext_roots = [pkg] + ([Path(msfs_install_root)] if msfs_install_root else [])
            _jw_stems = sorted(converted_stems_map)
            hooks.log(f"Looking for jetway models among {len(_jw_stems)} converted model(s)...", "info")
            _jw_t0 = time.monotonic()
            _jw_jobs = {}
            for _jw_i, _stem in enumerate(_jw_stems, 1):
                if _jw_i % 200 == 0 or time.monotonic() - _jw_t0 > 20:
                    _jw_t0 = time.monotonic()
                    hooks.log(f"Jetway check {_jw_i}/{len(_jw_stems)} models...", "info")
                _src = _model_by_stem.get(_stem)
                if _src is None:
                    continue
                _xml = _src.parent / f"{re.sub(r'_LOD[0-9]+$', '', _src.stem, flags=re.IGNORECASE)}.xml"
                try:
                    _xml_text = _xml.read_text(encoding="utf-8", errors="replace") if _xml.is_file() else ""
                except OSError:
                    _xml_text = ""
                if not jetway_rig.is_jetway_xml(_xml_text):
                    continue
                _jw_jobs[_stem] = (_src, _xml_text, obj_dir, tex_dir, _ext_roots, f"{_stem}_jetway", opts.glass_opacity)
            if _jw_jobs:
                hooks.log(f"Converting {len(_jw_jobs)} jetway model(s)...", "info")
            for _stem, (_jw, _jw_error) in zip(_jw_jobs, jetway_rig.build_all(_jw_jobs.values())):
                if _jw_error:
                    hooks.log(f"Jetway {_stem}: rig not converted ({_jw_error}) -- placed as a static object.", "warning")
                if _jw is None:
                    hooks.log(f"Jetway {_stem}: its rig couldn't be read -- placed as a static object.", "warning")
                    continue
                jetway_models[_stem] = _jw
                # its static parts are never placed: keep them out of the pack
                for _part_stem in converted_stems_map.get(_stem, []):
                    for _f in obj_dir.glob(f"{glob_escape(_part_stem)}.*"):
                        try:
                            _f.unlink()
                        except OSError:
                            pass
            if jetway_models:
                hooks.log(f"{len(jetway_models)} jetway model(s) converted into working X-Plane jetways "
                          f"(their own look, docking with X-Plane's jetway command).", "info")

        # fork: jetways placed by the airport record (0x00DE) as the package's SimObjects
        if (opts.usable_jetways and opts.xp_version != "xp11" and apt_native.is_usable(native_airport_layout)
                and getattr(native_airport_layout, "jetways", None)):
            try:
                import simobject_jetways
                simobject_jetways.add(native_airport_layout.jetways, pkg, obj_dir, tex_dir,
                                      [pkg] + ([Path(msfs_install_root)] if msfs_install_root else []),
                                      jetway_instances, opts.glass_opacity, hooks.log, opts.distance_models)
            except Exception as e:
                hooks.log(f"Airport-record jetways skipped ({e}).", "warning")

        # fork: a model spreading over many buildings (CYXY's 350 x 760 m hangar rows) becomes one object per
        # building, each anchored and fitted to the ground on its own footprint (building_split.py). Off: building_split.CUT
        try:
            import building_split
            building_split.split_placements(obj_dir, converted_stems_map, offsets, all_placements,
                                            _resolve_original_stem, hooks.log, skip=set(jetway_models))
        except Exception as e:
            hooks.log(f"Building split skipped ({e}).", "warning")

        dsf_tiles = {}
        matched_count = 0
        unmatched_guid_samples = set()
        # Every placement that matched NO converted geometry and NO
        # substitution -- collected by (guid, normalized title) so the
        # companion pick_replacements.py browser can list each distinct
        # missing object once with a real count. Written to
        # unresolved_objects.json (app_paths.unresolved_dir) at the end
        # of this step.
        unresolved_objects = {}
        unmatched_placements = []  # the actual placement dicts, for re-resolution after the mid-run prompt
        # User's saved "missing object -> X-Plane library path" picks
        # for this package (pick_replacements.py writes them). Checked
        # before the built-in keyword table, and a "SKIP" pick stops
        # an object being re-listed as unresolved.
        object_replacements = load_object_replacements(_SCRIPT_DIR / "data", pkg, _SCRIPT_DIR)
        if object_replacements:
            hooks.log(f"Loaded {len(object_replacements)} saved object-replacement pick(s) from "
                     f"object_replacements.json.", "info")
        # GUID -> friendly name, so an unresolved placement with a blank
        # title still shows as e.g. "SHS_Clutter_ApronLight_001" in the
        # picker instead of a hex string.
        simprop_names = load_simprop_names(pkg)
        agl_placement_count = 0
        # Where placement heights come from, for the log (see below).
        _height_stats = {"msl": [], "below_origin": 0}
        terrain_fit_applied_count = 0
        terrain_fit_unavailable_warned = False
        terrain_fit_reason_counts = {}
        # Proxy threshold for "this placement is a complex, likely
        # building-scale model" -- a model this heavily split by
        # material is never a small prop. Capped so one airport with
        # thousands of tiny multi-material signs can't flood the log.
        _COMPLEX_MODEL_STEM_THRESHOLD = 10
        _COMPLEX_MODEL_LOG_LIMIT = 40
        complex_model_log_count = 0

        library_substitution_count = 0

        # --- ground grid + terrain fit (multi-process) -----------------
        # Every placement is fitted onto ONE shared grid of X-Plane terrain
        # heights (ground_grid.py), so objects at the same place get the
        # same height whatever they belong to. In order: each model's
        # extent; grid posts around every placement; the grid levelled
        # under buildings on steep ground (largest first); then each
        # placement's fitted copies. The heavy steps run across processes.
        # MSFS authored ground (msfs_terrain.geojson, read by XPTerrainBuilder): with it the terrain under our
        # objects is the author's own, so heights are written as the author placed them -- MSL inside a flatten
        # or ribbon core (its height + the MSFS AGL) and for MSFS MSL placements, AGL everywhere else.
        _authored = None
        _authored_msl = 0
        try:
            import msfs_terraform
            _authored = msfs_terraform.AuthoredGround.from_package([pkg]) or None
            if _authored is not None:
                _authored.count_hits({(round(_p["lat"], 4), round(_p["lon"], 4)) for _p in all_placements if _p.get("lat") is not None})
        except Exception as e:
            hooks.log(f"(MSFS authored ground unavailable: {e})", "warning")
        _apt_alt = native_airport_layout.alt_m if native_airport_layout is not None else None

        _container_ground = {}

        @functools.lru_cache(maxsize=None)
        def _drawn_ground(lat, lon):
            # (models placed by hand on a container's point miss it by a few metres: KDFW's ramps and walkways by 4)
            z = min(((abs(a - lat) + abs(o - lon), v) for (a, o), v in _container_ground.items()
                     if abs(a - lat) < 1e-4 and abs(o - lon) < 1e-4), default=(0, None))[1]
            return z if z is not None else _bare_ground(lat, lon)

        def _bare_ground(lat, lon):
            """X-Plane's own default terrain: a tile graded from an earlier conversion's file must not decide this one's heights"""
            return (terrain_dem.installed_elevation(xplane_root, lat, lon) if WORK_OUT_STRUCTURES else
                    terrain_dem.get_elevation(xplane_root, lat, lon, levelled=False) if xplane_root is not None else None)

        def _solved_ground(lat, lon):
            return min(((abs(a - lat) + abs(o - lon), v) for (a, o), v in _container_ground.items()
                        if abs(a - lat) < 1e-4 and abs(o - lon) < 1e-4), default=(0, None))[1]

        def _ground_under(p):
            """What a placement's stated height counts from off the author's ground, as AuthoredGround.under asks"""
            return _solved_ground if STATED_HEIGHTS_ONLY and "ground_lat" not in p else _drawn_ground
        if _authored is not None and _authored.shaped:
            try:
                import jetway_mounts
                _gates = [jetway_rig.placed(_jw, _la, _lo, _h)[:2] for _jw, _la, _lo, _h in jetway_instances + [
                    (jetway_models[_s], _p["lat"], _p["lon"], _p["hdg"]) for _p in all_placements
                    for _s in (_resolve_original_stem(_p),) if _s in jetway_models]]
                _container_ground.update(jetway_mounts.container_grounds(
                    _gates, _corridor_models(_gates, all_placements, _authored, _resolve_original_stem, converted_stems_map,
                                             offsets, obj_dir), _authored,
                    _bare_ground, hooks.log))
            except Exception as e:
                hooks.log(f"Container ground from the jetways skipped ({e}).", "warning")
            try:
                _n = 0 if STATED_HEIGHTS_ONLY else _seat_on_shapes(all_placements, _authored, _resolve_original_stem, converted_stems_map, offsets, obj_dir,
                                     _container_ground, _drawn_ground, hooks.log)
                if _n:
                    hooks.log(f"{_n} bridge(s) and other large model(s) whose origin is off the ground the package shapes are seated "
                              f"where their decks meet it.", "info")
            except Exception as e:
                hooks.log(f"Seating large models on the package's ground skipped ({e}).", "warning")
        # MSFS MSL off every core: kept MSL (XPTerrainBuilder's v11 check: putting near-ground ones on the ground
        # landed them +1.8 m off and split structures between MSL and ground parts). Negative = off.
        _OFFCORE_GROUND_M = -1.0
        _authored_offcore = 0  # MSFS MSL placements off every core, written AGL
        _need = {}            # flatten feature index -> footprints of the placements written MSL on it
        _need_ext = {}        # model stems -> extent, for those footprints

        precomputed_fits = {}
        precomputed_lifts = {}
        ground = None        # the shared ground_grid.Grid
        skirt_levels = {}    # group key -> level set under that placement
        if xplane_root is not None:
            _jobs = {}
            for _p in all_placements:
                _os = _resolve_original_stem(_p)
                if not (_os and _os in converted_stems_map) or _os in jetway_models:
                    continue
                _mx, _my, _mz = offsets.get(_os.lower(), (0.0, 0.0, 0.0))
                _alat, _alon = geo_transform.local_offset_to_latlon(
                    _p["lat"], _p["lon"], _p["hdg"], _mx, _mz)
                _stems = converted_stems_map[_os]
                _gk = terrain_fit.group_key(_stems, _alat, _alon, _p["hdg"], use_pol_polygons)
                _jobs.setdefault(_gk, (_stems, _alat, _alon, _p["hdg"], _p.get("height_offset", 0.0) + _my))
            if _jobs:
                _workers = pool_worker_count()
                _obj_dir_s, _xp_s, _skip_d = str(obj_dir), str(xplane_root), bool(use_pol_polygons)
                _flat_z = terrain_dem.flat_zones()
                _area = terrain_dem.area()
                # parse the drawn terrain mesh once here; the workers load it
                _first = next(iter(_jobs.values()))
                terrain_dem.get_elevation(xplane_root, _first[1], _first[2])
                try:
                    _models = {tuple(sorted(j[0])) for j in _jobs.values()}
                    _extents = {}
                    with ProcessPoolExecutor(max_workers=_workers) as _ex:
                        for _f in as_completed([_ex.submit(_model_extent_worker, m, _obj_dir_s) for m in _models]):
                            _m, _e = _f.result()
                            _extents[_m] = _e

                    _lats = [j[1] for j in _jobs.values()]
                    _lons = [j[2] for j in _jobs.values()]
                    ground = ground_grid.Grid.around((min(_lats) + max(_lats)) / 2, (min(_lons) + max(_lons)) / 2)
                    _corners = {}
                    _keys = set()
                    for _gk, (_st, _la, _lo, _hd, _agl) in _jobs.items():
                        _e = _extents.get(tuple(sorted(_st)))
                        _ext = _e if _e is not None else {"x0": 0.0, "x1": 0.0, "z0": 0.0, "z1": 0.0}
                        _cs = terrain_fit.footprint_corners(_la, _lo, _hd, _ext, margin=ground_grid.SPACING_M)
                        _corners[_gk] = _cs
                        _keys |= ground.blocks_touching(min(c[0] for c in _cs), max(c[0] for c in _cs),
                                                        min(c[1] for c in _cs), max(c[1] for c in _cs))
                    _keys = sorted(_keys)
                    _chunk = max(1, len(_keys) // (_workers * 4) + 1)
                    with ProcessPoolExecutor(max_workers=_workers) as _ex:
                        _futs = [_ex.submit(_grid_block_worker, _keys[i:i + _chunk], ground.lat0, ground.lon0,
                                            ground.dlat, ground.dlon, _xp_s, _flat_z, _area)
                                 for i in range(0, len(_keys), _chunk)]
                        for _f in as_completed(_futs):
                            ground.add_blocks(_f.result())

                    def _footprint_area(gk):
                        e = _extents.get(gk[0])
                        return 0.0 if e is None else (e["x1"] - e["x0"]) * (e["z1"] - e["z0"])
                    for _gk in sorted(_jobs, key=_footprint_area, reverse=True):
                        _st, _la, _lo, _hd, _agl = _jobs[_gk]
                        _lv = terrain_fit.steep_level(ground, _la, _lo, _hd, _extents.get(tuple(sorted(_st))), _agl)
                        if _lv is not None:
                            ground.level(_corners[_gk], _lv)
                            skirt_levels[_gk] = _lv
                    hooks.log(f"Ground grid: {len(ground)} block(s) of {ground_grid.SPACING_M:g} m posts around "
                              f"{len(_jobs)} placement(s); every object is fitted onto it"
                              + (f", {len(skirt_levels)} building(s) on steep ground kept level with a skirt"
                                 if skirt_levels else "") + ".", "info")

                    _grid_path = temp_dir / "ground_grid.npz"
                    ground.save(_grid_path)
                    if _authored is not None:
                        # objects keep their MSFS heights on the author's ground: no fitted copies
                        _jobs = {}
                    @functools.lru_cache(maxsize=None)
                    def _size(stem):
                        try:
                            return (obj_dir / f"{stem}.obj").stat().st_size
                        except OSError:
                            return 0
                    with ProcessPoolExecutor(max_workers=_workers) as _ex:
                        _futs = [
                            _ex.submit(_terrain_fit_group_worker, _st, _la, _lo, _hd, _skip_d, _obj_dir_s, _xp_s,
                                       _flat_z, _area, str(_grid_path), skirt_levels.get(_gk), _agl)
                            for _gk, (_st, _la, _lo, _hd, _agl) in sorted(      # the biggest first: none is left running alone at the end
                                _jobs.items(), key=lambda j: -sum(_size(s) for s in j[1][0]))
                        ]
                        for _f in as_completed(_futs):
                            _k, _r, _lift = _f.result()
                            if _r is not None:
                                precomputed_fits[_k] = _r
                                precomputed_lifts[_k] = _lift
                    hooks.log(f"Terrain fit: {len(precomputed_fits)}/{len(_jobs)} placement group(s) fitted "
                              f"across {_workers} process(es).", "info")
                except Exception as e:
                    hooks.log(f"Ground grid / terrain fit pool failed ({e}) -- the placement loop will "
                              f"fit each placement inline instead.", "warning")
                    precomputed_fits = {}
                    precomputed_lifts = {}
                    ground, skirt_levels = None, {}

        # Every converted placement, for the passes after the loop.
        _anchor_cluster_candidates = []

        # Per-object exclusion-zone footprints: collected here (real
        # geometry + real placement anchor), resolved into rectangles
        # in one pass after this loop -- see _per_object_exclusion_rects.
        _footprint_exclusion_candidates = []


        _pl_t0 = time.monotonic()
        hooks.log(f"Placing {len(all_placements)} object placement(s)...", "info")
        for _pl_i, p in enumerate(all_placements, 1):
            if time.monotonic() - _pl_t0 > 15:
                _pl_t0 = time.monotonic()
                hooks.log(f"Placing objects {_pl_i}/{len(all_placements)}...", "info")
            original_stem = _resolve_original_stem(p)
            if original_stem in jetway_models:
                jetway_instances.append((jetway_models[original_stem], p["lat"], p["lon"], p["hdg"]))
                matched_count += 1
                continue
            offset = offsets.get(original_stem.lower(), (0.0, 0.0, 0.0)) if original_stem else None

            if original_stem and original_stem in converted_stems_map:
                matched_count += 1
                mid_x, mid_y, mid_z = offset

                # convert() re-centers this model's own geometry around
                # its XZ footprint center (mid_x/mid_z) and re-zeroes
                # its lowest Y point to 0 (mid_y, folded into agl
                # below) -- both need to be undone here at placement
                # time so the final rendered position is unchanged:
                # the placement anchor moves by (mid_x, mid_z), rotated
                # into real-world lat/lon by the object's heading (see
                # geo_transform.local_offset_to_latlon).
                abs_lat, abs_lon = geo_transform.local_offset_to_latlon(
                    p["lat"], p["lon"], p["hdg"], mid_x, mid_z
                )
                tile_lat, tile_lon = math.floor(abs_lat), math.floor(abs_lon)

                # HEIGHT/Y-OFFSET FIX: SPB-attached objects (jetways, GSE,
                # towers, etc.) and BGL placements with a real AGL altitude
                # carry a genuine vertical offset relative to their DSF
                # ground-contact point, computed by bgl_extractor as
                # "height_offset". DSF's OBJECT command has no vertical
                # field of its own, but X-Plane supports explicit-height
                # placement via a second, 4-plane (lon/lat/heading/
                # elevation) point pool in AGL mode -- dsf_compiler.
                # build_dsf routes any object with a nonzero "agl" key
                # through that pool instead of the ordinary terrain-
                # draped one. mid_y is added in here too, since the AGL
                # pool is always terrain-relative, never MSL.
                agl = p.get("height_offset", 0.0) + mid_y
                _offcore_ground = False
                if (_authored is not None and p.get("is_agl") is False and _apt_alt is not None
                        and _authored.core_at(abs_lat, abs_lon) is None):
                    # MSFS MSL off every core: MSFS's base terrain isn't in the pack. Near X-Plane's ground it is a
                    # ground object -> AGL 0 (it follows the ground XPTerrainBuilder builds); higher up (garage
                    # roofs, corridors) it keeps its MSFS MSL height
                    _g = terrain_dem.get_elevation(xplane_root, abs_lat, abs_lon) if xplane_root else None
                    if _g is not None and abs((_apt_alt + p.get("height_offset", 0.0)) - _g) <= _OFFCORE_GROUND_M:
                        _offcore_ground = True
                        agl = mid_y
                        _authored_offcore += 1
                if abs(agl) >= 0.01:
                    agl_placement_count += 1
                if p.get("is_agl") is False and abs(p.get("height_offset", 0.0)) >= 0.05:
                    _height_stats["msl"].append(p.get("height_offset", 0.0))
                if mid_y <= -0.05:
                    _height_stats["below_origin"] += 1

                generated_stems = converted_stems_map[original_stem]
                _footprint_exclusion_candidates.append((generated_stems, abs_lat, abs_lon, p["hdg"]))

                # Terrain fit onto the shared ground grid (see the
                # pre-pass above and terrain_fit.py). Every sibling .obj of
                # one model+placement is fitted together; a fitted copy
                # never replaces the shared original other placements use.
                _fit_gk = terrain_fit.group_key(generated_stems, abs_lat, abs_lon, p["hdg"], use_pol_polygons)
                fit_results = precomputed_fits.get(_fit_gk)
                if _authored is not None:
                    # placed as the author placed it (see below): no terrain-fitted copy
                    fit_results = {s_: (s_, False, "authored_ground") for s_ in generated_stems}
                    ground_lift = 0.0
                elif fit_results is None:
                    fit_results = terrain_fit.get_or_create_fitted_group(
                        obj_dir, generated_stems, abs_lat, abs_lon, p["hdg"], xplane_root,
                        skip_draped_positions=use_pol_polygons, grid=ground,
                        skirt_level=skirt_levels.get(_fit_gk), agl=agl)
                    ground_lift = terrain_fit.group_lift(_fit_gk)
                else:
                    ground_lift = precomputed_lifts.get(_fit_gk, 0.0)

                warned_unavailable_this_group = False
                group_any_applied = False
                group_reasons = set()
                _stem_entries = {}
                _src = structures.source(p, original_stem, mid_y, _apt_alt)
                for obj_stem in generated_stems:
                    placed_stem, fit_applied, fit_reason = fit_results[obj_stem]
                    terrain_fit_reason_counts[fit_reason] = terrain_fit_reason_counts.get(fit_reason, 0) + 1
                    if fit_applied:
                        terrain_fit_applied_count += 1
                        group_any_applied = True
                    else:
                        group_reasons.add(fit_reason)
                        if fit_reason == "terrain_unavailable" and not terrain_fit_unavailable_warned and not warned_unavailable_this_group:
                            warned_unavailable_this_group = True
                            terrain_fit_unavailable_warned = True
                            hooks.log(
                                "Rigid-object terrain fit: real X-Plane terrain data isn't "
                                "available for this airport (no X-Plane install found, no default "
                                "elevation tile for this area, or py7zr isn't installed -- "
                                "'pip install py7zr' to enable it). Large buildings will keep their "
                                "originally converted, unwarped geometry.", "warning")

                    # A DRAPED part conforms to real terrain per-vertex, so
                    # a vertical placement offset on it is meaningless -- and
                    # routing it through the DSF's 4-plane AGL pool makes
                    # X-Plane read it as "explicit height, NOT terrain-
                    # draped", silently un-draping it. Any model whose
                    # recenter produced a Y lift (a footing a few cm below
                    # origin is enough) or that carries an SPB height_offset
                    # then had ALL its parts -- ground markings included --
                    # go AGL: confirmed as ~2/3 of every placement landing in
                    # the AGL pool and stand-number text floating/z-fighting
                    # away. draped_stems (built by scanning each .obj for
                    # ATTR_draped) is the reliable draped test -- placed_stem
                    # is what a terrain-fit swap may have renamed it to,
                    # obj_stem is convert()'s original.
                    footprint_area = footprint_sidecars.get(obj_stem)
                    part_is_draped = obj_stem in draped_stems or placed_stem in draped_stems
                    entry = {
                        "name": placed_stem, "lat": abs_lat, "lon": abs_lon, "hdg": p["hdg"],
                        "agl": 0.0 if part_is_draped else agl + ground_lift,
                    }
                    if footprint_area is not None:
                        entry["footprint_area"] = footprint_area
                    entry["_src"] = _src
                    if _authored is not None:
                        entry["name"] = obj_stem                   # unwarped: the ground is the author's own
                    if _authored is not None and not part_is_draped:
                        _core = _authored.core_at(abs_lat, abs_lon)
                        _abs = p.get("is_agl") is False and _apt_alt is not None
                        _base = _core if _abs else _authored.under(p, abs_lat, abs_lon, p.get("height_offset", 0.0) or 0.0, _ground_under(p))
                        if _base is None and _abs and not _offcore_ground:
                            entry["msl"] = _apt_alt + agl          # elevated MSFS MSL placement off every core
                        elif _base is not None:
                            # on the author's ground: MSFS MSL as placed, MSFS AGL over the core's height
                            entry["msl"] = (_apt_alt + agl) if _abs else (_base[2] + agl)
                            entry["_from"] = None if _abs else _base[1]; entry["_base"] = _base[2]
                            if _base[1] in ("seated", "terrain") or p.get("_split"):
                                entry["_rigid"] = True         # its height is the whole model's, not this piece's
                            if _core is not None and _core[1] == 'flatten':
                                _k = tuple(sorted(generated_stems))
                                if _k not in _need_ext:
                                    _need_ext[_k] = terrain_fit.model_extent(obj_dir, list(generated_stems))
                                _e = _need_ext[_k]
                                if _e is not None:
                                    _fp = (abs_lat, abs_lon, p["hdg"], _k)
                                    _need.setdefault(_core[0], {})[_fp] = terrain_fit.footprint_corners(
                                        abs_lat, abs_lon, p["hdg"], _e)
                        if "msl" in entry:
                            entry["agl"] = 0.0
                            _authored_msl += 1
                        else:
                            entry["agl"] = agl                     # MSFS AGL, no X-Plane terrain-fit lift
                    dsf_tiles.setdefault((tile_lat, tile_lon), []).append(entry)
                    dataref = proximity_sidecars.get(obj_stem)
                    if dataref:
                        proximity_objects.append({"dataref": dataref, "lat": abs_lat, "lon": abs_lon})
                    _stem_entries[obj_stem] = (entry, fit_applied, part_is_draped, fit_reason)

                _anchor_cluster_candidates.append({
                    "group_key": _fit_gk, "raw_lat": p["lat"], "raw_lon": p["lon"], "hdg": p["hdg"],
                    "abs_lat": abs_lat, "abs_lon": abs_lon,
                    "agl": agl, "height_offset": p.get("height_offset", 0.0), "mid_x": mid_x, "mid_z": mid_z,
                    "mid_y": mid_y, "model": original_stem, "title": p.get("title") or "", "src": _src,
                    "source": p.get("source") or "", "is_agl": p.get("is_agl"), "alt": p.get("alt"),
                    "any_applied": group_any_applied, "stem_entries": _stem_entries,
                    "ground_lift": ground_lift,
                })

                # A model split into many sub-object files (walls/roof/
                # windows/trim/...) is the closest cheap proxy available
                # here for "this is a large, complex building" without
                # re-deriving terrain_fit's own footprint math a second
                # time. Named per-model logging for exactly these,
                # capped, is what makes "is my terminal actually getting
                # corrected, and if not why" answerable from the log
                # directly instead of needing pixel-level forensics --
                # confirmed necessary: main.py previously only ever
                # logged ONE aggregate "N placements corrected" number,
                # with zero way to tell a specific building's own
                # outcome, or that TILTED was excluding it (see
                # terrain_fit.py's own docstring for why that mattered).
                if len(generated_stems) >= _COMPLEX_MODEL_STEM_THRESHOLD and not group_any_applied and complex_model_log_count < _COMPLEX_MODEL_LOG_LIMIT:
                    complex_model_log_count += 1
                    hooks.log(
                        f"Rigid-object terrain fit: '{original_stem}' ({len(generated_stems)} "
                        f"sub-objects) was NOT corrected -- {sorted(group_reasons)}", "info")
            else:
                lib_path = resolve_library_substitution(
                    p.get("title"), guid=p.get("guid"),
                    approximate=opts.approximate_substitution,
                    replacements=object_replacements)
                if lib_path == SKIP_SUBSTITUTION:
                    # user deliberately chose to place nothing for this
                    # object -- count it as resolved, don't re-list it
                    matched_count += 1
                elif lib_path and (abs(float(p.get("height_offset", 0.0) or 0.0))
                                   < REPLACEMENT_MIN_HEIGHT.get(str(p.get("guid") or "").strip("{}").lower(), -1.0)):
                    matched_count += 1   # fork: a rooftop item (KMFR: on the ground) -- its X-Plane stand-in would float
                elif lib_path:
                    matched_count += 1
                    library_substitution_count += 1
                    tile_lat, tile_lon = math.floor(p["lat"]), math.floor(p["lon"])
                    _lib_entry = {"name": None, "library_path": lib_path,
                                  "lat": p["lat"], "lon": p["lon"], "hdg": p["hdg"], "agl": 0.0,
                                  "_src": structures.source(p, lib_path, 0.0, _apt_alt)}
                    if str(p.get("guid") or "").strip("{}").lower() in REPLACEMENT_AIM_AT_STAND:
                        _lib_entry["_aim_stand"] = True
                    _up = REPLACEMENT_UNLESS_POLE.get(str(p.get("guid") or "").strip("{}").lower())
                    if _up is not None:
                        _lib_entry["_unless_pole_m"] = _up
                    # the MSFS height: AGL as placed, or MSL inside the author's own ground / when MSFS gave MSL
                    _h = float(p.get("height_offset", 0.0) or 0.0)
                    if _authored is not None:
                        _core = _authored.core_at(p["lat"], p["lon"])
                        _abs = p.get("is_agl") is False and _apt_alt is not None
                        _base = _core if _abs else _authored.under(p, p["lat"], p["lon"], _h, _ground_under(p))
                        if _base is not None:
                            _lib_entry["msl"] = (_apt_alt + _h) if _abs else (_base[2] + _h)
                            _lib_entry["_from"] = None if _abs else _base[1]; _lib_entry["_base"] = _base[2]
                            if _core is not None and _core[1] == 'flatten':
                                _need.setdefault(_core[0], {})[(p["lat"], p["lon"], p["hdg"], lib_path)] = \
                                    terrain_fit.footprint_corners(p["lat"], p["lon"], p["hdg"],
                                                                  {"x0": -2.0, "x1": 2.0, "z0": -2.0, "z1": 2.0})
                        elif _abs:
                            _g = terrain_dem.get_elevation(xplane_root, p["lat"], p["lon"]) if xplane_root else None
                            if _g is not None and abs((_apt_alt + _h) - _g) <= _OFFCORE_GROUND_M:
                                _h = 0.0
                                _authored_offcore += 1
                            else:
                                _lib_entry["msl"] = _apt_alt + _h
                    if "msl" not in _lib_entry and abs(_h) >= 0.01:
                        _lib_entry["agl"] = _h
                    dsf_tiles.setdefault((tile_lat, tile_lon), []).append(_lib_entry)
                else:
                    if p["guid"]:
                        unmatched_guid_samples.add(p["guid"])
                    _gkey = str(p.get("guid") or "").strip().strip("{}").lower()
                    _key = _gkey or (normalize_placement_title(p.get("title")) or "?")
                    _nm = (p.get("title") or simprop_names.get(_gkey) or "").strip()
                    rec = unresolved_objects.setdefault(_key, {
                        "title": _nm, "guid": p.get("guid") or "", "count": 0, "positions": []})
                    if _nm and not rec["title"]:
                        rec["title"] = _nm
                    rec["count"] += 1
                    if p.get("lat") is not None and p.get("lon") is not None and len(rec["positions"]) < 400:
                        rec["positions"].append([round(float(p["lat"]), 7), round(float(p["lon"]), 7)])
                    unmatched_placements.append(p)

        # Flat objects on the airport ground hover over X-Plane's terrain:
        # small ones are dropped, large sheets draped (runway_clutter.py).
        if opts.remove_runway_clutter and apt_native.is_usable(native_airport_layout):
            try:
                _ground = runway_clutter.AirportGround(
                    apt_native.airport_boundary(native_airport_layout),
                    runway_clutter.runway_strips(native_airport_layout))
                _dropped, _sheets = _settle_flat_airport_objects(
                    _anchor_cluster_candidates, obj_dir, dsf_tiles, _ground)
                if _dropped or _sheets:
                    hooks.log(f"Flat objects on the airport ground: removed {_dropped} small one(s) (under "
                              f"{runway_clutter.MAX_HEIGHT_M:g} m tall, no lights), draped {_sheets} large "
                              f"ground sheet(s) onto the terrain.", "info")
            except Exception as e:
                hooks.log(f"(couldn't check for flat objects on the airport ground: {e})", "warning")

        # Bare lights next to a lamp post go into its lamp (lamp_posts.py).
        if opts.attach_bare_lights:
            try:
                _moved, _merged = _attach_bare_lights(dsf_tiles, obj_dir, converted_stems_map)
                if _moved or _merged:
                    hooks.log(f"{_moved} separately placed light(s) attached to the lamp post beside them"
                              + (f", {_merged} duplicate(s) on an already lit lamp removed" if _merged else "")
                              + ".", "info")
            except Exception as e:
                hooks.log(f"(couldn't attach separate lights to lamp posts: {e})", "warning")

        # Looping paths (vehicles driving round) follow the X-Plane ground.
        if xplane_root is not None:
            try:
                _paths = _paths_on_terrain(dsf_tiles, obj_dir, _ground_at(ground, xplane_root))
                if _paths:
                    hooks.log(f"{_paths} moving object(s) set to follow the terrain along their path.", "info")
            except Exception as e:
                hooks.log(f"(couldn't set moving objects onto the terrain: {e})", "warning")

        # No height change for geometry below an object's zero point: X-Plane
        # stands an object on its origin like MSFS does, so parts below it
        # are already below the ground.

        # MSFS terraforming (flatten plates, ramps, heightmaps) for XPTerrainBuilder, beside the placement report:
        # inside these footprints its auto patch takes this as the ground and keeps our objects as authored.
        _shaped = {}                                 # fork: the package's ground and, later, terrain_write's document
        try:
            import msfs_terraform
            _on_kept = msfs_terraform.write_authored_ground(
                [pkg], out / "msfs_terrain.geojson",
                native_airport_layout.ident if native_airport_layout is not None else "",
                log=lambda m: hooks.log(m, "info"),
                need={k: list(v.values()) for k, v in _need.items()} if _authored is not None else None,
                objects=(_StandingModels(dsf_tiles, obj_dir),
                         [jetway_rig.placed(_jw, _la, _lo, _h)[:2] for _jw, _la, _lo, _h in jetway_instances]), keep=_shaped)
            if _authored is not None and not WORK_OUT_STRUCTURES:
                import terrain_patch
                import terrain_write
                _shaped["outlines"], _height_rows = terrain_patch.over_ground(dsf_tiles, terrain_write.meshes(obj_dir), _authored.core_at, lambda m: hooks.log(m, "info"))
                _authored_msl = sum(n for k, n in _height_rows.items() if k.startswith("fixed"))
            elif _on_kept is not None and _authored is not None:
                _n = _small_ones_on_terrain(dsf_tiles, obj_dir, _authored, _on_kept)
                _authored_msl -= _n
                hooks.log(f"{_n} small object part(s) outside the ground kept for the buildings follow X-Plane's terrain.", "info")
        except Exception as e:
            hooks.log(f"(couldn't write msfs_terrain.geojson: {e})", "warning")

        try:
            _airport_alt = native_airport_layout.alt_m if native_airport_layout is not None else None
            _write_placement_report(out / PLACEMENT_REPORT_NAME, _anchor_cluster_candidates, obj_dir,
                                    dsf_tiles, _airport_alt)
            hooks.log(f"Wrote {PLACEMENT_REPORT_NAME} (every placement's height, step by step) to the "
                      f"output folder.", "info")
        except Exception as e:
            hooks.log(f"(couldn't write {PLACEMENT_REPORT_NAME}: {e})", "warning")

        if _authored is not None:
            hooks.log(f"MSFS authored ground: {_authored_msl} object part(s) written at MSL (inside a flatten or "
                      f"ribbon core); {_authored_offcore} MSFS MSL placement(s) off every core within "
                      f"{_OFFCORE_GROUND_M:g} m of the X-Plane ground written on the ground (AGL 0), higher ones keep MSL; the rest keep their MSFS AGL height. Need areas on "
                      f"{len(_need)} flatten plate(s).", "info")
        if agl_placement_count:
            hooks.log(f"{agl_placement_count} placement(s) use native DSF AGL height placement to fix floating/sunken SPB-attached or upper-floor objects.", "info")
        if _height_stats["msl"] or _height_stats["below_origin"]:
            _msl = sorted(_height_stats["msl"])
            hooks.log(f"Placement heights: {len(_msl)} placed at an absolute altitude off the airport "
                      f"elevation" + (f" (by {_msl[0]:+.2f} .. {_msl[-1]:+.2f} m, median "
                                      f"{_msl[len(_msl) // 2]:+.2f} m)" if _msl else "")
                      + f"; {_height_stats['below_origin']} with parts below their ground point "
                        f"(placed with a negative height).", "info")
        if terrain_fit_applied_count:
            hooks.log(f"{terrain_fit_applied_count} rigid placement(s) warped against real sampled X-Plane terrain to fix floating/sunken corners.", "info")
        if terrain_fit_reason_counts:
            hooks.log(f"Rigid-object terrain fit outcomes (by sub-object): {dict(sorted(terrain_fit_reason_counts.items()))}", "info")
        if complex_model_log_count >= _COMPLEX_MODEL_LOG_LIMIT:
            hooks.log(f"(complex-model terrain-fit logging capped at {_COMPLEX_MODEL_LOG_LIMIT} -- more were skipped)", "info")

        hooks.log(f"Successfully mapped placement-to-model matches: {matched_count}/{len(all_placements)}", "success")
        if library_substitution_count:
            hooks.log(f"{library_substitution_count} placement(s) substituted with X-Plane's own default "
                     f"library objects (generic floodlight/apron light fixtures) instead of converted "
                     f"geometry, for native day/night lighting behavior.", "info")
        if unmatched_guid_samples:
            hooks.log(f"Warning: {len(unmatched_guid_samples)} unique GUIDs had placements but no matching extracted model.", "warning")

        # Write the list of still-unresolved objects to the converter's
        # own data folder (never to the source package) so the companion pick_replacements.py browser can
        # let the user map each one to an X-Plane library object (e.g.
        # ASOBO taxiway/runway lights, the PAPI -- assets that simply
        # aren't in the package) and have it applied on the next run.
        try:
            unresolved_path = app_paths.unresolved_dir(pkg) / "unresolved_objects.json"
            if unresolved_objects:
                unresolved_path.parent.mkdir(parents=True, exist_ok=True)
                payload = {
                    "_comment": "Objects this conversion could not match to any converted geometry or "
                                "substitution. Run pick_replacements.py to map them to X-Plane library "
                                "paths; that writes object_replacements.json into the package, which "
                                "the converter reads on the next run. 'positions' are [lat,lon] samples "
                                "(capped at 400) for the picker's map view; 'output' is the converted "
                                "pack the map draws its pavement from.",
                    "package": str(pkg),
                    "output": str(out),
                    "objects": sorted(
                        ({"key": k, **v} for k, v in unresolved_objects.items()),
                        key=lambda r: (-r["count"], (r["title"] or r["key"]).lower())),
                }
                unresolved_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
                hooks.log(f"{len(unresolved_objects)} distinct object(s) unresolved -- wrote "
                         f"{unresolved_path.name} (run pick_replacements.py to assign X-Plane "
                         f"replacements).", "info")
            elif unresolved_path.exists():
                unresolved_path.unlink()
        except OSError as e:
            hooks.log(f"Could not write unresolved_objects.json: {e}", "warning")

        # Base layer for the picker's map view: this run's draped
        # pavement/taxiway footprints in world coords + a thinned set
        # of every placed object's position, dumped so the picker can
        # draw a top-down airport map instantly without re-parsing
        # 10k+ .obj files itself. Built from this run's placements, not
        # from a DSF: the DSF is compiled after the picker has run (so
        # its picks apply to this conversion), and the previous run's
        # DSF is already gone (clean_previous_output). Best-effort --
        # only when there is something to pick, and never fatal.
        if unresolved_objects:
            try:
                hooks.log("Building the picker's map base...", "info")
                _scene = scenery_viewer.scene_from_placements(out, dsf_tiles)
                # OBJ8 .obj has no triangle index in this reader, so the
                # draped footprints are dumped as a thinned POINT CLOUD
                # (a scatter of every Nth pavement vertex) -- enough to
                # read the runway/apron/taxiway silhouette without the
                # spanning-triangle garbage a raw vertex-order polygon
                # would give.
                _pav = []
                _budget = 30000
                for _d in _scene.get("draped", []):
                    _r = _d.get("ring") or []
                    if len(_r) < 3:
                        continue
                    _st = max(1, len(_r) // 400)
                    _pav.extend([round(a, 7), round(o, 7)] for a, o in _r[::_st])
                if len(_pav) > _budget:
                    _st = len(_pav) // _budget + 1
                    _pav = _pav[::_st]
                _ctx = [[round(r["lat"], 7), round(r["lon"], 7)]
                        for r in _scene.get("rigid", [])[:6000]]
                _pool = (_pav + _ctx
                         + [p for v in unresolved_objects.values() for p in v["positions"]])
                if len(_pool) >= 2:
                    _la = [p[0] for p in _pool]
                    _lo = [p[1] for p in _pool]
                    (app_paths.unresolved_dir(pkg) / "unresolved_map.json").write_text(json.dumps({
                        "bounds": [min(_la), max(_la), min(_lo), max(_lo)],
                        "pavement_pts": _pav, "context": _ctx,
                    }), encoding="utf-8")
                    hooks.log(f"Picker map base: {len(_pav)} pavement point(s) + "
                             f"{len(_ctx)} object marker(s) -> unresolved_map.json", "info")
            except Exception as e:
                hooks.log(f"(couldn't build the picker map base: {e} -- the picker will fall "
                         f"back to plotting positions only)", "info")
        else:
            try:
                (app_paths.unresolved_dir(pkg) / "unresolved_map.json").unlink()
            except OSError:
                pass

        # Mid-run replacement prompt: if anything is still unresolved
        # and the caller can show the picker (the GUI can, the CLI
        # can't), give the user the chance NOW -- before the DSF is
        # compiled -- so their picks (an X-Plane library object, or an
        # explicit Skip) apply to THIS conversion, not just the next one.
        # hooks.prompt_replacements blocks until the picker is closed.
        if unresolved_objects and opts.prompt_replacements:
            try:
                hooks.log(f"{len(unresolved_objects)} unresolved object(s) -- opening the replacement "
                         f"picker before DSF compile...", "info")
                hooks.prompt_replacements(Path(pkg), Path(xplane_root) if xplane_root else None)

                # Re-resolve the still-unmatched placements against the
                # freshly-saved picks and place the ones that now hit.
                object_replacements = load_object_replacements(_SCRIPT_DIR / "data", pkg, _SCRIPT_DIR)
                _readded = 0
                _skipped = 0
                for _p in unmatched_placements:
                    _lp = resolve_library_substitution(
                        _p.get("title"), guid=_p.get("guid"),
                        approximate=opts.approximate_substitution,
                        replacements=object_replacements)
                    if _lp == SKIP_SUBSTITUTION:
                        _skipped += 1
                    elif _lp:
                        _tl, _tn = math.floor(_p["lat"]), math.floor(_p["lon"])
                        dsf_tiles.setdefault((_tl, _tn), []).append({
                            "name": None, "library_path": _lp,
                            "lat": _p["lat"], "lon": _p["lon"], "hdg": _p["hdg"], "agl": 0.0,
                        })
                        _readded += 1
                if _readded or _skipped:
                    matched_count += _readded + _skipped
                    library_substitution_count += _readded
                    hooks.log(f"Replacement picks applied to this run: {_readded} object(s) placed from "
                             f"the X-Plane library, {_skipped} object(s) skipped on purpose.", "success")
            except Exception as e:
                hooks.log(f"Mid-run replacement prompt skipped ({e}).", "warning")

        # Cross-object draped-layer merge: MSFS commonly represents one
        # continuous paved/painted surface as several SEPARATE placed
        # objects (not sub-materials of one model) sharing the same
        # texture -- mesh_convert's own per-file draw-order ranking
        # can't prevent two such objects from landing on the same
        # (layer_group, offset) if they came from different source
        # files, which is exactly the recurring z-fighting/floating-veil
        # symptom. Runs per tile, after terrain-fit (so it sees final,
        # possibly-corrected object stems): combines every draped object
        # sharing a texture within that tile into one welded mesh. See
        # draped_merge.py for what it does and doesn't cover.
        polygons_dir = obj_dir.parent / "polygons"
        tile_polygons = {}
        # Ground bake (shizumaat fork): blended MSFS ground layers -> baked
        # draped photo tiles per DSF tile; paint OBJs split at tile edges.
        baked_polygons = {}
        apron_surface = None
        traced_pavement = None
        material_lines = True
        if dsf_tiles and opts.ground_bake:
            try:
                import ground_bake
                baked_polygons, apron_surface = ground_bake.run(
                    model_files, all_placements, _resolve_original_stem, converted_stems_map, dsf_tiles,
                    obj_dir, tex_dir, [pkg] + ([Path(msfs_install_root)] if msfs_install_root else []),
                    polygons_dir, temp_dir / "ground_bake", res=opts.ground_bake_res, log=hooks.log,
                    mode=opts.ground_mode, layout=native_airport_layout)
                try:
                    ground_bake.decal_decks(model_files, all_placements, _resolve_original_stem, converted_stems_map, dsf_tiles, obj_dir,
                                             tex_dir, [pkg] + ([Path(msfs_install_root)] if msfs_install_root else []),
                                             temp_dir / "ground_bake", log=hooks.log)
                except Exception as e:
                    import traceback
                    hooks.log(f"Decal decks failed ({e}).\n" + traceback.format_exc(), "warning")
            except Exception as e:
                import traceback
                hooks.log(f"Ground bake failed ({e}); the converted ground layers are kept as they are.\n"
                          + traceback.format_exc(), "warning")
        # MSFS 2024 material ground (fork): apron polygons with materials -> X-Plane surfaces in apt.dat, package
        # decal materials and painted zones draped on top (HECA-style packages with no ground mesh).
        traced_pavement = getattr(apron_surface, "pavement", None)
        material_lines = apron_surface is None          # the package paints no mesh ground: its lines go in apt.dat
        _aprons = list(getattr(native_airport_layout, "aprons", None) or [])
        if apt_native.is_usable(native_airport_layout):
            apt_native.full_length_runways(native_airport_layout, matched_apt_block, log=hooks.log)
        _mats = None
        if dsf_tiles and opts.ground_mode == "overlay" and any(getattr(a, "material", "") for a in _aprons):
            try:
                import ground_materials
                _mats = ground_materials.load_libraries([pkg] + ([Path(msfs_install_root)] if msfs_install_root else []))
                import ground_wash
                _blended = ground_wash.split(_aprons, _mats)
                _by_material = ground_materials.apron_surface_fn(_aprons, _mats, _blended)
                _by_bake = apron_surface

                def apron_surface(poly, _a=_by_bake, _b=_by_material, _off=_blended):
                    s = _a(poly.vertices) if _a and id(poly) not in _off else None
                    return s if s is not None else _b(poly)
                _quads = [apt_native._runway_quad(r) for r in native_airport_layout.runways]
                _covers = getattr(traced_pavement, "covers", None)
                _twice = ()
                if not (_covers and _quads and _covers(_quads)):          # X-Plane draws the runway markings
                    _maj = ground_materials.majority_surface(_aprons, _mats)
                    _twice = apt_native.runway_paint_twice(
                        native_airport_layout, lambda p: ground_materials.classify(p, _mats, _maj)[0] == "decal")
                    if _twice:
                        hooks.log(f"Runway markings: {len(_twice)} painted number(s)/threshold(s) left to X-Plane's own.", "info")
                import draped_ground
                draped_ground.mark_painted_runways(dsf_tiles, obj_dir, native_airport_layout.runways, log=hooks.log)
                # not where X-Plane paints the runway: its paint is part of the surface, and a layer would cover it
                _bare = [apt_native._runway_quad(r) for r in native_airport_layout.runways if r.painted]
                for _made in (ground_wash.polygons(_aprons, _mats, _blended, tex_dir, polygons_dir, log=hooks.log, runways=_bare),
                              ground_materials.line_polygons(native_airport_layout.painted_lines, _mats, tex_dir, polygons_dir,
                                                             log=hooks.log),
                              ground_materials.decal_polygons(_aprons, _mats, tex_dir, polygons_dir, log=hooks.log,
                                                              skip=_twice)):
                    for _k, _polys in _made.items():
                        baked_polygons[_k] = baked_polygons.get(_k, []) + _polys
            except Exception as e:
                import traceback
                hooks.log(f"MSFS material ground failed ({e}).\n" + traceback.format_exc(), "warning")
        elif apron_surface is not None:
            _bake_fn = apron_surface
            apron_surface = lambda poly, _a=_bake_fn: _a(poly.vertices)
        if dsf_tiles and apt_native.is_usable(native_airport_layout):
            try:
                import draped_ground
                if not any(r.painted for r in native_airport_layout.runways):          # not marked with the material ground above
                    draped_ground.mark_painted_runways(dsf_tiles, obj_dir, native_airport_layout.runways, log=hooks.log)
                if opts.ground_bake:
                    import ground_bake
                    ground_bake.over_runways(obj_dir.parent / "polygons", native_airport_layout.runways, log=hooks.log)
                if opts.exclude_outside_photos:
                    draped_ground.clip_outside_photos(
                        dsf_tiles, obj_dir, apt_native.written_boundary(native_airport_layout, airport_boundary_points), log=hooks.log)
            except Exception as e:
                hooks.log(f"Draped ground check skipped ({e}).", "warning")
        if dsf_tiles:
            objects_before = sum(len(objs) for objs in dsf_tiles.values())
            for (t_lat, t_lon), objects in dsf_tiles.items():
                new_objects, polys = draped_merge.merge_draped_layers_in_tile(
                    obj_dir, t_lat, t_lon, objects, log_callback=hooks.log,
                    use_polygons=use_pol_polygons, polygons_dir=polygons_dir)
                dsf_tiles[(t_lat, t_lon)] = new_objects
                if polys:
                    tile_polygons[(t_lat, t_lon)] = polys
            objects_after = sum(len(objs) for objs in dsf_tiles.values())
            if objects_after < objects_before:
                hooks.log(f"Cross-object draped-layer merge: {objects_before} placed objects "
                         f"reduced to {objects_after} after merging same-texture draped layers "
                         f"within each tile.", "info")
            for _k, _polys in baked_polygons.items():          # under every merged layer: first in the stream
                tile_polygons[_k] = _polys + tile_polygons.get(_k, [])
                dsf_tiles.setdefault(_k, [])
            # fork: stains and covers the package lays one by one (placed_decals.py), over the paint: last in the stream
            try:
                import ground_materials
                import placed_decals
                _dm = ground_materials.load_libraries([pkg] + ([Path(msfs_install_root)] if msfs_install_root else []))
                for _k, _polys in placed_decals.polygons(pkg, _dm, tex_dir, polygons_dir, hooks.log).items():
                    tile_polygons[_k] = tile_polygons.get(_k, []) + _polys
            except Exception as e:
                hooks.log(f"Placed ground decals skipped ({e}).", "warning")
            if tile_polygons:
                total_polys = sum(len(p) for p in tile_polygons.values())
                hooks.log(f"Converted {total_polys} draped triangle(s) across {len(tile_polygons)} "
                         f"tile(s) to real .pol DSF polygons.", "info")

        # Airport-wide exclusion: suppress EVERY default category
        # (including roads/rail, "net") across the airport's real
        # extent -- this scenery's own converted buildings, ground
        # clutter, taxiway/apron pavement markings etc. are a complete
        # replacement for the default airport, and leaving any category
        # unexcluded left default surfaces visibly showing through
        # underneath the new scenery instead.
        #
        # Built from the UNION of two independent sources, not the
        # matched default apt.dat block's own "130 Airport Boundary"
        # ring alone: that ring is X-Plane's own (sometimes old/coarse,
        # occasionally smaller than the real, more detailed MSFS-
        # modeled airport) boundary polygon -- a real airport whose
        # MSFS scenery extends past that old boundary (a newer cargo
        # apron, an expanded ramp) got NO exclusion coverage at all
        # past that edge, letting default trees/autogen buildings/
        # pavement show through right at the airport despite
        # everything else in this feature working. This also means an
        # airport-wide exclusion now exists even when no default
        # apt.dat match was found at all (no match within 15km, no
        # X-Plane install configured, ...).
        #
        # Padded generously (300m/150m, not the ~50m that used to be
        # plenty for boundary-node rounding alone): this single
        # rectangle is now the ONLY exclusion this run emits (see
        # below), so it has to comfortably clear every placed object
        # on its own with margin to spare, not just hug the tightest
        # box that technically contains everything.
        placements_bbox = None
        if dsf_tiles:
            all_lats = [e["lat"] for objs in dsf_tiles.values() for e in objs]
            all_lons = [e["lon"] for objs in dsf_tiles.values() for e in objs]
            if all_lats:
                placements_bbox = apt_dat.boundary_bounding_box(
                    list(zip(all_lats, all_lons)), pad_km=0.3)

        boundary_bbox = None
        boundary_points = []
        if matched_apt_block:
            boundary_points = apt_dat.extract_boundary_ring(matched_apt_block)
            boundary_bbox = apt_dat.boundary_bounding_box(boundary_points, pad_km=0.15)

        # Third, always-available candidate: a generous fixed-radius
        # square centered on the BGL's own airport reference point.
        # boundary_bbox and placements_bbox both have real, confirmed
        # gaps: boundary_bbox depends on finding a default apt.dat
        # match at all (and that match's own boundary ring can be
        # coarse/wrong for an unusual real airport), and placements_bbox
        # only ever covers whatever THIS run actually extracted --
        # which, for scenery whose pavement comes from a BGL vector/
        # polygon format this converter doesn't parse yet (confirmed
        # real case: iniBuilds' EGLC, which stores its entire runway/
        # taxiway/apron shape in a TerrainVectorDb section, not as
        # placed objects at all), silently excludes exactly the area
        # that most needs covering. A fixed radius around the
        # reference point doesn't depend on either of those succeeding
        # -- it's always available and always covers a real airport's
        # full extent by construction, at the cost of being less tight
        # than a shape-aware boundary for a small airport.
        reference_bbox = None
        if airport_ref_lat is not None and airport_ref_lon is not None:
            reference_bbox = apt_dat.boundary_bounding_box(
                [(airport_ref_lat, airport_ref_lon)], pad_km=2.5)

        # Sanity-gate boundary_bbox/reference_bbox against
        # placements_bbox before unioning them (see apt_dat.
        # bbox_is_near) -- a mismatched-airport boundary/reference
        # candidate could otherwise make the exclusion rectangle
        # swallow far more than the actual converted area.
        # placements_bbox, built directly from every converted
        # object's own coordinates, has no equivalent failure mode
        # whenever there's real placement data, so it's the reference
        # every other candidate gets checked against here.
        _EXCLUSION_SANITY_KM = 15.0  # matches the existing default-apt.dat match radius (see the 15km gate above) -- even a very large hub airport's own true footprint tops out a few km across
        if placements_bbox is not None:
            if not apt_dat.bbox_is_near(boundary_bbox, placements_bbox, _EXCLUSION_SANITY_KM):
                hooks.log(
                    f"Discarding the default-apt.dat boundary match exclusion candidate: it's "
                    f"centered more than {_EXCLUSION_SANITY_KM:.0f}km from the actual converted "
                    f"placements' own extent -- almost certainly a mismatched airport rather than "
                    f"this one's real location. Including it would balloon the single airport-wide "
                    f"exclusion rectangle far past the real airport instead of tightly covering it.",
                    "warning")
                boundary_bbox = None
            if not apt_dat.bbox_is_near(reference_bbox, placements_bbox, _EXCLUSION_SANITY_KM):
                hooks.log(
                    f"Discarding the BGL airport-reference-point radius exclusion candidate: it's "
                    f"centered more than {_EXCLUSION_SANITY_KM:.0f}km from the actual converted "
                    f"placements' own extent -- almost certainly a bad/stray coordinate rather than "
                    f"this airport's real location. Including it would balloon the single "
                    f"airport-wide exclusion rectangle far past the real airport instead of tightly "
                    f"covering it.",
                    "warning")
                reference_bbox = None

        # CONFIRMED REAL BUG: unioning boundary_bbox/placements_bbox/
        # reference_bbox into ONE combined rectangle (their bounding
        # box's bounding box) reliably balloons past the real airport
        # -- a real boundary ring or placement extent is rarely a
        # clean rectangle, and reference_bbox alone is a blunt 5km-
        # wide square. Confirmed on a real EGLC conversion: this wiped
        # out X-Plane's default scenery over a huge area of unrelated
        # surrounding city, well past the airport itself.
        #
        # PREFERRED source, per explicit user instruction: one tight
        # rectangle PER converted object (_per_object_exclusion_rects),
        # not one shared shape covering the airport's whole combined
        # extent -- a real airport has genuine gaps between buildings
        # (grass, taxiways, empty apron) that an airport-wide shape
        # still swallowed whole, suppressing default scenery in places
        # nothing was ever placed. Only falls back to the OLD
        # airport-wide shape-aware union (rasterize the real boundary
        # ring's own interior via _polygon_interior_exclusion_rects,
        # plus the real placed-object extent via
        # _built_up_exclusion_rects, same rasterize+dilate+greedy-
        # rectangle-cover pattern used for roads/rail below) when the
        # per-object pass produced nothing at all (no sidecars
        # available for any placement). Roads/rail (net/str) are
        # deliberately NOT part of this -- those stay airport-wide,
        # built separately below.
        # The package's own exclusion rectangles (the areas its author
        # cleared: a block around a terminal, a car park) are drawn into
        # the same grid as the footprints, so overlapping and touching
        # ones become one area instead of a pile of separate rectangles.
        _package_rects = list(all_exclusions)
        _footprint_stats = {}
        shaped_rects = _per_object_exclusion_rects(
            obj_dir, _footprint_exclusion_candidates if opts.exclusions else [],
            extra_rects=_package_rects if opts.exclusions else (),
            stats=_footprint_stats, **EXCLUSION_GRID)
        if not _footprint_stats.get("footprints"):
            shaped_rects = []  # nothing of our own: use the airport-wide fallbacks below
        _used_per_object_rects = bool(shaped_rects)
        # fork (owner 2026-12-20, KPDX without trees): an MSFS exclusion rectangle removes the simulator's objects and
        # buildings, never its trees. X-Plane's forests are cleared under the converted models alone.
        _forest_rects = None
        if _used_per_object_rects and _package_rects:
            _forest_rects = _per_object_exclusion_rects(obj_dir, _footprint_exclusion_candidates, **EXCLUSION_GRID)
        _footprint_rect_count = len(shaped_rects)
        kept_package_rects = len(_package_rects) if _used_per_object_rects else 0
        if not shaped_rects and opts.exclusions:
            if boundary_points:
                shaped_rects.extend(_polygon_interior_exclusion_rects(boundary_points))
            if placements_bbox is not None and all_lats:
                shaped_rects.extend(_built_up_exclusion_rects(all_lats, all_lons, cell_m=150.0, dilate=1))

        # Replace (not append to) the package's own small, per-BGL
        # "obj"-only Exclusion rectangles: those are real data (the
        # original MSFS scenery author's own fine-grained "don't draw
        # this one default tree here" cutouts), but rendering the
        # scenery as dozens of scattered small rectangles alongside
        # this run's own shape-aware ones is confusing to inspect and,
        # since the shape-aware set already excludes every category
        # (not just "obj") across the airport's whole extent, makes
        # every one of those small rectangles strictly redundant --
        # the shape-aware set already covers everything they cover
        # and more. Only fall back to the small per-feature ones when
        # nothing shape-aware could be built at all (no apt.dat match
        # AND no placements), so at least something suppresses
        # default objects.
        if not opts.exclusions:
            hooks.log("Exclusion zones are switched off: no default X-Plane scenery is removed "
                      "under the converted objects (not even the package's own exclusions).", "info")
            all_exclusions = []
        elif shaped_rects or reference_bbox:
            superseded_count = len(all_exclusions)
            if shaped_rects:
                # net/str deliberately excluded here even when shaped_rects
                # fell back to the old airport-wide shape -- roads/rail
                # always get their own, separately-built airport-wide
                # rectangles below (road_rects), so including them here
                # too would only be redundant, never wrong, but leaving
                # it out keeps exactly one source of truth for road
                # exclusion regardless of which shaped_rects branch ran.
                _non_road_categories = tuple(k for k in dsf_compiler.EXCLUSION_PROP_KEYS.keys() if k not in ("net", "str"))
                for r in shaped_rects:
                    r["categories"] = _non_road_categories
                # The package's own rectangles are already part of the
                # footprint grid above: kept, not superseded.
                if _used_per_object_rects:
                    superseded_count = 0
                all_exclusions = list(shaped_rects)
                if _forest_rects is not None:
                    for r in shaped_rects:
                        r["categories"] = tuple(k for k in _non_road_categories if k != "for")
                    for r in _forest_rects:
                        r["categories"] = ("for",)
                    all_exclusions += _forest_rects
                    hooks.log(f"X-Plane's forests are cleared only under the converted models ({len(_forest_rects)} "
                              "rectangle(s)): the package's own exclusion rectangles leave MSFS's trees standing.", "info")
            else:
                reference_bbox["categories"] = tuple(dsf_compiler.EXCLUSION_PROP_KEYS.keys())
                all_exclusions = [reference_bbox]
            source_parts = []
            if _used_per_object_rects:
                source_parts.append("the converted objects' footprints, merged where they lie close together")
                if kept_package_rects:
                    source_parts.append(f"the package's own {kept_package_rects} exclusion rectangle(s)")
            else:
                if boundary_points and shaped_rects:
                    source_parts.append(f"{matched_apt_ident}'s default boundary shape ({len(boundary_points)} point(s))")
                if placements_bbox and shaped_rects:
                    source_parts.append("placed-object extent")
            if not shaped_rects and reference_bbox:
                source_parts.append("a 2.5km fixed radius around the airport reference point")
            source_note = " + ".join(source_parts) if source_parts else "no source available"
            # Roads/rail (net, str) get their OWN set of exclusion
            # rectangles, shaped to where the converted content actually
            # is rather than one big radius: a ~200m grid over every
            # placed object's coordinate, dilated one cell so a road
            # running right along a building edge is still covered, then
            # greedy-rectangled. Default X-Plane car roads only get
            # suppressed where this scenery has something, so roads out
            # in the surrounding fields stay. Falls back to a single
            # 4.5km radius box if there aren't enough placements to
            # build a shape from.
            road_rects = []
            if not opts.exclude_roads:
                pass
            elif dsf_tiles:
                _rlats = [e["lat"] for objs in dsf_tiles.values() for e in objs]
                _rlons = [e["lon"] for objs in dsf_tiles.values() for e in objs]
                road_rects = _built_up_exclusion_rects(_rlats, _rlons, cell_m=200.0, dilate=1)
            _area = boundary_points          # a ring, not airport_boundary_points (loose points)
            if apt_native.is_usable(native_airport_layout):
                _area = apt_native.airport_boundary(native_airport_layout, airport_boundary_points) or boundary_points
            if opts.exclude_roads and _area:
                road_rects = road_rects + _polygon_interior_exclusion_rects(_area)
            if opts.exclude_vegetation:
                _veg = _polygon_interior_exclusion_rects(_area) if _area else []
                if dsf_tiles:
                    _veg += _built_up_exclusion_rects([e["lat"] for o in dsf_tiles.values() for e in o],
                                                      [e["lon"] for o in dsf_tiles.values() for e in o], cell_m=200.0, dilate=1)
                for r in _veg:
                    r["categories"] = ("for",)
                all_exclusions.extend(_veg)
                hooks.log(f"X-Plane's forests are excluded over the airport area ({len(_veg)} rectangle(s)).", "info")
            if not opts.exclude_roads:
                road_note = "X-Plane's roads kept"
            elif road_rects:
                for r in road_rects:
                    r["categories"] = ("net", "str")
                    all_exclusions.append(r)
                road_note = f"plus {len(road_rects)} sim/exclude_net rectangle(s) fitted to the converted-object extent for default car roads"
            elif airport_ref_lat is not None and airport_ref_lon is not None:
                road_bbox = apt_dat.boundary_bounding_box(
                    [(airport_ref_lat, airport_ref_lon)], pad_km=4.5)
                if road_bbox:
                    road_bbox["categories"] = ("net", "str")
                    all_exclusions.append(road_bbox)
                road_note = "plus a wider 4.5km sim/exclude_net rectangle for default car roads (not enough placements to fit tighter)"
            else:
                road_note = "no road exclusion (no placements, no reference point)"
            superseded_note = f" -- superseding {superseded_count} small per-BGL exclusion rectangle(s)" if superseded_count else ""
            hooks.log(f"Using {len(shaped_rects) or 1} shape-aware exclusion rectangle(s) covering "
                     f"{source_note}{superseded_note}, {road_note}.", "info")
        else:
            hooks.log(
                "No airport-boundary exclusion could be built (no default apt.dat match, no "
                "\"130 Airport Boundary\" row, and no placements) -- only per-BGL Exclusion "
                "sections, if any, apply.", "warning")

        # fork: the package's own trees (package_forests.py)
        tile_forests, _planted, _cleared = {}, [], []
        if opts.package_trees:
            try:
                import default_forests
                import package_forests
                _planted, _cleared = package_forests.polygons(pkg)
                if _planted or _cleared:
                    _c = (_planted or _cleared)[0]["points"][0]
                    _near = {}
                    if xplane_root is not None:
                        try:
                            _near = default_forests.around(xplane_root, *_c)
                        except Exception as e:
                            hooks.log(f"X-Plane's local forest types unknown ({e}); temperate ones are used.", "warning")
                    _woods = package_forests.forests(_planted, _near)
                    tile_forests = package_forests.by_tile(_woods)
                    if opts.exclusions:
                        for f in _planted + _cleared:
                            if package_forests.area_m2(f["points"]) >= 2000:
                                for r in _polygon_interior_exclusion_rects(f["points"], cell_m=25.0):
                                    r["categories"] = ("for",)
                                    all_exclusions.append(r)
                    _m2 = sum(package_forests.area_m2(f["points"]) for f in _planted)
                    hooks.log(f"The package's trees: {len(_woods)} area(s), {_m2 / 1e4:.1f} ha, planted as X-Plane forests "
                              f"({', '.join(sorted({w[0].rsplit('/', 1)[1] for w in _woods}))}); {len(_cleared)} area(s) cleared.", "info")
                else:
                    hooks.log("The package plants no trees of its own.", "info")
            except Exception as e:
                hooks.log(f"The package's trees skipped ({e}).", "warning")

        # fork: the trees MSFS grows from its satellite pictures, which no package contains (mapped_trees.py)
        if opts.package_trees if opts.mapped_trees is None else opts.mapped_trees:
            try:
                import default_forests
                import mapped_trees
                import package_forests
                _ring = boundary_points
                if apt_native.is_usable(native_airport_layout):
                    _ring = apt_native.airport_boundary(native_airport_layout, airport_boundary_points) or boundary_points
                _ground = _polygon_interior_exclusion_rects(_ring) if _ring else []
                if dsf_tiles:
                    _ground += _built_up_exclusion_rects([e["lat"] for o in dsf_tiles.values() for e in o],
                                                         [e["lon"] for o in dsf_tiles.values() for e in o], cell_m=100.0,
                                                         dilate=1, max_rects=400)
                _under = _per_object_exclusion_rects(obj_dir, _footprint_exclusion_candidates, cell_m=2.0, pad_m=1.0)
                _near = {}
                if xplane_root is not None and _ground:
                    try:
                        _near = default_forests.around(xplane_root, _ground[0]["south"], _ground[0]["west"])
                    except Exception as e:
                        hooks.log(f"X-Plane's local forest types unknown ({e}); temperate trees are used.", "warning")
                _local = package_forests.species("", _near)
                _trees = mapped_trees.plant(_ground, _under, [f["points"] for f in _planted + _cleared], _near,
                                            _local if re.search(r"_v?hot_", _local) else None, app_paths.cache_dir() / "canopy")
                if _trees:
                    for k, v in package_forests.by_tile(_trees).items():
                        tile_forests.setdefault(k, []).extend(v)
                    if opts.exclusions:              # they stand for X-Plane's own forests on the same ground
                        for r in _ground:
                            all_exclusions.append(dict(r, categories=("for",)))
                    hooks.log(f"Mapped trees: {sum(len(t[2]) for t in _trees)} single tree(s) where MSFS grows its own "
                              "(canopy height map (c) Meta and World Resources Institute, CC BY 4.0).", "info")
                else:
                    hooks.log("The tree map shows no trees at the airport.", "info")
            except Exception as e:
                hooks.log(f"Mapped trees skipped ({e}); X-Plane's own forests stay.", "warning")

        for _l in _laid:                                          # fork: our own trees and the stock fences
            tile_forests.setdefault((math.floor(_l[2][0][0]), math.floor(_l[2][0][1])), []).append(_l)

        tile_exclusions = {}
        for ex in all_exclusions:
            tile_rect = {
                "west": ex["west"], "south": ex["south"],
                "east": ex["east"], "north": ex["north"],
            }
            if "categories" in ex:
                tile_rect["categories"] = ex["categories"]
            # Every DSF tile the rectangle's bounding box actually
            # overlaps, not just whichever single tile its CENTER point
            # falls in -- a rectangle straddling a 1-degree tile
            # boundary (routine for anything but a small airport dead
            # center in its own tile; the whole point of THIS
            # particular rectangle is to cover the airport's real,
            # possibly-boundary-straddling footprint) used to get
            # silently dropped from every tile except the one holding
            # its midpoint, leaving default scenery showing through in
            # the rest -- exactly "exclusion doesn't cover the whole
            # airport". A rectangle edge landing exactly ON a tile
            # boundary (north/east == an integer degree) contributes
            # zero-width overlap into the tile beyond that edge, so
            # that edge tile is excluded from the range rather than
            # spuriously included.
            lat0, lat1 = math.floor(ex["south"]), math.floor(ex["north"])
            lon0, lon1 = math.floor(ex["west"]), math.floor(ex["east"])
            if lat1 == ex["north"] and lat1 > lat0:
                lat1 -= 1
            if lon1 == ex["east"] and lon1 > lon0:
                lon1 -= 1
            for t_lat in range(lat0, lat1 + 1):
                for t_lon in range(lon0, lon1 + 1):
                    tile_exclusions.setdefault((t_lat, t_lon), []).append(tile_rect)
        if all_exclusions:
            per_feature_count = sum(1 for ex in all_exclusions if "categories" not in ex)
            note = (
                f" ({per_feature_count} from the package's own BGL Exclusion sections, "
                f"'obj' category only -- suppresses default 3-D objects but NOT default "
                f"pavement/lines/polygons, since the BGL's own per-record category flags "
                f"aren't decoded)" if per_feature_count else ""
            )
            hooks.log(f"Routed {len(all_exclusions)} exclusion rectangles into "
                     f"{len(tile_exclusions)} DSF tile(s).{note}", "info")
        elif opts.exclusions:
            hooks.log(
                "No exclusion rectangles at all this run -- neither the package's own BGL "
                "Exclusion sections nor the airport-boundary match (see above, if any) "
                "produced any.",
                "info")

        # Terrain-fitted copies no placement ended up using (objects of a
        # container set as one rigid build go back to the model as authored).
        try:
            _used = {e.get("name") for objs in dsf_tiles.values() for e in objs}
            _dropped = 0
            # one directory listing, grouped by stem: a glob per copy re-read
            # the whole folder each time (KDFW: 15,495 copies x 40,000 files, 7 min)
            _by_stem = {}
            for _f in obj_dir.iterdir():
                _by_stem.setdefault(_f.name.split(".", 1)[0], []).append(_f)
            for _stem, _files in _by_stem.items():
                if "_tfit" in _stem and _stem not in _used and any(f.suffix == ".obj" for f in _files):
                    for _side in _files:
                        _side.unlink(missing_ok=True)
                    _dropped += 1
            if _dropped:
                hooks.log(f"Removed {_dropped} terrain-fit copy(ies) no placement uses.", "info")
        except OSError as e:
            hooks.log(f"(couldn't remove unused terrain-fit copies: {e})", "warning")

        # Union with tile_exclusions' own keys, not just dsf_tiles': an
        # exclusion rectangle can (and, for anything but a small airport
        # dead-center in one tile, commonly does -- see above) reach a
        # neighboring tile that has no PLACED OBJECTS of its own at all,
        # e.g. a mostly-empty grass corner of the airport near a tile
        # boundary. Iterating dsf_tiles alone meant that tile's .dsf was
        # simply never written, silently dropping its exclusion (not
        # just misrouting it) -- an empty-objects DSF that carries only
        # the exclusion props is a real, valid tile X-Plane loads
        # correctly (dsf_compiler's pool/cmds encoding already handles
        # zero objects).
        if REPLACEMENT_AIM_AT_STAND:
            try:
                _st = [(q.lat, q.lon) for q in getattr(native_airport_layout, "parkings", None) or []]
                _ta = _aim_lib_at_stands(dsf_tiles, _st)
                if _ta:
                    hooks.log(f"{_ta} stock MSFS flood mast(s) turned to face the stand nearest them.", "info")
            except Exception as e:
                hooks.log(f"Flood mast aiming skipped ({e}).", "warning")
        if REPLACEMENT_UNLESS_POLE:
            try:
                _dp = _drop_lib_on_own_poles(dsf_tiles, obj_dir)
                if _dp:
                    hooks.log(f"{_dp} stock MSFS mast(s) standing on the package's own pole left to that pole.", "info")
            except Exception as e:
                hooks.log(f"Own-pole check skipped ({e}).", "warning")
        if opts.parked_cars == 'xplane':
            try:
                import parked_cars
                parked_cars.replace(dsf_tiles, obj_dir, height=ground.height if ground is not None else None, log=hooks.log)
            except Exception as e:
                hooks.log(f"X-Plane's parked cars skipped ({e}); the package's own are kept.", "warning")
        # fork: generic airport clutter from X-Plane's library where MSFS objects have no names (generic_clutter.py)
        if (opts.generic_clutter and unresolved_objects and apt_native.is_usable(native_airport_layout)):
            try:
                import generic_clutter
                for _k, _v in generic_clutter.plan(native_airport_layout, dsf_tiles, obj_dir,
                                                   native_airport_layout.ident, hooks.log).items():
                    dsf_tiles.setdefault(_k, []).extend(_v)
            except Exception as e:
                hooks.log(f"Generic airport clutter skipped ({e}).", "warning")
        # fork (owner 2026-12-20): msfs_terrain.geojson schema 2: which objects stand together, the ground they need, where pavement
        # meets it. Fixed objects that touch none of that ground follow the terrain, so this comes before the DSFs are written
        if _shaped.get("fc") and dsf_tiles:
            try:
                import terrain_write
                for _objs in dsf_tiles.values():
                    _objs.sort(key=lambda o: o.get("footprint_area", float("inf")), reverse=True)        # as the DSFs get them below
                if apt_native.is_usable(native_airport_layout):
                    _lines = apt_native.build_native_airport(
                        native_airport_layout, stock_block=matched_apt_block, runway_surface=opts.runway_surface,
                        boundary_points=airport_boundary_points, apron_surface=apron_surface, traced_pavement=traced_pavement)[0]
                else:
                    _lines = matched_apt_block or []
                _rows = terrain_write.rows(dsf_tiles, obj_dir)
                _bare = (lambda la, lo: terrain_dem.get_elevation(xplane_root, la, lo, levelled=False)) if xplane_root is not None else None
                if not WORK_OUT_STRUCTURES:
                    import terrain_patch
                    _row_of = {id(_o): (_name, _n) for _name, _objs in zip(_rows, dsf_tiles.values()) for _n, _o in enumerate(_objs)}
                    _outlines = []
                    for _l in _shaped.get("outlines") or ():
                        _at = sorted(_row_of[id(_o)] for _o in _l["objects"] if id(_o) in _row_of and _o.get("msl") is not None)
                        if _at and _l["rings"]:
                            _outlines.append({"tile": _at[0][0], "rows": [_n for _name, _n in _at if _name == _at[0][0]], "rings": _l["rings"],
                                              "model": (_l["objects"][0].get("_src") or {}).get("model") or _l["objects"][0].get("name")})
                    _doc = terrain_patch.build(_shaped["fc"], native_airport_layout.ident if native_airport_layout is not None else "", _rows, _lines,
                                               log=lambda m: hooks.log(m, "info"), bare=_bare, converter=_converter_version(), outlines=_outlines,
                                               heights={_name: terrain_patch.stated(_objs) for _name, _objs in zip(_rows, dsf_tiles.values())}, header={
                                                   "terrain": {"tiles": {_name: terrain_dem.terrain_source(xplane_root, _la + 0.5, _lo + 0.5)[-1:] for _name, (_la, _lo) in zip(_rows, dsf_tiles)}
                                                               if xplane_root is not None else {}},
                                                   "heights_from": dict(collections.Counter(_fixed_from(_o) for _objs in dsf_tiles.values() for _o in _objs if _o.get("msl") is not None)),
                                                   "solved_ground": [[_lo, _la, round(_z, 3)] for (_la, _lo), _z in _container_ground.items()]})
                    if native_airport_layout is not None and native_airport_layout.lat is not None:
                        try:                                   # an extra: the ground is written without it
                            _doc.update(terrain_patch.pavement(native_airport_layout, _mats))
                        except Exception as e:
                            hooks.log(f"The lists of pavement and paths are missing from msfs_terrain.geojson ({e}).", "error")
                        try:
                            _doc.update(terrain_patch.sizes(native_airport_layout, matched_apt_block))
                        except Exception as e:
                            hooks.log(f"The sizes of runways, taxi routes and stands are missing from msfs_terrain.geojson ({e}).", "error")
                    _order = terrain_write.follow_terrain(_doc, _rows, {})            # only the rows' numbers, in the DSFs' order
                    _names = {_name: [dsf_compiler.obj_ref(_objs[_n]) for _n in _order[_name]] for _name, _objs in zip(_rows, dsf_tiles.values())}
                    _shaped["doc"] = (_doc, None, None, _names, {_name: [_rows[_name][_n] for _n in _order[_name]] for _name in _rows})
                else:
                    try:                                   # what belongs together at one height, before the ground is worked out from the objects
                        _objs_of = dict(zip(_rows, dsf_tiles.values()))
                        if structures.seat(structures.build(_objs_of, _rows, _shaped["fc"], {"features": []}, solved=_container_ground), _objs_of, hooks.log):
                            _rows = terrain_write.rows(dsf_tiles, obj_dir)
                    except Exception as e:
                        hooks.log(f"(couldn't seat what stands together: {e})", "warning")
                    _doc, _air, _follow, _routes = terrain_write.build(
                        _shaped["fc"], native_airport_layout.ident if native_airport_layout is not None else "", _rows, _lines,
                        gates=[jetway_rig.placed(_jw, _la, _lo, _h)[:2] for _jw, _la, _lo, _h in jetway_instances],
                        log=lambda m: hooks.log(m, "info"), terrain=_ground_at(ground, xplane_root) if xplane_root is not None else None,
                        bare=_bare,
                        converter=_converter_version(), kept=_shaped.get("kept"), parts_of=terrain_write.parts_of(dsf_tiles, _rows))
                    for (_name, _k), _objs in zip(_rows.items(), dsf_tiles.values()):
                        for _n, _o in enumerate(_objs):
                            if (_name, _n) in _follow:
                                del _o["msl"]
                                _o["agl"] = _follow[_name, _n]
                    _order = terrain_write.follow_terrain(_doc, _rows, _follow)
                    _names = {_name: [dsf_compiler.obj_ref(_objs[_n]) for _n in _order[_name]] for _name, _objs in zip(_rows, dsf_tiles.values())}
                    _shaped["doc"] = (_doc, _air, _routes, _names, {_name: [_rows[_name][_n] for _n in _order[_name]] for _name in _rows})
                    try:                                   # what moves together, for XPTerrainBuilder to seat (msfs_structures.json)
                        _objs_of = dict(zip(_rows, dsf_tiles.values()))
                        _built = structures.build(_objs_of, _rows, _shaped["fc"], _doc, solved=_container_ground)
                        structures.add_ceilings(_doc, _built, _objs_of, _shaped["fc"], hooks.log)
                        _shaped["structures"] = (_built, _objs_of, {_name: [dsf_compiler.obj_ref(_o) for _o in _objs] for _name, _objs in _objs_of.items()})
                    except Exception as e:
                        file_missing(_shaped, "msfs_structures.json", e, hooks.log)
            except Exception as e:
                for _file in ("msfs_terrain.geojson", "msfs_structures.json")[:1 + WORK_OUT_STRUCTURES]:
                    file_missing(_shaped, _file, e, hooks.log)
        all_tile_keys = set(dsf_tiles.keys()) | set(tile_exclusions.keys()) | set(tile_forests)
        if not all_tile_keys:
            hooks.log("[CRITICAL ERROR] No DSF tiles generated! Zero placements successfully matched to valid models.", "error")
            hooks.progress("step4", 100, 100)
            hooks.progress("overall", 100, 100)
        else:
            total_tiles = len(all_tile_keys)
            completed_tiles = 0
            for t_lat, t_lon in all_tile_keys:
                objects = dsf_tiles.get((t_lat, t_lon), [])
                folder_name = f"{math.floor(t_lat / 10) * 10:+03d}{math.floor(t_lon / 10) * 10:+04d}"
                file_name = f"{t_lat:+03d}{t_lon:+04d}"

                dsf_dest = out / "Earth nav data" / folder_name / f"{file_name}.dsf"
                dsf_dest.parent.mkdir(parents=True, exist_ok=True)

                # NOTE: real draw-order among overlapping draped/flat
                # ground markings comes from each .obj's own
                # ATTR_layer_group_draped offset (mesh_convert/
                # draped_ranking.py's draped_layer_offset) -- X-Plane's OBJ8 spec is
                # explicit that CMDS stream order gives NO ordering
                # guarantee at all for draped geometry, so this sort is
                # not the ordering mechanism, just a harmless,
                # redundant-with-the-real-fix tie-breaker kept for
                # cases where two layers happen to land in the exact
                # same layer group AND offset.
                objects = sorted(objects, key=lambda o: o.get("footprint_area", float("inf")), reverse=True)

                tile_excl = tile_exclusions.get((t_lat, t_lon), [])
                tile_polys = tile_polygons.get((t_lat, t_lon), [])
                excl_note = f", {len(tile_excl)} exclusion rect(s)" if tile_excl else ""
                poly_note = f", {len(tile_polys)} draped polygon(s)" if tile_polys else ""
                hooks.log(f"Compiling DSF Tile {file_name} with {len(objects)} items{excl_note}{poly_note}...", "info")
                try:
                    dsf_compiler.build_dsf(t_lat, t_lon, objects, dsf_dest, exclusions=tile_excl, polygons=tile_polys)
                except Exception as e:
                    hooks.log(f"Failed to compile DSF tile {file_name}: {e}", "error")
                    
                if tile_forests.get((t_lat, t_lon)):
                    try:
                        import gateway_fences
                        if not gateway_fences.append_polygons(dsf_dest, tile_forests[(t_lat, t_lon)], hooks.log, what="Trees and fences"):
                            hooks.log("The package's trees and stock fences were not added: DSFTool is missing or failed.", "warning")
                    except Exception as e:
                        hooks.log(f"The package's trees skipped ({e}).", "warning")

                # fork: the gateway airport's fences, when it is this airport (MSFS fences are unnamed stock objects)
                try:
                    if (matched_apt_block and native_airport_layout is not None and dsf_dest.is_file()
                            and apt_native._stock_runways_match(native_airport_layout, matched_apt_block)):
                        import gateway_fences
                        _lay = native_airport_layout
                        _pts = ([(la, lo) for la, lo in (airport_boundary_points or [])]
                                + [(n.lat, n.lon) for n in (_lay.parkings or [])]
                                + [pos for rw in _lay.runways for pos in apt_native.runway_ends(rw)]
                                or [(_lay.lat, _lay.lon)])
                        _box = (min(p[0] for p in _pts) - 0.01, max(p[0] for p in _pts) + 0.01,
                                min(p[1] for p in _pts) - 0.013, max(p[1] for p in _pts) + 0.013)
                        _signs, _feet = gateway_fences.features(dsf_tiles, obj_dir)
                        gateway_fences.add(dsf_dest, xplane_root, _box, hooks.log, signs=_signs, feet=_feet,
                                           own=[(p["lat"], p["lon"]) for p in all_placements if p.get("source") == "LineObject"] + _panels
                                           + gateway_fences.own_models(dsf_tiles, obj_dir))
                        import ground_bake as _gb
                        _own = _gb.paints_markings(model_files)
                        if _own >= _gb.MARKS_MIN_M2:
                            hooks.log(f"Gateway stand numbers and location signs not copied: the package paints its own "
                                      f"ground markings ({_own:.0f} m2).", "info")
                        else:
                            gateway_fences.add_markings(dsf_dest, xplane_root, _box, hooks.log)
                except Exception as e:
                    hooks.log(f"Gateway fences skipped ({e}).", "warning")
                completed_tiles += 1
                hooks.progress("step4", completed_tiles, total_tiles)
                hooks.progress("overall", 75 + (25 * (completed_tiles / total_tiles)), 100)

        for pattern in ("*.proximity.json", "*.footprint.json"):
            for sidecar in obj_dir.glob(pattern):
                try:
                    sidecar.unlink()
                except OSError:
                    pass

        if proximity_objects:
            # Plain space-separated text, not JSON -- the companion
            # FlyWithLua script has to parse this with bare Lua string
            # ops (no guaranteed JSON library across FlyWithLua
            # versions), so the on-disk format is kept as simple as the
            # data itself: one placement per line, "dataref lat lon".
            # Dataref names never contain whitespace (mesh_convert's
            # sanitize_name replaces anything outside [A-Za-z0-9._-]
            # with "_", and the only literal characters added on top are
            # "/"), so plain whitespace splitting is unambiguous.
            plugin_data_dir = out / "plugin_data"
            plugin_data_dir.mkdir(parents=True, exist_ok=True)
            manifest_path = plugin_data_dir / "msfs2xp_proximity.dat"
            with open(manifest_path, "w", encoding="utf-8", newline="\n") as f:
                f.write("# msfs2xp proximity-animation manifest -- generated, do not hand-edit\n")
                f.write("# dataref lat lon\n")
                for obj in proximity_objects:
                    f.write(f"{obj['dataref']} {obj['lat']:.7f} {obj['lon']:.7f}\n")
            hooks.log(f"Wrote proximity-animation manifest ({len(proximity_objects)} object(s), "
                     f"{len(set(o['dataref'] for o in proximity_objects))} unique dataref(s)) to "
                     f"{manifest_path}. These objects render correctly but stay in their default "
                     f"(closed) pose without the companion 'msfs2xp Proximity Animator' FlyWithLua "
                     f"script installed -- see the plugin zip.", "info")

        # --- STEP 5: apt.dat Generation ---
        # X-Plane picks exactly one scenery pack's apt.dat block per ICAO
        # (highest priority wins outright, it does not merge runway data
        # from one pack with ramp data from another), so this custom
        # pack's apt.dat has to be a complete, real airport definition --
        # runways, taxiways, ATC flow/routing, ramps -- not just what we
        # can derive from the MSFS BGL. Reuses the same real-world
        # airport's complete block from the user's own installed
        # X-Plane "Global Airports" pack instead (see apt_dat.py).
        getattr(hooks, "stage", lambda n: None)("apt")
        hooks.log(f"\n{'='*50}\n5. GENERATING apt.dat\n{'='*50}", "header")
        apt_path = out / "Earth nav data" / "apt.dat"
        wrote_apt = False
        if apt_native.is_usable(native_airport_layout):
            # The package's own airport record: runways, lights, signs, the
            # ATC network and stands all come from MSFS; the matched stock
            # block (if any) only contributes flows, metadata, the beacon
            # and ground-vehicle routes MSFS has no equivalent for.
            if opts.gate_airlines_dir: apt_native.GATE_AIRLINES_DIRS[:] = [opts.gate_airlines_dir]
            hooks.log(f"Building the airport record: {len(native_airport_layout.runways)} runway(s), "
                      f"{len(native_airport_layout.parkings)} stand(s), "
                      f"{len(native_airport_layout.taxi_paths)} taxi path(s)...", "info")
            # fork: stands the package names no airline for take them from another pack of the airport (owner 2026-12-19)
            try:
                import xplane_gate_airlines
                _bare = [k for k, p in enumerate(native_airport_layout.parkings)
                         if p.kind in apt_native._GATES or p.kind in apt_native._CARGO
                         if not any(a.upper() != "XXX" for a in p.airlines)]
                if _bare and xplane_root is not None:
                    _ps = native_airport_layout.parkings
                    _got, _from = xplane_gate_airlines.find(
                        xplane_root, native_airport_layout.ident,
                        [(_ps[k].lat, _ps[k].lon, _ps[k].heading, _ps[k].display_name) for k in _bare], skip=(out,),
                        global_apt=apt_dat.find_global_airports_apt_dat(xplane_root))
                    native_airport_layout.other_pack_airlines = ({_bare[i]: v for i, v in _got.items()}, _from)
                    if _got:
                        hooks.log(f"Gate airlines: {len(_got)} of {len(_bare)} stand(s) without any in the package match "
                                  f"a stand of {_from}.", "info")
            except Exception as e:
                hooks.log(f"Gate airlines from other packs skipped ({e}).", "warning")
            rows, apt_report = apt_native.build_native_airport(
                native_airport_layout, stock_block=matched_apt_block,
                runway_surface=opts.runway_surface,
                painted_lines=opts.native_painted_lines or (opts.ground_mode == "overlay" and material_lines and any(
                    getattr(a, "material", "") for a in (native_airport_layout.aprons or []))),
                flatten=opts.flatten_airport, boundary_points=airport_boundary_points,
                apron_surface=apron_surface, traced_pavement=traced_pavement)
            # fork (Noah, KMFR 2026-12-17: two windsocks side by side): a windsock the package places as an object
            # (now X-Plane's windsock_lit) and an apt.dat windsock row a few metres away -- keep only the object.
            _socks = [(o["lat"], o["lon"]) for _objs in dsf_tiles.values() for o in _objs
                      if "windsock" in (o.get("library_path") or "").lower()]
            if _socks:
                def _near_sock(r):
                    f = r.split()
                    la, lo = float(f[1]), float(f[2])
                    return any(abs(la - a) * 111132.0 < 50 and abs(lo - b) * 111320.0 * math.cos(math.radians(a)) < 50
                               for a, b in _socks)
                _n = len(rows)
                rows = [r for r in rows if not (r.startswith("19 ") and _near_sock(r))]
                if len(rows) < _n:
                    apt_report["windsock rows dropped (the package places that windsock)"] = _n - len(rows)

            def _jetway_facades(chains, what):
                """the fixed parts of X-Plane's own jetways: facade chains in the DSF tile under each rotunda"""
                import gateway_fences
                _by_tile = {}
                for _fac, _chain in chains:
                    _tl, _tn = math.floor(_chain[-1][0]), math.floor(_chain[-1][1])
                    _by_tile.setdefault((_tl, _tn), []).append((_fac, 1, _chain))
                for (_tl, _tn), _polys in _by_tile.items():
                    _dsf = (out / "Earth nav data" / f"{math.floor(_tl / 10) * 10:+03d}{math.floor(_tn / 10) * 10:+04d}"
                            / f"{_tl:+03d}{_tn:+04d}.dsf")
                    _n = gateway_fences.append_polygons(_dsf, _polys, hooks.log)
                    if _n:
                        apt_report[what] = apt_report.get(what, 0) + _n

            if opts.usable_jetways and opts.xp_version != "xp11" and getattr(native_airport_layout, "jetways", None):
                try:
                    import simobject_jetways
                    import jetway_mounts
                    import gateway_fences
                    _jfeet = gateway_fences.features(dsf_tiles, obj_dir)[1]
                    _jrows, _jused, _jwalks = simobject_jetways.stock_rows(
                        native_airport_layout.jetways, pkg, stands=native_airport_layout.parkings,
                        mount=lambda la, lo: jetway_mounts.find((la, lo), dsf_tiles, obj_dir),
                        wall=lambda la, lo: jetway_mounts.wall_normal(la, lo, _jfeet), log=hooks.log)
                    if _jrows:
                        rows += _jrows
                        apt_report["X-Plane jetways for stock MSFS jetways"] = len(_jrows)
                    _jetway_facades(_jwalks, "fixed jetway walkways")
                except Exception as e:
                    hooks.log(f"Stock jetways skipped ({e}).", "warning")
            # a jetway model nothing draws (the airport record's own are built from the SimObject, above; with X-Plane's own
            # look, none is drawn) stays out of the pack
            _jws = {_jw.obj_name for _jw in jetway_models.values()} | {_jw.obj_name for _jw, *_ in jetway_instances}
            jetway_rig.drop_models(_jws if opts.xplane_jetways else _jws - {_jw.obj_name for _jw, *_ in jetway_instances},
                                   _jws, obj_dir, tex_dir)
            if jetway_instances:
                _stands = [sp for sp in native_airport_layout.parkings if apt_native.is_aircraft_stand(sp.kind)]
                rows += jetway_rig.rows_for(jetway_instances, stands=_stands, xplane_look=opts.xplane_jetways)
                apt_report["working jetways"] = len(jetway_instances)
                if opts.xplane_jetways:
                    try:
                        import jetway_mounts
                        _jetway_facades(jetway_rig.xplane_rotundas(
                            jetway_instances, jetway_mounts.corridor_headings(dsf_tiles, obj_dir)), "jetway rotundas")
                    except Exception as e:
                        hooks.log(f"Jetway rotundas skipped ({e}).", "warning")
            _made = getattr(native_airport_layout, "generated_flows", "")
            note = f"native {native_airport_layout.ident}" + (f", {'metadata' if _made else 'flows/metadata'} from {matched_apt_ident}"
                                                              if matched_apt_block else "")
            if _made:
                # X-Plane's own airport has no flows (ESSA, NZAA, CYXY, LIRF): apt_native.default_flows made them
                _n = _made.count("; ") + 1
                note += f", ATC flows: {_n} made from the runways"
                hooks.log(f"ATC flows: none in X-Plane's airport, {_n} made from the runways: {_made}.", "info")
            apt_dat.write_airport_lines(apt_path, rows, source_note=note)
            hooks.log(f"Wrote apt.dat for {native_airport_layout.ident} from the package's own airport "
                      f"record: " + ", ".join(f"{v} {k}" for k, v in sorted(apt_report.items())), "success")
            wrote_apt = True
        elif matched_apt_block:
            # The package's airport record couldn't be decoded: fall back to
            # the real-world stock block with its pavement anonymized.
            # keep_lighting=True keeps X-Plane's own runway/taxiway/approach
            # lighting from that block, since nothing native replaces it.
            apt_dat.write_apt_dat(apt_path, matched_apt_block,
                                  source_note=f"matched {matched_apt_ident}", keep_lighting=True)
            hooks.log(f"Wrote apt.dat from the stock {matched_apt_ident} block ({len(matched_apt_block)} lines) "
                      f"-- the package's own airport record could not be decoded.", "warning")
            wrote_apt = True
        else:
            hooks.log("No decodable airport record in the package and no matching default airport -- "
                      "skipping apt.dat generation.", "warning")

        if wrote_apt and opts.no_autodgs:
            # openSAM (the jetway/docking-guidance plugin) leaves a pack's
            # airports alone when this empty file sits in the pack: no
            # docking display or marshaller of its own on top of the ones
            # the MSFS scenery already draws, and no automatic docking.
            try:
                (out / NO_AUTODGS_NAME).write_text("", encoding="utf-8")
                hooks.log(f"Wrote an empty {NO_AUTODGS_NAME}: openSAM adds no docking guidance of its own "
                          f"at this airport.", "info")
            except OSError as e:
                hooks.log(f"(couldn't write {NO_AUTODGS_NAME}: {e})", "warning")

        if wrote_apt:
            # Both apt.dat and an apt.dat.xp11 copy (jetway rows stripped)
            # are written; for an older (pre-11.50) X-Plane 11 install, make
            # the legacy one the active file.
            if opts.xp_version == "xp11":
                shutil.copyfile(apt_path.with_name(apt_path.name + ".xp11"), apt_path)
                hooks.log("apt.dat: legacy X-Plane 11 (pre-11.50) variant active, per the selected target "
                          "version.", "info")

        import finish_pool                         # fork: one set of worker processes for the passes below
        _finish = contextlib.ExitStack(); _finish.enter_context(finish_pool.open_pool())
        # Textures held to what they're drawn on (see texture_budget), and
        # the ones nothing references any more removed. Before the sidecar
        # sweep below: the MeshIR sidecars make measuring objects fast.
        try:
            getattr(hooks, "stage", lambda n: None)("textures")
            _shrunk, _unused = texture_budget.apply_texture_budget(out, max_side=opts.max_texture, log=hooks.log)
            if _shrunk or _unused:
                hooks.log(f"Textures: {_shrunk} reduced to fit the objects they're drawn on "
                          f"(max {opts.max_texture} px), {_unused} unreferenced removed.", "info")
        except Exception as e:
            hooks.log(f"Texture size pass skipped ({e}).", "warning")

        # XPAirportBuilder glass and night rules (shizumaat fork, xp_rules.py)
        if opts.xp_rules:
            try:
                import xp_rules
                getattr(hooks, "stage", lambda n: None)("xp_rules")
                xp_rules.apply(out, log=hooks.log)
            except Exception as e:
                import traceback
                _at = traceback.extract_tb(e.__traceback__)[-1]
                hooks.log(f"XP rules pass failed ({e}; {_at.name}, line {_at.lineno}): the lights and glass of this pack are "
                          f"not finished.", "error")

        if native_airport_layout is not None:      # after xp_rules: it aims the apron floods at the package's own points
            try:
                import stand_points
                stand_points.apply(out, native_airport_layout.parkings, log=hooks.log)
            except Exception as e:
                hooks.log(f"Startup locations not moved to X-Plane's point ({e}).", "warning")

        if opts.xp_rules:
            try:
                import xp_rules
                xp_rules.light_stands(out, log=hooks.log)
            except Exception as e:
                hooks.log(f"Ramp lights left at the package's own brightness ({e}).", "warning")

        if opts.service_vehicles:
            try:
                import service_vehicles
                service_vehicles.apply(out, matched_apt_block or (), log=hooks.log)
            except Exception as e:
                hooks.log(f"Service vehicle parking skipped ({e}).", "warning")

        if opts.close_detail:
            try:
                import close_detail
                close_detail.apply(out, log=hooks.log)
            except Exception as e:
                hooks.log(f"Close-up detail pass skipped ({e}).", "warning")

        if opts.distance_models and not WORK_OUT_STRUCTURES:
            try:                                   # before repeat_draw: a part and its lighter versions then share one material
                import lod_fold
                lod_fold.apply(out, _shaped.get("doc"), log=hooks.log)
            except Exception as e:
                hooks.log(f"Distance models stay objects of their own ({e}).", "warning")

        try:                                       # after the passes above: they read the per-part lines
            import repeat_draw
            repeat_draw.apply(out, repeat_draw.placed(out), log=hooks.log)
        except Exception as e:
            hooks.log(f"Repeated objects pass skipped ({e}).", "warning")

        try:                                       # the last pass on lamps: it repeats them in a second range
            import distance_models
            _n = distance_models.keep_floods(obj_dir)
            if _n:
                hooks.log(f"Distance models: {_n} outdoor lamp(s) keep shining beyond their near model.", "info")
        except Exception as e:
            hooks.log(f"Lamps of distance models skipped ({e}).", "warning")

        try:
            getattr(hooks, "stage", lambda n: None)("pow2")
            _pot = texture_budget.apply_pow2(out, log=hooks.log)
            if _pot:
                hooks.log(f"Textures: {_pot} resampled to power-of-two sides (X-Plane draws other sizes with holes).", "info")
        except Exception as e:
            hooks.log(f"Power-of-two texture pass skipped ({e}).", "warning")
        _finish.close()

        if not WORK_OUT_STRUCTURES:
            (out / "msfs_structures.json").unlink(missing_ok=True)            # an earlier conversion's
        if _shaped.get("doc"):                     # after the last pass that may write a DSF: the file names their rows and contents
            try:
                import terrain_write
                _file = "msfs_terrain.geojson"
                terrain_write.write(*_shaped["doc"], out, log=hooks.log)
                _file = "msfs_structures.json"
                if _shaped.get("structures"):
                    structures.write(*_shaped["structures"], _shaped["fc"], out, converter=_converter_version(), log=hooks.log)
            except Exception as e:
                import traceback
                for _file in (_file, "msfs_structures.json") if _file != "msfs_structures.json" and WORK_OUT_STRUCTURES else (_file,):          # it names the other's hash
                    (out / _file).unlink(missing_ok=True)                 # nor one of an earlier conversion, whose rows are not these
                    file_missing(_shaped, _file, e, hooks.log)
                hooks.log("".join(traceback.format_exc().splitlines(True)[-8:]), "info")

        # objects/ picked up pipeline-internal scratch sidecars along the
        # way (.meshir.pkl for terrain_fit/draped_merge, .footprint.json/
        # .proximity.json/.originoffset.json for main.py's own placement
        # loop) -- X-Plane never reads any of them, so they don't belong
        # in the final shipped scenery pack. Swept up here, once, at the
        # very end, rather than as each pass finishes, since draped_merge
        # (Step 4) still needs .meshir.pkl sidecars for objects that
        # DIDN'T get merged (as does any future re-run against the same
        # obj_dir).
        removed_sidecars = 0
        for suffix in (*_CONVERT_SIDECAR_SUFFIXES, ".originoffset.json"):
            for sidecar in obj_dir.glob(f"*{suffix}"):
                try:
                    sidecar.unlink()
                    removed_sidecars += 1
                except OSError:
                    pass
        if removed_sidecars:
            hooks.log(f"Cleaned up {removed_sidecars} intermediate sidecar file(s) from {obj_dir} "
                     f"(.meshir.pkl/.footprint.json/.proximity.json/.originoffset.json -- pipeline-"
                     f"internal only, not read by X-Plane).", "info")

        if dsf_tiles:
            hooks.mark_complete()
        hooks.log(f"\n{'='*50}\nPIPELINE EXECUTION FINISHED\n{'='*50}", "success")
        for _text in _shaped.get("missing", {}).values():
            hooks.log(_text, "error")

    finally:
        # Previously only reached on the success path (it sat at the end
        # of the try body) -- any exception raised earlier in the
        # pipeline meant this never ran, silently leaking the whole
        # extracted-package temp dir (easily multiple GB) on every
        # failed run. Moved into finally so it always runs, success or
        # not.
        shutil.rmtree(temp_dir, ignore_errors=True)
        # mesh_convert's disk cache has no reuse-based eviction (see
        # cache_utils.enforce_size_cap's own docstring for why it grew
        # unbounded to 392GB in this project's history) -- a periodic
        # sweep here, success or failure, is the safety net. 30GB is
        # generous for a single-airport iteration loop while nowhere
        # near "fills the disk" territory.
        cache_utils.enforce_size_cap("mesh_convert", 30 * 1024**3, log_callback=hooks.log)


