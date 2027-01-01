"""The packages' own coarser levels of detail, as X-Plane distance models (shizumaat fork, owner 2026-12-19).

MSFS swaps a model for a lighter one as it gets smaller on screen (<LOD minSize="..">, percent of the screen's height). The
converter kept one level, so a stand at LIRF drew about 30 M triangles where the package itself draws a third of that. plan()
picks the coarser levels and the distance each takes over from; each is converted as a model of its own (same origin as the near
one, no lights, no draped ground) that X-Plane draws only between its distance and the next one's, while the near one stops at the first."""
import hashlib
import json
import math
import os
import re
import struct
import uuid
from collections import Counter
from pathlib import Path

import numpy as np

from mesh_convert import mesh_ir

SCREEN_M = 137.0          # a model D m across fills minSize % of a 40 deg high view at D * SCREEN_M / minSize metres
FARTHER = 1.25            # swap this many times farther out than MSFS at its default detail setting (2.0 until 2027-01-01)
ALWAYS_M = 100_000.0
MIN_M, MIN_RADII = 50.0, 3.0      # never nearer than this
MAX_RADIUS_M = 800.0      # larger ones are ground or line work (EFHK: 3,500 m); its terminals reach 575 m
LEAST_TRIS, LEAST_GAIN = 600, 0.55       # worth an object of its own: the near level this heavy, the far one this much lighter
USUAL_SIZES = (40.0, 20.0, 10.0, 5.0, 2.0)      # where a package names none (iniBuilds leaves them all 0)
LEAST_SHARE = 0.02        # a level with less than this is a placeholder
_SKIP = ("KHR_animation", "animations", "skins")


def head(glb):
    """the GLB's JSON; some packages pad it with NULs, which json.loads refuses"""
    try:
        if glb[:4] != b"glTF":
            return None
        n = struct.unpack_from("<I", glb, 12)[0]
        return json.JSONDecoder().raw_decode(glb[20:20 + n].decode("utf-8", "replace").lstrip())[0]
    except (ValueError, struct.error):
        return None


def stats(glb, node_matrix, mat_mul):
    """(triangles, radius, {textured material names}, {untextured ones}, moves) of a GLB, or None"""
    js = head(glb)
    if js is None:
        return None
    acc, nodes, mats = js.get("accessors", []), js.get("nodes", []), js.get("materials", [])
    key = lambda m: "".join(c for c in (m.get("name") or "").lower() if c.isalnum())
    has = lambda m: "baseColorTexture" in (m.get("pbrMetallicRoughness") or {})
    tris, lo, hi, seen = 0, [math.inf] * 3, [-math.inf] * 3, 0
    roots = js["scenes"][js.get("scene", 0)].get("nodes") if js.get("scenes") else None
    stack = [(i, None) for i in (roots if roots is not None else range(len(nodes)))]
    while stack and seen < 100_000:
        i, up = stack.pop(); seen += 1
        if not isinstance(i, int) or i >= len(nodes):
            continue
        w = node_matrix(nodes[i]); w = mat_mul(up, w) if up else w
        stack += [(c, w) for c in nodes[i].get("children", [])]
        mesh = nodes[i].get("mesh")
        if mesh is None:
            continue
        for p in js["meshes"][mesh].get("primitives", []):
            e = (p.get("extras") or {}).get("ASOBO_primitive") or {}; a = acc[p["attributes"]["POSITION"]]
            tris += e["PrimitiveCount"] if "PrimitiveCount" in e else acc[p["indices"]]["count"] // 3 if "indices" in p else a["count"] // 3
            if "min" in a and "max" in a:
                for k in range(8):
                    v = [a["max" if k >> j & 1 else "min"][j] for j in range(3)] + [1]
                    for r in range(3):
                        x = sum(w[r][c] * v[c] for c in range(4)); lo[r] = min(lo[r], x); hi[r] = max(hi[r], x)
    return (tris, math.dist(lo, hi) / 2 if lo[0] < math.inf else 0.0, {key(m) for m in mats if has(m)},
            {key(m) for m in mats if not has(m)}, any(js.get(k) for k in _SKIP))


def sizes(min_sizes, levels):
    """minSize per level. Some packages list each twice (ESSA), leave the last one out (KPHX) or give only zeros (KDFW)."""
    m = [x or 0.0 for x in min_sizes]
    if len(m) == 2 * levels and m[::2] == m[1::2]:
        m = m[::2]
    return m if any(m) else list(USUAL_SIZES)


def plan(st, min_sizes, near=0):
    """[(level, metres)], nearest first: every coarser level worth drawing and the nearest place it may take over from the one
    before; level_look moves it out to where that is not seen. st: stats() per level; near: the level converted for close up. One
    level alone left EFHK's tractors at 6,576 triangles to the horizon, where the package has 420 (owner 2027-01-01)."""
    a = st[near]
    if a is None or a[4] or a[0] < LEAST_TRIS or not 0 < a[1] <= MAX_RADIUS_M:
        return []
    out, last = [], a[0]; min_sizes = sizes(min_sizes, len(st))
    for k in range(near + 1, min(len(st), len(min_sizes) + 1)):
        s, m = st[k], min_sizes[k - 1]
        if s is None or not m or m <= 0 or s[4] or s[3] & a[2] or not s[0] or s[0] > LEAST_GAIN * last \
                or (not out and s[0] < LEAST_SHARE * a[0]):
            continue
        out.append((k, round(max(FARTHER * 2 * a[1] * SCREEN_M / m, MIN_RADII * a[1], MIN_M)))); last = s[0]
    return out


FAR_EXT, FAR_TAG = ".far", "_FAR_"
_BLOCK = ("ANIM_begin", "ATTR_light_level", "ATTR_manip", "ATTR_draped")


def is_far(stem):
    return FAR_TAG in stem


def _far_name(stem, k):
    """a model name of its own: the passes after this tell models apart by the 32 hex digits"""
    return f"{re.sub(r'_[0-9a-f]{32}$', '', stem)}{FAR_TAG}{k}_{hashlib.md5(f'{stem}/{k}'.encode()).hexdigest()}"


def save_level(lods, xml, near, decode, sizes_of, node_matrix, mat_mul, out_path):
    """Write the levels plan() picks beside out_path (<model>.glb) as <model>.L<level>D<metres>.far"""
    if len(lods) < 2:
        return []
    glbs = [decode(*l) for l in lods]; out = []
    for k, far in plan([stats(g, node_matrix, mat_mul) if g else None for g in glbs], sizes_of(xml), near):
        p = out_path.with_name(f"{out_path.stem}.L{k}D{far}{FAR_EXT}")
        tmp = p.with_name(f"{p.name}.{uuid.uuid4().hex}"); tmp.write_bytes(glbs[k]); os.replace(tmp, p); out.append(p)
    return out


def _obj_range(text, near, far):
    """The OBJ drawn only between near and far (m): ATTR_LOD must come first of its commands, start at 0 and draw something
    (mesh_ir.nothing_near)"""
    L = [l for l in text.split("\n") if not l.startswith("ATTR_LOD ")]
    last = lambda *k: max((i for i, l in enumerate(L) if l.startswith(k)), default=None)
    if last("IDX", "VT ") is None:
        return None
    if not near:
        lod = [f"ATTR_LOD 0 {far:.0f}"]
    else:
        pc = next((i for i, l in enumerate(L) if l.startswith("POINT_COUNTS ")), None); vt = last("VT "); w = L[pc].split() if pc is not None else None
        if vt is None or w is None:
            return None
        n, idx = int(w[1]), int(w[4]); L[pc] = f"POINT_COUNTS {n + 3} {w[2]} {w[3]} {idx + 3}"
        L[vt + 1:vt + 1] = [l.rstrip("\n") for l in mesh_ir.nothing_near(L[vt].split()[1:4])]
        at = last("IDX", "VT "); L[at + 1:at + 1] = [f"IDX {n + k}" for k in range(3)]
        lod = [f"ATTR_LOD 0 {near:.0f}", f"TRIS {idx} 3", f"ATTR_LOD {near:.0f} {far:.0f}"]
    at = last("IDX", "VT ")
    return "\n".join(L[:at + 1] + lod + L[at + 1:])


def _reach(text):
    m = re.search(r"^ATTR_LOD 0 (\S+)", text, re.M)
    return float(m.group(1)) if m else ALWAYS_M


def _set_range(obj_dir, stem, near, far, shift=None):
    p = obj_dir / f"{stem}.obj"; text = p.read_text(encoding="utf-8")
    if shift is not None and any(shift):
        out = []
        for l in text.split("\n"):
            if l.startswith("VT "):
                w = l.split()
                l = " ".join(["VT"] + [f"{float(w[1 + k]) + shift[k]:.5f}" for k in range(3)] + w[4:])
            out.append(l)
        text = "\n".join(out)
    new = _obj_range(text, near, far)
    if new is None:
        return False
    p.write_text(new, encoding="utf-8"); side = mesh_ir.sidecar_path_for(p)
    if side.exists():
        ir = mesh_ir.load(side); ir.lod_near, ir.lod_far = near or None, far
        if shift is not None:
            ir.positions = np.asarray(ir.positions, float) + np.asarray(shift, float)
        mesh_ir.save(ir, side)
    return True


def attach(models_dir, obj_dir, stems, offsets, placements, resolve, convert, skip=(), log=print, look=None):
    """Convert the saved coarser levels and place each with its near model. stems, offsets: the converted models' parts and
    recentring offsets (extended); convert(path) -> OBJ paths; look(level_look.levels jobs) -> its results, None where one failed:
    without it, at the distances in the files' names. A near model keeps its range when its far one fails."""
    obj_dir = Path(obj_dir); jobs = {}
    for f in sorted(Path(models_dir).rglob(f"*{FAR_EXT}")):
        m = re.fullmatch(r"(.+)\.L(\d+)D(\d+)", f.stem)
        if not m or m.group(1) not in stems or m.group(1) in skip:
            continue
        near = m.group(1); texts = {}
        for s in stems[near]:
            try:
                texts[s] = (obj_dir / f"{s}.obj").read_text(encoding="utf-8")
            except OSError:
                texts = {}; break
        if not texts or any(k in t for t in texts.values() for k in _BLOCK if k != "ATTR_draped"):
            continue                                       # it moves or blinks: one level of it
        lit = [t for t in texts.values() if re.search(r"^LIGHT_", t, re.M)]
        if lit and _is_mast(texts.values()):
            continue                                       # its lenses shine (xp_rules) and must do so from afar
        solid = [s for s, t in texts.items() if "\nTRIS" in t and "ATTR_draped" not in t]
        if solid:
            jobs.setdefault(near, (solid, texts, []))[2].append((float(m.group(3)), int(m.group(2)), f))
    used = Counter(s for s in (resolve(p) for p in placements) if s in jobs); ready = []
    for near in [n for n in jobs if used[n]]:
        for dist, k, f in sorted(jobs[near][2]):
            far = _far_name(near, k); g = f.with_name(f"{far}.glb"); os.replace(f, g); ready.append((near, dist, far, g))
    levels = {}                                            # near model -> [(metres, far model, its parts, shift)], nearest first
    for (near, dist, far, g), paths in zip(ready, convert([r[3] for r in ready])):
        parts = []
        for p in paths or ():
            t = p.read_text(encoding="utf-8")
            if "\nTRIS" in t and not any(b in t for b in _BLOCK):
                parts.append(p.stem)
        solid, texts, _ = jobs[near]
        if not parts or max(_reach(texts[s]) for s in solid) <= dist:
            continue
        side = obj_dir / f"{far}.originoffset.json"
        a = json.loads(side.read_text(encoding="utf-8")) if side.exists() else {}; a = [a.get(k, 0.0) for k in "xyz"]
        b = offsets.get(near.lower(), (0.0, 0.0, 0.0))
        levels.setdefault(near, []).append((dist, far, parts, [x - y for x, y in zip(a, b)]))
    if look is not None:
        jobs_of = {near: (str(obj_dir), {s: _reach(jobs[near][1][s]) for s in jobs[near][0]}, [(d, far, parts, shift) for d, far, parts, shift in got]) for near, got in levels.items()}
        for near, seen in zip(list(levels), look(list(jobs_of.values()))):
            kept = [(round(at), far, parts, shift) for (at, parts), (_, far, _, shift) in zip(seen or (), levels[near]) if at]
            if kept:
                levels[near] = kept
            else:
                del levels[near]                           # every change would be seen, or it could not be told
    made, n = {}, 0
    for near, got in levels.items():
        solid, texts, _ = jobs[near]; until = max(_reach(texts[s]) for s in solid)
        for dist, far, parts, shift in reversed(got):      # from the farthest in: a level that fails leaves its range to the one before
            parts = [s for s in parts if _set_range(obj_dir, s, dist, until, shift)]
            if parts:
                stems[far] = parts; offsets[far.lower()] = offsets.get(near.lower(), (0.0, 0.0, 0.0)); made.setdefault(near, []).append(far); until = dist
        if near in made:
            for s in solid:
                _set_range(obj_dir, s, 0, min(until, _reach(texts[s])))
    more = []
    for p in placements:
        s = resolve(p)
        for far in made.get(s, ()):
            more.append(dict(p, _scaled_stem=far)); n += 1
    placements += more
    log(f"Distance models: {len(made)} model(s) switch to the package's own lighter versions farther away ({sum(map(len, made.values()))} version(s), {n} placement(s)).", "info")
    return len(made)


def _is_mast(texts):
    """tall and slim, over all its parts"""
    lo, hi = np.full(3, np.inf), np.full(3, -np.inf)
    for t in texts:
        V = [l.split()[1:4] for l in t.split("\n") if l.startswith("VT ")]
        if V:
            V = np.array(V, float); lo = np.minimum(lo, V.min(0)); hi = np.maximum(hi, V.max(0))
    s = hi - lo
    return bool(s[1] >= 6.0 and max(s[0], s[2]) <= s[1])


_FLOOD = re.compile(r"^LIGHT_\w+ spot_params_")


def keep_floods(obj_dir):
    """A near model that stops where its lighter version takes over keeps its outdoor lamps beyond that (the last pass: the lamps are
    worked out after attach). EFHK's Terminal 4 lost its floods 620 m away. Indoor lights stop with the rooms they light. Returns the lamps."""
    reach, n = {}, 0
    files = {p: p.name.split(FAR_TAG)[0] for p in Path(obj_dir).glob("*.obj")}
    for p in files:
        m = re.findall(r"^ATTR_LOD \S+ (\S+)", p.read_text(encoding="utf-8", errors="replace"), re.M)
        if is_far(p.stem) or len(m) > 1:
            k = re.split(r"_[0-9a-f]{32}", files[p])[0]
            if m:
                reach[k] = max(reach.get(k, 0.0), float(m[-1]))
    for p in files:
        base = None if is_far(p.stem) else re.match(r"(.+?)_[0-9a-f]{32}", p.stem)
        far = reach.get(base.group(1)) if base else None
        if not far:
            continue
        L = [l for l in p.read_text(encoding="utf-8", errors="replace").split("\n") if l.strip()]
        lod = [i for i, l in enumerate(L) if l.startswith("ATTR_LOD ")]
        if not lod or any(l.startswith(("ANIM_trans", "ANIM_rotate")) for l in L) or not any(l.startswith("VT ") for l in L):
            continue
        cut = lod + [len(L)]; body = [L[a:b] for a, b in zip(cut, cut[1:])]; lamps = [l for l in L[:lod[0]] + body[0] if _FLOOD.match(l)]; last = L[lod[-1]].split()[2]
        if not lamps or len(body) == 1 and float(last) >= far or any(_FLOOD.match(l) for b in body[1:] for l in b):
            continue
        L = L[:lod[0]]; body = [body[0]] + [b + lamps for b in body[1:]]
        if float(last) < far:
            pc = next(i for i, l in enumerate(L) if l.startswith("POINT_COUNTS ")); w = L[pc].split(); v, idx = int(w[1]), int(w[4]); vt = max(i for i, l in enumerate(L) if l.startswith("VT "))
            L[pc] = f"POINT_COUNTS {v + 3} {w[2]} {w[3]} {idx + 3}"; L[vt + 1:vt + 1] = [l.rstrip("\n") for l in mesh_ir.nothing_near(L[vt].split()[1:4])]
            at = max(i for i, l in enumerate(L) if l.startswith(("IDX", "VT "))); L[at + 1:at + 1] = [f"IDX {v + k}" for k in range(3)]
            body.append([f"ATTR_LOD {last} {far:.0f}", f"TRIS {idx} 3"] + lamps)
        p.write_text("\n".join(L + [l for b in body for l in b]) + "\n", encoding="utf-8"); n += len(lamps)
    return n
