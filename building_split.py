"""Split a placed model that spreads over many buildings into one object per building.

Some packages author a whole row of buildings as ONE model (Tailwind CYXY's
"Hangers_SectionC" covers 350 x 760 m). Placed as one object it has one anchor,
so the terrain fit can't level each building on its own footprint (terrain_fit
won't level anything over _SKIRT_MAX_SPAN_M -- it bends the whole model with the
ground instead) and X-Plane judges LOD from one point hundreds of metres from
most of it.

Here every such model's rigid geometry is grouped into buildings by footprint
(triangles whose 2 m cells touch, within GAP_M), and each building becomes a
converted model of its own: its sub-objects cut to its triangles, recentred on
its own footprint, registered in converted_stems_map/offsets like a scaled
variant, with every placement of the source model replaced by one placement
per building. The anchor offsets are computed from the same frame convert()
recentred into, so nothing moves; only the fit gets finer.

Left whole (in a "_rest" part with the source offset): draped ground layers
(they follow the terrain per vertex anyway), sub-objects with no MeshIR
sidecar or whose .obj has things MeshIR doesn't carry (animation, several
LODs, light levels), and lights outside every building.
"""

import dataclasses
from pathlib import Path

import numpy as np

import finish_pool

from mesh_convert import mesh_ir

CUT = False              # Noah, 2026-12-21: connected pieces are never cut, and separate buildings cannot be told reliably. True turns it on again
MIN_SPAN_M = 300.0       # models smaller than this stay one object (terrain_fit._SKIRT_MAX_SPAN_M)
CELL_M = 2.0             # footprint grid
GAP_M = 4.0              # buildings closer than this stay together
SMALL_AREA_M2 = 40.0     # a cluster this small (a lamp, a sign) joins the nearest building within ATTACH_M
ATTACH_M = 30.0
_UNSPLITTABLE = ("ANIM_begin", "ATTR_light_level", "ATTR_manip")


def _load(obj_dir, stem):
    p = Path(obj_dir) / f"{stem}.obj"
    sc = mesh_ir.sidecar_path_for(p)
    if not sc.exists():
        return None
    try:
        text = p.read_text(encoding="utf-8", errors="replace")
        if any(k in text for k in _UNSPLITTABLE) or text.count("ATTR_LOD") > 1:
            return None
        return mesh_ir.load(sc)
    except Exception:
        return None


def _label(mask):
    """4-connected components of a boolean grid: (labels, count). Labels start at 1."""
    lab = np.zeros(mask.shape, np.int32)
    n = 0
    h, w = mask.shape
    for i0, j0 in zip(*np.nonzero(mask)):
        if lab[i0, j0]:
            continue
        n += 1
        lab[i0, j0] = n
        stack = [(i0, j0)]
        while stack:
            i, j = stack.pop()
            for a, b in ((i + 1, j), (i - 1, j), (i, j + 1), (i, j - 1)):
                if 0 <= a < h and 0 <= b < w and mask[a, b] and not lab[a, b]:
                    lab[a, b] = n
                    stack.append((a, b))
    return lab, n


def _dilate(mask, r):
    out = mask.copy()
    for di in range(-r, r + 1):
        for dj in range(-r, r + 1):
            if di * di + dj * dj > r * r:
                continue
            sh = np.roll(np.roll(mask, di, 0), dj, 1)
            if di > 0: sh[:di, :] = False
            if di < 0: sh[di:, :] = False
            if dj > 0: sh[:, :dj] = False
            if dj < 0: sh[:, dj:] = False
            out |= sh
    return out


def buildings(irs, cell=CELL_M, gap=GAP_M):
    """Group rigid triangles into buildings. irs: {stem: MeshIR} (non-draped only).
    Returns (tri_labels {stem: int array per triangle, 0 = none}, n, cell_label(x, z))."""
    tris = {s: ir.positions[np.asarray(ir.indices, np.int64).reshape(-1, 3)] for s, ir in irs.items()
            if len(ir.indices)}
    if not tris:
        return {}, 0, None
    allp = np.concatenate([t.reshape(-1, 3) for t in tris.values()])
    x0, z0 = allp[:, 0].min() - gap, allp[:, 2].min() - gap
    W = int((allp[:, 0].max() + gap - x0) / cell) + 2
    H = int((allp[:, 2].max() + gap - z0) / cell) + 2
    mask = np.zeros((H, W), bool)
    for t in tris.values():
        lo = np.floor((t.min(1)[:, [0, 2]] - (x0, z0)) / cell).astype(int)
        hi = np.floor((t.max(1)[:, [0, 2]] - (x0, z0)) / cell).astype(int)
        for (a, b), (c, d) in zip(lo, hi):
            mask[b:d + 1, a:c + 1] = True
    grown = _dilate(mask, max(1, int(round(gap / 2 / cell))))
    lab, n = _label(grown)

    def at(x, z):
        j = np.clip(((np.asarray(x) - x0) / cell).astype(int), 0, W - 1)
        i = np.clip(((np.asarray(z) - z0) / cell).astype(int), 0, H - 1)
        return lab[i, j]

    out = {s: at(t[:, :, 0].mean(1), t[:, :, 2].mean(1)) for s, t in tris.items()}

    # tiny clusters (a lamp, a bin) join the nearest real building within ATTACH_M
    area = np.bincount(lab[mask], minlength=n + 1) * cell * cell
    cen = {}
    for k in range(1, n + 1):
        ii, jj = np.nonzero(lab == k)
        if len(ii):
            cen[k] = (x0 + (jj.mean() + .5) * cell, z0 + (ii.mean() + .5) * cell)
    big = [k for k in cen if area[k] >= SMALL_AREA_M2]
    remap = np.arange(n + 1)
    if big:
        bc = np.array([cen[k] for k in big])
        for k in cen:
            if area[k] < SMALL_AREA_M2:
                d = np.hypot(*(bc - cen[k]).T)
                if d.min() <= ATTACH_M:
                    remap[k] = big[int(d.argmin())]
    out = {s: remap[v] for s, v in out.items()}
    used = sorted({int(k) for v in out.values() for k in np.unique(v) if k})
    dense = np.zeros(n + 1, int)
    dense[used] = np.arange(1, len(used) + 1)
    out = {s: dense[v] for s, v in out.items()}
    return out, len(used), lambda x, z: dense[remap[at(x, z)]]


def _cut(ir, tri_mask, cx, cz, name):
    idx = np.asarray(ir.indices, np.int64).reshape(-1, 3)[tri_mask]
    used, inv = np.unique(idx.ravel(), return_inverse=True)
    pos = np.array(ir.positions[used], np.float64)
    pos[:, 0] -= cx
    pos[:, 2] -= cz
    return dataclasses.replace(ir, name=name, positions=pos, normals=ir.normals[used], uvs=ir.uvs[used],
                               indices=inv.astype(np.int64), lights=[])


def _shifted(ir, d):
    """ir moved by d = (dx, dy, dz): a co-located model's sub-object brought into the host model's frame."""
    if ir is None or not any(d):
        return ir
    pos = np.array(ir.positions, np.float64) + d if len(ir.positions) else ir.positions
    return dataclasses.replace(ir, positions=pos, lights=[
        dataclasses.replace(l, pos=(l.pos[0] + d[0], l.pos[1] + d[1], l.pos[2] + d[2])) for l in ir.lights])


def split_model(obj_dir, stem_key, stems, offset, min_span=MIN_SPAN_M, guests=()):
    """Split one converted model. Returns [(new_key, [new stems], (mx, my, mz))] or None when it stays whole.

    guests: [(stems, offset)] of models always placed with this one at the same anchor (a terminal's shell and
    its interiors): they are split along the same buildings and each building's pieces of every model become
    ONE object, so they share one anchor and one ground fit (fitted apart, a shell and its interior could sit
    a few tens of cm apart on sloping ground). Their left-over parts keep their own offsets."""
    obj_dir = Path(obj_dir)
    mx, my, mz = offset
    members = [(stems, offset)] + list(guests)
    irs, frame_of = {}, {}
    for m_stems, (gx, gy, gz) in members:
        d = (gx - mx, gy - my, gz - mz)
        for st in m_stems:
            irs[st] = _shifted(_load(obj_dir, st), d)
            frame_of[st] = (gx, gy, gz)
    rigid = {s: ir for s, ir in irs.items() if ir is not None and not ir.draped and len(ir.positions)}
    if not rigid:
        return None
    allp = np.concatenate([ir.positions for ir in rigid.values()])
    if max(np.ptp(allp[:, 0]), np.ptp(allp[:, 2])) <= min_span:
        return None
    labels, n, label_at = buildings(rigid)
    if n < 2:
        return None
    parts = []
    rest = [s for s in irs if s not in rigid and not (irs.get(s) is not None and irs[s].lights)]
    lights_by = {}
    for s, ir in irs.items():
        if ir is None or not ir.lights:
            continue
        if len(ir.positions) and s not in rigid:
            rest.append(s)
            continue
        pts = np.array([l.pos for l in ir.lights], np.float64)
        lk = label_at(pts[:, 0], pts[:, 2]) if label_at else np.zeros(len(pts), int)
        for l, k in zip(ir.lights, lk):
            lights_by.setdefault((s, int(k)), []).append(l)
    for k in range(1, n + 1):
        tri_sel = {s: labels[s] == k for s in rigid if s in labels}
        pts = [rigid[s].positions[np.asarray(rigid[s].indices, np.int64).reshape(-1, 3)[m].ravel()]
               for s, m in tri_sel.items() if m.any()]
        if not pts:
            continue
        p = np.concatenate(pts)
        cx = float((p[:, 0].min() + p[:, 0].max()) / 2)
        cz = float((p[:, 2].min() + p[:, 2].max()) / 2)
        key = f"{stem_key}_b{k:02d}"
        new = []
        for s, m in tri_sel.items():
            if not m.any():
                continue
            ir = _cut(rigid[s], m, cx, cz, f"{s}_b{k:02d}")
            path = obj_dir / f"{ir.name}.obj"
            mesh_ir.write_obj8(ir, path)
            mesh_ir.save(ir, mesh_ir.sidecar_path_for(path))
            new.append(ir.name)
        for (s, lk), ls in lights_by.items():
            if lk != k:
                continue
            ir = dataclasses.replace(irs[s], name=f"{s}_L{k:02d}", positions=np.zeros((0, 3)),
                                     normals=np.zeros((0, 3)), uvs=np.zeros((0, 2)),
                                     indices=np.zeros((0,), np.int64),
                                     lights=[dataclasses.replace(l, pos=(l.pos[0] - cx, l.pos[1], l.pos[2] - cz))
                                             for l in ls])
            path = obj_dir / f"{ir.name}.obj"
            mesh_ir.write_obj8(ir, path)
            mesh_ir.save(ir, mesh_ir.sidecar_path_for(path))
            new.append(ir.name)
        parts.append((key, new, (mx + cx, my, mz + cz)))
    # lights outside every building, kept at the source frame
    for (s, lk), ls in lights_by.items():
        if lk == 0:
            fx, fy, fz = frame_of[s]
            back = (mx - fx, my - fy, mz - fz)
            ir = dataclasses.replace(irs[s], name=f"{s}_Lrest", positions=np.zeros((0, 3)),
                                     normals=np.zeros((0, 3)), uvs=np.zeros((0, 2)),
                                     indices=np.zeros((0,), np.int64),
                                     lights=[dataclasses.replace(l, pos=(l.pos[0] + back[0], l.pos[1] + back[1],
                                                                         l.pos[2] + back[2])) for l in ls])
            path = obj_dir / f"{ir.name}.obj"
            mesh_ir.write_obj8(ir, path)
            mesh_ir.save(ir, mesh_ir.sidecar_path_for(path))
            rest.append(ir.name)
    # what stays whole keeps its own model's frame: one rest part per model
    for j, (m_stems, m_off) in enumerate(members):
        mine = [r for r in rest if frame_of.get(r.rsplit("_Lrest", 1)[0] if r.endswith("_Lrest") else r) == m_off
                and (r in m_stems or r.rsplit("_Lrest", 1)[0] in m_stems)]
        if mine:
            parts.append((f"{stem_key}_brest" + (f"{j}" if j else ""), mine, m_off))
    return parts


def _anchor(p):
    return (round(p["lat"], 6), round(p["lon"], 6), round(p["hdg"], 1), round(p.get("height_offset", 0.0), 2))


def _rigid_box(obj_dir, stems):
    """(x0, x1, z0, z1) of a model's rigid geometry, or None."""
    b = None
    for st in stems:
        ir = _load(obj_dir, st)
        if ir is not None and not ir.draped and len(ir.positions):
            q = (ir.positions[:, 0].min(), ir.positions[:, 0].max(), ir.positions[:, 2].min(), ir.positions[:, 2].max())
            b = q if b is None else (min(b[0], q[0]), max(b[1], q[1]), min(b[2], q[2]), max(b[3], q[3]))
    return b


def _try_split(*args):
    try:
        return split_model(*args), None
    except Exception as e:
        return None, str(e)


def split_placements(obj_dir, converted_stems_map, offsets, placements, resolve, log=print,
                     skip=(), min_span=MIN_SPAN_M, cut=None):
    """Split every placed model wider than min_span; rewrites placements in place. Returns how many models split.
    Models always placed together at the same anchors are split together (see split_model's guests).
    cut: CUT where not given."""
    if not (CUT if cut is None else cut):
        return 0
    anchors = {}
    placed = [st for st in dict.fromkeys(map(resolve, placements)) if st and st in converted_stems_map and st not in skip]
    box = dict(zip(placed, finish_pool.each(_rigid_box, [(obj_dir, converted_stems_map[st]) for st in placed])))
    for p in placements:
        st = resolve(p)
        if not st or st not in converted_stems_map or st in skip:
            continue
        b = box[st]
        if b is None or max(b[1] - b[0], b[3] - b[2]) <= min_span:
            continue                       # only models big enough to split are split, alone or together
        anchors.setdefault(st, set()).add(_anchor(p))
    by_set = {}
    for st, a in anchors.items():
        by_set.setdefault(frozenset(a), []).append(st)
    done, dropped, jobs = {}, set(), []
    for group in by_set.values():
        if len(group) > 1:
            group = sorted(group, key=lambda st: -(box[st][1] - box[st][0]) * (box[st][3] - box[st][2]))
        jobs.append((group[0], group[1:]))
    off = lambda st: offsets.get(st.lower(), (0.0, 0.0, 0.0))
    results = finish_pool.each(_try_split, [(obj_dir, host, converted_stems_map[host], off(host), min_span,
                                             [(converted_stems_map[st], off(st)) for st in guests]) for host, guests in jobs], least=2)
    for (host, guests), (parts, error) in zip(jobs, results):
        done[host] = parts
        if error:
            log(f"Building split of {host} failed ({error}); it stays one object.", "warning")
        elif parts and guests:
            dropped |= set(guests)
            log(f"{host}: split together with {len(guests)} model(s) placed with it "
                f"({', '.join(guests[:3])}{'...' if len(guests) > 3 else ''}).", "info")
    split = {k: v for k, v in done.items() if v}
    if not split:
        return 0
    for st, parts in split.items():
        for key, stems, off in parts:
            converted_stems_map[key] = stems
            offsets[key.lower()] = off
        log(f"{st}: one model over {min_span:g} m split into "
            f"{sum(1 for k, _, _ in parts if not k.endswith('_brest'))} building object(s), each fitted to the ground "
            f"on its own footprint.", "info")
    out = []
    for p in placements:
        st = resolve(p)
        if st in dropped:
            continue
        if st in split:
            for key, _s, _o in split[st]:
                q = dict(p)
                q["_scaled_stem"] = key; q["_split"] = True
                out.append(q)
        else:
            out.append(p)
    placements[:] = out
    return len(split)
