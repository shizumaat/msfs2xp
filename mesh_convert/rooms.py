"""Rooms behind windows that MSFS only paints (shizumaat fork, owner 2026-12-19).

ASOBO_material_parallax_window shows a room behind a flat pane: the shader folds a perspective picture of one (a sheet of 4 x 4)
into a box as the eye moves. X-Plane has no such shader, but the box itself is five walls. add() builds it behind each window cell
with the package's own picture, seen right from straight ahead and with real depth from the side."""
import numpy as np

from .lod_sheet import _add, _prims

EXT, NAME = "ASOBO_material_parallax_window", "parallax_interior_rooms"
BACK = 0.5                         # the far wall's size in these pictures
STEPS = (0.0, 0.15, 0.4, 1.0)      # rings the side walls are cut at: the picture bends inside a longer piece
RECESS_M, MAX_DEPTH_M, LEAST_DEPTH_M, LEAST_SIDE_M, SAME_CELL_M, BACKING_M, MAX_ROOMS, SLIVER_M = 0.05, 4.0, 0.2, 0.6, 0.5, 0.12, 4000, 0.02


def _half(gltf, buffers, read, i):
    """texture coordinates as floats; MSFS labels its half floats short"""
    a = np.asarray(read(gltf, buffers, i))
    return a.astype(float) if gltf["accessors"][i]["componentType"] == 5126 else \
        a.astype(np.int64).astype(np.uint16).view(np.float16).astype(float)


def _clip(poly, axis, at, keep_low):
    """a polygon of (u, v) cut at one line"""
    out = []
    for k in range(len(poly)):
        a, b = poly[k - 1], poly[k]; ia, ib = ((x[axis] <= at) == keep_low or x[axis] == at for x in (a, b))
        if ia != ib:
            t = (at - a[axis]) / (b[axis] - a[axis]); out.append(a + (b - a) * t)
        if ib:
            out.append(b)
    return out


def _metres(T, U):
    """(metres per u, metres per v) of the triangles, medians"""
    e, f = T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]; a, b = U[:, 1] - U[:, 0], U[:, 2] - U[:, 0]
    d = a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]; ok = np.abs(d) > 1e-9
    if not ok.any():
        return None
    e, f, a, b, d = e[ok], f[ok], a[ok], b[ok], d[ok, None]
    return tuple(float(np.median(np.linalg.norm(x / d, axis=1))) for x in (e * b[:, 1:] - f * a[:, 1:], f * a[:, :1] - e * b[:, :1]))


def cells(T, U, size):
    """{(plane, cell, which): [normal, points, corner]} of the glass in each room cell; walls that reuse the same texture
    coordinates on every floor get a room each"""
    out = {}
    n = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]); ln = np.linalg.norm(n, axis=1)
    for P, uv, nn, l in zip(T, U, n, ln):
        if l < 1e-8 or abs(nn[1]) > 0.5 * l:
            continue
        nn = -nn / l                                                               # MSFS lists triangles clockwise from outside
        d = np.array([uv[1] - uv[0], uv[2] - uv[0]])
        if abs(np.linalg.det(d)) < 1e-9:
            continue
        M = np.linalg.solve(d, np.array([P[1] - P[0], P[2] - P[0]]))              # metres along u and v
        lo, hi = np.floor(uv.min(0) / size + 1e-3).astype(int), np.ceil(uv.max(0) / size - 1e-3).astype(int)
        if np.prod(hi - lo) > 400:
            continue
        for i in range(lo[0], hi[0]):
            for j in range(lo[1], hi[1]):
                q = list(uv)
                for ax, c in ((0, i), (1, j)):
                    q = _clip(q, ax, c * size[ax], False) if q else q
                    q = _clip(q, ax, (c + 1) * size[ax], True) if q else q
                if len(q) >= 3:
                    # a wall is one plane, whichever way its glass faces
                    k = (int(round(np.degrees(np.arctan2(nn[2], nn[0])) / 10)) % 36, int(round(float(P[0] @ nn) * 2)), i, j)
                    corner = P[0] + (np.array([i, j]) * size - uv[0]) @ M; n_th = 0
                    while (*k, n_th) in out and np.linalg.norm(out[(*k, n_th)][2] - corner) > SAME_CELL_M:
                        n_th += 1
                    out.setdefault((*k, n_th), [nn, [], corner])[1].extend(P[0] + (x - uv[0]) @ M for x in q)
    return out


def _free(origin, way, A, E1, E2):
    """metres from a point to the first triangle that way"""
    h = np.cross(way, E2); det = (E1 * h).sum(1); ok = np.abs(det) > 1e-9; inv = np.where(ok, 1 / np.where(ok, det, 1), 0)
    s = origin - A; u = (s * h).sum(1) * inv; q = np.cross(s, E1); v = (q * way).sum(1) * inv; t = (E2 * q).sum(1) * inv
    hit = ok & (u >= 0) & (v >= 0) & (u + v <= 1) & (t > RECESS_M * 2)
    return float(t[hit].min()) if hit.any() else 1e9


def _blank(mat):
    """a material with no picture of its own"""
    return not ((mat.get("pbrMetallicRoughness") or {}).get("baseColorTexture") or mat.get("emissiveTexture") or mat.get("extensions", {}).get(EXT))


def backing(T, glass):
    """mask of the triangles that lie flat right behind a pane of glass (n, 3, 3): hidden in MSFS, where such a pane is opaque"""
    out = np.zeros(len(T), bool); C = T.mean(1); m = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0])
    m /= np.maximum(np.linalg.norm(m, axis=1), 1e-9)[:, None]
    for g in glass:
        n = -np.cross(g[1] - g[0], g[2] - g[0]); l = np.linalg.norm(n)
        if l < 1e-8:
            continue
        n /= l; back = (g[0] - C) @ n; near = (back > -0.005) & (back < BACKING_M) & (np.abs(m @ n) > 0.98)
        if near.any():
            e, f = g[1] - g[0], g[2] - g[0]; A = np.stack([e, f, n], 1); w = np.linalg.solve(A, (C[near] - g[0]).T).T
            out[np.where(near)[0][(w[:, 0] > -.01) & (w[:, 1] > -.01) & (w[:, 0] + w[:, 1] < 1.01)]] = True
    return out


def box(points, n, depth, cell, of):
    """(vertices, normals, uvs, triangles) of the room behind the glass at points; cell of an of x of sheet. depth 0: only its
    picture, flat behind the glass"""
    P = np.asarray(points); up = np.array([0, 1.0, 0]); n = np.array([n[0], 0, n[2]]); n /= np.linalg.norm(n); right = np.cross(-n, up)
    s = P @ right; d = float(np.median(P @ n)) - RECESS_M; x0, x1, y0, y1 = s.min(), s.max(), P[:, 1].min(), P[:, 1].max()
    at = lambda fx, fy, t: right * (x0 + fx * (x1 - x0)) + up * (y0 + fy * (y1 - y0)) + n * (d - t * depth)
    def tex(fx, fy, t):
        z = 1 / (1 + t * (1 / BACK - 1)); e = 0.004
        return [(cell[0] + e + (1 - 2 * e) * (0.5 + (fx - 0.5) * z)) / of, (cell[1] + e + (1 - 2 * e) * (0.5 - (fy - 0.5) * z)) / of]
    V, N, U, I = [], [], [], []
    def quad(c, nn):
        b = len(V)
        for q in c:
            V.append(at(*q)); N.append(nn); U.append(tex(*q))
        f = [b, b + 1, b + 2, b, b + 2, b + 3]
        if np.cross(V[b + 1] - V[b], V[b + 2] - V[b]) @ nn > 0:                     # clockwise, as MSFS has them
            f = f[::-1]
        I.extend(f)
    if depth <= 0:
        quad([(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0)], n)
        return V, N, U, I
    quad([(0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1)], n)
    for a, b in zip(STEPS, STEPS[1:]):
        quad([(0, 0, a), (0, 0, b), (0, 1, b), (0, 1, a)], right); quad([(1, 0, a), (1, 0, b), (1, 1, b), (1, 1, a)], -right)
        quad([(0, 0, a), (1, 0, a), (1, 0, b), (0, 0, b)], up); quad([(0, 1, a), (1, 1, a), (1, 1, b), (0, 1, b)], -up)
    return V, N, U, I


def add(gltf, buffers, world, read):
    """Build the rooms in place; returns how many. Materials that got them are marked (their glass is then plain glass)."""
    mats = gltf.get("materials") or []; parts, solid, blank = {}, [], []
    ext = lambda m: ((mats[m].get("extensions") or {}).get(EXT) if m is not None and m < len(mats) else None)
    if not any(ext(m) for m in range(len(mats))):
        return 0
    for W, p in _prims(gltf, world):
        m, a = p.get("material"), p["attributes"]; e = (p.get("extras") or {}).get("ASOBO_primitive") or {}
        I = read(gltf, buffers, p["indices"]).astype(np.int64).reshape(-1); s = e.get("StartIndex", 0)
        I = I[s:s + e["PrimitiveCount"] * 3] if "PrimitiveCount" in e else I[s:]
        I = I[:len(I) // 3 * 3] + e.get("BaseVertexIndex", 0); pos = read(gltf, buffers, a["POSITION"])
        if not len(I) or I.max() >= len(pos):
            continue
        T = (pos[I] @ W[:3, :3].T + W[:3, 3]).reshape(-1, 3, 3); x = ext(m); solid.append(T)
        if m is not None and _blank(mats[m]):
            blank.append((p, T, I[:len(T) * 3]))
        if not x or x.get("corridor") or "index" not in (x.get("behindWindowMapTexture") or {}):
            continue
        size = np.array([abs(x.get("roomSizeXScale", 1.0)) or 1.0, abs(x.get("roomSizeYScale", 1.0)) or 1.0]); best = None
        for k in ("TEXCOORD_0", "TEXCOORD_1"):                                   # the set that gives rooms the height of a storey
            if k in a:
                U = _half(gltf, buffers, read, a[k])[I].reshape(-1, 3, 2); q = _metres(T, U)
                if q and q[1] * size[1] > 0:
                    off = abs(np.log(q[1] * size[1] / 3.5))
                    if best is None or off < best[0] - 0.3:
                        best = (off, U)
        if best and best[0] < np.log(3):
            parts.setdefault(m, []).append((T, best[1], size, x))
    if not parts:
        return 0
    S = np.concatenate(solid); A, E1, E2 = S[:, 0], S[:, 1] - S[:, 0], S[:, 2] - S[:, 0]; total = 0; prims = []
    for m, group in parts.items():
        V, N, U, I = [], [], [], []
        for T, uv, size, x in group:
            of = max(1, int(round(x.get("roomNumberXY", 1))))
            for (az, off, i, j, n_th), (n, pts, _) in cells(T, uv, size).items():
                P = np.array(pts); c = (P.min(0) + P.max(0)) / 2; flat = np.array([n[0], 0, n[2]]); flat /= np.linalg.norm(flat)
                w = np.ptp(P @ np.cross(-flat, [0, 1.0, 0])); h = np.ptp(P[:, 1])
                if min(w, h) < SLIVER_M:
                    continue
                # the glass turns see-through wherever this material is: a cell too small or too shallow for a room keeps the flat
                # picture right behind it, or one looks through the building (owner 2026-12-30, EFHK)
                depth = 0.0
                if min(w, h) >= LEAST_SIDE_M and total < MAX_ROOMS:
                    depth = min(MAX_DEPTH_M, 0.6 * max(w, h), _free(c - flat * RECESS_M, -flat, A, E1, E2) * 0.9)
                    if depth < LEAST_DEPTH_M:
                        depth = 0.0
                r = ((i * 73856093) ^ (j * 19349663) ^ (az * 83492791) ^ off ^ (n_th * 15485863)) & 0x7fffffff
                v, nn, u, f = box(P, flat, depth, (r % of, (r // of) % of), of); b = len(V)
                V += v; N += nn; U += u; I += [b + k for k in f]; total += 1
        if not V:
            continue
        old = mats[m]; x = ext(m); lit = old.get("emissiveTexture")
        new = {"name": NAME + ("" if lit else "_dark"), "pbrMetallicRoughness": {"baseColorTexture": {"index": x["behindWindowMapTexture"]["index"]},
                                                                                 "metallicFactor": 0.0, "roughnessFactor": 1.0},
               "extensions": {"ASOBO_material_shadow_options": {"noCastShadow": True}}}
        if lit:
            new["emissiveTexture"] = {"index": lit["index"]}; new["emissiveFactor"] = old.get("emissiveFactor") or [1.0, 1.0, 1.0]
        mats.append(new); old["extensions"] = dict(old["extensions"], **{EXT: dict(x, rooms=True)}); acc = []
        for arr, kind in ((V, "VEC3"), (N, "VEC3"), (U, "VEC2"), (I, "SCALAR")):
            q = np.array(arr, dtype="<u4" if kind == "SCALAR" else "<f4"); e = _add(gltf, buffers, q.reshape(-1, 1) if kind == "SCALAR" else q, kind)
            e["componentType"] = 5125 if kind == "SCALAR" else 5126; gltf["accessors"].append(e); acc.append(len(gltf["accessors"]) - 1)
        prims.append(dict(attributes=dict(POSITION=acc[0], NORMAL=acc[1], TEXCOORD_0=acc[2]), indices=acc[3], material=len(mats) - 1, mode=4))
    if prims:
        glass = np.concatenate([g[0] for group in parts.values() for g in group])
        for p, T, I in blank:
            hide = backing(T, glass)
            if hide.any() and not hide.all():
                e = _add(gltf, buffers, I.reshape(-1, 3)[~hide].reshape(-1, 1).astype("<u4"), "SCALAR"); gltf["accessors"].append(e)
                p["indices"] = len(gltf["accessors"]) - 1; (p.get("extras") or {}).pop("ASOBO_primitive", None)
            elif hide.all():
                for me in gltf["meshes"]:
                    me["primitives"] = [q for q in me.get("primitives", []) if q is not p]
        gltf["meshes"].append({"name": NAME, "primitives": prims}); gltf["nodes"].append({"name": NAME, "mesh": len(gltf["meshes"]) - 1})
        world[len(gltf["nodes"]) - 1] = np.eye(4)
        for sc in gltf.get("scenes") or []:
            sc.setdefault("nodes", []).append(len(gltf["nodes"]) - 1)
    return total
