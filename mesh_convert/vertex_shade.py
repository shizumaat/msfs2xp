"""Colours painted on a model's vertices, baked into textures (shizumaat fork, owner 2026-12-19).

MSFS multiplies a part's texture by its COLOR_0; MK-Studios and Jetbeam shade walls, garages and clutter that way (LIRF 15 % and
LPPT 23 % of all surface). X-Plane's OBJ has no vertex colour. Nearly every face is one shade (a visible gradient inside a face
covers 0.4 % of LIRF's surface and 0.2 % of LPPT's), so split() sorts a primitive's triangles into a few shades and gives each a
copy of the material with the shade in its baseColorFactor, which the converter already bakes into a texture copy.

Ground layers are left alone: ground_bake reads their colours per vertex. Blended materials too (glass, decals)."""
import numpy as np

from .lod_sheet import _add, _prims

# Few steps, the same for every model: each is one more copy of a texture that models share (six steps, coloured ones too, took
# LIRF's textures from 1.9 to 4.8 gigapixels). Copies over SHADED_SIDE pixels are half size.
STEPS, TINTS = np.array([0.2, 0.45, 0.72, 1.0]), np.array([0.25, 0.6, 1.0])
MAX_SHADES, GREY, LEAST_SHARE, LEAST_M2, GROUND_M = 3, 0.3, 0.08, 2.0, 0.5
SHADED_SIDE, TAG = 1024, "_shade"


def _colours(gltf, buffers, read, i):
    """COLOR_0 as 0..1 floats; MSFS stores half floats labelled unsigned short"""
    a = gltf["accessors"][i]
    if a["componentType"] == 5123 and not a.get("normalized"):
        gltf["accessors"].append(dict(a, componentType=5122))
        C = read(gltf, buffers, len(gltf["accessors"]) - 1, force_normalized=True); gltf["accessors"].pop()
        return C
    return read(gltf, buffers, i, force_normalized=True)


def _shades(c):
    """each triangle's colour on the steps: grey unless clearly coloured"""
    m = c.mean(1)[:, None]; on = lambda x, s: s[np.abs(x[:, :, None] - s).argmin(2)]
    return np.where(np.ptp(c, axis=1)[:, None] < GREY, on(m, STEPS), on(c, TINTS))


def split(gltf, buffers, world, read):
    """Give shaded triangles materials of their own, in place. Returns how many materials were added."""
    mats = gltf.get("materials") or []; jobs = {}; seen = set(); pos, col = {}, {}
    for W, p in _prims(gltf, world):
        i, m = p["attributes"].get("COLOR_0"), p.get("material")
        if i is None or m is None or m >= len(mats) or id(p) in seen or mats[m].get("alphaMode") == "BLEND":
            continue
        seen.add(id(p)); a = p["attributes"]["POSITION"]
        if a not in pos:
            pos[a] = read(gltf, buffers, a)
        if i not in col:
            col[i] = np.clip(np.nan_to_num(_colours(gltf, buffers, read, i)[:, :3], nan=1.0), 0, 1)
        e = (p.get("extras") or {}).get("ASOBO_primitive") or {}
        I = read(gltf, buffers, p["indices"]).astype(np.int64).reshape(-1); s = e.get("StartIndex", 0)
        I = I[s:s + e["PrimitiveCount"] * 3] if "PrimitiveCount" in e else I[s:]
        T = I[:len(I) // 3 * 3].reshape(-1, 3); base = e.get("BaseVertexIndex", 0)
        if not len(T) or T.max() + base >= min(len(pos[a]), len(col[i])):
            continue
        V = pos[a][T + base] @ W[:3, :3].T + W[:3, 3]
        if np.ptp(V[:, :, 1]) < GROUND_M:
            continue
        area = np.linalg.norm(np.cross(V[:, 1] - V[:, 0], V[:, 2] - V[:, 0]), axis=1) / 2
        jobs.setdefault(m, []).append((p, T, base, _shades(col[i][T + base].mean(1)), area))
    added = 0
    for m, parts in jobs.items():
        S = np.vstack([s for *_, s, _ in parts]); A = np.concatenate([x[4] for x in parts])
        U, inv = np.unique(S, axis=0, return_inverse=True); inv = inv.reshape(-1); w = np.bincount(inv, weights=A)
        big = [k for k in np.argsort(-w) if w[k] >= max(LEAST_M2, LEAST_SHARE * w.sum())][:MAX_SHADES]
        if not big or (len(big) == 1 and (U[big[0]] == 1).all()):
            continue
        to = np.array([big[int(np.abs(U[big] - u).sum(1).argmin())] for u in U]); lab = to[inv]; mat_of = {}
        for k in big:
            if (U[k] == 1).all():
                mat_of[k] = m; continue
            c = dict(mats[m]); pbr = dict(c.get("pbrMetallicRoughness") or {}); f = list(pbr.get("baseColorFactor") or [1, 1, 1, 1])
            pbr["baseColorFactor"] = [float(f[j] * U[k][j]) for j in range(3)] + [f[3] if len(f) > 3 else 1.0]
            c["pbrMetallicRoughness"] = pbr; c["name"] = f"{c.get('name') or 'material'}{TAG}" + "".join(
                f"{round(x * 100):02d}" for x in (U[k][:1] if np.ptp(U[k]) == 0 else U[k]))
            mats.append(c); mat_of[k] = len(mats) - 1; added += 1
        at = 0
        for p, T, base, s, _ in parts:
            mine = lab[at:at + len(T)]; at += len(T); ks = list(np.unique(mine)); more = []
            for n, k in enumerate(ks):
                tri = T[mine == k]; gltf["accessors"].append(_add(gltf, buffers, tri.reshape(-1, 1).astype("<u4"), "SCALAR"))
                q = p if n == 0 else dict(p, attributes=dict(p["attributes"]))
                new = dict(indices=len(gltf["accessors"]) - 1, material=mat_of[k], extras=dict(p.get("extras") or {}, ASOBO_primitive=dict(
                    StartIndex=0, PrimitiveCount=len(tri), BaseVertexIndex=base)))
                more.append((q, new))
            for q, new in more:
                q.update(new)
            if len(more) > 1:
                for mesh in gltf["meshes"]:
                    if any(x is p for x in mesh.get("primitives", [])):
                        mesh["primitives"] += [q for q, _ in more[1:]]
    return added
