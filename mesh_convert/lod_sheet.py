"""Helper sheets some packages lay under a model to make it larger (shizumaat fork).

MK-Studios (LIRF: 796 parts of 1,315 models, LPPT 182; a few at KPHX, KPDX, LSGG) puts one level rectangle 5-60 m underground, as
wide as or wider than the model, so MSFS keeps its detailed level longer. Nothing sees it, but it made every model "30 m wide and
10 m deep": a mast was no mast (its lenses stayed dark), ground decals no longer lay "at the model's own ground", and each
placement was warped to the terrain under the sheet's far corners instead of being shared. strip() takes them out of the parsed
file before anything measures it."""
import numpy as np

BELOW_M, FLAT_M, MIN_SIDE_M, COVER = -3.0, 0.05, 2.0, 0.9


def _prims(gltf, world):
    for i, node in enumerate(gltf.get("nodes") or []):
        if "mesh" not in node or "skin" in node or i not in world:
            continue
        for p in gltf["meshes"][node["mesh"]].get("primitives", []):
            if p.get("mode", 4) == 4 and "indices" in p and "POSITION" in p.get("attributes", {}):
                yield np.asarray(world[i], float), p


def _add(gltf, buffers, arr, kind):
    arr = np.ascontiguousarray(arr); buffers.append(arr.tobytes()); gltf.setdefault("buffers", []).append({"byteLength": arr.nbytes})
    gltf["bufferViews"].append({"buffer": len(buffers) - 1, "byteOffset": 0, "byteLength": arr.nbytes})
    return {"bufferView": len(gltf["bufferViews"]) - 1, "componentType": 5126 if kind == "VEC3" else 5125, "type": kind, "count": len(arr)}


def strip(gltf, buffers, world, read):
    """Remove the sheets in place; returns how many. read: convert.read_accessor."""
    found, rest, pos, uses = [], [], {}, {}
    for W, p in _prims(gltf, world):
        a = p["attributes"]["POSITION"]
        if a not in pos:
            pos[a] = read(gltf, buffers, a)
        e = (p.get("extras") or {}).get("ASOBO_primitive") or {}
        I = read(gltf, buffers, p["indices"]).astype(np.int64).reshape(-1); s = e.get("StartIndex", 0)
        I = I[s:s + e["PrimitiveCount"] * 3] if "PrimitiveCount" in e else I[s:]
        T = I[:len(I) // 3 * 3].reshape(-1, 3); base = e.get("BaseVertexIndex", 0)
        uses[id(p)] = uses.get(id(p), 0) + 1
        if not len(T) or T.max() + base >= len(pos[a]):
            continue
        V = pos[a][T + base] @ W[:3, :3].T + W[:3, 3]                  # triangles, in the model's frame
        low = (V[:, :, 1] < BELOW_M).all(1); take = np.zeros(len(T), bool)
        if low.any():
            # a level triangle as big as a sheet; a sheet's corners are its own: two triangles on them and no other
            k = np.where(low & (np.ptp(V[:, :, 1], axis=1) <= FLAT_M) & (np.ptp(V[:, :, [0, 2]], axis=1).min(1) >= MIN_SIDE_M))[0]
            if not 2 <= len(k) <= 64:                                  # none, or a real floor of many faces
                k = []
            X = V.reshape(-1, 3)
            for i in k:
                if take[i]:
                    continue
                touch = set()
                for c in V[i]:
                    touch |= set((np.where((np.abs(X - c) < 2e-3).all(1))[0] // 3).tolist())
                q = V[sorted(touch)].reshape(-1, 3); w = np.ptp(q, axis=0)
                if len(touch) == 2 and w[1] <= FLAT_M and min(w[0], w[2]) >= MIN_SIDE_M and len(np.unique(np.round(q, 3), axis=0)) == 4:
                    area = np.linalg.norm(np.cross(V[sorted(touch), 1] - V[sorted(touch), 0], V[sorted(touch), 2] - V[sorted(touch), 0]), axis=1).sum() / 2
                    if area > 0.45 * w[0] * w[2]:
                        take[sorted(touch)] = True; found.append((p, a, T, base, take, q))
        if not take.all():
            rest.append(V[~take].reshape(-1, 3)[:, [0, 2]])
    if not found:
        return 0
    if rest:
        R = np.vstack(rest); lo, hi = np.percentile(R, 0.5, axis=0), np.percentile(R, 99.5, axis=0)
    n, done = 0, set()
    for p, a, T, base, take, q in found:
        if rest:                                                       # as wide as the model, or it is something real underground
            c = np.minimum(hi, q[:, [0, 2]].max(0)) - np.maximum(lo, q[:, [0, 2]].min(0))
            if (c < COVER * (hi - lo)).any():
                continue
        if id(p) in done or uses[id(p)] > 1:
            continue
        done.add(id(p)); n += 1
        keep = T[~take]; gone = np.setdiff1d(T[take], keep) + base
        to = pos[a][keep[0, 0] + base] if len(keep) else np.zeros(3)
        pos[a][gone] = to                                              # its corners no longer stretch the model
        gltf["accessors"][a] = _add(gltf, buffers, pos[a].astype("<f4"), "VEC3")
        acc = _add(gltf, buffers, keep.reshape(-1, 1).astype("<u4"), "SCALAR"); gltf["accessors"].append(acc)
        p["indices"] = len(gltf["accessors"]) - 1
        ex = p.setdefault("extras", {}).setdefault("ASOBO_primitive", {})
        ex.update(StartIndex=0, PrimitiveCount=len(keep), BaseVertexIndex=base)
    return n
