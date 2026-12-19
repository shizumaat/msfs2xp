"""Animated figures whose body and skeleton are stored in different units or axes.

Taimodels' HECA people hold the body in the armature's own space (centimetres, lying along -Z) and the skeleton's bind pose in
metres, Y up; MSFS brings the two together through the skin. X-Plane's OBJ8 has no skinning, and the rigid stand-in (the mesh
moved with one animated node) drew the centimetres as metres: people 180 m tall (owner 2026-12-18, "gigantic, terminal size
animated people"). Such a mesh is posed here once, by its weights at the first frame of its clip, and left as plain geometry;
it still travels with its path. Skinned meshes that already agree with their skeleton are not touched."""
import itertools

import numpy as np

FITS, MISFIT = 0.2, 0.5        # mean distance of the joints from their own vertices, as a share of the skeleton's size


def _turns():
    """The 24 right-angle rotations, identity first."""
    out = []
    for p in itertools.permutations(range(3)):
        for s in itertools.product((1, -1), repeat=3):
            m = np.zeros((3, 3)); m[range(3), p] = s
            if np.linalg.det(m) > 0:
                out.append(m)
    return sorted(out, key=lambda m: -np.trace(m))


def body_to_bind(V, J, w, inv_bind):
    """4x4 from the stored vertices to the skeleton's bind space, or None where they already agree (or nothing fits)."""
    joints, centres = [], []
    for k in range(len(inv_bind)):
        wk = np.where(J == k, w, 0.0).sum(1)
        if wk.sum() > 1e-6:
            joints.append(np.linalg.inv(inv_bind[k])[:3, 3]); centres.append((V * wk[:, None]).sum(0) / wk.sum())
    if len(joints) < 4:
        return None                                        # a door or a hinge, not a figure
    joints, centres = np.array(joints), np.array(centres)
    size = np.linalg.norm(np.ptp(joints, axis=0))
    if size < 1e-6:
        return None

    def off(m):
        return np.linalg.norm(centres @ m.T - joints, axis=1).mean() / size
    if off(np.eye(3)) < MISFIT:
        return None
    unit = np.median([np.cbrt(abs(np.linalg.det(m[:3, :3]))) for m in inv_bind])
    best = min((m * s for s in (1.0, 1.0 / max(unit, 1e-9)) for m in _turns()), key=off)
    if off(best) > FITS:
        return None
    out = np.eye(4); out[:3, :3] = best
    return out


def pose_misfit_skins(gltf, buffers, animations, read_accessor, node_matrix, quat_to_matrix, world_transforms, parents):
    """Bakes every such mesh into its node's own space (new POSITION/NORMAL accessors) and unlinks its skin. Returns how many."""
    nodes, done = gltf.get("nodes") or [], 0

    def first_frame(j):
        ch = (animations.get(j) or {}).get("channels") or {}
        m = node_matrix(nodes[j]).copy()
        if "rotation" in ch:
            s = np.asarray(nodes[j].get("scale", [1, 1, 1]), float)
            m[:3, :3] = quat_to_matrix(np.asarray(ch["rotation"][1][0][:4], float))[:3, :3] * s
        if "translation" in ch:
            m[:3, 3] = np.asarray(ch["translation"][1][0][:3], float)
        return m

    def add(values):
        data = np.asarray(values, "<f4").tobytes()
        buffers.append(data); gltf.setdefault("buffers", []).append({"byteLength": len(data)})
        gltf.setdefault("bufferViews", []).append({"buffer": len(buffers) - 1, "byteOffset": 0, "byteLength": len(data)})
        gltf["accessors"].append({"bufferView": len(gltf["bufferViews"]) - 1, "componentType": 5126, "count": len(values),
                                  "type": "VEC3", "min": np.min(values, 0).tolist(), "max": np.max(values, 0).tolist()})
        return len(gltf["accessors"]) - 1

    for i, node in enumerate(nodes):
        if "mesh" not in node or node.get("skin") is None:
            continue
        skin = gltf["skins"][node["skin"]]; joints = skin.get("joints") or []
        if skin.get("inverseBindMatrices") is None or not joints:
            continue
        inv_bind = np.asarray(read_accessor(gltf, buffers, skin["inverseBindMatrices"]), float).reshape(-1, 4, 4).transpose(0, 2, 1)
        mesh = gltf["meshes"][node["mesh"]]; inside = set(joints); posed = {}; prims = []

        def world(j):
            p = parents.get(j)
            up = world(p) if p in inside else world_transforms.get(p, np.eye(4)) if p is not None else np.eye(4)
            return up @ first_frame(j)
        bones = np.stack([world(j) for j in joints]) @ inv_bind[:len(joints)]
        home = np.linalg.inv(world_transforms.get(i, np.eye(4)))
        for prim in mesh.get("primitives", []):
            at = dict(prim["attributes"]); key = (at.get("POSITION"), at.get("NORMAL"))
            if "JOINTS_0" not in at or "WEIGHTS_0" not in at or key[0] is None:
                break
            if key not in posed:
                V = np.asarray(read_accessor(gltf, buffers, key[0]), float)[:, :3]
                J = np.asarray(read_accessor(gltf, buffers, at["JOINTS_0"])).astype(int)
                w = np.asarray(read_accessor(gltf, buffers, at["WEIGHTS_0"]), float)
                w = w / np.maximum(w.sum(1, keepdims=True), 1e-9)
                fit = body_to_bind(V, J, w, inv_bind)
                if fit is None:
                    break
                M = np.einsum("vk,vkij->vij", w, (home @ bones @ fit)[J])
                pos = add(np.einsum("vij,vj->vi", M, np.c_[V, np.ones(len(V))])[:, :3])
                nrm = None
                if key[1] is not None:
                    N = np.einsum("vij,vj->vi", M[:, :3, :3], np.asarray(read_accessor(gltf, buffers, key[1]), float)[:, :3])
                    nrm = add(N / np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-12))
                posed[key] = pos, nrm
            at["POSITION"] = posed[key][0]
            if posed[key][1] is not None:
                at["NORMAL"] = posed[key][1]
            prims.append({**prim, "attributes": at})
        else:
            if prims:
                gltf["meshes"].append({**mesh, "primitives": prims})
                node["mesh"] = len(gltf["meshes"]) - 1; node.pop("skin"); done += 1
    return done
