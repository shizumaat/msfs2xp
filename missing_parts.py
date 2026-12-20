"""Parts of a building that its coarser level of detail leaves out (shizumaat fork, owner 2026-12-20).

A big building whose most detailed level is over the triangle budget is converted at a coarser one (bgl_extractor.choose_lod).
That level may lack whole parts: Flightbeam KPDX's main terminal (2.1 M triangles, converted at 420,000) lost its 58 ceiling
lights and its inner walls, so the hall looked dark and bare. add() copies such parts over from the detailed level, as long as they fit
MOST_TRIANGLES together. A part is missing when no part of the coarse level has its name ('roof_inner' is 'roof_inner.001' there)
or fills the same box ('roof_sunshades_high' is 'roof_sunshades_low')."""
import copy
import json
import math
import re
import struct

MOST_TRIANGLES = 750_000
LEAST_RADIUS_M = 50.0          # buildings; a small prop's coarse level is meant to have less on it
SAME_BOX = 0.15                # corners this near, as a share of the part's diagonal
ALIKE = 0.6                    # the levels are cut into the same parts when this share of them pair up
_SIZE = {5120: 1, 5121: 1, 5122: 2, 5123: 2, 5125: 4, 5126: 4}
_WIDE = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}


def _split(glb):
    """(JSON, offset of the binary chunk's data) of a GLB, or (None, 0)"""
    try:
        if glb[:4] != b"glTF":
            return None, 0
        n = struct.unpack_from("<I", glb, 12)[0]
        js = json.JSONDecoder().raw_decode(glb[20:20 + n].decode("utf-8", "replace").lstrip())[0]
        return (js, 28 + n) if glb[24 + n:27 + n] == b"BIN" else (None, 0)
    except (ValueError, struct.error, IndexError):
        return None, 0


def _base(name):
    return re.sub(r"(\.\d{3})+$", "", (name or "").lower())


def triangles(js, node):
    """the node's own triangles: MSFS gives a mesh's primitives one index list and says which stretch of it each one draws"""
    n = 0
    for p in js["meshes"][node["mesh"]].get("primitives", []):
        e = (p.get("extras") or {}).get("ASOBO_primitive") or {}
        i = p.get("indices", p.get("attributes", {}).get("POSITION"))
        n += e["PrimitiveCount"] if "PrimitiveCount" in e else js["accessors"][i]["count"] // 3
    return n


def _parts(js, node_matrix, mat_mul):
    """{node index: (name, low corner, high corner, world matrix, parent or None)} of every node with a mesh"""
    nodes = js.get("nodes", [])
    roots = js["scenes"][js.get("scene", 0)].get("nodes", []) if js.get("scenes") else range(len(nodes))
    out, stack, seen = {}, [(i, None, None) for i in roots], set()
    while stack:
        i, up, parent = stack.pop()
        if i in seen or i >= len(nodes):
            continue
        seen.add(i); nd = nodes[i]
        w = node_matrix(nd); w = mat_mul(up, w) if up else w
        stack += [(c, w, i) for c in nd.get("children", [])]
        if nd.get("mesh") is None:
            continue
        P = []
        for p in js["meshes"][nd["mesh"]].get("primitives", []):
            a = js["accessors"][p["attributes"]["POSITION"]]
            if "min" in a and "max" in a:
                for k in range(8):
                    v = [a["max" if k >> j & 1 else "min"][j] for j in range(3)] + [1]
                    P.append([sum(w[r][c] * v[c] for c in range(4)) for r in range(3)])
        if P:
            out[i] = nd.get("name") or "", [min(q[k] for q in P) for k in range(3)], [max(q[k] for q in P) for k in range(3)], w, parent
    return out


def missing(full, coarse):
    """[node index] of the detailed level's parts (_parts) the coarse level has nothing for; [] when the levels aren't alike"""
    left, alone = dict(coarse), []
    for i, part in full.items():
        j = next((j for j, q in left.items() if _base(q[0]) == _base(part[0])), None)
        if j is None:
            alone.append(i)
        else:
            del left[j]
    near = sorted(((math.dist(full[i][1], q[1]) + math.dist(full[i][2], q[2])) / (math.dist(full[i][1], full[i][2]) or 1e-9), i, j)
                  for i in alone for j, q in left.items())
    for gap, i, j in near:
        if gap <= SAME_BOX and i in alone and j in left:
            alone.remove(i); del left[j]
    return alone if len(full) - len(alone) >= ALIKE * len(full) else []


def _shift_textures(x, by):
    """every texture reference in a material, moved on by `by` ('...Texture': {'index': n}, in MSFS's own extensions too)"""
    if isinstance(x, dict):
        for k, v in x.items():
            if k.lower().endswith("texture") and isinstance(v, dict) and isinstance(v.get("index"), int):
                v["index"] += by
            _shift_textures(v, by)
    elif isinstance(x, list):
        for v in x:
            _shift_textures(v, by)


def add(full_glb, coarse_glb, node_matrix, mat_mul, most=MOST_TRIANGLES):
    """(GLB, [names]): the coarse level with the detailed level's missing parts, smallest first up to `most` triangles"""
    F, at = _split(full_glb); C, c_at = _split(coarse_glb)
    if not F or not C or len(F.get("buffers", [])) != 1 or len(C.get("buffers", [])) != 1:
        return coarse_glb, []
    parts = _parts(F, node_matrix, mat_mul)
    moving = {ch.get("target", {}).get("node") for an in F.get("animations", []) for ch in an.get("channels", [])}

    def plain(i):
        if "skin" in F["nodes"][i]:
            return False
        while i is not None:
            if i in moving:
                return False
            i = next((k for k, nd in enumerate(F["nodes"]) if i in nd.get("children", [])), None)
        return True
    want, room = [], most
    for i in sorted(missing(parts, _parts(C, node_matrix, mat_mul)), key=lambda i: triangles(F, F["nodes"][i])):
        n = triangles(F, F["nodes"][i])
        if n <= room and plain(i):
            want.append(i); room -= n
    if not want:
        return coarse_glb, []
    blob = bytearray(coarse_glb[c_at:c_at + C["buffers"][0]["byteLength"]]); acc_of, mat_of = {}, {}

    def accessor(i):
        if i not in acc_of:
            a = copy.deepcopy(F["accessors"][i]); v = F["bufferViews"][a["bufferView"]]
            size = _SIZE[a["componentType"]] * _WIDE[a["type"]]; step = v.get("byteStride") or size
            o = at + v.get("byteOffset", 0) + a.get("byteOffset", 0); src = memoryview(full_glb)
            blob.extend(b"\0" * (-len(blob) % 4)); start = len(blob)
            if step == size:
                blob.extend(src[o:o + size * a["count"]])
            else:
                out = bytearray(size * a["count"])
                for b in range(size):
                    out[b::size] = src[o + b:o + b + step * (a["count"] - 1) + 1:step]
                blob.extend(out)
            C["bufferViews"].append({"buffer": 0, "byteOffset": start, "byteLength": len(blob) - start})
            a["bufferView"] = len(C["bufferViews"]) - 1; a.pop("byteOffset", None); C["accessors"].append(a)
            acc_of[i] = len(C["accessors"]) - 1
        return acc_of[i]
    tex0, img0, smp0 = (len(C.setdefault(k, [])) for k in ("textures", "images", "samplers"))
    for t in copy.deepcopy(F.get("textures", [])):
        for holder in [t] + list((t.get("extensions") or {}).values()):
            if isinstance(holder.get("source"), int):
                holder["source"] += img0
        if isinstance(t.get("sampler"), int):
            t["sampler"] += smp0
        C["textures"].append(t)
    if any("bufferView" in m for m in F.get("images", [])):
        return coarse_glb, []                                 # pictures inside the file: not how MSFS packages are built
    C["images"] += copy.deepcopy(F.get("images", [])); C["samplers"] += copy.deepcopy(F.get("samplers", []))

    def material(i):
        if i not in mat_of:
            m = copy.deepcopy(F["materials"][i]); _shift_textures(m, tex0); C["materials"].append(m); mat_of[i] = len(C["materials"]) - 1
        return mat_of[i]
    roots = C["scenes"][C.get("scene", 0)].setdefault("nodes", []) if C.get("scenes") else None
    for i in want:
        nd = copy.deepcopy(F["nodes"][i]); mesh = copy.deepcopy(F["meshes"][nd["mesh"]]); nd.pop("children", None)
        for p in mesh["primitives"]:
            p.pop("targets", None); p["attributes"] = {k: accessor(v) for k, v in p["attributes"].items()}
            if "indices" in p: p["indices"] = accessor(p["indices"])
            if "material" in p: p["material"] = material(p["material"])
        C["meshes"].append(mesh); nd["mesh"] = len(C["meshes"]) - 1
        if parts[i][4] is not None:                           # its place in the world, whatever it hung from
            for k in ("translation", "rotation", "scale"):
                nd.pop(k, None)
            nd["matrix"] = [parts[i][3][r][c] for c in range(4) for r in range(4)]
        C["nodes"].append(nd)
        if roots is not None: roots.append(len(C["nodes"]) - 1)
    for k in ("extensionsUsed", "extensionsRequired"):
        got = sorted(set(C.get(k, [])) | set(F.get(k, [])))
        if got: C[k] = got
    blob.extend(b"\0" * (-len(blob) % 4)); C["buffers"][0]["byteLength"] = len(blob)
    body = json.dumps(C).encode(); body += b" " * (-len(body) % 4)
    return (b"glTF" + struct.pack("<II", 2, 28 + len(body) + len(blob)) + struct.pack("<I4s", len(body), b"JSON") + body
            + struct.pack("<I4s", len(blob), b"BIN\0") + bytes(blob)), [parts[i][0] for i in want]
