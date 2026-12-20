"""Working jetways that keep the airport's own look.

An MSFS jetway is a rigged model: its ModelInfo XML names an IK chain from a
fixed point on the rotunda to the middle of the cab (IK_MainHandle, e.g.
Rotation_Base .. Pivot) and limits how each node of the chain may move
(IKConstraint): the rotunda turns (Heading), the tunnel tips (Bank/Pitch),
the telescoping sections slide along their own X axis between min and max,
the cab turns (Heading). A second chain locks the wheels to the ground
(IK_WheelsGroundLock): a leg that extends (X) and a bogie that steers. The
model's rest pose is the parked jetway; every bone runs along its parent's
local +X.

X-Plane 12 drives a jetway from one apt.dat row (1500: rotunda position,
heading, style, tunnel size, parked tunnel heading/length and cab heading)
and lets the scenery replace its art with an object of its own (a 1501 row
under it). That object stands with its origin on the rotunda, the parked
tunnel along -Z, and moves its parts with X-Plane's jetway datarefs:

    jw_base_rotation      the whole jetway about the rotunda (deg, + clockwise)
    jw_tunnel_pitch       the tunnel about its pitch pivot (deg, + tip down)
    jw_tunnel_extension   tunnel length, rotunda to cab (m)
    jw_cabin_rotation     the cab about its pivot (deg, + clockwise)
    jw_bogie_elevation    the wheel leg up/down (m)
    jw_bogie_rotation     the bogie steering (deg)

This module splits the MSFS model into those moving parts by its node tree
(a skinned mesh goes, per triangle, with the bone most of its vertices
follow), turns it into X-Plane's frame (the same 180-degree turn every
converted model gets), puts every material on one texture sheet (X-Plane
draws one object per jetway, with one texture) and writes the object with
nested animations. What a 1500 row needs is returned alongside.

A model whose rig can't be read (no IK_MainHandle chain, no telescoping
section) is left to the ordinary static conversion.
"""

import hashlib
import importlib
import math
import re
import tempfile
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np

import bgl_extractor
import distance_models
import finish_pool
from PIL import Image

import geo_transform

# the module (the package's own `convert` name is the function)
mc = importlib.import_module("mesh_convert.convert")

DATAREF = "sim/graphics/animation/jetways/"
# Tunnel reach of X-Plane's jetway size codes 0-3 (shortest, longest), m.
TUNNEL_SIZES = ((11.0, 23.0), (14.0, 29.0), (17.0, 38.0), (20.0, 47.0))
# Added to a 1500 row's size code: that jetway docks to the aircraft's
# second door.
DOOR_2 = 10
ATLAS_MAX = 4096
_CELL = 512
_PAD_PX = 2
# The flip every converted model gets (convert() is called with yaw 180):
# MSFS forward (+Z) becomes X-Plane north (-Z).
_TURN = np.diag([-1.0, 1.0, -1.0])

_CHAIN_RE = re.compile(r"<IKChain\b([^>]*)>(.*?)</IKChain>", re.IGNORECASE | re.DOTALL)
_CONSTRAINT_RE = re.compile(r"<IKConstraint\b[^>]*>(.*?)</IKConstraint>", re.IGNORECASE | re.DOTALL)
_TAG_TEXT_RE = r"<{0}\b[^>]*>\s*([^<]*?)\s*</{0}>"
_ATTR_RE = re.compile(r'(\w+)\s*=\s*"([^"]*)"')
_AXIS_RE = re.compile(r"<(X|Y|Z|Heading|Pitch|Bank)\b([^>]*)/?>", re.IGNORECASE)


@dataclass
class Constraint:
    axis: str            # "x", "heading", "bank", ...
    lo: float = None
    hi: float = None


def read_ik(xml_text):
    """({chain name: (start, end)}, {node name lower-case: Constraint})
    from a ModelInfo XML."""
    chains = {}
    for m in _CHAIN_RE.finditer(xml_text or ""):
        attrs = {k.lower(): v for k, v in _ATTR_RE.findall(m.group(1))}
        body = m.group(2)
        start = re.search(_TAG_TEXT_RE.format("Start"), body, re.IGNORECASE)
        end = re.search(_TAG_TEXT_RE.format("End"), body, re.IGNORECASE)
        name = attrs.get("name", "")
        if start and end and name:
            chains[name] = (start.group(1), end.group(1))
    constraints = {}
    for m in _CONSTRAINT_RE.finditer(xml_text or ""):
        body = m.group(1)
        node = re.search(_TAG_TEXT_RE.format("Node"), body, re.IGNORECASE)
        if not node:
            continue
        axis = _AXIS_RE.search(body)
        if not axis:
            constraints[node.group(1).lower()] = Constraint("none")
            continue
        attrs = {k.lower(): v for k, v in _ATTR_RE.findall(axis.group(2))}

        def num(k):
            try:
                return float(attrs[k])
            except (KeyError, ValueError):
                return None
        constraints[node.group(1).lower()] = Constraint(axis.group(1).lower(), num("min"), num("max"))
    return chains, constraints


def is_jetway_xml(xml_text):
    chains, _ = read_ik(xml_text)
    return any(name.lower() == "ik_mainhandle" for name in chains)


FULL_M = 50.0       # a jetway's full model is drawn within this
DRAWN_M = 2500      # and its lightest one to here, as X-Plane's own jetways

COLUMN_M = 1.5      # a model with nothing under this height at its rotunda has no column of its own


@dataclass
class Part:
    kind: str            # base, pitch, ext, cab, leg, bogie
    node: int
    parent: int = None   # index into Rig.parts
    # filled in by measuring
    pivot: tuple = (0.0, 0.0, 0.0)
    direction: tuple = (0.0, 0.0, -1.0)
    share: float = 0.0


@dataclass
class Jetway:
    """A converted jetway: the object written and what its 1500 row needs,
    in the converted model's own frame (x east, z south at heading 0)."""
    obj_name: str
    rotunda_xz: tuple        # where the rotunda stands in the model's frame
    tunnel_bearing: float    # parked tunnel direction, deg clockwise from the model's -Z
    parked_length: float
    shortest: float
    longest: float
    size: int
    cab_offset: float        # parked cab heading minus tunnel heading, deg
    style: int
    parts: list = field(default_factory=list)
    column: bool = True      # whether the rotunda's column is part of the model (KDFW's stand in the terminal's corridor pieces)


def _bearing(dx, dz):
    return math.degrees(math.atan2(dx, -dz))


def _node_parents(nodes):
    parent = {}
    for i, n in enumerate(nodes):
        for c in n.get("children", []) or []:
            if isinstance(c, int) and 0 <= c < len(nodes):
                parent[c] = i
    return parent


def _descendants(nodes, i):
    out, stack = [], list(nodes[i].get("children", []) or [])
    while stack and len(out) <= len(nodes):
        n = stack.pop()
        out.append(n)
        stack.extend(nodes[n].get("children", []) or [])
    return out


def _find(names, wanted):
    return names.get((wanted or "").strip().lower())


def rig_parts(gltf, xml_text):
    """The moving parts of a jetway's node tree (base first, each part's
    parent part before it), or None when the rig doesn't read."""
    chains, constraints = read_ik(xml_text)
    nodes = gltf.get("nodes", [])
    names = {}
    for i, n in enumerate(nodes):
        names.setdefault(str(n.get("name", "")).lower(), i)
    main = next((v for k, v in chains.items() if k.lower() == "ik_mainhandle"), None)
    if main is None:
        return None
    start, end = _find(names, main[0]), _find(names, main[1])
    if start is None or end is None:
        return None
    parent = _node_parents(nodes)
    path = [end]
    while path[-1] != start:
        p = parent.get(path[-1])
        if p is None or len(path) > len(nodes):
            return None
        path.append(p)
    path.reverse()

    def axis_of(i):
        c = constraints.get(str(nodes[i].get("name", "")).lower())
        return c.axis if c else None

    exts = [i for i in path[1:] if axis_of(i) == "x"]
    if not exts:
        return None
    pitch = next((i for i in path[1:] if axis_of(i) in ("bank", "pitch", "z")), None)
    cab = next((i for i in [end] + _descendants(nodes, end) if axis_of(i) == "heading"), end)
    chosen = [("base", start)]
    if pitch is not None and pitch not in exts:
        chosen.append(("pitch", pitch))
    chosen += [("ext", i) for i in exts]
    if cab not in exts and cab != start:
        chosen.append(("cab", cab))
    wheels = next((v for k, v in chains.items() if "wheel" in k.lower()), None)
    if wheels is not None:
        w_start, w_end = _find(names, wheels[0]), _find(names, wheels[1])
        if w_start is not None and w_end is not None:
            w_path = [w_end]
            while w_path[-1] != w_start and parent.get(w_path[-1]) is not None and len(w_path) <= len(nodes):
                w_path.append(parent[w_path[-1]])
            leg = next((i for i in reversed(w_path) if axis_of(i) == "x"), None)
            if leg is not None:
                chosen.append(("leg", leg))
            below = [w_end] + _descendants(nodes, w_end)
            bogie = next((i for i in below if "orient" in str(nodes[i].get("name", "")).lower()), None)
            if bogie is not None:
                chosen.append(("bogie", bogie))
    # each part's parent part: its nearest ancestor that is a part
    by_node = {node: k for k, (_, node) in enumerate(chosen)}
    parts = []
    for kind, node in chosen:
        up, owner = parent.get(node), None
        while up is not None:
            if up in by_node and by_node[up] < len(parts):
                owner = by_node[up]
                break
            up = parent.get(up)
        parts.append(Part(kind, node, owner))
    return parts


def _part_of_nodes(gltf, parts):
    """{node: part index} -- every node below a part (and not below a
    deeper part) rides on it."""
    nodes = gltf.get("nodes", [])
    owner = {}
    order = sorted(range(len(parts)), key=lambda k: len(_ancestors(nodes, parts[k].node)))
    for k in order:  # shallow parts first, deeper ones overwrite their subtrees
        owner[parts[k].node] = k
        for d in _descendants(nodes, parts[k].node):
            owner[d] = k
    return owner


def _ancestors(nodes, i):
    parent = _node_parents(nodes)
    out = []
    while i in parent and len(out) <= len(nodes):
        i = parent[i]
        out.append(i)
    return out


def _tunnel_size(shortest, longest):
    best, best_overlap = 0, -1.0
    for code, (lo, hi) in enumerate(TUNNEL_SIZES):
        overlap = max(0.0, min(longest, hi) - max(shortest, lo))
        if overlap > best_overlap:
            best, best_overlap = code, overlap
    return best


def _style(model_name):
    return 1 if "glass" in model_name.lower() else 0


# --- geometry ---------------------------------------------------------------

@dataclass
class _Tri:
    part: int            # -1: static
    material: int
    verts: list          # 3 x (pos3, normal3, uv2)


def _primitive_triangles(gltf, buffers, node_idx, world, joints_world, part_of, prim):
    """Triangles of one primitive in the model's world frame (before the
    180-degree turn): [(part, [(pos, normal, uv) x3])]."""
    attrs = prim.get("attributes", {})
    if "POSITION" not in attrs:
        return []
    pos = mc.read_accessor(gltf, buffers, attrs["POSITION"])[:, :3].astype(np.float64)
    nrm = mc.read_accessor(gltf, buffers, attrs["NORMAL"])[:, :3].astype(np.float64) if "NORMAL" in attrs else None
    mat = (gltf.get("materials") or [{}])[prim["material"]] if prim.get("material") is not None else {}
    tex_coord = ((mat.get("pbrMetallicRoughness") or {}).get("baseColorTexture") or {}).get("texCoord", 0)
    uv_acc = attrs.get(f"TEXCOORD_{tex_coord}", attrs.get("TEXCOORD_0"))
    uv = mc.read_accessor(gltf, buffers, uv_acc, force_normalized=True)[:, :2].astype(np.float64) \
        if uv_acc is not None else np.zeros((len(pos), 2))
    if "indices" in prim:
        idx = mc.read_accessor(gltf, buffers, prim["indices"]).astype(np.int64).reshape(-1)
    else:
        idx = np.arange(len(pos), dtype=np.int64)
    extras = (prim.get("extras") or {}).get("ASOBO_primitive", {})
    start = extras.get("StartIndex", 0)
    count = extras["PrimitiveCount"] * 3 if "PrimitiveCount" in extras else len(idx) - start
    idx = idx[start:start + count] + extras.get("BaseVertexIndex", 0)
    idx = idx[: len(idx) // 3 * 3]
    if not len(idx) or idx.max() >= len(pos) or (uv is not None and idx.max() >= len(uv)):
        return []

    # per vertex: the matrix placing it and the part it rides on
    if joints_world is not None and "JOINTS_0" in attrs and "WEIGHTS_0" in attrs:
        j = mc.read_accessor(gltf, buffers, attrs["JOINTS_0"]).astype(np.int64)
        w = mc.read_accessor(gltf, buffers, attrs["WEIGHTS_0"], force_normalized=True).astype(np.float64)
        dominant = j[np.arange(len(j)), np.argmax(w, axis=1)]
        # fork: linear blend of every weighted joint (a bellows hood spread over several bones was placed by its
        # dominant bone alone and came out torn off the cab)
        mats = []
        for jj, ww in zip(j, w):
            tot = sum(float(x) for x in ww if x > 0)
            m = sum((float(x) / tot) * joints_world[d][0] for d, x in zip(jj, ww) if x > 0 and 0 <= d < len(joints_world)) \
                if tot > 0 else 0
            mats.append(m if isinstance(m, np.ndarray) else world)
        vparts = [joints_world[d][1] if 0 <= d < len(joints_world) else part_of.get(node_idx, -1)
                  for d in dominant]
    else:
        mats = None
        vparts = None
    node_part = part_of.get(node_idx, -1)

    def place(i):
        m = mats[i] if mats is not None else world
        p = (m @ np.append(pos[i], 1.0))[:3]
        n = (m[:3, :3] @ nrm[i]) if nrm is not None else np.array([0.0, 1.0, 0.0])
        ln = np.linalg.norm(n)
        return p, (n / ln if ln > 1e-12 else np.array([0.0, 1.0, 0.0])), uv[i]

    out = []
    for t in range(0, len(idx), 3):
        a, b, c = idx[t], idx[t + 1], idx[t + 2]
        if vparts is not None:
            votes = [vparts[a], vparts[b], vparts[c]]
            part = max(set(votes), key=votes.count)
        else:
            part = node_part
        out.append((part, [place(a), place(b), place(c)]))
    return out


def _joints_world(gltf, buffers, node, world_of, part_of):
    """Per skin joint: (matrix placing a bind-pose vertex at rest, part)."""
    skins = gltf.get("skins", [])
    s = node.get("skin")
    if s is None or not (0 <= s < len(skins)):
        return None
    skin = skins[s]
    joints = skin.get("joints", [])
    ibm = None
    if skin.get("inverseBindMatrices") is not None:
        flat = mc.read_accessor(gltf, buffers, skin["inverseBindMatrices"]).reshape(-1, 16)
        ibm = [m.reshape(4, 4).T for m in flat]
    # fork: Asobo's skinned (BLEND4) vertices are stored in the skeleton root's space; world(joint) @ inverseBind put the
    # KPHX bellows hood 4 m past the cab and the wheel leg off its bogie. At rest every joint sits in its bind pose, so the
    # skeleton root's world places the whole mesh; each triangle still rides on its dominant joint's part.
    # fork: the space is the skeleton root's PARENT, not the root itself. They differ by the root's own rest transform:
    # FSimStudios CYYC's hood root Bone01 sits 1.27 m up its Pivot (hood drawn 1.27 m above the cab) and its wheel root
    # Bone03 2.29 m along the leg (wheels 2.29 m underground). In the parent's space the CYYC wheels touch y = 0 and the
    # hood spans the cab; KDFW/HECA/KPHX roots sit within a few cm of their parent, so they are unchanged.
    root = skin.get("skeleton", joints[0] if joints else None)
    parent = _node_parents(gltf.get("nodes", [])).get(root)
    rw = world_of.get(parent, np.eye(4)) if parent is not None else np.eye(4)
    return [(rw, part_of.get(jn, -1)) for jn in joints]


# --- the object ---------------------------------------------------------------

def build(model_path, xml_text, objects_dir, textures_dir, external_textures, obj_name, glass_opacity=None, variants=None, lighter=True):
    """Writes objects_dir/<obj_name>.obj (+ its texture sheets) for the
    jetway model at model_path, or returns None when its rig doesn't
    read.

    variants: {object name: {texture stem: file}} -- the same jetway with some textures of its own (KDFW: 227 gates, each with its
    number on the cab, 16 models). One object per name is written, all on one sheet holding every gate's sign; returns
    {object name: Jetway} then.

    lighter: draw the package's own coarser level of the jetway beyond a distance (distance_models.plan), moving like the near one."""
    model_path = Path(model_path)
    try:
        gltf, bin_chunk = mc.parse_model_file(model_path)
        buffers = mc.load_buffers(gltf, bin_chunk, model_path)
    except Exception:
        return None
    parts = rig_parts(gltf, xml_text)
    if not parts:
        return None
    nodes = gltf.get("nodes", [])
    animations = mc.read_gltf_animations(gltf, buffers)
    world_of = mc.collect_world_transforms(gltf, animations)
    part_of = _part_of_nodes(gltf, parts)

    def wpos(i):
        return _TURN @ (world_of.get(i, np.eye(4)) @ np.array([0.0, 0.0, 0.0, 1.0]))[:3]

    def wdir(i, local):
        m = world_of.get(i, np.eye(4))[:3, :3]
        v = _TURN @ (m @ np.asarray(local, dtype=np.float64))
        n = np.linalg.norm(v)
        return v / n if n > 1e-12 else v

    parent = _node_parents(nodes)
    base = parts[0]
    rotunda = wpos(base.node)
    exts = [p for p in parts if p.kind == "ext"]
    # bones run along their parent's +X: the parked tunnel's direction
    tunnel = wdir(parent.get(exts[0].node, base.node), (1.0, 0.0, 0.0))
    horiz = math.hypot(tunnel[0], tunnel[2])
    if horiz < 1e-6:
        return None
    bearing = _bearing(tunnel[0], tunnel[2])
    elevation = math.degrees(math.atan2(tunnel[1], horiz))

    # into the jetway object's frame: origin on the rotunda (at the
    # model's ground), parked tunnel along -Z
    h = math.radians(-bearing)
    rot = np.array([[math.cos(h), 0.0, -math.sin(h)], [0.0, 1.0, 0.0], [math.sin(h), 0.0, math.cos(h)]])
    origin = np.array([rotunda[0], 0.0, rotunda[2]])

    def to_obj(p):
        return rot @ (_TURN @ p - origin)

    def to_obj_dir(d):
        return rot @ (_TURN @ d)

    cab = next((p for p in parts if p.kind == "cab"), None)
    cab_node = cab.node if cab else exts[-1].node
    cab_pos = rot @ (wpos(cab_node) - origin)
    parked = math.hypot(cab_pos[0], cab_pos[2])
    constraints = read_ik(xml_text)[1]
    ranges = []
    for p in exts:
        c = constraints.get(str(nodes[p.node].get("name", "")).lower())
        rest = float((nodes[p.node].get("translation") or [0.0])[0])
        lo = c.lo if c and c.lo is not None else rest
        hi = c.hi if c and c.hi is not None else rest
        ranges.append((min(lo, rest), max(hi, rest), rest))
    span = sum(hi - lo for lo, hi, _ in ranges)
    shortest = parked - sum(rest - lo for lo, _, rest in ranges)
    longest = parked + sum(hi - rest for _, hi, rest in ranges)
    if span <= 1e-6:
        return None
    size = _tunnel_size(shortest, longest)

    cab_offset = 0.0
    if cab is not None:
        cab_dir = wdir(cab.node, (1.0, 0.0, 0.0))
        if math.hypot(cab_dir[0], cab_dir[2]) > 1e-6:
            cab_offset = ((_bearing(cab_dir[0], cab_dir[2]) - bearing + 180.0) % 360.0) - 180.0

    for p, (lo, hi, _rest) in zip(exts, ranges):
        p.share = (hi - lo) / span
    for p in parts:
        p.pivot = tuple(float(v) for v in rot @ (wpos(p.node) - origin))
        if p.kind == "ext":
            p.direction = tuple(float(v) for v in rot @ wdir(parent.get(p.node, base.node), (1.0, 0.0, 0.0)))

    # geometry
    materials = gltf.get("materials") or []
    tris = _geometry(gltf, buffers, world_of, part_of, to_obj, to_obj_dir)
    if not tris:
        return None
    far = _lighter_levels(model_path, xml_text, gltf, parts, tris, to_obj, to_obj_dir) if lighter else []

    used = sorted({t.material for t in tris})
    atlas, lit, cells, blend = _atlas(gltf, buffers, model_path, used, materials, textures_dir,
                                      external_textures, obj_name, glass_opacity, variants)
    tex_names = (f"{obj_name}_atlas.png", f"{obj_name}_atlas_lit.png" if lit is not None else None)
    atlas.save(Path(textures_dir) / tex_names[0], compress_level=3)
    if lit is not None:
        lit.save(Path(textures_dir) / tex_names[1], compress_level=3)

    names = list(variants) if variants else [obj_name]
    _write_obj([Path(objects_dir) / f"{name}.obj" for name in names], tris, parts, cells if variants else [cells], blend, materials,
               tex_names, parked, TUNNEL_SIZES[size], -elevation, cab_offset, far)
    for name in names:
        write_fac(objects_dir, name, _style(model_path.stem), tex_names)
    made = Jetway(obj_name=obj_name, rotunda_xz=(float(rotunda[0]), float(rotunda[2])),
                  tunnel_bearing=bearing, parked_length=parked, shortest=shortest, longest=longest,
                  size=size, cab_offset=cab_offset, style=_style(model_path.stem), parts=parts,
                  column=any(v[0][1] < COLUMN_M and math.hypot(v[0][0], v[0][2]) < 1.5 for t in tris for v in t.verts))
    return {name: replace(made, obj_name=name) for name in names} if variants else made


def _geometry(gltf, buffers, world_of, part_of, to_obj, to_obj_dir, material=lambda m: m):
    tris = []
    for ni, node in enumerate(gltf.get("nodes", [])):
        if node.get("mesh") is None or ni not in world_of:
            continue
        mesh = (gltf.get("meshes") or [])[node["mesh"]]
        joints = _joints_world(gltf, buffers, node, world_of, part_of)
        for prim in mesh.get("primitives", []):
            if prim.get("mode", 4) != 4 or mc._primitive_material_is_excluded(gltf, prim):
                continue
            mat_idx = prim.get("material", -1)
            for part, verts in _primitive_triangles(gltf, buffers, ni, world_of[ni], joints, part_of, prim):
                tris.append(_Tri(part, material(mat_idx if mat_idx is not None else -1),
                                 [(to_obj(v[0]), to_obj_dir(v[1]), v[2]) for v in verts]))
    return tris


def _lighter_levels(near_path, xml_text, near, near_parts, near_tris, to_obj, to_obj_dir):
    """[(triangles, metres)]: the package's coarser levels and the distance each takes over from, nearest first. Only levels with
    the near one's moving parts and materials: they are drawn by the same animations from the same sheet. A level with a
    quarter of the triangles starts twice as far off, where its triangles look as small as the near one's do at FULL_M."""
    files = [near_path.parent / f for f in re.findall(r'<LOD\b[^>]*ModelFile\s*=\s*"([^"]+)"', xml_text, re.IGNORECASE)]
    at = next((k for k, f in enumerate(files) if f.name.lower() == near_path.name.lower()), None)
    if at is None or len(files) < at + 2:
        return []
    def looks(gltf):
        return [(str(m.get("name", "")).lower(), _texture_stem(gltf, m, "base"), _texture_stem(gltf, m, "emissive"))
                for m in gltf.get("materials") or []]
    number = {}
    for k, look in enumerate(looks(near)):
        number.setdefault(look, k)
    shape = lambda parts: [(p.kind, p.parent) for p in parts]
    used = {t.material for t in near_tris}
    out, last = [], len(near_tris)
    for k in range(at + 1, len(files)):
        try:
            gltf, bin_chunk = mc.parse_model_file(files[k])
            buffers = mc.load_buffers(gltf, bin_chunk, files[k])
            parts = rig_parts(gltf, xml_text)
            if not parts or shape(parts) != shape(near_parts):
                continue
            number_of = {i: number.get(look) for i, look in enumerate(looks(gltf))}
            tris = _geometry(gltf, buffers, mc.collect_world_transforms(gltf, mc.read_gltf_animations(gltf, buffers)),
                             _part_of_nodes(gltf, parts), to_obj, to_obj_dir, lambda m: number_of.get(m))
        except Exception:
            continue
        if not all(t.material in used for t in tris) or last < distance_models.LEAST_TRIS \
                or not distance_models.LEAST_SHARE * len(near_tris) <= len(tris) <= distance_models.LEAST_GAIN * last:
            continue
        out.append((tris, round(FULL_M * math.sqrt(len(near_tris) / len(tris))))); last = len(tris)
    return out


def _try_builds(jobs):
    out = []
    for args in jobs:
        try:
            out.append((build(*args), None))
        except Exception as e:
            out.append((None, str(e)))
    return out


def build_all(jobs):
    """[(build(*job), None), or (None, what went wrong)], side by side. Names that differ only in case (KDFW's sim.cfg says both
    Type1_Short and Type1_short) are the same files on a Mac or Windows disk: those go one after the other, the last one stays."""
    jobs = list(jobs); same = {}
    for k, job in enumerate(jobs):
        same.setdefault(job[5].lower(), []).append(k)
    out = [None] * len(jobs)
    for ks, got in zip(same.values(), finish_pool.each(_try_builds, [([jobs[k] for k in ks],) for ks in same.values()], least=2)):
        for k, g in zip(ks, got):
            out[k] = g
    return out


def _material_image(gltf, buffers, model_path, mat, textures_dir, external_textures, key):
    tex = mc.find_base_color_texture(mat) if key == "base" else mc.find_emissive_texture(mat)
    if not tex or "index" not in tex:
        return None
    img_idx, _ = mc.texture_image_index(gltf, tex["index"])
    if img_idx is None:
        return None
    try:
        name = mc.extract_image(gltf, buffers, img_idx, model_path, Path(textures_dir), external_textures, {},
                                (255, 255, 255, 255), allow_dds_passthrough=False)
        if not name:
            return None
        return Image.open(Path(textures_dir) / name).convert("RGBA")
    except Exception:
        return None


def _texture_stem(gltf, mat, key):
    """The name a material's base color / emissive texture is looked up by, or None"""
    tex = mc.find_base_color_texture(mat) if key == "base" else mc.find_emissive_texture(mat)
    if not tex or "index" not in tex:
        return None
    img_idx, _ = mc.texture_image_index(gltf, tex["index"])
    images = gltf.get("images") or []
    if img_idx is None or img_idx >= len(images):
        return None
    name = images[img_idx].get("uri") or images[img_idx].get("name")
    return mc.clean_texture_stem(name).lower() if name else None


def _open_file(path):
    """A texture file of the package as RGBA, or None. Decoded on its own: 227 gates' signs share one file name."""
    with tempfile.TemporaryDirectory() as td:
        out = Path(td) / "t.png"
        try:
            if path is None or not mc.save_as_png(Path(path).read_bytes(), out, (255, 255, 255, 255)):
                return None
            return Image.open(out).convert("RGBA")
        except Exception:
            return None


def _atlas(gltf, buffers, model_path, used, materials, textures_dir, external_textures, obj_name, glass_opacity, variants=None):
    """One sheet for every material: (base RGBA, lit RGB or None,
    {material: (col, row, columns, rows, cell px)}, {material: "blend"|"mask"|"opaque"}); with variants, a list of those
    cells, one per variant. The materials whose textures the variants bring themselves get one cell per different picture,
    small ones (a 256 px sign) four to a cell."""
    todo = []                                                # (material, {"base"/"emissive": file} or None, part of a cell)
    of = {}                                                  # (material, variant number) -> its place in todo
    for m in used:
        mat = materials[m] if 0 <= m < len(materials) else {}
        stems = {key: _texture_stem(gltf, mat, key) for key in ("base", "emissive")}
        own = [{key: files[s] for key, s in stems.items() if s in files} for files in (variants or {}).values()]
        if not any(own):
            todo.append((m, None, 1)); continue
        seen = {}
        for v, files in enumerate(own):
            k = tuple(sorted((key, hashlib.md5(Path(f).read_bytes()).hexdigest()) for key, f in files.items()))    # by its content
            if k not in seen:
                seen[k] = len(todo)
                img = _open_file(files.get("base") or files.get("emissive"))
                todo.append((m, files, 2 if img is not None and max(img.size) <= _CELL // 2 else 1))
            of[m, v] = seen[k]
    whole = [k for k, t in enumerate(todo) if t[2] == 1]; small = [k for k, t in enumerate(todo) if t[2] == 2]
    count = len(whole) + (len(small) + 3) // 4
    if variants:
        n = rows = 1
        while n * rows < count:                              # sides that are powers of two
            n, rows = (n, rows * 2) if rows == n else (n * 2, rows)
    else:
        n = rows = max(1, math.ceil(math.sqrt(count)))
    cell = min(_CELL, ATLAS_MAX // max(n, rows))
    place = {k: (i % n, i // n, n, rows, cell) for i, k in enumerate(whole)}
    for i, k in enumerate(small):
        c = len(whole) + i // 4
        place[k] = (c % n * 2 + i % 2, c // n * 2 + i % 4 // 2, n * 2, rows * 2, cell // 2)
    base = Image.new("RGBA", (n * cell, rows * cell), (128, 128, 128, 255))
    lit = Image.new("RGB", (n * cell, rows * cell), (0, 0, 0))
    any_lit = False
    cells, blend = {}, {}
    opacity = mc.DEFAULT_GLASS_OPACITY if glass_opacity is None else glass_opacity
    for k, (m, files, _) in enumerate(todo):
        col, row, _, _, cell = place[k]
        cells.setdefault(m, place[k])
        mat = materials[m] if 0 <= m < len(materials) else {}
        pbr = mat.get("pbrMetallicRoughness") or {}
        factor = pbr.get("baseColorFactor", [1.0, 1.0, 1.0, 1.0])
        img = _open_file(files.get("base")) if files and "base" in files else \
            _material_image(gltf, buffers, model_path, mat, textures_dir, external_textures, "base")
        painted = img is not None
        if img is None:
            rgba = mc.untextured_swatch_color(tuple(int(max(0, min(1, c)) * 255) for c in (factor + [1.0])[:4]),
                                              float(pbr.get("metallicFactor", 0.0) or 0.0))
            img = Image.new("RGBA", (cell, cell), rgba)
        else:
            img = img.resize((cell, cell), Image.BILINEAR)
            arr = np.asarray(img).astype(np.float32)
            arr *= np.array([max(0.0, min(1.0, c)) for c in (factor + [1.0])[:4]], dtype=np.float32)
            img = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), "RGBA")
        mode = mat.get("alphaMode", "OPAQUE")
        name = str(mat.get("name", "")).lower()
        if mode == "BLEND" and any(w in name for w in ("glass", "window", "vitre", "windshield")):
            arr = np.asarray(img).copy()
            arr[..., 3] = (arr[..., 3].astype(np.float32) * mc.glass_alpha_255(opacity) / 255.0).astype(np.uint8)
            img = Image.fromarray(arr, "RGBA")
        if mode == "OPAQUE":
            img.putalpha(255)
        blend[m] = {"BLEND": "blend", "MASK": "mask"}.get(mode, "opaque")
        base.paste(img, (col * cell, row * cell))

        emissive = mat.get("emissiveFactor") or [0.0, 0.0, 0.0]
        e_img = _open_file(files.get("emissive")) if files and "emissive" in files else \
            _material_image(gltf, buffers, model_path, mat, textures_dir, external_textures, "emissive")
        e_factor = [max(0.0, min(1.0, c)) for c in (emissive + [0, 0, 0])[:3]]
        if e_img is not None:
            arr = np.asarray(e_img.resize((cell, cell), Image.BILINEAR).convert("RGB")).astype(np.float32)
            if max(e_factor) > 0:
                arr *= np.array(e_factor, dtype=np.float32)
            lit.paste(Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), "RGB"), (col * cell, row * cell))
            any_lit = True
        elif max(e_factor) > 0.05:
            # no glow texture: the base color itself glows (as in mesh_convert), so a lit logo stays readable
            glow = np.array(e_factor, dtype=np.float32) * (np.asarray(img.convert("RGB")) if painted else 255.0)
            lit.paste(Image.fromarray(np.broadcast_to(glow, (cell, cell, 3)).astype(np.uint8), "RGB"), (col * cell, row * cell))
            any_lit = True
    if variants:
        cells = [{m: place[of[m, v]] if (m, v) in of else cells[m] for m in used} for v in range(len(variants))]
    return base, (lit if any_lit else None), cells, blend


def _atlas_uvs(uvs, cell_info):
    """A triangle's three UVs, shifted into one tile and onto its cell
    (OBJ convention, v up). A triangle spanning several repeats of a
    tiling texture is clamped to one."""
    col, row, n, rows, cell_px = cell_info
    u = np.array([p[0] for p in uvs], dtype=np.float64)
    v = np.array([p[1] for p in uvs], dtype=np.float64)
    u -= math.floor(u.min()) if np.isfinite(u).all() else 0.0
    v -= math.floor(v.min()) if np.isfinite(v).all() else 0.0
    u, v = np.clip(u, 0.0, 1.0), np.clip(v, 0.0, 1.0)
    inset = _PAD_PX / cell_px if cell_px > 4 * _PAD_PX else 0.0
    u = (col + inset + u * (1.0 - 2 * inset)) / n
    y = (row + inset + v * (1.0 - 2 * inset)) / rows  # from the top of the sheet
    return list(zip(u, 1.0 - y))


def _fmt(x):
    return f"{x:.5f}"


def write_fac(objects_dir, obj_name, style, tex_names=None):
    """objects_dir/<obj_name>.fac: the jetway facade WED needs to show a 1501 jetway and export it again. X-Plane draws the
    jetway from apt.dat (1500 + 1501 objects/<obj_name>.obj) and never loads this file. WED (WED_JWFacades) finds a pack's
    jetway facade by the object its #tunnel tags name, relative to the facade's folder; it picks the tunnel wall by size code
    (WED_FacadePlacement::ImportJetway takes tunnels[size]) and writes back the #cabin style and the tunnel's size and object.
    So: one tunnel wall per size code 0-3, in order, all naming this jetway's object, then the cabin wall."""
    tex = f"TEXTURE ../textures/{tex_names[0]}\n" if tex_names and tex_names[0] else ""
    walls = []
    for code, (lo, hi) in enumerate(TUNNEL_SIZES):
        walls.append(f"WALL 0 10000 0 0 Tunnel_{lo:g}-{hi:g}m\nSPELLING 0\n#tunnel {obj_name}.obj {code}\n")
    walls.append(f"WALL 0 10000 0 0 Cabin\nSPELLING 0\n#cabin {style}\n")
    text = ("A\n1000\nFACADE\n\n"
            f"# msfs2xp: the WED facade of jetway {obj_name}.obj (X-Plane draws it from apt.dat, not from here)\n"
            "RING 0\nGRADED\nSHADER_WALL\n" + tex + "\n"
            "FLOOR jetway\nSEGMENT 0\nMESH 0 5000.000000 1 4 6\n"
            "VERTEX 0.000000 1.000000 -0.000000\t1.000000 0.000000 -0.000000\t0.000000 1.000000\n"
            "VERTEX 0.000000 -1.000000 -0.000000\t1.000000 0.000000 -0.000000\t0.000000 0.000000\n"
            "VERTEX 0.000000 -1.000000 -1.000000\t1.000000 0.000000 -0.000000\t1.000000 0.000000\n"
            "VERTEX -0.000000 1.000000 -1.000000\t1.000000 0.000000 -0.000000\t1.000000 1.000000\n"
            "IDX 3 2 1 3 1 0\n\n" + "".join(walls))
    path = Path(objects_dir) / f"{obj_name}.fac"
    path.write_text(text)
    return path


def _write_obj(paths, tris, parts, cells, blend, materials, tex_names, parked, size_range, pitch_rest, cab_offset, far=()):
    """One object per path, cells holding each one's places on the sheet: they differ only in those. Triangles share the
    vertices they have in common."""
    vt, idx = [], []
    at, first = {}, {}        # (material, vertex line) -> its number; number -> (triangle, corner), for the materials that differ
    differ = {m for m in cells[0] if any(c[m] != cells[0][m] for c in cells)}
    # (part, (see-through, two-sided), level: 0 near, then far's) -> [vertex indices]. One sheet holds every material, so what
    # moves together and is drawn the same way is one draw call (KDFW: 31 per jetway by material, which is what made them slow)
    groups = {}
    def state(m):
        return blend.get(m, "opaque") == "blend", bool((materials[m] if 0 <= m < len(materials) else {}).get("doubleSided"))
    states = {m: state(m) for m in cells[0]}
    leveled = [(t, 0) for t in tris] + [(t, k) for k, (more, _) in enumerate(far, 1) for t in more]
    for key in sorted({(t.part, states[t.material], level) for t, level in leveled}):
        groups[key] = []
    for t, level in leveled:
        for k, line in enumerate(_vt_lines(t, cells[0][t.material])):
            number = at.setdefault((t.material, line), len(vt))
            if number == len(vt):
                vt.append(line)
                if t.material in differ:
                    first[number] = (t, k)
            groups[(t.part, states[t.material], level)].append(number)

    # one index list, group after group in the order they are drawn
    ranges = {}
    children = {k: [] for k in range(len(parts))}
    roots = []
    for k, p in enumerate(parts):
        (children[p.parent] if p.parent is not None else roots).append(k)
    order = [key for key in groups if key[0] == -1]

    def walk(k):
        order.extend(key for key in groups if key[0] == k)
        for c in children[k]:
            walk(c)
    for r in roots:
        walk(r)
    for key in order:
        ranges[key] = (len(idx), len(groups[key]))
        idx.extend(groups[key])

    lo, hi = size_range
    lines = ["I\n", "800\n", "OBJ\n", "\n", f"TEXTURE ../textures/{tex_names[0]}\n"]
    if tex_names[1]:
        lines.append(f"TEXTURE_LIT ../textures/{tex_names[1]}\n")
    lines.append(f"POINT_COUNTS {len(vt)} 0 0 {len(idx)}\n\n")
    vt_from = len(lines)
    lines += vt
    full = len(idx) // 10 * 10
    for i in range(0, full, 10):
        lines.append("IDX10 " + " ".join(map(str, idx[i:i + 10])) + "\n")
    lines += [f"IDX {x}\n" for x in idx[full:]]
    lines.append("\n")

    def draw(key):
        start, count = ranges[key]
        see_through, two_sided = key[1]
        lines.append("ATTR_blend\n" if see_through else "ATTR_no_blend 0.5\n")
        lines.append("ATTR_no_cull\n" if two_sided else "ATTR_cull\n")
        lines.append(f"TRIS {start} {count}\n")

    def trans(p, sign=1.0):
        x, y, z = (sign * c for c in p)
        lines.append(f"ANIM_trans {_fmt(x)} {_fmt(y)} {_fmt(z)} {_fmt(x)} {_fmt(y)} {_fmt(z)} 0 0 no_ref\n")

    def rotate(axis, dref, keys):
        lines.append(f"ANIM_rotate_begin {axis} {DATAREF}{dref}\n")
        for value, angle in keys:
            lines.append(f"ANIM_rotate_key {value:.4f} {angle:.4f}\n")
        lines.append("ANIM_rotate_end\n")

    def emit(k):
        p = parts[k]
        lines.append("ANIM_begin\n")
        if p.kind == "base":
            rotate("0 1 0", "jw_base_rotation", [(-180.0, 180.0), (180.0, -180.0)])
        elif p.kind == "pitch":
            trans(p.pivot)
            rotate("1 0 0", "jw_tunnel_pitch", [(pitch_rest - 30.0, 30.0), (pitch_rest + 30.0, -30.0)])
            trans(p.pivot, -1.0)
        elif p.kind == "ext":
            d = np.asarray(p.direction)
            a, b = d * p.share * (lo - parked), d * p.share * (hi - parked)
            lines.append(f"ANIM_trans_begin {DATAREF}jw_tunnel_extension\n")
            lines.append(f"ANIM_trans_key {lo:.4f} {_fmt(a[0])} {_fmt(a[1])} {_fmt(a[2])}\n")
            lines.append(f"ANIM_trans_key {hi:.4f} {_fmt(b[0])} {_fmt(b[1])} {_fmt(b[2])}\n")
            lines.append("ANIM_trans_end\n")
        elif p.kind == "cab":
            trans(p.pivot)
            rotate("0 1 0", "jw_cabin_rotation", [(cab_offset - 120.0, 120.0), (cab_offset + 120.0, -120.0)])
            trans(p.pivot, -1.0)
        elif p.kind == "leg":
            lines.append(f"ANIM_trans_begin {DATAREF}jw_bogie_elevation\n")
            lines.append("ANIM_trans_key -5.0000 0.00000 -5.00000 0.00000\n")
            lines.append("ANIM_trans_key 5.0000 0.00000 5.00000 0.00000\n")
            lines.append("ANIM_trans_end\n")
        elif p.kind == "bogie":
            trans(p.pivot)
            rotate("0 1 0", "jw_bogie_rotation", [(-180.0, 180.0), (180.0, -180.0)])
            trans(p.pivot, -1.0)
        for key in [key for key in order if key[0] == k and key[2] == level]:
            draw(key)
        for c in children[k]:
            emit(c)
        lines.append("ANIM_end\n")

    starts = [0] + [m for _, m in far] + [DRAWN_M]
    for level in range(len(far) + 1):
        if far:
            lines.append(f"ATTR_LOD {starts[level]} {starts[level + 1]}\n")
        for key in [key for key in order if key[0] == -1 and key[2] == level]:
            draw(key)
        for r in roots:
            emit(r)
    for path, own in zip(paths, cells):
        for number, (t, k) in first.items():
            lines[vt_from + number] = _vt_lines(t, own[t.material])[k]
        Path(path).write_text("".join(lines), encoding="utf-8")


def _vt_lines(t, cell):
    return [f"VT {p[0]:.4f} {p[1]:.4f} {p[2]:.4f} {n[0]:.3f} {n[1]:.3f} {n[2]:.3f} {u:.6f} {v:.6f}\n"      # 0.1 mm
            for (p, n, _), (u, v) in zip(t.verts, _atlas_uvs([v[2] for v in t.verts], cell))]


# --- apt.dat ---------------------------------------------------------------

def placed(jetway, lat, lon, heading):
    """(rotunda lat, lon, parked tunnel heading) of a converted jetway
    placed like any converted model at (lat, lon, heading)."""
    r_lat, r_lon = geo_transform.local_offset_to_latlon(lat, lon, heading, *jetway.rotunda_xz)
    return r_lat, r_lon, (heading + jetway.tunnel_bearing) % 360.0


# X-Plane's own jetway models are the tunnel and the cab only: the round rotunda at their fixed end, and its column, are fixed
# pieces of the jetway's facade, as WED exports them to the DSF. One wall of 0.6 m is the rotunda alone, one of 2 m the
# rotunda on a column with a joint towards the building. The styles 0-3 of the 1500 row:
ROTUNDA_FACADES = tuple(f"lib/airport/Ramp_Equipment/Jetways/Jetway_{k}.fac" for k in ("1_solid", "1_glass", "2_solid", "2_glass"))
ROTUNDA_WALL, TUNNEL_WALL0, ROTUNDA_M, COLUMN_ROTUNDA_M = 1, 4, 0.6, 2.0


def xplane_rotundas(instances, corridor=None):
    """The fixed ends of jetways drawn as X-Plane's own (rows_for with xplane_look): [(facade, [(lat, lon, wall), ...])].
    corridor(lat, lon) -> heading from the rotunda to the corridor it joins, or None (then straight on from the tunnel)."""
    out = []
    for jw, lat, lon, hdg in instances:
        r_lat, r_lon, tunnel = placed(jw, lat, lon, hdg)
        back = corridor(r_lat, r_lon) if corridor else None
        back = math.radians(tunnel + 180.0 if back is None else back)
        d = COLUMN_ROTUNDA_M if jw.column else ROTUNDA_M
        m_lat, m_lon = geo_transform.metres_per_degree(r_lat)
        size, _ = valid_size(jw.size, jw.parked_length)
        out.append((ROTUNDA_FACADES[jw.style % 4], [(r_lat + d * math.cos(back) / m_lat, r_lon + d * math.sin(back) / m_lon, ROTUNDA_WALL),
                                                    (r_lat, r_lon, TUNNEL_WALL0 + size)]))
    return out


def valid_size(size, length):
    """(size code 0-3, parked length) that X-Plane accepts: the given code if the length is within its reach, else the
    smallest code whose reach holds it; the length is clamped into the reach of the code returned."""
    size = int(size) % 10
    if not 0 <= size <= 3:
        size = 3
    lo, hi = TUNNEL_SIZES[size]
    if not lo <= length <= hi:
        fits = [k for k, (a, b) in enumerate(TUNNEL_SIZES) if a <= length <= b]
        if fits:
            size = fits[0]
    lo, hi = TUNNEL_SIZES[size]
    return size, min(max(length, lo), hi)


def drop_models(names, all_names, objects_dir, textures_dir):
    """Delete the jetway objects `names`, and their sheets that no other of all_names uses"""
    def sheets(name):
        try:
            text = (objects_dir / f"{name}.obj").read_text(encoding="utf-8", errors="replace")[:4000]
        except OSError:
            return set()
        return {Path(t).name for t in re.findall(r"^TEXTURE\S*[ \t]+(?:[^\n]*[ \t])?(\S*_atlas\S*\.png)", text, re.MULTILINE)}
    gone = set().union(*map(sheets, names)) - set().union(*map(sheets, set(all_names) - set(names)))
    for f in [objects_dir / f"{n}{e}" for n in names for e in (".obj", ".fac")] + [textures_dir / t for t in gone]:
        f.unlink(missing_ok=True)


def rows_for(instances, stands=(), xplane_look=False):
    """xplane_look (fork): X-Plane's own jetway models (no 1501 row), same positions and reach.
    apt.dat rows (1500 + 1501 each) for placed jetways: instances are
    (Jetway, lat, lon, heading). Where a stand has two or more, the cab
    parked furthest forward docks to door 1 and the others to door 2."""
    placed_rows = []
    for jw, lat, lon, hdg in instances:
        r_lat, r_lon, tunnel = placed(jw, lat, lon, hdg)
        m_lat, m_lon = geo_transform.metres_per_degree(r_lat)
        t = math.radians(tunnel)
        cab_e = jw.parked_length * math.sin(t)
        cab_n = jw.parked_length * math.cos(t)
        cab = (r_lat + cab_n / m_lat, r_lon + cab_e / m_lon)
        placed_rows.append([jw, r_lat, r_lon, tunnel, cab, jw.size])

    by_stand = {}
    for k, row in enumerate(placed_rows):
        best, best_d = None, 80.0
        for s_idx, s in enumerate(stands):
            m_lat, m_lon = geo_transform.metres_per_degree(s.lat)
            d = math.hypot((row[4][0] - s.lat) * m_lat, (row[4][1] - s.lon) * m_lon)
            if d < best_d:
                best, best_d = s_idx, d
        if best is not None:
            s = stands[best]
            m_lat, m_lon = geo_transform.metres_per_degree(s.lat)
            h = math.radians(s.heading)
            forward = (row[4][0] - s.lat) * m_lat * math.cos(h) + (row[4][1] - s.lon) * m_lon * math.sin(h)
            by_stand.setdefault(best, []).append((forward, k))
    for members in by_stand.values():
        if len(members) >= 2:
            first = max(members)[1]
            for _, k in members:
                if k != first:
                    pass   # fork: the size code is 0-3 only (apt.dat 1200 spec); a +10 "door 2" code crashed X-Plane 12

    rows = []
    for jw, r_lat, r_lon, tunnel, _cab, size in placed_rows:
        size, length = valid_size(size, jw.parked_length)
        cab_heading = (tunnel + jw.cab_offset) % 360.0
        # apt.dat 1500: lat lon rotunda_heading style size parked_tunnel_heading parked_length cab_heading, as Laminar's own
        # rows write it (Global Airports KPHX: "1500 33.4352476 -112.0139227 299.6 2 0 299.6 16.51 204.9"). Field 7 is NOT
        # unused: a 0 there parked every tunnel pointing north, some with their cabs inside the building.
        rows.append(f"1500 {r_lat:.8f} {r_lon:.8f} {tunnel:.1f} {jw.style % 4} {size} {tunnel:.1f} "
                    f"{length:.2f} {cab_heading:.1f}")
        if not xplane_look:
            rows.append(f"1501 objects/{jw.obj_name}.obj")
    return rows
