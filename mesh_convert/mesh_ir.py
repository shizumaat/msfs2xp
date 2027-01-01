"""
Intermediate mesh representation (MeshIR) + its OBJ8 serializer.

Replaces the previous design where terrain_fit.py and draped_merge.py each
regex-parsed already-written OBJ8 TEXT to recover vertex arrays convert()
already had as numpy moments earlier, then reformatted back to text -- a
real perf cost (text I/O + regex on every post-pass) and a real precision/
mis-parse risk for no benefit. Now: convert() writes a MeshIR pickle
sidecar alongside every .obj it produces; terrain_fit/draped_merge load
that sidecar, do their vector math directly on real float64 numpy arrays,
and call write_obj8() once when they actually produce a corrected/merged
file -- the numbers stay in memory as floats from convert() all the way
through both post-passes.

Scoped to exactly what terrain_fit.py and draped_merge.py need, not the
full generality of every OBJ8 feature convert() can emit (animation,
TILTED rigid rotation, KHR light-level blink, ...): both of those modules
only ever touch flat, non-animated, non-blinking draped ground content
(and MeshIR's own `lights` field for the "_lights" companion sub-object) --
see their own module docstrings for why animated/blink/light-level content
is explicitly excluded from what they operate on. Convert() still owns the
FULL OBJ8 write path for every other case; MeshIR/write_obj8 here is the
shared format for the specific subset the two post-passes work with.
"""

import pickle
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np


# An object's parts (one .obj per material) are all placed at the same
# point, and X-Plane draws the objects of one layer group in no particular
# order -- so a glass part drawn before the walls/interior behind it writes
# depth and hides them. One group step later puts every object with
# blended geometry after all the opaque ones. A global attribute: it goes
# in the header, before POINT_COUNTS.
BLENDED_LAYER_GROUP = "ATTR_layer_group objects 1"


@dataclass
class LightEntry:
    pos: tuple  # (x, y, z) world-space
    dir: tuple  # (x, y, z) aim direction, normalized
    color: tuple  # (r, g, b), 0..1
    cone_angle: float
    size: float
    dataref: str
    # When set, this light is one of X-Plane's own built-in LIGHT_NAMED
    # types (e.g. "obs_strobe_night") instead of a LIGHT_SPILL_CUSTOM --
    # animated/day-night-gated by X-Plane itself, no dataref/plugin
    # involved. See write_obj8 for what actually gets written.
    named_light: str | None = None


@dataclass
class MeshIR:
    name: str
    positions: np.ndarray = field(default_factory=lambda: np.zeros((0, 3)))
    normals: np.ndarray = field(default_factory=lambda: np.zeros((0, 3)))
    uvs: np.ndarray = field(default_factory=lambda: np.zeros((0, 2)))
    indices: np.ndarray = field(default_factory=lambda: np.zeros((0,), dtype=np.int64))
    texture: str | None = None
    tilted: bool = False
    draped: bool = False
    draped_layer_offset: int | None = None
    # X-Plane ATTR_layer_group_draped GROUP (not the -5..+5 offset, which
    # is draped_layer_offset above). Only 11 offset slots exist WITHIN one
    # group, so routing base pavement / wear decals / painted lines /
    # signage into separate draw bands ("taxiways" < "runways" <
    # "markings" < "airports") avoids collisions on a dense airport.
    draped_layer_group: str = "markings"
    double_sided: bool = False
    alpha_mode: str = "OPAQUE"  # OPAQUE | BLEND | MASK
    # the glTF alphaMode as the package authored it: BLEND layers with an opaque texture are drawn OPAQUE (alpha_mode) but
    # MSFS still blends them over its opaque ground (draped_merge band routing)
    authored_alpha_mode: str | None = None
    # share of the texture's texels at least half opaque (draped OPAQUE/MASK layers only; None otherwise)
    texture_opaque_frac: float | None = None
    # the source material's MSFS drawOrderOffset (ASOBO_material_draw_order); 0 when it sets none
    draw_order: int = 0
    # median height (m) a draped layer was authored at, before draping zeroed it: packages stack coplanar paint by
    # millimetres (LSGG: stand numbers 1 mm over their yellow boxes)
    authored_height: float | None = None
    # 'wear': a see-through pavement layer over X-Plane's own pavement (ground_bake.pavement_sheets); None = by name
    ground_role: str | None = None
    alpha_cutoff: float = 0.5
    lights: list = field(default_factory=list)  # list[LightEntry] -- only for the "_lights" pseudo-sub-object
    # The night and normal-map textures the .obj was written with. Without
    # these a terrain-fitted or merged copy lost its TEXTURE_LIT (glass and
    # windows no longer lit at night) and its normal map.
    texture_lit: str | None = None
    texture_normal: str | None = None
    normal_metalness: bool = False
    decal: str | None = None          # a DECAL_PARAMS line (detail_bake)
    is_glass: bool = False
    # ATTR_shiny_rat for a surface with no normal map to carry its gloss: 1 - the material's roughness; None = 0.5
    shiny: float | None = None
    # ASOBO_material_shadow_options noCastShadow: ATTR_no_shadow
    no_shadow: bool = False
    # Draw distance (ATTR_LOD 0 <lod_far>) for small props; None = always drawn.
    lod_far: float | None = None
    lod_near: float | None = None     # drawn only beyond this (distance_models)
    footprint_area_m2: float | None = None
    proximity_dataref: str | None = None

    @property
    def num_triangles(self) -> int:
        return len(self.indices) // 3


def save(ir: MeshIR, path: Path) -> None:
    with open(path, "wb") as f:
        pickle.dump(ir, f, protocol=pickle.HIGHEST_PROTOCOL)


def load(path: Path) -> MeshIR:
    with open(path, "rb") as f:
        return pickle.load(f)


def sidecar_path_for(obj_path: Path) -> Path:
    return obj_path.with_suffix(".meshir.pkl")


def shiny_rat(shiny, normal_metalness=False) -> str:
    """X-Plane multiplies the normal map's gloss (its alpha) by ATTR_shiny_rat, so a map that carries the material's own
    gloss needs 1.0; at 0.5 every such surface was half as smooth as authored."""
    if shiny is None:
        return "1.00" if normal_metalness else "0.5"
    return f"{shiny:.2f}"


def nothing_near(at):
    """The VT lines of a 1 mm triangle at a point of a model: what a far model draws in its near range. X-Plane passes over a
    range without geometry and draws the next one from 0 (Noah 2027-01-01, EFHK: floors and ceilings flickered between the near
    model and the plain far one in the same place)."""
    x, y, z = (float(v) for v in at)
    return [f"VT {x + a:.5f} {y:.5f} {z + b:.5f} 0.00000 1.00000 0.00000 0.50000 0.50000\n" for a, b in ((0, 0), (0, .001), (.001, 0))]


def write_obj8(ir: MeshIR, obj_path: Path) -> None:
    """Writes ir as a real OBJ8 .obj file. Format matches convert()'s own
    established conventions exactly (I/800/OBJ header; VT lines with 8
    floats -- position, normal, uv; IDX lines; ATTR_draped +
    ATTR_layer_group_draped <ir.draped_layer_group> <offset> when draped
    (the group is "markings" unless a caller routed this layer into another
    draw band -- see MeshIR.draped_layer_group); a single contiguous TRIS
    block; LIGHT_SPILL_CUSTOM lines for a lights-only MeshIR, matching the
    day/night/flash dataref selection already baked into each
    LightEntry.dataref by whichever caller built it)."""
    lines = ["I\n", "800\n", "OBJ\n", "\n"]
    near = getattr(ir, "lod_near", None) if ir.lod_far and not ir.draped else None

    if ir.tilted:
        lines.append("TILTED\n")

    if len(ir.positions):
        lines.append(f"TEXTURE {ir.texture or ''}\n")
        if ir.texture_normal:
            lines.append(f"TEXTURE_NORMAL {ir.texture_normal}\n")
            if ir.normal_metalness:
                lines.append("NORMAL_METALNESS\n")
        if ir.texture_lit:
            lines.append(f"TEXTURE_LIT {ir.texture_lit}\n")
        if ir.alpha_mode == "BLEND" and not ir.draped:
            lines.append(BLENDED_LAYER_GROUP + "\n")
        if getattr(ir, "decal", None):
            lines.append(ir.decal + "\n")
        lines.append("\n")
        lines.append(f"POINT_COUNTS {len(ir.positions) + 3 * bool(near)} 0 0 {len(ir.indices) + 3 * bool(near)}\n\n")
        n = min(len(ir.positions), len(ir.normals), len(ir.uvs))
        rows = np.concatenate([np.asarray(a, dtype=np.float64).reshape(len(a), w)[:n]
                               for a, w in ((ir.positions, 3), (ir.normals, 3), (ir.uvs, 2))], axis=1)
        for k in range(0, n, 50_000):                            # in blocks: one format call for many lines is several times faster
            part = rows[k:k + 50_000]
            lines.append(("VT" + " %.5f" * 8 + "\n") * len(part) % tuple(part.ravel().tolist()))
        if near:
            lines += nothing_near(ir.positions[0])
        lines.append("\n")
        idx = np.asarray(ir.indices).astype(np.int64).ravel().tolist() + [n, n + 1, n + 2] * bool(near)
        lines.append("IDX %d\n" * len(idx) % tuple(idx))
        lines.append("\n")

        if ir.lod_far and not ir.draped:
            if near:                                       # X-Plane wants the first range to start at 0 and to draw something
                lines.append(f"ATTR_LOD 0 {near:.0f}\nTRIS {len(ir.indices)} 3\n")
            lines.append(f"ATTR_LOD {near or 0:.0f} {ir.lod_far:.0f}\n")
        if ir.double_sided:
            lines.append("ATTR_no_cull\n")
        if ir.alpha_mode == "BLEND":
            lines.append("ATTR_blend\n")
            lines.append(f"ATTR_shiny_rat {'1.0' if ir.is_glass else shiny_rat(ir.shiny, ir.normal_metalness and not ir.draped)}\n")
        elif ir.alpha_mode == "MASK":
            lines.append(f"ATTR_no_blend {ir.alpha_cutoff:.3f}\n")
            lines.append(f"ATTR_shiny_rat {shiny_rat(ir.shiny, ir.normal_metalness and not ir.draped)}\n")
        else:
            lines.append("ATTR_no_blend 0.5\n")
            lines.append(f"ATTR_shiny_rat {shiny_rat(ir.shiny, ir.normal_metalness and not ir.draped)}\n")

        if ir.no_shadow and not ir.draped:
            lines.append("ATTR_no_shadow\n")
        if ir.draped:
            lines.append("ATTR_draped\n")
            if ir.draped_layer_offset is not None:
                lines.append(
                    f"ATTR_layer_group_draped {ir.draped_layer_group or 'markings'} "
                    f"{ir.draped_layer_offset}\n")

        lines.append(f"TRIS 0 {len(ir.indices)}\n")
    else:
        lines.append("TEXTURE \n\n")
        lines.append("POINT_COUNTS 0 0 0 0\n\n")

    import math
    for light in ir.lights:
        px, py, pz = light.pos
        if light.named_light:
            lines.append(f"LIGHT_NAMED {light.named_light} {px:.5f} {py:.5f} {pz:.5f}\n")
            continue
        dx, dy, dz = light.dir
        r, g, b = light.color
        cone = max(0.0, min(360.0, light.cone_angle))
        semi = 1.0 if cone >= 359.0 else math.cos(math.radians(cone / 2.0))
        if light.dataref == "spot_params_sp_pm":
            # a mast flood written like X-Plane's stock apron floods (convert.py): size is its candela
            lines.append(f"LIGHT_PARAM spot_params_sp_pm {px:.5f} {py:.5f} {pz:.5f} {r:.4f} {g:.4f} {b:.4f} 1 "
                         f"{int(light.size)}cd {dx:.5f} {dy:.5f} {dz:.5f} {semi:.4f}\n")
            if not (dx or dy or dz):
                continue                                    # a hall light (convert.in_a_hall): all round, no lamp to glow
            # the glow as convert.py writes it: 3000 cd on a mast, scaled down with a smaller fixture's candela
            bb = 3000 if light.size >= 20000 else max(300, int(round(3000 * light.size / 20000, -1)))
            lines.append(f"LIGHT_PARAM spot_params_bb_pm {px:.5f} {py:.5f} {pz:.5f} {r:.4f} {g:.4f} {b:.4f} "
                         f"{bb}cd {dx:.5f} {dy:.5f} {dz:.5f} 0.5000\n")       # faces along the flood (convert.py)
            continue
        # Steady scenery lights use X-Plane's registered param light
        # `full_custom_halo_night` (SPILL_HW_DIR, night-gated in-engine, no
        # dataref) -- convert.py stashes the param-light name in `.dataref`.
        # Same 12 numbers as LIGHT_SPILL_CUSTOM: px py pz R G B A S X Y Z F.
        pl = light.dataref if str(light.dataref).startswith("full_custom_halo") else "full_custom_halo_night"
        lines.append(
            f"LIGHT_PARAM {pl} {px:.5f} {py:.5f} {pz:.5f} "
            f"{r:.4f} {g:.4f} {b:.4f} 1.0 {light.size:.3f} "
            f"{dx:.5f} {dy:.5f} {dz:.5f} {semi:.4f}\n"
        )

    obj_path.write_text("".join(lines), encoding="utf-8")
