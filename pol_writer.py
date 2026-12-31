"""
X-Plane .pol (draped polygon) file writer.

One minimal DRAPED_POLYGON .pol file per (texture, layer_group) pair --
memoized per run, since many polygon INSTANCES across many tiles/placements
share one .pol file (unlike .obj files, which are per-placement/merge-result
and never shared this way).

ALWAYS uses DSF's explicit-per-vertex-UV polygon mode (BEGIN_POLYGON's own
param field set to 65535 at the call site in dsf_compiler.py), never the
SCALE-driven auto-tiling mode -- every draped surface here already carries
real per-vertex UV data from its source glTF mesh (mesh_ir.MeshIR.uvs),
including atlas-cropped signage (same shape as Laminar's own
lib/airport/signs/DrapedDirSigns.pol). Auto-tiling only matters for a
polygon with no per-vertex UVs at all, which never applies here.

Still declares SCALE for consistency with real .pol files, even though
its value is spec-documented to be ignored when param is 65535.
"""

from pathlib import Path

_POL_CACHE = {}  # (polygons folder, texture_name, layer_group) -> "polygons/<name>.pol", memoized per process


def clear_cache():
    """Test-only reset of the per-run memoization."""
    _POL_CACHE.clear()


def write_pol_for_texture(polygons_dir: Path, texture_name: str, layer_group: str = "markings", layer_offset: int = 0,
                          size_m: float = 0.0, px: int = 0, centre=None) -> str:
    """Writes (once) a minimal .pol file referencing texture_name, under
    polygons_dir (a sibling of the run's objects/ and textures/ folders).
    Returns the .pol's own path relative to the output package root (e.g.
    "polygons/foo.pol"), for use as a POLYGON_DEF/dsf_compiler.build_dsf
    "pol_path" entry -- the direct polygon analog of bgl_extractor/
    dsf_compiler's existing obj_ref() convention for .obj files.

    Idempotent both within one process (the in-memory cache) and across
    separate runs/process-pool workers (skips writing if the file is
    already on disk) -- multiple placements sharing one texture must never
    race to write conflicting content to the same .pol path."""
    polygons_dir = Path(polygons_dir)
    # the pack folder is part of the key: one long-lived process (the XPAirportBuilder engine) builds pack after pack, and a key
    # without it skipped writing the .pol into every later pack that used the same texture name (its DSF then named a missing file)
    key = (str(polygons_dir.resolve()), texture_name, layer_group, layer_offset)
    cached = _POL_CACHE.get(key)
    if cached is not None:
        return cached

    pol_name = f"{Path(texture_name).stem}{f'_{layer_offset:+d}' if layer_offset else ''}.pol"
    pol_path = polygons_dir / pol_name
    if not pol_path.exists():
        polygons_dir.mkdir(parents=True, exist_ok=True)
        lines = [
            "A",
            "850",
            "DRAPED_POLYGON",
            "",
            f"TEXTURE ../textures/{texture_name}",
            f"LAYER_GROUP {layer_group} {layer_offset}",
            # fork: a texture laid once over a known square says so: its real size, and where it is so X-Plane can load a smaller
            # one from afar (as orthophoto packs do)
            *([f"LOAD_CENTER {centre[0]:.6f} {centre[1]:.6f} {size_m:.1f} {px}"] if centre and size_m and px else []),
            # SCALE is spec-ignored whenever a polygon instance's own param
            # is 65535 (this module's whole reason for existing), but real
            # .pol files still declare it -- 1 1 is an inert placeholder,
            # never actually read for content this project writes.
            f"SCALE {size_m:g} {size_m:g}" if size_m else "SCALE 1 1",
            "",
        ]
        pol_path.write_text("\n".join(lines), encoding="utf-8")

    rel = f"polygons/{pol_name}"
    _POL_CACHE[key] = rel
    return rel
