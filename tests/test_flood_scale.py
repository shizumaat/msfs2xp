"""
Flood candela follows the package's own light intensity (Orbx ESSA: canopy downlights of intensity 2-50 beside 150 apron
masts were all written at mast strength): mesh_convert.convert.flood_reference and convert(..., flood_ref=).
"""
import math
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "fixtures"))
from gltf_builder import GltfBuilder  # noqa: E402

import mesh_convert
from mesh_convert.convert import flood_reference, flood_intensities

DOWN = (math.sin(math.radians(45)), 0.0, 0.0, math.cos(math.radians(45)))     # +Z turned 90 deg about X: straight down


def _glb(td, name, intensity):
    b = GltfBuilder()
    tex = b.add_texture(b.add_image_data_uri((128, 128, 128, 255)))
    mat = b.add_material("Concrete", base_color_texture_index=tex)
    mesh = b.add_mesh([(-0.2, 0, -0.2), (0.2, 0, -0.2), (0.2, 12, -0.2), (-0.2, 12, -0.2)], [0, 1, 2, 0, 2, 3],
                      normals=[(0, 0, -1)] * 4, uvs=[(0, 0)] * 4, material_index=mat)
    b.add_node(mesh_index=mesh, name="Mast")
    b.add_node(name="Lamp", translation=(0.0, 12.0, 0.0), rotation=DOWN,
               extensions={"ASOBO_macro_light": {"color": [1, 1, 1], "cone_angle": 120, "intensity": intensity}})
    p = Path(td) / name
    p.write_bytes(b.build())
    return p


def _flood(glb, ref):
    od = glb.parent / ("o_" + glb.stem); od.mkdir()
    result = mesh_convert.convert(glb, od, od, od, "0.0", "0.0", "0.0", flood_ref=ref)
    L = next(p for p in result if p.stem.endswith("_lights")).read_text().splitlines()
    sp = next(l.split() for l in L if "spot_params_sp_pm" in l)
    bb = next(l.split() for l in L if "spot_params_bb_pm" in l)
    return int(sp[9][:-2]), int(bb[8][:-2])


class TestFloodScale(unittest.TestCase):
    def test_reference_is_the_packages_mast_class(self):
        with tempfile.TemporaryDirectory() as td:
            gs = [_glb(td, "Mast.glb", 150)] + [_glb(td, f"Canopy{i}.glb", 15) for i in range(3)]
            self.assertEqual(flood_intensities(gs[0]), [150])
            self.assertGreaterEqual(flood_reference(gs), 100)

    def test_canopy_downlight_is_dimmer_than_a_mast(self):
        with tempfile.TemporaryDirectory() as td:
            mast = _flood(_glb(td, "Mast.glb", 150), 150.0)
            canopy = _flood(_glb(td, "Canopy.glb", 15), 150.0)
            self.assertEqual(mast, (57600, 3000))              # 400 x 12^2: the mast keeps its stock-flood strength
            self.assertEqual(canopy, (5800, 300))              # a tenth of it

    def test_a_light_near_the_reference_keeps_mast_strength(self):
        with tempfile.TemporaryDirectory() as td:
            self.assertEqual(_flood(_glb(td, "Wallpack.glb", 10), 20.0), (57600, 3000))    # CYYC: 10 of reference 20

    def test_no_reference_keeps_mast_strength(self):
        with tempfile.TemporaryDirectory() as td:
            self.assertEqual(_flood(_glb(td, "Canopy.glb", 15), None), (57600, 3000))


if __name__ == "__main__":
    unittest.main()
