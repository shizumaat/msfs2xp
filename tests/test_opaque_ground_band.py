"""
Opaque ground (authored OPAQUE/MASK, large, unnamed) sits in the bottom (ground) band under the pavement and blended decals, as MSFS draws
it (Jetstream LSGG: a 30 cm orthophoto, MASK, fell to the markings default and hid every grime and marking decal).
"""
import unittest

import numpy as np

import draped_merge as D
from mesh_convert.mesh_ir import MeshIR


def _ir(texture, authored, area):
    s = float(np.sqrt(area))
    return MeshIR(name="m", positions=np.array([[0, 0, 0], [s, 0, 0], [s, 0, s], [0, 0, s]], float),
                  indices=np.array([0, 1, 2, 0, 2, 3]), texture=texture, draped=True,
                  alpha_mode="OPAQUE", authored_alpha_mode=authored)


class TestOpaqueGroundBand(unittest.TestCase):
    def test_masked_photo_goes_to_the_bottom_band(self):
        self.assertEqual(D._draped_group(_ir("../textures/lsgg_gp_30cm_1.dds", "MASK", 1e6), ["LSGG_GP_30cm_1"]),
                         D._DRAPED_GROUP_GROUND)

    def test_blended_layer_with_an_opaque_texture_is_pavement(self):
        # drawn OPAQUE in X-Plane (no real alpha) but blended over the backdrop in MSFS: over base pavement, under paint
        self.assertEqual(D._draped_group(_ir("../textures/jsd_lsgg_gr_2.png", "BLEND", 1e6), ["jsd_lsgg_gr_2"]),
                         D._DRAPED_GROUP_WEAR)

    def test_truly_blended_layer_keeps_its_band(self):
        ir = _ir("../textures/jsd_lsgg_gr_x.png", "BLEND", 1e6); ir.alpha_mode = "BLEND"
        self.assertEqual(D._draped_group(ir, ["jsd_lsgg_gr_x"]), D._DRAPED_GROUP_LINES)

    def test_small_or_marking_layers_keep_their_band(self):
        self.assertEqual(D._draped_group(_ir("../textures/x.dds", "OPAQUE", 100.0), ["x"]), D._DRAPED_GROUP_LINES)
        self.assertEqual(D._draped_group(_ir("../textures/x.dds", "OPAQUE", 1e6), ["YellowMarkings"]),
                         D._DRAPED_GROUP_LINES)

    def test_masked_cutout_marking_is_paint(self):
        ir = _ir("../textures/runway.dds", "MASK", 1e6); ir.texture_opaque_frac = 0.08
        self.assertEqual(D._draped_group(ir, ["esms-twthreshold"]), D._DRAPED_GROUP_LINES)

    def test_package_draw_order_beats_names(self):
        ir = _ir("../textures/jsd_lsgg_decals_markings.png", "BLEND", 20.0); ir.draw_order = 10
        self.assertEqual(D._draped_group(ir, ["jsd_lsgg_decal_30kmh"]), D._DRAPED_GROUP_SIGNS)
        ir = _ir("../textures/concrete_tiles.png", "BLEND", 5e4); ir.draw_order = 1
        self.assertEqual(D._draped_group(ir, ["shadow"]), D._DRAPED_GROUP_SIGNS)

    def test_draw_order_ranks_first_in_band(self):
        out = D._rank_band_by_family({"a": 10.0, "b": 1e5, "c": 50.0}, {}, (), {"a": 12, "b": 0, "c": 10})
        self.assertLess(out["b"], out["c"]); self.assertLess(out["c"], out["a"])

    def test_ground_band_coarse_imagery_under_fine(self):
        out = D._rank_band_by_family({"photo": 1e6, "sheet": 5e4, "roads": 1e5}, {}, (), {},
                                     {"photo": 0.25, "sheet": 0.11, "roads": 0.05})
        self.assertLess(out["photo"], out["sheet"]); self.assertLess(out["sheet"], out["roads"])

    def test_older_ir_without_authored_mode_is_unchanged(self):
        ir = _ir("../textures/lsgg_gp_30cm_1.dds", None, 1e6)
        self.assertEqual(D._draped_group(ir, ["LSGG_GP_30cm_1"]), D._DRAPED_GROUP_LINES)


if __name__ == "__main__":
    unittest.main()
