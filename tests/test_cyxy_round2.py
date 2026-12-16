"""Tailwind CYXY fixes: non-uniform node scale, texture names with spaces,
markings painted with a white texture, alpha overlays above opaque pavement."""
import tempfile
import unittest
from pathlib import Path

import draped_merge
import importlib
convert = importlib.import_module("mesh_convert.convert")


class TestCyxyRound2(unittest.TestCase):
    def test_non_uniform_node_scale_is_drawn_uniform(self):
        g = (0.618 * 0.719 * 0.618) ** (1 / 3)
        self.assertEqual(convert.msfs_node_scale([0.618, 0.719, 0.618]), [g, g, g])
        self.assertEqual(convert.msfs_node_scale([2.0, 2.0, 2.0]), [2.0, 2.0, 2.0])
        self.assertEqual(convert.msfs_node_scale([-1.0, 1.0, 1.0]), [-1.0, 1.0, 1.0])
        m = convert.node_local_matrix({"scale": [0.618, 0.719, 0.618]})
        self.assertAlmostEqual(m[0, 0], m[1, 1])

    def test_texture_file_with_spaces_is_found_by_its_sanitized_stem(self):
        with tempfile.TemporaryDirectory() as td:
            f = Path(td) / "ATC TOWER MAIN_ALBD.PNG.DDS"
            f.write_bytes(b"DDS ")
            convert._EXTERNAL_TEXTURE_INDEX_CACHE.clear()
            idx = convert._external_texture_index(td)
            stem = convert.sanitize_name(convert.clean_texture_stem("..\\TEXTURE\\ATC TOWER MAIN_ALBD.PNG.DDS"))
            self.assertEqual(idx.get(stem), f)

    def test_markings_on_a_white_texture_stay_markings(self):
        self.assertEqual(draped_merge._draped_group_for_texture("cyxy_gp_white_albd.dds"),
                         draped_merge._DRAPED_GROUP_GROUND)
        self.assertEqual(draped_merge._draped_group_for_texture(
            "cyxy_gp_white_albd.dds", ["CYXY_YellowMarking_4_9102_YellowMarkings-4"]),
            draped_merge._DRAPED_GROUP_LINES)

    def test_alpha_overlay_ranks_above_opaque_pavement(self):
        areas = {"asphalt": 100.0, "edges": 500.0}
        out = draped_merge._rank_band_by_family(areas, {}, cutout_stems={"edges"})
        self.assertLess(out["asphalt"], out["edges"])
        out = draped_merge._rank_band_by_family(areas, {})
        self.assertLess(out["edges"], out["asphalt"])


if __name__ == "__main__":
    unittest.main()
