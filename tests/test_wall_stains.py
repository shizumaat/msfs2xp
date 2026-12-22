import types
import unittest

from mesh_convert import wall_stains


def _part(x0, x1, z, dropped=False, blend=False):
    """a 4 m high wall piece facing +z"""
    V = [(x0, 0, z), (x1, 0, z), (x1, 4, z), (x0, 4, z)]
    return types.SimpleNamespace(vertices=V, normals=[(0, 0, 1)] * 4, indices=[0, 1, 2, 0, 2, 3], alpha_mode="BLEND" if blend else "OPAQUE",
                                 is_dropped_elevated_decal=dropped, is_decal=dropped, anim_rotate_keys=None, anim_translate_keys=None)


class WallStains(unittest.TestCase):
    def test_a_stain_on_the_wall_is_kept_in_front_of_it(self):
        wall, stain = _part(0, 10, 0), _part(2, 6, .002, dropped=True, blend=True)
        self.assertEqual(wall_stains.lay([wall, stain]), 1)
        self.assertFalse(stain.is_dropped_elevated_decal)
        self.assertAlmostEqual(stain.vertices[0][2], .002 + wall_stains.LIFT_M)
        self.assertEqual(stain.poly_os, wall_stains.POLY_OS)

    def test_a_projector_sheet_stays_out(self):
        for x0, x1, z in ((2, 6, .5), (8, 30, .002)):              # in the air; mostly past the wall's end
            sheet = _part(x0, x1, z, dropped=True, blend=True)
            self.assertEqual(wall_stains.lay([_part(0, 10, 0), sheet]), 0)
            self.assertTrue(sheet.is_dropped_elevated_decal)

    def test_a_model_of_only_decals(self):
        self.assertEqual(wall_stains.lay([_part(0, 4, 0, dropped=True, blend=True)]), 0)


if __name__ == "__main__":
    unittest.main()
