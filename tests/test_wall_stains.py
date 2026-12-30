import types
import unittest

from mesh_convert import wall_stains


def _part(x0, x1, z, dropped=False, blend=False, decal=False):
    """a 4 m high wall piece facing +z"""
    V = [(x0, 0, z), (x1, 0, z), (x1, 4, z), (x0, 4, z)]
    return types.SimpleNamespace(vertices=V, normals=[(0, 0, 1)] * 4, indices=[0, 1, 2, 0, 2, 3], alpha_mode="BLEND" if blend else "OPAQUE",
                                 is_dropped_elevated_decal=dropped, is_decal=decal, is_near_ground_flat=False, all_source_nodes_flat=False, name='p', uvs=[(0, 0)] * 4, anim_rotate_keys=None, anim_translate_keys=None)


def lay(*parts, **k):
    return wall_stains.lay(dict(enumerate(parts)), **k)


class WallStains(unittest.TestCase):
    def test_a_stain_on_the_wall_is_kept_in_front_of_it(self):
        wall, stain = _part(0, 10, 0), _part(2, 6, .002, dropped=True, blend=True)
        self.assertEqual(lay(wall, stain), 1)
        self.assertFalse(stain.is_dropped_elevated_decal)
        self.assertAlmostEqual(stain.vertices[0][2], .002 + wall_stains.LIFT_M)
        self.assertEqual(stain.poly_os, wall_stains.POLY_OS)

    def test_a_projector_sheet_stays_out(self):
        for x0, x1, z in ((2, 6, .5), (8, 30, .002)):              # in the air; mostly past the wall's end
            sheet = _part(x0, x1, z, dropped=True, blend=True)
            self.assertEqual(lay(_part(0, 10, 0), sheet), 0)
            self.assertTrue(sheet.is_dropped_elevated_decal)

    def test_a_model_of_only_decals(self):
        self.assertEqual(lay(_part(0, 4, 0, dropped=True, blend=True)), 0)

    def test_a_sign_face_stays_on_its_sign(self):
        for blend in (False, True):
            face = _part(2, 6, .001, decal=True, blend=blend)
            self.assertEqual(lay(_part(0, 10, 0), face), 1); self.assertFalse(face.is_decal or face.is_dropped_elevated_decal)
            self.assertAlmostEqual(face.vertices[0][2], .001 + wall_stains.LIFT_M)

    def test_an_upright_decal_is_never_ground_paint(self):
        number = _part(0, 1, 0, decal=True, blend=True)            # its vehicle is another model
        self.assertEqual(lay(number), 1); self.assertFalse(number.is_decal)
        sheet = _part(2, 6, .5, decal=True, blend=True)            # a projector in front of a wall
        self.assertEqual(lay(_part(0, 10, 0), sheet), 0); self.assertTrue(sheet.is_dropped_elevated_decal and not sheet.is_decal)

    def test_ground_paint_stays_ground_paint(self):
        paint = _part(0, 4, 0, decal=True); paint.vertices = [(x, 0, y) for x, y, _ in paint.vertices]; paint.normals = [(0, 1, 0)] * 4
        self.assertEqual(lay(_part(0, 10, 0), paint), 0); self.assertTrue(paint.is_decal)

    def test_roof_stains_part_from_the_floor_paint(self):
        def flat(x0, x1, y, **k):
            p = _part(x0, x1, 0, **k); p.vertices = [(x, y, z) for x, z, _ in p.vertices]; p.normals = [(0, 1, 0)] * 4; return p
        paint, high = flat(0, 4, 0, decal=True, blend=True), flat(5, 9, 6.001)
        paint.vertices += high.vertices; paint.normals += high.normals; paint.uvs += high.uvs; paint.indices += [4 + i for i in high.indices]
        B = {0: flat(0, 10, 6), 1: paint}; self.assertEqual(wall_stains.lay(B), 1); up = B[1, "up"]
        self.assertTrue(paint.is_decal); self.assertEqual(paint.indices, [0, 1, 2, 0, 2, 3]); self.assertFalse(up.is_decal or up.is_dropped_elevated_decal)
        self.assertEqual({round(v[1], 3) for v in up.vertices}, {6.007}); self.assertEqual(len(up.uvs), 4)

    def test_a_sheet_that_follows_the_ground_is_all_paint(self):
        paint = _part(0, 4, 0, decal=True); paint.vertices = [(x, 5, z) for x, z, _ in paint.vertices]
        self.assertEqual(lay(paint, sheet=True), 0); self.assertTrue(paint.is_decal)


if __name__ == "__main__":
    unittest.main()
