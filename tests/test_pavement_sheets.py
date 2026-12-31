"""X-Plane's pavement stays visible under a package's baked pavement sheets (owner, LSGG 2026-12-18), and coplanar paint keeps
the package's millimetre stacking (LSGG: stand number over its yellow box)."""
import unittest

import numpy as np

import draped_merge as D
import ground_bake as G


def _quad(side=400.0):
    P = np.array([[0, 0, 0], [side, 0, 0], [side, 0, side], [0, 0, side]], float)
    T = np.array([[0, 1, 2], [0, 2, 3]]); UV = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], float)
    return UV, T, np.full(2, side * side / 2)


def _tex(rgb, a=1.0, n=64):
    t = np.zeros((n, n, 4), np.float32); t[..., :3] = np.array(rgb) / 255; t[..., 3] = a
    return t


class TestSheets(unittest.TestCase):
    def test_kinds(self):
        UV, T, area = _quad()
        self.assertEqual(G._sheet_kind(_tex((190, 190, 184)), UV, T, area), 'sheet')
        self.assertEqual(G._sheet_kind(_tex((120, 120, 120), .27), UV, T, area), 'wash')
        photo = _tex((150, 150, 148)); photo[:12] = [.25, .35, .2, 1]          # a fifth of it grass
        self.assertIsNone(G._sheet_kind(photo, UV, T, area))
        joints = _tex((80, 80, 80), 0.0); joints[::16] = [.3, .3, .3, 1]       # mostly holes
        self.assertIsNone(G._sheet_kind(joints, UV, T, area))

    def test_wear_layer_shows_plain_pavement_and_keeps_wear(self):
        im = np.full((64, 64, 4), 255, np.uint8); im[..., :3] = 191
        im[20:24, :, :3] = 40; im[40:42, :, :3] = 225; im[:, 60:, :3] = 0
        out = G.wear_layer(im, {True: 191 / 255, False: .5}, np.ones((8, 8), bool))
        self.assertEqual(out[5, 5, 3], 0)                                      # plain concrete: X-Plane's is seen
        self.assertGreater(out[22, 5, 3], 150); self.assertEqual(out[22, 5, 0], 0)       # tyre mark
        self.assertGreater(out[41, 5, 3], 60); self.assertEqual(out[41, 5, 0], 255)      # light patch
        self.assertEqual(out[5, 62, 3], 0)                                     # atlas gutter
        self.assertLess(out[..., 3].max(), 255)                                # never opaque

    def test_each_piece_is_concrete_or_asphalt_as_a_whole(self):
        t = _tex((190, 190, 184)); t[:, 32:, :3] = .5; t[:20, :32, :3] = .1            # left: concrete with a tyre-black third
        UV = np.array([[0, 0], [.5, 0], [.5, 1], [0, 1], [.5, 0], [1, 0], [1, 1], [.5, 1]], float)
        T = np.array([[0, 1, 2], [0, 2, 3], [4, 5, 6], [4, 6, 7]])
        self.assertEqual(G._light_pieces(t, UV, T, np.ones(4)).tolist(), [True, True, False, False])

    def test_bands(self):
        g = D._draped_group_for_texture
        self.assertEqual(g('gr_1_xpwear.png', ['gr_1'], 'BLEND', 1e6, role='wear'), D._DRAPED_GROUP_WEAR)
        self.assertEqual(g('concr_tiles.dds', ['t'], 'MASK', 1e6, True, .03), D._DRAPED_GROUP_WEAR)
        self.assertEqual(g('concr_tiles.dds', ['t'], 'MASK', 1e6, True, .9), D._DRAPED_GROUP_BASE)


class TestMarkingStack(unittest.TestCase):
    def test_numbers_over_their_boxes(self):
        area = {'boxes': 3133.0, 'numbers': 11454.0, 'lines': 43112.0}
        self.assertEqual(D._rank_markings(area, {'boxes': -0.00001, 'numbers': .001, 'lines': 0.0}), ['lines', 'boxes', 'numbers'])

    def test_by_area_without_heights_or_on_other_levels(self):
        area = {'a': 10.0, 'b': 100.0}
        self.assertEqual(D._rank_markings(area, {}), ['b', 'a'])
        self.assertEqual(D._rank_markings(area, {'a': 0.0, 'b': 12.0}), ['b', 'a'])

    def test_airport_wide_sheets_keep_the_authors_heights(self):
        at, near = (60.3205150, 24.9566871), (60.3205147, 24.9566866)      # EFHK's own points, 4 cm apart
        lv = {'panels': [(near, 1.936)], 'lines': [(at, 1.387), (near, 1.936)], 'letters': [(at, 3.999)], 'logo': []}
        sheets = D._sheet_order(lv, {'lines', 'letters'})
        area = {'letters': 9e5, 'panels': 8e5, 'lines': 1e5, 'logo': 5.0}
        self.assertEqual(D._rank_markings(area, {}, sheets), ['panels', 'lines', 'letters', 'logo'])

    def test_sheets_of_other_placements_are_not_compared(self):
        self.assertEqual(D._sheet_order({'a': [((1, 1), 0.0)], 'b': [((2, 2), 4.0)]}), {})


class TestBuriedHelper(unittest.TestCase):
    def test_only_deep_untextured_quads(self):
        from mesh_convert.mesh_ir import MeshIR
        ir = lambda **k: MeshIR(**{**dict(name='m', texture='../textures/x_flat.png', draped=True, authored_alpha_mode='BLEND',
                                          authored_height=-53.9), **k})
        self.assertTrue(D._buried_helper(ir()))
        self.assertFalse(D._buried_helper(ir(authored_height=0.0)))
        self.assertFalse(D._buried_helper(ir(texture='../textures/paint.png')))
        self.assertFalse(D._buried_helper(ir(authored_alpha_mode='OPAQUE', authored_height=-8.0)))      # a pit's floor
        self.assertTrue(D._buried_helper(ir(authored_alpha_mode='OPAQUE', authored_height=-82.0)))      # KMSP's light anchors


class TestPavementDetail(unittest.TestCase):
    def test_names(self):
        for tex, name in (('essa_v2_grd_6_edges.png', ''), ('essa_v2_grd_4_2_transp.png', 'x_ESSA_V2_GRD_Concrete2'),
                          ('cyxy_gp_overlay2.dds', 'CYXY_Asphalt_Overlay_3')): self.assertTrue(D._is_pavement_detail(tex, name), tex)
        for tex, name in (('jsd_essa_redlines_albd.png', 'jsd_essa_gr_layer_7_redlines'), ('jsd_lsgg_ground_lines.png', ''),
                          ('cyxy_gp_white_2.dds', 'CYXY_RedMarkings_5'), ('grd_markings.png', ''), ('gridmap.png', '')):
            self.assertFalse(D._is_pavement_detail(tex, name), tex)


class TestDirtOverPaint(unittest.TestCase):
    W, L = D._DRAPED_GROUP_WEAR, D._DRAPED_GROUP_LINES

    def test_package_layer_numbers_decide(self):
        self.assertEqual(D._dirt_over_paint({'d': (self.W, 'essa_dirt.png', ['gr_layer_8'], 'BLEND', None),
                                             'l': (self.L, 'redlines.png', ['gr_layer_7'], 'BLEND', None)}), {'d'})
        self.assertEqual(D._dirt_over_paint({'g': (self.W, 'grunge_decal.png', ['GP_A_Grunge_DECAL_Layer2'], 'BLEND', None),
                                             'o': (self.W, 'misc.png', ['GP_A_Oil_DECAL_Layer7'], 'BLEND', None),
                                             'm': (self.W, '8x8.png', ['GP_A_Markings_DECAL_Layer4'], 'BLEND', None)}), {'o'})

    def test_unnumbered_blended_dirt_goes_over_but_sheets_and_cutouts_do_not(self):
        self.assertEqual(D._dirt_over_paint({'d': (self.W, 'lsgg_grddirt2.png', ['gr_dirt'], 'BLEND', None),
                                             's': (self.W, 'gr_1_xpwear.png', ['gr_dirt'], 'BLEND', 'wear'),
                                             'c': (self.W, 'rubbermarks.dds', ['Skid_6'], 'MASK', None),
                                             'l': (self.L, 'lines.png', ['gr_taxilines'], 'BLEND', None)}), {'d'})


class TestSlabJoints(unittest.TestCase):
    def test_only_the_names_of_joint_layers_match(self):
        for n in ('jsd_lsgg_concr_tiles_1_albd.dds', 'ConcreteJoints.dds', 'slab_concrete.png'): self.assertTrue(G.JOINT_RE.search(n))
        for n in ('jsd_lsgg_ground_lines.dds', 'concrete_01.dds', 'roof_tiles.dds'): self.assertFalse(G.JOINT_RE.search(n))


class TestPhotoSeam(unittest.TestCase):
    def test_atlas_pieces_keep_their_own_texture_coordinates(self):
        # two 100 m photo pieces meeting on the ground, cut from opposite corners of one atlas
        P = np.array([[0, 0, 0], [100, 0, 0], [100, 0, 100], [0, 0, 100], [100.1, 0, 0], [200, 0, 0], [200, 0, 100], [100.1, 0, 100]], float)
        U = np.array([[0, 0], [.2, 0], [.2, .2], [0, .2], [.8, .8], [1, .8], [1, 1], [.8, 1]], float)
        I = np.array([0, 1, 2, 0, 2, 3, 4, 5, 6, 4, 6, 7])
        p, n, u, i, _ = D._weld_component_gaps(P, np.tile([0., 1, 0], (8, 1)), U, I)
        np.testing.assert_allclose(u[i], U[I])                     # no triangle stretched across the atlas
        np.testing.assert_allclose(p[i][6], p[i][1])               # and the seam is still one exact point


if __name__ == '__main__':
    unittest.main()
