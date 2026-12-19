import tempfile, unittest
from pathlib import Path
import xp_rules as R

BOX = """I
800
OBJ

TEXTURE x.png
POINT_COUNTS 4 0 0 6
VT -0.5 20 -0.5 0 -1 0 0 0
VT 0.5 20 -0.5 0 -1 0 0 0
VT 0.5 20 0.5 0 -1 0 0 0
VT -0.5 20 0.5 0 -1 0 0 0
IDX10 0 1 2 0 2 3
TRIS 0 6
"""
LIGHTS = """I
800
OBJ

TEXTURE 
POINT_COUNTS 0 0 0 0
LIGHT_PARAM spot_params_sp_pm 0 {y} 0 1 1 1 1 100000cd 0 -1 0 0.26
LIGHT_PARAM spot_params_bb_pm 0 {y} 0 1 1 1 3000cd 0 -1 0 0.5
"""


class LensTest(unittest.TestCase):
    def _quad(self, x0, x1, y, up=False):                  # a 1 m deep face, facing down (or up)
        a, b, c, e = [x0, y, 0], [x1, y, 0], [x1, y, 1], [x0, y, 1]
        t = [[a, c, b], [a, e, c]]
        return [x[::-1] for x in t] if up else t

    def test_glow_goes_to_the_middle_of_the_lit_lens(self):
        import numpy as np
        T = np.array(self._quad(0, 1, 20.0) + self._quad(1, 2, 20.0) + self._quad(0, 2, 20.5, up=True), float)
        n = -np.cross(T[0][1] - T[0][0], T[0][2] - T[0][0])
        if n[1] > 0: T = T[:, ::-1]
        down = np.array([0, -1.0, 0])
        lit = np.array([0, 0, .8, .8, .8, .8])             # only the right half of the underside shines
        got = R._lens_centre(np.array([0.9, 19.95, 0.1]), down, T, lit)
        self.assertTrue(np.allclose(got, [1.5, 20 - R.LENS_AHEAD_M, 0.5]), got)
        for lit in (None, np.zeros(2)):                    # no shining lens: the underside of a small housing
            got = R._lens_centre(np.array([0.4, 19.95, 0.1]), down, T[:2], lit)
            self.assertTrue(np.allclose(got, [0.5, 20 - R.LENS_AHEAD_M, 0.5]), got)

    def test_a_wide_canopy_is_no_lens(self):
        import numpy as np
        T = np.array(self._quad(0, 9, 20.0), float)
        for t in (T, T[:, ::-1]):
            self.assertIsNone(R._lens_centre(np.array([1, 19.9, .5]), np.array([0, -1.0, 0]), t, None))


class MastLensTest(unittest.TestCase):
    def test_two_glows_between_two_lamps_become_one_on_each(self):
        from PIL import Image
        import math
        d = Path(tempfile.mkdtemp()); o = d / 'objects'; o.mkdir(); Image.new('RGB', (8, 8), (255, 240, 200)).save(o / 'lit.png')
        c, s = math.cos(.6), math.sin(.6); V, I = [], []
        for x in (0.0, 1.6):                               # two 0.8 m lamps, tilted down
            b = len(V); V += [(x, 20, 0), (x + .8, 20, 0), (x + .8, 20 + .8 * s, .8 * c), (x, 20 + .8 * s, .8 * c)]; I += [b, b + 1, b + 2, b, b + 2, b + 3]
        def obj(I, lights=''):
            return ('I\n800\nOBJ\n\nTEXTURE x.png\nTEXTURE_LIT lit.png\n' + f'POINT_COUNTS {len(V)} 0 0 {len(I)}\n'
                    + ''.join('VT %g %g %g 0 -1 0 0.5 0.5\n' % v for v in V) + ''.join(f'IDX {i}\n' for i in I) + f'TRIS 0 {len(I)}\n' + lights)
        (o / 'm_mesh.obj').write_text(obj(I))
        if not R._tilted_lenses(o / 'm_mesh.obj')[0]:      # X-Plane's winding is clockwise
            (o / 'm_mesh.obj').write_text(obj([i for k in range(0, len(I), 3) for i in I[k:k + 3][::-1]]))
        (o / 'n_lights.obj').write_text('I\n800\nOBJ\n\nPOINT_COUNTS 0 0 0 0\n' + ''.join(
            f'LIGHT_PARAM spot_params_bb_pm {x} 20.2 0.3 1 1 1 2500cd 0 -1 0 0.5\n' for x in (1.0, 1.2)))
        (d / 'msfs2xp_placements.csv').write_text('lat,lon,heading,final_parts\n46,6,30,m_mesh@+0.00\n46,6,30,n_lights@+0.00\n')
        self.assertEqual(R._light_lenses(d, o), (2, 2, 2))
        self.assertNotIn('bb_pm', (o / 'n_lights.obj').read_text())
        t = (o / 'm_mesh.obj').read_text(); g = [l.split() for l in t.split('\n') if 'bb_pm' in l]
        self.assertEqual([round(float(w[2]), 2) for w in g], [0.4, 2.0]); self.assertEqual({w[8] for w in g}, {'2500cd'})
        self.assertIn(f'GLOBAL_luminance {R.MAST_LENS_NITS}', t)


class SlimMastTest(unittest.TestCase):
    def test_straight_down_heads_count_only_on_a_slim_mast(self):
        from PIL import Image
        d = Path(tempfile.mkdtemp()); Image.new('RGB', (8, 8), (255, 240, 200)).save(d / 'lit.png')
        def obj(wide):
            V = [(-.2, 14, -.2), (.2, 14, -.2), (.2, 14, .2), (-.2, 14, .2), (0, 0, 0), (wide, 0, 0), (wide, 0, .01)]
            I = [0, 1, 2, 0, 2, 3, 4, 5, 6]
            (d / 'a.obj').write_text('I\n800\nOBJ\n\nTEXTURE x.png\nTEXTURE_LIT lit.png\n' + f'POINT_COUNTS {len(V)} 0 0 {len(I)}\n'
                + ''.join('VT %g %g %g 0 -1 0 0.5 0.5\n' % v for v in V) + ''.join(f'IDX {i}\n' for i in I) + f'TRIS 0 {len(I)}\n')
            n = len(R._tilted_lenses(d / 'a.obj')[0])
            if not n:                                      # the other winding
                t = (d / 'a.obj').read_text().replace('IDX 1\nIDX 2\nIDX 0\nIDX 2\nIDX 3', 'IDX 2\nIDX 1\nIDX 0\nIDX 3\nIDX 2')
                (d / 'a.obj').write_text(t); n = len(R._tilted_lenses(d / 'a.obj')[0])
            return n
        self.assertEqual(obj(1.0), 1); self.assertEqual(obj(40.0), 0)


class BrightLensTest(unittest.TestCase):
    OBJ = """I
800
OBJ

TEXTURE x.png
TEXTURE_LIT lit.png
POINT_COUNTS 9 0 0 9
VT 0 20 0 0 -1 0 0 0
VT 1 20 0 0 -1 0 0 0
VT 0 20 1 0 -1 0 0 0
VT 3 20 0 0 -1 0 0 0
VT 4 20 0 0 -1 0 0 0
VT 3 20 1 0 -1 0 0 0
VT 6 20 0 0 -1 0 0 0
VT 7 20 0 0 -1 0 0 0
VT 6 20 1 0 -1 0 0 0
IDX 0
IDX 1
IDX 2
IDX 3
IDX 4
IDX 5
IDX 6
IDX 7
IDX 8
ATTR_LOD 0 1000
TRIS 0 9
""".split('\n')

    def test_only_the_lens_is_brightened_where_the_atlas_holds_more(self):
        import numpy as np
        L = R._brighten(self.OBJ, np.array([False, True, False]), False)
        t = [l for l in L if l.startswith(('TRIS', 'ATTR_light'))]
        self.assertEqual(t, ['TRIS 0 6', f'ATTR_light_level 0 1 {R.LIGHTS_ON} {R.MAST_LENS_NITS}', 'TRIS 6 3', 'ATTR_light_level_reset'])
        idx = [int(x) for l in L if l.startswith('IDX') for x in l.split()[1:]]
        self.assertEqual(idx, [0, 1, 2, 6, 7, 8, 3, 4, 5])
        self.assertIn('POINT_COUNTS 9 0 0 9', L); self.assertLess(L.index('IDX 5'), L.index('ATTR_LOD 0 1000'))

    def test_a_lamp_alone_keeps_one_batch(self):
        import numpy as np
        L = R._brighten(self.OBJ, np.array([True] * 3), True)
        self.assertEqual(L[6], f'GLOBAL_luminance {R.MAST_LENS_NITS}'); self.assertEqual([l for l in L if l.startswith('TRIS')], ['TRIS 0 9'])
        self.assertIsNone(R._brighten(L, np.array([True] * 3), True))          # never twice


class SeatTest(unittest.TestCase):
    def _pack(self, y):
        d = Path(tempfile.mkdtemp()); (d / 'objects').mkdir()
        (d / 'objects' / 'm_mesh.obj').write_text(BOX)
        (d / 'objects' / 'm_lights.obj').write_text(LIGHTS.format(y=y))
        (d / 'msfs2xp_placements.csv').write_text('model,final_parts\nm,m_mesh@+0.00 m_lights@+0.00\n')
        return d

    def test_light_below_lamp_moves_onto_it(self):
        d = self._pack(19.4)
        self.assertEqual(R._seat_lights_in_fixtures(d, d / 'objects'), (2, 0))
        t = (d / 'objects' / 'm_lights.obj').read_text()
        self.assertEqual(t.count(' 19.95000 '), 2)          # spill and glow 5 cm under the lens

    def test_light_on_lamp_stays(self):
        d = self._pack(19.9)
        self.assertEqual(R._seat_lights_in_fixtures(d, d / 'objects'), (0, 0))

    def test_glow_with_no_fixture_goes_and_spill_stays(self):
        d = self._pack(17.0)
        self.assertEqual(R._seat_lights_in_fixtures(d, d / 'objects'), (0, 1))
        t = (d / 'objects' / 'm_lights.obj').read_text()
        self.assertIn('spot_params_sp_pm 0 17.0 0', t); self.assertNotIn('spot_params_bb_pm', t)

    def test_glow_without_a_spill_is_seated(self):          # its flood was merged into a neighbour
        d = self._pack(19.4); p = d / 'objects' / 'm_lights.obj'
        p.write_text('\n'.join(l for l in p.read_text().split('\n') if '_sp_pm' not in l))
        self.assertEqual(R._seat_lights_in_fixtures(d, d / 'objects'), (1, 0))

    def test_glow_moves_onto_a_neighbouring_model(self):
        # the light model at heading 90, its lamp 10 m along local x = 10 m south; a canopy model stands exactly there
        d = self._pack(17.0); o = d / 'objects'
        (o / 'm_lights.obj').write_text(LIGHTS.format(y=17.0).replace('pm 0 17.0 0', 'pm 10 17.0 0'))
        (o / 'c_mesh.obj').write_text(BOX.replace(' 20 -0.5', ' 17.5 -0.5').replace('0.5 20 0.5', '0.5 18 0.5'))
        for dlat, want in ((-10 / 111412, (1, 0)), (10 / 111412, (0, 1))):
            (o / 'm_lights.obj').write_text(LIGHTS.format(y=17.0).replace('pm 0 17.0 0', 'pm 10 17.0 0'))
            (d / 'msfs2xp_placements.csv').write_text('model,lat,lon,heading,final_parts\nm,46,6,90,m_mesh@+0.00 m_lights@+0.00\n'
                                                      f'c,{46 + dlat:.8f},6,0,c_mesh@+0.00\n')
            self.assertEqual(R._seat_lights_in_fixtures(d, o), want)
            if want[0]:
                w = next(l for l in (o / 'm_lights.obj').read_text().split('\n') if 'bb_pm' in l).split()
                self.assertAlmostEqual(float(w[2]), 10, delta=.6); self.assertAlmostEqual(float(w[4]), 0, delta=.6)
                self.assertGreater(float(w[3]), 17.3)

    def test_second_copy_of_a_masts_lamp_goes_with_its_spill(self):
        # a mast with its own lamp, and a terminal 30 m away that repeats that light 1.5 m off it
        d = self._pack(19.9); o = d / 'objects'
        (o / 't_mesh.obj').write_text(BOX); (o / 't_lights.obj').write_text(LIGHTS.format(y=19.0).replace('pm 0 19.0 0', 'pm 31.5 19.0 0'))
        (d / 'msfs2xp_placements.csv').write_text('model,lat,lon,heading,final_parts\nm,46,6,0,m_mesh@+0.00 m_lights@+0.00\n'
                                                  f't,46,{6 - 30 / (111320 * 0.69466):.8f},0,t_mesh@+0.00 t_lights@+0.00\n')
        self.assertEqual(R._seat_lights_in_fixtures(d, o), (0, 1))
        self.assertNotIn('spot_params', (o / 't_lights.obj').read_text())
        self.assertEqual((o / 'm_lights.obj').read_text().count('spot_params'), 2)

    def test_lights_placed_by_themselves_beside_a_mast_go(self):
        d = self._pack(19.9); o = d / 'objects'
        (o / 'r_lights_Lrest.obj').write_text(LIGHTS.format(y=19.0).replace('pm 0 19.0 0', 'pm 1.5 19.0 0'))
        (d / 'msfs2xp_placements.csv').write_text('model,lat,lon,heading,final_parts\nm,46,6,0,m_mesh@+0.00 m_lights@+0.00\n'
                                                  'r,46,6,0,r_lights_Lrest@+0.00\n')
        self.assertEqual(R._seat_lights_in_fixtures(d, o), (0, 1))
        self.assertNotIn('spot_params', (o / 'r_lights_Lrest.obj').read_text())

    def test_every_split_lights_piece_is_seen(self):        # a big model's lights are split into _L0, _L1, ... and _Lrest
        for tail in ('_L0', '_L12', '_Lrest'):
            d = self._pack(17.0); o = d / 'objects'; (o / 'm_lights.obj').rename(o / f'm_lights{tail}.obj')
            (d / 'msfs2xp_placements.csv').write_text(f'model,final_parts\nm,m_mesh@+0.00 m_lights{tail}@+0.00\n')
            self.assertEqual(R._seat_lights_in_fixtures(d, o), (0, 1), tail)


if __name__ == '__main__':
    unittest.main()
