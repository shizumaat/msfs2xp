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
