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

    def test_glow_on_a_neighbouring_model_stays(self):
        # the light model at heading 90, its lamp 10 m along local x = 10 m south; a canopy model stands exactly there
        d = self._pack(17.0); o = d / 'objects'
        (o / 'm_lights.obj').write_text(LIGHTS.format(y=17.0).replace('pm 0 17.0 0', 'pm 10 17.0 0'))
        (o / 'c_mesh.obj').write_text(BOX.replace(' 20 -0.5', ' 17.5 -0.5').replace('0.5 20 0.5', '0.5 18 0.5'))
        for dlat, want in ((-10 / 111200, (0, 0)), (10 / 111200, (0, 1))):
            (o / 'm_lights.obj').write_text(LIGHTS.format(y=17.0).replace('pm 0 17.0 0', 'pm 10 17.0 0'))
            (d / 'msfs2xp_placements.csv').write_text('model,lat,lon,heading,final_parts\nm,46,6,90,m_mesh@+0.00 m_lights@+0.00\n'
                                                      f'c,{46 + dlat:.8f},6,0,c_mesh@+0.00\n')
            self.assertEqual(R._seat_lights_in_fixtures(d, o), want)


if __name__ == '__main__':
    unittest.main()
