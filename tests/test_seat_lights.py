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
        self.assertEqual(R._seat_lights_in_fixtures(d, d / 'objects'), 1)
        t = (d / 'objects' / 'm_lights.obj').read_text()
        self.assertEqual(t.count(' 19.95000 '), 2)          # spill and glow 5 cm under the lens

    def test_light_on_lamp_or_far_away_stays(self):
        for y in (19.9, 17.0):
            d = self._pack(y)
            self.assertEqual(R._seat_lights_in_fixtures(d, d / 'objects'), 0)


if __name__ == '__main__':
    unittest.main()
