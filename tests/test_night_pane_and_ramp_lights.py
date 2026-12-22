"""Night glass keeps a thin pane of the author's tint; ramp lamps are set to the light an aircraft stand needs."""
import os, sys, tempfile, unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import xp_rules as x

PANE = ['I', '800', 'OBJ', '', 'TEXTURE g.png', 'POINT_COUNTS 3 0 0 3', 'VT 0 0 5 0 0 1 0 0', 'VT 1 0 5 0 0 1 0 0', 'VT 0 1 5 0 0 1 0 0',
        'IDX 0', 'IDX 1', 'IDX 2', 'TRIS 0 3']


class NightPane(unittest.TestCase):
    def test_clearer_than_by_day_but_never_gone(self):
        for look in ((56, 64, 64, 232), (80, 88, 88, 128), (81, 89, 97, 77)):
            r = x._night_rgba(look)
            self.assertEqual(r[:3], look[:3])
            self.assertTrue(x.NIGHT_ALPHA[0] <= r[3] <= min(x.NIGHT_ALPHA[1], look[3] / 3), (look, r))

    def test_each_pane_gets_a_dark_inside_and_a_tinted_outside(self):
        L, n = x._inner_panes(x._glass_obj(PANE)[0], (0.0, 0.0))
        self.assertEqual(n, 1)
        V = [[float(a) for a in l.split()[1:]] for l in L if l.startswith('VT ')]
        uv = {round(v[6], 4): v[5] for v in V[3:]}
        self.assertEqual(uv, {round(x.INNER_UV[0], 4): -1.0, round(x.NIGHT_UV[0], 4): 1.0})     # opposite ways, culled


class RampLights(unittest.TestCase):
    def run_pack(self, cd, stand='1300 40.0 -111.0 0.00 gate jets A1\n1301 C airline\n'):
        d = Path(tempfile.mkdtemp()); (d / 'Earth nav data').mkdir(); (d / 'objects').mkdir()
        (d / 'Earth nav data' / 'apt.dat').write_text(stand)
        (d / 'objects' / 'mast.obj').write_text(f'I\n800\nOBJ\n\nLIGHT_PARAM spot_params_sp_pm 0 25 0 1 1 1 1 {cd}cd 0 -0.8 0.6 0.3\n')
        (d / 'msfs2xp_placements.csv').write_text('lat,lon,heading,final_parts\n40.00015,-111.0,0,mast@0.0\n')
        r = x._light_stands(d, d / 'objects')
        return r, (d / 'objects' / 'mast.obj').read_text()

    def test_a_dim_stand_is_raised_and_a_glaring_one_lowered(self):
        for cd in (8000, 150000):
            r, _ = self.run_pack(cd)
            self.assertEqual((r[0], r[2], r[4]), (1, 0, 1), (cd, r))
        lo, hi = (int(self.run_pack(c)[1].split('cd')[0].split()[-1]) for c in (8000, 150000))
        self.assertGreater(lo, 8000); self.assertLess(hi, 150000)

    def test_no_stand_no_change(self):
        self.assertEqual(self.run_pack(8000, '')[0][4], 0)


class LightShafts(unittest.TestCase):
    def left(self, alpha, tall):
        from PIL import Image
        d = Path(tempfile.mkdtemp()); (d / 'o').mkdir(); (d / 't').mkdir()
        Image.new('RGBA', (8, 8), (150, 150, 150, alpha)).save(d / 't' / 'a.png')
        (d / 'o' / 'm.obj').write_text('\n'.join(['I', '800', 'OBJ', '', 'TEXTURE ../textures/a.png', 'TEXTURE_LIT ../textures/b.png',
            'POINT_COUNTS 3 0 0 3', 'VT 0 0 0 0 1 0 0 0', f'VT {tall} 0 0 0 1 0 0 0', f'VT 0 {tall} 0 0 1 0 0 0', 'IDX 0', 'IDX 1', 'IDX 2',
            'ATTR_blend', 'TRIS 0 3']))
        x._drop_light_shafts(d / 'o', d / 't'); return 'TRIS' in (d / 'o' / 'm.obj').read_text()

    def test_only_big_faint_glowing_meshes_go(self):
        self.assertFalse(self.left(12, 20)); self.assertTrue(self.left(12, 1)); self.assertTrue(self.left(200, 20))


if __name__ == '__main__':
    unittest.main()
