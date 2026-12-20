"""Repeated objects set their material once, in the header."""
import tempfile
import unittest
from pathlib import Path

import repeat_draw as R
import terrain_fit as T

HEAD = ['I', '800', 'OBJ', 'TEXTURE a.png', 'POINT_COUNTS 3 0 0 3', 'VT 0 0 0 0 1 0 0 0', 'IDX 0']


class Repeat(unittest.TestCase):
    def test_header(self):
        out = R.rewrite(HEAD + ['ATTR_LOD 0 500', 'ATTR_no_blend 0.5', 'ATTR_shiny_rat 1.00', 'TRIS 0 3'])
        self.assertEqual(out[4:7], ['GLOBAL_no_blend 0.5', 'GLOBAL_specular 1.00', 'POINT_COUNTS 3 0 0 3'])
        self.assertEqual(out[-2:], ['ATTR_LOD 0 500', 'TRIS 0 3'])

    def test_left_alone(self):
        for body in (['ATTR_no_blend 0.5', 'TRIS 0 3', 'ATTR_hard', 'TRIS 0 3'], ['ATTR_no_cull', 'TRIS 0 3'], ['TRIS 0 3'],
                     ['ATTR_no_blend 0.5', 'ATTR_draped', 'TRIS 0 3'], ['ATTR_no_blend 0.5', 'TRIS 0 3', 'LIGHT_PARAM x 0 0 0'],
                     ['ANIM_begin', 'ATTR_no_blend 0.5', 'TRIS 0 3', 'ANIM_end']):
            self.assertIsNone(R.rewrite(HEAD + body), body)

    def test_only_repeated(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d); (d / 'objects').mkdir()
            for n in 'ab':
                (d / f'objects/{n}.obj').write_text('\n'.join(HEAD + ['ATTR_no_blend 0.5', 'TRIS 0 3']) + '\n')
            (d / 'msfs2xp_placements.csv').write_text('model,final_parts\nm,a@+0.00 b@+0.00\nm,a@+0.10\n')
            self.assertEqual(R.apply(d, R.placed(d), log=lambda *a: None), (1, 2))
            self.assertIn('GLOBAL_no_blend 0.5', (d / 'objects/a.obj').read_text())
            self.assertIn('ATTR_no_blend 0.5', (d / 'objects/b.obj').read_text())

    def test_fade_and_tint(self):
        cube = HEAD[:4] + ['POINT_COUNTS 2 0 0 3', 'VT 0 0 0 0 1 0 0 0', 'VT 3 0 4 0 1 0 0 0', 'IDX 0']
        end = ['ATTR_no_blend 0.5', 'TRIS 0 3']
        self.assertEqual(R.fade(cube + end)[-3:], ['ATTR_LOD 0 3330', *end])
        self.assertIsNone(R.fade(cube + ['ATTR_LOD 0 900'] + end)); self.assertIsNone(R.fade(cube + ['ATTR_LOD 4000 9000'] + end))
        self.assertIn('ATTR_LOD 400 3330', R.fade(cube + ['ATTR_LOD 0 400', 'ATTR_LOD 400 100000'] + end))
        self.assertIn('ATTR_LOD 483.65 3330', R.fade(cube + ['ATTR_LOD 0 483.65', 'ATTR_LOD 483.65 100000'] + end))   # no gap: KMRY
        self.assertIsNone(R.fade(cube + end + ['LIGHT_PARAM x 0 0 0']))
        for n, w in (('MK_LIRF_GSE_Tug_01_ab.obj', 1), ('MK_LIRF_Car_Set_13.obj', 1), ('Terminal_cargo_.obj', 1), ('Carpet_1.obj', 0),
                     ('Escarpment.obj', 0)):
            self.assertEqual(bool(R.VARIED_RE.search(n)), bool(w), n)

    def test_slack(self):
        e = lambda w, h: {'x0': 0, 'x1': w, 'z0': 0, 'z1': 0, 'rigid': (0, h)}
        self.assertEqual([T._slack(e(*a), d) for a, d in (((2, 9), False), ((2, .1), False), ((40, 9), False), ((2, 9), True))],
                         [.04, .01, .01, .01])


if __name__ == '__main__':
    unittest.main()
