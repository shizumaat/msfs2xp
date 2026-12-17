"""Panes two glass objects of one model both draw are kept once (CYYC Glass_Main / Glass_Main_Interior flicker)."""
import tempfile, unittest
from pathlib import Path
import xp_rules

H = '0123456789abcdef0123456789abcdef'


def _obj(quads):
    V, I = [], []
    for (x0, y0, x1, y1, z) in quads:
        b = len(V)
        V += [(x0, y0, z), (x1, y0, z), (x1, y1, z), (x0, y1, z)]
        I += [b, b + 1, b + 2, b, b + 2, b + 3]
    L = ['I', '800', 'OBJ', '', 'TEXTURE ../textures/glass.png', f'POINT_COUNTS {len(V)} 0 0 {len(I)}']
    L += ['VT %.3f %.3f %.3f 0 0 1 0 0' % v for v in V]
    L += ['IDX ' + str(i) for i in I]
    L += ['ATTR_blend', f'TRIS 0 {len(I)}']
    return L


class GlassOverlapTest(unittest.TestCase):
    def test_interior_twin_dropped_rest_kept(self):
        d = Path(tempfile.mkdtemp())
        ext = d / f'Term_{H}_Glass_Main.obj'
        inn = d / f'Term_{H}_Glass_Main_Interior.obj'
        files = {ext: _obj([(0, 0, 10, 5, 0)]),
                 inn: _obj([(0, 0, 10, 5, 0.01), (20, 0, 30, 5, 0)])}       # one pane 1 cm off the exterior, one of its own
        n = xp_rules._drop_glass_overlaps(files, print)
        self.assertEqual(n, 2)
        self.assertIn('TRIS 0 6', files[ext])
        self.assertIn('TRIS 0 6', files[inn])                                # its own pane stays
        _, spans, I = xp_rules._tris(files[inn])
        self.assertEqual(len(I), 6)

    def test_other_models_untouched(self):
        d = Path(tempfile.mkdtemp())
        a = d / f'A_{H}_Glass.obj'; b = d / f'B_{"1" * 32}_Glass.obj'
        files = {a: _obj([(0, 0, 10, 5, 0)]), b: _obj([(0, 0, 10, 5, 0)])}
        self.assertEqual(xp_rules._drop_glass_overlaps(files, print), 0)


if __name__ == '__main__':
    unittest.main()
