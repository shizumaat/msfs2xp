"""Coarse walls get X-Plane's fine grain at one size in metres."""
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

import close_detail as C


def wall(w, h, u=1.0):
    q = ((0, 0, 0, 0), (w, 0, u, 0), (w, h, u, 1), (0, h, 0, 1))
    return (['I', '800', 'OBJ', 'TEXTURE ../textures/a.png', 'POINT_COUNTS 4 0 0 6'] + [f'VT {x} {y} 0 0 0 1 {s} {t}' for x, y, s, t in q]
            + ['IDX10 0 1 2 0 2 3', 'ATTR_no_blend 0.5', 'TRIS 0 6'])


class Close(unittest.TestCase):
    def test_scale(self):
        self.assertAlmostEqual(C.scale_of(wall(20, 20), 512), 8.0)
        self.assertIsNone(C.scale_of(wall(20, 20), 4096)); self.assertIsNone(C.scale_of(wall(3, 3), 64))

    def test_grain(self):
        a = np.asarray(C.grain()).astype(float)
        self.assertLess(abs(a.mean() - 127.5), 1); self.assertLess(abs(a.std() - 8), 1)
        self.assertLess(np.abs(a[:, 0] - a[:, -1]).mean(), 1.5 * np.abs(a[:, 0] - a[:, 1]).mean())

    def test_files(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d); (d / 'objects').mkdir(); (d / 'textures').mkdir(); Image.new('RGB', (512, 512)).save(d / 'textures/a.png')
            t = '\n'.join(wall(20, 20)) + '\n'
            for n, b in (('hall', t), ('A320', t), ('fence', t.replace('0.5', '0.500'))):
                (d / f'objects/{n}.obj').write_text(b)
            self.assertEqual(C.apply(d, log=lambda *a: None), 1)
            L = (d / 'objects/hall.obj').read_text().splitlines()
            self.assertEqual(L[4].split(), ['DECAL_PARAMS', '8.00'] + ['0'] * 12 + ['0.7', '../textures/' + C.NAME])
            self.assertTrue((d / 'textures' / C.NAME).exists()); self.assertEqual(C.apply(d, log=lambda *a: None), 0)


if __name__ == '__main__':
    unittest.main()
