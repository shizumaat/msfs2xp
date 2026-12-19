"""A wall's second, tiling texture is blended into its own."""
import unittest

import numpy as np
from PIL import Image

from mesh_convert import detail_bake as D

SAME = lambda x: x


class Detail(unittest.TestCase):
    def test_layout(self):
        self.assertEqual([D.layout(s, 2048) for s in (1.0, .475, .826, .43, .559)], [(1, 1), (2, 1), (2, 2), (2, 1), (2, 1)])

    def test_blend(self):
        base = np.full((8, 8, 4), 200, np.uint8); base[..., 3] = 255; base[0] = 10
        over = np.zeros((8, 8, 4), np.uint8); over[:, 4:, 3] = 128
        out, k = D.blend(base, over, .5, SAME, SAME)
        self.assertEqual((k, out.shape), (2, (16, 16, 4)))
        self.assertEqual(out[5, 0, 0], 200); self.assertLess(abs(int(out[5, 15, 0]) - 100), 2); self.assertEqual(out[8, 0, 0], 10)
        self.assertEqual(D.repeat(Image.new("RGB", (4, 2)), 2).size, (8, 4))

    def test_wanted(self):
        d = {"detailColorTexture": {"index": 0}, "UVScale": .5}; m = {"pbrMetallicRoughness": {"baseColorTexture": {"index": 1}}}
        f = lambda e, **k: D.wanted(dict(m, extensions={"ASOBO_material_detail_map": e}, **k))
        self.assertTrue(f(d)); self.assertIsNone(f(dict(d, UVScale=15))); self.assertIsNone(f(dict(d, blendMaskTexture={"index": 2})))
        self.assertIsNone(f(d, alphaMode="BLEND")); self.assertIsNone(D.wanted(m))


if __name__ == "__main__":
    unittest.main()
