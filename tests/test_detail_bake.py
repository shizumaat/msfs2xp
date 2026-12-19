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
        self.assertTrue(f(d)); self.assertIsNone(f(dict(d, UVScale=50))); self.assertIsNone(f(dict(d, blendMaskTexture={"index": 2})))
        self.assertIsNone(f(d, alphaMode="BLEND")); self.assertIsNone(D.wanted(m))

    def test_layer(self):
        over = np.zeros((1, 2, 4), np.uint8); over[0, 1, 3] = 128
        g = D.grey(over, (120, 120, 120)); self.assertEqual(g[0, 0], 128); self.assertLess(abs(int(g[0, 1]) - 64), 2)
        self.assertEqual(D.line(.475, "a.png").split(), ["DECAL_PARAMS", "0.475"] + ["0"] * 12 + ["1", "../textures/a.png"])
        import pipeline, texture_budget
        self.assertEqual(texture_budget._TEXTURE_LINE.findall(D.line(.475, "a.png")), [("DECAL_PARAMS", "a.png")])
        self.assertEqual(pipeline._OBJ_TEXTURE_LINE_RE.findall("TEXTURE ../textures/b c.png\n" + D.line(2, "a.png")), ["b c.png", "a.png"])


if __name__ == "__main__":
    unittest.main()
