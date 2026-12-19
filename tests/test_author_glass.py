"""Glass as the package authors it: solid stays solid, see-through takes its tint and opacity; gloss, metal, no shadow."""
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

import xp_rules as X
from mesh_convert import mesh_ir
import importlib
C = importlib.import_module('mesh_convert.convert')

UV = np.array([[.25, .5], [.3, .5], [.75, .5]])        # two on the left half, one on the right


def tex(d, left, right, name='t_glass77.png'):
    im = Image.new('RGBA', (64, 64), left); im.paste(right, (32, 0, 64, 64)); im.save(Path(d) / name)
    return Path(d) / name


class Glass(unittest.TestCase):
    def look(self, left, right):
        X._looks.clear()
        with tempfile.TemporaryDirectory() as d:
            return X.glass_look(tex(d, left, right), UV)

    def test_tint_and_opacity(self):
        self.assertEqual(self.look((40, 80, 100, 120), (9, 9, 9, 255)), (40, 80, 96, 120))

    def test_dark_tint_still_mirrors(self):
        self.assertEqual(self.look((40, 40, 40, 208), (9, 9, 9, 255)), (64, 64, 64, 208))

    def test_clear_glass_takes_the_kit_colour(self):
        self.assertEqual(self.look((255, 255, 255, 20), (9, 9, 9, 255))[3], X.ALPHA_MIN)
        self.assertEqual(self.look((255, 255, 255, 20), (9, 9, 9, 255))[:3], (80, 88, 96))

    def test_no_see_through_texel_is_solid(self):
        self.assertIsNone(self.look((40, 40, 40, 255), (9, 9, 9, 255)))

    def test_solid_glass_is_not_kit_glass(self):
        p = Path('m_00000000000000000000000000000000_Glass1.obj')
        self.assertFalse(X._is_glass(p, ['TEXTURE ../textures/glass1.dds', 'ATTR_no_blend 0.5']))
        self.assertTrue(X._is_glass(p, ['TEXTURE ../textures/glass1_flat.png', 'ATTR_blend']))

    def test_pack(self):
        """a solid and a see-through glass object through the whole pass"""
        body = ('POINT_COUNTS 3 0 0 3\n\nVT 0 5 0 0 0 1 .1 .5\nVT 4 5 0 0 0 1 .2 .5\nVT 0 9 0 0 0 1 .1 .6\n\nIDX 0\nIDX 1\nIDX 2\n\n')
        h = '0' * 32
        with tempfile.TemporaryDirectory() as d:
            d = Path(d); (d / 'objects').mkdir(); (d / 'textures').mkdir()
            tex(d / 'textures', (40, 80, 100, 120), (9, 9, 9, 255))
            Image.new('RGB', (8, 8), (30, 30, 30)).save(d / 'textures/solid.png')
            (d / f'objects/cargo_{h}_Glass1.obj').write_text('I\n800\nOBJ\n\nTEXTURE ../textures/solid.png\n' + body + 'ATTR_no_blend 0.5\nATTR_shiny_rat 1.00\nTRIS 0 3\n')
            (d / f'objects/cargo_{h}_GlassT.obj').write_text('I\n800\nOBJ\n\nTEXTURE ../textures/t_glass77.png\n' + body + 'ATTR_blend\nATTR_shiny_rat 1.0\nTRIS 0 3\n')
            X.apply(d, log=lambda *a: None)
            a, b = (d / f'objects/cargo_{h}_Glass1.obj').read_text(), (d / f'objects/cargo_{h}_GlassT.obj').read_text()
            self.assertIn('TEXTURE ../textures/solid.png', a); self.assertNotIn('ATTR_blend', a); self.assertNotIn('ANIM_hide', a)
            self.assertIn('TEXTURE ../textures/xpab_day_glass_28506078.png', b)
            self.assertEqual(Image.open(d / 'textures/xpab_day_glass_28506078.png').getpixel((5, 5)), (40, 80, 96, 120))


class Material(unittest.TestCase):
    def test_gloss_ratio(self):
        self.assertEqual(mesh_ir.shiny_rat(None), '0.5')
        self.assertEqual(mesh_ir.shiny_rat(None, True), '1.00')
        self.assertEqual(mesh_ir.shiny_rat(.25, True), '0.25')

    def test_flat_normal_only_for_maps_that_say_something(self):
        with tempfile.TemporaryDirectory() as d:
            Image.new('RGB', (2048, 2048), (255, 180, 0)).save(Path(d) / 'even.png')
            im = Image.new('RGB', (2048, 2048), (255, 180, 0)); im.paste((255, 20, 255), (0, 0, 1024, 2048)); im.save(Path(d) / 'mixed.png')
            self.assertIsNone(C.flat_normal_for(d, 'even.png', 1.0, 1.0))
            flat = C.flat_normal_for(d, 'mixed.png', 1.0, 1.0)
            self.assertEqual(flat, 'xpflat_1024x1024.png')
            a = np.asarray(Image.open(Path(d) / C.make_normal_metalness(d, flat, 'mixed.png', 1.0, 1.0)))
            self.assertEqual(a[5, 5].tolist(), [128, 128, 255, 235]); self.assertEqual(a[5, 1000].tolist(), [128, 128, 0, 75])

    def test_no_shadow(self):
        pos = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], float)
        with tempfile.TemporaryDirectory() as d:
            for flag in (True, False):
                mesh_ir.write_obj8(mesh_ir.MeshIR(name='a', positions=pos, normals=pos, uvs=pos[:, :2], indices=np.arange(3),
                                                  texture='t.png', no_shadow=flag), Path(d) / 'a.obj')
                self.assertEqual('ATTR_no_shadow\n' in (Path(d) / 'a.obj').read_text(), flag)


if __name__ == '__main__':
    unittest.main()
