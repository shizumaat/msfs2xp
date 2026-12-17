"""MSFS 2024 material-library ground textures ship as KTX2 (e.g. KMFR's MaterialLibs/*/Textures/*.PNG.KTX2, BC7): the
material ground decals must decode them with the pipeline's KTX2 decoder (Pillow cannot open KTX2), and one texture that
cannot be decoded draws its decal as a flat tint instead of failing the whole material ground."""
import tempfile
import unittest
from pathlib import Path

from PIL import Image

import ground_materials as gm
import pipeline as main
from tests.test_ktx2_dds_repackage import _build_fake_ktx2


class TestMaterialGroundKtx2(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())

    def test_ktx2_texture_becomes_png(self):
        src = self.tmp / 'MFR_GND1.PNG.KTX2'
        src.write_bytes(_build_fake_ktx2(main.VK_FORMAT_BC1_RGBA_UNORM_BLOCK, 8, 8, bytes(range(32))))   # 2x2 blocks of 8 bytes
        out_dir = self.tmp / 'tex'; out_dir.mkdir()
        done = set()
        name = gm._texture_png({'name': 'GND 1', 'texture': src}, out_dir, done)
        self.assertEqual(name, 'msfsmat_gnd_1.png')
        im = Image.open(out_dir / name)
        self.assertEqual((im.size, im.mode), ((8, 8), 'RGBA'))
        self.assertIn(name, done)

    def test_undecodable_texture_raises(self):
        src = self.tmp / 'BAD.PNG.KTX2'
        src.write_bytes(_build_fake_ktx2(9999, 8, 8, bytes(32)))          # a VkFormat the decoder does not know
        out_dir = self.tmp / 'tex'; out_dir.mkdir()
        with self.assertRaises(ValueError):
            gm._texture_png({'name': 'bad', 'texture': src}, out_dir, set())


if __name__ == '__main__':
    unittest.main()


class TestPolCachePerPack(unittest.TestCase):
    def test_second_pack_gets_its_own_pol(self):
        """one process building two packs (the app's engine): the second pack must get its .pol too"""
        import pol_writer
        a, b = Path(tempfile.mkdtemp()) / 'polygons', Path(tempfile.mkdtemp()) / 'polygons'
        self.assertEqual(pol_writer.write_pol_for_texture(a, 'msfsmat_x.png'), pol_writer.write_pol_for_texture(b, 'msfsmat_x.png'))
        self.assertTrue((a / 'msfsmat_x.pol').is_file())
        self.assertTrue((b / 'msfsmat_x.pol').is_file())
