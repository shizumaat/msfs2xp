"""The stand-ins for MSFS's own textures: X-Plane's materials where it is installed, drawn ones where it isn't."""
import sys, tempfile, unittest
from pathlib import Path
from unittest import mock

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from mesh_convert import stand_ins as S, xp_materials as X


def _install(root):
    """an X-Plane with ribbed steel and its grain"""
    d = Path(root) / 'Resources' / 'default scenery'; a = d / 'airport scenery' / 'textures'; g = d / '1000 decals' / 'textures'
    a.mkdir(parents=True); g.mkdir(parents=True)
    u = np.arange(1024) / 12 * 2 * np.pi; rib = (150 + 60 * np.sin(u)).astype(np.uint8)
    Image.fromarray(np.dstack([np.broadcast_to(rib, (1024, 1024))] * 3)).save(a / 'hangars_5_ALB.png')
    Image.new('RGBA', (1024, 1024), (128, 128, 40, 90)).save(a / 'hangars_5_NML.png')
    Image.new('RGBA', (64, 64), (127, 127, 127, 127)).save(g / 'RGBA_paint_zinc_1.png')


class TestMaterials(unittest.TestCase):
    def tearDown(self):
        X.use(None)

    def test_ribs_meet_at_the_seam(self):
        with tempfile.TemporaryDirectory() as t:
            _install(t); X.use(t); rgb, xy, metal, gloss = X.tile('steel', 3.1)
            self.assertEqual(rgb.shape, (X.SIDE, X.SIDE, 3))
            step = np.abs(np.diff(rgb[..., 0], axis=1)).max()
            self.assertLessEqual(np.abs(rgb[:, 0, 0] - rgb[:, -1, 0]).max(), step * 1.5)
            self.assertAlmostEqual(float(metal.mean()), 40 / 255, 1); self.assertAlmostEqual(float(gloss.mean()), 90 / 255, 1)
            im = np.asarray(S.colour('microsoft_r_tile_widesteelprofiledsheet_01_albd'))
            self.assertEqual(im.shape[0], X.SIDE); self.assertTrue((abs(im[..., :3].mean((0, 1)) - (196, 198, 200)) < 6).all())
            self.assertIsNotNone(S.comp('microsoft_r_tile_widesteelprofiledsheet_01_comp'))

    def test_the_apps_xplane_comes_first(self):
        with tempfile.TemporaryDirectory() as t:
            a, b = Path(t) / 'a', Path(t) / 'b'; scen = lambda r: r / 'Resources' / 'default scenery'
            for r in (a, b):
                scen(r).mkdir(parents=True)
            with mock.patch('apt_dat.find_installed_xplane_root', return_value=a):
                with mock.patch.dict('os.environ', {'MSFS2XP_XPLANE_ROOT': str(b), X.FOUND: str(a)}):
                    self.assertEqual(X.find(), scen(b))
                with mock.patch.dict('os.environ', {'MSFS2XP_XPLANE_ROOT': str(Path(t) / 'gone'), X.FOUND: str(b)}):
                    self.assertEqual(X.find(), scen(b))
                with mock.patch.dict('os.environ', {'MSFS2XP_XPLANE_ROOT': '', X.FOUND: ''}):
                    self.assertEqual(X.find(), scen(a))

    def test_drawn_without_xplane(self):
        X.use('/nowhere')
        self.assertIsNone(X.tile('steel', 3.1)); self.assertIsNone(S.comp('microsoft_r_tile_metalsheets_01_comp'))
        self.assertEqual(S.colour('microsoft_r_tile_metalsheets_01_albd').size, (S.SIDE, S.SIDE))

    def test_stains_stay_see_through(self):
        for n in ('microsoft_r_decal_leakings_02_albd', 'microsoft_r_decal_roofgrunge_01_albd'):
            a = np.asarray(S.colour(n))[..., 3]
            self.assertLess(a.max(), 110); self.assertGreater((a == 0).mean(), .3); self.assertGreater(a.max(), 30)
        self.assertEqual(np.asarray(S.colour('microsoft_r_asset_sign_01_albd'))[..., 3].max(), 0)


if __name__ == '__main__':
    unittest.main()
