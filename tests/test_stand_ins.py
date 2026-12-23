import sys
import unittest
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import ground_materials as gm
from mesh_convert import stand_ins, xp_materials


class TestStandIns(unittest.TestCase):
    def setUp(self):
        xp_materials.use('/nowhere')                    # the drawn ones, as on a machine without X-Plane
        self.addCleanup(xp_materials.use, None)

    def test_kinds(self):
        for stem, pattern in (('microsoft_r_tile_metalsheets_01_albd', 'ribs12'), ('microsoft_r_tile_brickwall_01_albd', 'bricks12'),
                              ('microsoft_r_tile_widesteelprofiledsheet_01_albd', 'ribs12'), ('microsoft_r_decal_leakings_02_albd', 'clear'),
                              ('microsoft_r_decal_corrugatedmetal_01_albd', 'clear'), ('microsoft_r_asset_airportsdoors_01_albd', 'plain'),
                              ('microsoft_r_tile_metalrooftiles_01_albd', 'ribs8'), ('microsoft_r_tile_grass_03_albd', 'grain'),
                              ('microsoft_r_trim_glasswindows_04_albd', 'plain'), ('something_else', 'plain')):
            self.assertEqual(stand_ins.kind(stem)[0], pattern, stem)

    def test_every_pattern_draws_in_its_colour(self):
        for words, pattern, colour, relief in stand_ins.KINDS:
            stem = words.split('|')[0].replace('$', '')
            im = np.asarray(stand_ins.colour(stem)); self.assertEqual(im.shape[2], 4)
            p, c, r = stand_ins.kind(stem); n = stand_ins.normal(stem)
            self.assertEqual(n is None, not r)
            if p != 'clear' and stand_ins.real(stem) is None:
                self.assertLess(np.abs(im[..., :3].mean((0, 1)) - c).max(), 14, stem)
            if n is not None:
                self.assertGreater(np.asarray(n)[..., 2].mean(), 170, stem)

    def test_decals_are_see_through(self):
        a = np.asarray(stand_ins.colour('microsoft_decal_dirt_02_albd'))[..., 3]
        self.assertLess(a.max(), 110); self.assertEqual(a.min(), 0)

    def test_colour_and_normal_share_a_pattern(self):
        self.assertEqual(stand_ins._family('microsoft_r_tile_metalsheets_01_albd'), stand_ins._family('microsoft_r_tile_metalsheets_01_norm'))


class TestEarth(unittest.TestCase):
    def kind(self, guid, rgb, a=255):
        return gm.classify(NS(material=guid, tint=(rgb[2], rgb[1], rgb[0], a)), {}, {})[0]

    def test_ground(self):
        other = 'ffffffff-0000'
        for guid, rgb, want in (('63f42c85-x', (92, 93, 65), 'earth'), ('63f42c85-x', (0, 0, 0), 'earth'), ('add9714a-x', (86, 79, 61), 'earth'),
                                ('add9714a-x', (112, 106, 94), 'pavement'), (other, (87, 89, 54), 'earth'), (other, (79, 110, 112), 'decal'),
                                (other, (82, 99, 115), 'pavement'), (other, (147, 110, 55), 'pavement'), (other, (168, 124, 55), 'decal'),
                                (other, (105, 90, 74), 'pavement'), ('253c5a3c-x', (118, 92, 78), 'earth'), ('253c5a3c-x', (103, 103, 103), 'pavement'), ('253c5a3c-x', (112, 95, 83), 'pavement'), (other, (16, 113, 107), 'decal'), (other, (156, 60, 60), 'decal')):
            self.assertEqual(self.kind(guid, rgb), want, (guid, rgb))

    def test_grass_over_pavement_is_grass(self):
        def sq(guid, s, pr, rgb=(60, 60, 60)):
            return NS(material=guid, tint=(*rgb[::-1], 255), priority=pr, vertices=[(0, 0), (0, s), (s, s), (s, 0)], triangles=[(0, 1, 2), (0, 2, 3)])
        base, road, bed = sq('63f42c85-x', 9., -20), sq('ffffffff-0', 3., 0), sq('63f42c85-x', 1., 1)
        f = gm.apron_surface_fn([base, road, bed], {})
        self.assertEqual([f(base), f(bed)], [gm.TRANSPARENT, gm.GRASS]); self.assertEqual(f(sq('63f42c85-x', 1., 1, (0, 0, 0))), gm.GRASS); self.assertIn(f(road), (1, 27, 31, 35))

    def test_brown_bed_over_pavement_is_dirt_and_free_of_the_layers_below_it(self):
        import ground_wash as gw
        k = 1e-4                                                      # degrees: beds of 11 m

        def sq(guid, a, b, pr, rgb, opacity=255):
            return NS(material=guid, tint=(*rgb[::-1], 255), priority=pr, opacity=opacity, fade_m=0.0, stretched=False, tiling_m=25.0, rotation=0.0,
                      vertices=[(a, a), (a, b), (b, b), (b, a)], triangles=[(0, 1, 2), (0, 2, 3)])
        road, wash = sq('ffffffff-0', k, 9 * k, 0, (60, 60, 60)), sq('ffffffff-1', k, 9 * k, 1, (104, 108, 110), 140)
        bed, late = sq('253c5a3c-x', 3 * k, 4 * k, 2, (118, 92, 78)), sq('ffffffff-1', 6 * k, 7 * k, 3, (104, 108, 110), 140)
        A = [road, wash, bed, late]; kinds = gw.split(A, {})
        self.assertEqual({id(wash), id(late)}, set(kinds)); self.assertEqual(gm.apron_surface_fn(A, {}, kinds)(bed), gm.DIRT)
        import tempfile
        from pathlib import Path
        from PIL import Image
        with tempfile.TemporaryDirectory() as d:
            (Path(d) / 't').mkdir(); (Path(d) / 'p').mkdir(); gw.polygons(A, {}, kinds, Path(d) / 't', Path(d) / 'p')
            im = Image.open(Path(d) / 't' / 'ground_layer_+00+000_0_0.png'); at = lambda v: im.getpixel((round(v * 111000 / gw.RES), gw.PX - 1 - round(v * 111000 / gw.RES)))[3]
            self.assertEqual(at(3.5 * k), 0); self.assertGreater(at(5 * k), 100)


if __name__ == '__main__':
    unittest.main()
