"""KSLC at night (owner 2026-12-21): lamps of a split building on no fixture, and glass the package calls 'GL'."""
import importlib
import tempfile
import unittest
from pathlib import Path

import xp_rules as X
C = importlib.import_module('mesh_convert.convert')
H = '0' * 32
OBJ = 'I\n800\nOBJ\n\nTEXTURE\n\nPOINT_COUNTS 0 0 0 0\n\n'


class SplitLights(unittest.TestCase):
    def test_names(self):
        with tempfile.TemporaryDirectory() as d:
            for n in ('_lights', '_lights_s1200', '_lights_L02', '_lights_s1200_L02', '_lights_s1200_Lrest', '_lights_L02_s1200'):
                (Path(d) / f'm{n}.obj').write_text(OBJ); self.assertTrue(X._is_lights(Path(d), 'm' + n), n)
            self.assertFalse(X._is_lights(Path(d), 'm_lights_kslcGL'))

    def test_glow_on_no_fixture_goes_and_its_light_stays(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d); o = d / 'objects'; o.mkdir(); lamp = f'm_{H}_lights_s1200_Lrest'; wall = f'm_{H}_wall_s1200_b02'
            (o / f'{wall}.obj').write_text('I\n800\nOBJ\n\nTEXTURE\n\nPOINT_COUNTS 3 0 0 3\n\nVT 0 0 0 0 0 1 0 0\nVT 9 0 0 0 0 1 0 0\n'
                                           'VT 0 9 0 0 0 1 0 0\n\nIDX 0\nIDX 1\nIDX 2\n\nTRIS 0 3\n')
            (o / f'{lamp}.obj').write_text(OBJ + 'LIGHT_PARAM spot_params_sp_pm 0 30 0 1 .96 .46 9000cd 60 0 -1 0 .5\n'
                                           'LIGHT_PARAM spot_params_bb_pm 0 30 0 1 .96 .46 3000cd 0 -1 0 .5\n')
            (d / 'msfs2xp_placements.csv').write_text(f'lat,lon,heading,final_parts\n40.7,-111.9,0,{wall}@0\n40.7,-111.9,0,{lamp}@0\n')
            self.assertEqual(X._seat_lights_in_fixtures(d, o)[1], 1)
            s = (o / f'{lamp}.obj').read_text()
            self.assertIn('spot_params_sp_pm', s); self.assertNotIn('spot_params_bb_pm', s)


class FloatingLamps(unittest.TestCase):
    def run_it(self, wall, y=30):
        """a building's lamp at (0, y, 0) beside the triangles of wall -> its lines left"""
        with tempfile.TemporaryDirectory() as d:
            d = Path(d); o = d / 'objects'; o.mkdir(); lamp, w = f'm_{H}_lights', f'm_{H}_wall'
            (o / f'{w}.obj').write_text(f'I\n800\nOBJ\n\nTEXTURE\n\nPOINT_COUNTS {len(wall)} 0 0 {len(wall)}\n\n'
                                        + ''.join('VT %g %g %g 0 0 1 0 0\n' % v for v in wall) + '\n'
                                        + ''.join(f'IDX {i}\n' for i in range(len(wall))) + f'\nTRIS 0 {len(wall)}\n')
            (o / f'{lamp}.obj').write_text(OBJ + f'LIGHT_PARAM spot_params_sp_pm 0 {y} 0 1 .96 .46 1 90000cd 0 -1 0 .26\n'
                                           f'LIGHT_PARAM spot_params_bb_pm 0 {y} 0 1 .96 .46 3000cd 0 -1 0 .5\n')
            (d / 'msfs2xp_placements.csv').write_text(f'lat,lon,heading,final_parts\n40.7,-111.9,30,{w}@0 {lamp}@0\n')
            n = X._drop_floating_lamps(d, o, X._placed_shapes(d, o))
            left = (o / f'{lamp}.obj').read_text().count('LIGHT_PARAM'); self.assertEqual(left, 0 if n else 2)
            return n

    def test_over_the_apron_goes(self):
        self.assertEqual(self.run_it([(40, 0, 0), (90, 0, 0), (40, 20, 5)]), 1)

    def test_on_a_wall_or_under_a_roof_or_low_stays(self):
        self.assertEqual(self.run_it([(1, 0, -40), (1, 0, 40), (1, 60, 0)]), 0)
        self.assertEqual(self.run_it([(-60, 40, -60), (60, 40, -60), (0, 41, 90)]), 0)
        self.assertEqual(self.run_it([(40, 0, 0), (90, 0, 0), (40, 20, 5)], y=8), 0)

    def test_a_masts_own_flood_stays(self):
        self.assertEqual(self.run_it([(12, 0, 0), (13, 0, 0), (12, 25, 1)]), 0)


class ShortNamedGlass(unittest.TestCase):
    def test_names(self):
        def m(n, mode='BLEND', a=.98): return {'name': n, 'alphaMode': mode, 'pbrMetallicRoughness': {'baseColorFactor': [1, 1, 1, a]}}
        for n in ('kslcGL', 'kslcGLcolr', 'kslcGL_Bconc', 'pacvandelvryGL.png', 'GL'): self.assertTrue(C.is_short_named_glass(m(n)), n)
        for n in ('GLOBE', 'glTFValidator', 'kslcolympeak', 'SIGLOGO'): self.assertFalse(C.is_short_named_glass(m(n)), n)
        self.assertFalse(C.is_short_named_glass(m('kslcGL', 'MASK'))); self.assertFalse(C.is_short_named_glass(m('kslcGL', a=1)))


if __name__ == '__main__':
    unittest.main()
