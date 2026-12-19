"""A package's vegetation polygons as X-Plane forests."""
import unittest
from unittest import mock
from pathlib import Path
import tempfile

import default_forests
import msfs_terraform
import package_forests as F

SQ = [(45.0, 7.0), (45.0, 7.001), (45.001, 7.001), (45.001, 7.0)]       # counter-clockwise, 78.8 m x 111.1 m
NEAR = {'lib/g8/shrb_wrm_sdry.for': 90, 'lib/g8/broad_wrm_sdry.for': 50, 'lib/g8/coni_wrm_sdry.for': 5}


def feat(points=SQ, bits=16, **props):
    return dict(kind='polygon', points=list(points), bits=bits, heights=[], props=props)


class Forests(unittest.TestCase):
    def polygons(self, feats):
        calls = []

        def decode(path, unit_bits=23):
            calls.append(unit_bits)
            return feats
        with tempfile.TemporaryDirectory() as td, mock.patch.object(msfs_terraform, 'decode', decode):
            (Path(td) / 'a.BGL').write_bytes(b'')
            return F.polygons(td), calls

    def test_planted_and_cleared(self):
        (keep, gone), calls = self.polygons([feat(VegetationDensity=31, VegetationScale=127), feat(VegetationDensity=0),
                                             feat(VegetationScale=0), feat(Layer=3)])
        self.assertEqual((len(keep), len(gone)), (1, 2))
        self.assertEqual(calls, [23, 15])

    def test_wide_coordinates_keep_their_unit(self):
        _, calls = self.polygons([feat(bits=23, VegetationDensity=31)])
        self.assertEqual(calls, [23])

    def test_upper_layer_clears(self):
        (keep, _), _ = self.polygons([feat(VegetationDensity=31, Layer=1), feat(VegetationDensity=0, Layer=2)])
        self.assertEqual(keep, [])
        (keep, _), _ = self.polygons([feat(VegetationDensity=31, Layer=2), feat(VegetationDensity=0, Layer=1)])
        self.assertEqual(len(keep), 1)

    def test_species(self):
        self.assertEqual(F.species('', NEAR), 'lib/g8/broad_wrm_sdry.for')
        self.assertEqual(F.species('Conifer_Cold_2024', NEAR), 'lib/g8/coni_wrm_sdry.for')
        self.assertEqual(F.species('Scrub_Instead_Of_Trees', NEAR), 'lib/g8/shrb_wrm_sdry.for')
        self.assertEqual(F.species('', {}), 'lib/g8/mixed_tmp_wet.for')

    def test_density_and_winding(self):
        a, b, c = F.forests([feat(VegetationDensity=31), feat(list(reversed(SQ)) + [SQ[-1]], VegetationDensity=16),
                             feat(VegetationDensity=62)], NEAR)
        self.assertEqual((a[1], b[1], c[1]), (255, 132, 255))
        self.assertEqual(a[2], SQ)
        self.assertEqual(len(b[2]), 4)
        i = b[2].index(SQ[0])
        self.assertEqual(b[2][i:] + b[2][:i], SQ)

    def test_area(self):
        self.assertAlmostEqual(F.area_m2(SQ), 8760, delta=60)

    def test_command_walk(self):
        cmds = bytes([1, 2, 0, 4, 7, 0, 13, 255, 0, 5, 0, 9, 0, 14, 200, 0, 2, 2, 1, 0, 2, 0, 3, 1, 1, 0, 2, 0, 5, 1, 0, 0, 0, 13, 9, 0, 8, 0, 11, 0])
        with self.assertRaises(ValueError):
            list(default_forests._walk(bytes([99])))
        self.assertEqual(list(default_forests._walk(cmds[:13])), [(2, 7, 5)])


if __name__ == '__main__':
    unittest.main()
