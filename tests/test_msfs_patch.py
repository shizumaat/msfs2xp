"""The MSFS ground as an Ortho4XP patch (msfs_patch.write, beside msfs_terrain.geojson)"""
import struct
import tempfile
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path
from unittest import mock

import numpy as np

import msfs_terraform as M

try:
    import shapely
    from shapely.geometry import Polygon
except ImportError:
    shapely = None


def _plate(lat, lon, size, z, layer=0):
    ring = [(lat, lon), (lat + size, lon), (lat + size, lon + size), (lat, lon + size)]
    return {'kind': 'polygon', 'points': ring, 'heights': [z], 'bits': 16, 'props': {'FlattenMode': 1, 'FlattenFalloff': 30.0, 'Layer': layer}}


def _grid(Z, points, width, heights):
    lo, hi = Z.min(), Z.max()
    raw = struct.pack('<HHff', Z.shape[1], Z.shape[0], lo, hi) + np.round((Z - lo) / (hi - lo) * 32767).astype('<i2').tobytes()
    return {'kind': 'line', 'points': points, 'heights': heights, 'bits': 16, 'props': {'LineWidth': width, 'Heightmap': raw}}


class TestHeightGrid(unittest.TestCase):
    def test_lies_along_its_line(self):
        """rows from the line's first point, columns from its left; MSL by the line's own heights"""
        Z = np.add.outer(np.arange(5) * 10.0, np.arange(3)) + 150.0
        fc = M.authored_ground([_grid(Z, [(10.0, 20.0), (10.01, 20.0)], 100.0, [101.0, 141.0])], 'TEST')
        self.assertAlmostEqual(fc['geoid_undulation_m'], 50.0, places=1)
        f = fc['features'][0]; ring = f['geometry']['coordinates'][0]
        self.assertLess(ring[0][0], 20.0)                       # row 0, column 0: the start, left (west, heading north)
        self.assertAlmostEqual(ring[0][1], 10.0, places=6)
        self.assertGreater(ring[1][0], 20.0)
        self.assertAlmostEqual(ring[2][1], 10.01, places=6)
        self.assertAlmostEqual(f['properties']['z_m'][0], 100.0, places=1)


class TestScale(unittest.TestCase):
    def test_short_coordinates_count_in_bigger_steps(self):
        real, calls = M.decode, []
        with mock.patch.object(M.B, 'parse_bgl', return_value=[]), tempfile.TemporaryDirectory() as td:
            p = Path(td) / 'a.bgl'; p.write_bytes(b'')
            for bits, want in ((16, [23, 15]), (23, [23])):
                calls.clear()
                with mock.patch.object(M, 'decode', lambda path, u=None, b=bits: calls.append(u) or [{'bits': b}]):
                    real(p)
                self.assertEqual(calls, want)


@unittest.skipIf(shapely is None, 'no shapely')
class TestPatch(unittest.TestCase):
    def write(self, feats):
        with tempfile.TemporaryDirectory() as td, mock.patch.object(M, 'decode_package', return_value=feats):
            M.write_authored_ground(['x'], Path(td) / 'msfs_terrain.geojson', 'TEST', log=lambda m: None)
            path = Path(td) / 'TEST_msfs.patch.osm'; root = ET.parse(path).getroot(); lines = path.read_text().splitlines()
        self.assertFalse([l for l in lines if '<node' in l and '<tag' in l])          # Ortho4XP reads line by line
        node = {n.get('id'): (float(n.get('lon')) * 109000, float(n.get('lat')) * 111000, float(n.find('tag').get('v'))) for n in root.iter('node')}
        out = []
        for w in root.iter('way'):
            refs = [n.get('ref') for n in w.iter('nd')]; self.assertEqual(refs[0], refs[-1])
            out.append((next(t.get('v') for t in w.iter('tag') if t.get('k') == 'role'), refs[:-1], [node[r] for r in refs[:-1]]))
        polys = [Polygon([q[:2] for q in r]) for _, _, r in out]
        self.assertTrue(all(p.is_valid for p in polys))
        self.assertLess(max([a.intersection(b).area for i, a in enumerate(polys) for b in polys[:i]] or [0]), 0.5)
        return out

    def test_nothing_overlaps_and_the_upper_layer_wins(self):
        ramp = {'kind': 'line', 'points': [(10.0005, 20.0005), (10.003, 20.0005)], 'heights': [100.0, 110.0], 'bits': 16,
                'props': {'LineWidth': 20.0, 'Layer': 2}}
        out = self.write([_plate(10.0, 20.0, 0.001, 100.0, 1), _plate(10.0005, 20.0005, 0.001, 105.0, 5), ramp])
        z = {}
        for role, _, r in out:
            z.setdefault(role, set()).update(q[2] for q in r)
        self.assertEqual(set(z), {'msfs_flatten', 'msfs_ribbon', 'msfs_bank'})          # no falloff
        self.assertLessEqual({100.0, 105.0}, z['msfs_flatten'])
        used = [set(r) for _, r, _ in out]
        self.assertTrue(any(a & b for i, a in enumerate(used) for b in used[:i]))        # neighbours share their points

    def test_a_plate_around_another_has_no_hole(self):
        out = self.write([_plate(10.0, 20.0, 0.003, 100.0, 0), _plate(10.001, 20.001, 0.001, 103.0, 5)])
        area = sum(Polygon([q[:2] for q in r]).area for _, _, r in out)
        self.assertAlmostEqual(area / (0.003 ** 2 * 109000 * 111000), 1.0, places=2)
        self.assertTrue(any(role == 'msfs_bank' for role, _, _ in out))


if __name__ == '__main__':
    unittest.main()
