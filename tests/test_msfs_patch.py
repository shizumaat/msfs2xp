"""The MSFS ground as an Ortho4XP patch (msfs_terraform.write_authored_ground)"""
import tempfile
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path
from unittest import mock

import msfs_terraform as M


def _plate(lat, lon, size, z, fall, layer=0):
    ring = [(lat, lon), (lat + size, lon), (lat + size, lon + size), (lat, lon + size)]
    return {'kind': 'polygon', 'points': ring, 'heights': [z],
            'props': {'FlattenMode': 1, 'FlattenFalloff': fall, 'Layer': layer}}


class TestPatch(unittest.TestCase):
    def test_patch_beside_the_geojson(self):
        """Plates and ramps carry their heights, the falloff's edge the terrain's own, or the plate's it runs into"""
        ramp = {'kind': 'line', 'points': [(10.01, 20.0), (10.012, 20.0)], 'heights': [100.0, 110.0], 'props': {'LineWidth': 20.0}}
        feats = [_plate(10.0, 20.0, 0.001, 100.0, 30.0), _plate(9.9995, 20.00115, 0.002, 105.0, 0.0), ramp]
        with tempfile.TemporaryDirectory() as td, mock.patch.object(M, 'decode_package', return_value=feats):
            M.write_authored_ground(['x'], Path(td) / 'msfs_terrain.geojson', 'TEST', log=lambda m: None)
            path = Path(td) / 'TEST_msfs.patch.osm'
            root = ET.parse(path).getroot()
            lines = path.read_text().splitlines()
        self.assertFalse([l for l in lines if '<node' in l and '<tag' in l])
        z = {n.get('id'): (n.find('tag').get('v') if n.find('tag') is not None else None) for n in root.iter('node')}
        ways = {}
        for w in root.iter('way'):
            refs = [n.get('ref') for n in w.iter('nd')]
            self.assertEqual(refs[0], refs[-1])
            ways.setdefault(next(t.get('v') for t in w.iter('tag') if t.get('k') == 'role'), []).append([z[r] for r in refs[:-1]])
        self.assertEqual(sorted(set(sum(ways['msfs_flatten'], []))), ['100.00', '105.00'])
        self.assertEqual({'100.00', '110.00'} - set(ways['msfs_terraform_line'][0]), set())
        self.assertEqual(set(ways['msfs_falloff'][0]), {None, '105.00'})

    def test_a_crossing_falloff_edge_becomes_its_hull(self):
        bow = [(0, 0), (4, 4), (4, 0), (0, 4)]
        self.assertTrue(M._crosses_itself(bow))
        self.assertEqual(sorted(M._hull(bow)), [(0, 0), (0, 4), (4, 0), (4, 4)])
        self.assertFalse(M._crosses_itself(M._hull(bow)))


if __name__ == '__main__':
    unittest.main()
