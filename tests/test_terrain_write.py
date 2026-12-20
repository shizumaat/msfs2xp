"""terrain_write on a made-up airport: a terminal on a plate, a taxiway bridge over a road cut, a hangar on unshaped ground"""
import math
import unittest

import numpy as np

try:
    import shapely
    import terrain_contract as C
    import terrain_write as W
except ImportError:
    W = None

K = (111412.84 * math.cos(math.radians(10)), 111132.954 - 559.822 * math.cos(math.radians(20)))
at = lambda x, y, *z: [20 + x / K[0], 10 + y / K[1], *z]


def box(x0, y0, x1, y1, z0, z1):
    """a closed box as an X-Plane mesh (x east, y up, z south) round the point 10 N 20 E"""
    v = np.array([(x, z, -y) for z in (z0, z1) for x, y in ((x0, y0), (x1, y0), (x1, y1), (x0, y1))], float)
    t = [(0, 1, 2), (0, 2, 3), (4, 5, 6), (4, 6, 7)] + [f for i in range(4) for j in ((i + 1) % 4,) for f in ((i, j, j + 4), (i, j + 4, i + 4))]
    return v, np.array(t)


def plate(x0, y0, x1, y1, z, layer):
    c = [(x0, y0), (x1, y0), (x1, y1), (x0, y1), (x0, y0)]
    return {'type': 'Feature', 'geometry': {'type': 'Polygon', 'coordinates': [[at(*p) for p in c]]},
            'properties': {'kind': 'flatten', 'z_m': z, 'layer': layer, 'falloff_m': 0}}


def ring(*c):
    rows = ['110 1 0.25 0 x'] + [f'111 {at(x, y)[1]:.9f} {at(x, y)[0]:.9f}' for x, y in c]
    return rows[:-1] + [rows[-1].replace('111', '113', 1)]


@unittest.skipIf(W is None, 'no shapely')
class TestWrite(unittest.TestCase):
    def test_an_airport(self):
        fc = {'features': [plate(0, 0, 200, 100, 102.0, 0),                                   # the terminal's plate
                           {'type': 'Feature', 'geometry': {'type': 'LineString', 'coordinates': [at(230, -100, 95), at(230, 200, 95)]},
                            'properties': {'kind': 'ribbon', 'width_m': 30.0, 'layer': 1, 'falloff_m': 0}}]}
        objects = [('msl', 10, 20, 0, 102.0, *box(20, 20, 120, 80, 0, 15)),                   # 0 the terminal
                   ('msl', 10, 20, 0, 102.0, *box(210, 110, 250, 150, -1, 0)),                # 1 the bridge, its road at 95
                   ('msl', 10, 20, 0, 102.0, *box(60, 40, 61, 41, 5, 6)),                     # 2 a chair inside the terminal
                   ('ground', 10, 20, 0, 0.0, *box(500, 500, 560, 540, 0, 12)),               # 3 a hangar on unshaped ground
                   ('msl', 10, 20, 0, 102.0, None, None)]                                     # 4 a light
        apt = ring((-200, 110), (600, 110), (600, 150), (-200, 150)) + [
            '1201 %.9f %.9f both 0 a' % (at(-200, 130)[1], at(-200, 130)[0]), '1201 %.9f %.9f both 1 b' % (at(600, 130)[1], at(600, 130)[0]),
            '1202 0 1 twoway taxiway_E A']
        doc, air = W.build(fc, 'TEST', {'a.dsf': objects}, apt, log=lambda m: None)
        self.assertEqual(C.check(doc, airside=shapely.transform(air, C.metres(doc))), [])
        kinds = [f['properties']['kind'] for f in doc['features']]
        self.assertEqual(kinds.count('deck'), 1); self.assertIn('floor', kinds); self.assertIn('portal', kinds)
        self.assertEqual([f['properties']['z'] for f in doc['features'] if f['properties']['kind'] == 'pad'], [102.0, None])
        fixed = {n: k for k, runs in doc['objects']['a.dsf']['fixed'].items() for a, b in runs for n in range(a, b + 1)}
        self.assertEqual(sorted(fixed), [0, 1, 2, 4]); self.assertEqual(fixed[0], fixed[2]); self.assertNotEqual(fixed[0], fixed[1])
        ends = [f for f in doc['features'] if f['properties']['kind'] == 'contact' and f['geometry']['coordinates'][0][2] == 102.0]
        self.assertTrue(ends)                                                                # the taxiway meets the deck


if __name__ == '__main__':
    unittest.main()
