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


def airport():
    """(the package's ground, the objects as terrain_write.build takes them, the lines of apt.dat)"""
    fc = {'features': [plate(0, 0, 200, 100, 102.0, 0),                                       # the terminal's plate
                       plate(0, -60, 200, 0, 104.0, 0),                                       # a hangar's, 2 m higher: a wall between
                       {'type': 'Feature', 'geometry': {'type': 'LineString', 'coordinates': [at(230, -100, 95), at(230, 200, 95)]},
                        'properties': {'kind': 'ribbon', 'width_m': 30.0, 'layer': 1, 'falloff_m': 0}}]}
    objects = [('ground', 10, 20, 0, 0.0, *box(500, 500, 560, 540, 0, 12)),                   # 0 a hangar on unshaped ground
               ('msl', 10, 20, 0, 102.0, *box(20, 0.5, 120, 80, 0, 15)),                       # 1 the terminal
               ('msl', 10, 20, 0, 102.0, *box(210, 110, 250, 150, -1, 0)),                    # 2 the bridge, its road at 95
               ('msl', 10, 20, 0, 102.0, *box(60, 40, 61, 41, 5, 6)),                         # 3 a chair inside the terminal
               ('msl', 10, 20, 0, 104.0, *box(30, -50, 110, -0.5, 0, 10)),                      # 4 the hangar on the higher plate
               ('msl', *at(800, 800)[1::-1], 0, 100.0, None, None)]                           # 5 a light away from all of them
    node = lambda n, x, y: '1201 %.9f %.9f both %d n%d' % (at(x, y)[1], at(x, y)[0], n, n)
    runway = '100 45 1 0 0.25 1 2 1 09 %.9f %.9f 0 0 3 0 0 0 27 %.9f %.9f 0 0 3 0 0 0' % (*at(-600, 300)[1::-1], *at(1400, 300)[1::-1])
    apt = ['1 330 0 0 TEST Made-up airport', runway] + ring((-200, 110), (600, 110), (600, 150), (-160, 150), (-160, 280), (-200, 280)) + [
        node(0, -180, 130), node(1, 600, 130), node(2, -180, 300), '1202 0 1 twoway taxiway_E A', '1202 0 2 twoway taxiway_E A']
    return fc, objects, apt


@unittest.skipIf(W is None, 'no shapely')
class TestWrite(unittest.TestCase):
    def test_an_airport(self):
        fc, objects, apt = airport(); tiles = {'a.dsf': objects}
        doc, air, follow, routes = W.build(fc, 'TEST', tiles, apt, log=lambda m: None, terrain=lambda la, lo: 99.0)
        self.assertEqual(C.check(doc, airside=shapely.transform(air, C.metres(doc)), routes=shapely.transform(routes, C.metres(doc))), [])
        kinds = [f['properties']['kind'] for f in doc['features']]
        self.assertEqual(kinds.count('deck'), 1); self.assertIn('floor', kinds); self.assertIn('portal', kinds); self.assertIn('wall', kinds)
        self.assertEqual({f['properties']['z'] for f in doc['features'] if f['properties']['kind'] == 'pad'}, {102.0, 104.0, None})
        self.assertEqual(follow, {('a.dsf', 5): 1.0})
        fixed = lambda: {n: k for k, runs in doc['objects']['a.dsf']['fixed'].items() for a, b in runs for n in range(a, b + 1)}
        f = fixed(); self.assertEqual(sorted(f), [1, 2, 3, 4]); self.assertEqual(f[1], f[3]); self.assertEqual(f[1], f[2])   # the terminal and the road beside it move as one
        ends = [f for f in doc['features'] if f['properties']['kind'] == 'contact' and f['geometry']['coordinates'][0][2] == 102.0]
        self.assertTrue(ends)                                                                # the taxiway meets the deck
        self.assertEqual(W.follow_terrain(doc, tiles, follow), {'a.dsf': [0, 1, 2, 3, 4, 5]}); self.assertEqual(sorted(fixed()), [1, 2, 3, 4])

    def test_rows_change_places(self):
        doc = {'objects': {'a': {'fixed': {'1': [[1, 1], [3, 3]], '2': [[2, 2]]}}}}; row = lambda k, h: (k, 0, 0, 0, h, None, None)
        tiles = {'a': [row('msl', 5.0), row('msl', 1.0), row('msl', 2.0), row('msl', 3.0), row('agl', 4.0)]}
        self.assertEqual(W.follow_terrain(doc, tiles, {('a', 0): 0.0}), {'a': [0, 1, 2, 3, 4]})
        self.assertEqual(W.follow_terrain(doc, tiles, {('a', 0): 2.0}), {'a': [1, 2, 3, 0, 4]})
        self.assertEqual(doc['objects']['a']['fixed'], {'1': [[0, 0], [2, 2]], '2': [[1, 1]]})


class TestSide(unittest.TestCase):
    def test_pieces_that_cross(self):
        """KDFW: two ramps side by side, one higher at one end and lower at the other: two walls, each with its own low side"""
        import shapely
        flat = lambda q: np.full(len(q), 1.0); ramp = lambda q: np.asarray(q)[:, 0] * 0.2
        walls = W._walls(shapely.box(0, 0, 10, 5), flat, shapely.box(0, -5, 10, 0), ramp)
        self.assertEqual(len(walls), 2)
        for r, top, low, side in walls:
            east = np.mean(r, axis=0)[0] > 5; up = r[-1][0] > r[0][0]                # the ramp, south, is the low one in the west
            self.assertEqual(side, 'left' if east == up else 'right')
            self.assertTrue((np.asarray(top) >= np.asarray(low)).all())

    def test_over_the_whole_line(self):
        """KPHX: a hooked first piece put the low side of a 53 m wall on its high side; KDFW: a ring round a building"""
        import shapely
        road = shapely.box(0, -10, 50, 0)
        self.assertEqual(W._side([(0.0, -0.02), (0.0, 0.0), (50.0, 0.0)], road), 'right')
        ring = [(0, 0), (80, 0), (80, 60), (0, 60), (0, 0)]
        self.assertEqual(W._side(ring, shapely.box(0, 0, 80, 60)), 'left')
        self.assertEqual(W._side(ring, shapely.box(-20, -20, 100, 80).difference(shapely.box(0, 0, 80, 60))), 'right')


if __name__ == '__main__':
    unittest.main()
