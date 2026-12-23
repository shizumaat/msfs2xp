"""Fences laid along a line (record 0x5A of the airport record)."""
import math
import struct
import unittest

import gateway_fences
import geo_transform
import line_objects as L

GUID = bytes(range(16))


def record(points, spacing=3.0, hdg=0.0, scale=1.0):
    n = len(points)
    return (struct.pack('<HIH', 0x5A, 48 + 16 * n, n) + GUID + struct.pack('<4fII', spacing, hdg, scale, 0, 0x60, 0)
            + b''.join(struct.pack('<2d', *p) for p in points))


class TestLineObjects(unittest.TestCase):
    def setUp(self):
        self.lat, self.lon = 45.58, -122.6
        self.my, self.mx = geo_transform.metres_per_degree(self.lat)

    def at(self, e, n):
        return self.lat + n / self.my, self.lon + e / self.mx

    def en(self, p):
        return (p[1] - self.lon) * self.mx, (p[0] - self.lat) * self.my

    def test_decode_skips_look_alikes(self):
        a = [self.at(0, 0), self.at(30, 0)]
        d = b'\x5a\x00' * 40 + record(a, hdg=180) + b'\x00\x01\x5a\x00junk' + record(a + [self.at(30, 9)])
        r = L.decode(d)
        self.assertEqual([(len(x['points']), x['hdg'], x['guid']) for x in r], [(2, 180.0, GUID.hex()), (3, 0.0, GUID.hex())])
        self.assertEqual(L.decode(d, 0, 100), [])

    def spans(self, line, box):
        """each panel's two ends (east, north) as X-Plane draws it"""
        out = []
        for la, lo, h in L.places(line, box):
            e, n = self.en((la, lo)); h = math.radians(h)
            for x, z in ((box[0][0], box[1][0]), (box[0][1], box[1][1])):
                r, f = -x, z                                     # right, ahead
                out.append((e + r * math.cos(h) + f * math.sin(h), n - r * math.sin(h) + f * math.cos(h)))
        return list(zip(out[::2], out[1::2]))

    def test_panels_fill_the_line_either_way_round(self):
        for hdg, box in ((0, ((0, 0), (0, 3))), (180, ((0, 0), (0, 3))), (90, ((-1.5, 1.5), (0, 0))), (90, ((0, 3), (0, 0)))):
            line = L.decode(record([self.at(0, 0), self.at(10, 0)], hdg=hdg))[0]
            S = [sorted((p[0], q[0])) for p, q in self.spans(line, box)]
            self.assertEqual(len(S), 4)
            self.assertAlmostEqual(min(s[0] for s in S), 0, places=2)
            self.assertAlmostEqual(max(s[1] for s in S), 10, places=2)
            S.sort()
            self.assertTrue(all(b[0] <= a[1] + .01 for a, b in zip(S, S[1:])), (hdg, S))

    def test_signs_keep_their_spacing_round_corners(self):
        line = L.decode(record([self.at(0, 0), self.at(10, 0), self.at(10, 40)], spacing=10))[0]
        P = [self.en(p) for p in L.places(line, ((-.5, .5), (0, 0)))]
        self.assertEqual([(round(a), round(b)) for a, b in P], [(5, 0), (10, 5), (10, 15), (10, 25), (10, 35)])

    def test_stock_models_are_left_out(self):
        lines = L.decode(record([self.at(0, 0), self.at(30, 0)]))
        self.assertEqual(L.placements(lines, {}, lambda g: None, lambda *a: None), [])

    def test_the_gateway_fences_only_what_the_package_does_not(self):
        def block(*pts):
            return ('F.fac', ['BEGIN_POLYGON 0 0 3', 'BEGIN_WINDING'] + [f'POLYGON_POINT {self.at(e, n)[1]:.9f} {self.at(e, n)[0]:.9f} {w:.9f}' for e, n, w in pts] + ['END_WINDING', 'END_POLYGON'])
        own = [self.at(e, 0) for e in range(0, 303, 3)]
        near, far = block((0, 20, 0), (300, 20, 0)), block((0, 90, 0), (300, 90, 0))
        self.assertEqual(gateway_fences.without_own([near, far], own), [far])
        self.assertEqual(gateway_fences.without_own([near, far], []), [near, far])
        (_, B), = gateway_fences.without_own([block((0, 20, 0), (300, 20, 0), (500, 20, 4), (500, 200, 0))], own)     # goes on past the package's: from there
        P = [tuple(float(v) for v in l.split()[1:]) for l in B if l.startswith('POLYGON_POINT')]
        self.assertEqual([round(p[2]) for p in P], [0, 4, 0]); e = [self.en((p[1], p[0]))[0] for p in P]
        self.assertTrue(330 < e[0] < 345 and abs(e[1] - 500) < 1 and abs(e[2] - 500) < 1, e)
        self.assertEqual(gateway_fences.without_own([block((0, 20, 0), (370, 20, 0))], own), [])            # 35 m left over

    def test_fence_models_are_the_packages_own_fence(self):
        import tempfile
        from pathlib import Path
        from unittest import mock
        la, lo = self.at(0, 0); boxes = {'X_Fence_A': (-10, 10, 0, 2, -.1, .1), 'Fence_all': (-900, 900, 0, 2, -700, 700)}
        with mock.patch.object(gateway_fences, '_obj_box', lambda p, c: boxes[Path(p).stem]):
            P = gateway_fences.own_models({0: [dict(name=n, lat=la, lon=lo, hdg=90.0) for n in boxes] + [dict(name='Shed', lat=la, lon=lo)]}, tempfile.gettempdir())
        E = [self.en(p) for p in P]                                    # heading 90: the model's length runs north and south
        self.assertEqual([(round(a), round(b)) for a, b in E], [(0, 10), (0, 5), (0, 0), (0, -5), (0, -10)])


if __name__ == '__main__':
    unittest.main()
