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

    def test_the_gateways_copy_of_a_fence_goes(self):
        def block(n):
            return ('F.fac', ['BEGIN_POLYGON 0 2 2'] + [f'POLYGON_POINT {self.at(e, n)[1]:.9f} {self.at(e, n)[0]:.9f}' for e in (0, 90)] + ['END_POLYGON'])
        own = [self.at(e, 0) for e in range(0, 90, 3)]
        near, far = block(6), block(60)
        self.assertEqual(gateway_fences.without_own([near, far], own), [far])
        everywhere = own + [self.at(e, 200) for e in range(0, 90, 3)]                  # the package fences the airport itself, elsewhere
        self.assertEqual(gateway_fences.without_own([near, far], everywhere), [])
        self.assertEqual(gateway_fences.without_own([near, far], []), [near, far])


if __name__ == '__main__':
    unittest.main()
