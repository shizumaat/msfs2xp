"""Scenery record 0x1C: a material laid on a rectangle of ground."""
import struct
import unittest
import uuid

import geo_transform
import placed_decals as P

G = uuid.UUID('921fc0f9-526f-4d6f-9596-563cda227753')


def bgl(recs):
    body = b''.join(recs); sub = 56 + 20
    return (struct.pack('<II', 0x19920201, 56) + bytes(12) + struct.pack('<I', 1) + bytes(32)
            + struct.pack('<5I', 0x25, 1, 1, sub, 16) + struct.pack('<4I', 0, len(recs), sub + 16, len(body)) + body)


def rec(lat, lon, hdg, w, l, op):
    lo, la = round((lon + 180) / 360 * 3 * 0x10000000), round((90 - lat) / 180 * 2 * 0x10000000)
    return (struct.pack('<HHIIiHHHH', 0x1C, 92, lo, la, 0, 1, 0, 0, round(hdg / 360 * 65536) % 65536) + bytes(20) + G.bytes_le
            + struct.pack('<6f', w, w / 10, l, op, 1, 0) + bytes(8))


class Decals(unittest.TestCase):
    def test_read(self):
        other = struct.pack('<HH', 0x0B, 8) + bytes(4)
        a, = P.read(bgl([other, rec(45.5, -122.5, 90, 10, 20, .8)]))
        self.assertAlmostEqual(a['lat'], 45.5, 5); self.assertAlmostEqual(a['lon'], -122.5, 5)
        self.assertEqual((a['hdg'], a['width'], a['length'], a['guid']), (90, 10, 20, str(G))); self.assertAlmostEqual(a['opacity'], .8)

    def test_corners_turn_with_the_heading(self):
        m_lat, m_lon = geo_transform.metres_per_degree(45)
        q = P.corners(dict(lat=45, lon=7, hdg=90, width=10, length=20))
        xy = [(round((lo - 7) * m_lon, 3), round((la - 45) * m_lat, 3)) for lo, la, _, _ in q]
        self.assertEqual(xy, [(-10, 5), (-10, -5), (10, -5), (10, 5)])       # the image's top faces east
        self.assertEqual([c[2:] for c in q], [(0, 0), (1, 0), (1, 1), (0, 1)])


if __name__ == '__main__':
    unittest.main()
