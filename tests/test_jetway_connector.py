import struct
import unittest

import airport_layout as A


class TestJetwayOnAConnector(unittest.TestCase):
    """KPDX: the jetway record of gate D5 holds its fixed connector's placement before the jetway's own; 31 of 47 jetways were lost"""

    def record(self, connector):
        head = bytes.fromhex('05000f000000' + '000040004d00')
        conn = bytes.fromhex('0b0040002575a7075b1ce5070000000001000000ffff68540000000000000000000000000000000000000000'
                             'be25b6be1945834baaa0d116556bc6890000803f')
        own = bytes.fromhex('1d004d002575a7075a1ce5070000000001000000ffffe03f0000000000000000000000000000000000000000'
                            '0000803f140000000000') + b'KPDX_Jetway_dirty_DL'
        body = head + (conn if connector else b'') + own
        body += bytes(4)                                         # the record's zero padding
        return struct.pack('<HI', 0xDE, len(body) + 6) + body

    def test_both_kinds_are_read(self):
        for connector in (True, False):
            lat, lon, hdg, title, stand = A._parse_jetway(self.record(connector), None)
            self.assertEqual((title, stand), ('KPDX_Jetway_dirty_DL', (15, 5)))
            self.assertAlmostEqual(lat, 45.59, delta=0.02); self.assertAlmostEqual(lon, -122.59, delta=0.02)
            self.assertAlmostEqual(hdg, 0x3FE0 * 360 / 65536, places=3)


if __name__ == '__main__':
    unittest.main()
