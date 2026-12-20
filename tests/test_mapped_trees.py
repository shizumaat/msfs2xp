"""Single X-Plane trees from the canopy height map."""
import struct
import tempfile
import unittest
import zlib

import numpy as np

import mapped_trees as M

LA, LO = 45.58, -122.59


def rect(la0, lo0, la1, lo1):
    return dict(south=la0, west=lo0, north=la1, east=lo1)


def fake_map(points):
    """get(url, start, size) of a map with the given {(x, y): height}; only the rows asked for exist"""
    blank = zlib.compress(bytes(M.N))
    asked = []

    def get(url, start, size):
        asked.append(url)
        tx, ty = next((x, y) for x, y in tiles if M.quadkey(x, y) in url)
        rows = {y - ty * M.N: {} for (x, y) in points if y // M.N == ty}
        for (x, y), v in points.items():
            if y // M.N == ty and x // M.N == tx:
                rows[y - ty * M.N][x - tx * M.N] = v
        if start == 0:
            ifd = struct.pack('<Q', 6)
            for t, k, c, v in ((256, 4, 1, M.N), (257, 4, 1, M.N), (259, 3, 1, 8), (273, 16, M.N, 4096), (279, 16, M.N, 4096 + 8 * M.N),
                               (317, 3, 1, 2)):
                ifd += struct.pack('<HHQQ', t, k, c, v)
            return (b'II+\0\x08\0\0\0' + struct.pack('<Q', 16) + ifd).ljust(size, b'\0')
        if start < 4096 + 8 * M.N:
            return b''.join(struct.pack('<Q', offs((start - 4096) // 8 + i)) for i in range(size // 8))
        if start < 4096 + 16 * M.N:
            return struct.pack('<Q', STRIP) * (size // 8)
        out = b''
        for r in range((start - DATA) // STRIP, (start - DATA + size) // STRIP):
            z = blank
            if r in rows:
                line = np.zeros(M.N, np.uint8)
                for x, v in rows[r].items():
                    line[x] = v
                z = zlib.compress(np.diff(line, prepend=np.uint8(0)).astype(np.uint8).tobytes())
            out += z.ljust(STRIP, b'\0')
        return out
    STRIP, DATA = 256, 4096 + 16 * M.N
    offs = lambda r: DATA + r * STRIP
    tiles = {(x // M.N, y // M.N) for x, y in points}
    return get, asked


class MappedTrees(unittest.TestCase):
    def test_projection_round_trip(self):
        la, lo = M.latlon(M.gx(LO), M.gy(LA))
        self.assertAlmostEqual(la, LA, 9)
        self.assertAlmostEqual(lo, LO, 9)
        self.assertEqual(M.quadkey(int(M.gx(-122.597)) // M.N, int(M.gy(45.588)) // M.N), '021230221')

    def test_tops_keep_their_distance(self):
        h = np.zeros((60, 60), np.uint8)
        h[10:14, 10:14] = 5                   # one crown, flat on top
        h[40, 40] = 20
        h[42, 42] = 12                        # under the big one
        h[5, 50] = 2                          # a shrub
        got = M.tops(h, 0.84)
        self.assertEqual(sorted(v for _r, _c, v in got), [5, 20])

    def test_tree_sizes_and_kinds(self):
        self.assertIn('_small', M.tree(4, 0.0, 12345))
        self.assertIn('deciduous', M.tree(15, 0.0, 999))
        self.assertIn('coniferous', M.tree(30, 1.0, 999))
        self.assertAlmostEqual(M.conifer_share({'lib/g8/coni_tmp_wet.for': 1, 'lib/g8/mixed_tmp_wet.for': 2, 'lib/g8/shrb_x.for': 9}), 1 / 3)

    def test_plant_where_allowed(self):
        at = lambda la, lo: (int(M.gx(lo)), int(M.gy(la)))
        free, roof, kept_clear = (LA, LO), (LA + 2e-4, LO + 3e-4), (LA + 3e-4, LO)
        get, asked = fake_map({at(*free): 6, at(*roof): 9, at(*kept_clear): 9})
        d = 5e-5
        clear = [(kept_clear[0] + a, kept_clear[1] + b) for a, b in ((-d, -d), (-d, d), (d, d), (d, -d))]
        args = ([rect(LA - 4e-4, LO - 6e-4, LA + 5e-4, LO + 6e-4)],
                [rect(roof[0] - d, roof[1] - d, roof[0] + d, roof[1] + d)], [clear], {}, None)
        with tempfile.TemporaryDirectory() as td:
            trees = M.plant(*args, cache=td, get=get)
            self.assertEqual(sum(len(t[2]) for t in trees), 1)
            path, param, [(la, lo)] = trees[0]
            self.assertIn('_small', path)
            self.assertEqual(param >> 8, 2)
            self.assertAlmostEqual(la, LA, 4)
            self.assertAlmostEqual(lo, LO, 4)
            n = len(asked)
            self.assertEqual(M.plant(*args, cache=td, get=get), trees)
            self.assertEqual(len(asked), n, 'the second run reads the cache')


if __name__ == '__main__':
    unittest.main()
