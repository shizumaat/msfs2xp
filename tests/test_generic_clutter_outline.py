"""Ramp clutter keeps clear of a large building's real outline, not of its bounding box."""
import os, sys, tempfile, unittest
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import generic_clutter as g


class Outline(unittest.TestCase):
    def test_the_bay_of_an_l_shaped_terminal_is_free(self):
        p = Path(tempfile.mkdtemp()) / 't.obj'; V, I = [], []
        for x0, x1, z0, z1 in ((0, 200, 0, 20), (0, 20, 0, 200)):              # two arms
            k = len(V); V += [(x0, z0), (x1, z0), (x1, z1), (x0, z1)]; I += [k, k + 1, k + 2, k, k + 2, k + 3]
        p.write_text('I\n800\nOBJ\n\nTEXTURE a.png\nPOINT_COUNTS 8 0 0 12\n' + ''.join(f'VT {x} 9 {z} 0 1 0 0 0\n' for x, z in V)
                     + ''.join(f'IDX {i}\n' for i in I) + 'TRIS 0 12\n')
        cells, blocks = g._plan(p, (0, 200, 0, 200, 9), {})
        self.assertTrue(any(abs(x - 100) < 3 and abs(z - 10) < 3 for x, z in cells))
        self.assertFalse(any(x > 30 and z > 30 for x, z in cells))
        self.assertGreater(len(blocks), 2)
        self.assertFalse(any(b[0] > 25 and b[2] > 25 for b in blocks))

    def test_dumpsters_keep_apart_along_a_building_of_many_models(self):
        from types import SimpleNamespace as N
        d = Path(tempfile.mkdtemp())
        V = [(x, y, z) for y in (0, 9) for x, z in ((-7, -7), (7, -7), (7, 7), (-7, 7))]
        (d / 'b.obj').write_text('I\n800\nOBJ\n\nTEXTURE a.png\nPOINT_COUNTS 8 0 0 6\n' + ''.join('VT %d %d %d 0 1 0 0 0\n' % v for v in V)
                                 + ''.join('IDX %d\n' % i for i in (0, 1, 2, 4, 5, 6)) + 'TRIS 0 6\n')
        layout = N(lat=0.0, lon=0.0, ident='TEST', aprons=[], taxi_nodes=[], taxi_paths=[], runways=[], parkings=[])
        objs = [{'name': 'b', 'lat': 0.0002 * (i // 20) + .001, 'lon': 0.0002 * (i % 20) + .001, 'hdg': 0.0} for i in range(400)]
        got = [o for v in g.plan(layout, {(0, 0): objs}, d, log=lambda *a: None).values() for o in v if 'Miscellaneous' in o['library_path']]
        self.assertGreater(len(got), 3)
        xy = [(o['lon'] * 111320, o['lat'] * 111320) for o in got]
        self.assertGreater(min(g.math.dist(a, b) for i, a in enumerate(xy) for b in xy[:i]), g.BIN_APART_M - 1)


if __name__ == '__main__':
    unittest.main()
