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
        self.assertGreater(len(blocks), 6)
        self.assertFalse(any(b[0] > 45 and b[2] > 45 for b in blocks))


if __name__ == '__main__':
    unittest.main()
