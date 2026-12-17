"""Traced pavement follows the package mesh's own edges, not the 1 m raster's steps (CYXY saw-tooth)."""
import math, unittest
import numpy as np
import pave_trace


def _mask(corners, H=120, W=160):
    gy, gx = np.mgrid[0:H, 0:W] + .5
    ins = np.zeros((H, W), bool); x, y = corners[:, 0], corners[:, 1]; j = len(x) - 1
    for i in range(len(x)):
        ins ^= ((y[i] > gy) != (y[j] > gy)) & (gx < (x[j] - x[i]) * (gy - y[i]) / (y[j] - y[i] + 1e-12) + x[i]); j = i
    return ins


class SnapTest(unittest.TestCase):
    def setUp(self):
        a = math.radians(23)
        R = np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])
        self.c = (np.array([[-50, -25], [50, -25], [50, 25], [-50, 25]]) @ R.T) + [80, 60]
        self.T = [[0, 1, 2], [0, 2, 3]]

    def _dist_to_outline(self, pts):
        c = self.c; d = []
        for p in np.asarray(pts):
            best = 1e9
            for i in range(4):
                a, b = c[i], c[(i + 1) % 4]; ab = b - a
                t = np.clip(np.dot(p - a, ab) / np.dot(ab, ab), 0, 1)
                best = min(best, np.hypot(*(a + ab * t - p)))
            d.append(best)
        return np.array(d)

    def test_raster_trace_is_stepped(self):
        (outer, _), = pave_trace.polygons(_mask(self.c), tol=0.6)
        self.assertGreater(len(outer), 20)

    def test_snapped_trace_is_the_mesh_outline(self):
        idx = pave_trace.EdgeIndex(pave_trace.boundary_edges(self.c[:, 0], self.c[:, 1], self.T))
        self.assertEqual(len(idx.s), 4)                 # the diagonal is shared: not an outline edge
        (outer, holes), = pave_trace.polygons_snapped(_mask(self.c), idx, tol=0.3, max_d=1.6)
        self.assertEqual(holes, [])
        self.assertLessEqual(len(outer), 6)
        self.assertLess(self._dist_to_outline(outer).max(), 0.05)
        # the four mesh corners are in the ring
        for c in self.c:
            self.assertLess(min(np.hypot(*(np.array(p) - c)) for p in outer), 0.05)

    def test_no_mesh_edge_nearby_keeps_the_trace(self):
        idx = pave_trace.EdgeIndex(np.array([[500, 500, 600, 500]]))
        (outer, _), = pave_trace.polygons_snapped(_mask(self.c), idx, tol=0.3, max_d=1.6)
        self.assertLess(self._dist_to_outline(outer).max(), 1.5)
        self.assertLessEqual(len(outer), 12)            # the raster's steps simplify away (CYXY: 1 m steps every 3 m)


class ValidRingTest(unittest.TestCase):
    def test_crossings(self):
        self.assertEqual(pave_trace.crossings([(0, 0), (4, 0), (4, 4), (0, 4)]), 0)
        self.assertEqual(pave_trace.crossings([(0, 0), (4, 4), (4, 0), (0, 4)]), 1)       # a bow tie
        self.assertGreater(pave_trace.crossings([(0, 0), (4, 0), (4, 4), (2, 0), (0, 4)]), 0)   # touches its own edge

    def test_pinched_mask_traces_simple_rings(self):
        m = np.zeros((20, 20), bool); m[2:10, 2:10] = True; m[10:18, 10:18] = True     # two squares touching at a corner
        for outer, holes in pave_trace.polygons(m, tol=0.3):
            self.assertEqual(pave_trace.crossings(outer), 0)
            self.assertEqual(len(set(outer)), len(outer))

    def test_unspike(self):
        r = pave_trace.unspike([(0, 0), (10, 0), (10, 10), (14, 10), (10.001, 10.0005), (0, 10)])
        self.assertEqual(r, [(0, 0), (10, 0), (10, 10), (0, 10)])

    def test_tidy_drops_repeats_and_spikes(self):
        pts, on = pave_trace._tidy([(0, 0), (4, 0), (4, 0), (4, 4), (6, 4), (4, 4), (0, 4)], [True] * 7)
        self.assertEqual(pts, [(0, 0), (4, 0), (4, 4), (0, 4)])

    def test_snapped_rings_never_fold(self):
        # an L-shaped apron with a notch: many mesh corners close together, the case that folded CYYC's rings
        c = np.array([[10, 10], [140, 10], [140, 60], [72, 60], [72, 63], [70, 63], [70, 110], [10, 110]], float)
        T = [[0, 1, 2], [0, 2, 3], [0, 3, 7], [3, 4, 5], [3, 5, 6], [3, 6, 7]]
        idx = pave_trace.EdgeIndex(pave_trace.boundary_edges(c[:, 0], c[:, 1], T))
        for outer, holes in pave_trace.polygons_snapped(_mask(c), idx, tol=0.3, max_d=1.6):
            self.assertEqual(pave_trace.crossings(outer), 0)
            self.assertEqual(len(set(outer)), len(outer))


if __name__ == '__main__':
    unittest.main()
