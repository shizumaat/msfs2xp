"""Asphalt and concrete side by side share ONE edge. Each used to be cleaned, snapped and thinned alone: KDFW's traced pavement had
2,972 gaps under 25 m2 along those edges, and spots too small for either surface were holes."""
import math, sys, tempfile, unittest
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import ground_bake as G
import pave_trace as P


def model(outline, name):
    """a flat model (glTF: x west, z south) of a fan of triangles round its middle"""
    en = np.array([np.mean(outline, 0), *outline], float); n = len(outline)
    mi = dict(name=name, mode='OPAQUE', cutoff=.5, albedo=None, factor=[1, 1, 1, 1], model='m')
    return (mi, np.stack([-en[:, 0], np.zeros(n + 1), en[:, 1]], 1), en / 25, np.ones((n + 1, 4), np.float32),
            np.array([(0, i + 1, (i + 1) % n + 1) for i in range(n)]))


def box(x0, y0, x1, y1): return [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]
def disc(x, y, r, n=40): return [(x + r * math.cos(2 * math.pi * i / n), y + r * math.sin(2 * math.pi * i / n)) for i in range(n)]


def trace(*parts):
    with tempfile.TemporaryDirectory() as d:
        return G.surface_classifier({'m': [model(o, n) for o, n in parts]}, [('m', 45.0, -122.0, 0.0)], [], Path(d), log=lambda *a: None).pavement()


def area(ring):
    lat, lon = np.array(ring).T; k = 111132 * 111320 * math.cos(math.radians(45)); x, y = lon - lon[0], lat - lat[0]
    return abs(float((x * np.roll(y, -1) - np.roll(x, -1) * y).sum()) / 2 * k)


def net(polys): return sum(area(o) - sum(area(h) for h in hs) for _, o, hs, _ in polys)
def edges(ring): return {frozenset((a, b)) for a, b in zip(ring, ring[1:] + ring[:1])}
def of(polys, s): return set().union(*(edges(r) for k, o, hs, _ in polys if k == s for r in [o, *hs]))


class TestSharedEdge(unittest.TestCase):
    def test_concrete_disc_in_asphalt(self):
        p = trace((box(0, 0, 300, 300), 'Asphalt'), (disc(150, 150, 80), 'Concrete'))
        (_, _, (hole,), _), (_, disc_, _, _) = sorted(p, key=lambda q: q[0])
        self.assertEqual(set(hole), set(disc_)); self.assertEqual(edges(hole), edges(disc_))         # the same points, no gap, no overlap

    def test_side_by_side_across_the_grid(self):
        p = trace(([(0, 0), (200, 0), (140, 300), (0, 300)], 'Asphalt'), ([(200, 0), (400, 0), (400, 300), (140, 300)], 'Concrete'))
        both = of(p, 1) & of(p, 2); self.assertTrue(both)
        (a,), (c,) = [[q for q in p if q[0] == s] for s in (1, 2)]
        whole = edges(a[1]) ^ edges(c[1])                                                                 # what is left is the outer edge, one ring
        ends = [v for e in whole for v in e]; self.assertTrue(all(ends.count(v) == 2 for v in set(ends)))
        self.assertAlmostEqual(net(p), 400 * 300, delta=450)

    def test_corner_where_three_areas_meet(self):
        lab = np.zeros((90, 90), np.uint8); lab[10:80, 10:45] = 1; lab[10:50, 45:80] = 2
        got = P.polygons_shared(lab, None, tol=.6)
        a, c = set(got[1][0][0]), set(got[2][0][0])
        self.assertIn((45, 50), a & c); self.assertIn((45, 10), a & c)

    def test_small_spot_goes_to_its_neighbour(self):
        p = trace((box(0, 0, 300, 300), 'Concrete'), (box(290, 100, 300, 110), 'Asphalt'), (box(100, 100, 110, 110), 'Asphalt'))
        self.assertEqual({q[0] for q in p}, {2}); self.assertEqual([len(q[2]) for q in p], [0]); self.assertAlmostEqual(net(p), 90000, delta=300)
        lab = np.zeros((60, 60), np.uint8); lab[5:55, 5:30] = 1; lab[5:55, 30:55] = 2; lab[20:28, 26:30] = 2; lab[20:28, 30:36] = 1
        self.assertEqual(int((P.settle(lab, 2, 150)[8:52, 8:52] == 0).sum()), 0)

    def test_thin_strip_between_the_surfaces(self):
        p = trace((box(0, 0, 100, 300), 'Concrete'), (box(100, 0, 102, 300), 'Asphalt'), (box(102, 0, 300, 300), 'Concrete'))
        self.assertAlmostEqual(net(p), 90000, delta=300); self.assertEqual(len(p), 1)
        lab = np.zeros((80, 80), np.uint8); lab[5:75, 5:75] = 2; lab[5:75, 40:42] = 1
        self.assertEqual(int((P.settle(lab, 2, 150)[8:72, 8:72] == 0).sum()), 0)
        lab[5:75, :40][lab[5:75, :40] == 2] = 1; lab[5:75, 37:39] = 2
        self.assertEqual(int((P.settle(lab, 2, 150)[8:72, 8:72] == 0).sum()), 0)

    def test_grass_island_between_the_surfaces_stays(self):
        lab = np.zeros((100, 100), np.uint8); lab[5:95, 5:50] = 1; lab[5:95, 50:95] = 2; lab[45:55, 45:55] = 0
        got = P.settle(lab, 2, 150); self.assertGreater(int((got[40:60, 40:60] == 0).sum()), 80)
        pol = P.polygons_shared(got, None, tol=.6); total = sum(abs(P.area(o)) - sum(abs(P.area(h)) for h in hs) for q in pol.values() for o, hs in q)
        self.assertAlmostEqual(total, 8100 - 100, delta=30)

    def test_surfaces_that_touch_at_corners(self):
        rng = np.random.default_rng(3)
        for _ in range(20):
            lab = np.kron(rng.integers(0, 3, (8, 8)), np.ones((6, 6), int)).astype(np.uint8); got = P.polygons_shared(lab, None, tol=.6)
            L = P.part_pinches(lab)
            for s in (1, 2):
                rings = [r for o, hs in got.get(s, ()) for r in [o, *hs]]; self.assertTrue(all(P.crossings(r) == 0 for r in rings))
                self.assertAlmostEqual(sum(abs(P.area(o)) - sum(abs(P.area(h)) for h in hs) for o, hs in got.get(s, ())), int((L == s).sum()), delta=1)

    def test_one_surface_alone_is_traced_as_before(self):
        y, x = np.mgrid[:120, :120]; m = np.hypot(x - 60, y - 60) < 45; idx = P.EdgeIndex(np.array([[60, 15, 105, 60], [105, 60, 60, 105]], float))
        self.assertEqual(P.polygons_shared(m.astype(np.uint8), idx)[1], P.polygons_snapped(m, idx))


if __name__ == '__main__':
    unittest.main()
