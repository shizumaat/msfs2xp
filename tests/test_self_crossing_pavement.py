"""X-Plane draws no pavement for an outline that crosses itself (Flightbeam KPDX, 247,000 m2 round runway 10R/28L)."""
import unittest
from types import SimpleNamespace

import numpy as np

import apt_native as A
import draped_merge as D

K = 1 / 111132.0
ring = lambda pts: [(y * K, x * K) for x, y in pts]


def area(r):
    q = np.array(r) / K
    return abs(np.sum(q[:, 0] * np.roll(q[:, 1], -1) - q[:, 1] * np.roll(q[:, 0], -1))) / 2


class SelfCrossingTest(unittest.TestCase):
    def test_clean_outline_is_left_alone(self):
        r = ring([(0, 0), (100, 0), (100, 50), (50, 20), (0, 50)])
        self.assertEqual(A._simple_rings(r), [(r, [])])

    def test_a_tangle_costs_only_itself(self):
        r = ring([(0, 0), (100, 0), (100, 100), (49.8, 100), (50.2, 100.4), (50.2, 99.8), (0, 100)])
        out = A._simple_rings(r)
        self.assertAlmostEqual(area(out[0][0]), 10000, delta=20)
        for q, _ in out:
            self.assertIsNone(A._first_crossing(np.array(q) / K))

    def test_a_figure_of_eight_keeps_both_halves(self):
        out = A._simple_rings(ring([(0, 0), (100, 100), (100, 0), (0, 100)]))
        self.assertEqual([round(area(q), -1) for q, _ in out], [2500, 2500])

    def test_a_grass_island_stays_grass(self):
        # out along the bottom, round the island the other way, and back across its own way in
        r = ring([(0, 0), (50, 0), (50.5, 31), (30, 30), (30, 60), (70, 60), (70, 30), (49, 29.5), (51, 0), (100, 0), (100, 100), (0, 100)])
        out = A._simple_rings(r)
        self.assertEqual(len(out), 1)
        self.assertEqual(len(out[0][1]), 1)
        self.assertGreater(area(out[0][0]), 9900)
        self.assertAlmostEqual(area(out[0][1][0]), 1200, delta=60)

    def test_rows(self):
        report = {}
        rows = A._pavement_rows(SimpleNamespace(aprons=[SimpleNamespace(vertices=ring([(0, 0), (100, 100), (100, 0), (0, 100)]))]),
                                report, lambda p: 1)
        self.assertEqual(sum(r.startswith('110 1 ') for r in rows), 2)
        self.assertEqual(sum(r.startswith('113 ') for r in rows), 2)
        self.assertEqual(report["apron polygons that crossed themselves, untangled"], 1)


class OverPavementTest(unittest.TestCase):
    def test_lines_and_signs_are_one_stack(self):
        full = np.ones((4, 4), bool)
        lv = [(0, o) for o in range(-5, 3)] + [(1, o) for o in range(-5, 3)]             # 16 levels, all over each other
        out = D._stack_top(lv, {k: full for k in lv})
        v = [out[k] for k in lv]
        self.assertEqual(v, sorted(v)); self.assertEqual((v[0], v[-1]), (-5, 5))
        self.assertEqual(v[-11:], list(range(-5, 6)))                                    # the lowest share, the top stays apart

    def test_levels_that_never_touch_share_a_slot(self):
        a, b = np.zeros((4, 4), bool), np.zeros((4, 4), bool)
        a[0], b[3] = True, True
        lv = [(0, -5), (0, -4), (1, -5)]
        out = D._stack_top(lv, {lv[0]: a, lv[1]: b, lv[2]: a})
        self.assertEqual(out[lv[0]], out[lv[1]]); self.assertGreater(out[lv[2]], out[lv[0]])

    def test_highest_priority_pavement_is_written_first(self):
        sq = ring([(0, 0), (0, 10), (10, 10), (10, 0)])
        ap = [SimpleNamespace(vertices=sq, priority=p, s=s) for p, s in ((0, 1), (3, 2), (0, 27))]
        rows = A._pavement_rows(SimpleNamespace(aprons=ap), {}, lambda p: p.s)
        self.assertEqual([r.split()[1] for r in rows if r.startswith("110 ")], ["2", "1", "27"])

    def test_see_through_wear_is_above_the_runway_and_solid_sheets_below(self):
        n = {"a": 2.0, "b": 1.0}
        self.assertEqual(sorted(D._rank_band_by_family(n, {}, band="runways", see_through=True).values()), [1, 2])
        self.assertEqual(sorted(D._rank_band_by_family(n, {}, band="runways").values()), [-5, -4])

    def test_a_faint_asphalt_wash_is_wear(self):
        g = lambda frac: D._draped_group_for_texture("kpdx_asphalt_overlay1.png", ["kpdx_gp_6"], "BLEND", 1e6, False, frac)
        self.assertEqual((g(0.0), g(0.9)), ("runways", "taxiways"))



class TestTextureHeading(unittest.TestCase):
    def test_msfs_turns_the_other_way(self):
        import math
        sq = ring([(0, 0), (100, 0), (100, 100), (0, 100)])
        for deg, want in ((61, '299.00'), (0, '0.00'), (360, '0.00'), (-30, '30.00')):
            rows = A._pavement_rows(SimpleNamespace(aprons=[SimpleNamespace(vertices=sq, rotation=math.radians(deg))]), {}, lambda p: 2)
            self.assertEqual(rows[0].split()[:4], ['110', '2', '0.25', want])


if __name__ == "__main__":
    unittest.main()
