"""ATC flows made from the runways when X-Plane's airport has none, and the taxi network repairs that keep runway
crossings and runway routes the way X-Plane's ATC needs them (KMSP H, CYXY 02/20, CYYC, LIRF 25, NZWN 16/34)."""
import math
import unittest

import airport_layout as al
import apt_native
from test_apt_native import _layout, _rows


def _runway(lat, lon, heading, length, n1, n2, d1=0, d2=0, als1=0, als2=0):
    return al.Runway(lat=lat, lon=lon, alt_m=151.0, length_m=length, width_m=45.0, heading_true=heading,
                     surface=0x04, marking_flags=0, light_flags=0, pattern_flags=0,
                     primary=al.RunwayEnd(n1, d1, approach_system=als1), secondary=al.RunwayEnd(n2, d2, approach_system=als2))


def _flows(rows):
    """[(name, [(lo, hi, kt)], [(runway, ops, types)])] of 1000/1001/1110 rows"""
    out = []
    for r in rows:
        f = r.split()
        if f[0] == "1000":
            out.append((" ".join(f[1:]), [], []))
        elif f[0] == "1001":
            out[-1][1].append((int(f[2]), int(f[3]), int(f[4])))
        elif f[0] == "1110":
            out[-1][2].append((f[1], f[3], f[4]))
    return out


def _picked(flows, wind_from, kt):
    """the flow X-Plane picks: the first whose wind rules pass (one without rules passes any wind)"""
    for fl in flows:
        if not fl[1] or any((lo <= wind_from <= hi if lo <= hi else wind_from >= lo or wind_from <= hi) and kt <= mx
                            for lo, hi, mx in fl[1]):
            return fl
    return None


class DefaultFlows(unittest.TestCase):
    def _check_every_wind(self, flows):
        for kt in (3, 15, 40):
            for d in range(360):
                fl = _picked(flows, d, kt)
                self.assertIsNotNone(fl, f"no flow for {d:03d} at {kt} kt")
                if kt == 15:
                    for rwy, _ops, _types in fl[2]:
                        h = int(rwy.rstrip("LCR")) * 10
                        self.assertLessEqual(abs((d - h + 180) % 360 - 180), 90, f"tailwind on {rwy} for {d:03d}")
        self.assertFalse(flows[-1][1], "the last flow has no rules: no wind closes the airport")
        self.assertTrue(all(fl[1] for fl in flows[:-1]), "only the last flow is without rules")

    def test_one_runway(self):
        rows, report = apt_native.build_native_airport(_layout())
        flows = _flows(rows)
        self.assertEqual([f[0] for f in flows], ["09L flow", "27R flow", "09L catch-all"],
                         "09L has the approach lights: it is the calm-wind direction")
        self.assertIn((0, 359, 5), flows[0][1])
        self.assertEqual(flows[0][2], [("09L", "arrivals|departures", apt_native.FLOW_TYPES)])
        self.assertIn("1110 09L 118100 arrivals|departures", next(r for r in rows if r.startswith("1110 ")),
                      "the tower's frequency")
        self.assertEqual(report["ATC flows made from the runways (X-Plane's airport has none)"], 3)
        self._check_every_wind(flows)

    def test_stock_flows_are_kept(self):
        stock = ["1000 West", "1001 LHBP 000 359 999", "1110 27R 118100 arrivals|departures jets 000359 270270"]
        rows, report = apt_native.build_native_airport(_layout(), stock_block=stock)
        self.assertEqual([f[0] for f in _flows(rows)], ["West"])
        self.assertFalse(any("ATC flows" in k for k in report))

    def test_parallels_far_apart_land_on_one_and_depart_from_the_other(self):
        lay = _layout()
        m_lat = 111132.0
        lay.runways.append(_runway(47.4369 - 1500.0 / m_lat, 19.2556, 90.0, 2800.0, 9, 27, 2, 1))
        flows = _flows(apt_native.default_flows(lay, None)[0])
        self.assertEqual(flows[0][0], "09L/09R flow")
        self.assertEqual(flows[0][2], [("09L", "arrivals", apt_native.FLOW_TYPES), ("09R", "departures", apt_native.FLOW_TYPES)])
        self._check_every_wind(flows)

    def test_close_parallels_are_not_split(self):
        lay = _layout()
        lay.runways.append(_runway(47.4369 - 200.0 / 111132.0, 19.2556, 90.0, 2800.0, 9, 27, 2, 1))
        flows = _flows(apt_native.default_flows(lay, None)[0])
        self.assertEqual(flows[0][2], [("09L", "arrivals|departures", apt_native.FLOW_TYPES)])

    def test_crosswind_runway_takes_strong_crosswinds(self):
        lay = _layout()
        lay.runways.append(_runway(47.44, 19.26, 0.0, 2000.0, 36, 18))
        flows = _flows(apt_native.default_flows(lay, None)[0])
        self.assertEqual([f[0] for f in flows], ["09L flow", "27R flow", "36 crosswind flow", "18 crosswind flow", "09L catch-all"])
        self.assertEqual(_picked(flows, 10, 15)[0], "09L flow", "15 kt across: the main runway still")
        self.assertEqual(_picked(flows, 10, 30)[0], "36 crosswind flow", "30 kt across: the crosswind runway")
        self.assertEqual(_picked(flows, 100, 30)[0], "09L flow", "30 kt along: the main runway")
        self._check_every_wind(flows)

    def test_a_short_runway_is_no_crosswind_runway(self):
        lay = _layout()
        lay.runways.append(_runway(47.44, 19.26, 0.0, 600.0, 36, 18))
        self.assertEqual(len(_flows(apt_native.default_flows(lay, None)[0])), 3)


class RunwayCrossings(unittest.TestCase):
    def setUp(self):
        self.P = apt_native._Plane(47.0, 19.0)
        self.rw = _runway(47.0, 19.0, 90.0, 1000.0, 9, 27)
        self.geo = [(self.rw, (0.0, 0.0), (1000.0, 0.0))]

    def test_a_route_across_the_centreline_but_short_of_the_runway_route(self):
        """CYXY 02/20: the runway route lies 1.5 m beside the centreline; the taxi route crosses the line and stops."""
        P = self.P
        nodes = [P.latlon(0, 1.5), P.latlon(1000, 1.5), P.latlon(500, -50), P.latlon(500, 1.2), P.latlon(500, 50)]
        edges = [(0, 1, "runway", "09/27", 0), (2, 3, "taxiway_E", "H", None), (3, 4, "taxiway_E", "H", None)]
        out = apt_native._runway_crossings(edges, self.geo, nodes, P)
        self.assertEqual(len(nodes), 6)
        self.assertEqual(sum(1 for e in out if e[2] == "runway"), 2, "the runway route is split at the crossing")
        self.assertIn((2, 5, "taxiway_E", "H", None), out)
        self.assertIn((5, 4, "taxiway_E", "H", None), out, "node 3, 0.3 m from the new runway node, is replaced by it")
        self.assertFalse(any(3 in e[:2] for e in out))
        self.assertEqual(len({(min(e[:2]), max(e[:2])) for e in out}), len(out))

    def test_a_crossing_past_the_runway_routes_end(self):
        P = self.P
        nodes = [P.latlon(0, 0), P.latlon(300, 0), P.latlon(600, -50), P.latlon(600, 50)]
        edges = [(0, 1, "runway", "09/27", 0), (2, 3, "taxiway_E", "K", None)]
        out = apt_native._runway_crossings(edges, self.geo, nodes, P)
        x, y = P.xy(*nodes[4])
        self.assertAlmostEqual(x, 600.0, delta=0.01)
        self.assertAlmostEqual(y, 0.0, delta=0.01)
        self.assertIn((1, 4, "runway", "09/27", 0), out, "the runway route runs on to the crossing")
        self.assertIn((2, 4, "taxiway_E", "K", None), out)
        self.assertIn((4, 3, "taxiway_E", "K", None), out)

    def test_a_route_through_a_runway_node_is_left_alone(self):
        P = self.P
        nodes = [P.latlon(0, 0), P.latlon(500, 0), P.latlon(1000, 0), P.latlon(500, -50), P.latlon(510, 50)]
        edges = [(0, 1, "runway", "09/27", 0), (1, 2, "runway", "09/27", 0), (3, 1, "taxiway_E", "A", None),
                 (1, 4, "taxiway_E", "A", None)]
        self.assertEqual(apt_native._runway_crossings(list(edges), self.geo, nodes, P), edges)

    def test_weld_keeps_the_runway_node(self):
        """KMSP H: the crossing split made a runway node 1.85 m from the taxi route's end; welded, it stays on the runway."""
        P = self.P
        nodes = [P.latlon(500, -50), P.latlon(500, 0.5), P.latlon(0, 0), P.latlon(1000, 0), P.latlon(500, -1.35)]
        edges = [(0, 1, "taxiway_E", "H", None), (2, 4, "runway", "09/27", 0), (4, 3, "runway", "09/27", 0),
                 (1, 4, "taxiway_E", "H", None)]
        out = apt_native._join_near_misses(edges, nodes, P)
        self.assertIn((0, 4, "taxiway_E", "H", None), out)
        self.assertEqual(sorted(e[:2] for e in out if e[2] == "runway"), [(2, 4), (4, 3)])

    def test_one_edge_per_pair(self):
        edges = [(1, 2, "taxiway_E", "", None), (2, 1, "runway", "09/27", 0), (3, 3, "taxiway_E", "", None)]
        self.assertEqual(apt_native._one_edge_per_pair(edges), [(2, 1, "runway", "09/27", 0)])

    def test_split_after_bridging_joins_once(self):
        """CYYC: a link that overshoots a route by 0.5 m becomes a T, with no second edge between the same nodes."""
        P = self.P
        nodes = [P.latlon(-50, 0), P.latlon(50, 0), P.latlon(0, -20), P.latlon(0, 0.5)]
        edges = [(0, 1, "taxiway_E", "", None), (2, 3, "taxiway_E", "", None), (3, 1, "taxiway_E", "", None)]
        out = apt_native._split_crossings(edges, nodes, P)
        self.assertEqual(len({(min(e[:2]), max(e[:2])) for e in out}), len(out))


class RunwayRoutesOnTheRunway(unittest.TestCase):
    def setUp(self):
        self.P = apt_native._Plane(47.0, 19.0)
        self.rw = _runway(47.0, 19.0, 90.0, 1000.0, 9, 27)
        self.geo = [(self.rw, (0.0, 0.0), (1000.0, 0.0))]

    def test_a_runway_path_past_the_end_stops_at_the_end(self):
        """LIRF 25: the runway path ran on 62 m past the end; the taxi route there stays joined."""
        P = self.P
        nodes = [P.latlon(-62, 0), P.latlon(300, 0), P.latlon(1000, 0), P.latlon(-62, 60)]
        edges = [(0, 1, "runway", "09/27", 0), (1, 2, "runway", "09/27", 0), (0, 3, "taxiway_E", "T", None)]
        out = apt_native._clip_runway_chains(edges, self.geo, nodes, P)
        self.assertEqual(len(nodes), 5)
        x, y = P.xy(*nodes[4])
        self.assertAlmostEqual(x, 0.0, delta=0.01)
        self.assertEqual(sorted(e[:2] for e in out if e[2] == "runway"), [(1, 2), (4, 1)])
        self.assertIn((0, 4, apt_native._UNSIZED, "", None), out, "the stretch past the end is a taxi route")
        self.assertIn((0, 3, "taxiway_E", "T", None), out)

    def test_a_node_beside_the_runway_leaves_the_chain(self):
        P = self.P
        nodes = [P.latlon(0, 0), P.latlon(500, 60), P.latlon(1000, 0), P.latlon(500, 120)]
        edges = [(0, 1, "runway", "09/27", 0), (1, 2, "runway", "09/27", 0), (1, 3, "taxiway_E", "B", None)]
        out = apt_native._clip_runway_chains(edges, self.geo, nodes, P)
        self.assertEqual(sorted(e[:2] for e in out if e[2] == "runway"), [(0, 4), (4, 2)])
        self.assertIn((1, 4, apt_native._UNSIZED, "", None), out)
        self.assertIn((1, 3, "taxiway_E", "B", None), out)

    def test_a_few_metres_past_the_end_is_left(self):
        P = self.P
        nodes = [P.latlon(-3, 0.5), P.latlon(1000, 0)]
        edges = [(0, 1, "runway", "09/27", 0)]
        self.assertEqual(apt_native._clip_runway_chains(edges, self.geo, nodes, P), edges)


if __name__ == "__main__":
    unittest.main()
