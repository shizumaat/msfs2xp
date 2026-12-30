"""apt_native.build_native_airport: a complete apt.dat airport from a
decoded MSFS layout."""
import math
import unittest
from types import SimpleNamespace

import airport_layout as al
import apt_native
from geo_transform import metres_per_degree


def _layout():
    lay = al.AirportLayout(ident="LHBP", name="Budapest", region="LH", lat=47.4369, lon=19.2556, alt_m=151.0)
    rw = al.Runway(lat=47.4369, lon=19.2556, alt_m=151.0, length_m=3000.0, width_m=45.0, heading_true=90.0,
                   surface=0x04, marking_flags=(1 << 6) | 1, light_flags=0b1011, pattern_flags=0,
                   primary=al.RunwayEnd(9, 1, displaced_m=100.0, approach_system=7, reil=True,
                                        vasi=[al.Vasi(8, "L", 3.0, -30.0, 350.0)]),
                   secondary=al.RunwayEnd(27, 2))
    lay.runways.append(rw)
    # Runway centreline nodes 0-1, a hold-short node 2 north of the runway,
    # a taxiway node 3 further north, and a stand (node 4).
    m_lat, _ = metres_per_degree(47.4369)
    north = lambda m: 47.4369 + m / m_lat
    lay.taxi_points = [al.TaxiPoint(47.4369, 19.2500, 1), al.TaxiPoint(47.4369, 19.2600, 1),
                       al.TaxiPoint(north(80), 19.2600, 2), al.TaxiPoint(north(400), 19.2600, 1)]
    lay.parkings = [al.Parking(north(450), 19.2620, 180.0, 30.0, 0x0A, 0x0C, 12, airlines=["MAH", "WZZ"]),
                    al.Parking(north(450), 19.2640, 0.0, 5.0, 0x0C, 0x01, 1)]
    lay.taxi_paths = [
        al.TaxiPath(0, 1, 2, "09L", 45.0),
        al.TaxiPath(1, 2, 1, "A", 20.0, centre_lit=True),
        al.TaxiPath(2, 3, 1, "A", 23.0),
        al.TaxiPath(3, 0, 3, "", 20.0),  # parking path: end 0 = the first stand
        al.TaxiPath(3, 1, 6, "SVC", 8.0),  # vehicle road
    ]
    lay.aprons = [al.Polygon([(north(420), 19.259), (north(480), 19.259), (north(480), 19.265), (north(420), 19.265)])]
    lay.signs = [al.Sign(north(70), 19.2605, 0.0, 3, "l[A]d[09L>]")]
    lay.coms = [al.Com(6, 118100, "BUDAPEST TOWER")]
    lay.windsocks = [(north(200), 19.250)]
    return lay


def _rows(prefix, rows):
    return [r for r in rows if r.split()[0] == prefix]


class TestNativeAirport(unittest.TestCase):
    def setUp(self):
        self.rows, self.report = apt_native.build_native_airport(_layout())

    def test_header_and_metadata(self):
        self.assertEqual(self.rows[0], "1 495 0 0 LHBP Budapest")
        self.assertIn("1302 icao_code LHBP", self.rows)
        self.assertIn("1302 region_code LH", self.rows)

    def test_runway_ends_from_centre_heading_length(self):
        row = _rows("100", self.rows)[0].split()
        self.assertEqual(row[2], "15", "transparent by default -- the draped MSFS pavement shows")
        self.assertEqual(row[8], "09L")
        self.assertEqual(row[17], "27R")
        _, m_lon = metres_per_degree(47.4369)
        self.assertAlmostEqual(float(row[10]), 19.2556 - 1500.0 / m_lon, places=6)
        self.assertAlmostEqual(float(row[19]), 19.2556 + 1500.0 / m_lon, places=6)
        self.assertEqual(row[11], "100.00", "displaced threshold")
        self.assertEqual(row[13], "0", "no markings on a transparent runway")
        self.assertEqual(row[14], "2", "ALSF-II")
        self.assertEqual(row[16], "1", "REIL")
        self.assertEqual((row[5], row[6]), ("1", "3"), "centre lights on, HIRL")

    def test_native_runway_surface_option(self):
        rows, _ = apt_native.build_native_airport(_layout(), runway_surface="native")
        row = _rows("100", rows)[0].split()
        self.assertEqual(row[2], "1")
        self.assertEqual(row[13], "3", "precision markings")

    def test_papi_distance_is_measured_from_the_middle_of_the_runway(self):
        for bias, displaced, want in ((920.0, 165.0, 1498.0 - 920.0), (920.0, 0.0, 1498.0 - 920.0), (-40.0, 0.0, 300.0)):
            lay = _layout(); rw = lay.runways[0]; rw.length_m = 2996.0              # KPDX 28R; the last one is no place for a PAPI
            rw.primary.displaced_m = displaced; rw.primary.vasi[0].bias_z = bias
            row = apt_native._runway_rows(lay, False, {})[1][0].split()
            end = apt_native.runway_ends(rw)[0]
            _, m_lon = metres_per_degree(end[0])
            self.assertAlmostEqual((float(row[2]) - end[1]) * m_lon, want, delta=2)

    def test_papi_beside_the_touchdown_zone(self):
        papi = _rows("21", self.rows)
        self.assertEqual(len(papi), 1)
        parts = papi[0].split()
        self.assertEqual((parts[3], parts[5], parts[6]), ("2", "3.00", "09L"))
        self.assertGreater(float(parts[1]), 47.4369, "left of a runway landing east is north")

    def test_network_uses_real_edges_and_marks_hot_zones(self):
        edges = _rows("1202", self.rows)
        self.assertEqual(len(edges), 4)
        self.assertTrue(any(" runway 09L/27R" in e for e in edges))
        # MSFS path widths don't limit aircraft size: 18 m and wider is open to every size
        self.assertTrue(any(e.endswith("taxiway_E A") for e in edges), "the 30 m stand's way to the runway, whatever the path's width")
        rows = self.rows
        i = rows.index(next(e for e in edges if e.split()[1:3] == ["1", "2"]))
        self.assertEqual(rows[i + 1], "1204 departure 09L,27R")
        self.assertEqual(rows[i + 2], "1204 arrival 09L,27R")
        j = rows.index(next(e for e in edges if e.split()[1:3] == ["2", "3"]))
        self.assertFalse(rows[j + 1].startswith("1204"), "beyond the hold-short node is not hot")
        self.assertEqual(len(_rows("1206", self.rows)), 1, "the MSFS vehicle road")

    def test_ramp_starts(self):
        starts = _rows("1300", self.rows)
        self.assertEqual(len(starts), 1, "fuel stands aren't ramp starts")
        self.assertTrue(starts[0].endswith("180.00 gate heavy|jets A12"))
        self.assertEqual(_rows("1301", self.rows), ["1301 E airline mah wzz"])

    def test_signs_frequencies_windsock_boundary(self):
        self.assertEqual(_rows("20", self.rows)[0].split()[-1], "{@L}A{@Y}09L{^r}")
        self.assertEqual(_rows("1054", self.rows), ["1054 118100 BUDAPEST TOWER"])
        self.assertEqual(len(_rows("19", self.rows)), 1)
        self.assertEqual(len(_rows("130", self.rows)), 1)
        self.assertEqual(_rows("110", self.rows)[0].split()[1], "15")

    def test_taxi_lights_from_path_flags_when_there_are_no_light_strings(self):
        lit = [r for r in self.rows if r.startswith("111 ") and r.endswith(" 101")]
        self.assertEqual(len(lit), 1)

    def test_stock_flows_and_beacon_are_borrowed(self):
        stock = ["1 500 0 0 LHBP Budapest Liszt Ferenc", "1302 city Budapest", "1302 flatten 1",
                 "18 47.44 19.26 1 BCN", "1000 West", "1100 09L 11810 arrivals jets 000000 360359 Arr",
                 "1101 09L right"]
        rows, _ = apt_native.build_native_airport(_layout(), stock_block=stock)
        self.assertIn("1302 city Budapest", rows)
        self.assertNotIn("1302 flatten 1", rows)  # X-Plane's terrain is kept by default
        self.assertIn("18 47.44 19.26 1 BCN", rows)
        self.assertIn("1100 09L 11810 arrivals jets 000000 360359 Arr", rows)

    def test_flatten_is_an_opt_in_fallback(self):
        self.assertNotIn("1302 flatten 1", self.rows)
        self.assertIn("130 Airport Boundary", self.rows)
        ring = apt_native.airport_boundary(_layout())
        self.assertGreaterEqual(len(ring), 3)
        rows, _ = apt_native.build_native_airport(_layout(), flatten=True)
        self.assertEqual(rows.count("1302 flatten 1"), 1)
        self.assertIn("130 Airport Boundary", rows)

    def test_boundary_takes_in_furnishings_near_the_airport_only(self):
        layout = _layout()
        lat, lon = apt_native.runway_ends(layout.runways[0])[0]
        m_lat, _ = metres_per_degree(lat)
        far = (lat + 5000.0 / m_lat, lon)
        near = apt_native.points_near_airport(layout, [(lat, lon), far])
        self.assertEqual(near, [(lat, lon)])

        base = apt_native.airport_boundary(layout)
        top = max(a for a, _ in base)
        top_lon = next(o for a, o in base if a == top)
        outside = (top + 100.0 / m_lat, top_lon)  # 100 m past the boundary's northmost corner
        self.assertEqual(apt_native.points_near_airport(layout, [outside]), [outside])
        grown = apt_native.airport_boundary(layout, [outside])
        self.assertGreater(max(a for a, _ in grown), outside[0])
        rows, _ = apt_native.build_native_airport(layout, boundary_points=[outside])
        boundary_lats = []
        for r in rows[rows.index("130 Airport Boundary") + 1:]:      # the written ring is the airside one
            boundary_lats.append(float(r.split()[1]))
            if r.startswith("113 "):
                break
        self.assertGreater(max(boundary_lats), outside[0])

    def test_stock_flatten_is_not_kept_when_flatten_is_off(self):
        rows, _ = apt_native.build_native_airport(_layout(), stock_block=["1302 flatten 1"], flatten=False)
        self.assertNotIn("1302 flatten 1", rows)

    def test_flows_naming_unknown_runways_are_dropped(self):
        stock = ["1000 West", "1100 13R 11810 arrivals jets 000000 360359 Arr"]
        rows, _ = apt_native.build_native_airport(_layout(), stock_block=stock)
        self.assertFalse(_rows("1100", rows))

    def _two_runways(self, users):
        """A D stand (node 4) between two runways: wide route to 09L/27R, a narrow piece on the way to 18/36."""
        lay = _layout()
        lay.parkings = [al.Parking(47.4400, 19.2620, 180.0, 24.0, 0x0A, 0x0C, 12)]
        lay.runways.append(al.Runway(lat=47.45, lon=19.27, alt_m=151.0, length_m=2000.0, width_m=45.0, heading_true=0.0,
                                     surface=0x04, marking_flags=0, light_flags=0, pattern_flags=0,
                                     primary=al.RunwayEnd(18, 0), secondary=al.RunwayEnd(36, 0)))
        nodes = [(47.4369, 19.2600), (47.4369, 19.2620), (47.4400, 19.2680), (47.4400, 19.2700), (47.4400, 19.2620),
                 (47.4420, 19.2700)]
        edges = [(0, 1, "runway", "09L/27R", 0), (1, 4, "taxiway_F", "A", None), (4, 2, "taxiway_F", "B", None),
                 (2, 3, "taxiway_A", "B", None), (3, 5, "runway", "18/36", 1), (2, 5, "taxiway_A", "C", None)]
        out = apt_native._widen_for_stands(edges, lay, nodes, apt_native._Plane(lay.lat, lay.lon), {0: ("D", "radius")}, lay.runways, users)
        return [e[2] for e in out]

    def test_a_stand_reaches_every_runway_its_traffic_uses(self):
        """KSLC: D stands had one runway within reach and were cut off from the others by short narrow paths."""
        wide = ["runway", "taxiway_F", "taxiway_F", "taxiway_D", "runway", "taxiway_A"]
        self.assertEqual(self._two_runways({}), wide, "no flows: every runway; only the shortest way is widened")
        self.assertEqual(self._two_runways({"9L": {"jets"}, "18": {"jets", "props"}}), wide)
        self.assertEqual(self._two_runways({"9L": {"jets"}, "18": {"props"}})[3], "taxiway_A",
                         "a runway only props use needs no route for a jet stand")

    def test_runway_users_come_from_the_flows(self):
        stock = ["1000 Calm", "1100 09L 118100 arrivals|departures jets|heavy 0360 0360 x", "1100 27R 118100 arrivals props 0360 0360 x"]
        self.assertEqual(apt_native._runway_users(_layout(), stock), {"9L": {"jets", "heavy"}, "27R": {"props"}})

    def test_stock_truck_routes_reanchored_when_msfs_has_none(self):
        lay = _layout()
        lay.taxi_paths = [p for p in lay.taxi_paths if not p.is_vehicle_route]
        stock = ["1201 47.43690010 19.25000010 both s0 a", "1201 47.43690010 19.26000010 both s1 b", "1206 s0 s1 twoway"]
        rows, _ = apt_native.build_native_airport(lay, stock_block=stock)
        self.assertEqual(_rows("1206", rows), ["1206 0 1 twoway"])


class TestSigns(unittest.TestCase):
    def test_translation(self):
        self.assertEqual(apt_native.translate_sign("m[22-04]"), "{@R}22-04")
        self.assertEqual(apt_native.translate_sign("dB<"), "{@Y}B{^l}")
        self.assertIsNone(apt_native.translate_sign("l[A]#"))
        self.assertEqual(apt_native.translate_sign("A"), "{@Y}A")
        # X-Plane's space glyph is a bare "_"; "{_}" is no glyph ("Could not find tile 0" in Log.txt)
        self.assertEqual(apt_native.translate_sign("d121 30"), "{@Y}121_30")


class TestRunwayEnds(unittest.TestCase):
    def test_primary_is_behind_the_heading(self):
        rw = _layout().runways[0]
        (plat, plon), (slat, slon) = apt_native.runway_ends(rw)
        self.assertLess(plon, slon)
        _, m_lon = metres_per_degree(rw.lat)
        self.assertAlmostEqual((slon - plon) * m_lon, 3000.0, delta=0.5)
        self.assertTrue(math.isclose(plat, slat, abs_tol=1e-9))


class TestRingWinding(unittest.TestCase):
    """apt.dat pavement and boundary rings must be counter-clockwise (WED:
    "Taxiway 'Apron' is wound clock wise")."""

    @staticmethod
    def _area(rows, start_code):
        i = next(k for k, r in enumerate(rows) if r.startswith(start_code))
        pts = []
        for r in rows[i + 1:]:
            code = r.split()[0]
            if code not in ("111", "112", "113", "114"):
                break
            lat, lon = float(r.split()[1]), float(r.split()[2])
            pts.append((lon, lat))
            if code in ("113", "114"):
                break
        return sum(x0 * y1 - x1 * y0 for (x0, y0), (x1, y1) in zip(pts, pts[1:] + pts[:1]))

    def test_clockwise_apron_is_written_counter_clockwise(self):
        layout = _layout()
        for poly in layout.aprons:
            poly.vertices = list(reversed(poly.vertices))
        rows, _ = apt_native.build_native_airport(layout)
        self.assertGreater(self._area(rows, "110 "), 0)

    def test_counter_clockwise_apron_is_kept(self):
        rows, _ = apt_native.build_native_airport(_layout())
        self.assertGreater(self._area(rows, "110 "), 0)

    def test_boundary_is_counter_clockwise(self):
        rows, _ = apt_native.build_native_airport(_layout())
        self.assertGreater(self._area(rows, "130 "), 0)


class AirportNameTest(unittest.TestCase):
    STOCK = ["1 20 0 0 KPDX Portland Intl"]

    def _names(self, name, stock):
        lay = _layout(); lay.ident, lay.name = "KPDX", name
        rows, _ = apt_native.build_native_airport(lay, stock_block=stock)
        return rows[0].split(None, 5)[5], [r[5:] for r in rows if r.startswith("1200 ")]

    def test_simulator_translation_key_is_not_a_name(self):
        self.assertEqual(self._names("TT:AIRPORT.KPDX.name", self.STOCK), ("Portland Intl", ["Portland Intl"]))
        self.assertEqual(self._names("TT:AIRPORT.KPDX.name", None), ("KPDX", ["KPDX"]))

    def test_the_package_name_still_wins(self):
        self.assertEqual(self._names("Portland", self.STOCK)[0], "Portland")
        self.assertEqual(self._names("", self.STOCK)[0], "Portland Intl")


class FullLengthRunways(unittest.TestCase):
    """X-Plane's row 100: the full length, thresholds displaced (KMSP 04/22, NZAA 05R)"""

    def _run(self, stock_ends, first=(0.0, 0.0), length=2578.0):
        """a runway 04/22 along north, landing threshold to landing threshold; stock_ends: (metres longer, displaced) at each end"""
        rw = al.Runway(lat=45.0, lon=-93.0, alt_m=0.0, length_m=length, width_m=45.0, heading_true=0.0, surface=4, marking_flags=0,
                       light_flags=0, pattern_flags=0,
                       primary=al.RunwayEnd(4, 0, displaced_m=first[0], overrun_m=first[1], vasi=[al.Vasi(8, "L", 3.0, 30.0, 900.0)]),
                       secondary=al.RunwayEnd(22, 0, overrun_m=430.0, vasi=[al.Vasi(8, "L", 3.0, 30.0, 950.0)]))
        lay = SimpleNamespace(lat=45.0, lon=-93.0, runways=[rw], helipads=[])
        p, s = apt_native.runway_ends(rw)
        (a, da), (b, db) = stock_ends
        p, s = apt_native._move(*p, 180.0, a), apt_native._move(*s, 0.0, b)
        row = f"100 45.72 2 0 0.25 1 3 1 4 {p[0]:.8f} {p[1]:.8f} {da} 103 3 1 0 1 22 {s[0]:.8f} {s[1]:.8f} {db} 126 3 0 0 1"
        was = apt_native.runway_ends(rw), [r for r in self._papi(lay)]
        return rw, apt_native.full_length_runways(lay, [row]), was, lay

    def _papi(self, lay):
        rows = apt_native._runway_rows(lay, True, {})
        return [[float(x) for x in r.split()[1:3]] for part in rows for r in (part if isinstance(part, list) else [part]) if r.startswith("21 ")]

    def test_both_ends_move_out_and_the_thresholds_stay(self):
        rw, got, (ends, papi), lay = self._run(((472, 482), (305, 306)), first=(0.0, 678.0))
        self.assertEqual([n for n, _m in got], ["04", "22"])
        self.assertAlmostEqual(rw.length_m, 2578 + 472 + 305, delta=1)
        self.assertAlmostEqual(rw.primary.overrun_m, 206, delta=1); self.assertAlmostEqual(rw.secondary.overrun_m, 125, delta=1)
        for end, pos, old, way in zip((rw.primary, rw.secondary), apt_native.runway_ends(rw), ends, (0.0, 180.0)):
            at = apt_native._move(*pos, way, end.displaced_m)
            self.assertAlmostEqual(at[0], old[0], places=6); self.assertAlmostEqual(at[1], old[1], places=6)
        self.assertEqual(len(papi), 2)
        for new, old in zip(self._papi(lay), papi):
            self.assertAlmostEqual(new[0], old[0], places=6); self.assertAlmostEqual(new[1], old[1], places=6)

    def test_one_end(self):
        rw, got, (ends, _papi), _lay = self._run(((251, 252), (2, 0)))
        self.assertEqual([n for n, _m in got], ["04"])
        self.assertAlmostEqual(apt_native.runway_ends(rw)[1][0], ends[1][0], places=6); self.assertEqual(rw.secondary.displaced_m, 0.0)

    def test_ends_that_stay(self):
        for why, stock, first in (("same runway, long overrun", ((0, 0), (0, 0)), (0.0, 678.0)),
                                  ("the package states its displaced threshold", ((472, 482), (0, 0)), (100.0, 0.0)),
                                  ("X-Plane's threshold lies elsewhere", ((200, 0), (150, 60)), (0.0, 0.0))):
            rw, got, _was, _lay = self._run(stock, first)
            self.assertEqual((got, rw.length_m), ([], 2578.0), why)


if __name__ == "__main__":
    unittest.main()


class TestNetworkRepairs(unittest.TestCase):
    """The network repairs added for KDFW: crossings, near misses, MSFS 2024 path sub-records."""

    def _plane(self):
        return apt_native._Plane(47.0, 19.0)

    def test_crossing_routes_get_a_shared_node(self):
        P = self._plane()
        nodes = [P.latlon(-50, 0), P.latlon(50, 0), P.latlon(0, -50), P.latlon(0, 50)]
        edges = [(0, 1, "taxiway_F", "A", None), (2, 3, "taxiway_F", "B", None)]
        out = apt_native._split_crossings(edges, nodes, P)
        self.assertEqual(len(out), 4)
        self.assertEqual(len(nodes), 5)
        self.assertEqual(sum(1 for e in out if 4 in e[:2]), 4)

    def test_a_crossing_past_the_runways_last_exit(self):
        P = self._plane()
        nodes = [P.latlon(100, 0), P.latlon(900, 0), P.latlon(15, 50), P.latlon(15, -50)]
        edges = [(0, 1, "runway", "09/27", 0), (2, 3, "taxiway_F", "", None)]; geo = [(None, (0, 0), (1000, 0))]
        out = apt_native._split_crossings(apt_native._chains_to_crossings(edges, geo, nodes, P), nodes, P)
        self.assertEqual(sum(1 for e in out if e[4] == 0), 3, "the chain runs on to the near end, not the far one")
        self.assertTrue({n for e in out if e[4] == 0 for n in e[:2]} & {n for e in out if e[4] is None for n in e[:2]})

    def test_a_route_from_just_past_the_end_is_the_runway(self):
        geo = [(None, (0, 0), (1000, 0))]
        self.assertEqual(apt_native._on_runway_centreline((1002, 0.9), (952, 0.3), geo), 0)
        self.assertIsNone(apt_native._on_runway_centreline((1050, 0), (1000, 0), geo))

    def test_overshoot_becomes_a_t_junction(self):
        P = self._plane()
        nodes = [P.latlon(-50, 0), P.latlon(50, 0), P.latlon(0, -50), P.latlon(0, 0.5)]
        edges = [(0, 1, "taxiway_F", "A", None), (2, 3, "taxiway_F", "B", None)]
        out = apt_native._split_crossings(edges, nodes, P)
        self.assertEqual(len(nodes), 4, "no new node: B's end is the join")
        self.assertIn((0, 3, "taxiway_F", "A", None), out)
        self.assertIn((3, 1, "taxiway_F", "A", None), out)

    def test_near_miss_nodes_are_welded(self):
        P = self._plane()
        nodes = [P.latlon(0, 0), P.latlon(100, 0), P.latlon(101, 0), P.latlon(200, 0)]
        edges = [(0, 1, "taxiway_F", "A", None), (2, 3, "taxiway_F", "A", None)]
        out = apt_native._join_near_misses(edges, nodes, P)
        self.assertEqual({n for e in out for n in e[:2]}, {0, 1, 3})

    def test_msfs2024_path_sub_record_is_skipped(self):
        import struct
        def path(start, end, kind):
            b = bytearray(48)
            struct.pack_into("<HHB", b, 0, start, 0, kind)
            struct.pack_into("<f", b, 8, 20.0)
            struct.pack_into("<H", b, 46, end)
            return bytes(b)
        extra = struct.pack("<HI", 0x00D5, 44) + bytes(38)
        body = path(0, 1, 1) + extra + path(1, 2, 2)
        rec = struct.pack("<HIH", 0x00D4, 8 + len(body), 2) + body
        out = al._parse_taxi_paths(rec)
        self.assertEqual([(p["start"], p["end"], p["kind"]) for p in out], [(0, 1, 1), (1, 2, 2)])
