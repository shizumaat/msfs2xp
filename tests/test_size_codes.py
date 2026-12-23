"""size_codes: aircraft size letters of stands and taxi routes, without a guess that is too large (owner 2026-12-23)."""
import unittest

import airport_layout as al
import apt_native
import size_codes as S
import terrain_patch
from geo_transform import metres_per_degree
from test_apt_native import _layout, _rows

LAT, LON = 47.4369, 19.2556
M_LAT, M_LON = metres_per_degree(LAT)
at = lambda x, y: (LAT + y / M_LAT, LON + x / M_LON)
row = lambda code, x, y, *rest: " ".join([code, *(f"{v:.8f}" for v in at(x, y)), *map(str, rest)])


def _flat(la, lo):
    return (lo, la)


def _stock(*lines):
    return S.Stock(lines, _flat)


NONE = _stock()


class TestStands(unittest.TestCase):
    def test_a_737_stand_is_c(self):
        self.assertEqual([S.stand_letter(r) for r in (5.0, 12.0, 18.0, 22.0, 26.0, 33.0)], list("ABCCDE"))

    def test_never_guessed_f(self):
        self.assertEqual(S.stand_letter(40.0), "E")
        self.assertEqual(S.runway_letter(80.0), "E")

    def test_a_45_m_runway_is_e_and_a_narrow_one_caps(self):
        self.assertEqual(S.runway_letter(45.0), "E")
        self.assertEqual(S.stand_sizes([((0, 0), 33.0)], NONE, S.runway_letter(23.0)), [("B", "radius")])

    def test_xplanes_stand_answers_once_for_the_nearest(self):
        stock = _stock("1300 0 0 90 gate jets A1", "1301 F airline")
        self.assertEqual(S.stand_sizes([((15, 0), 18.0), ((3, 0), 18.0), ((60, 0), 18.0)], stock),
                         [("C", "radius"), ("F", "xplane"), ("C", "radius")])


class TestRoutes(unittest.TestCase):
    """runway 0-1 along y = 0; taxiway up from 1 to 2, on to 3, stand 4 off 3"""
    XY = [(0, 0), (1000, 0), (1000, 200), (1000, 400), (1050, 400), (1000, 900)]
    EDGES = [(0, 1, "runway", "09/27", 0), (1, 2, "taxiway_", "A", None), (2, 3, "taxiway_", "A", None), (3, 4, "taxiway_", "", None),
             (3, 5, "taxiway_", "B", None)]
    ENDS = [(0, 0), (1000, 0)]

    def sizes(self, stands, stock=NONE, cap="E"):
        return S.route_sizes(self.EDGES, self.XY, stands, self.ENDS, stock, cap)

    def test_the_stands_way_to_the_runway(self):
        got = self.sizes({4: "C"})
        self.assertEqual(got[:4], [None, ("C", "stand"), ("C", "stand"), ("C", "stand")])
        self.assertEqual(got[4], ("C", "neighbour"), "no stand goes that way")

    def test_xplanes_taxiway_first_and_its_name_goes_on(self):
        stock = _stock("1201 100 1000 both 0", "1201 210 1000 both 1", "1202 0 1 twoway taxiway_B A")
        got = self.sizes({4: "E"}, stock)
        self.assertEqual(got[1:3], [("B", "xplane"), ("B", "continued")])
        self.assertEqual(got[3], ("E", "stand"), "a lead-in is its stand's size")

    def test_a_taxiway_across_or_far_off_says_nothing(self):
        stock = _stock("1201 100 950 both 0", "1201 100 1050 both 1", "1201 0 1030 both 2", "1201 200 1030 both 3",
                       "1202 0 1 twoway taxiway_F", "1202 2 3 twoway taxiway_F")
        self.assertEqual(self.sizes({4: "C"}, stock)[1], ("C", "stand"))

    def test_f_is_never_guessed_for_a_through_route(self):
        self.assertEqual(self.sizes({4: "F"})[1:4], [("E", "stand"), ("E", "stand"), ("F", "stand")])

    def test_nothing_to_go_by_is_not_the_largest(self):
        self.assertEqual({s for s in self.sizes({}) if s}, {(S.DEFAULT, "default")})
        self.assertEqual({s for s in self.sizes({}, cap="A") if s}, {("A", "default")})


class TestAirport(unittest.TestCase):
    def test_a_stand_is_never_shut_in(self):
        lay = _layout()                               # its 30 m stand (E) behind a taxiway X-Plane has as B
        stock = [row("1201", 331, 90, "both", 0), row("1201", 331, 390, "both", 1), "1202 0 1 twoway taxiway_B A"]
        rows, _ = apt_native.build_native_airport(lay, stock_block=stock)
        self.assertTrue(all(r.split()[4] == "taxiway_E" for r in _rows("1202", rows) if r.split()[4] != "runway"))
        self.assertIn("access", {z["size_from"] for z in lay.route_sizes})
        self.assertEqual(lay.route_sizes and len(lay.route_sizes), len([r for r in _rows("1202", rows) if r.split()[4] != "runway"]))

    def test_the_terrain_file_says_where_each_size_came_from(self):
        lay = _layout()
        rows, _ = apt_native.build_native_airport(lay)
        doc = terrain_patch.sizes(lay)
        self.assertEqual([s["size"] for s in doc["stands"]], [r.split()[1] for r in _rows("1301", rows)])
        self.assertEqual({s["size_from"] for s in doc["stands"]}, {"radius"})
        self.assertEqual(doc["runways"], [{"ends": ["09L", "27R"], "width_m": 45.0, "recorded_width_m": 45.0, "markings": [3, 3], "from": "package"}])

    def test_a_runway_with_its_shoulders_counted_in(self):
        lay = _layout()
        lay.runways[0].width_m = 81.0
        lay.runways[0].painted = True
        (la, lo), (lb, lob) = apt_native.runway_ends(lay.runways[0])
        stock = [f"100 45.72 1 0 0.25 0 2 0 9L {la} {lo} 0 0 3 0 0 0 27R {lb} {lob} 0 0 2 0 0 0"]
        rows, _ = apt_native.build_native_airport(lay, stock_block=stock, runway_surface="native")
        fact, = apt_native.runway_facts(lay, stock)
        self.assertEqual((fact["width_m"], fact["recorded_width_m"], fact["markings"], fact["from"]), (45.72, 81.0, [3, 2], "xplane"))
        self.assertEqual(_rows("100", rows)[0].split()[1], "81.00", "the runway itself is written as the package has it")


if __name__ == "__main__":
    unittest.main()
