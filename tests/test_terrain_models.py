"""ground a package draws as a model instead of shaping it (KMRY's terraces, 2026-12-21)"""
import unittest

import numpy as np

try:
    import shapely
    import terrain_contract as C
    import terrain_models as M
except ImportError:
    M = None


def sheet(x0, y0, x1, y1, z0, z1=None, up=True):
    """a level sheet, or one that climbs from z0 at x0 to z1 at x1, as (points MSL, triangles)"""
    z1 = z0 if z1 is None else z1
    v = np.array([(x0, y0, z0), (x1, y0, z1), (x1, y1, z1), (x0, y1, z0)], float); t = np.array([(0, 2, 1), (0, 3, 2)])
    return v, t if up else t[:, ::-1]


@unittest.skipIf(M is None, 'no shapely')
class TestModels(unittest.TestCase):
    hill = staticmethod(lambda q: np.full(len(q), 70.0))
    none = property(lambda self: shapely.Polygon())

    def test_terraces(self):
        steps = [sheet(0, 0, 20, 60, 50.0), sheet(20, 0, 40, 60, 54.0), sheet(40, 0, 60, 60, 58.0, 66.0)]
        got = M.ground({'terraces': steps}, self.hill, self.none)
        self.assertGreater(sum(g.area for g, _, _ in got), 0.93 * 3600)
        for g, z, key in got:
            q = shapely.get_coordinates(g); x = q[:, 0]; h = z(q)
            want = np.where(x < 20, 50.0, np.where(x < 40, 54.0, 58.0 + (x - 40) * 0.4))
            self.assertLess(np.abs(h - (want - M.CLEAR_M)).max(), 0.15)
            self.assertTrue(all(abs(g.distance(shapely.LineString([(w, 0), (w, 60)]))) > M.GAP_M - 0.01 for w in (20, 40)))      # the walls are gaps

    def test_a_wall_and_its_low_side(self):
        # two terraces, 70 and 63, and the wall between them, drawn down to 58 under the lower one: its foot is not the ground beside it
        wall = (np.array([(10, 0, 58), (10, 30, 58), (10, 30, 70.3), (10, 0, 70.3)], float), np.array([(0, 1, 2), (0, 2, 3)]))
        parts = [sheet(-20, 0, 10, 30, 70), sheet(10, 0, 40, 30, 63), wall]
        (line, tops, feet, side, low), = M.walls(parts)
        self.assertEqual((sorted({round(float(x), 2) for x, _ in line}), set(tops), set(feet), side), ([10.0], {70.3}, {58.0}, 'left')); self.assertEqual(low, [63.0])
        d = line[-1] - line[0]; self.assertLess(d[1], 0)                      # the low side, east, on its left
        self.assertEqual(M.walls([sheet(-20, 0, 40, 30, 63), wall]), [])      # a fence

    def test_what_is_no_ground(self):
        steps = [sheet(0, 0, 60, 60, 50.0)]
        self.assertEqual(M.ground({'roof': [sheet(0, 0, 60, 60, 80.0)]}, self.hill, self.none), [])                          # over the terrain
        self.assertEqual(M.ground({'tunnel': steps + [sheet(0, 0, 60, 60, 55.0, up=False)]}, self.hill, self.none), [])        # its ceiling on top
        self.assertEqual(M.ground({'station': steps, 'roof': [sheet(-5, -5, 65, 65, 56.0)]}, lambda q: np.full(len(q), 53.0), self.none), [])   # under a roof
        self.assertEqual(M.ground({'small': [sheet(0, 0, 20, 20, 50.0)]}, self.hill, self.none), [])
        self.assertEqual(M.ground({'shaped': steps}, self.hill, shapely.box(0, 0, 60, 50)), [])                              # the author's own ground there

    def test_an_unseen_sheet_over_everything(self):
        steps = [sheet(0, 0, 60, 60, 50.0)]
        self.assertEqual(len(M.ground({'road': steps, 'train': [sheet(-600, -600, 700, 700, 53.0)]}, self.hill, self.none)),
                         len(M.ground({'road': steps}, self.hill, self.none)))

    def test_a_slab_is_no_ground(self):
        self.assertEqual(M.ground({'ramp': [sheet(0, 0, 60, 60, 50.0), sheet(0, 0, 60, 60, 49.3, up=False)]}, self.hill, self.none), [])

    def test_a_wall_that_ends_in_a_terrace(self):
        # two levels 4 m apart, joined past y = 60 by a bank: one terrace, with a wall inside it
        v = [sheet(0, 0, 20, 60, 50.0), sheet(20, 0, 40, 60, 54.0), sheet(0, 60, 40, 90, 50.0, 54.0)]
        got = M.ground({'terraces': v}, self.hill, self.none)
        self.assertGreater(sum(g.area for g, _, _ in got), 3000)
        for g, _, _ in got:
            self.assertGreater(g.distance(shapely.LineString([(20, 0), (20, 57)])), M.GAP_M - 0.01)

    def test_keeps_off_other_ground(self):
        road = shapely.box(-10, 20, 70, 28)
        got = M.ground({'terraces': [sheet(0, 0, 60, 60, 50.0)]}, self.hill, road)
        self.assertGreater(min(g.distance(road) for g, _, _ in got), M.GAP_M - 0.01)

    def test_pavement_is_left_out(self):
        two = [sheet(0, 0, 60, 60, 50.0), sheet(60, 0, 100, 60, 55.0)]            # a taxi route over the lower one
        got = M.ground({'sheet': two}, self.hill, self.none, shapely.LineString([(-10, 30), (30, 30)]).buffer(5))
        self.assertTrue(got)
        self.assertGreater(min(g.bounds[0] for g, _, _ in got), 60)

    def test_a_row_outside_its_tile(self):
        text = ['OBJECT_DEF objects/a.obj', 'OBJECT 0 -111.5 33.4 0', 'OBJECT 0 -112.0058 33.4 0', 'OBJECT_MSL 0 -111.9 33.2 300 0']
        bad = C.outside('Earth nav data/+30-120/+33-112.dsf', text)
        self.assertEqual(len(bad), 1); self.assertIn('row 1 (objects/a.obj)', bad[0])

    def test_the_file_may_carry_it(self):
        ring = [[-97.0, 32.0, 50.0], [-96.999, 32.0, 50.0], [-96.999, 32.001, 50.0], [-97.0, 32.001, 50.0], [-97.0, 32.0, 50.0]]
        f = lambda kind, **p: {'type': 'Feature', 'geometry': {'type': 'Polygon', 'coordinates': [ring]}, 'properties': {'kind': kind, 'structure': 1, **p}}
        doc = lambda *fs, fixed=None: {'schema': C.SCHEMA, 'structures': [{'id': 1, 'name': 'a'}], 'features': list(fs),
                                       'objects': {'x.dsf': {'rows': 1, 'msl_rows': 1, 'fixed': {'1': [[0, 0]]}}} if fixed else {}}
        self.assertEqual(C.check(doc(f('floor', source='model'))), [])
        self.assertTrue(C.check(doc(f('floor', source='guess'))))
        self.assertEqual(C.check(doc(f('floor', source='model'), fixed=True)), [])      # msfs_structures.json gives the height of what has no ground of the author's


if __name__ == '__main__':
    unittest.main()
