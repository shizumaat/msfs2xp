"""terrain_write on a made-up airport: a terminal on a plate, a taxiway bridge over a road cut, a hangar on unshaped ground"""
import collections
import math
import unittest

import numpy as np

try:
    import shapely
    import terrain_contract as C
    import terrain_write as W
except ImportError:
    W = None

K = (111412.84 * math.cos(math.radians(10)), 111132.954 - 559.822 * math.cos(math.radians(20)))
at = lambda x, y, *z: [20 + x / K[0], 10 + y / K[1], *z]


def box(x0, y0, x1, y1, z0, z1):
    """a closed box as an X-Plane mesh (x east, y up, z south) round the point 10 N 20 E"""
    v = np.array([(x, z, -y) for z in (z0, z1) for x, y in ((x0, y0), (x1, y0), (x1, y1), (x0, y1))], float)
    t = [(0, 1, 2), (0, 2, 3), (4, 5, 6), (4, 6, 7)] + [f for i in range(4) for j in ((i + 1) % 4,) for f in ((i, j, j + 4), (i, j + 4, i + 4))]
    return v, np.array(t)


def plate(x0, y0, x1, y1, z, layer):
    c = [(x0, y0), (x1, y0), (x1, y1), (x0, y1), (x0, y0)]
    return {'type': 'Feature', 'geometry': {'type': 'Polygon', 'coordinates': [[at(*p) for p in c]]},
            'properties': {'kind': 'flatten', 'z_m': z, 'layer': layer, 'falloff_m': 0}}


def ring(*c):
    rows = ['110 1 0.25 0 x'] + [f'111 {at(x, y)[1]:.9f} {at(x, y)[0]:.9f}' for x, y in c]
    return rows[:-1] + [rows[-1].replace('111', '113', 1)]


def airport():
    """(the package's ground, the objects as terrain_write.build takes them, the lines of apt.dat)"""
    fc = {'features': [plate(0, 0, 200, 100, 102.0, 0),                                       # the terminal's plate
                       plate(0, -60, 200, 0, 104.0, 0),                                       # a hangar's, 2 m higher: a wall between
                       {'type': 'Feature', 'geometry': {'type': 'LineString', 'coordinates': [at(230, -100, 95), at(230, 200, 95)]},
                        'properties': {'kind': 'ribbon', 'width_m': 30.0, 'layer': 1, 'falloff_m': 0}}]}
    objects = [('ground', 10, 20, 0, 0.0, *box(500, 500, 560, 540, 0, 12)),                   # 0 a hangar on unshaped ground
               ('msl', 10, 20, 0, 102.0, *box(20, 0.5, 120, 80, 0, 15)),                       # 1 the terminal
               ('msl', 10, 20, 0, 102.0, *box(210, 110, 250, 150, -1, 0)),                    # 2 the bridge, its road at 95
               ('msl', 10, 20, 0, 102.0, *box(60, 40, 61, 41, 5, 6)),                         # 3 a chair inside the terminal
               ('msl', 10, 20, 0, 104.0, *box(30, -50, 110, -0.5, 0, 10)),                      # 4 the hangar on the higher plate
               ('msl', *at(800, 800)[1::-1], 0, 100.0, None, None)]                           # 5 a light away from all of them
    node = lambda n, x, y: '1201 %.9f %.9f both %d n%d' % (at(x, y)[1], at(x, y)[0], n, n)
    runway = '100 45 1 0 0.25 1 2 1 09 %.9f %.9f 0 0 3 0 0 0 27 %.9f %.9f 0 0 3 0 0 0' % (*at(-600, 300)[1::-1], *at(1400, 300)[1::-1])
    apt = ['1 330 0 0 TEST Made-up airport', runway] + ring((-200, 110), (600, 110), (600, 150), (-160, 150), (-160, 280), (-200, 280)) + [
        node(0, -180, 130), node(1, 600, 130), node(2, -180, 300), '1202 0 1 twoway taxiway_E A', '1202 0 2 twoway taxiway_E A']
    return fc, objects, apt


@unittest.skipIf(W is None, 'no shapely')
class TestWrite(unittest.TestCase):
    def test_an_airport(self):
        fc, objects, apt = airport(); tiles = {'a.dsf': objects}
        doc, air, follow, routes = W.build(fc, 'TEST', tiles, apt, log=lambda m: None, terrain=lambda la, lo: 99.0)
        self.assertEqual(C.check(doc, airside=shapely.transform(air, C.metres(doc)), routes=shapely.transform(routes, C.metres(doc))), [])
        kinds = [f['properties']['kind'] for f in doc['features']]
        self.assertEqual(kinds.count('deck'), 1); self.assertIn('floor', kinds); self.assertIn('portal', kinds); self.assertIn('wall', kinds)
        self.assertEqual({f['properties']['z'] for f in doc['features'] if f['properties']['kind'] == 'pad'}, {102.0, 104.0, None})
        self.assertEqual(follow, {('a.dsf', 5): 1.0})
        fixed = lambda: {n: k for k, runs in doc['objects']['a.dsf']['fixed'].items() for a, b in runs for n in range(a, b + 1)}
        f = fixed(); self.assertEqual(sorted(f), [1, 2, 3, 4]); self.assertEqual(f[1], f[3]); self.assertEqual(f[1], f[2])   # the terminal and the road beside it move as one
        ends = [f for f in doc['features'] if f['properties']['kind'] == 'contact' and f['geometry']['coordinates'][0][2] == 102.0]
        self.assertTrue(ends)                                                                # the taxiway meets the deck
        self.assertEqual(W.follow_terrain(doc, tiles, follow), {'a.dsf': [0, 1, 2, 3, 4, 5]}); self.assertEqual(sorted(fixed()), [1, 2, 3, 4])

    def test_rows_change_places(self):
        doc = {'objects': {'a': {'fixed': {'1': [[1, 1], [3, 3]], '2': [[2, 2]]}}}}; row = lambda k, h: (k, 0, 0, 0, h, None, None)
        tiles = {'a': [row('msl', 5.0), row('msl', 1.0), row('msl', 2.0), row('msl', 3.0), row('agl', 4.0)]}
        self.assertEqual(W.follow_terrain(doc, tiles, {('a', 0): 0.0}), {'a': [0, 1, 2, 3, 4]})
        self.assertEqual(W.follow_terrain(doc, tiles, {('a', 0): 2.0}), {'a': [1, 2, 3, 0, 4]})
        self.assertEqual(doc['objects']['a']['fixed'], {'1': [[0, 0], [2, 2]], '2': [[1, 1]]})

    def test_what_shares_a_structure(self):
        def run(*boxes):
            group = W._Groups(len(boxes)); mesh = [(v[:, [0, 2, 1]] * [1, -1, 1], t) for v, t in (box(*b) for b in boxes)]; keys = [(str(n),) for n in range(len(boxes))]
            W._neighbours({k: m[0] for k, m in zip(keys, mesh)}, {k: [m] for k, m in zip(keys, mesh)}, {k: n for n, k in enumerate(keys)}, group, lambda m: None)
            return len({group(n) for n in range(len(boxes))})
        self.assertEqual(run((0, 0, 50, 40, 0, 10), (50.1, 10, 90, 30, 0, 8)), 1)            # two halls wall to wall
        self.assertEqual(run((0, 0, 50, 40, 0, 10), (52, 10, 90, 30, 0, 8)), 2)
        self.assertEqual(run((0, 0, 50, 40, 0, 10), (50.1, 10, 900, 30, 0, 8)), 2)           # a hall and a track that leads far away
        self.assertEqual(run((0, 0, 80, 12, 5, 7), (110, 0, 190, 12, 6, 8)), 1)              # two spans of one bridge
        self.assertEqual(run((0, 0, 80, 12, 5, 7), (110, 0, 190, 12, 12, 14)), 2)            # one road over another
        self.assertEqual(run((0, 0, 80, 12, 5, 7), (40, 30, 120, 42, 5.5, 7.5)), 1)          # side by side in steps
        self.assertEqual(run((0, 0, 80, 12, 5, 7), (0, 70, 80, 82, 5, 7)), 2)                # too far apart

    def test_parts_of_one_model(self):
        W.ONE_UNIT = False; self.addCleanup(setattr, W, 'ONE_UNIT', True)
        fc, objects, apt = airport(); objects = objects + [('msl', 10, 20, 0, 102.0, *box(600, -300, 630, -270, 0, 5))]
        for parts in (None, {('a.dsf', 1): 'm', ('a.dsf', 6): 'm'}):                             # the other part stands far from the first
            doc, _, _, _ = W.build(fc, 'TEST', {'a.dsf': objects}, apt, log=lambda m: None, terrain=lambda la, lo: 99.0, parts_of=parts)
            f = {n: k for k, runs in doc['objects']['a.dsf']['fixed'].items() for a, b in runs for n in range(a, b + 1)}
            self.assertEqual(f[1] == f[6], parts is not None)

    def test_what_rests_on_a_building(self):
        hall = (lambda v, t: (v[:, [0, 2, 1]] * [1, -1, 1] + [0, 0, 100], t))(*box(0, 0, 50, 40, 0, 10))
        for z, rests in ((110.0, True), (112.0, False)):
            crate = (lambda v, t: (v[:, [0, 2, 1]] * [1, -1, 1] + [0, 0, z], t))(*box(10, 10, 14, 12, 0, 2))
            owner = {'hall': 7}; W._resting({'hall': hall[0], 'crate': crate[0]}, {'hall': (0,) * 6 + (hall[1],), 'crate': (0,) * 6 + (crate[1],)}, ['hall'], owner, {}, ['hall'])
            self.assertEqual(owner.get('crate'), 7 if rests else None)

    def test_taxi_routes_cross_deck_ends(self):
        deck = shapely.box(0, 0, 70, 140); lanes = [shapely.LineString([(35, -50), (35, 200)]), shapely.LineString([(-50, 70), (-10, 70)])]
        self.assertEqual(sorted(tuple(sorted(r[:, 1])) for r in W._crossed(deck, lanes)), [(0.0, 0.0), (140.0, 140.0)])

    def test_airside_edges_lie_within_the_slope(self):
        def edge(x, z, weight, cut=False):
            q = np.array([[x, 0.0], [x, 10.0]]); return {'q': q, 'p': q, 'h': np.full(2, z), 'z': np.full(2, z), 'weight': weight, 'cut': cut, 'out': 9.0, 'side': 'left'}
        a, b, c = edge(0, 10.0, 5), edge(100, 11.4, 1), edge(100, 13.0, 1)
        self.assertEqual(len(W._one_pavement([a, b])[0]), 2); meets, off = W._one_pavement([a, c])
        self.assertTrue(meets == [a] and off[0][0] is c)
        meets, off = W._one_pavement([edge(0, 5.0, 100, True)]); self.assertEqual((meets, off[0][1].tolist()), ([], [9.0, 9.0]))


    def test_the_whole_airport_is_one_unit(self):
        """Owner 2026-12-20: all the author's levelled ground, its decks and every object of fixed height move as one; ground with
        no height of the author's (the hangar's) gets none guessed and stays apart"""
        fc, objects, apt = airport()
        doc, air, _, routes = W.build(fc, 'TEST', {'a.dsf': objects}, apt, log=lambda m: None, terrain=lambda la, lo: 99.0)
        self.assertEqual(C.check(doc, airside=shapely.transform(air, C.metres(doc)), routes=shapely.transform(routes, C.metres(doc))), [])
        held = {f['properties']['structure'] for f in doc['features'] if f['properties'].get('z') is not None or f['properties']['kind'] != 'pad'}
        self.assertEqual(len(held), 1); self.assertEqual(set(doc['objects']['a.dsf']['fixed']), {str(min(held))})
        free = [f for f in doc['features'] if f['properties']['kind'] == 'pad' and f['properties'].get('z') is None]
        self.assertTrue(all(f['properties']['structure'] not in held and 'z_from' not in f['properties'] for f in free))

    def test_a_ramp_keeps_the_heights_of_its_line(self):
        """Owner 2026-12-20: a bent ramp is written as the author drew it, each point at its own height, not cut into planes"""
        fc, objects, apt = airport()
        fc['features'][2] = {'type': 'Feature', 'geometry': {'type': 'LineString', 'coordinates': [at(230, -100, 95), at(260, 50, 98), at(230, 200, 101)]},
                             'properties': {'kind': 'ribbon', 'width_m': 30.0, 'layer': 1, 'falloff_m': 0}}
        doc, _, _, _ = W.build(fc, 'TEST', {'a.dsf': objects[:2]}, apt, log=lambda m: None, terrain=lambda la, lo: 99.0)
        floors = [np.array(f['geometry']['coordinates'][0]) for f in doc['features'] if f['properties']['kind'] == 'floor']
        z = np.concatenate([f[:, 2] for f in floors])
        self.assertAlmostEqual(z.min(), 95.0, delta=0.05); self.assertAlmostEqual(z.max(), 101.0, delta=0.05)
        self.assertLessEqual(len(floors), 2)                                  # one piece each side of the bend
        p = (np.concatenate([f[:, :2] for f in floors]) - [20, 10]) * K                 # ends where the line ends: no square caps
        for start, nxt in (((230, -100), (260, 50)), ((230, 200), (260, 50))):
            d = np.subtract(nxt, start) / np.hypot(*np.subtract(nxt, start))
            self.assertGreater(((p - start) @ d).min(), -0.5)

    def test_a_deck_over_a_narrow_strip(self):
        """KPHX TaxiwayBridgeB: two faces of 10006 m2 over a road strip 14 m wide; the faces' sample points miss it"""
        road = lambda q: np.where(np.abs(np.asarray(q)[:, 1] - 24.5) <= 7.0, 95.0, np.nan)          # between the sample rows
        v = np.array([(0, 0, 101), (100, 0, 101), (100, 100, 101), (0, 100, 101)], float)
        slab = (v, np.array([(0, 1, 2), (0, 2, 3)]))
        lanes = [shapely.LineString([(50, -50), (50, 150)])]; strip = shapely.box(-50, 17.5, 150, 31.5)
        self.assertEqual(W._decks([slab], road, lanes, road), [])                                   # by sample points alone
        d = W._decks([slab], road, lanes, road, strip); self.assertEqual(len(d), 1); self.assertGreater(d[0][0].area, 9000)


class TestOnGround(unittest.TestCase):
    @unittest.skipIf(W is None, 'no shapely')
    def test_a_deck_stops_where_the_authors_ground_carries_it(self):
        """KDFW 2026-12-20: a bridge's end rests on the author's pad 1.3 m above its underside: that is ground, not a deck over it"""
        deck = shapely.box(0, 0, 100, 40); pad = shapely.box(80, -10, 120, 50)
        z_at = lambda q: np.where(shapely.contains_xy(pad, *np.asarray(q).T), 101.5, np.nan)
        out = W._on_ground(deck, lambda q: np.full(len(q), 102.0), lambda q: np.full(len(q), 100.2), z_at, [pad])
        self.assertEqual(len(out), 1); self.assertAlmostEqual(out[0][0].area, 80 * 40, delta=1.0)
        self.assertEqual(W._on_ground(deck, lambda q: np.full(len(q), 102.0), lambda q: np.full(len(q), 100.2),
                                      lambda q: np.full(len(q), 95.0), [pad])[0][0], deck)     # ground well below: all deck


@unittest.skipIf(W is None, 'no shapely')
class TestAirsideOnly(unittest.TestCase):
    """what aircraft only drive over is left to XPTerrainBuilder (KMFR, KDFW 2026-12-20)"""
    def gone(self, shapes, paved, strips=None, lanes=(), solid=None, cover=None):
        import shapely, msfs_patch as P
        E = shapely.Polygon(); level = lambda q: np.full(len(q), 5.0)
        stack = []
        for g, kind in shapes:
            s = P._Shape(kind, 0, [g], level); stack.append(s)
        reach = shapely.union_all(list(lanes)) if lanes else E
        return W._airside_only(stack, paved, strips or E, list(lanes), reach, cover or E, solid or E)

    def test_no_ground_is_made_up_under_a_building_the_author_shaped_none_for(self):
        # KMRY: 2.5 m of it stood in the terminal's ground floor
        fc, objects, apt = airport(); objects = objects + [('msl', 10, 20, 0, 101.0, *box(700, 700, 760, 740, 0, 12))]
        doc, *_ = W.build(fc, 'TEST', {'a.dsf': objects}, apt, log=lambda m: None, terrain=lambda la, lo: 99.0); to_m = lambda q: np.array([[(x - 20) * K[0], (y - 10) * K[1]] for x, y, *_ in q])
        for f in doc['features']:
            c = f['geometry']['coordinates']; q = to_m(c[0] if f['geometry']['type'] == 'Polygon' else c)
            self.assertFalse(((q > 690) & (q < 770)).all(1).any() and f['properties'].get('z') is not None, f['properties'])

    def test_the_authors_ground_keeps_its_wall_where_a_building_stands_beyond_it(self):
        # KMRY's terminal: apt.dat's pavement covers it as well, and 33 m of wall went from the ramp's edge once the building stood lower
        def behind(objects, apt):
            """how much of the plate's edge behind the house has a wall, and the contacts there"""
            import shapely
            fc, _, _ = airport(); fc['features'].append(plate(360, 0, 400, 100, 90.0, 0)); logs = []; edge = shapely.box(399.5, 21, 400.5, 79); out = collections.Counter()
            doc, *_ = W.build(fc, 'TEST', {'a.dsf': objects}, apt, log=logs.append, terrain=lambda la, lo: 99.0); self.assertEqual(C.check(doc), [])
            for f in doc['features']:
                if f['geometry']['type'] == 'LineString':
                    line = shapely.LineString([((x - 20) * K[0], (y - 10) * K[1]) for x, y, *_ in f['geometry']['coordinates']]); out[f['properties']['kind']] += line.intersection(edge).length
                    if f['properties']['kind'] == 'wall' and line.intersects(edge):
                        self.assertAlmostEqual(min(f['properties']['foot']), 90.0, 2); self.assertTrue(f['properties']['flush'])
            return out, any('no ground written under' in m for m in logs)
        _, objects, apt = airport(); apt = apt[:2] + ring((-200, -60), (600, -60), (600, 280), (-200, 280)) + apt[-5:]
        house = ('msl', 10, 20, 0, 90.6, *box(400.5, 20, 460, 80, 0, 12))
        free, _ = behind(objects, apt); built, made_up = behind(objects + [house], apt)
        self.assertTrue(made_up); self.assertGreater(free['wall'], 57.0); self.assertGreater(built['wall'], 57.0); self.assertEqual(built['contact'], free['contact'])

    def test_a_ramp_that_climbs_past_the_pavement_keeps_the_wall_of_its_cut(self):
        # KPHX's ramps: a few cm over the pavement at the top, 6 m under it at the foot, and none of their 60 m of wall was written
        q = np.array([[0.0, 0], [10, 0], [20, 0], [60, 0]]); ramp = np.array([343.20, 343.20, 343.14, 337.13]); (p, high, low), = W._one_sided(q, np.full(4, 343.17), ramp)
        self.assertAlmostEqual(p[0, 0], 15.0); self.assertEqual(p[-1, 0], 60.0); self.assertAlmostEqual(high[0], low[0]); self.assertTrue((high >= low - 1e-9).all())
        self.assertEqual(W._one_sided(q, ramp, ramp + 0.03), []); self.assertEqual(W._one_sided(q, np.array([350.0, 350, 330, 330]), ramp), [])
        (whole, *_), = W._one_sided(q, np.full(4, 350.0), ramp); self.assertEqual(len(whole), 4)

    def test_what_goes_and_what_stays(self):
        import shapely
        apron, house = shapely.box(0, 0, 300, 200), shapely.box(100, 50, 160, 100); lane = shapely.LineString([(0, 150), (300, 150)])
        g = self.gone([(apron, 'flatten')], apron, lanes=[lane], solid=house)
        self.assertAlmostEqual(g.area, apron.area - 70 * 60, delta=1)                       # the apron goes, the building's ground stays and 5 m round it
        self.assertAlmostEqual(g.distance(house), 5, delta=0.02)
        g = self.gone([(shapely.box(0, 200, 300, 230), 'ribbon'), (apron, 'flatten')], apron, lanes=[lane])
        self.assertAlmostEqual(g.bounds[3], 195, delta=0.02)                                # beside a road at another height
        self.assertEqual(self.gone([(apron, 'flatten')], apron).area, 0)                      # a car park: no route reaches it

    def test_a_runways_own_surface_goes_whole(self):
        import shapely
        strip, own = shapely.box(-25, 0, 25, 2000), shapely.box(-31, 0, 31, 2000)             # KMFR: 6 m of it left along each side
        self.assertAlmostEqual(self.gone([(own, 'ribbon')], strip, strip).area, own.area, delta=1)

    def test_a_road_across_stays_a_taxiway_goes(self):
        import shapely
        paved = shapely.box(-200, 0, 200, 40); lane = shapely.LineString([(-200, 20), (200, 20)])
        road, way = shapely.box(-10, -300, 10, 300), shapely.box(50, 5, 190, 35)
        self.assertEqual(self.gone([(road, 'ribbon')], paved, lanes=[lane], cover=shapely.box(-15, 0, 15, 40), solid=shapely.box(-15, 0, 15, 40)).area, 0)
        self.assertAlmostEqual(self.gone([(way, 'ribbon')], paved, lanes=[lane]).area, way.area, delta=1)

    def test_a_step_between_two_aprons_stays(self):
        import shapely, msfs_patch as P
        low, high = shapely.box(0, 0, 200, 100), shapely.box(200, 0, 400, 100); E = shapely.Polygon(); lane = shapely.LineString([(0, 50), (400, 50)])
        for drop, want in ((3.0, 10 * 100), (0.1, 0)):                                         # a retaining wall; the same apron going on
            stack = [P._Shape('flatten', 0, [g], lambda q, z=z: np.full(len(q), z)) for g, z in ((low, 5.0), (high, 5.0 + drop))]
            g = W._airside_only(stack, shapely.box(0, 0, 400, 100), E, [lane], lane, E, E)
            self.assertAlmostEqual(low.area + high.area - g.area, want, delta=60)

    def test_ground_under_a_long_model_stays(self):
        row = lambda n: [(np.c_[v[:, 0], -v[:, 2], v[:, 1]], t) for v, t in (box(x, 0, x + 1, 1, 0, 2) for x in range(0, n, 10))]
        flat = lambda q: np.zeros(len(q))
        self.assertAlmostEqual(W._feet(row(100), flat).area, 40, delta=1)
        self.assertEqual(W._feet(row(20), flat).area, 0)                                       # a truck: follows the ground

    def test_a_large_roof_on_posts_keeps_its_ground(self):
        def shed(size):
            parts = [box(x, y, x + 0.5, y + 0.5, 0, 6) for x in (0, size) for y in (0, size)] + [box(0, 0, size, size, 6, 6.5)]
            return [(np.c_[v[:, 0], -v[:, 2], v[:, 1]], t) for v, t in parts]
        flat = lambda q: np.zeros(len(q))
        self.assertAlmostEqual(W._canopy(shed(60), flat).area, 3600, delta=60)                 # KPHX's BLD_42
        self.assertEqual(W._canopy(shed(20), flat).area, 0)                                    # no larger than an aircraft: follows the ground


class TestSide(unittest.TestCase):
    def test_pieces_that_cross(self):
        """KDFW: two ramps side by side, one higher at one end and lower at the other: two walls, each with its own low side"""
        import shapely
        flat = lambda q: np.full(len(q), 1.0); ramp = lambda q: np.asarray(q)[:, 0] * 0.2
        walls = W._walls(shapely.box(0, 0, 10, 5), flat, shapely.box(0, -5, 10, 0), ramp)
        self.assertEqual(len(walls), 2)
        for r, top, low, side in walls:
            east = np.mean(r, axis=0)[0] > 5; up = r[-1][0] > r[0][0]                # the ramp, south, is the low one in the west
            self.assertEqual(side, 'left' if east == up else 'right')
            self.assertTrue((np.asarray(top) >= np.asarray(low)).all())

    def test_over_the_whole_line(self):
        """KPHX: a hooked first piece put the low side of a 53 m wall on its high side; KDFW: a ring round a building"""
        import shapely
        road = shapely.box(0, -10, 50, 0)
        self.assertEqual(W._side([(0.0, -0.02), (0.0, 0.0), (50.0, 0.0)], road), 'right')
        ring = [(0, 0), (80, 0), (80, 60), (0, 60), (0, 0)]
        self.assertEqual(W._side(ring, shapely.box(0, 0, 80, 60)), 'left')
        self.assertEqual(W._side(ring, shapely.box(-20, -20, 100, 80).difference(shapely.box(0, 0, 80, 60))), 'right')


if __name__ == '__main__':
    unittest.main()
