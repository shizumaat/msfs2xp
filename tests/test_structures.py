"""msfs_structures.json on a made-up airport: what stands together, where it visibly stands, every row once"""
import copy
import math
import tempfile
import unittest
from pathlib import Path

import numpy as np

try:
    import shapely
    import structures as X
    import terrain_contract as C
except ImportError:
    X = None

K = (111412.84 * math.cos(math.radians(10)), 111132.954 - 559.822 * math.cos(math.radians(20)))
DSF = 'Earth nav data/+10+020/+10+020.dsf'


def at(x, y):
    return 10 + y / K[1], 20 + x / K[0]


def box(x0, y0, x1, y1, z0, z1):
    v = np.array([(x, z, -y) for z in (z0, z1) for x, y in ((x0, y0), (x1, y0), (x1, y1), (x0, y1))], float)
    t = [(0, 1, 2), (0, 2, 3), (4, 6, 5), (4, 7, 6)] + [f for i in range(4) for j in ((i + 1) % 4,) for f in ((i, j, j + 4), (i, j + 4, i + 4))]
    return v, np.array(t)


def sheet(x0, y0, x1, y1, z):
    v = np.array([(x, z, -y) for x, y in ((x0, y0), (x1, y0), (x1, y1), (x0, y1))], float)
    return v, np.array([(0, 2, 1), (0, 3, 2)])


def both(*parts):
    v, t, n = [], [], 0
    for a, b in parts:
        v.append(a); t.append(b + n); n += len(a)
    return np.concatenate(v), np.concatenate(t)


def plate(x0, y0, x1, y1, z, layer=0):
    c = [at(x, y)[::-1] for x, y in ((x0, y0), (x1, y0), (x1, y1), (x0, y1), (x0, y0))]
    return {'type': 'Feature', 'geometry': {'type': 'Polygon', 'coordinates': [[list(p) for p in c]]}, 'properties': {'kind': 'flatten', 'z_m': z, 'layer': layer, 'falloff_m': 20}}


class Airport:
    """objects as the converter places them: height over MSFS's ground at `ground` (their own place), written at `msl`"""

    def __init__(self, *plates):
        self.fc = {'features': list(plates)}; self.entries, self.rows = [], []
        self.doc = {'features': [{'type': 'Feature', 'geometry': f['geometry'], 'properties': {'kind': 'pad', 'structure': 1, 'z': f['properties']['z_m']}} for f in plates]}

    def put(self, model, x, y, mesh, height=0.0, msl=100.0, ground=None, fixed=True, path=False, src=True):
        la, lo = at(x, y); g = at(*(ground or (x, y)))
        e = {'name': model, 'lat': la, 'lon': lo, 'hdg': 0.0, 'agl': 0.0}
        if fixed:
            e['msl'] = msl
        if path:
            e['_path'] = True
        if src:
            e['_src'] = X.source({'lat': la, 'lon': lo, 'hdg': 0.0, 'height_offset': height, 'ground_lat': g[0], 'ground_lon': g[1]}, model, 0.0, None)
        self.entries.append(e); self.rows.append(('msl' if fixed else 'ground', la, lo, 0.0, msl if fixed else 0.0, *(mesh or (None, None))))
        return len(self.entries) - 1

    def build(self):
        return X.build({DSF: self.entries}, {DSF: self.rows}, self.fc, self.doc)

    def refs(self):
        return {DSF: [f"objects/{e['name']}.obj" for e in self.entries]}

    def text(self):
        refs = self.refs()[DSF]; defs = sorted(set(refs)); out = [f'OBJECT_DEF {d}' for d in defs]
        for e, r in reversed(list(zip(self.entries, refs))):                   # a finished DSF may have them in any order
            p = f"{defs.index(r)} {e['lon']:.9f} {e['lat']:.9f}"
            out.append(f"OBJECT_MSL {p} {e['msl']:.6f} {e['hdg']:.6f}" if 'msl' in e else f"OBJECT {p} {e['hdg']:.6f}")
        return out


def of_model(built, model):
    """(structure, member) of the first object of a model"""
    return next(((s, m) for s in built[0] for m in s['members'] if m['src'] and m['src']['model'] == model), (None, None))


@unittest.skipIf(X is None, 'needs shapely')
class Grouping(unittest.TestCase):
    def test_one_ground_point_is_one_structure(self):
        a = Airport(plate(-900, -900, -800, -800, 50))
        a.put('garage', 0, 0, box(-20, -20, 20, 20, 0, 9), 5.0, 105, ground=(500, 0)); a.put('terminal', 200, 0, box(-20, -20, 20, 20, 0, 9), 1.5, 108, ground=(500, 0))
        a.put('other', 0, 400, box(-20, -20, 20, 20, 0, 9)); st = a.build()
        (s, m), (t, n), (u, _) = (of_model(st, k) for k in ('garage', 'terminal', 'other'))
        self.assertIs(s, t); self.assertIsNot(s, u); self.assertAlmostEqual(m['up'] - n['up'], 3.5); self.assertEqual((m['source'], n['source']), ('author', 'author'))
        self.assertEqual(s['zero_msl'], {'value': None, 'source': 'unknown'})

    def test_the_authors_ground_gives_the_height(self):
        a = Airport(plate(-50, -50, 50, 50, 102)); a.put('hall', 0, 0, box(-20, -20, 20, 20, 0, 9), 0.5, 90)
        s, m = of_model(a.build(), 'hall'); self.assertEqual(s['zero_msl'], {'value': 102.0, 'source': 'author'}); self.assertAlmostEqual(m['up'], 0.5)

    def test_buildings_that_touch_go_together_at_the_authors_heights(self):
        a = Airport(plate(-50, -50, 20, 50, 102), plate(20, -50, 90, 50, 104)); a.put('a', 0, 0, box(-20, -20, 20, 20, 0, 9)); a.put('b', 40, 0, box(-20, -20, 20, 20, 0, 9))
        st = a.build(); (s, m), (t, n) = of_model(st, 'a'), of_model(st, 'b'); self.assertIs(s, t); self.assertAlmostEqual(n['up'] - m['up'], 2.0)

    def test_a_car_on_a_roof_stands_on_it_and_does_not_place_the_building(self):
        a = Airport(plate(80, 80, 120, 120, 70), plate(-6, -6, 6, 6, 93)); a.put('garage', 0, 0, box(-30, -30, 30, 30, 0, 9), 0.0, 100, ground=(300, 0))
        a.put('car', 0, 0, box(-2, -1, 2, 1, 0, 1.5), 12.0, 105); st = a.build(); (s, m), (t, n) = of_model(st, 'garage'), of_model(st, 'car')
        self.assertIs(s, t); self.assertAlmostEqual(n['up'], 9.0, 2); self.assertEqual(n['evidence']['rule'], 'rests_on'); self.assertEqual(n['evidence']['with'], m['id'])
        self.assertIsNone(s['zero_msl']['value'])                             # one car on its own ground is no answer

    def test_many_cars_over_grounds_of_their_own_are_an_answer(self):
        cars = [(-20, -20), (0, 0), (20, 20), (20, -20)]
        a = Airport(*[plate(x - 3, y - 3, x + 3, y + 3, 88 + k, k) for k, (x, y) in enumerate(cars)])
        a.put('garage', 0, 0, box(-30, -30, 30, 30, 0.7, 9), 0.0, 100, ground=(300, 0))
        for k, (x, y) in enumerate(cars):
            a.put(f'car{k}', x, y, box(-2, -1, 2, 1, 0, 1.5), 99 - 88 - k, 105)                # each on 99 m
        s, _ = of_model(a.build(), 'garage')
        self.assertAlmostEqual(s['zero_msl']['value'], 90.0, 1); self.assertEqual(s['zero_msl']['evidence']['rule'], 'carries')

    def test_seating_puts_the_cars_on_the_deck_and_the_building_on_the_authors_ground(self):
        a = Airport(plate(300, 300, 350, 350, 70)); a.put('garage', 0, 0, box(-30, -30, 30, 30, 0, 9), 0.0, 100, ground=(500, 0))
        for k in range(3):
            a.put('car', 6 * k, 0, box(-2, -1, 2, 1, 0, 1.5), 10.0, 113)
        a.put('hall', 325, 325, box(-10, -10, 10, 10, 0, 5), 0.0, 77); X.seat(a.build(), {DSF: a.entries}, lambda *_: None)
        self.assertEqual([round(e['msl'], 2) for e in a.entries], [100, 109, 109, 109, 70])

    def test_a_long_hall_and_what_belongs_to_it_do_not_lie_on_the_terrain(self):
        # the converter found no ground of the author's under their own places, and wrote them on the terrain
        a = Airport(plate(300, 300, 350, 350, 70)); a.put('garage', 0, 0, box(-20, -20, 20, 20, 0, 9), 0.0, 100, ground=(500, 0))
        a.put('hall', 0, 60, box(-150, -20, 150, 20, 0, 9), 5.0, ground=(500, 0), fixed=False); a.put('box', 0, 100, box(-2, -2, 2, 2, 0, 3), 1.0, ground=(500, 0)); a.put('alone', 0, 700, box(-150, -20, 150, 20, 0, 9), fixed=False)
        a.put('box', 0, 110, box(-2, -2, 2, 2, 0, 3), 1.0, ground=(500, 0), fixed=False); st = a.build(); X.seat(st, {DSF: a.entries}, lambda *_: None)
        self.assertEqual([round(e['msl'], 2) if 'msl' in e else None for e in a.entries[:3]], [100, 105, 101])
        s, m = of_model(st, 'alone'); self.assertEqual((s['zero_msl']['value'], m['up']), (None, 0.0)); self.assertNotIn('msl', a.entries[3]); self.assertTrue(any(c['decides'] for c in s['contacts']))

    def test_two_pieces_that_end_in_one_outline_are_one(self):
        # sloping tracks: no level face to go by. The one's end, 2 m up, is the other's
        def track(z0, z1, x0, x1):
            v = np.array([(x, z + dz, -y) for x, z in ((x0, z0), (x1, z1)) for y, dz in ((-4, 0), (-4, 1), (-3, 1), (-3, .4), (-1, .4), (-1, 0.7), (1, 0.7), (1, .4), (3, .4), (3, 1), (4, 1), (4, 0), (2, -2.1), (-2, -1.8))], float); n = len(v) // 2
            return v, np.array([f for i in range(n) for j in ((i + 1) % n,) for f in ((i, j, j + n), (i, j + n, i + n))])
        a = Airport(plate(300, 300, 320, 320, 70)); a.put('one', 0, 0, track(0, 12, -100, 0), 0.0, 100, ground=(-400, 0)); a.put('two', 0, 0, track(10, 0, 0, 100), 0.0, 103, ground=(400, 0))
        st = a.build(); (s, m), (t, n) = of_model(st, 'one'), of_model(st, 'two'); self.assertIs(s, t); self.assertAlmostEqual(n['up'] - m['up'], 2.0, 1)

    def test_a_track_joins_what_it_ends_at_not_what_it_passes_under(self):
        # the lower rail ends at x = 0, where the branch begins; the upper one, of the same section, crosses 7 m higher
        rails = both(box(-200, -4, 0, 4, 2, 3), box(6, -100, 14, 100, 9, 10)); a = Airport(plate(-220, -20, -190, 20, 100))
        a.put('rails', 0, 0, rails, 0.0, 100, ground=(-200, 0)); a.put('branch', 0, 0, box(0, -4, 200, 4, 5.5, 6.5), 0.0, 101, ground=(900, 0))
        st = a.build(); (s, m), (t, n) = of_model(st, 'rails'), of_model(st, 'branch'); self.assertIs(s, t); self.assertAlmostEqual(n['up'] - m['up'], -3.5, 1)

    def test_a_hall_does_not_run_on(self):
        tri = lambda b: b[0][b[1]][:, :, [0, 2, 1]] * [1, -1, 1]
        end = tri(box(-200, -4, 0, 4, 2, 3)); self.assertAlmostEqual(X._runs_on(tri(box(0, -4, 200, 4, 5, 6)), end)[0], -3.0, 1)
        self.assertIsNone(X._runs_on(tri(box(0, -40, 200, 40, 5, 6)), end)); self.assertIsNone(X._runs_on(tri(both(box(0, -4, 9, 4, 5, 6), box(9, -40, 200, 40, 5, 6))), end))

    def test_a_track_through_a_building_tells_its_floor(self):
        tri = lambda b: b[0][b[1]][:, :, [0, 2, 1]] * [1, -1, 1]
        depot = tri(both(*(box(x, y, x + 9, y + 1, 3, 12) for x in range(50, 150, 10) for y in (-20, 19)))); self.assertAlmostEqual(X._through(tri(box(0, -4, 200, 4, 8, 9)), depot, None), -6.0, 2)
        self.assertIsNone(X._through(tri(box(0, 40, 200, 48, 8, 9)), depot, None))

    def test_a_row_of_cars_as_long_as_a_house_stands_on_the_deck(self):
        a = Airport(plate(300, 300, 320, 320, 70)); a.put('garage', 0, 0, box(-60, -30, 60, 30, 0, 9), 0.0, 100, ground=(500, 0)); a.put('row', 0, 10, box(-20, -1, 20, 1, 0, 1.5), 6.0, 108)
        st = a.build(); (s, m), (t, n) = of_model(st, 'garage'), of_model(st, 'row'); self.assertIs(s, t); self.assertAlmostEqual(n['up'] - m['up'], 9.0, 2)

    def test_rows_of_cars_on_different_storeys_are_not_one_row(self):
        # two rows of one outline, the author's heights 3 m apart: they stand 3 m apart, not on each other's storey
        cars = both(*(box(x, -1, x + 4, 1, 0, 1.5) for x in range(-20, 20, 5))); a = Airport(plate(300, 300, 320, 320, 70))
        a.put('garage', 0, 0, both(sheet(-60, -30, 60, 30, 3), sheet(-60, -30, 60, 30, 6)), 0.0, 100, ground=(500, 0))
        a.put('low', 0, 10, cars, 3.2, 103); a.put('high', 0.2, 10, cars, 6.2, 106, ground=(20, 10))
        st = a.build(); (s, m), (t, n), (u, g) = (of_model(st, k) for k in ('low', 'high', 'garage')); self.assertIs(s, t); self.assertIs(s, u)
        self.assertAlmostEqual(m['up'] - g['up'], 3.0, 1); self.assertAlmostEqual(n['up'] - g['up'], 6.0, 1)

    def test_a_light_on_its_own_counts_from_the_ground_of_the_nearest_model(self):
        a = Airport(plate(900, 900, 950, 950, 70)); a.put('hall', 0, 0, box(-30, -30, 30, 30, 0, 9), 2.0, 340, ground=(500, 0)); a.put('sea', 50, 0, box(-15, -15, 15, 15, 0, 9), 0.0, 340)
        a.put('light', 45, 0, None, 7.0, 345); e = a.entries[1]                                        # nearer 'sea', which is given in MSL: its zero is no ground
        e['_src'] = X.source({'lat': e['lat'], 'lon': e['lon'], 'hdg': 0.0, 'height_offset': 0.0, 'is_agl': False}, 'sea', 0.0, 340.0)
        self.assertEqual(e['_src']['kind'], 'msl'); st = a.build(); (s, m), (t, n) = of_model(st, 'hall'), of_model(st, 'light')
        self.assertIs(s, t); self.assertAlmostEqual(n['up'] - m['up'], 5.0, 2); self.assertEqual((n['evidence']['rule'], n['evidence']['with']), ('at_model', m['id']))

    def test_a_light_does_not_place_the_building_it_is_at(self):
        # nobody knows the hall's ground: it stays on the terrain, whatever the light was written at
        a = Airport(plate(900, 900, 950, 950, 70)); a.put('hall', 0, 0, box(-60, -30, 60, 30, 0, 9), 0.0, ground=(500, 0), fixed=False); a.put('light', 65, 0, None, 7.0, 345)
        st = a.build(); self.assertIs(of_model(st, 'hall')[0], of_model(st, 'light')[0]); X.seat(st, {DSF: a.entries}, lambda *_: None)
        self.assertNotIn('msl', a.entries[0]); self.assertEqual(a.entries[1]['msl'], 345)

    def test_the_gates_tell_a_containers_ground(self):
        a = Airport(plate(900, 900, 950, 950, 70)); a.put('hall', 0, 0, box(-60, -30, 60, 30, 0, 9), 6.0, 100, ground=(500, 0)); src = next(e['_src'] for e in a.entries)
        s, _ = of_model(X.build({DSF: a.entries}, {DSF: a.rows}, a.fc, a.doc, solved={src['ground_at']: 88.5}), 'hall')
        self.assertEqual((s['zero_msl']['value'], s['zero_msl']['source'], s['zero_msl']['evidence']['rule']), (88.5, 'derived', 'gates'))

    def test_a_pier_does_not_decide_but_the_origin_does(self):
        # a long bridge on ground nobody shapes: its piers go 5 m under the height its author calls the ground
        a = Airport(plate(900, 900, 950, 950, 70)); a.put('bridge', 0, 0, both(box(-100, -5, 100, 5, 8, 9), box(-90, -1, -88, 1, -5, 8), box(88, -1, 90, 1, -5, 8)), 0.0, 100)
        s, m = of_model(a.build(), 'bridge'); says = {(c['kind'], c['up'], c['foot']) for c in s['contacts'] if c['decides']}
        self.assertIsNone(s['zero_msl']['value']); self.assertEqual(says, {('origin', 0.0, -5.0)}); self.assertTrue(any(c['up'] == -5.0 for c in s['contacts'] if not c['decides']))

    def test_storeys_that_repeat_give_no_answer_unless_one_fits_all(self):
        deck = lambda *zs: both(*[sheet(-30, -30, 30, 30, z) for z in zs]); spots = [(-20, -20), (0, 0), (20, 20), (20, -20)]
        def zero(heights):
            a = Airport(*[plate(x - 3, y - 3, x + 3, y + 3, 90, k) for k, (x, y) in enumerate(spots)]); a.put('garage', 0, 0, deck(0.5, 3.5, 6.5, 9.5), 0.0, 100, ground=(300, 0))
            for (x, y), h in zip(spots, heights):
                a.put('car', x, y, box(-2, -1, 2, 1, 0, 1.5), h, 105)
            return of_model(a.build(), 'garage')[0]['zero_msl']['value']
        self.assertIsNone(zero([6.5] * 4)); self.assertAlmostEqual(zero([1.5, 4.5, 7.5, 10.5]), 91.0, 1)

    def test_a_person_at_the_foot_of_a_building_is_not_part_of_it(self):
        a = Airport(plate(-90, -90, 90, 90, 100)); a.put('hall', 0, 0, box(-30, -30, 30, 30, 0, 9)); a.put('person', 0, 40, box(-.3, -.3, .3, .3, 0, 1.8))
        st = a.build(); self.assertIsNot(of_model(st, 'hall')[0], of_model(st, 'person')[0])


@unittest.skipIf(X is None, 'needs shapely')
class Contacts(unittest.TestCase):
    def test_its_feet_on_the_authors_ground_place_a_building(self):
        # KMRY's hangars: the origin is off every shape, both ends stand on ground of their own height
        a = Airport(plate(-40, -30, -12, 30, 80), plate(12, -30, 40, 30, 82)); a.put('hangar', 0, 0, both(box(-36, -20, -14, 20, 0, 9), box(14, -20, 36, 20, 2, 9)), -0.0, 60)
        s, m = of_model(a.build(), 'hangar'); self.assertAlmostEqual(s['zero_msl']['value'], 80.0, 1); self.assertIn(s['zero_msl']['evidence']['rule'], ('stands_on', 'meets'))
        k = [c for c in s['contacts'] if c['shape'] is not None]; self.assertGreater(len(k), 3)
        for c in k:
            self.assertAlmostEqual(c['ground_msl']['value'] - c['up'], s['zero_msl']['value'], 2)

    def test_a_floor_lies_on_the_ground_where_the_walls_go_on_under_it(self):
        a = Airport(plate(-40, -30, -12, 30, 82), plate(12, -30, 40, 30, 82, 1)); a.put('tanks', 0, 0, both(box(-36, -20, -14, 20, -2.7, 9), box(14, -20, 36, 20, -2.7, 9)), 0, 60)
        s, _ = of_model(a.build(), 'tanks'); self.assertAlmostEqual(s['zero_msl']['value'], 82.0, 2); self.assertEqual(s['zero_msl']['evidence']['buried_up_to_m'], 2.7)

    def test_walls_under_the_authors_flat_ground_do_not_lift_the_building(self):
        a = Airport(plate(-50, -50, 50, 50, 81)); a.put('hangar', 0, 0, box(-20, -20, 20, 20, -0.95, 9))
        s, _ = of_model(a.build(), 'hangar'); self.assertTrue(s['contacts']); self.assertTrue(all(abs(c['ground_msl']['value'] - c['up'] - 81) < 1e-6 for c in s['contacts']))

    def test_nor_where_no_ground_is_shaped(self):
        a = Airport(plate(900, 900, 950, 950, 81)); a.put('hangar', 0, 0, box(-20, -20, 20, 20, -0.95, 9), 0.25)
        s, _ = of_model(a.build(), 'hangar'); self.assertEqual([(c['kind'], c['up'], c['shape']) for c in s['contacts']], [('origin', 0.0, None)])

    def test_unseen_sheets_and_what_hangs_are_no_feet(self):
        v, t = both(box(-30, -5, -28, 5, 0, 6), box(28, -5, 30, 5, 0, 6), box(-30, -5, 30, 5, 6, 7), sheet(-30, -5, 30, 5, -14), box(-1, -1, 1, 1, 4.5, 5.5))
        f = X.feet((v * [1, 1, -1])[:, [0, 2, 1]][t]); self.assertTrue(len(f)); self.assertLess(np.abs(f[:, 2]).max(), 0.01)

    def test_a_low_corner_deep_under_the_origins_ground_is_no_foot(self):
        v, t = both(box(-30, -5, -28, 5, 0, 6), box(28, -5, 30, 5, 0, 6), box(-1, -1, 1, 1, -14, -9))
        T = (v * [1, 1, -1])[:, [0, 2, 1]][t]; self.assertGreater(X.feet(T, np.zeros(2))[:, 2].min(), -0.01)

    def test_every_pier_of_a_track_is_a_contact(self):
        piers = [box(x - 1, -1, x + 1, 1, 0, 8) for x in range(-200, 201, 50)]; a = Airport(plate(900, 900, 950, 950, 81))
        a.put('track', 0, 0, both(*piers, box(-201, -3, 201, 3, 8, 9))); s, _ = of_model(a.build(), 'track'); self.assertGreaterEqual(len({round(c['at'][0], 4) for c in s['contacts']}), 9)


@unittest.skipIf(X is None, 'needs shapely')
class File(unittest.TestCase):
    def setUp(self):
        a = self.a = Airport(plate(-50, -50, 50, 50, 102)); a.put('hall', 0, 0, box(-20, -20, 20, 20, 0, 9), 0, 102); a.put('hall', 0, 0, box(-20, -20, 20, 20, 0, 9), 0, 102)
        a.put('train', 0, 30, box(-2, -1, 2, 1, 0, 3), 0, 102, path=True); a.put('bush', 5, 45, None, fixed=False); a.put('bin', 9, 45, None, fixed=False, src=False)

    def made(self):
        a = self.a; texts = {DSF: a.text()}
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / DSF; p.parent.mkdir(parents=True); p.write_bytes(b'dsf'); return X.document(*a.build(), {DSF: a.entries}, a.refs(), texts, d, a.fc, a.doc, 'abc'), texts

    def test_every_row_once_and_twins_counted(self):
        doc, texts = self.made(); self.assertEqual(X.check(doc, texts, 1), [])
        rows = [r for s in doc['structures'] for m in s['members'] for r in m['rows'] if 'hall' in r['object']]; self.assertEqual([r['count'] for r in rows], [2])
        self.assertEqual(sorted(r['object'] for f in doc['follow'] for r in f['rows']), ['objects/bin.obj', 'objects/bush.obj'])
        self.assertEqual([(m['path'], m['has_row']) for s in doc['structures'] for m in s['members'] if m['model'] == 'train'], [(True, True)])
        self.assertEqual(doc['objects'][DSF]['rows'], 5)

    def test_a_row_half_a_metre_off_in_a_pool_as_wide_as_its_tile(self):
        a = Airport(plate(-50, -50, 50, 50, 102)); a.put('fence', 0, 0, None); a.put('fence', 3, 0, None); text = a.text()
        for e in a.entries:
            e['lat'] += 0.64 / K[1]
        self.assertEqual(sorted(X.number_rows({DSF: a.entries}, a.refs(), {DSF: text})[DSF]), [0, 1])

    def test_the_check_names_a_lost_a_doubled_and_a_strange_row(self):
        doc, texts = self.made(); lost = copy.deepcopy(doc); gone = lost['follow'].pop()['rows'][0]['object']
        self.assertTrue(any(gone in b and 'in no structure' in b for b in X.check(lost, texts, 1)))
        twice = copy.deepcopy(doc); twice['follow'].append(copy.deepcopy(twice['follow'][0])); self.assertTrue(any('times' in b for b in X.check(twice, texts, 1)))
        odd = copy.deepcopy(doc); odd['follow'][0]['rows'][0]['object'] = 'objects/ghost.obj'; self.assertTrue(any('ghost' in b and 'not in the DSF' in b for b in X.check(odd, texts, 1)))


@unittest.skipIf(X is None, 'needs shapely')
class Ceilings(unittest.TestCase):
    def test_a_road_between_two_shapes_but_not_what_is_covered_or_high(self):
        a = Airport(plate(-60, -20, -30, 20, 100), plate(30, -20, 60, 20, 100)); road = sheet(-28, -4, 28, 4, -1)
        a.put('road', 0, 0, both(road, sheet(-28, -4, 28, 4, -3), sheet(-28, 6, 28, 14, 20)), 0, 100); built = a.build()
        c = X.ceilings(built[0], built[2], {DSF: a.entries}, a.fc); self.assertTrue(c)
        area = sum(shapely.Polygon((r - r[0]) * K).area for r, *_ in c); self.assertAlmostEqual(area, 56 * 8, delta=30)
        self.assertTrue(all(abs(z - 99) < 0.01 for _, top, under, _ in c for z in [*top, *under]))

    def test_the_contract_takes_them(self):
        ring = [[*at(x, y)[::-1], 99.0] for x, y in ((0, 0), (9, 0), (9, 9), (0, 9), (0, 0))]
        pad = {'type': 'Feature', 'geometry': {'type': 'Polygon', 'coordinates': [[p[:2] for p in ring]]}, 'properties': {'kind': 'pad', 'structure': 1, 'z': 102.0}}
        deck = {'type': 'Feature', 'geometry': {'type': 'Polygon', 'coordinates': [ring]}, 'properties': {'kind': 'deck', 'structure': 1, 'source': 'derived', 'under': [99.0] * 5, 'of': 's0', 'zero': 100.0}}
        doc = {'schema': C.SCHEMA, 'structures': [{'id': 1, 'name': 'x'}], 'objects': {}, 'features': [pad, deck]}; self.assertEqual(C.check(doc), [])
        deck['properties']['under'] = [99.5] * 5; self.assertTrue(C.check(doc)); deck['properties'].update(under=[99.0] * 5, source='guess'); self.assertTrue(C.check(doc))


if __name__ == '__main__':
    unittest.main()
