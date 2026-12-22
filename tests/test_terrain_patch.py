"""terrain_patch: the author's ground as it is, and nothing else"""
import csv
import io
import re
import tempfile
import unittest
from pathlib import Path

import numpy as np

try:
    import pipeline
    import shapely
    import terrain_contract as C
    import terrain_patch as T
    from tests.test_terrain_write import airport, at, plate
except ImportError:
    try:
        from test_terrain_write import airport, at, plate
    except ImportError:
        T = None


@unittest.skipIf(T is None, 'no shapely')
class TestPatch(unittest.TestCase):
    def make(self, fc, objects=(), apt=(), **more):
        doc = T.build(fc, 'TEST', {'a.dsf': list(objects)}, apt, log=lambda m: None, **more); m = C.metres(doc)
        for d in doc['objects'].values():
            d.update(rows=len(objects), msl_rows=sum(o[0] == 'msl' for o in objects))
        return doc, [(shapely.Polygon(m(f['geometry']['coordinates'][0])), f['properties'], f['geometry']['coordinates'][0]) for f in doc['features']]

    def test_only_the_authors_ground(self):
        fc, objects, apt = airport(); fc['features'].append(plate(-600, 260, 1400, 340, 100.0, 0))              # the last under the runway
        fc['features'][0]['properties']['msfs'] = {'Layer': 0, 'ForceElevation': 1, 'Heightmap': '<12 bytes>'}
        doc, got = self.make(fc, objects, apt); self.assertEqual(C.check(doc), [])
        self.assertEqual({p['kind'] for _, p, _ in got}, {'pad', 'floor'}); self.assertEqual({p['source'] for _, p, _ in got}, {'author'})
        whole = {k: sum(g.area for g, p, _ in got if p['author_shape'] == k) for k in range(4)}
        self.assertAlmostEqual(whole[0], 20000, delta=5); self.assertAlmostEqual(whole[1], 12000, delta=5); self.assertAlmostEqual(whole[2], 9000, delta=5)
        self.assertAlmostEqual(whole[3], 2000 * 80, delta=50)                                                 # the runway's ground too
        p = next(p for _, p, _ in got if p['author_shape'] == 0); self.assertEqual((p['z'], p['record'], p['flags']), (102.0, 'terraforming polygon', {'Layer': 0, 'ForceElevation': 1}))
        self.assertEqual(doc['objects']['a.dsf']['fixed'], {'0': [[1, 5]]}); self.assertEqual([s['id'] for s in doc['structures']], [0])

    def test_the_top_layer_wins_and_heights_stay_apart(self):
        doc, got = self.make({'features': [plate(0, 0, 100, 100, 50.0, 1), plate(40, 40, 60, 60, 47.0, 2), plate(90, 0, 150, 100, 55.0, 0)]})
        self.assertEqual(C.check(doc), []); area = lambda k: sum(g.area for g, p, _ in got if p['author_shape'] == k)
        self.assertAlmostEqual(area(1), 400, delta=1); self.assertAlmostEqual(area(0), 9600, delta=2); self.assertAlmostEqual(area(2), 5000, delta=2)
        self.assertEqual({(p['author_shape'], p['z']) for _, p, _ in got}, {(0, 50.0), (1, 47.0), (2, 55.0)})     # each its own, also where they meet
        for i, (a, *_) in enumerate(got):
            for b, *_ in got[:i]:
                self.assertLess(a.intersection(b).area, 0.1)

    def test_a_ribbon_keeps_its_heights(self):
        line = {'type': 'Feature', 'geometry': {'type': 'LineString', 'coordinates': [at(0, 0, 95), at(100, 0, 99), at(200, 0, 97)]}, 'properties': {'kind': 'ribbon', 'width_m': 20.0, 'layer': 0}}
        _, got = self.make({'features': [line]}); m = C.metres({'features': [{'geometry': {'type': 'Polygon', 'coordinates': [[at(0, 0)]]}}]})
        for _, _, ring in got:
            x = m(ring)[:, 0]; np.testing.assert_allclose([q[2] for q in ring], np.interp(x, [0, 100, 200], [95, 99, 97]), atol=0.01)

    def test_no_polygon_has_a_hole(self):
        """a small plate on top of a large one, and a ribbon across: the reader takes outer rings only"""
        ribbon = {'type': 'Feature', 'geometry': {'type': 'LineString', 'coordinates': [at(-50, 50, 45), at(250, 50, 46)]}, 'properties': {'kind': 'ribbon', 'width_m': 8.0, 'layer': 3}}
        doc, got = self.make({'features': [plate(0, 0, 200, 100, 50.0, 0), plate(20, 10, 40, 30, 47.0, 2), plate(120, 60, 140, 80, 48.0, 2), ribbon]})
        self.assertTrue(all(len(f['geometry']['coordinates']) == 1 for f in doc['features'])); self.assertEqual(C.check(doc), [])
        self.assertAlmostEqual(sum(g.area for g, p, _ in got if p['author_shape'] == 0), 20000 - 800 - 1600, delta=3)

    def test_only_large_models_and_what_stands_in_them_stay_fixed(self):
        from tests.test_terrain_write import box
        mesh = {'garage': box(0, 0, 60, 40, 0, 12), 'car': box(-2, -1, 2, 1, 0, 1.5)}; ground = lambda la, lo: ('flatten', 0, 100.0)
        def row(name, x, y, up, base=100.0, kind='agl', **src):
            lo, la = at(x, y); return {'name': name, 'lat': la, 'lon': lo, 'hdg': 0.0, 'agl': 0.0, 'msl': base + up, '_from': 'flatten', '_base': base,
                                       '_src': {'model': name, 'at': (la, lo), 'ground_at': (la, lo), 'kind': kind, 'height': up, 'lift': 0.0, 'hdg': 0.0, **src}}
        far = at(500, 500)[::-1]
        o = [row('garage', 0, 0, 0.0), row('car', 30, 20, 9.0), row('car', 200, 0, 0.0), row('car', 210, 0, 1.2), row('car', 220, 0, 7.0, 95.0, ground_at=tuple(far)), row('car', 230, 0, 3.0, kind='msl')]
        o[5].update(_from=None, _base=100.0)
        large, count = T.over_ground({(10, 20): o}, lambda n: mesh[n], ground, log=lambda m: None)
        self.assertEqual([(e.get('msl'), round(e['agl'], 3)) for e in o], [(100.0, 0.0), (109.0, 0.0), (None, 0.0), (None, 1.2), (102.0, 0.0), (103.0, 0.0)])
        self.assertEqual(len(large), 1); ring = np.array(large[0]['rings'][0]); np.testing.assert_allclose([ring.min(0), ring.max(0)], [at(0, 0), at(60, 40)], atol=1e-6)
        self.assertEqual(count['over ground'], 2); self.assertEqual(count['fixed: within the outline of a large model'], 1)

    def test_outlines_stand_beside_the_features_and_follow_the_rows(self):
        import terrain_write as W
        fc, objects, apt = airport(); out = [{'tile': 'a.dsf', 'rows': [2], 'rings': [np.array([at(0, 0), at(9, 0), at(9, 9), at(0, 0)])], 'model': 'bridge'}]
        doc, _ = self.make(fc, objects, apt, outlines=out); self.assertEqual({f['properties']['kind'] for f in doc['features']}, {'pad', 'floor'})
        self.assertEqual(C.check(doc), []); order = W.follow_terrain(doc, {'a.dsf': objects}, {})['a.dsf']
        self.assertEqual(order[doc['model_outlines'][0]['row']], 2)
        text = ['OBJECT_DEF x', 'OBJECT_DEF y'] + ['OBJECT_MSL %d %.9f %.9f %.3f %.1f' % (n == 2, o[2], o[1], o[4], o[3]) for n, o in reversed(list(enumerate(objects))) if o[0] == 'msl'] + ['OBJECT 0 20 10 0']
        W.number_by_dsf(doc, {'a.dsf': ['y' if n == 2 else 'x' for n in order]}, {'a.dsf': [objects[n] for n in order]}, {'a.dsf': text})
        self.assertEqual(doc['model_outlines'][0]['rows'], [3])

    def test_the_stated_height_of_every_fixed_row(self):
        """over the ground: the package's own number, not the lifted one nor the ground's; MSL: not listed; nothing said: listed as such; and they follow the rows"""
        import structures
        import terrain_write as W
        p = dict(lat=10.0, lon=20.0, hdg=0.0)
        src = lambda **q: structures.source({**p, **q}, 'm', 0.7, 50.0)
        objects = [{'msl': 107.7, '_src': src(height_offset=7.0, is_agl=True)}, {'agl': 1.0, '_src': src(height_offset=1.0, is_agl=True)}, {'msl': 58.7, '_src': src(height_offset=8.0, is_agl=False)},
                   {'msl': 100.7, '_src': src(height_offset=-0.0, is_agl=True)}, {'msl': 100.7, '_src': src(height_offset=0.0)}, {'msl': 9.0}]
        self.assertEqual(T.stated(objects), {0: 7.0, 3: 0.0, 4: None, 5: None})
        self.assertIsNone(structures.source({**p, 'height_offset': 8.0, 'is_agl': False}, 'm', 0.0, None)['stated'])      # MSL, and no airport height to count it from
        fc, _, apt = airport(); v = np.zeros((0, 3)); t = np.zeros((0, 3), int)
        rows = [('msl' if 'msl' in o else 'agl', 10.0, 20.0 + n * 1e-3, 0.0, o.get('msl', 1.0), v, t) for n, o in enumerate(objects)]
        doc, _ = self.make(fc, rows, apt, heights={'a.dsf': T.stated(objects)}); d = doc['objects']['a.dsf']
        self.assertEqual((d['stated_over_ground'], d['height_unstated']), ({'0': 7.0, '3': 0.0}, [4, 5])); self.assertEqual(C.check(doc), [])
        order = W.follow_terrain(doc, {'a.dsf': rows}, {})['a.dsf']; self.assertEqual(order, [0, 2, 3, 4, 5, 1])
        self.assertEqual((d['stated_over_ground'], d['height_unstated']), ({'0': 7.0, '2': 0.0}, [3, 4]))
        text = ['OBJECT_DEF x', 'OBJECT 0 20 10 0'] + ['OBJECT_MSL 0 %.9f %.9f %.3f 0' % (rows[n][2], rows[n][1], rows[n][4]) for n in reversed(order[:5])]
        W.number_by_dsf(doc, {'a.dsf': ['x'] * 6}, {'a.dsf': [rows[n] for n in order]}, {'a.dsf': text})
        self.assertEqual((d['fixed'], d['stated_over_ground'], d['height_unstated']), ({'0': [[1, 5]]}, {'3': 0.0, '5': 7.0}, [1, 2])); self.assertEqual(C.check(doc), [])
        d['stated_over_ground']['0'] = 1.0; self.assertEqual(len(C.check(doc)), 1)

    def test_two_of_one_object_millimetres_apart_get_a_row_each(self):
        import terrain_write as W
        fc, _, apt = airport(); v = np.zeros((0, 3)); t = np.zeros((0, 3), int)
        rows = [('msl', 10.0, 20.0, 0.0, 100.0, v, t), ('msl', 10.0, 20.0, 0.0, 100.002, v, t)]
        doc, _ = self.make(fc, rows, apt, heights={'a.dsf': {0: 1.0, 1: 2.0}}); d = doc['objects']['a.dsf']
        text = ['OBJECT_DEF x'] + ['OBJECT_MSL 0 20 10 100.000 0'] * 2                    # the DSF rounds both to one height
        W.number_by_dsf(doc, {'a.dsf': ['x'] * 2}, {'a.dsf': rows}, {'a.dsf': text})
        self.assertEqual((d['fixed'], sorted(d['stated_over_ground'].values())), ({'0': [[0, 1]]}, [1.0, 2.0])); self.assertEqual(C.check(doc), [])

    def test_seats_back_to_back_keep_their_rows_through_the_dsfs_rounding(self):
        import terrain_write as W
        rng = np.random.default_rng(1); m = np.array([111320 * np.cos(np.radians(32.9)), 111132.0, 1.0, 1.0])
        seats = np.array([(x * 0.6, y * 9 + side * 0.25, 5.0, side * 180.0) for x in range(30) for y in range(6) for side in (0, 1)]) / m + (-97.04, 32.9, 170.0, 90.0)
        order = rng.permutation(len(seats)); rounded = seats[order] + rng.uniform(-1, 1, (len(seats), 4)) * (0.14, 0.14, 0.016, 0.01) / m
        self.assertEqual(W._pairs(seats, rounded), order.tolist())
        with self.assertRaises(ValueError):
            W._pairs(seats, rounded + (0, 0, 3.0, 0))

    def test_pavement_says_what_the_package_says_and_marks_our_class(self):
        import airport_layout as A
        ll = lambda x, y: at(x, y)[::-1]; box = lambda a, b, c, d: [ll(a, b), ll(c, b), ll(c, d), ll(a, d)]
        def poly(v, material, tint, priority): p = A.Polygon(v, material=material, tint=tint); p.priority = priority; return p
        pave, soil = 'a98fafa4-2b6a-4f62-af27-e4448e313c40', '63f42c85-0000-0000-0000-000000000000'; la, lo = ll(0, 0)
        L = A.AirportLayout(lat=la, lon=lo, aprons=[poly(box(0, 0, 100, 50), pave, (90, 90, 90, 255), 1), poly(box(0, 0, 400, 400), soil, (90, 90, 90, 255), 0),
                                                    poly([ll(200, 0), ll(240, 40), ll(240, 0), ll(200, 40)], pave, (90, 90, 90, 255), 5),      # crosses itself
                                                    poly(box(300, 0, 300.4, 0.5), pave, (90, 90, 90, 255), -1)])                                  # small, and still listed
        L.taxi_points = [A.TaxiPoint(*ll(-50, 25), 1), A.TaxiPoint(*ll(50, 25), 1), A.TaxiPoint(*ll(50, 300), 1)]
        L.taxi_paths = [A.TaxiPath(0, 1, 1, 'A', 30.0), A.TaxiPath(1, 0, 1, 'A', 30.0), A.TaxiPath(1, 2, 6, '', 30.0), A.TaxiPath(0, 9, 1, 'gone', 30.0)]
        L.parkings = [A.Parking(*ll(20, 20), 0.0, 10.0, k, 0, 1) for k in (9, 12, 13)]
        got = T.pavement(L, {}); self.assertEqual([p['record'] for p in got['pavement']], [2, 0, 1, 3]); bow, a, b, dot = got['pavement']; self.assertEqual((dot['m2'], len(dot['outlines'])), (0.2, 1))
        self.assertEqual((a['class'], b['class'], a['class_by'], a['material'], a['material_name'], a['priority']), ('pavement', 'soil', 'converter', pave, None, 1))
        self.assertAlmostEqual(a['m2'], 5000, delta=30); self.assertAlmostEqual(bow['m2'], 800, delta=8); self.assertEqual(len(bow['outlines']), 2)
        self.assertAlmostEqual(a['aircraft_path_m'], 50, delta=0.5); self.assertAlmostEqual(a['vehicle_path_m'], 25, delta=0.5); self.assertEqual((a['aircraft_stands'], a['other_stands'], bow['aircraft_stands']), (1, 2, 0))
        self.assertEqual([(p['type'], p['recorded_width_m']) for p in got['paths']], [('taxi', 30.0), ('taxi', 30.0), ('vehicle', 30.0)])
        self.assertEqual({len(q) for p in got['pavement'] for r in p['outlines'] for q in r} | {len(q) for p in got['paths'] for q in p['line']}, {2})      # no heights
        self.assertEqual({p['class'] for p in T.pavement(L)['pavement']}, {None})                              # materials not read: no class
        doc, _ = self.make({'features': [plate(0, 0, 100, 100, 50.0, 1)]}); doc.update(got); self.assertEqual(C.check(doc), [])

    def test_the_conversion_writes_no_structures(self):
        self.assertFalse(pipeline.WORK_OUT_STRUCTURES); text = Path(pipeline.__file__).read_text(encoding='utf-8')
        at_ = text.index('if not WORK_OUT_STRUCTURES:\n                    import terrain_patch'); other = text.index('                else:\n', at_)
        self.assertNotRegex(text[at_:other], r'structures\.|terrain_write\.build|del _o'); self.assertEqual(text.count('structures.seat('), 1); self.assertGreater(text.index('structures.seat('), other)
        self.assertRegex(text, re.compile(r'if not WORK_OUT_STRUCTURES:\n\s+\(out / "msfs_structures.json"\).unlink\(missing_ok=True\)'))

    def test_every_placement_has_its_stated_height_in_the_csv(self):
        src = {'model': 'lib/lamp.obj', 'at': (10.0, 20.0), 'ground_at': (10.0, 20.0), 'hdg': 5.0, 'kind': 'agl', 'height': 1.25, 'lift': 0.0}
        msl = dict(src, model='b', kind='msl', height=101.5)
        with tempfile.TemporaryDirectory() as d:
            f = Path(d) / 'p.csv'; pipeline._write_placement_report(f, [], Path(d), {(10, 20): [{'lib': 'x', '_src': src, 'msl': 3.0}, {'name': 'b1', '_src': msl}, {'name': 'b2', '_src': msl}, {'name': 'c'}]}, 100.0)
            got = list(csv.DictReader(io.StringIO(f.read_text())))
        self.assertEqual([(r['model'], r['height_above_ground_m'], r['msfs_alt_is_agl']) for r in got], [('lib/lamp.obj', '+1.250', 'yes'), ('b', '+1.500', 'no (MSL)')])

    def test_the_made_up_airport_for_the_terrain_builder(self):
        from tests import make_test_pack
        with tempfile.TemporaryDirectory() as d:
            log = []; doc = make_test_pack.make(d, log.append); self.assertTrue(log[-1].endswith(' 0 problem(s)'), log)
        self.assertEqual({f['properties']['record'] for f in doc['features']}, {*T.RECORD.values(), 'terrace model'}); self.assertEqual({len(f['geometry']['coordinates']) for f in doc['features']}, {1})
        self.assertEqual(doc['heights_from'], {"author's ground": 5, 'MSL as the package states it': 2})
        self.assertEqual({o['model']: len(o['rows']) for o in doc['model_outlines']}, {'terminal': 2, 'bridge': 1, 'hangar': 1, 'terraces': 1})


if __name__ == '__main__':
    unittest.main()
