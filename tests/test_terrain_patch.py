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


if __name__ == '__main__':
    unittest.main()
