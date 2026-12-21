"""The checker of msfs_terrain.geojson, schema 2, on a made-up airport: a terminal 2 m over its road, a taxiway bridge over the cut"""
import copy
import math
import unittest

try:
    import terrain_contract as T
    from shapely.geometry import box
except ImportError:
    T = None


def airport():
    """One structure at 10 N 20 E, in metres from there: the pad of a terminal at 102, a road at 96 under a deck at 102, a wall
    between them, a ramp up to the road outside"""
    k = (111412.84 * math.cos(math.radians(10)), 111132.954 - 559.822 * math.cos(math.radians(20)))
    at = lambda x, y, *z: [20 + x / k[0], 10 + y / k[1], *z]
    ring = lambda *q: [[at(*p) for p in (*q, q[0])]]

    def f(kind, shape, c, **p):
        return {'type': 'Feature', 'geometry': {'type': shape, 'coordinates': c}, 'properties': {'kind': kind, 'structure': 1, **p}}
    return {'type': 'FeatureCollection', 'schema': T.SCHEMA, 'icao': 'TEST', 'structures': [{'id': 1, 'name': 'terminal'}],
            'objects': {'a.dsf': {'sha256': '', 'rows': 10, 'msl_rows': 5, 'fixed': {'1': [[0, 3], [7, 7]]}}}, 'features': [
        f('pad', 'Polygon', ring((0, 0), (100, 0), (100, 50), (0, 50)), z=102.0),
        f('floor', 'Polygon', ring((0, 50, 96), (100, 50, 96), (100, 70, 96), (0, 70, 96))),
        f('floor', 'Polygon', ring((100, 50, 96), (200, 50, 101), (200, 70, 101), (100, 70, 96))),
        f('wall', 'LineString', [at(0, 50, 102), at(100, 50, 102)], foot=[96.0, 96.0], low='left', thickness_m=0.5, flush=False),
        f('deck', 'Polygon', ring((40, 50, 102), (60, 50, 102), (60, 70, 102), (40, 70, 102)), under=[100.5] * 5),
        f('portal', 'LineString', [at(40, 50, 96), at(40, 70, 96)], roof=[100.5, 100.5]),
        f('contact', 'LineString', [at(40, 70, 102), at(60, 70, 102)], meets='airside'),
        f('contact', 'LineString', [at(200, 50, 101), at(200, 70, 101)], meets='road'),
        f('wall', 'LineString', [at(0, 70, 102), at(100, 70, 102)], foot=[96.0, 96.0], low='right', thickness_m=0.5, flush=False)]}


@unittest.skipIf(T is None, 'no shapely')
class TestContract(unittest.TestCase):
    def wrong(self, change, **kw):
        doc = copy.deepcopy(airport()); change(doc, doc['features']); return ' | '.join(T.check(doc, **kw))

    def test_a_good_file(self):
        self.assertEqual(T.check(airport()), [])

    def test_a_contact_never_touches_a_drop(self):
        """XPTerrainBuilder 2026-12-20: a bridge end's pavement cannot meet the road under it, unless a wall stands between"""
        self.assertIn('touches ground 6.00 m', self.wrong(lambda d, f: f.pop()))
        self.assertEqual(T.check(airport(), airside=box(40, 50, 60, 200)), [])              # the cut under the deck is allowed

    def test_what_it_finds(self):
        self.assertIn('not', self.wrong(lambda d, f: d.update(schema='xptb.authored_ground/1')))
        self.assertIn('without a wall', self.wrong(lambda d, f: f.pop(3)))
        self.assertIn('overlap', self.wrong(lambda d, f: f.append(copy.deepcopy(f[0]))))
        self.assertIn('0.50 m off', self.wrong(lambda d, f: [q.__setitem__(2, 102.5) for q in f[6]['geometry']['coordinates']]))
        self.assertIn('not on the edge', self.wrong(lambda d, f: [q.__setitem__(1, q[1] + 0.001) for q in f[7]['geometry']['coordinates']]))
        self.assertIn('listed twice', self.wrong(lambda d, f: d['objects']['a.dsf']['fixed'].update({'1': [[0, 3], [3, 4]]})))
        self.assertIn('taxiways', self.wrong(lambda d, f: None, airside=box(0, 0, 10, 10)))
        self.assertIn('belong to structures', self.wrong(lambda d, f: (d['structures'].append({'id': 2, 'name': 'b'}), f[2]['properties'].update(structure=2))))
        self.assertIn("'under'", self.wrong(lambda d, f: f[4]['properties'].update(under=[103.0] * 5)))
        self.assertIn('no heights', self.wrong(lambda d, f: f[1]['geometry'].update(coordinates=[[q[:2] for q in f[1]['geometry']['coordinates'][0]]])))
        self.assertIn('not the file', self.wrong(lambda d, f: None, pack='/nowhere'))

    def test_rows_and_planes(self):
        self.assertIn('6 OBJECT_MSL rows, but 5', self.wrong(lambda d, f: d['objects']['a.dsf'].update(msl_rows=6)))
        self.assertIn('a pad without one', self.wrong(lambda d, f: f[0]['properties'].update(z=None)))
        import terrain_contract
        terrain_contract.PLANAR = True; self.addCleanup(setattr, terrain_contract, 'PLANAR', False)
        self.assertIn('off one plane', self.wrong(lambda d, f: f[1]['geometry']['coordinates'][0][2].__setitem__(2, 97.0)))

    def test_walls_and_decks(self):
        self.assertIn('low side is at its top', self.wrong(lambda d, f: f[3]['properties'].update(low='right')))
        self.assertIn('how thick', self.wrong(lambda d, f: f[3]['properties'].update(thickness_m=0.01)))
        self.assertIn('from all airside pavement', self.wrong(lambda d, f: None, airside=box(5000, 0, 5100, 100)))
        self.assertIn('into the deck', self.wrong(lambda d, f: f[4]['properties'].update(under=[95.5] * 5)))
        self.assertIn('of structure 2 lies over', self.wrong(lambda d, f: (d['structures'].append({'id': 2, 'name': 'b'}), f[4]['properties'].update(structure=2))))

    def test_ground_without_a_level(self):
        self.assertEqual(self.wrong(lambda d, f: (d.update(features=[f[0]]), f[0]['properties'].update(z=None), d.update(objects={}))), '')


if __name__ == '__main__':
    unittest.main()
