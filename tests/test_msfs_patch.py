"""The MSFS ground as an Ortho4XP patch (msfs_patch.write, beside msfs_terrain.geojson)"""
import struct
import tempfile
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path
from unittest import mock

import numpy as np

import msfs_terraform as M

try:
    import shapely
    from shapely.geometry import Polygon
except ImportError:
    shapely = None


def _plate(lat, lon, size, z, layer=0):
    ring = [(lat, lon), (lat + size, lon), (lat + size, lon + size), (lat, lon + size)]
    return {'kind': 'polygon', 'points': ring, 'heights': [z], 'bits': 16, 'props': {'FlattenMode': 1, 'FlattenFalloff': 30.0, 'Layer': layer}}


def _grid(Z, points, width, heights):
    lo, hi = Z.min(), Z.max()
    raw = struct.pack('<HHff', Z.shape[1], Z.shape[0], lo, hi) + np.round((Z - lo) / (hi - lo) * 32767).astype('<i2').tobytes()
    return {'kind': 'line', 'points': points, 'heights': heights, 'bits': 16, 'props': {'LineWidth': width, 'Heightmap': raw}}


class TestHeightGrid(unittest.TestCase):
    def test_lies_along_its_line(self):
        """rows from the line's first point, columns from its left; MSL by the line's own heights"""
        Z = np.add.outer(np.arange(5) * 10.0, np.arange(3)) + 150.0
        fc = M.authored_ground([_grid(Z, [(10.0, 20.0), (10.01, 20.0)], 100.0, [101.0, 141.0])], 'TEST')
        self.assertAlmostEqual(fc['geoid_undulation_m'], 50.0, places=1)
        f = fc['features'][0]; ring = f['geometry']['coordinates'][0]
        self.assertLess(ring[0][0], 20.0)                       # row 0, column 0: the start, left (west, heading north)
        self.assertAlmostEqual(ring[0][1], 10.0, places=6)
        self.assertGreater(ring[1][0], 20.0)
        self.assertAlmostEqual(ring[2][1], 10.01, places=6)
        self.assertAlmostEqual(f['properties']['z_m'][0], 100.0, places=1)


class TestGridKept(unittest.TestCase):
    def test_every_point_of_a_height_grid_counts(self):
        """Owner 2026-12-20: the author's ground exactly. KDFW's ramp heightmap lost a 3.7 m rise that fell between 8 m samples"""
        import msfs_patch as P, shapely
        Z = np.zeros((64, 64)); Z[:, 30:34] = 4.0                         # a 4 m ridge 2 grid cells wide, on a 63 m square
        pieces, z, area = P._grid(np.array([(0, 0), (63, 0), (63, 63), (0, 63)], float), Z)
        xs = sorted({round(x, 6) for g in pieces for x in shapely.get_coordinates(g)[:, 0]})
        self.assertIn(30.0, xs); self.assertIn(33.0, xs)                    # the ridge's edges are points of the patch


    def test_nothing_wide_enough_is_dropped(self):
        """KMRY 2026-12-20: two whole ramps, and grid strips 0.17 m wide, were taken for slivers"""
        import msfs_patch as P, shapely
        for ring in ([(-666.4, 910.3), (-658.53, 902.56), (-682.33, 878.32), (-690.21, 886.06)], [(-1318.06, 634.05), (-1323.77, 628.38), (-1344.99, 649.74), (-1339.28, 655.41)]):
            self.assertAlmostEqual(sum(p.area for p in P._polygons(shapely.Polygon(ring))), shapely.Polygon(ring).area, delta=0.5)
        Z = np.random.default_rng(1).uniform(0, 5, (32, 64)); pieces, z, area = P._grid(np.array([(0, 0), (11, 0), (11, 20), (0, 20)], float), Z)
        self.assertAlmostEqual(sum(p.area for g in pieces for p in P._polygons(g)), area.area, delta=0.5)

    def test_a_cut_edge_follows_the_ground(self):
        """KMRY 2026-12-20: another shape's edge through a height grid left a side of 68 m without a point, up to 1.5 m off"""
        import msfs_patch as P, shapely
        Z = np.zeros((64, 64)); Z[30:34] = 4.0                            # a ridge across the strips
        pieces, z, area = P._grid(np.array([(0, 0), (63, 0), (63, 63), (0, 63)], float), Z)
        s = P._Shape('heightmap', 1, pieces, z, area, 1.0, 0, False); g = P.noded(shapely.box(10.5, 0, 20.5, 63), s)
        ys = {round(y, 1) for x, y in shapely.get_coordinates(g) if x == 10.5}
        self.assertTrue({30.0, 33.0} <= ys, ys); self.assertAlmostEqual(g.area, 630.0, places=3)


class TestScale(unittest.TestCase):
    def test_short_coordinates_count_in_bigger_steps(self):
        real, calls = M.decode, []
        with mock.patch.object(M.B, 'parse_bgl', return_value=[]), tempfile.TemporaryDirectory() as td:
            p = Path(td) / 'a.bgl'; p.write_bytes(b'')
            for bits, want in ((16, [23, 15]), (23, [23])):
                calls.clear()
                with mock.patch.object(M, 'decode', lambda path, u=None, b=bits: calls.append(u) or [{'bits': b}]):
                    real(p)
                self.assertEqual(calls, want)


@unittest.skipIf(shapely is None, 'no shapely')
class TestPatch(unittest.TestCase):
    def write(self, feats):
        with tempfile.TemporaryDirectory() as td, mock.patch.object(M, 'decode_package', return_value=feats):
            M.write_authored_ground(['x'], Path(td) / 'msfs_terrain.geojson', 'TEST', log=lambda m: None)
            path = Path(td) / 'TEST_msfs.patch.osm'; root = ET.parse(path).getroot(); lines = path.read_text().splitlines()
        self.assertFalse([l for l in lines if '<node' in l and '<tag' in l])          # Ortho4XP reads line by line
        node = {n.get('id'): (float(n.get('lon')) * 109000, float(n.get('lat')) * 111000, float(n.find('tag').get('v'))) for n in root.iter('node')}
        out = []
        for w in root.iter('way'):
            refs = [n.get('ref') for n in w.iter('nd')]; self.assertEqual(refs[0], refs[-1])
            out.append((next(t.get('v') for t in w.iter('tag') if t.get('k') == 'role'), refs[:-1], [node[r] for r in refs[:-1]]))
        polys = [Polygon([q[:2] for q in r]) for _, _, r in out]
        self.assertTrue(all(p.is_valid for p in polys))
        self.assertLess(max([a.intersection(b).area for i, a in enumerate(polys) for b in polys[:i]] or [0]), 0.5)
        return out

    def test_nothing_overlaps_and_the_upper_layer_wins(self):
        ramp = {'kind': 'line', 'points': [(10.0005, 20.0005), (10.003, 20.0005)], 'heights': [100.0, 110.0], 'bits': 16,
                'props': {'LineWidth': 20.0, 'Layer': 2}}
        out = self.write([_plate(10.0, 20.0, 0.001, 100.0, 1), _plate(10.0005, 20.0005, 0.001, 105.0, 5), ramp])
        z = {}
        for role, _, r in out:
            z.setdefault(role, set()).update(q[2] for q in r)
        self.assertEqual(set(z), {'msfs_flatten', 'msfs_ribbon'})          # no falloff, no banks (owner 2026-12-20)
        self.assertLessEqual({100.0, 105.0}, z['msfs_flatten'])
        used = [set(r) for _, r, _ in out]
        self.assertTrue(any(a & b for i, a in enumerate(used) for b in used[:i]))        # neighbours share their points

    def test_a_plate_around_another_has_no_hole(self):
        out = self.write([_plate(10.0, 20.0, 0.003, 100.0, 0), _plate(10.001, 20.001, 0.001, 103.0, 5)])
        area = sum(Polygon([q[:2] for q in r]).area for _, _, r in out)
        self.assertAlmostEqual(area / (0.003 ** 2 * 109000 * 111000), 1.0, places=2)
        self.assertFalse(any(role == 'msfs_bank' for role, _, _ in out))

    def test_only_the_ground_under_big_models(self):
        """A 60 m hall on a 330 m plate: flat under it, interior too, nothing around it; small ones leave no mark"""
        import msfs_patch; msfs_patch.WHOLE = False; self.addCleanup(setattr, msfs_patch, 'WHOLE', True)
        import msfs_patch
        with mock.patch.object(M, 'decode_package', return_value=[_plate(10.0, 20.0, 0.003, 100.0)]):
            fc = M.authored_ground(M.decode_package('x'), 'TEST')
        x = np.array([-30.0, 30.0, 30.0, -30.0]); z = np.array([-20.0, -20.0, 20.0, 20.0])
        walls = np.column_stack([np.r_[x, x], np.r_[np.zeros(4), np.full(4, 9.0)], np.r_[z, z]])
        tri = np.array([t for k in range(4) for t in ((k, (k + 1) % 4, k + 4), ((k + 1) % 4, (k + 1) % 4 + 4, k + 4))])
        hall = (10.0015, 20.0015, 0.0, 100.0, 0.0, walls, tri)
        small = (10.0005, 20.0005, 0.0, None, 0.0, walls * 0.1, tri)
        kept, inside = msfs_patch.object_ground(fc, [hall, small])
        self.assertTrue(inside(10.0015, 20.0015)); self.assertFalse(inside(10.0005, 20.0005))
        self.assertAlmostEqual(kept.area, 64 * 44, delta=400)
        out, tags, lonlat, h = msfs_patch.rings(fc, kept)
        self.assertEqual({k for k, _ in tags}, {'flatten'}); self.assertEqual(set(h.tolist()), {100.0})
        far = np.hypot((lonlat[:, 0] - 20.0015) * 109000, (lonlat[:, 1] - 10.0015) * 111000)
        self.assertLess(far.max(), 42.0)

    def test_a_road_under_a_deck_is_opened(self):
        """a plate the taxiway's ground covers goes on top where a road lies on it under a deck, and stays below without the road"""
        import msfs_patch as P
        def slab(z, half):
            v = np.array([(x, 0.0, y) for x, y in ((-half, -20.0), (half, -20.0), (half, 20.0), (-half, 20.0))])
            return (10.0005, 20.0005, 0.0, z, 0.0, v, np.array([[0, 1, 2], [0, 2, 3]]))
        feats = [_plate(10.0, 20.0, 0.001, 100.0, 8), _plate(9.999, 19.999, 0.003, 108.0, 10)]
        for models, want in (([slab(108.0, 30.0), slab(101.0, 30.0)], [0]), ([slab(108.0, 30.0)], []), ([slab(101.0, 30.0)], [])):
            fc = M.authored_ground(feats, 'TEST'); self.assertEqual(P.open_cuts(fc, models), want)
            kept, _ = P.object_ground(fc, models); stack, _ = P.shapes(fc)
            self.assertEqual(stack[0].feature, 0 if want else 1)
            if want:
                self.assertTrue(kept.buffer(0.1).contains(stack[0].area))

    def test_the_road_under_a_bridge_keeps_its_slopes(self):
        """A road cut 6 m into a plate under a bridge is kept whole, with banks as wide as its falloff where the ground is kept beside it"""
        import msfs_patch
        road = {'kind': 'line', 'points': [(10.0, 20.0015), (10.003, 20.0015)], 'heights': [94.0, 94.0], 'bits': 16,
                'props': {'LineWidth': 20.0, 'Layer': 5, 'FlattenFalloff': 5.0}}
        with mock.patch.object(M, 'decode_package', return_value=[_plate(10.0, 20.0, 0.003, 100.0), road]):
            fc = M.authored_ground(M.decode_package('x'), 'TEST')
        x = np.array([-40.0, -12.0, 12.0, 40.0] * 2); deck = np.column_stack([x, np.zeros(8), np.repeat([-8.0, 8.0], 4)])
        tri = np.array([t for k in range(3) for t in ((k, k + 1, k + 4), (k + 1, k + 5, k + 4))])
        kept, _ = msfs_patch.object_ground(fc, [(10.0015, 20.0015, 0.0, 100.0, 0.0, deck, tri)])
        out, tags, lonlat, h = msfs_patch.rings(fc, kept); by = {}
        for r, (k, _) in zip(out, tags):
            by.setdefault(k, []).append((lonlat[r], h[r]))
        self.assertEqual(set(by), {'flatten', 'ribbon'})                                          # no banks: the mesh slopes between
        self.assertGreater(sum(np.ptp(q[:, 1]) for q, _ in by['ribbon']) * 111000, 320)          # the whole road

    def test_a_bridge_is_seated_by_its_deck(self):
        """Origin over the cutting, 11 m too high on X-Plane's terrain: the deck's ends on two plates give the ground it was built for"""
        import msfs_patch
        fc = {'features': [{'type': 'Feature', 'properties': {'kind': 'flatten', 'layer': 1, 'z_m': 182.8, 'falloff_m': 1.0}, 'geometry': {
            'type': 'Polygon', 'coordinates': [[(o, 10.0), (o + 0.001, 10.0), (o + 0.001, 10.001), (o, 10.001), (o, 10.0)]]}} for o in (20.0, 20.0015)]}
        x = np.arange(-60.0, 61.0, 10.0); k = len(x)                        # 120 m of deck, 10.8 m over the model's origin, 1 m above ground
        deck = np.column_stack([np.r_[x, x], np.full(2 * k, 10.0), np.repeat([-10.0, 10.0], k)])
        tri = np.array([t for i in range(k - 1) for t in ((i, i + 1, i + k), (i + 1, i + k + 1, i + k))])
        seats = msfs_patch.Seats(fc); part = (10.0005, 20.00125, 0.0, 1.0, deck, tri)
        self.assertAlmostEqual(seats.ground([part], 182.4), 171.8, delta=0.3)
        self.assertIsNone(seats.ground([(10.005, *part[1:])], 182.4))       # nowhere near shaped ground

    def test_a_track_runs_on_in_the_same_section(self):
        """KPHX's Sky Train: six levels, all one step apart; with one level different nothing is said"""
        import msfs_patch, pipeline
        heights = [15.0, 14.2, 13.0, 11.1, 9.0, 7.4]
        def track(x0, x1, hs):
            v = np.concatenate([[(x, y, z) for x in (x0 + 10 * i, x0 + 10 * i + 10) for z in (-2.0, 2.0)] for y in hs for i in range(int(x1 - x0) // 10)])
            return v, np.concatenate([[(q, q + 1, q + 2), (q + 1, q + 3, q + 2)] for q in range(0, len(v), 4)])
        seats = msfs_patch.Seats({'features': [{'type': 'Feature', 'properties': {'kind': 'flatten', 'layer': 1, 'z_m': 1.0, 'falloff_m': 1.0}, 'geometry': {
            'type': 'Polygon', 'coordinates': [[(21.0, 10.0), (21.001, 10.0), (21.001, 10.001), (21.0, 10.0)]]}}]})
        for hs, moved in ((heights, 1), (heights[:5] + [5.0], 0)):
            p, r = {}, {}; part = lambda m: [(10.0, 20.0, 0.0, 0.0, *m)]
            n = pipeline._join_sections([([('a', p)], part(track(0, 100, heights)), 339.3, False, False), ([('b', r)], part(track(100, 200, hs)), 335.7, True, True)], seats)
            self.assertEqual(n, moved); self.assertNotIn('ground_z', r)
            if moved:
                self.assertAlmostEqual(p['ground_z'], 335.7, delta=0.02)
        # seated beats larger (tracks_6 stays, tracks_7 comes up to it); copies of one model say nothing
        big, small = part(track(0, 200, heights)), part(track(200, 300, heights))
        for name, moved in (('b', 1), ('a', 0)):
            p, r = {}, {}
            self.assertEqual(pipeline._join_sections([([('a', p)], big, 338.2, False, False), ([(name, r)], small, 343.2, False, True)], seats), moved)
            self.assertEqual((round(p.get('ground_z', 0), 1), r), (343.2 if moved else 0, {}))

    def test_a_raised_track_joins_the_next_one(self):
        """KDFW's Skylink: its point lies on terrain 7 m over the author's; the railway it runs on into and the ground beside that point agree"""
        import msfs_patch, pipeline
        from types import SimpleNamespace as NS
        def deck(x0, x1):
            x = np.arange(x0, x1 + 1, 5.0); k = len(x); v = np.concatenate([np.column_stack([np.r_[x, x], np.full(2 * k, y), np.repeat([-3.0, 3.0], k)]) for y in (10.0, 8.5)])
            t = np.array([q for i in range(k - 1) for q in ((i, i + 1, i + k), (i + 1, i + k + 1, i + k))]); return v, np.concatenate([t, t + 2 * k])
        ground = [{'type': 'Feature', 'properties': {'kind': 'flatten', 'layer': 1, 'z_m': 175.0, 'falloff_m': 1.0}, 'geometry': {
            'type': 'Polygon', 'coordinates': [[(19.9995, 10.0), (19.9999, 10.0), (19.9999, 10.001), (19.9995, 10.001), (19.9995, 10.0)]]}}]
        models = {'track': deck(0, 100), 'rail': deck(70, 200)}
        for beside, found in ((ground, 1), ([], 0)):
            seats = msfs_patch.Seats({'features': beside or [{**ground[0], 'geometry': {'type': 'Polygon', 'coordinates': [[(21.0, 10.0), (21.001, 10.0), (21.001, 10.001), (21.0, 10.0)]]}}]})
            p, r = ({'lat': 10.0005, 'lon': 20.0} for _ in range(2)); r['ground_z'] = 175.0
            parts = lambda rows: [(10.0005, 20.0, 0.0, 15.0, *models[s]) for s, _ in rows]
            rows = [('track', p)]; authored = NS(core_at=lambda la, lo: None)
            n = pipeline._join_raised([(rows, parts(rows), 182.2)], {1: rows, 2: [('rail', r)]}, authored, seats, {}, lambda s: True, parts)
            self.assertEqual(n, found)
            if found:
                self.assertAlmostEqual(p['ground_z'], 175.0, delta=0.05)
            else:
                self.assertNotIn('ground_z', p)                                # the joint alone does not tell

    def test_a_far_height_has_to_be_round_the_origin(self):
        """KPHX's Sky Train: its track, 8 m up, level with a plateau far from its origin; the ground there is the terrain's"""
        import msfs_patch
        plate = lambda o, p, z: {'type': 'Feature', 'properties': {'kind': 'flatten', 'layer': 1, 'z_m': z, 'falloff_m': 1.0}, 'geometry': {
            'type': 'Polygon', 'coordinates': [[(o, 10.0), (p, 10.0), (p, 10.001), (o, 10.001), (o, 10.0)]]}}
        x = np.arange(0.0, 401.0, 10.0); k = len(x); deck = np.column_stack([np.r_[x, x], np.full(2 * k, 8.0), np.repeat([-5.0, 5.0], k)])
        tri = np.array([t for i in range(k - 1) for t in ((i, i + 1, i + k), (i + 1, i + k + 1, i + k))]); part = (10.0005, 20.0, 0.0, 0.0, deck, tri)
        far = plate(20.003, 20.004, 343.5); near = plate(19.99955, 19.99958, 349.0)
        self.assertAlmostEqual(msfs_patch.Seats({'features': [far]}).ground([part], 344.2), 335.5, delta=0.3)      # nothing says otherwise
        self.assertIsNone(msfs_patch.Seats({'features': [far, near]}).ground([part], 344.2))

    def test_a_bridge_is_seated_by_its_feet(self):
        """Origin between two roads of one height, its piers on both: the roads' ground, not X-Plane's 0.8 m above"""
        import msfs_patch
        fc = {'features': [{'type': 'Feature', 'properties': {'kind': 'flatten', 'layer': 1, 'z_m': 337.4, 'falloff_m': 1.0}, 'geometry': {
            'type': 'Polygon', 'coordinates': [[(o, 10.0), (o + 0.0002, 10.0), (o + 0.0002, 10.001), (o, 10.001), (o, 10.0)]]}} for o in (20.0, 20.0005)]}
        piers = [(x, y, z) for x in (-28.0, -22.0, 22.0, 28.0) for y in (0.0, 5.7) for z in (-5.0, 5.0)]
        tri = np.array([t for k in range(0, 16, 4) for t in ((k, k + 1, k + 2), (k + 1, k + 3, k + 2))])
        tops = np.array([(2, 3, 14), (3, 15, 14)]); part = (10.0005, 20.00035, 0.0, 0.0, np.array(piers), np.concatenate([tri, tops]))
        seats = msfs_patch.Seats(fc); self.assertAlmostEqual(seats.ground([part], 338.2), 337.4, delta=0.01)
        self.assertIsNone(seats.ground([part], 345.0))                      # too far from the terrain to be its ground

    def test_a_strip_ends_where_its_line_ends(self):
        """Owner 2026-12-20: nothing added past a terraform line's ends (square ends of half its width covered KPHX's deck level)"""
        import msfs_patch
        made = msfs_patch._ramp(np.array([[0.0, 0.0, 10.0], [0.0, 11.0, 10.0]]), 210.0)
        self.assertEqual(made[2].bounds, (-105.0, 0.0, 105.0, 11.0))
        a = M.AuthoredGround({'features': [{'properties': {'kind': 'ribbon', 'layer': 1, 'width_m': 210.0}, 'geometry': {
            'coordinates': [(20.0, 10.0, 10.0), (20.0, 10.0001, 10.0)]}}]})
        self.assertIsNotNone(a.z_at(10.00005, 20.0005)); self.assertIsNone(a.z_at(10.0003, 20.0))

    def test_all_the_authors_ground_is_kept(self):
        """Owner 2026-12-20: every shape of the author's, not only the ground models stand on"""
        import msfs_patch
        with mock.patch.object(M, 'decode_package', return_value=[_plate(10.0, 20.0, 0.003, 100.0), _plate(10.01, 20.01, 0.001, 104.0)]):
            fc = M.authored_ground(M.decode_package('x'), 'TEST')
        kept, inside = msfs_patch.object_ground(fc, [])
        self.assertTrue(inside(10.0105, 20.0105)); self.assertTrue(inside(10.0015, 20.0015))

    def test_a_base_rests_on_the_lowest_ground_it_covers(self):
        """KPHX's taxiway bridges: origin off every shape, base on the road they span, a ramp rising into the abutment"""
        import msfs_patch
        shape = lambda o, z: {'type': 'Feature', 'properties': {'kind': 'flatten', 'layer': 1, 'z_m': z, 'falloff_m': 0}, 'geometry': {
            'type': 'Polygon', 'coordinates': [[(o, 10.0), (o + 0.0002, 10.0), (o + 0.0002, 10.0002), (o, 10.0002), (o, 10.0)]]}}
        seats = msfs_patch.Seats({'features': [shape(20.0, 337.5), shape(20.0003, 339.5)]})
        base = np.array([(x, 0.0, -z) for x in np.arange(0.0, 60.0, 2.0) for z in np.arange(0.0, 20.0, 2.0)])
        tri = np.array([(i, i + 1, i + 10) for i in range(len(base) - 11)])
        self.assertAlmostEqual(seats.feet([(10.0, 20.0, 0.0, 0.0, base, tri)]), 337.5, delta=0.01)
        self.assertIsNone(msfs_patch.Seats({'features': [shape(21.0, 337.5)]}).feet([(10.0, 20.0, 0.0, 0.0, base, tri)]))

    def test_pieces_of_a_raised_model_share_its_ground(self):
        a = M.AuthoredGround({'features': [{'properties': {'kind': 'flatten', 'layer': 1, 'z_m': 182.8}, 'geometry': {
            'coordinates': [[(20.0, 10.0), (20.001, 10.0), (20.001, 10.001), (20.0, 10.001), (20.0, 10.0)]]}}]})
        a.hits = 1; p = {'lat': 10.02, 'lon': 20.02}
        for at in ((10.0005, 20.0005), (10.01, 20.01)):
            self.assertEqual(a.under(p, *at, 6.36, lambda la, lo: 172.78)[2], 172.78)
        self.assertEqual(a.under({**p, 'ground_z': 171.5}, 10.0005, 20.0005, 0.0)[2], 171.5)


if __name__ == '__main__':
    unittest.main()
