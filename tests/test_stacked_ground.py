"""EFHK (MK-STUDIOS, owner 2026-12-30): slabs of the stands are pavement, stacked stain sheets lie on the ground, runways take the
surface of the mesh ground over them."""
import tempfile, types, unittest
from pathlib import Path
from unittest import mock

import numpy as np

import apt_native
import ground_bake as G
import pol_writer


def _mi(name, mode='OPAQUE'): return dict(name=name, mode=mode, cutoff=.5, albedo=None, factor=[1, 1, 1, 1], model='m')


def _sheet(x0, z0, x1, z1, y, shade=1.0):
    P = np.array([[x0, y, z0], [x1, y, z0], [x1, y, z1], [x0, y, z1]], float)
    return P, np.zeros((4, 2)), np.full((4, 4), shade, np.float32) * [1, 1, 1, 0] + [0, 0, 0, 1], np.array([[0, 2, 1], [0, 3, 2]])


class StackedGround(unittest.TestCase):
    def test_slabs_are_concrete(self):
        self.assertEqual(G.material_class(_mi('MK_EFHK_AZ_GP_Tiles_01')), 'concrete')
        for n, m in (('MK_EFHK_AZ_GP_Tiles_01', 'BLEND'), ('Roof_Tiles_01', 'OPAQUE'), ('GP_Textiles', 'OPAQUE')):
            self.assertEqual(G.material_class(_mi(n, m)), 'detail', n)

    def _stains(self, prims, names=('AZ_GP_Decal_01', 'AZ_GP_Decal_02'), mode='BLEND'):
        js = {'materials': [{'name': n, 'alphaMode': mode} for n in names]}
        with mock.patch.object(G, '_load_glb', lambda f: (js, b'')), mock.patch.object(G, 'primitives', lambda f: prims):
            return G.stain_sheet('x.glb')

    def test_stain_sheets(self):
        a, b = (_mi('AZ_GP_Decal_01', 'BLEND'), *_sheet(0, 0, 2000, 900, 13.9)), (_mi('AZ_GP_Decal_02', 'BLEND'), *_sheet(0, 0, 2000, 900, 2.3))
        got = self._stains([a, b]); self.assertEqual([x[0]['name'] for x in got], ['AZ_GP_Decal_02', 'AZ_GP_Decal_01'])       # lowest first
        self.assertIsNone(self._stains([a, b], names=('AZ_GP_Decal_01', 'Wall')))
        self.assertIsNone(self._stains([a]))                                                      # flat: handled as it was
        c = (_mi('AZ_GP_Decal_01', 'BLEND'), *_sheet(0, 0, 90, 60, 13.9)); d = (_mi('AZ_GP_Decal_02', 'BLEND'), *_sheet(0, 0, 90, 60, 2.3))
        self.assertIsNone(self._stains([c, d]))                                                   # one building's roof grime

    def test_runway_takes_the_mesh_ground(self):
        g = {'mesh': [(_mi('AZ_Asphalt_03'), *_sheet(-1000, -100, 1000, 100, 0, .35)), (_mi('AZ_Concrete_01'), *_sheet(-1000, 200, 1000, 300, 0))]}
        f = G.surface_classifier(g, [('mesh', 60.0, 25.0, 0.0)], [], tempfile.mkdtemp(), res=4.0, log=lambda *a: None).pavement.runway_surface
        m_lat, m_lon = G.geo_transform.metres_per_degree(60.0)
        quad = lambda x0, x1, n0, n1: [(60 + n / m_lat, 25 + x / m_lon) for x, n in ((x0, n0), (x1, n0), (x1, n1), (x0, n1))]
        self.assertNotIn(f(quad(-900, 900, -30, 30)), (None, 2)); self.assertIsNone(f(quad(-3000, 900, -30, 30)))
        self.assertEqual({f(quad(-900, 900, 220, 280)), f(quad(-900, 900, -280, -220))}, {None, 2})

    def test_painted_shade_darkens_grey_only(self):
        def px(rgb, a=1.0):
            cv = np.zeros((4, 4, 4), np.float32); mi = _mi('AZ_GP_Decal_01', 'BLEND')
            G._raster(cv, np.array([-9, 30, -9.]), np.array([-9, -9, 30.]), mi, None, np.zeros((3, 2)), np.tile(np.array([*rgb, a], np.float32), (3, 1)), np.array([[0, 1, 2]]))
            return cv[1, 1]
        self.assertTrue((px((0, 0, 0), .5)[:3] < .02).all()); np.testing.assert_allclose(px((.68,) * 3)[:3], .68 ** (1 / 2.2), atol=.01)
        self.assertLess(np.ptp(px((.1, .3, .9))[:3]), 1e-6)                                      # never a hue

    def test_dark_and_light_asphalt_are_told_apart(self):
        g = {'mesh': [(_mi('AZ_Asphalt_01'), *_sheet(-1000, -100, 1000, 100, 0, .4)), (_mi('AZ_Asphalt_02'), *_sheet(-1000, 100, 1000, 300, 0, .15)),
                      (_mi('AZ_Concrete_01'), *_sheet(-1000, 300, 1000, 500, 0))]}
        import ground_materials
        got = {s for s, *_ in G.surface_classifier(g, [('mesh', 60.0, 25.0, 0.0)], [], tempfile.mkdtemp(), res=4.0, log=lambda *a: None).pavement()}
        want = {ground_materials.mesh_shade(255 * v ** (1 / 2.2)) for v in (.4, .15)}
        self.assertEqual(len(want), 2); self.assertEqual(got, want | {2})
        self.assertEqual([ground_materials.mesh_shade(v) for v in (111, 122, 60, None)], [27, 1, 31, 27])

    def test_runway_row(self):
        end = lambda n: types.SimpleNamespace(name=n, displaced_m=0, blast_pad_m=0, overrun_m=0, approach_system=0, touchdown_lights=0, reil=0, vasi=[],
                                              closed=False, marking=0)
        rw = types.SimpleNamespace(length_m=3000, width_m=60, primary=end('04'), secondary=end('22'), surface=0, material='its-own', tint=(0, 0, 0, 0), lat=60.0,
                                   lon=25.0, heading_true=40.0, marking_flags=0, centre_lights=0, edge_lights=0, painted=True)
        row = lambda f: apt_native._runway_rows(types.SimpleNamespace(runways=[rw], helipads=[]), False, {}, mesh_surface=f)[0][0].split()[2]
        self.assertEqual((row(None), row(lambda q: 27), row(lambda q: None)), ('2', '27', '2'))
        with mock.patch.dict('ground_materials.STOCK_SURFACE', {'its-own': 1}): self.assertEqual(row(lambda q: 2), '1')

    def test_pol_size(self):
        d = Path(tempfile.mkdtemp())
        a = (d / 'a' / Path(pol_writer.write_pol_for_texture(d / 'a', 'g.png', size_m=307.2, px=2048, centre=(60.1, 24.9))).name).read_text()
        self.assertIn('SCALE 307.2 307.2', a); self.assertIn('LOAD_CENTER 60.100000 24.900000 307.2 2048', a)
        b = (d / 'b' / Path(pol_writer.write_pol_for_texture(d / 'b', 'g.png')).name).read_text(); self.assertIn('SCALE 1 1', b); self.assertNotIn('LOAD_CENTER', b)

    def test_asphalt_wear_and_stains_keep_their_share(self):
        own = np.array([[.5, .4, .6, .5, 0]], np.float32); w = G._wear(own, np.array([[.5, .5, .5, 0, .5]], np.float32))
        np.testing.assert_allclose(w[0, :, 3], [0, .3879, .1373, 0, 0], atol=1e-3)      # shares of the light, as X-Plane blends; self.assertEqual(w[0, :3, 0].tolist(), [0, 0, 1])
        def px(over):
            cv = np.zeros((4, 4, 4), np.float32); mi = dict(_mi('Decal_01', 'BLEND'), factor=[.25, .25, .25, .8])
            G._raster(cv, np.array([-9, 30, -9.]), np.array([-9, -9, 30.]), mi, None, np.zeros((3, 2)), np.ones((3, 4), np.float32), np.array([[0, 1, 2]]), over)
            return cv[1, 1]
        np.testing.assert_allclose(px(np.full((4, 4), .5)), [0, 0, 0, .8 * (1 - .5 ** 2.2)], atol=1e-3); np.testing.assert_allclose(px(None), [.25, .25, .25, .8], atol=1e-3)

    def test_wear_along_the_taxi_routes(self):
        """MSFS lays it itself along every taxi path (owner 2027-01-01, EFHK: darker wear along the centerlines)"""
        n = 512; paved = np.ones((n, n), bool); paved[:, :100] = False; way = np.array([[0, 38.4, 40, 38.4], [40, 38.4, 76.8, 38.4], [500, 0, 600, 0.]])
        cv = np.zeros((n, n, 4), np.float32); G._route_wear(cv, paved, way, 0, 0, .15); a = cv[..., 3]; mid = n // 2
        self.assertAlmostEqual(float(a[mid, 300]), G.ROUTE_DARK, 1); self.assertAlmostEqual(float(a[mid, 267]), float(a[mid, 400]), 2)      # no darker at a joint
        self.assertEqual(float(a[mid, 50]), 0); self.assertEqual(float(a[mid - 60, 300]), 0); self.assertEqual(float(cv[..., :3].max()), 0)
        cv = np.zeros((n, n, 4), np.float32); cv[..., 3] = .5; G._route_wear(cv, paved, way, 0, 0, .15); self.assertAlmostEqual(float(cv[mid, 300, 3]), .5, 2)     # enough of its own

    def test_routes_are_where_aircraft_taxi(self):
        from types import SimpleNamespace as O
        at = lambda x: O(lat=60 + x, lon=25.); path = lambda s, e, k: O(start=s, end=e, kind=k)
        L = O(taxi_points=[at(0), at(1)], parkings=[at(5)], taxi_paths=[path(0, 1, 1), path(0, 1, 4), path(1, 0, 3), path(0, 1, 2), path(0, 1, 6), path(0, 9, 1)])
        self.assertEqual(G.taxi_routes(L), [(60, 25, 61, 25)] * 2 + [(61, 25, 65, 25)]); self.assertEqual(G.taxi_routes(None), [])

    def test_no_white_rims_round_the_slabs(self):
        w = np.zeros((64, 64, 4), np.float32); w[10:13, :] = w[30:50, :] = (1, 1, 1, .3); w[20:22, :] = (0, 0, 0, .4); w = G._no_slivers(w)
        self.assertEqual(float(w[11, 30, 3]), 0); self.assertAlmostEqual(float(w[40, 30, 3]), .3, 2); self.assertAlmostEqual(float(w[21, 30, 3]), .4, 5)

    def test_seams_are_left_out_of_the_wear(self):
        t = np.full((1024, 1024, 4), .5, np.float32); t[..., 3] = 1; t[::128, :, :3] = 0; t[300:400, :, :3] = .4
        v = G._smooth_asphalt(t, 30.0)[..., 0]; self.assertAlmostEqual(float(v.min()), .4, 2); self.assertAlmostEqual(float(v.max()), .5, 2)

    def test_bake_lays_the_wear_of_the_pavement_it_leaves_out(self):
        from PIL import Image
        with tempfile.TemporaryDirectory() as d:
            d = Path(d); Image.new('RGB', (64, 64), (110,) * 3).save(d / 'asphalt.png'); base = dict(_mi('AZ_Asphalt_01'), albedo='asphalt.png')
            g = {'mesh': [(base, *_sheet(-100, -100, 100, 100, 0)), (base, *_sheet(-100, 20, 100, 30, 0, .6)), (dict(_mi('Road'), albedo='asphalt.png'), *_sheet(200, 0, 210, 9, 0))]}
            pl = [('mesh', 60.5, 25.5, 0.0)]; tone = G.surface_classifier(g, pl, [d], d / 's', log=lambda *a: None).tone()
            out = G.bake(g, pl, [d], d, d / 'polygons', d / 's', res=.6, px=512, log=lambda *a: None, skip=G.is_base, tone=tone); self.assertTrue(out)
            a = np.concatenate([np.asarray(Image.open(f))[..., 3].ravel() for f in d.glob('ground_bake*.png')]); dark = 200 * 10 / .36
            self.assertTrue(.8 * dark < ((a > 90) & (a < 190)).sum() < 1.2 * dark, np.bincount(a).argsort()[-4:])


class BakeOverPavement(unittest.TestCase):
    def test_lifted_over_runways_only_when_the_package_paints_them_all(self):
        import tempfile, types
        from pathlib import Path
        import ground_bake as G
        rw = lambda p: types.SimpleNamespace(painted=p)
        for runways, group in (([rw(True), rw(True)], 'runways'), ([rw(True), rw(False)], 'taxiways'), ([], 'taxiways')):
            with tempfile.TemporaryDirectory() as d:
                f = Path(d) / 'ground_bake_x.pol'; f.write_text(f'A\nLAYER_GROUP taxiways {G.OVER_PAVEMENT}\nSCALE 1 1\n')
                G.over_runways(d, runways, log=lambda *a: None)
                self.assertIn(f'LAYER_GROUP {group} {G.OVER_PAVEMENT}\n', f.read_text())


if __name__ == '__main__':
    unittest.main()
