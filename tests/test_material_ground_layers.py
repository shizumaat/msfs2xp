"""MSFS 2024 ground records as KSLC, KRNO and KMRY store them (owner 2026-12-21): stretched and flipped sign textures, see-through
pavement layers with soft edges, line styles 5, 6, 9 and 10, lines painted with the package's own texture, panes modelled twice."""
import struct
import tempfile
import unittest
import uuid
from pathlib import Path

import numpy as np
from PIL import Image

import airport_layout as al
import apt_native
import geo_transform
import ground_materials as gm
import ground_wash
import pol_writer
import xp_rules

LAT, LON = 40.78, -111.97
M_LAT, M_LON = geo_transform.metres_per_degree(LAT)
ASPHALT = '85d02b2b-08a1-452e-ab07-6d5ae7f52884'


def rect(e, n, w, h, **kw):
    """clockwise from the north-west corner, as MSFS writes its rectangles"""
    p = al.Polygon([(LAT + y / M_LAT, LON + x / M_LON) for x, y in ((e, n + h), (e + w, n + h), (e + w, n), (e, n))])
    p.triangles = [(2, 3, 0), (0, 1, 2)]
    p.material, p.tiling_m, p.tint = ASPHALT, 25.0, (90, 90, 90, 255)
    for k, v in kw.items():
        setattr(p, k, v)
    return p


class TestRecords(unittest.TestCase):
    def test_apron_flags_opacity_and_fade(self):
        rec = bytearray(0x34 + 32)
        struct.pack_into('<HI', rec, 0, 0xD0, len(rec))
        rec[6], rec[7] = 0x0F, 160
        struct.pack_into('<fff', rec, 28, 25.0, 0.5, 1.5)
        struct.pack_into('<H', rec, 0x30, 4)
        p = al._apron_polygon(bytes(rec), [(LAT, LON)] * 4)
        self.assertEqual((p.flags, p.opacity, p.fade_m, p.stretched), (0x0F, 160, 1.5, True))

    def test_painted_line_material_and_outline(self):
        g = uuid.uuid4(); rec = bytearray(28 + 16)
        struct.pack_into('<HI', rec, 0, 0xCF, len(rec)); rec[6], rec[7] = 10 << 1, 3
        struct.pack_into('<H', rec, 8, 2); rec[12:28] = g.bytes_le
        pl = al._parse_painted_line(bytes(rec), None)
        self.assertEqual((pl.style, pl.material, pl.outline), (10, str(g), 3))


class TestLines(unittest.TestCase):
    def code(self, style, **kw):
        return apt_native._line_code(al.PaintedLine([], style=style, **kw))

    def test_styles(self):
        self.assertEqual(self.code(10)[0], 51, 'the wide yellow line of lead-ins, in the code that shows in the sim')
        self.assertEqual([self.code(s)[0] for s in (5, 6, 19, 9)], [4, 4, 4, 6])
        self.assertIn(5, apt_native._PAINTED_REVERSED)
        self.assertNotIn(6, apt_native._PAINTED_REVERSED)
        self.assertNotIn(10, apt_native._PAINTED_REVERSED)

    def test_package_paint_and_border(self):
        self.assertEqual(self.code(0, look='red')[0], 30)
        self.assertEqual(self.code(4, look='yellow')[0], 2)
        self.assertEqual(self.code(2, look='yellow')[0], 3)
        self.assertEqual(self.code(5, look='white')[0], 4, 'a hold stays a hold')
        self.assertEqual(self.code(10, outline=3)[0], 51)
        self.assertIsNone(self.code(10, look='seam'))


class TestGround(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp()); self.tex, self.pol = self.tmp / 'textures', self.tmp / 'polygons'
        self.tex.mkdir(); pol_writer.clear_cache()

    def material(self, name, im, surface='PAINT'):
        im.save(self.tmp / f'{name}.png')
        return {name: {'name': name, 'surface': surface, 'texture': self.tmp / f'{name}.png'}}

    def corners(self, flags):
        mats = self.material('sign', Image.new('RGBA', (8, 8), (200, 0, 0, 255)))
        sign = rect(0, 0, 8.5, 8.5, material='sign', flags=flags, rotation=1.3)
        polys = gm.decal_polygons([sign], mats, self.tex, self.pol, lambda *a: None)
        return {(round((x - LON) * M_LON, 1), round((y - LAT) * M_LAT, 1)): (s, t) for q in sum(polys.values(), [])
                for x, y, s, t in q['points']}

    def test_sign_is_stretched_over_its_rectangle(self):
        self.assertEqual(self.corners(0x8F), {(0, 8.5): (0, 1), (8.5, 8.5): (1, 1), (8.5, 0): (1, 0), (0, 0): (0, 0)})

    def test_sign_without_the_flip_bit_is_upside_down_in_its_file(self):
        self.assertEqual(self.corners(0x0F), {(0, 8.5): (0, 0), (8.5, 8.5): (1, 0), (8.5, 0): (1, 1), (0, 0): (0, 1)})

    def test_see_through_layers(self):
        base = rect(0, 0, 200, 200, priority=0, opacity=200)            # nothing under it: the pavement itself
        strip = rect(50, 20, 1.5, 100, priority=1, fade_m=20.0)
        hard = rect(80, 20, 20, 20, priority=1)
        stain = rect(100, 100, 40, 40, priority=3, material='e6c91014-0000-0000-0000-000000000000', tint=(4, 4, 4, 255), flags=0x0F)
        P = [stain, strip, base, hard]
        kinds = ground_wash.split(P, {})
        self.assertEqual(kinds, {id(strip): 'layer', id(stain): 'stain'})
        surface = gm.apron_surface_fn(P, {}, kinds)
        self.assertEqual([surface(p) == gm.TRANSPARENT for p in P], [True, True, False, False])
        out = ground_wash.polygons(P, {}, kinds, self.tex, self.pol, lambda *a: None)
        self.assertEqual({Path(q['pol_path']).name.split('_')[1] for q in sum(out.values(), [])}, {'layer', 'stain'})
        for f in self.tex.glob('ground_*.png'):
            a = np.asarray(Image.open(f))[..., 3]
            self.assertLessEqual(a.max(), round(255 * ground_wash.COVER))
        a = np.concatenate([np.asarray(Image.open(f))[..., 3].ravel() for f in self.tex.glob('ground_layer*.png')])
        self.assertGreater(a.max(), 100, 'a strip narrower than its fade still shows')

    def test_layers_lie_over_a_runway_the_package_paints(self):
        base, strip = rect(0, 0, 200, 200, priority=0), rect(50, 20, 1.5, 100, priority=1, fade_m=20.0)
        kinds = ground_wash.split([base, strip], {})
        at = lambda e, n: (LAT + n / M_LAT, LON + e / M_LON)
        quad = [at(40, 0), at(40, 150), at(70, 150), at(70, 0)]
        out = sum(ground_wash.polygons([base, strip], {}, kinds, self.tex, self.pol, lambda *a: None, runways=[quad]).values(), [])
        group = lambda q: next(l.split()[1] for l in (self.pol / Path(q['pol_path']).name).read_text().splitlines() if 'LAYER_GROUP' in l)
        over = [q for q in out if group(q) == 'runways']
        self.assertEqual({group(q) for q in out}, {'taxiways', 'runways'})
        P = np.array([[((x - LON) * M_LON, (y - LAT) * M_LAT) for x, y, *_ in q['points']] for q in over])
        self.assertTrue((P[..., 0] > 39.5).all() and (P[..., 0] < 70.5).all() and (P[..., 1] < 150.5).all())
        a, b = P[:, 1] - P[:, 0], P[:, 2] - P[:, 0]; turn = a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]
        self.assertTrue((turn > 0).all(), 'wound as the squares'); self.assertAlmostEqual(turn.sum() / 2, 30 * 150, delta=60)
        self.assertTrue(all(0 <= v <= 1.0001 for q in over for *_, s, t in q['points'] for v in (s, t)))

    def test_undrawn_apron(self):
        p = rect(0, 0, 50, 50, opacity=0)
        self.assertEqual(gm.apron_surface_fn([p], {})(p), gm.TRANSPARENT)

    def test_joint_is_draped_and_paint_is_named(self):
        seam = Image.new('RGBA', (100, 100)); seam.paste((20, 20, 20, 255), (3, 0, 6, 100))
        red = Image.new('RGBA', (16, 16), (118, 51, 52, 255))
        mats = {**self.material('seam', seam), **self.material('red', red)}
        V = [(LAT, LON), (LAT + 30 / M_LAT, LON)]
        a, b, c = (al.PaintedLine(V, material=m) for m in ('seam', 'red', 'unknown'))
        out = gm.line_polygons([a, b, c], mats, self.tex, self.pol, lambda *a: None)
        self.assertEqual([a.look, b.look, c.look], ['seam', 'red', ''])
        self.assertEqual(len(sum(out.values(), [])), 2)


class TestWornShapes(unittest.TestCase):
    def test_near_black_soft_stock_shape(self):
        import types
        import ground_wash as G
        def p(tint, fade, mat='1c464c9e'): return types.SimpleNamespace(material=mat, tint=tint, fade_m=fade)
        self.assertTrue(G._worn(p((14, 14, 14, 255), 5.0), {}))
        self.assertFalse(G._worn(p((14, 14, 14, 255), 5.0), {'1c464c9e': {}}))        # the package's own picture
        self.assertFalse(G._worn(p((14, 14, 14, 255), 0.1), {}))
        self.assertFalse(G._worn(p((0, 0, 0, 0), 5.0), {}))                           # untinted
        self.assertFalse(G._worn(p((72, 75, 80, 255), 5.0), {}))


class TestPropsAreNoGround(unittest.TestCase):
    def test_chocks_are_too_small(self):
        import ground_bake
        T = np.array([[0, 1, 2], [0, 2, 3]])
        for side, ground in ((1.0, False), (20.0, True)):
            P = np.array([[0, 0, 0], [side, 0, 0], [side, 0, side], [0, 0, side]], float)
            self.assertAlmostEqual(ground_bake._plan_area([({}, P, None, None, T)]), side * side)
            self.assertEqual(side * side >= ground_bake.GROUND_MIN_M2, ground)


class TestTwinPanes(unittest.TestCase):
    def test_each_side_gets_its_own_copy(self):
        V = [(0, 0, 0), (2, 0, 0), (2, 2, 0), (0, 2, 0), (5, 0, 0), (7, 0, 0), (7, 2, 0)]
        vt = [v + (0, 0, 1) for v in V] + [v + (0, 0, -1) for v in V[:4]]
        # one pane twice, its two triangles in different order, and a triangle with no twin
        idx = [0, 1, 2, 7, 10, 9, 7, 9, 8, 0, 2, 3, 4, 5, 6]
        p = Path(tempfile.mkdtemp()) / 'pane.obj'
        p.write_text('\n'.join(['I', '800', 'OBJ', '', 'TEXTURE x.png', f'POINT_COUNTS {len(vt)} 0 0 {len(idx)}']
                               + ['VT ' + ' '.join(map(str, v)) + ' 0 0' for v in vt] + [f'IDX {i}' for i in idx]
                               + ['ATTR_no_cull', f'TRIS 0 {len(idx)}']) + '\n')
        self.assertEqual(xp_rules._one_side_each(p), 2)
        L = p.read_text().splitlines(); X, spans, I = xp_rules._tris(L)
        self.assertEqual((len(X), len(I)), (14, 18))
        self.assertEqual(L[spans[0][0] - 1], 'ATTR_cull')
        self.assertEqual(next(l for l in L if l.startswith('POINT_COUNTS')), 'POINT_COUNTS 14 0 0 18')
        N = np.array([[float(x) for x in l.split()[4:7]] for l in L if l.startswith('VT ')])
        T = np.array(I).reshape(-1, 3); face = np.cross(X[T[:, 1]] - X[T[:, 0]], X[T[:, 2]] - X[T[:, 0]])
        side = np.sign((face * N[T].mean(1)).sum(1))
        self.assertEqual(len(set(side)), 1, 'winding and normal agree the same way on every copy')
        self.assertEqual(sorted(np.sign(face[:, 2])), [-1, -1, -1, 1, 1, 1])
        self.assertEqual(xp_rules._one_side_each(p), 0, 'nothing left to do')


if __name__ == '__main__':
    unittest.main()
