"""KSLC, owner 2026-12-22: soft strips listed before their slab, dirt bands along the taxiways, the package's own taxi lines, and window
halves that kept opposite sides."""
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

import airport_layout as al
import apt_native
import ground_wash
import xp_rules
from test_material_ground_layers import LAT, LON, M_LAT, M_LON, rect


def _node(e, n):
    return LAT + n / M_LAT, LON + e / M_LON


class SoftStrips(unittest.TestCase):
    def setUp(self):
        self.slab = rect(0, 0, 200, 60, priority=1, opacity=255, fade_m=0.0)
        self.strip = rect(20, 29, 160, 1.6, priority=1, opacity=170, fade_m=20.0)

    def test_a_strip_listed_before_its_slab_is_a_layer(self):
        kinds = ground_wash.split([self.strip, self.slab], {})
        self.assertEqual(kinds, {id(self.strip): 'layer'})

    def test_the_fade_runs_outward_and_stays_on_the_pavement(self):
        cv = np.zeros((ground_wash.PX, ground_wash.PX, 4), np.float32); y1 = ground_wash.RES * ground_wash.PX - 100
        paved = np.zeros(cv.shape[:2], np.uint8)
        xy = np.array([(20, 29), (180, 29), (180, 30.6), (20, 30.6)], float); px = lambda e, n: (int((y1 - n) / ground_wash.RES), int(e / ground_wash.RES))
        paved[px(0, 60)[0]:px(0, 20)[0], :] = 1
        ground_wash._paint(cv, self.strip, 'layer', xy, None, np.full(3, 60, np.float32), 0, y1, paved)
        a = lambda e, n: float(cv[px(e, n)][3])
        self.assertAlmostEqual(a(100, 29.8), 170 / 255, delta=.02)
        self.assertAlmostEqual(a(100, 40.6), 170 / 255 / 2, delta=.03)
        self.assertEqual(a(100, 52), 0)
        self.assertEqual(a(100, 15), 0)                       # 14 m away, but not on pavement


class OwnLines(unittest.TestCase):
    def _layout(self, painted_to):
        line = SimpleNamespace(style=10, look='', outline=0, lit=False, vertices=[_node(0, 0), _node(painted_to, 0)])
        path = SimpleNamespace(start=0, end=1, kind=1)
        return SimpleNamespace(lat=LAT, lon=LON, painted_lines=[line], taxi_paths=[path], taxi_nodes=[_node(0, 0), _node(1000, 0)],
                               path_end_node=lambda p: p.end)

    def test_share_of_the_taxi_paths(self):
        for metres, own in ((900, True), (200, False)):
            L = self._layout(metres)
            self.assertEqual(apt_native._paints_own_taxi_lines(L, apt_native._Plane(LAT, LON)), own)


class WindowHalves(unittest.TestCase):
    def test_halves_facing_opposite_ways_get_both_sides(self):
        P = [(0, 0, 0), (4, 0, 0), (4, 3, 0), (0, 3, 0)]
        vt = [f'VT {x} {y} {z} 0 0 {s} 0 0' for s in (1, -1) for x, y, z in P]
        text = lambda idx: '\n'.join(['I', '800', 'OBJ', 'POINT_COUNTS 8 0 0 6', *vt, *(f'IDX {i}' for i in idx), 'ATTR_no_cull', 'ATTR_blend',
                                      'TRIS 0 6', ''])
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / 'a.obj'; p.write_text(text((0, 1, 2, 4, 7, 6)))
            self.assertEqual(xp_rules._one_side_each(p), 1)
            out = p.read_text(); self.assertIn('ATTR_cull\nTRIS 0 12\nATTR_no_cull', out)
            p.write_text(text((0, 1, 2, 0, 2, 3)))            # both halves face the same way: left alone
            self.assertEqual(xp_rules._one_side_each(p), 0)


if __name__ == '__main__':
    unittest.main()
