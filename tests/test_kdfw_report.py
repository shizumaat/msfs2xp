"""KDFW, owner's report 2026-12-20: tan concrete painted yellow, Terminal A's corridors 3.4 m over their jetways, X-Plane's own
jetways without rotundas."""
import math
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace as NS

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import ground_materials
import jetway_rig
import msfs_terraform


def _plate(z, layer, lon0, lon1, lat0=32.0, lat1=32.01):
    ring = [[lon0, lat0], [lon1, lat0], [lon1, lat1], [lon0, lat1], [lon0, lat0]]
    return {"type": "Feature", "properties": {"kind": "flatten", "z_m": z, "layer": layer},
            "geometry": {"type": "Polygon", "coordinates": [ring]}}


class TestPaint(unittest.TestCase):
    def test_tan_is_concrete_and_green_is_paint(self):
        for tan in ((105, 90, 74), (127, 107, 81), (112, 82, 48)):
            self.assertFalse(ground_materials._painted(*tan, 255))
        self.assertTrue(ground_materials._painted(79, 110, 112, 255))       # KMFR's islands
        self.assertTrue(ground_materials._painted(200, 170, 20, 255))


class TestHeights(unittest.TestCase):
    def setUp(self):
        self.ground = msfs_terraform.AuthoredGround({"features": [_plate(176.0, 0, -97.00, -96.99), _plate(172.0, 0, -96.98, -96.97)]})
        self.ground.count_hits([(32.005, -96.995)])

    def test_an_attached_model_is_over_its_containers_ground(self):
        p = {"lat": 32.005, "lon": -96.995, "ground_lat": 32.005, "ground_lon": -96.975}
        self.assertEqual(self.ground.under(p, p["lat"], p["lon"], 3.0)[2], 172.0)
        p["ground_lon"] = -96.985                                            # between the plates
        self.assertEqual(self.ground.under(p, p["lat"], p["lon"], 3.0, lambda la, lo: 172.6), (None, "terrain", 172.6))
        self.assertEqual(self.ground.under(p, p["lat"], p["lon"], 0.0, lambda la, lo: 172.6)[2], 176.0)
        del p["ground_lat"], p["ground_lon"]
        self.assertEqual(self.ground.under(p, p["lat"], p["lon"], 3.0)[2], 176.0)

    def test_layers_are_signed(self):
        self.assertEqual([msfs_terraform._layer({"Layer": v}) for v in (4294967295, 3, 0)], [-1, 3, 0])


class TestContainerGround(unittest.TestCase):
    def test_the_gates_tell_the_containers_ground(self):
        """Corridors end 3.3 m over the ground at the gates on known ground, so also where only the container's is unknown"""
        import numpy as np
        import jetway_mounts
        ground = msfs_terraform.AuthoredGround({"features": [_plate(176.0, 0, -97.00, -96.98)]})
        m_lon = 111320 * math.cos(math.radians(32.005))
        gates = [(32.005, lon + k * 30 / m_lon) for lon in (-96.999, -96.990) for k in range(6)]
        # a terminal whose six corridor ends lie 3.3-6.6 m over its gates' ground, with a roof at 12 m
        verts = np.array([(k * 30.0, y, 0.0) for k in range(6) for y in (3.3, 6.6, 12.0)])
        hung = (32.005, -96.97)
        models = [(None, 32.005, -96.999, 0.0, 176.0, verts), (hung, 32.005, -96.990, 0.0, 3.0, verts)]
        for first in (171.3, 172.6, 176.8):
            got = jetway_mounts.container_grounds(gates, models, ground, lambda la, lo: first)
            self.assertAlmostEqual(got[hung], 173.0, places=2)
        self.assertEqual(jetway_mounts.container_grounds(gates[6:], models[1:], ground, lambda la, lo: 172.6), {})


class TestRotundas(unittest.TestCase):
    def test_the_rotunda_faces_its_corridor(self):
        jw = NS(rotunda_xz=(0.0, 0.0), tunnel_bearing=0.0, size=1, parked_length=16.0, style=0, column=False)
        (fac, ((la, lo, wall), end)), = jetway_rig.xplane_rotundas([(jw, 32.0, -97.0, 0.0)], lambda a, b: 90.0)
        self.assertTrue(fac.endswith("Jetway_1_solid.fac")); self.assertEqual(wall, 1)
        self.assertAlmostEqual((lo + 97.0) * 111320 * math.cos(math.radians(32)), 0.6, places=2)
        self.assertEqual(end[:2], (32.0, -97.0))


if __name__ == "__main__":
    unittest.main()
