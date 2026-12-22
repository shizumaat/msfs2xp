"""Ramp clutter at stands: painted ground is no obstacle, a stand the author equipped gets nothing more."""
import os, sys, tempfile, unittest
from pathlib import Path
from types import SimpleNamespace as N

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import generic_clutter as g

LA, LO = 32.9, -97.0


def box_obj(d, name, w, h):
    V = [(x, y, z) for y in (0, h) for x, z in ((-w, -w), (w, -w), (w, w), (-w, w))]
    I = [0, 1, 2, 0, 2, 3, 4, 5, 6, 4, 6, 7]
    (d / f"{name}.obj").write_text("I\n800\nOBJ\n\nTEXTURE a.png\nPOINT_COUNTS 8 0 0 12\n" + "".join(f"VT {x} {y} {z} 0 1 0 0 0\n" for x, y, z in V)
                                   + "".join(f"IDX {i}\n" for i in I) + "TRIS 0 12\n")


class Stands(unittest.TestCase):
    def setUp(self):
        self.d = Path(tempfile.mkdtemp())
        for name, w, h in (("paint", 300, 0.0), ("slab", 300, 3.0), ("tug", 1.5, 2.0), ("person", 0.3, 1.8)):
            box_obj(self.d, name, w, h)

    def at_stand(self, *objs):
        """clutter within 60 m of one airline gate, with objs = (name, metres east, metres north)"""
        P = g._Plane(LA, LO); R = .003
        layout = N(lat=LA, lon=LO, ident="TEST", taxi_nodes=[], taxi_paths=[], runways=[],
                   aprons=[N(vertices=[(LA - R, LO - R), (LA - R, LO + R), (LA + R, LO + R), (LA + R, LO - R)])],
                   parkings=[N(lat=LA, lon=LO, heading=0.0, radius_m=20.0, kind=8)])
        tile = [dict(zip(("lat", "lon"), P.latlon(x, y)), name=n, hdg=0.0, agl=0.0) for n, x, y in objs]
        out = g.plan(layout, {(32, -97): tile}, self.d, log=lambda *a: None)
        return [o for v in out.values() for o in v if abs(o["lat"] - LA) < 6e-4 and abs(o["lon"] - LO) < 6e-4]

    def test_painted_ground_is_no_obstacle(self):
        bare = self.at_stand()
        self.assertGreater(len(bare), 2)
        self.assertEqual(self.at_stand(("paint", 0, 0)), bare)
        self.assertEqual(self.at_stand(("slab", 0, 0)), [])

    def test_an_equipped_stand_gets_nothing_more(self):
        self.assertEqual(self.at_stand(("tug", 25, 0), ("tug", 25, 10), ("tug", -25, 0)), [])
        self.assertEqual(self.at_stand(("tug", 0, 40), ("tug", 5, 40), ("tug", 10, 40)), [])            # waiting under the terminal
        self.assertTrue(self.at_stand(("tug", 0, 55), ("tug", 5, 55), ("tug", 10, 55)))                   # the next gate's

    def test_people_or_one_tug_do_not_equip_a_stand(self):
        self.assertTrue(self.at_stand(("person", 25, 0), ("person", 25, 5), ("person", 25, 9)))
        self.assertTrue(self.at_stand(("tug", 25, 0)))


if __name__ == "__main__":
    unittest.main()
