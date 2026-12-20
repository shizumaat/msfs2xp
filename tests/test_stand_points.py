import os, sys, tempfile, unittest
from pathlib import Path
from types import SimpleNamespace as N
import numpy as np
from PIL import Image
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import geo_transform
import service_vehicles
import stand_points as S

APT = "I\n1000\n\n1 0 0 0 KTST Test\n1300 45.00000000 -122.00000000 0.00 gate jets|turboprops A1\n1301 D airline ual\n1300 45.10000000 -122.10000000 90.00 gate jets B1\n99\n"


class TestPick(unittest.TestCase):
    def test_by_size_without_bars(self):
        self.assertAlmostEqual(S.pick([], 22), 17.16); self.assertAlmostEqual(S.pick([], 5), 1.5)

    def test_larger_types_bar(self):
        self.assertEqual(S.pick([13.4, 14.5, 15.4, 17.0, 18.0, 18.5, 20.1], 22), 18.5)

    def test_paint_of_the_next_stand_is_no_stop_bar(self):
        self.assertAlmostEqual(S.pick([3.0, 41.0], 22), 17.16)


class TestApply(unittest.TestCase):
    def pack(self):
        d = tempfile.TemporaryDirectory(); self.addCleanup(d.cleanup); p = Path(d.name); (p / 'Earth nav data').mkdir(); (p / 'objects').mkdir()
        (p / 'Earth nav data' / 'apt.dat').write_text(APT); return p

    def rows(self, p):
        return [l.split() for l in (p / 'Earth nav data' / 'apt.dat').read_text().splitlines() if l.startswith('1300')]

    def test_only_own_rows_move_forward(self):
        p = self.pack(); old = S.placed; S.placed = lambda *a: []
        try: self.assertEqual(S.apply(p, [N(lat=45.0, lon=-122.0, heading=0.0, radius_m=22.0)], log=lambda *a: None), 1)
        finally: S.placed = old
        a, b = self.rows(p); ky, _ = geo_transform.metres_per_degree(45.0)
        self.assertAlmostEqual((float(a[1]) - 45) * ky, 17.16, 1); self.assertEqual(a[2:], ['-122.00000000', '0.00', 'gate', 'jets|turboprops', 'A1'])
        self.assertEqual(b[1:3], ['45.10000000', '-122.10000000'])
        self.assertEqual((p / 'Earth nav data' / 'apt.dat').read_text().count('\n'), APT.count('\n'))

    def test_painted_bar_is_found(self):
        p = self.pack(); Image.fromarray(np.full((4, 4, 4), (220, 170, 20, 255), np.uint8)).save(p / 'objects' / 'y.png')
        q = [(-2, -16.2), (2, -16.2), (2, -15.8), (-2, -15.8)]           # z is south: 16 m north of the stand
        (p / 'objects' / 'a.obj').write_text('I\n800\nOBJ\nTEXTURE y.png\nPOINT_COUNTS 4 0 0 6\n' + ''.join(f'VT {x} 0 {z} 0 1 0 0.5 0.5\n' for x, z in q)
                                             + 'IDX 0\nIDX 1\nIDX 2\nIDX 0\nIDX 2\nIDX 3\nATTR_draped\nTRIS 0 6\n')
        P = S.Paint(p, [('objects/a.obj', 45.0, -122.0, 0.0)], (45.0, -122.0)); b = P.bars(45.0, -122.0, 0.0, 29)
        self.assertEqual(len(b), 1); self.assertAlmostEqual(b[0], 16.0, delta=.15)


class TestVehicles(unittest.TestCase):
    def test_aircraft_is_behind_its_startup_location(self):
        P = service_vehicles.under_aircraft(['1300 45.0 -122.0 0.0 gate jets A1']); self.assertEqual(len(P), 3); self.assertLess(P[2][0], P[0][0])


if __name__ == '__main__':
    unittest.main()
