import math, sys, tempfile, unittest
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import apt_native
import ground_bake as G


def square(x, y, size, turn, name='Concrete'):
    """a concrete square of a model (glTF: x west, z south as the converter turns it), its texture turned clockwise by so many degrees"""
    en = np.array([(x, y), (x + size, y), (x + size, y + size), (x, y + size)], float); a = math.radians(turn)
    uv = np.stack([en @ (math.sin(a), math.cos(a)), en @ (math.cos(a), -math.sin(a))], 1) / 25
    mi = dict(name=name, mode='OPAQUE', cutoff=.5, albedo=None, factor=[1, 1, 1, 1], model='m')
    return mi, np.stack([-en[:, 0], np.zeros(4), en[:, 1]], 1), uv, np.ones((4, 4), np.float32), np.array([(0, 1, 2), (0, 2, 3)])


class TestDirection(unittest.TestCase):
    def trace(self, *parts):
        with tempfile.TemporaryDirectory() as d:
            return G.surface_classifier({'m': list(parts)}, [('m', 45.0, -122.0, 0.0)], [], Path(d), log=lambda *a: None).pavement()

    def test_triangle_angle_is_clockwise_from_north(self):
        mi, P, UV, C, T = square(0, 0, 100, 29)
        self.assertEqual(G._tri_angles(-P[:, 0], P[:, 2], UV, T).tolist(), [29, 29])

    def test_one_direction(self):
        p = self.trace(square(0, 0, 100, 29)); self.assertEqual([(q[0], q[3]) for q in p], [(2, 29)])
        self.assertTrue(apt_native._traced_rows(p, {})[0].startswith('110 2 0.25 29.00 '))

    def test_second_direction_is_drawn_over_the_whole(self):
        p = self.trace(square(0, 0, 200, 10), square(200, 0, 100, 60)); self.assertEqual([q[3] for q in p], [60, 10])

    def test_directions_wrap(self):
        self.assertEqual(G._directions(np.array([89] * 50 + [0] * 50 + [1] * 50 + [255] * 900), 10), [0])

    def test_asphalt_lines(self):
        t = np.full((64, 64, 4), .5, np.float32); t[..., 3] = 1; self.assertIsNone(G._runs_along(t)); t[::16] = .2
        self.assertEqual(G._runs_along(t), 0); self.assertEqual(G._runs_along(t.transpose(1, 0, 2)), 1)
        mi, P, UV, C, T = square(0, 0, 100, 129)                       # u points 129 degrees from north
        self.assertEqual(G._line_angles(-P[:, 0], P[:, 2], UV, T, 0).tolist(), [129, 129])
        self.assertEqual(G._line_angles(-P[:, 0], P[:, 2], UV, T, 1).tolist(), [39, 39])

    def test_asphalt_heading_follows_its_lines(self):
        from PIL import Image
        with tempfile.TemporaryDirectory() as d:
            a = np.full((64, 64, 3), 100, np.uint8); a[::16] = 40; Image.fromarray(a).save(Path(d) / 'asphalt.png'); q = square(0, 0, 100, 129, 'Asphalt')
            q[0]['albedo'] = 'asphalt.png'
            p = G.surface_classifier({'m': [q]}, [('m', 45.0, -122.0, 0.0)], [d], Path(d) / 's', log=lambda *a: None).pavement()
        self.assertEqual([x[3] for x in p], [129])


if __name__ == '__main__':
    unittest.main()
