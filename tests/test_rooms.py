"""A painted room becomes five walls behind its window."""
import unittest

import numpy as np

from mesh_convert import rooms as R


class Rooms(unittest.TestCase):
    def setUp(self):
        # a 10 x 3.5 m pane facing +z (clockwise, as MSFS has them), two rooms wide
        P = np.array([[0, 0, 0], [10, 0, 0], [10, 3.5, 0], [0, 3.5, 0]], float); U = np.array([[0, .25], [.5, .25], [.5, 0], [0, 0]], float)
        self.T, self.U = P[[[0, 2, 1], [0, 3, 2]]], U[[[0, 2, 1], [0, 3, 2]]]

    def test_cells(self):
        c = R.cells(self.T, self.U, np.array([.25, .25])); self.assertEqual(len(c), 2)
        self.assertEqual(sorted(round(float(np.ptp(np.array(p)[:, 0])), 3) for _, p, _ in c.values()), [5, 5])

    def test_floors_that_reuse_the_picture(self):
        up = self.T + [0, 4, 0]; c = R.cells(np.concatenate([self.T, up]), np.concatenate([self.U, self.U]), np.array([.25, .25]))
        self.assertEqual(len(c), 4); self.assertTrue(all(np.ptp(np.array(p)[:, 1]) < 3.6 for _, p, _ in c.values()))

    def test_box(self):
        n, pts, _ = next(iter(R.cells(self.T, self.U, np.array([.25, .25])).values()))
        V, N, U, I = (np.array(x) for x in R.box(pts, n, 2.0, (1, 2), 4))
        self.assertAlmostEqual(V[:, 2].max(), -R.RECESS_M); self.assertAlmostEqual(V[:, 2].min(), -R.RECESS_M - 2)
        self.assertTrue((U[:, 0] >= .25).all() and (U[:, 0] <= .5).all() and (U[:, 1] >= .5).all() and (U[:, 1] <= .75).all())
        mid = V.mean(0)
        for a, b, c in I.reshape(-1, 3):                              # every wall faces into the room
            g = np.cross(V[b] - V[a], V[c] - V[a]); self.assertLess(g @ N[a], 0)
            self.assertGreaterEqual((mid - V[a]) @ N[a], 0)
        back = V[:, 2] < -2; self.assertLess(U[back, 1].min(), U[back, 1].max())
        top = V[back][:, 1] > 1.75; self.assertLess(U[back][top, 1].max(), U[back][~top, 1].min())          # picture upright
        self.assertEqual(len(I) // 3, 26)

    def test_flat_picture(self):
        n, pts, _ = next(iter(R.cells(self.T, self.U, np.array([.25, .25])).values()))
        V, N, U, I = (np.array(x) for x in R.box(pts, n, 0, (1, 2), 4))
        self.assertEqual((len(V), len(I)), (4, 6)); self.assertTrue(np.allclose(V[:, 2], -R.RECESS_M))

    def test_materials_of_one_name_get_files_of_their_own(self):
        import importlib
        C = importlib.import_module("mesh_convert.convert"); g = {"materials": [{"name": R.NAME}, {"name": "Wall"}, {"name": R.NAME}, {"name": "wall"}]}
        self.assertEqual([C.material_name(g, k) for k in range(4)], [R.NAME, "Wall", R.NAME + "_n2", "wall_n2"])

    def test_backing(self):
        near, far, side = self.T - [0, 0, .05], self.T - [0, 0, 1.0], self.T + [20, 0, -.05]
        self.assertEqual(R.backing(np.concatenate([near, far, side]), self.T).tolist(), [True] * 2 + [False] * 4)
        self.assertTrue(R._blank({"name": "x"})); self.assertFalse(R._blank({"emissiveTexture": {"index": 0}}))

    def test_depth(self):
        A = np.array([[-5, -5, -3.0]]); E1, E2 = np.array([[20, 0, 0.0]]), np.array([[0, 20, 0.0]])
        self.assertAlmostEqual(R._free(np.zeros(3), np.array([0, 0, -1.0]), A, E1, E2), 3)
        self.assertGreater(R._free(np.zeros(3), np.array([0, 0, 1.0]), A, E1, E2), 1e8)


if __name__ == "__main__":
    unittest.main()
