"""Window frames painted on see-through glass stay as a surface of their own (KMSP's concourses)."""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from mesh_convert import mullions as M


def glass(pane_alpha=215, frame=(180, 180, 180), every=16):
    a = np.zeros((128, 128, 4), np.uint8); a[:] = (30, 30, 30, pane_alpha)
    a[::every] = a[:, ::every] = (*frame, 255)
    return a


class Frames(unittest.TestCase):
    def test_frames_kept_panes_cleared(self):
        out = M.frames(glass())
        self.assertEqual(out[0, 5].tolist(), [180, 180, 180, 255]); self.assertEqual(out[5, 5].tolist(), [180, 180, 180, 0])

    def test_plain_glass_has_none(self):
        a = glass(); a[:] = (30, 30, 30, 215)
        self.assertIsNone(M.frames(a))

    def test_solid_wall_has_none(self):
        a = glass(); a[..., 3] = 255
        self.assertIsNone(M.frames(a))

    def test_only_the_part_in_use_counts(self):
        a = glass(); a[64:] = (30, 30, 30, 215); uv = np.random.default_rng(0).random((500, 2)) * [1, .4] + [0, .55]
        self.assertIsNone(M.frames(a, uv)); self.assertIsNotNone(M.frames(a, uv - [0, .5]))


if __name__ == '__main__':
    unittest.main()
