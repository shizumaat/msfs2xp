"""skin_pose: figures stored in centimetres over a skeleton in metres (Taimodels HECA people, 180 m tall) come out man-sized."""
import unittest

import numpy as np

from mesh_convert import skin_pose


class BodyToBindTest(unittest.TestCase):
    # joints of a standing figure, metres, Y up: feet, hips, head, hands
    BIND = np.array([[-.1, 0, .05], [.1, 0, .05], [0, 1, 0], [0, 1.7, 0], [-.5, 1.4, .1], [.5, 1.4, .1]])

    def _skin(self, body):
        ib = np.repeat(np.eye(4)[None], 6, 0); ib[:, :3, :3] *= 100; ib[:, :3, 3] = -100 * self.BIND
        J = np.zeros((6, 4), int); J[:, 0] = range(6); w = np.zeros((6, 4)); w[:, 0] = 1
        return skin_pose.body_to_bind(body, J, w, ib)

    def test_centimetres_lying_down_are_matched(self):
        body = 100 * np.c_[self.BIND[:, 0], self.BIND[:, 2], -self.BIND[:, 1]]      # along -Z
        fit = self._skin(body)
        np.testing.assert_allclose(body @ fit[:3, :3].T, self.BIND, atol=1e-9)

    def test_a_skin_that_agrees_is_left_alone(self):
        self.assertIsNone(self._skin(self.BIND + 0.05))

    def test_a_body_that_fits_nothing_is_left_alone(self):
        rng = np.random.default_rng(1)
        self.assertIsNone(self._skin(5000 + 900 * rng.random((6, 3))))


class CubicClipTest(unittest.TestCase):
    def test_tangents_are_not_keys(self):
        import importlib
        C = importlib.import_module("mesh_convert.convert")
        data = np.array([0, 1] + [0, 0, 0, 0, .7071, 0, 0, .7071, 0, 0, 0, 0] * 2, "<f4").tobytes()
        gltf = {"accessors": [{"bufferView": 0, "componentType": 5126, "count": 2, "type": "SCALAR"},
                              {"bufferView": 1, "componentType": 5126, "count": 6, "type": "VEC4"}],
                "bufferViews": [{"buffer": 0, "byteLength": 8}, {"buffer": 0, "byteOffset": 8, "byteLength": 96}],
                "animations": [{"name": "a", "samplers": [{"input": 0, "output": 1, "interpolation": "CUBICSPLINE"}],
                                "channels": [{"sampler": 0, "target": {"node": 0, "path": "rotation"}}]}]}
        values = C.read_gltf_animations(gltf, [data])[0]["values"]
        np.testing.assert_allclose(values, [[.7071, 0, 0, .7071]] * 2, atol=1e-6)


if __name__ == "__main__":
    unittest.main()
