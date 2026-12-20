"""missing_parts: a coarser level gets back the parts of a building it leaves out, and nothing it has under another name."""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent / "fixtures"))
from gltf_builder import GltfBuilder  # noqa: E402

import missing_parts as M
from bgl_extractor import _mat_mul, _node_matrix


def _glb(parts):
    """parts: {name: (low corner, high corner)}, each a slanted quad; the first material has a texture"""
    b = GltfBuilder(); mats = {}
    for name, (lo, hi) in parts.items():
        m = mats.setdefault(name[:3], None)
        if m is None:
            m = mats[name[:3]] = b.add_material(name[:3], base_color_texture_index=b.add_texture(b.add_image_uri(f"{name[:3]}.png")))
        V = [(lo[0], lo[1], lo[2]), (hi[0], lo[1], lo[2]), (hi[0], hi[1], hi[2]), (lo[0], hi[1], hi[2])]
        b.add_node(mesh_index=b.add_mesh(V, [0, 1, 2, 0, 2, 3], normals=[(0, 1, 0)] * 4, uvs=[(0, 0)] * 4, material_index=m),
                   name=name, translation=(1.0, 2.0, 3.0))
    return b.build()


FULL = {"roof": ((0, 20, 0), (200, 25, 200)), "base": ((0, 0, 0), (200, 5, 200)), "shades_high": ((0, 19, 0), (190, 21, 190)),
        "glass": ((0, 5, 0), (200, 20, 1)), "lights": ((10, 16, 10), (180, 18, 180))}
COARSE = {"roof.001": FULL["roof"], "base.001": FULL["base"], "shades_low": ((0, 19, 0), (191, 21, 190)), "glass.004": FULL["glass"]}


class TestMissingParts(unittest.TestCase):
    def test_the_missing_part_comes_over_whole(self):
        glb, names = M.add(_glb(FULL), _glb(COARSE), _node_matrix, _mat_mul)
        self.assertEqual(names, ["lights"])
        js, at = M._split(glb); nd = js["nodes"][-1]; p = js["meshes"][nd["mesh"]]["primitives"][0]
        self.assertEqual(len(js["nodes"]), 5); self.assertIn(4, js["scenes"][0]["nodes"]); self.assertEqual(nd["translation"], [1.0, 2.0, 3.0])
        a = js["accessors"][p["attributes"]["POSITION"]]; v = js["bufferViews"][a["bufferView"]]
        P = np.frombuffer(glb, "<f4", a["count"] * 3, at + v["byteOffset"]).reshape(-1, 3)
        self.assertEqual(P.tolist(), [[10, 16, 10], [180, 16, 10], [180, 18, 180], [10, 18, 180]])
        t = js["textures"][js["materials"][p["material"]]["pbrMetallicRoughness"]["baseColorTexture"]["index"]]
        self.assertEqual(js["images"][t["source"]]["uri"], "lig.png")

    def test_nothing_is_added_over_the_budget_or_to_a_level_cut_up_otherwise(self):
        self.assertEqual(M.add(_glb(FULL), _glb(COARSE), _node_matrix, _mat_mul, most=1)[1], [])
        self.assertEqual(M.add(_glb(FULL), _glb({"joined": ((0, 0, 0), (200, 25, 200))}), _node_matrix, _mat_mul)[1], [])


if __name__ == "__main__":
    unittest.main()
