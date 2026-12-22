import json
import tempfile
import unittest
from pathlib import Path

import obj_scale
import own_plants

PLANTS = Path(own_plants.__file__).parent / "data" / "plants"
TREE = "cd6bee6435fe344e9bbfcf744522cfb4"


class OwnPlants(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(); root = Path(self.tmp.name); self.obj, self.tex = root / "objects", root / "textures"
        self.obj.mkdir(); self.tex.mkdir(); self.addCleanup(self.tmp.cleanup)

    def _run(self, placements, stems=None, guids=None, picks=()):
        self.stems, self.guids = stems or {}, guids or {}
        return own_plants.register(placements, PLANTS, self.obj, self.tex, self.stems, self.guids, lambda p: self.guids.get(p["guid"]), picks, lambda *a: None)

    def test_a_known_plant_becomes_a_model_of_the_pack(self):
        self.assertEqual(self._run([{"guid": TREE}, {"guid": TREE}, {"guid": "0" * 32}]), 2)
        self.assertEqual(self.stems, {"plant_dragon_tree": ["plant_dragon_tree"]}); self.assertEqual(self.guids[TREE], "plant_dragon_tree")
        text = (self.obj / "plant_dragon_tree.obj").read_text(); self.assertIn("TEXTURE ../textures/msfs2xp_plants.png", text)
        self.assertTrue((self.tex / "msfs2xp_plants.png").exists())
        half = (self.obj / (obj_scale.make_scaled_variant(self.obj, "plant_dragon_tree", .5) + ".obj")).read_text()
        self.assertIn("ATTR_LOD 0.00000 80.00000", half)

    def test_the_packages_own_model_and_the_users_pick_win(self):
        self.assertEqual(self._run([{"guid": TREE}], {"tree": ["tree"]}, {TREE: "tree"}), 0)
        self.assertEqual(self._run([{"guid": TREE}], picks=[TREE]), 0)

    def test_every_listed_plant_exists_and_is_sound(self):
        for v in json.loads((PLANTS / "plants.json").read_text())["plants"].values():
            L = (PLANTS / f"{v['plant']}.obj").read_text().splitlines(); vt = [l for l in L if l.startswith("VT ")]
            idx = [int(i) for l in L if l.startswith("IDX") for i in l.split()[1:]]
            self.assertEqual(f"POINT_COUNTS {len(vt)} 0 0 {len(idx)}", next(l for l in L if l.startswith("POINT")))
            self.assertLess(max(idx), len(vt)); self.assertEqual(sum(int(l.split()[2]) for l in L if l.startswith("TRIS")), len(idx))


if __name__ == "__main__":
    unittest.main()
