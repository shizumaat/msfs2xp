import re
import tempfile
import unittest
from pathlib import Path

import numpy as np

import own_plants
import stock_fences

DATA = Path(own_plants.__file__).parent / "data"; PLANTS = DATA / "plants"
TREE, LOW, POT, PALM = "cd6bee6435fe344e9bbfcf744522cfb4", "026e638629f9e44caae019078ba2b699", "eea21ae84ee62c4e89130587412d7edc", "ab8d73d89bb6a84ab5a7302da3c1ccb4"
PANEL, GATE = "9f16caa6d38f734eb08a2b5c7023844a", "bc9076418dbd8744aa8cc61c961f39dc"
quiet = lambda *a: None


def at(guid, lat=36.5, lon=-121.5, scale=1.0, up=0.0, **k):
    return dict(guid=guid, lat=lat, lon=lon, hdg=k.pop("hdg", 0.0), scale=scale, height_offset=up, is_agl=True, **k)


class Forests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(); self.pack = Path(self.tmp.name) / "KXXX Test (Import)"; self.pack.mkdir(); self.addCleanup(self.tmp.cleanup)

    def test_trees_become_forest_points_with_seasons(self):
        rest, laid = own_plants.plant([at(TREE), at(TREE, 36.6), at(LOW, scale=.85, up=-.63), at("0" * 32), at(POT)], PLANTS, self.pack, log=quiet)
        self.assertEqual([p["guid"] for p in rest], ["0" * 32, POT]); self.assertEqual(sorted(len(p[2]) for p in laid), [1, 2]); self.assertEqual({p[1] for p in laid}, {767})
        lib = (self.pack / "library.txt").read_text(); self.assertEqual(lib.count("EXPORT_SEASON"), 4); self.assertEqual(len(re.findall(r"^EXPORT ", lib, re.M)), 1)
        for path, _d, _p in laid:
            self.assertIn(" " + path + " ", lib)
        for f in re.findall(r"plants/\S+\.for", lib):
            for t in re.findall(r"\S+\.png", (self.pack / f).read_text()):
                self.assertTrue((self.pack / "plants" / t).is_file(), t)
        own_plants.plant([at(TREE)], PLANTS, self.pack, log=quiet); self.assertEqual((self.pack / "library.txt").read_text().count("EXPORT"), 1)     # converted again: no old lines

    def test_a_cut_keeps_the_authors_size_and_depth(self):
        whole = (PLANTS / "low_shrub_sum.for").read_text(); part = own_plants.cut(whole, .5, .2)
        top = lambda t: max(float(l.split()[2]) for l in t.splitlines() if l.startswith("VERTEX")); row = lambda t: [float(q) for q in re.search(r"^TREE (.*)$", t, re.M)[1].split()[:8]]
        self.assertAlmostEqual(top(part), top(whole) * .5 - .2, 3); a, b = row(whole), row(part)
        self.assertAlmostEqual(b[7], a[7] * .5 - .2, 2); self.assertAlmostEqual(b[1] + b[3], a[1] + a[3]); self.assertAlmostEqual(b[3] / a[3], b[7] / (a[7] * .5), 1)     # the buried part leaves the billboard too

    def test_many_sizes_share_few_files_and_buried_ones_go(self):
        rng = np.random.default_rng(1); _r, laid = own_plants.plant([at(LOW, scale=float(s), up=-float(d)) for s, d in zip(rng.uniform(.6, 1.1, 90), rng.uniform(0, .9, 90))], PLANTS, self.pack, log=quiet)
        self.assertLessEqual(len({p[0] for p in laid}), own_plants.MAX_CUTS)
        self.assertEqual(own_plants.plant([at(LOW, up=-3.0)], PLANTS, self.pack, log=quiet), ([], []))

    def test_every_forest_is_sound(self):
        for f in PLANTS.glob("*.for"):
            size, tris = None, 0; V = []
            for l in f.read_text().splitlines() + ["MESH_3D"]:
                w = l.split()
                if w and w[0] in ("MESH", "MESH_3D") and size:
                    v = np.array(V); t = np.array(I).reshape(-1, 3); self.assertEqual((len(v), len(I)), size); self.assertLess(max(I), len(v)); self.assertTrue(((v[:, 6:] >= 0) & (v[:, 6:] <= 1)).all(), f.name)
                    p = v[:, :3]; n = np.cross(p[t[:, 1]] - p[t[:, 0]], p[t[:, 2]] - p[t[:, 0]]); wood = v[t].mean(1)[:, 8:].sum(1) == 0
                    self.assertFalse(((n * v[t].mean(1)[:, 3:6]).sum(1)[wood] > 1e-7).mean() > .1 if wood.any() else False, f.name); size = None                      # clockwise from outside
                if w and w[0] == "MESH":
                    size, V, I = (int(w[4]), int(w[5])), [], []
                elif w and w[0] == "VERTEX":
                    V.append([float(q) for q in w[1:]])
                elif w and w[0] == "IDX":
                    I += map(int, w[1:])

    def test_the_users_pick_wins(self):
        self.assertEqual(len(own_plants.plant([at(TREE)], PLANTS, self.pack, picks=[TREE], log=quiet)[0]), 1)


class Planters(unittest.TestCase):
    def test_planter_and_palm_are_objects_of_the_pack(self):
        with tempfile.TemporaryDirectory() as d:
            obj, tex = Path(d) / "o", Path(d) / "t"; obj.mkdir(); tex.mkdir(); stems, guids = {}, {}
            self.assertEqual(own_plants.register([at(POT), at(PALM), at(TREE)], PLANTS, obj, tex, stems, guids, lambda p: guids.get(p["guid"]), log=quiet), 2)
            self.assertEqual(set(stems), {"plant_pot", "plant_small_palm"}); self.assertIn("TEXTURE ../textures/planter_ALB.png", (obj / "plant_pot.obj").read_text()); self.assertTrue((tex / "planter_ALB.png").is_file())
            for stem in stems:
                L = (obj / f"{stem}.obj").read_text().splitlines(); vt = [l for l in L if l.startswith("VT ")]; idx = [int(i) for l in L if l.startswith("IDX") for i in l.split()[1:]]
                self.assertEqual(f"POINT_COUNTS {len(vt)} 0 0 {len(idx)}", next(l for l in L if l.startswith("POINT"))); self.assertLess(max(idx), len(vt))


class Fences(unittest.TestCase):
    M_LON = 111320 * np.cos(np.radians(36.5))

    def test_pieces_become_one_fence_with_a_gate(self):
        x = [2.75, 8.25, 13.75, 13.75 + 2.75 + 2.875, 22.25 + 2.75, 30.5 - 2.75 + 2.75]; pieces = [at(PANEL, lon=-121.5 + e / self.M_LON, hdg=90.0) for e in x[:3]] + [at(GATE, lon=-121.5 + x[3] / self.M_LON, hdg=0.0, scale=1.5333)] + [at(PANEL, lon=-121.5 + x[4] / self.M_LON, hdg=270.0)]
        rest, laid, own = stock_fences.take(pieces + [at("0" * 32)], DATA / "stock_fences.json", centre=(36.51, -121.5), log=quiet)
        self.assertEqual((len(rest), len(laid), len(own)), (1, 1, 5)); pts = laid[0][2]; self.assertEqual([w for *_q, w in pts], [0, 4, 0, 0])
        self.assertAlmostEqual(abs(pts[-1][1] - pts[0][1]) * self.M_LON, 27.75, 0); self.assertLess(pts[0][1], pts[-1][1])                     # the airport, north of it, on its left
        gate = abs(pts[2][1] - pts[1][1]) * self.M_LON; self.assertAlmostEqual(gate, 5.75, 0)
        flipped = stock_fences.take(pieces, DATA / "stock_fences.json", centre=(36.49, -121.5), log=quiet)[1][0][2]; self.assertGreater(flipped[0][1], flipped[-1][1]); self.assertEqual([w for *_q, w in flipped], [0, 4, 0, 0])

    def test_a_ring_and_a_fork_lose_no_piece(self):
        q = [((0, 0), (5, 0), 0), ((5, 0), (5, 5), 0), ((5, 5), (0, 5), 0), ((0, 5), (0, 0), 0)]
        c = stock_fences.chains(q); self.assertEqual((len(c), len(c[0])), (1, 5)); c = stock_fences.chains(q + [((5, 5), (10, 5), 0)]); self.assertEqual(sum(len(k) - 1 for k in c), 5)


if __name__ == "__main__":
    unittest.main()
