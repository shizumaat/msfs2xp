"""Lighter versions take over only where it is not seen, in the colours of the model they stand for."""
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

import level_look as L
from mesh_convert import mesh_ir

# a box's faces
Q = [[(0, 0, 0), (0, 1, 0), (1, 1, 0), (1, 0, 0)], [(1, 0, 1), (1, 1, 1), (0, 1, 1), (0, 0, 1)], [(0, 0, 1), (0, 1, 1), (0, 1, 0), (0, 0, 0)],
     [(1, 0, 0), (1, 1, 0), (1, 1, 1), (1, 0, 1)], [(0, 1, 0), (0, 1, 1), (1, 1, 1), (1, 1, 0)]]


def box(texture, size=(60, 15, 40), cuts=1, faces=range(5), uv=None, at=(0, 0, 0)):
    """walls and roof, each face in cuts x cuts squares"""
    P, N, U, I = [], [], [], []
    for f in faces:
        a, b, c, d = np.array(Q[f], float); n = -np.cross(b - a, c - a)
        n = n if (n @ ((a + c) / 2 - [.5, 0, .5])) > 0 else -n
        for i in range(cuts):
            for j in range(cuts):
                k = len(P)
                for x, y in ((i, j), (i, j + 1), (i + 1, j + 1), (i + 1, j)):
                    P.append((a + (d - a) * x / cuts + (b - a) * y / cuts) * size + at); N.append(n); U.append(uv[f] if uv else (x / cuts, y / cuts))
                turn = np.cross(c - a, b - a) @ n > 0                # clockwise from outside, as X-Plane wants them
                I += [k, k + 1, k + 2, k, k + 2, k + 3] if turn else [k, k + 2, k + 1, k, k + 3, k + 2]
    return mesh_ir.MeshIR(name="x", positions=np.array(P), normals=np.array(N), uvs=np.array(U, float), indices=np.array(I), texture=texture)


class LevelLook(unittest.TestCase):
    def setUp(self):
        self.d = Path(tempfile.mkdtemp()); self.o = self.d / "objects"; self.o.mkdir(); (self.d / "textures").mkdir()
        im = np.zeros((64, 64, 3), np.uint8); im[:, :32] = 160, 40, 30; im[:, 32:] = 30, 40, 120            # red and blue halves
        Image.fromarray(im).save(self.d / "textures/wall.png"); Image.new("RGBA", (2, 2), (255, 255, 255, 255)).save(self.d / "textures/a_flat.png")
        Image.new("RGBA", (2, 2), (60, 60, 60, 255)).save(self.d / "textures/b_flat.png")
        self.uv = [(.2, .5), (.2, .5), (.8, .5), (.8, .5), (.2, .5)]

    def save(self, name, ir):
        mesh_ir.write_obj8(ir, self.o / f"{name}.obj"); mesh_ir.save(ir, mesh_ir.sidecar_path_for(self.o / f"{name}.obj")); return name

    def near(self, **k):
        return self.save("near", box("../textures/wall.png", cuts=20, uv=self.uv, **k))

    def painted(self):
        self.save("f0", box("../textures/a_flat.png", faces=(0, 1, 2), at=(5, 0, 0))); self.save("f1", box("../textures/b_flat.png", faces=(3, 4), at=(5, 0, 0)))
        got = L.levels((str(self.o), {"near": 1e5}, [(300, "far", ["f0", "f1"], (-5, 0, 0))])); self.assertEqual(got, [(300, ["f0"])]); self.assertFalse((self.o / "f1.obj").exists())
        ir = mesh_ir.load(mesh_ir.sidecar_path_for(self.o / "f0.obj")); im = np.asarray(Image.open(self.o / ir.texture).convert("RGB")); self.assertEqual(len(ir.indices), 30)
        np.testing.assert_allclose(ir.positions.min(0), (5, 0, 0), atol=1e-4)                # on its own origin still
        for t in ir.indices.reshape(-1, 3):
            a, b, e = ir.positions[t]; side = abs(np.cross(b - a, e - a)[0]) > 1
            for u, v in ir.uvs[t]:
                np.testing.assert_allclose(im[int((1 - v) * im.shape[0]), int(u * im.shape[1])], (30, 40, 120) if side else (160, 40, 30), atol=6)
        return ir, im

    def test_painted_walls_take_the_near_picture(self):
        """EFHK's warehouses turned white 600 m away; its de-icing trucks came and went where an object of its own took over"""
        near = box("../textures/wall.png", cuts=20, uv=self.uv); near.shiny, near.texture_normal = .7, "../textures/n.png"; self.save("near", near)
        ir, _ = self.painted(); self.assertEqual((ir.texture, ir.texture_normal, ir.shiny), ("../textures/wall.png", "../textures/n.png", .7))
        for t in ir.indices.reshape(-1, 3):                                                  # a normal map needs a direction
            a, b, c = ir.uvs[t]; self.assertNotEqual((b - a)[0] * (c - a)[1] - (b - a)[1] * (c - a)[0], 0)

    def test_or_its_colours_where_the_picture_cannot_carry_them(self):
        im = np.asarray(Image.open(self.d / "textures/wall.png")).copy(); Image.fromarray(im).save(self.d / "textures/lit.png")         # all of it shines at night
        near = box("../textures/wall.png", cuts=20, uv=self.uv); near.texture_lit = "../textures/lit.png"; self.save("near", near)
        ir, im = self.painted(); self.assertIn("_colours.png", ir.texture); self.assertEqual(im.shape[0] % 4 + im.shape[1] % 4, 0)

    def test_two_parts_share_what_neither_picture_has(self):
        """EFHK's carts: red walls on one picture, blue ones on another"""
        for n, c in (("red", (160, 40, 30)), ("blue", (30, 40, 120))):
            Image.new("RGB", (64, 64), c).save(self.d / f"textures/{n}.png")
        self.save("n0", box("../textures/red.png", cuts=20, faces=(0, 1, 4))); self.save("n1", box("../textures/blue.png", cuts=20, faces=(2, 3)))
        self.save("f0", box("../textures/a_flat.png")); got = L.levels((str(self.o), {"n0": 1e5, "n1": 1e5}, [(300, "far", ["f0"], (0, 0, 0))]))[0]
        irs = [mesh_ir.load(mesh_ir.sidecar_path_for(self.o / f"{s}.obj")) for s in got[1]]; self.assertEqual(got[0], 300)
        self.assertEqual({i.texture: len(i.indices) for i in irs}, {"../textures/red.png": 18, "../textures/blue.png": 12}); self.assertTrue(all((self.o / f"{s}.obj").exists() for s in got[1]))

    def test_windows_are_as_dark_as_in_the_finished_pack(self):
        """EFHK's buses got light grey windows half a kilometre away: clear glass is light in the package"""
        from xp_rules import DAY_RGBA
        Image.new("RGBA", (2, 2), (163, 163, 163, 76)).save(self.d / "textures/pane.png"); Image.new("RGB", (8, 8), (10, 10, 10)).save(self.d / "textures/dark.png"); c = {}
        g = box("../textures/pane.png", faces=(0,), at=(0, 0, -.1)); g.is_glass = True; near = [L.part(g, self.o, c), L.part(box("../textures/dark.png"), self.o, c)]
        rgb = L.colours_seen(near, L.part(box("../textures/a_flat.png", faces=(0,)), self.o, c).T, False) * 255
        self.assertTrue((rgb > 10).all() and (rgb < DAY_RGBA[0]).all(), rgb)

    def test_little_may_change_on_a_small_thing(self):
        """150 pixels were over half of a de-icing truck 680 m away"""
        self.assertEqual([round(L.may_change(n)) for n in (50, 300, 2000, 100_000)], [20, 45, 150, 500])

    def test_a_lost_wall_waits_or_never_comes(self):
        """EFHK's terminals lost whole walls half a kilometre away"""
        self.near(); self.save("same", box("../textures/wall.png", uv=self.uv)); self.save("open", box("../textures/wall.png", uv=self.uv, faces=(0, 2, 3)))
        one = lambda s: L.levels((str(self.o), {"near": 1e5}, [(300, "far", [s], (0, 0, 0))]))[0][0]
        self.assertEqual(one("same"), 300); far = one("open"); self.assertTrue(far is None or far > 2500, far)

    def test_what_is_seen_shrinks_with_distance(self):
        self.near(); c = {}; a = [L.part(mesh_ir.load(mesh_ir.sidecar_path_for(self.o / "near.obj")), self.o, c)]; b = [L.part(box("../textures/wall.png", uv=self.uv, faces=(0, 2, 3)), self.o, c)]
        self.assertGreater(L.changed(a, b, 500)[0], 10 * L.changed(a, b, 4000)[0]); self.assertEqual(L.changed(a, a, 500)[0], 0)

    def test_the_hidden_side_is_not_drawn(self):
        c = {}; p = L.part(box("../textures/wall.png", uv=self.uv), self.o, c); inside = L.Part(p.T[:, ::-1], p.picture, False); both = L.Part(p.T[:, ::-1], p.picture, True)
        lo, hi = np.zeros(3) - 1, np.array([61., 16, 41]); n = [int(L.draw([q], lo, hi, .5, .2)[0].sum()) for q in (p, inside, both)]
        self.assertEqual(n[0], n[2]); self.assertGreater(abs(L.draw([p], lo, hi, .5, .2)[1] - L.draw([inside], lo, hi, .5, .2)[1]).max(), .2)

    def test_versions_follow_and_save(self):
        self.near(); self.save("l1", box("../textures/wall.png", cuts=10, uv=self.uv)); self.save("l2", box("../textures/wall.png", uv=self.uv)); self.save("heavy", box("../textures/wall.png", cuts=19, uv=self.uv))
        got = L.levels((str(self.o), {"near": 1e5}, [(100, "a", ["heavy"], (0, 0, 0)), (200, "b", ["l1"], (0, 0, 0)), (210, "c", ["l2"], (0, 0, 0))]))
        self.assertEqual([g[0] for g in got], [None, 200, None])         # hardly lighter; fits; the last saves 990 triangles more: not worth it
        self.assertEqual(L.levels((str(self.o), {"near": 150}, [(200, "b", ["l1"], (0, 0, 0))]))[0][0], None)               # nothing is drawn there

    def test_at_most_two_versions(self):
        """Noah 2027-01-01: maybe we don't need as many versions"""
        self.save("near", box("../textures/wall.png", cuts=60, uv=self.uv)); V = [(100 * 2 ** k, n, [self.save(n, box("../textures/wall.png", cuts=c, uv=self.uv))], (0, 0, 0)) for k, (n, c) in enumerate((("a", 50), ("b", 30), ("c", 18), ("d", 1)))]
        got = [g[0] for g in L.levels((str(self.o), {"near": 1e5}, V))]; self.assertEqual(sum(g is not None for g in got), L.MOST); self.assertEqual(got, sorted(got, key=lambda g: g or 0) if None not in got[2:] else got)


if __name__ == "__main__":
    unittest.main()
