"""Painted vertex colours become a few shaded copies of the material."""
import importlib
import unittest

import numpy as np

from mesh_convert import lod_sheet, vertex_shade

mc = importlib.import_module("mesh_convert.convert")


def wall(x, y0=0.0):
    return [(x, y0, 0), (x + 4, y0, 0), (x + 4, y0 + 4, 0), (x, y0 + 4, 0)]


def model(colours, mode="OPAQUE", flat=False, size=1.0):
    V, C, T = [], [], []
    for n, c in enumerate(colours):
        T += [4 * n + k for k in (0, 1, 2, 0, 2, 3)]; C += [c] * 4
        V += [(x, z * 0, y) for x, y, z in wall(5 * n)] if flat else [tuple(size * q for q in v) for v in wall(5 * n)]
    g = {"buffers": [], "bufferViews": [], "accessors": [], "nodes": [{"mesh": 0}], "materials": [{"name": "w", "alphaMode": mode}]}; b = []
    half = np.asarray(C, "<f2"); half = np.c_[half, np.ones(len(half), "<f2")]
    g["accessors"] += [lod_sheet._add(g, b, np.asarray(V, "<f4"), "VEC3"), lod_sheet._add(g, b, np.asarray(T, "<u4").reshape(-1, 1), "SCALAR")]
    g["accessors"].append(dict(lod_sheet._add(g, b, half, "VEC3"), componentType=5123, type="VEC4"))
    g["meshes"] = [{"primitives": [{"attributes": {"POSITION": 0, "COLOR_0": 2}, "indices": 1, "material": 0}]}]
    return g, b


def run(*a, **k):
    g, b = model(*a, **k)
    return vertex_shade.split(g, b, {0: np.eye(4)}, mc.read_accessor), g


class Shade(unittest.TestCase):
    def test_two_shades(self):
        n, g = run([(1, 1, 1), (.45, .45, .45)])
        P = g["meshes"][0]["primitives"]
        self.assertEqual((n, len(P)), (1, 2))
        f = {tuple(np.round((g["materials"][p["material"]].get("pbrMetallicRoughness") or {}).get("baseColorFactor", [1])[:1], 2)) for p in P}
        self.assertEqual(f, {(1,), (.45,)}); self.assertEqual([p["extras"]["ASOBO_primitive"]["PrimitiveCount"] for p in P], [2, 2])

    def test_white_is_untouched(self):
        n, g = run([(1, 1, 1), (.97, .97, .97)]); self.assertEqual((n, len(g["meshes"][0]["primitives"])), (0, 1))

    def test_one_colour_keeps_one_part(self):
        n, g = run([(.95, .25, .25)] * 2); self.assertEqual((n, len(g["meshes"][0]["primitives"])), (1, 1))
        np.testing.assert_allclose(g["materials"][1]["pbrMetallicRoughness"]["baseColorFactor"], [.95, .25, .25, 1], atol=.06)

    def test_hue_is_kept(self):
        # KMRY's Del Monte Aviation: tan walls, a tan hangar and dark green frames, not olive, pink and grey
        for c in ((.80, .62, .36), (.88, .70, .46), (1, .78, .42), (.44, .14, .10), (0, .06, .04)):
            n, g = run([c] * 2); f = np.array(g["materials"][1]["pbrMetallicRoughness"]["baseColorFactor"][:3])
            self.assertLess(np.abs(vertex_shade._seen(f) - vertex_shade._seen(np.array(c))).max(), .05, (c, f))

    def test_near_paints_share_a_copy(self):
        n, g = run([(.80, .62, .36), (.80, .60, .36), (.78, .62, .38)]); self.assertEqual((n, len(g["meshes"][0]["primitives"])), (1, 1))

    def test_small_items_keep_their_paint(self):
        # a wall lamp: .6 m tall, painted 3 %, a sliver of it white
        n, g = run([(.03, .03, .03)] * 4 + [(1, 1, 1)], size=.15); self.assertEqual(n, 1)
        self.assertEqual({g["materials"][p["material"]]["pbrMetallicRoughness"]["baseColorFactor"][0] for p in g["meshes"][0]["primitives"]}, {.05})

    def test_blended_and_ground_stay(self):
        self.assertEqual(run([(.4, .4, .4)], mode="BLEND")[0], 0); self.assertEqual(run([(.4, .4, .4)], flat=True)[0], 0)


class TintedGlass(unittest.TestCase):
    """EFHK (owner 2026-12-31): the glass tint is painted on the vertices of one white 15 % material"""
    def run_(self, colours, a, textured=False):
        g, b = model(colours, mode="BLEND"); m = g["materials"][0]
        m["extensions"] = {"ASOBO_material_kitty_glass": {}}; m["pbrMetallicRoughness"] = {"baseColorFactor": [1, 1, 1, .15]}
        if textured: m["pbrMetallicRoughness"]["baseColorTexture"] = {"index": 0}
        c = np.repeat(np.array([[*x, y] for x, y in zip(colours, a)], "<f2"), 4, 0)
        g["accessors"][2] = dict(lod_sheet._add(g, b, c, "VEC4"), componentType=5123)
        n = vertex_shade.split(g, b, {0: np.eye(4)}, mc.read_accessor)
        return n, [g["materials"][p["material"]]["pbrMetallicRoughness"]["baseColorFactor"] for p in g["meshes"][0]["primitives"]]

    def test_dark_green_glass_hides_and_keeps_its_hue(self):
        n, (f,) = self.run_([(.08, .2, .2)] * 2, [1, 1]); self.assertEqual(n, 1); self.assertAlmostEqual(f[3], .8, 1)
        s = vertex_shade._seen(np.array(f[:3])) * 255; self.assertAlmostEqual(s[1], 120, delta=8); self.assertLess(s[0], s[1] - 30); self.assertLess(s[2], s[1])

    def test_clear_panes_stay_as_they_are(self):
        for c, a in (((.2, .47, .47), .01), ((1, 1, 1), 1)): self.assertEqual(self.run_([c] * 2, [a, a]), (0, [[1, 1, 1, .15]]))

    def test_both_in_one_material(self):
        n, f = self.run_([(.08, .2, .2), (.2, .47, .47)], [1, .01]); self.assertEqual(n, 1); self.assertEqual(sorted(round(x[3], 2) for x in f), [.15, .8])

    def test_black_glass_is_grey_and_a_texture_speaks_for_itself(self):
        _, (f,) = self.run_([(0, 0, 0)] * 2, [1, 1]); self.assertEqual(len(set(np.round(f[:3], 4))), 1); self.assertAlmostEqual(f[3], .95)
        self.assertEqual(self.run_([(0, 0, 0)] * 2, [1, 1], True)[0], 0)

if __name__ == "__main__":
    unittest.main()
