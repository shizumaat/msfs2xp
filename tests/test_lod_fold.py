"""Lighter versions become further ranges of the object they take over from."""
import csv
import subprocess
import tempfile
import unittest
from pathlib import Path

import distance_models as D
import gateway_fences
import lod_fold as F
import repeat_draw

A, B, C = (c * 32 for c in "abc")
MAT = "ATTR_no_blend 0.5\nATTR_shiny_rat 0.50\n"


def obj(tex="a.png", x=0, lod=(0, 50), mat=MAT, extra="", tris=2):
    vt = "".join(f"VT {x + k} {k % 2} {k} 0 1 0 0 0\n" for k in range(3 * tris))
    t = f"I\n800\nOBJ\n\nTEXTURE ../textures/{tex}\nPOINT_COUNTS {3 * tris} 0 0 {3 * tris}\n\n{vt}" + "".join(f"IDX {k}\n" for k in range(3 * tris)) + f"{mat}TRIS 0 {3 * tris}\n{extra}"
    return D._obj_range(t, *lod)


def ranges(t):
    """[(near, far, [(first vertex's x, triangles)])] as X-Plane would draw them"""
    o = F.Obj(t); return [(a, b, [(float(o.vt[int(o.idx[int(l.split()[1])])].split()[1]), int(l.split()[2]) // 3) for l in L if l.startswith("TRIS")]) for a, b, L in o.ranges]


class Fold(unittest.TestCase):
    def setUp(self):
        self.d = Path(tempfile.mkdtemp()); (self.d / "objects").mkdir(); (self.d / "textures").mkdir()
        for n, b in (("a.png", b"1"), ("same.png", b"1"), ("other.png", b"2")):
            (self.d / "textures" / n).write_bytes(b)

    def fold(self, objs, places=None):
        for n, t in objs.items():
            (self.d / f"objects/{n}.obj").write_text(t)
        return F.fold_files(self.d / "objects", {n: (places or {}).get(n, ("here",)) for n in objs})

    def test_levels_become_ranges(self):
        n, f1, f2 = f"Cart_{A}_m", f"Cart_FAR_1_{B}_m", f"Cart_FAR_2_{C}_m"
        got = self.fold({n: obj(), f1: obj("same.png", 100, (50, 200)), f2: obj(x=200, lod=(200, 900), tris=1)}); self.assertEqual(got, {f1: n, f2: n})
        t = (self.d / f"objects/{n}.obj").read_text()
        self.assertEqual(ranges(t), [(0, 50, [(0, 2)]), (50, 200, [(100, 2)]), (200, 900, [(200, 1)])])            # nothing drawn for nothing
        o = F.Obj(t); self.assertIn(f"POINT_COUNTS {len(o.vt)} 0 0 {len(o.idx)}\n", t); self.assertLess(max(map(int, o.idx)), len(o.vt))
        out = repeat_draw.rewrite(t.splitlines()); self.assertIn("GLOBAL_no_blend 0.5", out); self.assertIn("GLOBAL_specular 0.50", out)
        self.assertFalse([l for l in out if l.startswith(("ATTR_no_blend", "ATTR_shiny"))]); self.assertEqual(ranges("\n".join(out)), ranges(t))

    def test_glass_of_day_and_night(self):
        """EFHK's vehicles: the panes of a lighter version have an ANIM_hide for day and one for night, in the range drawn for nothing too"""
        n, f = f"Cart_{A}_g", f"Cart_FAR_1_{B}_g"; hide = lambda a, t: f"ANIM_begin\nANIM_hide {a} sim/graphics/scenery/sun_pitch_degrees\nTRIS {t}\nANIM_end\n"
        two = lambda x, t: obj(x=x, lod=(0, 50)).split("ATTR_LOD")[0] + t
        near = two(0, "ATTR_LOD 0 50\nATTR_blend\n" + hide("-90 -2", "0 3") + hide("-2 90", "3 3"))
        far = two(100, "ATTR_LOD 0 50\n" + hide("-90 -2", "0 3") + hide("-2 90", "3 3") + "ATTR_LOD 50 200\nATTR_blend\n" + hide("-90 -2", "0 3") + hide("-2 90", "3 3"))
        self.assertEqual(self.fold({n: near, f: far}), {f: n}); t = (self.d / f"objects/{n}.obj").read_text()
        self.assertEqual(ranges(t), [(0, 50, [(0, 1), (3, 1)]), (50, 200, [(100, 1), (103, 1)])]); self.assertEqual(t.count("ANIM_hide"), 4)

    def test_what_stays_apart(self):
        n, f = f"Cart_{A}_m", f"Cart_FAR_1_{B}_m"
        self.assertEqual(self.fold({n: obj(), f: obj("other.png", lod=(50, 200))}), {})                                   # another picture
        self.assertEqual(self.fold({n: obj(), f: obj(lod=(50, 200))}, {f: ("there",)}), {})                               # another place
        self.assertEqual(self.fold({n: obj(), f: obj(lod=(50, 200), extra="LIGHT_PARAM x 0 0 0\n")}), {})
        self.assertEqual(self.fold({n: obj(mat="ATTR_draped\n"), f: obj(lod=(50, 200))}), {})
        self.assertEqual(self.fold({n: obj(lod=(0, 90)), f: obj(lod=(50, 200))}), {})                                     # would overlap

    def test_another_material_and_a_gap(self):
        n, f = f"Cart_{A}_m", f"Cart_FAR_2_{B}_m"
        self.fold({n: obj(mat="ATTR_no_cull\nATTR_no_shadow\n"), f: obj(x=100, lod=(200, 900))}); t = (self.d / f"objects/{n}.obj").read_text()
        self.assertEqual([r[:2] for r in ranges(t)], [(0, 50), (50, 200), (200, 900)]); self.assertEqual([c for _, c in ranges(t)[1][2]], [1])
        last = t.split("ATTR_LOD 200 900\n")[1]
        for l in ("ATTR_cull", "ATTR_shadow", "ATTR_no_blend 0.5"):
            self.assertIn(l + "\n", last)
        self.assertIsNone(repeat_draw.rewrite(t.splitlines()))

    def test_floods_in_every_range(self):
        n, f = f"Hall_{A}_m", f"Hall_FAR_1_{B}_m"; lamp = "LIGHT_PARAM spot_params_sp_pm 1 2 3"
        self.fold({n: obj(extra=lamp + "\n"), f: obj(lod=(50, 900))}); self.assertEqual(D.keep_floods(self.d / "objects"), 1)
        self.assertEqual([L.count(lamp) for *_, L in F.Obj((self.d / f"objects/{n}.obj").read_text()).ranges], [1, 1]); self.assertEqual(D.keep_floods(self.d / "objects"), 0)

    def test_terrain_numbers(self):
        doc = {"objects": {"t": {"fixed": {"0": [[0, 1], [3, 4]]}, "stated_over_ground": {"1": 2.0, "4": 3.0}}}, "model_outlines": [{"tile": "t", "rows": [1, 3], "row": 1}, {"tile": "t", "rows": [1], "row": 1}]}
        names, tiles = {"t": ["n", "f", "x", "n", "n"]}, {"t": [0, 1, 2, 3, 4]}; F.leave_out(doc, names, tiles, {"f"})
        self.assertEqual((names, tiles), ({"t": ["n", "x", "n", "n"]}, {"t": [0, 2, 3, 4]}))
        self.assertEqual(doc, {"objects": {"t": {"fixed": {"0": [[0, 0], [2, 3]]}, "stated_over_ground": {"3": 3.0}}}, "model_outlines": [{"tile": "t", "rows": [2], "row": 2}]})

    @unittest.skipIf(gateway_fences.dsftool() is None, "needs DSFTool")
    def test_pack(self):
        import dsf_compiler
        n, f, x = f"Cart_{A}_m", f"Cart_FAR_1_{B}_m", "Box"
        for s, t in ((n, obj()), (f, obj(x=100, lod=(50, 900))), (x, obj())):
            (self.d / f"objects/{s}.obj").write_text(t)
        dsf = self.d / "Earth nav data/+60+020/+60+024.dsf"; dsf.parent.mkdir(parents=True)
        at = lambda s, k: dict(name=s, lat=60.3 + k / 1000, lon=24.9, hdg=90.0, agl=0.0)
        dsf_compiler.build_dsf(60, 24, [at(s, k) for k in range(3) for s in (n, f)] + [at(x, 5)], dsf)
        with open(self.d / "msfs2xp_placements.csv", "w", newline="") as h:
            w = csv.writer(h); w.writerow(["model", "final_parts"]); w.writerows([["Cart", f"{n}@+0.00 {f}@+0.00"]] * 3)
        self.assertEqual(F.apply(self.d, log=lambda *a: None), 1); self.assertFalse((self.d / f"objects/{f}.obj").exists())
        subprocess.run([gateway_fences.dsftool(), "--dsf2text", str(dsf), str(self.d / "t.txt")], capture_output=True)
        defs, rows = F._tile((self.d / "t.txt").read_text().splitlines()); self.assertEqual((sorted(defs), len(rows)), (sorted([f"objects/{n}.obj", f"objects/{x}.obj"]), 4))
        self.assertEqual({defs[d] for _, d, _ in rows}, set(defs)); self.assertEqual(repeat_draw.placed(self.d), {f"{n}.obj": 3})


if __name__ == "__main__":
    unittest.main()
