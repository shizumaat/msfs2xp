"""The packages' lighter levels become distance models."""
import tempfile
import unittest
from pathlib import Path

import numpy as np

import distance_models as D
from mesh_convert import mesh_ir

OBJ = "I\n800\nOBJ\n\nTEXTURE a.png\nPOINT_COUNTS 3 0 0 3\n\nVT 1 2 3 0 1 0 0 0\nVT 2 2 3 0 1 0 0 0\nVT 2 9 3 0 1 0 0 0\nIDX 0\nIDX 1\nIDX 2\n\n{}TRIS 0 3\n"
S = lambda tris, r=5.0, textured=("a",), bare=(), moves=False: (tris, r, set(textured), set(bare), moves)
A, B = "0" * 32, "1" * 32


class Plan(unittest.TestCase):
    def test_every_level_worth_drawing(self):
        self.assertEqual(D.plan([S(20000), S(8000), S(1000)], [40.0, 20.0, 5.0]), [(1, 50), (2, round(D.FARTHER * 10 * 137 / 20))])
        # EFHK's tractor: every one much lighter than the one before; level_look sees where they may take over
        self.assertEqual([k for k, _ in D.plan([S(27180, r=3.0), S(14349, r=3.0), S(6576, r=3.0), S(420, r=3.0)], [40.0, 20.0, 2.0, 1.0])], [1, 2, 3])
        self.assertEqual([k for k, _ in D.plan([S(12086, r=1.0), S(4752, r=1.0), S(1167, r=1.0), S(282, r=1.0)], [50.0, 25.0, 10.0, 3.0])], [1, 2, 3])
        got = D.plan([S(232363, r=513.0), S(108569, r=513.0), S(22332, r=513.0)], [60.0, 20.0, 10.0]); self.assertEqual(got[0], (1, round(D.FARTHER * 2 * 513 * 137 / 60)))    # a terminal

    def test_not_worth_it_or_not_safe(self):
        for st in ([S(500), S(50)], [S(20000), S(15000)], [S(20000), S(8000, textured=(), bare=("a",))],      # the last: an untextured stand-in
                   [S(20000), S(12)], [S(20000, moves=True), S(900)], [S(20000, r=3500), S(900)]):
            self.assertEqual(D.plan(st, [20.0, 5.0]), [])

    def test_size_lists(self):
        self.assertEqual(D.sizes([200, 200, 70, 70, 30, 30], 3), [200, 70, 30]); self.assertEqual(D.sizes([27, 14, 8], 4), [27, 14, 8])
        self.assertEqual(D.sizes([0.0, 0.0], 2), list(D.USUAL_SIZES))

    def test_nul_padded_json(self):
        import struct
        j = b'{"asset":{}}\x00h@\x00'; self.assertEqual(D.head(b"glTF" + struct.pack("<II", 2, 0) + struct.pack("<I4s", len(j), b"JSON") + j), {"asset": {}})


class Attach(unittest.TestCase):
    def build(self, near, far_ok=9, levels=((2, 120),), look=None):
        d = Path(tempfile.mkdtemp()); o, m = d / "objects", d / "models"; o.mkdir(); m.mkdir(); stem = f"Cart_{A}"
        for part, body in near.items():
            (o / f"{stem}_{part}.obj").write_text(body)
        for k, far in levels:
            (m / f"{stem}.L{k}D{far}.far").write_bytes(b"x")
        stems = {stem: [f"{stem}_{q}" for q in near]}; offs = {stem.lower(): (1.0, 0.0, 0.0)}; pl = [{"guid": A, "lat": 1}, {"guid": B, "lat": 2}]

        def convert(paths):
            for g in paths:
                if not far_ok or f"_FAR_{far_ok}_" in g.stem:
                    yield None; continue
                q = o / f"{g.stem}_m.obj"; q.write_text(OBJ.format("ATTR_LOD 0 2000\n")); (o / f"{g.stem}.originoffset.json").write_text('{"x": 1.5, "y": 0, "z": 2}')
                mesh_ir.save(mesh_ir.MeshIR(name=q.stem, positions=np.zeros((3, 3)), indices=np.arange(3)), mesh_ir.sidecar_path_for(q)); yield [q]
        n = D.attach(m, o, stems, offs, pl, lambda p: p.get("_scaled_stem") or (stem if p["guid"] == A else None), convert, log=lambda *a: None, look=look)
        return n, o, stems, offs, pl, stem

    def test_near_and_far(self):
        n, o, stems, offs, pl, stem = self.build({"m": OBJ.format("ATTR_LOD 0 2000\n").replace("2 9 3", "2 3 3"), "lights": "I\n800\nOBJ\nPOINT_COUNTS 0 0 0 0\nLIGHT_PARAM x 0 0 0\n"})
        self.assertEqual((n, len(pl)), (1, 3)); far = pl[2]["_scaled_stem"]; self.assertEqual(pl[2]["lat"], 1); self.assertTrue(D.is_far(far))
        self.assertIn("IDX 2\nATTR_LOD 0 120\n", (o / f"{stem}_m.obj").read_text()); self.assertNotIn("ATTR_LOD", (o / f"{stem}_lights.obj").read_text())
        t = (o / f"{stems[far][0]}.obj").read_text(); self.near_range_draws(t)
        self.assertIn("VT 1.50000 2.00000 5.00000", t); self.assertEqual(offs[far.lower()], offs[stem.lower()])      # on the near one's origin
        ir = mesh_ir.load(mesh_ir.sidecar_path_for(o / f"{stems[far][0]}.obj")); self.assertEqual((ir.lod_near, ir.lod_far), (120, 2000))
        ir.normals, ir.uvs = [[0, 1, 0]] * 3, [[0, 0]] * 3
        mesh_ir.write_obj8(ir, o / "x.obj"); self.near_range_draws((o / "x.obj").read_text())

    def near_range_draws(self, t):
        """X-Plane passes over a range without geometry and drew the far model from 0: EFHK's floors flickered (2027-01-01)"""
        self.assertIn("ATTR_LOD 0 120\nTRIS 3 3\nATTR_LOD 120 2000\n", t); self.assertIn("TRIS 0 3\n", t); self.assertIn("POINT_COUNTS 6 0 0 6\n", t)
        L = t.splitlines(); V = np.array([l.split()[1:4] for l in L if l.startswith("VT ")], float); I = [int(l.split()[1]) for l in L if l.startswith("IDX ")]
        self.assertEqual((len(V), I), (6, [0, 1, 2, 3, 4, 5])); self.assertLess(np.ptp(V[3:], 0).max(), .002)
        self.assertGreater(np.linalg.norm(np.cross(V[4] - V[3], V[5] - V[3])), 0)          # a real triangle, not one that is thrown out

    def ranges(self, o, stem):
        import re
        return [tuple(map(int, x)) for x in re.findall(r"^ATTR_LOD (\d+) (\d+)", (o / f"{stem}.obj").read_text(), re.M)][-1]

    def test_levels_follow_each_other(self):
        n, o, stems, _, pl, stem = self.build({"m": OBJ.format("ATTR_LOD 0 2000\n").replace("2 9 3", "2 3 3")}, levels=((1, 120), (2, 500), (3, 2500)))
        fars = [p["_scaled_stem"] for p in pl[2:]]; self.assertEqual((n, len(fars)), (1, 2))                # the third would start past the end
        self.assertEqual(sorted([self.ranges(o, f"{stem}_m")] + [self.ranges(o, stems[f][0]) for f in fars]), [(0, 120), (120, 500), (500, 2000)])

    def test_a_failed_level_leaves_its_range_to_the_one_before(self):
        n, o, stems, _, pl, stem = self.build({"m": OBJ.format("ATTR_LOD 0 2000\n").replace("2 9 3", "2 3 3")}, far_ok=2, levels=((1, 120), (2, 500)))
        self.assertEqual([self.ranges(o, stems[p["_scaled_stem"]][0]) for p in pl[2:]], [(120, 2000)]); self.assertEqual(self.ranges(o, f"{stem}_m"), (0, 120))

    def test_taking_over_where_it_is_not_seen(self):
        body = {"m": OBJ.format("ATTR_LOD 0 2000\n").replace("2 9 3", "2 3 3")}; jobs = []
        def look(at):
            return lambda j: (jobs.extend(j), [None if at is None else [(x, v[2]) for x, v in zip(at, j[0][2])]])[1]
        n, o, stems, _, pl, stem = self.build(body, levels=((1, 120), (2, 500)), look=look((None, 900.4)))
        self.assertEqual([self.ranges(o, stems[p["_scaled_stem"]][0]) for p in pl[2:]], [(900, 2000)]); self.assertEqual(self.ranges(o, f"{stem}_m"), (0, 900))
        self.assertEqual((jobs[0][1], [v[0] for v in jobs[0][2]], jobs[0][2][0][3]), ({f"{stem}_m": 2000.0}, [120.0, 500.0], [0.5, 0.0, 2.0]))
        for at in (None, (None, None)):                    # it failed, or every change is seen: close up everywhere
            n, o, stems, _, pl, stem = self.build(body, levels=((1, 120), (2, 500)), look=look(at)); self.assertEqual((n, len(pl)), (0, 2)); self.assertEqual(self.ranges(o, f"{stem}_m"), (0, 2000))

    def test_floods_shine_beyond_the_near_model(self):
        n, o, stems, _, pl, stem = self.build({"m": OBJ.format("ATTR_LOD 0 2000\n").replace("2 9 3", "2 3 3")})
        q = o / f"{stem}_m.obj"; q.write_text(q.read_text() + "LIGHT_PARAM spot_params_sp_pm 1 2 3\nLIGHT_PARAM full_custom_halo_night 1 1 1\n")
        self.assertEqual(D.keep_floods(o), 1); t = q.read_text(); self.assertEqual((t.count("spot_params"), t.count("halo_night")), (2, 1))
        self.assertTrue(t.endswith("ATTR_LOD 120 2000\nTRIS 3 3\nLIGHT_PARAM spot_params_sp_pm 1 2 3\n")); self.assertIn("POINT_COUNTS 6 0 0 6\n", t)
        self.assertEqual([l for l in t.splitlines() if l.startswith("IDX")][-1], "IDX 5"); self.assertEqual(D.keep_floods(o), 0)      # once

    def test_failed_far_keeps_the_near(self):
        n, o, stems, _, pl, stem = self.build({"m": OBJ.format("")}, far_ok=2)
        self.assertEqual((n, len(pl)), (0, 2)); self.assertNotIn("ATTR_LOD", (o / f"{stem}_m.obj").read_text())

    def test_moving_model_and_lit_mast_stay_whole(self):
        self.assertEqual(self.build({"m": OBJ.format("ANIM_begin\n")})[0], 0)
        self.assertEqual(self.build({"m": OBJ.format(""), "lights": "POINT_COUNTS 0 0 0 0\nLIGHT_PARAM x 0 0 0\n"})[0], 0)


if __name__ == "__main__":
    unittest.main()
