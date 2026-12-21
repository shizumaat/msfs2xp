"""building_split: a model spread over far-apart buildings becomes one object per building, nothing moves."""
import tempfile
import unittest
from pathlib import Path

import numpy as np

import building_split
from mesh_convert import mesh_ir


def _box(cx, cz, s=10.0, h=8.0):
    p, idx = [], []
    for y in (0.0, h):
        for dx, dz in ((-s, -s), (s, -s), (s, s), (-s, s)):
            p.append((cx + dx, y, cz + dz))
    for a, b, c in ((0, 1, 2), (0, 2, 3), (4, 5, 6), (4, 6, 7), (0, 1, 5), (0, 5, 4)):
        idx += [a, b, c]
    return np.array(p, float), np.array(idx, np.int64)


def _write(d, name, parts, draped=False, lights=()):
    pos, idx = [], []
    for p, i in parts:
        idx.append(i + sum(len(x) for x in pos)); pos.append(p)
    pos = np.concatenate(pos) if pos else np.zeros((0, 3))
    ir = mesh_ir.MeshIR(name=name, positions=pos, normals=np.tile([0, 1, 0], (len(pos), 1)).astype(float),
                        uvs=np.zeros((len(pos), 2)), indices=np.concatenate(idx) if idx else np.zeros(0, np.int64),
                        texture="t.png", draped=draped, lights=list(lights))
    path = Path(d) / f"{name}.obj"
    mesh_ir.write_obj8(ir, path)
    mesh_ir.save(ir, mesh_ir.sidecar_path_for(path))


class TestBuildingSplit(unittest.TestCase):
    def test_far_apart_buildings_become_objects_that_stay_put(self):
        with tempfile.TemporaryDirectory() as d:
            _write(d, "m_walls", [_box(-200, 0), _box(200, 0)])
            _write(d, "m_roof", [_box(-200, 0, h=9), _box(200, 0, h=9)])
            _write(d, "m_ground", [_box(0, 0, s=300, h=0)], draped=True)
            light = mesh_ir.LightEntry(pos=(200.0, 5.0, 3.0), dir=(0, -1, 0), color=(1, 1, 1),
                                       cone_angle=360, size=1, dataref="full_custom_halo_night")
            _write(d, "m_lights", [], lights=[light])
            stems_map = {"m": ["m_walls", "m_roof", "m_ground", "m_lights"]}
            offsets = {"m": (5.0, 0.0, -7.0)}
            pl = [{"guid": "g", "lat": 60.0, "lon": -135.0, "hdg": 30.0, "_scaled_stem": "m"}]
            n = building_split.split_placements(d, stems_map, offsets, pl, lambda p: p.get("_scaled_stem"),
                                                log=lambda *a: None, cut=True)
            self.assertEqual(n, 1)
            keys = [p["_scaled_stem"] for p in pl]
            self.assertEqual(sorted(keys), ["m_b01", "m_b02", "m_brest"])
            self.assertEqual(stems_map["m_brest"], ["m_ground"])
            for k in ("m_b01", "m_b02"):
                ox, oy, oz = offsets[k]
                for s in stems_map[k]:
                    ir = mesh_ir.load(mesh_ir.sidecar_path_for(Path(d) / f"{s}.obj"))
                    if len(ir.positions):
                        # recentred on its own footprint, and back in place once the offset is added
                        self.assertLess(np.abs(ir.positions[:, 0]).max(), 11)
                        self.assertTrue(np.allclose(sorted({round(abs(ox - 5.0 + x)) for x in ir.positions[:, 0]}),
                                                    [190, 210]))
                    for l in ir.lights:
                        self.assertAlmostEqual(l.pos[0] + ox - 5.0, 200.0)
                        self.assertAlmostEqual(l.pos[2] + oz + 7.0, 3.0)

    def test_models_placed_together_split_together(self):
        """A terminal shell and its interiors (same anchor, own recentring offsets) become one object per building."""
        with tempfile.TemporaryDirectory() as d:
            _write(d, "sh_walls", [_box(-200, 0), _box(200, 0)])
            # interiors: same world spots, but in a frame recentred 50 m east of the shell's
            _write(d, "in_props", [_box(-250, 0, s=5), _box(150, 0, s=5)])
            _write(d, "in_floor", [_box(-50, 0, s=400, h=0)], draped=True)
            stems_map = {"sh": ["sh_walls"], "in": ["in_props", "in_floor"]}
            offsets = {"sh": (0.0, 0.0, 0.0), "in": (50.0, 0.0, 0.0)}
            pl = [{"lat": 60.0, "lon": -135.0, "hdg": 0.0, "_scaled_stem": "sh"},
                  {"lat": 60.0, "lon": -135.0, "hdg": 0.0, "_scaled_stem": "in"}]
            building_split.split_placements(d, stems_map, offsets, pl, lambda p: p["_scaled_stem"],
                                            log=lambda *a: None, cut=True)
            keys = sorted(p["_scaled_stem"] for p in pl)
            self.assertEqual(keys, ["sh_b01", "sh_b02", "sh_brest1"])
            self.assertEqual(sorted(stems_map["sh_b01"]), ["in_props_b01", "sh_walls_b01"])
            self.assertEqual(stems_map["sh_brest1"], ["in_floor"])
            self.assertEqual(offsets["sh_brest1"], (50.0, 0.0, 0.0))
            ir = mesh_ir.load(mesh_ir.sidecar_path_for(Path(d) / "in_props_b01.obj"))
            self.assertLess(np.abs(ir.positions[:, 0]).max(), 6)   # sits in the middle of the shell's building

    def test_small_model_stays_whole(self):
        with tempfile.TemporaryDirectory() as d:
            _write(d, "s_walls", [_box(-50, 0), _box(50, 0)])
            pl = [{"_scaled_stem": "s"}]
            self.assertEqual(building_split.split_placements(d, {"s": ["s_walls"]}, {}, pl,
                                                             lambda p: p["_scaled_stem"], log=lambda *a: None, cut=True), 0)
            self.assertEqual(pl, [{"_scaled_stem": "s"}])

    def test_nothing_is_cut_unless_asked(self):
        with tempfile.TemporaryDirectory() as d:
            _write(d, "m_walls", [_box(-200, 0), _box(200, 0)])
            pl, stems = [{"lat": 60.0, "lon": -135.0, "hdg": 0.0, "_scaled_stem": "m"}], {"m": ["m_walls"]}
            self.assertEqual(building_split.split_placements(d, stems, {}, pl, lambda p: p["_scaled_stem"], log=lambda *a: None), 0)
            self.assertEqual([p["_scaled_stem"] for p in pl], ["m"])
            self.assertEqual(stems, {"m": ["m_walls"]})


if __name__ == "__main__":
    unittest.main()
