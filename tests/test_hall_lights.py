"""
Lights inside a terminal (Flightbeam KPDX): an omni light hanging in a hall shines every way, so it lights the ceiling; lamps
drawn in an interior model get no apron flood; a ceiling fixture's light reaches the floor.
"""
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent / "fixtures"))
from gltf_builder import GltfBuilder  # noqa: E402

import mesh_convert
import xp_rules as R


def _lights(roof, lamp_y=14.0, half=40.0, cone=360, fixture=False):
    with tempfile.TemporaryDirectory() as td:
        b = GltfBuilder()
        mat = b.add_material("Wood", base_color_texture_index=b.add_texture(b.add_image_data_uri((128, 128, 128, 255))))
        V, I = [], []                                        # a roof and a wall, in one mesh: a flat sheet would be put on the ground
        for q in ([(-40, roof, -40), (half, roof, -40), (half, roof, 40), (-40, roof, 40)],
                  [(-40, 0, -40), (-40, 0, 40), (-40, roof, 40), (-40, roof, -40)]):
            k = len(V); V += q; I += [k, k + 1, k + 2, k, k + 2, k + 3]
        if fixture:                                          # the lamp's own housing, right over it
            k = len(V); V += [(-1, lamp_y + 1, -1), (1, lamp_y + 1, -1), (1, lamp_y + 1, 1), (-1, lamp_y + 1, 1)]
            I += [k, k + 1, k + 2, k, k + 2, k + 3]
        m = b.add_mesh(V, I, normals=[(0, -1, 0)] * 4 + [(1, 0, 0)] * (len(V) - 4), uvs=[(0, 0)] * len(V), material_index=mat)
        b.add_node(mesh_index=m, name="Hall")
        b.add_node(name="Lamp", translation=(0.0, lamp_y, 0.0), rotation=(0.7071068, 0, 0, 0.7071068),
                   extensions={"ASOBO_street_light": {"color": [1, 1, 1], "cone_angle": cone, "intensity": 3000,
                                                      "day_night_cycle": True}})
        p = Path(td) / "Hall.glb"; p.write_bytes(b.build()); od = Path(td) / "o"; od.mkdir()
        out = mesh_convert.convert(p, od, od, od, "0.0", "0.0", "0.0", flood_ref=50000.0)
        t = next(q for q in out if q.stem.endswith("_lights")).read_text()
        return [l.split() for l in t.splitlines() if l.startswith("LIGHT_")]


class TestHallLights(unittest.TestCase):
    def test_hanging_in_a_hall_it_shines_every_way_without_a_glow(self):
        L = _lights(roof=22.0)                               # [2]: x from the piece's own origin, which the housing moves
        self.assertEqual([l[:2] + l[3:] for l in _lights(roof=22.0, fixture=True)], [l[:2] + l[3:] for l in L])
        self.assertEqual([l[1] for l in L], ["spot_params_sp_pm"])
        self.assertEqual([float(x) for x in L[0][10:14]], [0, 0, 0, 1]); self.assertEqual(L[0][9], "4700cd")

    def test_right_under_a_ceiling_under_an_eave_or_with_a_cone_it_shines_down(self):
        for k in (dict(roof=14.5), dict(roof=22.0, half=2.0), dict(roof=22.0, cone=120)):
            L = _lights(**k)
            self.assertEqual([l[1] for l in L], ["spot_params_sp_pm", "spot_params_bb_pm"], k)
            self.assertLess(float(L[0][11]), -0.8, k)

    def test_later_passes_leave_it_alone(self):
        l = "LIGHT_PARAM spot_params_sp_pm 0 14 0 1 1 1 1 90000cd 0.00000 0.00000 0.00000 1.0000"
        self.assertFalse(R._seated(l)); self.assertTrue(R._seated(l.replace("0.00000 0.00000 0.00000 1.0000", "0 -1 0 0.26")))


LAMP = """I
800
OBJ

TEXTURE x.png
TEXTURE_LIT ../textures/lm.png
POINT_COUNTS 3 0 0 3
VT 0 10 0 0.5 -0.7 0.5 0.5 0.5
VT 0.5 10 0 0.5 -0.7 0.5 0.5 0.5
VT 0 10.2 0.5 0.5 -0.7 0.5 0.5 0.5
IDX 0
IDX 1
IDX 2
TRIS 0 3
"""


class TestIndoorLamps(unittest.TestCase):
    def test_a_lamp_in_an_interior_model_is_no_apron_flood(self):
        d = Path(tempfile.mkdtemp()); o = d / "objects"; t = d / "textures"; o.mkdir(); t.mkdir()
        Image.fromarray(np.full((8, 8, 3), 255, np.uint8)).save(t / "lm.png")
        for n in ("a_terminal_int_c_00_security", "a_mast_00_lamp", "a_printer_00_lamp"):
            (o / f"{n}.obj").write_text(LAMP)
        self.assertEqual(R._lens_floods(o, t, {"lm.png"}), 2)
        self.assertNotIn("LIGHT_", (o / "a_terminal_int_c_00_security.obj").read_text())
        self.assertEqual(R._lens_scan(o / "a_terminal_int_c_00_security.obj", None)[2][0], [])

    def test_a_lamp_under_the_buildings_own_roof_is_no_apron_flood_either(self):
        roof = LAMP.replace("TEXTURE_LIT ../textures/lm.png\n", "").replace("VT 0 10 0 ", "VT -30 16 -30 ") \
            .replace("VT 0.5 10 0 ", "VT 90 16 -30 ").replace("VT 0 10.2 0.5 ", "VT -30 16 90 ")
        for size, n in (("", 0), ("small", 1)):                # a roof over all of it, or only over the lamp itself
            d = Path(tempfile.mkdtemp()); o = d / "objects"; t = d / "textures"; o.mkdir(); t.mkdir()
            Image.fromarray(np.full((8, 8, 3), 255, np.uint8)).save(t / "lm.png")
            (o / f"main_{'0' * 32}_poles.obj").write_text(LAMP)
            (o / f"main_{'0' * 32}_roof.obj").write_text(roof if not size else roof.replace(" 90 ", " 1 ").replace("-30", "-1"))
            self.assertEqual(R._lens_floods(o, t, {"lm.png"}), n, size)

    def test_indoor_signs_stay_lit_and_glowing_rooms_are_dimmed(self):
        d = Path(tempfile.mkdtemp()); o = d / "objects"; t = d / "textures"; o.mkdir(); t.mkdir()
        (d / "msfs2xp_placements.csv").write_text("lat,lon,heading,final_parts\n")
        a = np.zeros((64, 64, 3), np.uint8); a[:8] = 255
        Image.fromarray(a).save(t / "signs.png"); Image.fromarray(a).save(t / "front.png"); Image.fromarray(np.full((64, 64, 3), 90, np.uint8)).save(t / "room.png")
        h = "0" * 32
        for n, f in ((f"hall_int_{h}_signs", "signs.png"), (f"hall_int_{h}_room", "room.png"), (f"hall_{h}_front", "front.png"), (f"hall_{h}_ceiling_lights", "signs.png"),
                     (f"hall_{h}_lit_signs", "x.dds"), (f"hall_{h}_wall", "x.dds")):
            (o / f"{n}.obj").write_text(LAMP.replace("lm.png", f).replace(" 10 ", " 2 ").replace(" 10.2 ", " 2.2 "))
        R.apply(d, log=lambda *a: None)
        lit = {p.stem.split(h + "_")[1]: next((l.split("/")[-1] for l in p.read_text().splitlines() if l.startswith("TEXTURE_LIT")), None)
               for p in o.glob("*.obj")}
        self.assertEqual(lit, {"signs": "signs.png", "room": "room_xpsoft.png", "front": "front_xpsoft.png", "ceiling_lights": "signs.png", "lit_signs": "x.dds", "wall": None})

    def test_a_ceiling_fixture_reaches_the_floor(self):
        self.assertGreaterEqual(R.FIXTURE_REACH_M, 10)        # a second constant of that name had cut it to 0.6 m


if __name__ == "__main__":
    unittest.main()
