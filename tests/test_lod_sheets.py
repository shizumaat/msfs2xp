"""Helper sheets under models, headings of named placements, shadows kept on solid things."""
import importlib
import tempfile
import unittest
from pathlib import Path

import numpy as np

import bgl_extractor as B
import xp_rules
from mesh_convert import lod_sheet

mc = importlib.import_module("mesh_convert.convert")


def gltf(V, T):
    V, T = np.asarray(V, "<f4"), np.asarray(T, "<u4").reshape(-1, 1)
    g = {"buffers": [], "bufferViews": [], "accessors": [], "nodes": [{"mesh": 0}]}; b = []
    g["accessors"].append(lod_sheet._add(g, b, V, "VEC3")); g["accessors"].append(lod_sheet._add(g, b, T, "SCALAR"))
    g["meshes"] = [{"primitives": [{"attributes": {"POSITION": 0}, "indices": 1}]}]
    return g, b


MAST = [(-.2, 0, 0), (.2, 0, 0), (.2, 30, 0), (-.2, 30, .3)]
QUAD = [0, 1, 2, 0, 2, 3]


def sheet(r, y):
    return [(-r, y, -r), (r, y, -r), (r, y, r), (-r, y, r)]


class Sheets(unittest.TestCase):
    def run_one(self, r, y):
        g, b = gltf(MAST + sheet(r, y), QUAD + [4, 5, 6, 4, 6, 7])
        n = lod_sheet.strip(g, b, {0: np.eye(4)}, mc.read_accessor); p = g["meshes"][0]["primitives"][0]
        return n, mc.read_accessor(g, b, 0), p.get("extras", {}).get("ASOBO_primitive", {}).get("PrimitiveCount")

    def test_sheet_goes_with_its_corners(self):
        n, V, tris = self.run_one(15, -10)
        self.assertEqual((n, tris), (1, 2)); self.assertGreaterEqual(V[:, 1].min(), 0); self.assertLess(np.ptp(V[:, 0]), 1)

    def test_ground_level_stays(self):
        self.assertEqual(self.run_one(15, -1)[0], 0)

    def test_smaller_than_the_model_stays(self):              # a pit under a building
        g, b = gltf([(-40, 0, -40), (40, 0, -40), (40, 9, 40), (-40, 9, 40)] + sheet(5, -6), QUAD + [4, 5, 6, 4, 6, 7])
        self.assertEqual(lod_sheet.strip(g, b, {0: np.eye(4)}, mc.read_accessor), 0)


class NamedPlacements(unittest.TestCase):
    """LIRF's fourth jetway type: a SimObject record (0x1D) at 41.7979, 12.2516, heading 0xCFDE"""
    REC = bytes.fromhex("1d004a004530a2193dbb9108" "00000000" "0100" "0000" "ffff" "decf" + "00" * 20 + "0000803f" "1100" "00000000"
                        + b"MK_LIRF_Jetway_04".hex() + "000000")

    def test_heading(self):
        self.assertEqual(len(self.REC), 0x4A); self.assertIn(0x1D, B.SIMOBJECT_RECORD_TYPES)
        self.assertAlmostEqual(B._decode_libobj_anchor(self.REC)[2], 292.31, 2)
        self.assertTrue(B.looks_like_title_record([self.REC]))


class EmptyBridgePart(unittest.TestCase):
    def test_no_triangles_left(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "T1_Bridge_glass.obj"
            p.write_text("I\n800\nOBJ\nPOINT_COUNTS 1 0 0 0\nVT 0 0 0 0 1 0 0 0\nTRIS 0 0\n")
            self.assertEqual(xp_rules._hard_decks(p), 0)

    def test_lamp_atlas_is_no_facade(self):
        for n in ("mk_lirf_vt_lamps_01_emis_ef4000p00_4000p00_4000p00.png", "apron_lamp_lit.png"):
            self.assertTrue(xp_rules.LAMP_RE.search(n), n)
        self.assertFalse(xp_rules.LAMP_RE.search("clamps_lit.png"))


class RedBeacon(unittest.TestCase):
    def test_white_floods_do_not_merge_into_it(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "m_lights.obj"; l = "LIGHT_PARAM spot_params_sp_pm {} 30 0 {} 1 {}cd 0 -1 0 0.26"
            p.write_text("\n".join([l.format(0, "1 0 0", 10000), l.format(1, "1 .9 .7", 100000), l.format(-1, "1 .9 .7", 100000)]))
            self.assertEqual(xp_rules._merge_floods(Path(d)), 1)
            T = p.read_text(); self.assertIn("1 0 0 1 10000cd", T); self.assertIn("200000cd" if xp_rules.FLOOD_MERGE_MAX_CD >= 200000 else f"{xp_rules.FLOOD_MERGE_MAX_CD}cd", T)


class Shadows(unittest.TestCase):
    def test_solid_outside_keeps_its_shadow(self):
        m = lambda **k: dict({"extensions": {"ASOBO_material_shadow_options": {"noCastShadow": True}}}, **k)
        self.assertFalse(mc.casts_no_shadow(m(name="GSE_Pushback"), "Tug"))
        self.assertFalse(mc.casts_no_shadow(m(name="paint"), "Printer"))
        self.assertTrue(mc.casts_no_shadow(m(name="dirt", alphaMode="BLEND"), "Tug"))
        self.assertTrue(mc.casts_no_shadow(m(name="floor"), "Terminal_Interior"))
        self.assertTrue(mc.casts_no_shadow(m(name="floor"), "kpdx_terminal_int_c"))
        self.assertFalse(mc.casts_no_shadow({"name": "dirt", "alphaMode": "BLEND"}))


class LightFiles(unittest.TestCase):
    def test_terrain_fitted_lights_are_lights(self):
        for s in ("m_lights", "m_lights_tfit_1e573dd18f", "m_lights_s500_tfitlink_ab12"):
            self.assertTrue(xp_rules._is_lights("/nowhere", s), s)
        self.assertFalse(xp_rules._is_lights("/nowhere", "m_lights_red"))


if __name__ == "__main__":
    unittest.main()
