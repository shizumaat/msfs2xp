"""
FSimStudios CYYC (MSFS 2020 package, ModelConverterX ground) next to Jetbeam KPHX and inibuilds KDFW (2024):
  * jetways in the 2020 airport record (0x00DE inside 0x0056: an embedded 0x0019 SimObject placement, no doubles),
  * ground layers that blend by texture alpha alone (pavement bases, a satellite photo) -> ground_bake.layer_model,
  * omni ceiling lights of intensity 15-25 that must reach the floor.
"""
import math
import struct
import sys
import unittest
from pathlib import Path


import airport_layout
import ground_bake

sys.path.insert(0, str(Path(__file__).resolve().parent / "fixtures"))
from tests.test_light_direction import _light_lines  # noqa: E402

# one CYYC jetway sub-record as stored (gate 0x24, number 10, SimObject FSimStudios_CYYC_Jetway)
CYYC_JETWAY = bytes.fromhex(
    'de006000000024000a00000000004d00000019004d00da5dcc08ed09e9060000000001000000000000000000000000'
    '00000000000000000000000000000000803f170000004653696d53747564696f735f435959435f4a6574776179000000')


class TestJetway2020(unittest.TestCase):
    def test_cyyc_record(self):
        jw = airport_layout._parse_jetway(CYYC_JETWAY, None)
        self.assertIsNotNone(jw)
        lat, lon, hdg, title = jw
        self.assertAlmostEqual(lat, 51.1295, places=3)
        self.assertAlmostEqual(lon, -114.0127, places=3)
        self.assertEqual(title, 'FSimStudios_CYYC_Jetway')

    def test_heading(self):
        rec = bytearray(CYYC_JETWAY)
        struct.pack_into('<H', rec, 18 + 22, int(340.5 * 65536 / 360))
        self.assertAlmostEqual(airport_layout._parse_jetway(bytes(rec), None)[2], 340.5, places=1)

    def test_far_from_airport_is_dropped(self):
        near = airport_layout._Near(33.43, -112.01)
        self.assertIsNone(airport_layout._parse_jetway(CYYC_JETWAY, near))


def _mi(name, mode='BLEND', albedo='', model=''):
    return dict(name=name, mode=mode, cutoff=.5, albedo=albedo, factor=[1, 1, 1, 1], model=model)


class TestMaterialClass(unittest.TestCase):
    def test_cyyc(self):
        c = ground_bake.material_class
        self.assertEqual(c(_mi('Ashphalt Medium', model='AsphaltBase')), 'asphalt')
        self.assertEqual(c(_mi('CONCRETE2', model='Cement_Base')), 'concrete')
        self.assertTrue(ground_bake.is_base_layer(_mi('Asphalt Light', model='AsphaltBase')))
        self.assertEqual(c(_mi('CYYC_SAT_02_albedo.001', albedo='CYYC_SAT_02_ALBEDO.PNG.DDS', model='SAT_DIRT_Layer')), 'photo')
        self.assertEqual(c(_mi('Sat_AO_Layer_BM_Custom_Material.001', model='Sat_AO_Layer')), 'photo')
        self.assertEqual(c(_mi('CONCRETE2 OVERLAY', model='Cement_Overlay2')), 'detail')
        self.assertEqual(c(_mi('SKIDS1', model='DirtandDetails')), 'detail')

    def test_kdfw_opaque_base(self):
        c = ground_bake.material_class
        self.assertEqual(c(_mi('ini_GEN_GP_4x4_Asphalt_01', 'OPAQUE')), 'asphalt')
        self.assertEqual(c(_mi('ini_GEN_GP_8x8_Concrete_01', 'OPAQUE')), 'concrete')
        self.assertEqual(c(_mi('ini_GEN_GP_Grunge_Asphalt_DECAL_01')), 'detail')

    def test_kphx_unchanged(self):
        c = ground_bake.material_class
        for name, want in (('ASPHALT', 'asphalt'), ('ASPHALT DARK', 'asphalt'), ('Concrete Tile', 'concrete'),
                           ('Groundbase MiddleAsphalt', 'ground'), ('Asphalt Overlay', 'detail'),
                           ('Asphalt Cracklines', 'detail'), ('PMDetail2', 'concrete'), ('PMDetail1', 'detail')):
            self.assertEqual(c(_mi(name, model='JBKPHX_GP_LAYER2')), want, name)


class TestRoomLights(unittest.TestCase):
    def _reach(self, intensity):
        ext = {"ASOBO_macro_light": {"color": [1, .85, .59], "cone_angle": 360, "intensity": intensity,
                                     "day_night_cycle": True}}
        return float(_light_lines(ext, (0.0, 0.0, 0.0, 1.0))[0][9])

    def test_high_omni_light_is_an_apron_flood(self):
        # the helper mounts the lamp 8 m up: CYYC's 'TerminalNewLighting' ramp masts (6.5-19 m, mostly outdoors) are
        # floods aimed down, written like X-Plane's stock apron floods (candela spill), not 13 m omni room lights
        ext = {"ASOBO_macro_light": {"color": [1, .85, .59], "cone_angle": 360, "intensity": 15,
                                     "day_night_cycle": True}}
        w = _light_lines(ext, (0.0, 0.0, 0.0, 1.0))[0]
        self.assertEqual(w[1], "spot_params_sp_pm")
        self.assertGreaterEqual(float(w[9].rstrip("cd")), 8000)
        self.assertAlmostEqual(float(w[11]), -1.0, places=3)

    def test_small_fixture_unchanged(self):
        self.assertLess(self._reach(3), 3.5)

    def test_newer_scale_unchanged(self):
        self.assertLess(self._reach(4000), 3.5)


if __name__ == '__main__':
    unittest.main()
