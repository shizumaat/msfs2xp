"""
xp_rules: lights the night passes add beside the pack's own lights are dropped (Orbx ESSA: a lamp's macro lights live in a
separate <model>_lights OBJ, so the lens pass put a second flood and glow ~1 m from each), and one OBJ's close floods merge.
"""
import tempfile
import unittest
from pathlib import Path

import xp_rules as R

HEAD = 'I\n800\nOBJ\n\nTEXTURE \n\nPOINT_COUNTS 0 0 0 0\n'
SP = 'LIGHT_PARAM spot_params_sp_pm {x:.4f} {y:.4f} {z:.4f} 1.0000 0.9300 0.8200 1 {cd}cd 0.00000 -1.00000 0.00000 0.2600'
BB = 'LIGHT_PARAM spot_params_bb_pm {x:.4f} {y:.4f} {z:.4f} 1.0000 0.9300 0.8200 3000cd 0 0 0 1'


def _lights(*pts, cd=50000):
    return [l for x, y, z in pts for l in (SP.format(x=x, y=y, z=z, cd=cd), BB.format(x=x, y=y, z=z))]


class TestDoubledLights(unittest.TestCase):
    def _pack(self, td):
        pack = Path(td); obj = pack / 'objects'; obj.mkdir()
        m = 'Lamp_' + '0' * 32
        (obj / f'{m}_lights.obj').write_text(HEAD + '\n'.join(_lights((0, 19.5, 0))) + '\n')
        (obj / f'{m}_GEN.obj').write_text(HEAD)
        (pack / 'msfs2xp_placements.csv').write_text(
            'model,lat,lon,heading,final_parts\n'
            f'{m},59.65,17.93,30.0,{m}_GEN@+0.00 {m}_lights@+0.00\n'
            f'{m},59.66,17.94,200.0,{m}_GEN@+0.00 {m}_lights@+0.00\n')
        return pack, obj, m

    def test_added_flood_beside_the_packs_own_is_dropped(self):
        with tempfile.TemporaryDirectory() as td:
            pack, obj, m = self._pack(td)
            before = R._light_lines(obj)
            geo = obj / f'{m}_GEN.obj'
            geo.write_text(geo.read_text() + '\n'.join(_lights((0.3, 19.9, 0.4), (30.0, 19.9, 0.0))) + '\n')
            self.assertEqual(R._drop_doubled_lights(pack, obj, before), 1)
            L = [l for l in geo.read_text().splitlines() if l.startswith('LIGHT_PARAM')]
            self.assertEqual(len(L), 2, 'the far flood and its glow stay, the doubled pair goes')
            self.assertTrue(all(' 30.0000 ' in l for l in L))
            self.assertEqual(len([l for l in (obj / f'{m}_lights.obj').read_text().splitlines()
                                  if l.startswith('LIGHT_PARAM')]), 2, "the pack's own lights are untouched")

    def test_close_floods_merge_and_keep_every_glow(self):
        with tempfile.TemporaryDirectory() as td:
            obj = Path(td)
            (obj / 'Canopy_lights.obj').write_text(HEAD + '\n'.join(_lights((0, 8, 0), (2, 8, 0), (3.5, 8, 0), (20, 8, 0),
                                                                              cd=20000)) + '\n')
            self.assertEqual(R._merge_floods(obj), 2)
            L = (obj / 'Canopy_lights.obj').read_text().splitlines()
            sp = [l.split() for l in L if 'spot_params_sp_pm' in l]
            self.assertEqual(len(sp), 2)
            self.assertEqual(sorted(w[9] for w in sp), ['20000cd', '60000cd'])
            self.assertEqual(float(next(w for w in sp if w[9] == '60000cd')[2]), 2.0, 'kept at the middle lamp')
            self.assertEqual(sum('spot_params_bb_pm' in l for l in L), 4)

    def test_floods_aimed_apart_stay_separate(self):
        with tempfile.TemporaryDirectory() as td:
            obj = Path(td)
            a = SP.format(x=0, y=19, z=0, cd=100000).replace('0.00000 -1.00000 0.00000', '0.50000 -0.86603 0.00000')
            b = SP.format(x=1, y=19, z=0, cd=100000).replace('0.00000 -1.00000 0.00000', '-0.50000 -0.86603 0.00000')
            (obj / 'Mast_lights.obj').write_text(HEAD + a + '\n' + b + '\n')
            self.assertEqual(R._merge_floods(obj), 0)


if __name__ == '__main__':
    unittest.main()
