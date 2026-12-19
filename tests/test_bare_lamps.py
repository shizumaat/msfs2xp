import tempfile, unittest
from pathlib import Path
import xp_rules as R

HEAD = 'I\n800\nOBJ\n\nTEXTURE \nPOINT_COUNTS 0 0 0 0\n'
SP = 'LIGHT_PARAM spot_params_sp_pm 0 {y} 0 1 1 1 1 100000cd 0 -1 0 0.26'
BB = 'LIGHT_PARAM spot_params_bb_pm 0 {y} 0 1 1 1 3000cd 0 -1 0 0.5'


class BareLampTest(unittest.TestCase):
    def _pack(self, objs, rows):
        d = Path(tempfile.mkdtemp()); (d / 'objects').mkdir()
        for stem, body in objs.items():
            (d / 'objects' / f'{stem}.obj').write_text(HEAD + body + '\n')
        (d / 'msfs2xp_placements.csv').write_text('model,final_parts\n' + ''.join(f'{m},{fp}\n' for m, fp in rows))
        return d

    def test_mastless_lamp_dropped(self):
        d = self._pack({'lw_lights': SP.format(y=31.7) + '\n' + BB.format(y=31.7)}, [('lw', 'lw_lights@+0.00')])
        self.assertEqual(R._hide_bare_lamps(d, d / 'objects'), 1)
        t = (d / 'objects' / 'lw_lights.obj').read_text()
        self.assertNotIn('spot_params_', t)

    def test_lamp_whose_only_mesh_is_the_helper_square_dropped(self):
        d = self._pack({'ly_lights': SP.format(y=31.7) + '\n' + BB.format(y=31.7)}, [('ly', 'ly_m@+0.00 ly_lights@+0.00')])
        (d / 'objects' / 'ly_m.obj').write_text('I\n800\nOBJ\n\nTEXTURE ../textures/ly_flat.png\nPOINT_COUNTS 4 0 0 6\n'
                                                + 'VT 0 0 0 0 1 0 0 0\n' * 4 + 'ATTR_draped\nTRIS 0 6\n')
        self.assertEqual(R._hide_bare_lamps(d, d / 'objects'), 1)

    def test_lamp_with_mesh_or_many_lamps_keeps_glow(self):
        two = '\n'.join([SP.format(y=10), BB.format(y=10), SP.format(y=11), BB.format(y=11)])
        d = self._pack({'mast_lights': SP.format(y=20) + '\n' + BB.format(y=20), 'term_lights': two},
                       [('mast', 'mast_b0@+0.00 mast_lights@+0.00'), ('term', 'term_lights@+0.00')])
        self.assertEqual(R._hide_bare_lamps(d, d / 'objects'), 0)

    def test_mast_whose_mesh_part_is_named_lights_keeps_its_flood(self):      # KPDX's ramp masts: material 'iby_lights'
        d = self._pack({'q_lights': SP.format(y=14) + '\n' + BB.format(y=14)}, [('q', 'q_iby_lights@+0.00 q_lights@+0.00')])
        (d / 'objects' / 'q_iby_lights.obj').write_text('I\n800\nOBJ\n\nTEXTURE ../textures/q.png\nPOINT_COUNTS 3 0 0 3\n'
                                                        + 'VT 0 14 0 0 1 0 0 0\n' * 3 + 'TRIS 0 3\n')
        self.assertEqual(R._hide_bare_lamps(d, d / 'objects'), 0)
        self.assertIn('spot_params_sp_pm', (d / 'objects' / 'q_lights.obj').read_text())

    def test_low_bollard_keeps_glow(self):
        d = self._pack({'b_lights': SP.format(y=1.0) + '\n' + BB.format(y=1.0)}, [('b', 'b_lights@+0.00')])
        self.assertEqual(R._hide_bare_lamps(d, d / 'objects'), 0)


if __name__ == '__main__':
    unittest.main()
