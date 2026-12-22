"""
Every head of a lamp mast lights (owner 2026-12-21, Flightbeam KPDX concourse C: dozens of rooftop masts with four small
heads on a bar, one package light among them; three heads stayed dark).
"""
import math
import tempfile
import unittest
from pathlib import Path

from PIL import Image

import xp_rules as R


def _building(lens_w=0.3, lens_d=0.15, heads=4, gap=0.6):
    """a 40 m roof slab and `heads` small lit lenses on a bar 23 m up, tilted down and out"""
    c, s = math.cos(.7), math.sin(.7); V, I = [(-20, 0, -20), (20, 0, -20), (20, 0, 20)], [0, 1, 2]
    for k in range(heads):
        x = k * gap; b = len(V)
        V += [(x, 23, 0), (x + lens_w, 23, 0), (x + lens_w, 23 + lens_d * s, lens_d * c), (x, 23 + lens_d * s, lens_d * c)]
        I += [b, b + 1, b + 2, b, b + 2, b + 3]
    return V, I


def _obj(V, I):
    return ('I\n800\nOBJ\n\nTEXTURE x.png\nTEXTURE_LIT lit.png\n' + f'POINT_COUNTS {len(V)} 0 0 {len(I)}\n'
            + ''.join('VT %g %g %g 0 -1 0 0.5 0.5\n' % v for v in V) + ''.join(f'IDX {i}\n' for i in I) + f'TRIS 0 {len(I)}\n')


class MastHeadsTest(unittest.TestCase):
    def _pack(self, **kw):
        d = Path(tempfile.mkdtemp()); o = d / 'objects'; o.mkdir()
        Image.new('RGB', (8, 8), (255, 240, 200)).save(o / 'lit.png')
        V, I = _building(**kw)
        (o / 'c_gen2_glow.obj').write_text(_obj(V, I))
        if not R._tilted_lenses(o / 'c_gen2_glow.obj', (40, 23, 40))[0]:       # X-Plane's winding is clockwise
            (o / 'c_gen2_glow.obj').write_text(_obj(V, [i for k in range(0, len(I), 3) for i in I[k:k + 3][::-1]]))
        x = 0.6 + 0.15                                     # the package's one light, on the second head
        (o / 'c_lights.obj').write_text('I\n800\nOBJ\n\nPOINT_COUNTS 0 0 0 0\n'
                                        f'LIGHT_PARAM spot_params_sp_pm {x} 23.0 0.05 1 1 1 1 60000cd 0 -1 0 0.35\n'
                                        f'LIGHT_PARAM spot_params_bb_pm {x} 23.0 0.05 1 1 1 3000cd 0 -1 0 0.5\n')
        (d / 'msfs2xp_placements.csv').write_text('lat,lon,heading,final_parts\n45.5,-122.6,30,c_gen2_glow@+0.00 c_lights@+0.00\n')
        return d, o

    def test_small_tilted_heads_of_a_building_mast_each_glow(self):
        d, o = self._pack()
        bright, added, strays = R._light_lenses(d, o)
        self.assertEqual((bright, added, strays), (4, 3, 0))
        g = [l.split() for l in (o / 'c_gen2_glow.obj').read_text().split('\n') if 'bb_pm' in l]
        self.assertEqual(sorted(round(float(w[2]), 2) for w in g), [0.15, 1.35, 1.95])
        self.assertIn('bb_pm', (o / 'c_lights.obj').read_text(), "the package's own glow stays on its head")

    def test_small_lenses_under_a_ceiling_are_no_heads(self):    # a garage's lit ceiling strips, a jetway's lamps
        d, o = self._pack()
        f = o / 'c_gen2_glow.obj'; V, I = _building(); n = len(V)
        V += [(-20, 25, -20), (20, 25, -20), (20, 25, 20), (-20, 25, 20)]; I += [n, n + 2, n + 1, n, n + 3, n + 2]
        f.write_text(_obj(V, I))
        self.assertEqual(R._light_lenses(d, o)[0], 0)

    def test_tiny_lit_specks_are_no_heads(self):
        d, o = self._pack(lens_w=0.1, lens_d=0.1)
        self.assertEqual(R._light_lenses(d, o), (0, 0, 0))


def _box(V, I, lo, hi):
    b = len(V); x0, y0, z0 = lo; x1, y1, z1 = hi
    V += [(x0, y0, z0), (x1, y0, z0), (x1, y0, z1), (x0, y0, z1), (x0, y1, z0), (x1, y1, z0), (x1, y1, z1), (x0, y1, z1)]
    for f in ((0, 1, 2, 3), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)):
        I += [b + f[0], b + f[1], b + f[2], b + f[0], b + f[2], b + f[3]]


class BarMastTest(unittest.TestCase):
    def _mast(self, own_on_head=True, lit=False):
        d = Path(tempfile.mkdtemp()); o = d / 'objects'; o.mkdir(); V, I = [], []
        _box(V, I, (-10, -0.2, -10), (10, 0, 10))          # the apron slab
        _box(V, I, (-0.15, 0, -0.15), (0.15, 15, 0.15))    # the pole
        _box(V, I, (-2.2, 14.8, -0.1), (2.2, 15.0, 0.1))   # the bar
        for x in (-2.0, -0.8, 0.8, 2.0):                   # four heads on it
            _box(V, I, (x - 0.3, 15.0, -0.2), (x + 0.3, 15.4, 0.2))
        txt = ('I\n800\nOBJ\n\nTEXTURE x.png\n' + ('TEXTURE_LIT lit.png\n' if lit else '') + f'POINT_COUNTS {len(V)} 0 0 {len(I)}\n'
               + ''.join('VT %g %g %g 0 1 0 0.5 0.5\n' % v for v in V) + ''.join(f'IDX {i}\n' for i in I) + f'TRIS 0 {len(I)}\n')
        if own_on_head:
            txt += 'LIGHT_PARAM spot_params_sp_pm 0.8 14.9 0 1 1 1 1 60000cd 0 -1 0 0.35\n'
        (o / f'ramp_{"0" * 32}_gen.obj').write_text(txt)
        return o

    def test_every_dark_head_on_the_bar_gets_its_flood(self):
        o = self._mast()
        self.assertEqual(R._mast_heads(o), 3)
        x = sorted(round(float(l.split()[2]), 1) for l in o.joinpath(f'ramp_{"0" * 32}_gen.obj').read_text().split('\n')
                   if 'bb_pm' in l)
        self.assertEqual(x, [-2.0, -0.8, 2.0])
        self.assertEqual(R._mast_heads(self._mast(own_on_head=False)), 4)

    def test_glass_is_no_mast(self):                     # a skylight's frame (KPDX concourse C: a 117,000 cd flood on the roof)
        for name, tex in (('gen', 'xpab_day_glass_686868c8.png'), ('glass_tr01x', 'x.png')):
            o = self._mast(own_on_head=False); f = o / f'ramp_{"0" * 32}_gen.obj'
            f.write_text(f.read_text().replace('TEXTURE x.png', f'TEXTURE {tex}')); f.rename(o / f'ramp_{"0" * 32}_{name}.obj')
            self.assertEqual(R._mast_heads(o), 0, name)

    def test_lit_heads_are_left_to_the_lens_pass(self):
        self.assertEqual(R._mast_heads(self._mast(lit=True)), 0)


class OwnLightTest(unittest.TestCase):
    def test_a_lens_flood_beside_the_packs_light_goes_but_one_on_the_next_head_stays(self):
        HEAD = 'I\n800\nOBJ\n\nTEXTURE \n\nPOINT_COUNTS 0 0 0 0\n'
        SP = 'LIGHT_PARAM spot_params_sp_pm {} 23 0 1 1 1 1 50000cd 0 -1 0 0.26\n'
        with tempfile.TemporaryDirectory() as td:
            pack = Path(td); obj = pack / 'objects'; obj.mkdir(); m = 'Mast_' + '0' * 32
            (obj / f'{m}_lights.obj').write_text(HEAD + SP.format(0.0))
            (obj / f'{m}_GEN.obj').write_text(HEAD)
            (pack / 'msfs2xp_placements.csv').write_text(f'model,lat,lon,heading,final_parts\n{m},45.5,-122.6,30,{m}_GEN@+0.00 {m}_lights@+0.00\n')
            before = R._light_lines(obj)
            g = obj / f'{m}_GEN.obj'; g.write_text(g.read_text() + SP.format(0.3) + SP.format(1.8))
            self.assertEqual(R._drop_doubled_lights(pack, obj, before), 1)
            self.assertIn(' 1.8 ', g.read_text())


if __name__ == '__main__':
    unittest.main()
