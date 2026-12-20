"""Lamps in a dimmed night texture still count as lit; nearly solid blended pavement gives way to X-Plane's (KMSP, KDFW)."""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import draped_merge as D
import ground_bake as G
import xp_rules as R


def square(x, y, z, s):
    a, b, c, d = (x, y, z), (x + s, y, z), (x + s, y, z + s), (x, y, z + s)
    return [[a, b, c], [a, c, d]]


class Lamps(unittest.TestCase):
    small = np.array(square(0, 20, 0, .5) + square(3, 20, 0, .5), float)
    wall = np.array(square(0, 20, 0, .5) + square(0, 5, 10, 8), float)

    def test_strong_factor_is_a_lamp(self):
        self.assertTrue(R._lamps_dimmed('', 'gen2_lm_ef100p00_100p00_50p00_xpsoft.png', self.wall))
        self.assertFalse(R._lamps_dimmed('', 'sign_ef6p00_6p00_6p00_xpsoft.png', self.small))
        self.assertFalse(R._lamps_dimmed('', 'hall_ef50p00_40p00_30p00_xpsoft.png', self.small))

    def test_nothing_but_lamp_sized_pieces(self):
        self.assertTrue(R._lamps_dimmed('', 'props_emis_xpsoft.png', self.small))
        self.assertFalse(R._lamps_dimmed('', 'props_emis_xpsoft.png', self.wall))

    def test_not_moving_or_undimmed(self):
        self.assertFalse(R._lamps_dimmed('ANIM_begin', 'a_ef100p00_100p00_50p00_xpsoft.png', self.small))
        self.assertFalse(R._lamps_dimmed('', 'a_ef100p00_100p00_50p00.png', self.small))

    def test_brightened_to_the_same_nits(self):
        L = ['TEXTURE_LIT ../textures/a_xpsoft.png', 'POINT_COUNTS 9 0 0 6', 'VT 0 0 0 0 1 0 0 0', 'IDX10 0 1 2 3 4 5', 'TRIS 0 6']
        whole = R._brighten(L, np.array([True, True]), True)
        self.assertEqual(whole[:2], ['TEXTURE_LIT ../textures/a.png', f'GLOBAL_luminance {R.MAST_LENS_NITS}'])


class _Texs:
    def __init__(self, **alpha): self.alpha = alpha

    def get(self, name):
        return np.full((4, 4, 4), self.alpha[name], np.float32) if name in self.alpha else None


def layer(name, tex, size, mode='BLEND'):
    P = np.array([[0, 0, 0], [size, 0, 0], [size, 0, -size], [0, 0, -size]], float)
    mi = dict(name=name, mode=mode, cutoff=.5, albedo=tex, factor=[1, 1, 1, 1], model='m')
    return (mi, P, np.zeros((4, 2)), np.ones((4, 4), np.float32), np.array([[0, 1, 2], [0, 2, 3]]))


class SolidPavement(unittest.TestCase):
    def models(self):
        return {'GroundLayer2': [layer('asphalt wash', 'wash', 100)], 'GroundLayer3': [layer('asphaltmain', 'main', 100)],
                'GroundLayer5': [layer('asphalt cracks', 'wash', 100)]}

    def test_solid_by_its_texture(self):
        M = self.models()
        self.assertEqual(G.solid_layers(M, _Texs(wash=.4, main=.98)), {'GroundLayer3'})
        self.assertEqual(G.material_class(M['GroundLayer3'][0][0]), 'asphalt')
        self.assertEqual(G.material_class(M['GroundLayer2'][0][0]), 'detail')

    def test_only_what_lies_under_goes(self):
        M = self.models(); G.solid_layers(M, _Texs(wash=.4, main=.98))
        at = [(s, 45.0, -93.0, 0.0) for s in M]
        self.assertEqual(G.hidden_layers(M, at), {('GroundLayer2', 'asphalt wash')})

    def test_grass_sheet_is_the_ground(self):
        g = D._draped_group_for_texture
        self.assertEqual(g('x_grass.dds', ['l0'], 'OPAQUE', 4.5e6), 'shoulders')
        self.assertEqual(g('x_grass_patch.png', ['l0'], 'BLEND', 4.5e6), 'runways')


if __name__ == '__main__':
    unittest.main()
