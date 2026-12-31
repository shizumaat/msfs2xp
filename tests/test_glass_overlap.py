"""Panes two glass objects of one model both draw are kept once (CYYC Glass_Main / Glass_Main_Interior flicker)."""
import tempfile, unittest
from pathlib import Path
import xp_rules

H = '0123456789abcdef0123456789abcdef'


def _obj(quads):
    V, I = [], []
    for (x0, y0, x1, y1, z) in quads:
        b = len(V)
        V += [(x0, y0, z), (x1, y0, z), (x1, y1, z), (x0, y1, z)]
        I += [b, b + 1, b + 2, b, b + 2, b + 3]
    L = ['I', '800', 'OBJ', '', 'TEXTURE ../textures/glass.png', f'POINT_COUNTS {len(V)} 0 0 {len(I)}']
    L += ['VT %.3f %.3f %.3f 0 0 1 0 0' % v for v in V]
    L += ['IDX ' + str(i) for i in I]
    L += ['ATTR_blend', f'TRIS 0 {len(I)}']
    return L


class GlassOverlapTest(unittest.TestCase):
    def test_interior_twin_dropped_rest_kept(self):
        d = Path(tempfile.mkdtemp())
        ext = d / f'Term_{H}_Glass_Main.obj'
        inn = d / f'Term_{H}_Glass_Main_Interior.obj'
        files = {ext: _obj([(0, 0, 10, 5, 0)]),
                 inn: _obj([(0, 0, 10, 5, 0.01), (20, 0, 30, 5, 0)])}       # one pane 1 cm off the exterior, one of its own
        n = xp_rules._drop_glass_overlaps(files, print)
        self.assertEqual(n, 2)
        self.assertIn('TRIS 0 6', files[ext])
        self.assertIn('TRIS 0 6', files[inn])                                # its own pane stays
        _, spans, I = xp_rules._tris(files[inn])
        self.assertEqual(len(I), 6)

    def test_other_models_untouched(self):
        d = Path(tempfile.mkdtemp())
        a = d / f'A_{H}_Glass.obj'; b = d / f'B_{"1" * 32}_Glass.obj'
        files = {a: _obj([(0, 0, 10, 5, 0)]), b: _obj([(0, 0, 10, 5, 0)])}
        self.assertEqual(xp_rules._drop_glass_overlaps(files, print), 0)

    def _one(self, *objs, solid=None):
        d = Path(tempfile.mkdtemp()); files = {d / f'T_{H}_{n}.obj': _obj(q) for n, q in objs}
        n = xp_rules._drop_glass_overlaps(files, print, {p: (solid or {}).get(p.name.split('_')[-1][:-4], 0) for p in files})
        return n, [xp_rules._tris(L) for L in files.values()]

    def test_wide_pane_with_a_small_one_on_its_middle_stays(self):
        # EFHK's hotel: a facade went because its centre lay under one small pane; the small pane goes instead
        n, (small, wide) = self._one(('GlassA', [(14, 14, 16, 16, 0)]), ('GlassB', [(0, 0, 30, 30, .03)]))
        self.assertEqual((n, len(small[2]), len(wide[2])), (2, 0, 6))

    def test_partly_covered_pane_moves_off_the_plane(self):
        n, (a, b) = self._one(('GlassA', [(0, 0, 10, 5, 0)]), ('GlassB', [(5, 0, 15, 5, 0)]))
        self.assertEqual((n, len(a[2]), len(b[2])), (0, 6, 6))
        za, zb = (float(V[I][:, 2].mean()) for V, _, I in (a, b)); self.assertGreaterEqual(abs(za - zb), .039)

    def test_neighbours_stay_where_they_are(self):
        n, (a, b) = self._one(('GlassA', [(0, 0, 60, 5, 0)]), ('GlassB', [(60, 0, 60.3, 5, 0)]))
        self.assertEqual(n, 0); self.assertEqual(float(abs(a[0][:, 2]).max() + abs(b[0][:, 2]).max()), 0)

    def test_double_glazing_keeps_the_more_solid_sheet(self):
        n, (a, b) = self._one(('GlassA', [(0, 0, 10, 5, 0)]), ('GlassB', [(0, 0, 10, 5, .1)]), solid={'GlassA': 80, 'GlassB': 128})
        self.assertEqual((n, len(a[2]), len(b[2])), (2, 0, 6))


class BarsInThePane(unittest.TestCase):
    """EFHK (owner 2026-12-31): slim bars in the plane of a wide pane miss the pane's middle; solid dark panes were never looked at"""
    def _pack(self, z):
        d = Path(tempfile.mkdtemp()); g, s = d / f'T_{H}_GlassA.obj', d / f'T_{H}_Slats.obj'
        g.write_text('\n'.join(_obj([(0, 0, 10, 5, 0)]))); s.write_text('\n'.join(l for l in _obj([(1, 0, 1.1, 5, z)]) if l != 'ATTR_blend'))
        xp_rules._listing.cache_clear() if hasattr(xp_rules._listing, 'cache_clear') else None
        return g

    def z(self, L): return abs(xp_rules._tris(L)[0][:, 2]).max()

    def test_see_through(self):
        for z, moved in ((0, True), (.3, False)):
            g = self._pack(z); files = {g: g.read_text().splitlines()}; n = xp_rules._separate_from_opaque(files, g.parent)
            self.assertEqual(n > 0, moved); self.assertAlmostEqual(self.z(files[g]), .04 if moved else 0, 3)

    def test_solid(self):
        g = self._pack(0); self.assertGreater(xp_rules._set_back([g]), 0); self.assertAlmostEqual(self.z(g.read_text().splitlines()), .04, 3)


class HalfWindows(unittest.TestCase):
    def test_both_halves_of_a_window_are_alike(self):
        # 12 windows of an empty shell; something stands behind one half of the first
        L, _ = xp_rules._glass_obj(_obj([(k, 0, k + .9, 2, 0) for k in range(12)]))
        out, _ = xp_rules._inner_panes(L, (6.0, -5.0), furnished=lambda c, way, y: c[0] < .4)
        V, spans, I = xp_rules._tris(out); hide, day = None, 0
        for l in out:
            if l.startswith('ANIM_hide'): hide = l.split()[1]
            elif l.startswith('ANIM_end'): hide = None
            elif l.startswith('TRIS') and hide == '-90': day += int(l.split()[2])
        self.assertEqual(day, 0); self.assertEqual(sum(n for _, _, n in spans), 72)


class PaintedTint(unittest.TestCase):
    def test_coloured_and_solid(self):
        f = lambda n, t: xp_rules._painted(Path(n), f'xpab_day_glass_{t}.png')
        self.assertEqual(f('T_GlassOut_shade507870cc.obj', '507870d0'), (True, True)); self.assertEqual(f('T_GlassInt_shade404040cc.obj', '404040d0'), (True, False))
        self.assertEqual(f('T_GlassOut_shade40404066.obj', '40404068'), (False, False)); self.assertEqual(f('T_GlassOut.obj', '507870d0'), (False, False))


if __name__ == '__main__':
    unittest.main()
