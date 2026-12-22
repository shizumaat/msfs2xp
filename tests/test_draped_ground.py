"""Draped ground models before the merge: photos cut at the airport boundary, runways the package paints itself (owner 2026-12-22)."""
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from PIL import Image

import draped_ground
import geo_transform
from mesh_convert import mesh_ir

LAT, LON = 40.78, -111.97
M_LAT, M_LON = geo_transform.metres_per_degree(LAT)


class DrapedGround(unittest.TestCase):
    def setUp(self):
        self.dir = Path(tempfile.mkdtemp()); (self.dir / 'objects').mkdir(); (self.dir / 'textures').mkdir()
        rng = np.random.default_rng(1)
        land = rng.integers(20, 200, (60, 3))[rng.integers(0, 60, (64, 64))]              # sixty colours, some of them green
        solid, half = np.full((64, 64), 255), np.kron(np.indices((8, 8)).sum(0) % 2, np.full((8, 8), 255))
        self._png('photo', np.dstack([land, solid]).astype(np.uint8))
        self._png('holes', np.dstack([land, half]).astype(np.uint8))
        self._png('white', np.full((64, 64, 4), 255, np.uint8))
        self._png('dark', np.dstack([np.full((64, 64, 3), 30, np.uint8), np.full((64, 64), 255, np.uint8)]))

    def _png(self, name, a):
        Image.fromarray(a).resize((512, 512), Image.NEAREST).save(self.dir / 'textures' / f'{name}.png')

    def _model(self, name, rects, tex, rep=None, mode='BLEND'):
        """rects: (east, north, width, height) metres; rep: metres one texture spans, None = the first rect once"""
        P, U, I = [], [], []
        for x, y, w, h in rects:
            k = len(P); r = rep or max(w, h)
            for a, b in ((x, y), (x + w, y), (x + w, y + h), (x, y + h)):
                P.append((a, 0, -b)); U.append(((a - x) / r, (b - y) / r))
            I += [k, k + 1, k + 2, k, k + 2, k + 3]
        P = np.array(P, float)
        ir = mesh_ir.MeshIR(name=name, positions=P, normals=np.tile([0., 1., 0.], (len(P), 1)), uvs=np.array(U), indices=np.array(I),
                            texture=f'../textures/{tex}.png', draped=True, alpha_mode=mode)
        f = self.dir / 'objects' / f'{name}.obj'
        mesh_ir.write_obj8(ir, f); mesh_ir.save(ir, mesh_ir.sidecar_path_for(f))
        return {'name': name, 'lat': LAT, 'lon': LON, 'hdg': 0.0}

    def _ring(self, half):
        return [(LAT + n * half / M_LAT, LON + e * half / M_LON) for e, n in ((-1, -1), (1, -1), (1, 1), (-1, 1))]

    def _box(self, name):
        ir = mesh_ir.load(mesh_ir.sidecar_path_for(self.dir / 'objects' / f'{name}.obj'))
        return ir.positions[:, [0, 2]].min(0).round(1).tolist() + ir.positions[:, [0, 2]].max(0).round(1).tolist()

    def _clip(self, *models):
        tiles = {(40, -112): list(models)}
        out = draped_ground.clip_outside_photos(tiles, self.dir / 'objects', self._ring(500), log=lambda *a: None)
        return out, [e['name'] for e in tiles[(40, -112)]]

    def test_a_photo_ends_at_the_boundary(self):
        (n, ha), left = self._clip(self._model('a', [(-1000, -200, 2000, 400)], 'photo', mode='OPAQUE'))
        self.assertEqual((n, left), (1, ['a'])); self.assertAlmostEqual(ha, 40, delta=.1)
        self.assertEqual(self._box('a'), [-500, -200, 500, 200])

    def test_a_boundary_with_a_bay(self):
        pts = [(-500, -500), (500, -500), (500, 500), (0, 500), (0, 0), (-500, 0)]          # an L: north-west corner is outside
        ring = [(LAT + n / M_LAT, LON + e / M_LON) for e, n in pts]
        tiles = {(40, -112): [self._model('a', [(-500, -500, 1000, 1000)], 'photo', mode='OPAQUE')]}
        n, ha = draped_ground.clip_outside_photos(tiles, self.dir / 'objects', ring, log=lambda *a: None)
        self.assertEqual(n, 1); self.assertAlmostEqual(ha, 25, delta=.1)
        ir = mesh_ir.load(mesh_ir.sidecar_path_for(self.dir / 'objects' / 'a.obj'))
        self.assertLess(np.abs(ir.uvs - np.stack([ir.positions[:, 0] + 500, 500 - ir.positions[:, 2]], 1) / 1000).max(), 1e-4)
        P = ir.positions[ir.indices.reshape(-1, 3)][:, :, [0, 2]]; a, b = P[:, 1] - P[:, 0], P[:, 2] - P[:, 0]
        self.assertTrue(((a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]) < 0).all(), 'every piece faces up')

    def test_a_photo_outside_goes(self):
        self.assertEqual(self._clip(self._model('a', [(600, 0, 400, 400)], 'photo', mode='OPAQUE'))[1], [])

    def test_a_photo_with_parts_cut_out(self):
        self.assertEqual(self._clip(self._model('a', [(600, 0, 400, 400)], 'holes'))[1], [])

    def test_repeating_and_plain_ground_and_photos_inside_stay(self):
        ms = [self._model('tile', [(600, 0, 400, 400)], 'photo', rep=8), self._model('plain', [(600, 0, 400, 400)], 'dark'),
              self._model('in', [(-400, -400, 800, 800)], 'photo')]
        self.assertEqual(self._clip(*ms), ((0, 0.0), ['tile', 'plain', 'in']))

    def _runway(self, tex, ends=True):
        # runway of 1000 x 46 m along north: edge lines, and at both ends stripes
        rects = [(-23, -500, 1, 1000), (22, -500, 1, 1000), (-.5, -400, 1, 800)] + ([(-20, -490, 40, 40), (-20, 450, 40, 40)] if ends else [])
        rw = SimpleNamespace(lat=LAT, lon=LON, heading_true=0.0, length_m=1000.0, width_m=46.0, painted=False,
                             primary=SimpleNamespace(name='18'), secondary=SimpleNamespace(name='36'))
        draped_ground.mark_painted_runways({(40, -112): [self._model('rw', rects, tex)]}, self.dir / 'objects', [rw], log=lambda *a: None)
        return rw.painted

    def test_a_runway_the_package_paints(self):
        self.assertTrue(self._runway('white'))
        self.assertFalse(self._runway('dark'), 'tyre marks are no paint')

    def test_that_paint_lies_over_the_runway(self):
        import draped_merge
        self._runway('white')
        roles = [ir.ground_role for f in (self.dir / 'objects').glob('*.meshir.pkl') for ir in (mesh_ir.load(f),)]
        self.assertEqual(roles, ['paint'])
        for role, group in (('paint', 'markings'), (None, 'shoulders')):          # an opaque half made it a base layer
            self.assertEqual(draped_merge._draped_group_for_texture('kslcrwynumak.dds', ['kslcrwynumakL'], 'MASK', 78000., True, .51,
                                                                    role=role), group)

    def test_edge_lines_alone(self):
        self.assertFalse(self._runway('white', ends=False), 'edge lines alone')


if __name__ == '__main__':
    unittest.main()
