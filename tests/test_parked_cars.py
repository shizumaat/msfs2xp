"""Block cars cut out for X-Plane's own; gloss and pavement shade from the package's material."""
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

import ground_materials as G
import parked_cars as P
from mesh_convert import mesh_ir

BOX = np.array([(x, y, z) for x in (-.5, .5) for y in (0, 1) for z in (-.5, .5)], float)
TRI = [(0, 1, 3), (0, 3, 2), (4, 6, 7), (4, 7, 5), (0, 4, 5), (0, 5, 1), (2, 3, 7), (2, 7, 6), (0, 2, 6), (0, 6, 4), (1, 5, 7), (1, 7, 3)]


def box(size, at, turn=0.0):
    p = BOX * np.array(size)
    c, s = np.cos(turn), np.sin(turn)
    return np.c_[p[:, 0] * c - p[:, 2] * s, p[:, 1], p[:, 0] * s + p[:, 2] * c] + np.array(at)


def mesh(*boxes):
    return np.concatenate(boxes), np.concatenate([np.array(TRI) + 8 * i for i in range(len(boxes))]).reshape(-1)


def car(at, turn=0.0):
    """a body with its cabin 0.5 m behind the middle; forward is -z before the turn"""
    c, s = np.cos(turn), np.sin(turn)
    return box((1.9, 1.5, 4.5), at, turn)


class ParkedCars(unittest.TestCase):
    def test_finds_cars_only(self):
        pos, idx = mesh(car((10, 3, 5), .4), box((20, 1.5, 30), (0, 0, 0)), box((.2, .6, .6), (10, 3, 5)), box((1, 1, 1), (40, 0, 0)))
        cars, gone = P.find_cars(pos, idx)
        self.assertEqual(len(cars), 1)
        self.assertEqual(gone.reshape(4, 12).all(1).tolist(), [True, False, True, False])      # the car and its wheel
        x, y, z, fx, fz = cars[0]
        self.assertAlmostEqual(x, 10, places=1); self.assertAlmostEqual(y, 3); self.assertAlmostEqual(z, 5, places=1)
        self.assertAlmostEqual(abs(fx * -np.sin(.4) + fz * np.cos(.4)), 1, places=2)           # along the car

    def run_replace(self, entry, height=None, boxes=None):
        with tempfile.TemporaryDirectory() as d:
            pos, idx = mesh(*(boxes or [car((0, 6, -20))]))
            ir = mesh_ir.MeshIR(name='kpdx_cars', positions=pos, normals=np.zeros_like(pos), uvs=np.zeros((len(pos), 2)),
                                indices=idx, texture='../textures/kpdx_vehicles1_albedo.dds')
            f = Path(d) / 'kpdx_cars.obj'
            mesh_ir.write_obj8(ir, f); mesh_ir.save(ir, mesh_ir.sidecar_path_for(f))
            tiles = {(45, -123): [dict(dict(name='kpdx_cars', lat=45.5, lon=-122.5, hdg=90.0, agl=0.0), **entry)]}
            n = P.replace(tiles, d, height)
            return n, tiles[(45, -123)], len(mesh_ir.load(mesh_ir.sidecar_path_for(f)).indices) // 3

    def test_place_height_and_heading(self):
        n, out, _ = self.run_replace({}, lambda la, lo: 10.0 if lo > -122.4999 else 12.0)
        self.assertEqual((n, len(out)), (1, 1))                       # nothing left of the package's object
        self.assertEqual(out[0]['library_path'], P.XPLANE_CAR)
        self.assertAlmostEqual((out[0]['lon'] + 122.5) * 78000, 20, delta=.5)      # 20 m ahead at heading 90 = east
        self.assertAlmostEqual(out[0]['lat'], 45.5, places=6)
        self.assertAlmostEqual(out[0]['hdg'] % 180, 90, places=3)
        self.assertAlmostEqual(out[0]['agl'], 6 + 2)                  # the same deck over lower ground
        self.assertAlmostEqual(self.run_replace({'msl': 30.0})[1][0]['msl'], 36.0)

    def test_rest_of_the_mesh_stays(self):
        n, out, tris = self.run_replace({}, None, [car((0, 0, 0)), box((20, 3, 30), (50, 0, 0))])
        self.assertEqual((n, len(out), tris), (1, 2, 12))
        self.assertEqual(out[1]['agl'], 0.0)


    def test_a_lighter_version_adds_no_cars(self):
        """EFHK: its car park's far version was cut up into 1,175 cars that stood inside the detailed ones of the near one"""
        A, B = "0" * 32, "1" * 32
        for near_boxes, cars, left in (([box((20, 3, 30), (50, 0, 0))], 0, 2), ([car((0, 0, 0))], 1, 0)):       # detailed near cars stay; block ones go, and the far ones too
            with tempfile.TemporaryDirectory() as d:
                names = [f"Lot_cars_{A}_x", f"Lot_cars_FAR_1_{B}_y"]
                for name, boxes in zip(names, (near_boxes, [car((0, 0, 0))])):
                    pos, idx = mesh(*boxes); ir = mesh_ir.MeshIR(name=name, positions=pos, normals=np.zeros_like(pos), uvs=np.zeros((len(pos), 2)), indices=idx, texture='../textures/a.png')
                    f = Path(d) / f'{name}.obj'; mesh_ir.write_obj8(ir, f); mesh_ir.save(ir, mesh_ir.sidecar_path_for(f))
                tiles = {(45, -123): [dict(name=m, lat=45.5, lon=-122.5, hdg=0.0, agl=0.0) for m in names[::-1]]}
                self.assertEqual(P.replace(tiles, d), cars); self.assertEqual(sum(bool(e.get('name')) for e in tiles[(45, -123)]), left)


class Materials(unittest.TestCase):
    def mat(self, d, rgba, surface='ASPHALT'):
        f = Path(d) / 't.png'
        Image.new('RGBA', (8, 8), rgba).save(f)
        return {'name': 'x', 'surface': surface, 'texture': f}

    def test_shade(self):
        with tempfile.TemporaryDirectory() as d:
            for lum, tint, s, want in ((57, (0, 0, 0, 0), 1, 31), (57, (70, 70, 70, 255), 1, 35), (79, (0, 0, 0, 0), 1, 27),
                                       (123, (0, 0, 0, 0), 1, 20), (174, (0, 0, 0, 0), 2, 50), (109, (0, 0, 0, 0), 2, 56)):
                self.assertEqual(G.graded(s, self.mat(d, (lum, lum, lum, 255)), tint), want)
            self.assertEqual(G.graded(1, {'texture': None}, (0, 0, 0, 0)), 1)

    def test_stripes_are_no_pavement(self):
        with tempfile.TemporaryDirectory() as d:
            from types import SimpleNamespace as N
            self.assertEqual(G.classify(N(material='g', tint=(0, 0, 0, 0)), {'g': self.mat(d, (200, 200, 200, 8))}, {})[0], 'decal')

    def test_gloss(self):
        with tempfile.TemporaryDirectory() as d:
            for kw, want in (({}, '0.5'), ({'shiny': 0.0}, '0.00'), ({'shiny': .27}, '0.27'), ({'shiny': 0.0, 'alpha_mode': 'BLEND', 'is_glass': True}, '1.0')):
                pos, idx = mesh(car((0, 0, 0)))
                mesh_ir.write_obj8(mesh_ir.MeshIR(name='a', positions=pos, normals=pos, uvs=pos[:, :2], indices=idx, texture='t.png', **kw), Path(d) / 'a.obj')
                self.assertIn(f'ATTR_shiny_rat {want}\n', (Path(d) / 'a.obj').read_text())


if __name__ == '__main__':
    unittest.main()
