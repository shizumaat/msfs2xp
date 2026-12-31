"""KPHX (owner 2026-12-31): the road decks of thin bridges are solid; paving that lies on the ground is still draped"""
import importlib, sys, tempfile, unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
C = importlib.import_module('mesh_convert.convert')


def quad(x0, z0, x1, z1, y, up=True):
    t = np.array([[(x0, y, z0), (x0, y, z1), (x1, y, z1)], [(x0, y, z0), (x1, y, z1), (x1, y, z0)]], np.float32)
    return t if up else t[:, ::-1]


class LiesOnABody(unittest.TestCase):
    def ask(self, *parts, turned=False, world=np.eye(4)):
        """parts: triangles of material 0, 1, ...; is material 0 the top of a body?"""
        views, accs, blob, prims = [], [], b'', []
        for m, t in enumerate(parts):
            t = np.asarray(t, np.float32); t = t[:, ::-1] if turned else t
            for a, kind, ct in ((t.reshape(-1, 3), 'VEC3', 5126), (np.arange(len(t) * 3, dtype=np.uint32), 'SCALAR', 5125)):
                views.append(dict(buffer=0, byteOffset=len(blob), byteLength=a.nbytes)); accs.append(dict(bufferView=len(views) - 1, componentType=ct, count=len(a), type=kind)); blob += np.ascontiguousarray(a).tobytes()
            prims.append(dict(attributes=dict(POSITION=len(accs) - 2), indices=len(accs) - 1, material=m))
        g = dict(nodes=[dict(mesh=0)], meshes=[dict(primitives=prims)], accessors=accs, bufferViews=views, materials=[dict(name=f'm{i}') for i in range(len(parts))], buffers=[dict(byteLength=len(blob))])
        return C.lies_on_a_body(g, [blob], {0: world}, 0)

    def test_thin_bridge_whichever_way_its_faces_are_wound(self):
        deck, under = quad(0, 0, 80, 16, .97), quad(0, 0, 80, 16, -.97, up=False)
        for turned in (False, True): self.assertTrue(self.ask(deck, under, turned=turned))
        mirrored = np.diag([-1., 1, 1, 1]); self.assertTrue(self.ask(deck, under, world=mirrored))

    def test_paving_stays_on_the_ground(self):
        paving = quad(0, 0, 80, 16, .06)
        self.assertFalse(self.ask(paving))
        self.assertFalse(self.ask(paving, quad(0, 0, 80, 16, -1.2)))                      # another ground under it, face up
        self.assertFalse(self.ask(paving, quad(0, 0, 80, 3, -.5, up=False)))              # a kerb's underside along one edge
        self.assertFalse(self.ask(paving, quad(0, 0, 80, 16, -.05, up=False)))            # a sheet of two sides
        self.assertFalse(self.ask(paving, quad(0, 0, 80, 16, -9, up=False)))              # something far below


class HardDecks(unittest.TestCase):
    def test_thin_bridge_at_road_level(self):
        import xp_rules
        def obj(d, name, *ys):
            v = [f'VT {x} {y} {z} 0 1 0 0 0' for y in ys for x, z in ((0, 0), (0, 9), (9, 9))]
            p = Path(d) / name; p.write_text('\n'.join(['I', '800', 'OBJ', '', f'POINT_COUNTS {len(v)} 0 0 {len(v)}', *v, *(f'IDX {i}' for i in range(len(v))), f'TRIS 0 {len(v)}']) + '\n'); return p
        h, g = 'a' * 32, 'b' * 32
        with tempfile.TemporaryDirectory() as d:
            deck, body, high = obj(d, f'BridgeEast5_{h}_Deck.obj', .9), obj(d, f'BridgeEast5_{h}_Roads.obj', -.97), obj(d, f'BridgeHigh_{g}_Deck.obj', .5, 6)
            thin = xp_rules._thin_bridges([deck, body, high]); self.assertEqual(set(thin), {deck, body})
            self.assertEqual([xp_rules._hard_decks(p, thin.get(p, xp_rules.DECK_Y)) for p in (deck, body, high)], [1, 0, 1])


if __name__ == '__main__':
    unittest.main()
