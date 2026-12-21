"""pair_check: connected models that lost the author's step between them; and a conversion that says so when it could not write what that is read from"""
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import msfs_patch as P
import pair_check as C
import pipeline

ORIGIN = (33.4, -112.0)


def plate(x0, y0, x1, y1, z):
    a, b, c, d = (x0, y0, z), (x1, y0, z), (x1, y1, z), (x0, y1, z)
    return [[a, b, c], [a, c, d]]


def model(id, ground, T, stated=0.0, structure='s0', way=(), zero=(C.READ, 'structure: rule stands_on')):
    return C.Model(id, structure, id, ORIGIN, ground, stated, np.array(T, float), way, zero)


GARAGE = plate(0, 0, 60, 60, 0) + plate(0, 0, 60, 60, 17.4)
HALL = plate(20, 20, 50, 50, 0.1) + plate(20, 20, 50, 50, 12.0)


class Changes(unittest.TestCase):
    def test_a_hall_raised_through_the_garage_over_it(self):
        found = C.changes([model('hall', 345.25, HALL, way=[(C.WEAK, 'rule joint n 2412 with track', 'track')]), model('garage', 337.65, GARAGE)])
        self.assertEqual(len(found), 1); r = found[0]
        self.assertAlmostEqual(r['change'], 7.6, places=3); self.assertAlmostEqual(r['stated'], 0.0); self.assertAlmostEqual(r['final'], 7.6, places=3)
        self.assertEqual(r['proof'], C.WEAK); self.assertIn('joint', r['why'])
        self.assertGreater(r['passed_m2'], 800)                                         # 12.0 + 7.6 is over the deck at 17.4

    def test_what_keeps_its_step_or_touches_nothing_is_not_listed(self):
        self.assertEqual(C.changes([model('a', 340.0, HALL), model('b', 340.2, GARAGE)]), [])
        self.assertEqual(C.changes([model('a', 345.0, HALL), model('b', 340.0, plate(51, 0, 90, 60, 0))]), [])
        self.assertEqual(len(C.changes([model('a', 345.0, HALL), model('b', 340.0, plate(50.2, 0, 90, 60, 0))])), 1)
        # one box round both, no surface near
        ring = plate(0, 0, 60, 5, 0) + plate(0, 55, 60, 60, 0) + plate(0, 0, 5, 60, 0) + plate(55, 0, 60, 60, 0)
        self.assertEqual(C.changes([model('a', 345.0, HALL), model('b', 340.0, ring)]), [])

    def test_stated_heights_count(self):
        r = C.changes([model('a', 345.0, HALL, stated=6.0), model('b', 340.0, GARAGE, stated=2.0)])[0]
        self.assertAlmostEqual(r['stated'], 4.0); self.assertAlmostEqual(r['final'], 9.0)

    def test_no_new_overlap_where_the_floors_stay_apart(self):
        self.assertEqual(C.changes([model('a', 341.0, HALL), model('b', 340.0, plate(0, 0, 60, 60, 17.4))])[0]['passed_m2'], 0.0)


class Proof(unittest.TestCase):
    def ways(self, zero=('derived', {'rule': 'stands_on', 'n': 9})):
        members = {'a': (None, False), 'b': ({'rule': 'same_end', 'n': 30, 'with': 'a'}, False), 'c': ({'rule': 'joint', 'n': 2412, 'with': 'a'}, False), 'd': ({'rule': 'same_end', 'n': 30, 'with': 'c'}, False),
                   'e': (None, True), 'x': ({'rule': 'same_end', 'n': 9, 'with': 'y'}, False), 'y': ({'rule': 'same_end', 'n': 9, 'with': 'x'}, False)}
        w = C._ways(members, zero); return {k: C.Model(k, 's0', k, ORIGIN, 0.0, 0.0, np.zeros((0, 3, 3)), *w[k]) for k in members}

    def test_the_weakest_joint_between_two_counts(self):
        m = self.ways()
        self.assertEqual(C._proof(m['a'], m['b'])[0], C.AUTHOR); self.assertEqual(C._proof(m['a'], m['c'])[0], C.WEAK)
        self.assertEqual(C._proof(m['a'], m['d'])[0], C.WEAK); self.assertEqual(C._proof(m['c'], m['d'])[0], C.AUTHOR)     # what both hang on does not matter
        self.assertEqual(C._proof(m['a'], m['e'])[0], C.READ); self.assertEqual(C._proof(m['x'], m['y'])[0], C.AUTHOR)     # and a ring of two ends

    def test_an_unknown_structure_proves_nothing_to_another(self):
        m = self.ways(); m['a'].structure = 's1'
        u = C.Model('u', 's2', 'u', ORIGIN, 0.0, 0.0, np.zeros((0, 3, 3)), *C._ways({'u': (None, False)}, ('unknown', None))['u'])
        self.assertEqual(C._proof(m['e'], u)[0], C.WEAK)


class Pack(unittest.TestCase):
    def test_a_finished_pack(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d); (d / 'objects').mkdir(); fwd, back = P.metres(ORIGIN)

            def obj(name, T, extra=''):
                v = np.array(T, float).reshape(-1, 3); lines = [f'VT {x} {z} {-y} 0 1 0 0 0' for x, y, z in v]
                (d / f'objects/{name}.obj').write_text('\n'.join(['I', '800', 'OBJ', '', f'POINT_COUNTS {len(v)} 0 0 {len(v)}', *lines, *(f'IDX {k}' for k in range(len(v))), f'TRIS 0 {len(v)}', extra]))
            obj('garage', GARAGE); obj('hall', HALL)
            member = lambda k, name, up, e: {'id': k, 'model': name + '_' + 'a' * 32, 'at': ORIGIN[::-1], 'hdg': 0.0, 'ground_at': ORIGIN[::-1], 'stated': {'agl': 0.0}, 'up': {'value': up, 'source': 'derived' if e else 'author', **({'evidence': e} if e else {})},
                                             'rows': [{'tile': 't', 'object': f'objects/{name}.obj', 'at': ORIGIN[::-1], 'hdg': 0.0, 'kind': 'OBJECT_MSL', 'value': 337.65 + up, 'count': 1}]}
            s = {'id': 's0', 'zero_msl': {'value': 337.65, 'source': 'derived', 'evidence': {'rule': 'stands_on', 'n': 9}}, 'origins_on_shapes': [],
                 'members': [member('s0m0', 'garage', 0.0, None), member('s0m1', 'hall', 7.6, {'rule': 'joint', 'n': 2412, 'with': 's0m0'})]}
            (d / 'msfs_structures.json').write_text(json.dumps({'structures': [s]}))
            models, left, back = C.of_pack(d); found = C.changes(models); lines = []; C.report(found, back, lines.append)
            self.assertEqual((len(models), len(found)), (2, 1)); self.assertAlmostEqual(abs(found[0]['change']), 7.6, places=2); self.assertGreater(found[0]['passed_m2'], 800)
            self.assertIn('NO PROOF', '\n'.join(lines)); self.assertIn('33.4', '\n'.join(lines))
            s['zero_msl'] = {'value': None, 'source': 'unknown'}; (d / 'msfs_structures.json').write_text(json.dumps({'structures': [s]}))
            self.assertAlmostEqual(C.of_pack(d)[0][0].ground, 337.65, places=2)            # as the DSF has it

    def test_a_pack_that_only_ports_the_heights(self):
        """No msfs_structures.json: the ground is the DSF row's height less the stated one, or the terrain under what is written over the ground"""
        with tempfile.TemporaryDirectory() as d:
            d = Path(d); (d / 'objects').mkdir()
            for name, T in (('garage', GARAGE), ('hall', HALL)):
                v = np.array(T, float).reshape(-1, 3); (d / f'objects/{name}.obj').write_text('\n'.join([*(f'VT {x} {z} {-y} 0 1 0 0 0' for x, y, z in v), *(f'IDX {k}' for k in range(len(v))), f'TRIS 0 {len(v)}']))
            (d / 'msfs2xp_placements.csv').write_text('model,lat,lon,msfs_alt_is_agl,height_above_ground_m,recenter_lift_m,final_parts\n'
                                                      f'garage,{ORIGIN[0]},{ORIGIN[1]},yes,+0.000,-0.000,garage@+0.00 paint=removed\nhall,{ORIGIN[0]},{ORIGIN[1]},yes,+2.000,-0.500,hall@+1.50\nhall,{ORIGIN[0]},{ORIGIN[1]},no (MSL),+2.0,,hall@+0.00\n')
            fixed = ('objects/garage.obj', *ORIGIN, 0.0, 'OBJECT_MSL', 337.65); keep = C._dsf_rows
            try:
                C._dsf_rows = lambda pack: [fixed, ('objects/hall.obj', *ORIGIN, 0.0, 'OBJECT_AGL', 1.5)]
                models, left, _ = C.of_rows(d, lambda la, lo: 337.6)
                self.assertEqual([round(m.ground, 2) for m in models], [337.65, 337.6]); self.assertEqual(models[1].stated, 1.5); self.assertEqual(left['given in MSL'], 1)
                self.assertEqual(C.changes(models), [])
                found = C.changes(C.of_rows(d, lambda la, lo: 345.25)[0]); self.assertEqual(len(found), 1); self.assertAlmostEqual(abs(found[0]['change']), 7.6, places=2)
                C._dsf_rows = lambda pack: [fixed, ('objects/hall.obj', *ORIGIN, 0.0, 'OBJECT_MSL', 346.75)]
                r = C.changes(C.of_rows(d, None)[0])[0]; self.assertAlmostEqual(abs(r['change']), 7.6, places=2); self.assertEqual(r['proof'], C.AUTHOR)
            finally:
                C._dsf_rows = keep

    def test_draped_and_moving_parts_are_left_out(self):
        with tempfile.TemporaryDirectory() as d:
            f = Path(d) / 'o.obj'; f.write_text('\n'.join(['VT 0 0 0 0 1 0 0 0'] * 12 + ['IDX10 0 1 2 3 4 5 6 7 8 9', 'IDX 10', 'IDX 11', 'ATTR_draped', 'TRIS 0 3', 'ATTR_no_draped', 'TRIS 3 3', 'ANIM_begin', 'TRIS 6 3', 'ANIM_end', 'TRIS 9 3']))
            self.assertEqual(C._obj(f)[1].tolist(), [[3, 4, 5], [9, 10, 11]])


class Missing(unittest.TestCase):
    def test_a_missing_file_is_an_error_and_is_kept_for_the_end(self):
        said, shaped = [], {}
        pipeline.file_missing(shaped, 'msfs_structures.json', ValueError('one fence row'), lambda text, level='info': said.append((level, text)))
        self.assertEqual(said[0][0], 'error')
        for word in ('ERROR', 'msfs_structures.json', 'ValueError', 'one fence row', 'XPTerrainBuilder'):
            self.assertIn(word, said[0][1])
        self.assertEqual(list(shaped['missing'].values()), [said[0][1]])

    def test_the_last_words_of_a_conversion(self):
        text = Path(pipeline.__file__).read_text(encoding='utf-8'); end = text.index('PIPELINE EXECUTION FINISHED')
        self.assertIn('_shaped.get("missing", {})', text[end:end + 300]); self.assertNotIn("no msfs_structures.json: {e}", text)


if __name__ == '__main__':
    unittest.main()
