"""Gate airlines copied from another X-Plane pack of the airport."""
import tempfile
import unittest
from pathlib import Path

import airport_layout as al
import apt_native as A
import xplane_gate_airlines as X


def apt(*stands, icao='KTST'):
    rows = ['I', '1100 Version', '', '1 10 0 0 KOTH Other', '1300 45.0 -122.0 90 gate jets Z1', '1301 C airline zzz', f'1 10 0 0 {icao} Test']
    for lat, lon, hdg, name, codes in stands:
        rows += [f'1300 {lat} {lon} {hdg} gate jets|turboprops {name}', f'1301 C airline {codes}'.rstrip()]
    return '\n'.join(rows + ['99'])


class Test(unittest.TestCase):
    def setUp(self):
        self.d = tempfile.TemporaryDirectory(); self.addCleanup(self.d.cleanup)
        self.root = Path(self.d.name)

    def pack(self, folder, name, text, stamp=False):
        f = self.root / folder / name / 'Earth nav data' / 'apt.dat'
        f.parent.mkdir(parents=True); f.write_text(text)
        if stamp: (self.root / folder / name / 'xpab_build.json').write_text('{}')
        return f

    GATES = [(45.0, -122.0, 90, 'Gate A1'), (45.001, -122.0, 90, 'Gate A2'), (45.01, -122.0, 90, 'Gate A3')]

    def test_disabled_pack(self):
        self.pack('Custom Scenery', 'Bare', apt((45.0, -122.0, 90, 'A1', '')))
        self.pack('Custom Scenery', 'Ours', apt((45.0, -122.0, 90, 'A1', 'ual'), (45.001, -122, 90, 'A2', 'ual')), stamp=True)
        self.pack('Custom Scenery (Disabled)', 'Old', apt((45.00005, -122.0, 95, 'B7', 'DAL'), (45.0015, -122.0, 90, 'A 2', 'swa asa')))
        got, name = X.find(self.root, 'KTST', self.GATES)
        self.assertEqual((got, name), ({0: ['dal'], 1: ['swa', 'asa']}, 'Old'))      # by place, then by number near by

    def test_a_stand_facing_the_other_way_is_not_it(self):
        self.pack('Custom Scenery', 'Old', apt((45.0, -122.0, 270, 'A1', 'dal')))
        self.assertEqual(X.find(self.root, 'KTST', self.GATES), ({}, ''))

    def test_global_airports_only_when_nothing_else(self):
        g = self.pack('Global Scenery', 'Global Airports', apt((45.0, -122.0, 90, 'A1', 'aal ual')))
        self.assertEqual(X.find(self.root, 'KTST', self.GATES, global_apt=g)[1], "X-Plane's Global Airports")
        self.pack('Custom Scenery', 'Old', apt((45.0, -122.0, 90, 'A1', 'dal')))
        self.assertEqual(X.find(self.root, 'KTST', self.GATES, global_apt=g), ({0: ['dal']}, 'Old'))

    def test_the_package_comes_first(self):
        k = next(iter(A._GATES))
        mk = lambda codes: al.Parking(lat=45.0, lon=-122.0, heading=90, radius_m=20, kind=k, name_code=0, number=1, suffix=0, airlines=codes)
        lay = al.AirportLayout(lat=45.0, lon=-122.0); lay.ident = 'KTST'
        lay.parkings = [mk(['BAW']), mk([]), mk(['XXX'])]
        lay.other_pack_airlines = ({0: ['dal'], 1: ['dal'], 2: ['ual', 'aal']}, 'Old')
        rep = {}
        rows = [r for r in A._ramp_rows(lay, rep) if r.startswith('1301')]
        self.assertEqual([r.split()[3:] for r in rows], [['baw'], ['dal'], ['ual', 'aal']])
        self.assertEqual(rep['gates given the airlines of Old'], 2)


if __name__ == '__main__':
    unittest.main()
