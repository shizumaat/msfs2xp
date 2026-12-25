"""Free places by the service road for X-Plane's own vehicles."""
import unittest

import numpy as np

import service_vehicles as S

APT = ['1201 50.0000 10.0000 both a x', '1201 50.0000 10.0020 both b x', '1201 50.0030 10.0000 both c x', '1201 50.0030 10.0020 both d x',
       '1206 a b twoway', '1202 c d twoway taxiway_E', '1300 50.0010 10.0010 90 gate jets all A1']
TRUCK = ('GSE_Catering_1', 50.0001, 10.0010, 0.0)


class Vehicles(unittest.TestCase):
    def rows(self, walls=None, apt=APT, stock=()):
        g = S.Ground((50.0010, 10.0010)); at = g.xy(*TRUCK[1:3])
        g.put(np.array([[[-1.3, -4], [1.3, -4]], [[1.3, -4], [1.3, 4]], [[1.3, 4], [-1.3, 4]], [[-1.3, 4], [-1.3, -4]]]), at, 0)
        for w in walls or ():
            g.put(np.array([w]), at, 0)
        return S.spots(apt, [TRUCK], g, stock), g, at

    def test_beside_the_package_truck(self):
        rows, g, at = self.rows(); w = next(r for r in rows if r.split()[4] == 'food').split()
        d = np.abs(g.xy(float(w[1]), float(w[2])) - at); self.assertTrue(3 < d[0] < 12 or 8 < d[1] < 14)

    def test_blocked_or_no_road(self):
        shut = [[[x, -30], [x, 30]] for x in np.arange(-30, 30, 1.5)]
        self.assertEqual(self.rows(shut)[0], []); self.assertEqual(self.rows(apt=APT[:4] + APT[5:])[0], [])
        self.assertEqual(self.rows(apt=APT + ['1400 50 10 0 food 0 x'])[0], [])

    def test_stock(self):
        s = ['1400 50.0001 10.0015 45.0 fuel_liners 0', '1400 50.0030 10.0010 45.0 crew_car 0']          # the second is on the taxiway
        rows = self.rows(stock=s)[0]
        self.assertIn('fuel_liners', rows[0]); self.assertFalse(any('1400 50.0030' in r for r in rows))

    def test_only_on_pavement(self):
        def pad(south, north):
            c = [(south, 10.0002), (south, 10.0018), (north, 10.0018), (north, 10.0002)]
            return ['110 1 0.25 0 apron'] + [f'{113 if k == 3 else 111} {a} {b}' for k, (a, b) in enumerate(c)]
        self.assertEqual(self.rows(apt=APT + pad(50.0010, 50.0020))[0], [])          # none where the truck stands
        rows = self.rows(apt=APT + pad(49.9995, 50.0020))[0]
        self.assertTrue(rows); self.assertEqual(rows, self.rows()[0])

    def test_kinds(self):
        k = lambda n: next((x for r, x, _ in S.KINDS if r.search(n)), None)
        self.assertEqual([k(n) for n in ('MK_LIRF_GSE_Belt_Loader_01', 'MK_LIRF_GSE_GPU', 'MK_LIRF_GSE_Tug_02', 'Fuel_Truck', 'Hangar_3')],
                         ['baggage_loader', 'gpu', 'baggage_train', 'fuel_liners', None])


if __name__ == '__main__':
    unittest.main()
