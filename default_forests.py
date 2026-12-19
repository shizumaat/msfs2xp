"""Which forests X-Plane's own scenery plants around a place: read from the default scenery tile (no DSFTool needed)."""
import collections
import math
import struct

import numpy as np

import terrain_dem

RINGS_M = (5000, 15000, 40000)
ENOUGH = 30


def _planes(payload):
    """the first two 16-bit planes of one POOL atom"""
    n, planes = struct.unpack_from('<IB', payload, 0)
    at, out = 5, []
    for _ in range(min(planes, 2)):
        enc = payload[at]
        at += 1
        if enc & 2:
            parts, got = [], 0
            while got < n:
                k = payload[at]
                at += 1
                m = k & 127
                if k & 128:
                    parts.append(np.full(m, struct.unpack_from('<H', payload, at)[0], np.int64))
                    at += 2
                else:
                    parts.append(np.frombuffer(payload, '<u2', m, at).astype(np.int64))
                    at += 2 * m
                got += m
                if not m:
                    raise ValueError('empty run')
            v = np.concatenate(parts) if parts else np.zeros(0, np.int64)
        else:
            v = np.frombuffer(payload, '<u2', n, at).astype(np.int64)
            at += 2 * n
        out.append(np.cumsum(v) & 0xFFFF if enc & 1 else v)
    return out


def _walk(cmds):
    """(pool, definition, point index) of every polygon's first point"""
    u8 = lambda a: cmds[a]
    u16 = lambda a: cmds[a] | cmds[a + 1] << 8
    at, n, pool, dfn = 0, len(cmds), 0, 0
    fixed = {2: 4, 6: 1, 7: 2, 8: 4, 10: 4, 16: 0, 17: 1, 18: 9, 25: 4, 28: 4, 31: 4}
    per = {9: 2, 11: 4, 23: 2, 24: 4, 26: 2, 27: 4, 29: 2, 30: 4}
    while at < n:
        c = u8(at)
        at += 1
        if c == 1:
            pool = u16(at); at += 2
        elif c == 3:
            dfn = u8(at); at += 1
        elif c == 4:
            dfn = u16(at); at += 2
        elif c == 5:
            dfn = struct.unpack_from('<I', cmds, at)[0]; at += 4
        elif c in fixed:
            at += fixed[c]
        elif c in per:
            at += 1 + per[c] * u8(at)
        elif c == 12:
            yield pool, dfn, u16(at + 3)
            at += 3 + 2 * u8(at + 2)
        elif c == 13:
            yield pool, dfn, u16(at + 2)
            at += 6
        elif c == 14:
            k = u8(at + 2)
            yield pool, dfn, u16(at + 4)
            at += 3
            for _ in range(k):
                at += 1 + 2 * u8(at)
        elif c == 15:
            yield pool, dfn, u16(at + 3)
            at += 3 + 2 * (u8(at + 2) + 1)
        elif c == 32:
            at += 1 + u8(at)
        elif c == 33:
            at += 2 + u16(at)
        elif c == 34:
            at += 4 + struct.unpack_from('<I', cmds, at)[0]
        else:
            raise ValueError(f'DSF command {c}')


def around(xplane_root, lat, lon):
    """Counter {forest path: number of polygons} of the default scenery, the nearest ring (5, 15, 40 km) that has at
    least 30; empty when the tile can't be read"""
    path = terrain_dem.find_dsf_for_latlon(xplane_root, lat, lon)
    if path is None:
        return collections.Counter()
    data = terrain_dem._read_dsf(path)
    if data is None:
        return collections.Counter()
    names, pools, scals, cmds = [], [], [], b''
    for aid, a, b in terrain_dem._iter_atoms(data, 12, len(data) - 16):
        if aid == b'NFED':
            for sub, c, d in terrain_dem._iter_atoms(data, a, b):
                if sub == b'YLOP':
                    names = terrain_dem._parse_string_table(data[c:d])
        elif aid == b'DOEG':
            for sub, c, d in terrain_dem._iter_atoms(data, a, b):
                if sub == b'LOOP':
                    pools.append((c, d))
                elif sub == b'LACS':
                    scals.append(struct.unpack_from('<4f', data, c) if d - c >= 16 else None)
        elif aid == b'SDMC':
            cmds = data[a:b]
    woods = {i for i, n in enumerate(names) if n.lower().endswith('.for')}
    first = collections.defaultdict(list)
    for pool, dfn, pt in _walk(cmds):
        if dfn in woods:
            first[pool].append((dfn, pt))
    m_lat, m_lon = 111132.0, 111320.0 * math.cos(math.radians(lat))
    rings = [collections.Counter() for _ in RINGS_M]
    for pool, items in first.items():
        sc = scals[pool] if pool < len(scals) else None
        if sc is None:
            continue
        x, y = _planes(data[pools[pool][0]:pools[pool][1]])
        for dfn, pt in items:
            d = math.hypot((x[pt] / 65535 * sc[0] + sc[1] - lon) * m_lon, (y[pt] / 65535 * sc[2] + sc[3] - lat) * m_lat)
            for r, c in zip(RINGS_M, rings):
                if d <= r:
                    c[names[dfn]] += 1
    return next((c for c in rings if sum(c.values()) >= ENOUGH), rings[-1])
