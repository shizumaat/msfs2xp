"""Gate airlines from another X-Plane pack of the same airport (owner 2026-12-19, KPDX).

MSFS stands can carry airline codes, but many packages leave them out (Flightbeam KPDX: none of its 145). When another pack
for the airport is installed, or switched off in a 'Custom Scenery (Disabled...)' folder, its ramp starts give the airlines:
each gate takes those of the other pack's gate standing in the same place. X-Plane's own Global Airports come last."""
import math
import re
from pathlib import Path

import geo_transform

NEAR_M = 25.0              # the same stand: its stop point differs by a few metres between authors
SAME_NAME_M = 90.0         # the same gate number on a rebuilt concourse
TURN_DEG = 60.0


def _packs(xplane_root, skip=()):
    """[(apt.dat, pack name)], installed packs first, then the switched-off ones"""
    root = Path(xplane_root)
    dirs = [root / 'Custom Scenery'] + sorted(d for d in root.glob('Custom Scenery (*') if d.is_dir())
    skip = {Path(s).resolve() for s in skip if s}
    out = []
    for d in dirs:
        try:
            packs = sorted(p for p in d.iterdir() if p.name not in ('Global Airports',))
        except OSError:
            continue
        for p in packs:
            try:
                f = p / 'Earth nav data' / 'apt.dat'
                if f.is_file() and p.resolve() not in skip and not (p / 'xpab_build.json').exists():     # not a conversion of ours
                    out.append((f, p.name))
            except OSError:                                # an alias to a disk that is not there
                continue
    return out


def ramp_starts(apt, icao):
    """[{lat, lon, hdg, name, kind, airlines}] of one airport in an apt.dat"""
    head = re.compile(rb'^(?:1|16|17)\s+\S+\s+\S+\s+\S+\s+(\S+)')
    want, on, out = icao.upper().encode(), False, []
    with open(apt, 'rb') as f:
        for raw in f:
            m = head.match(raw)
            if m:
                if on:
                    break
                on = m[1].upper() == want
                continue
            if not on:
                continue
            w = raw.decode('utf-8', 'replace').split()
            try:
                if w[:1] == ['1300'] and len(w) >= 6:
                    out.append(dict(lat=float(w[1]), lon=float(w[2]), hdg=float(w[3]), name=' '.join(w[6:]), kind=w[4], airlines=[]))
                elif w[:1] == ['1301'] and out:
                    out[-1]['airlines'] = [a.lower() for a in w[3:] if len(a) == 3 and a.isalnum()]
            except ValueError:
                continue
    return out


def _key(name):
    m = re.search(r'\b([A-Z]?)\s*0*(\d{1,3})\s*([A-Z]?)\b', (name or '').upper())
    return ''.join(m.groups()) if m else ''


def match(gates, starts):
    """{index of the gate: [airline codes]}. gates: [(lat, lon, heading, name)]"""
    out = {}
    starts = [s for s in starts if s['airlines']]
    for i, (lat, lon, hdg, name) in enumerate(gates):
        m_lat, m_lon = geo_transform.metres_per_degree(lat)
        near = []
        for s in starts:
            d = math.hypot((s['lat'] - lat) * m_lat, (s['lon'] - lon) * m_lon)
            if d > SAME_NAME_M or abs((s['hdg'] - hdg + 180) % 360 - 180) > TURN_DEG:
                continue
            if d <= NEAR_M:
                near.append((0, d, s))
            elif _key(name) and _key(name) == _key(s['name']):
                near.append((1, d, s))
        if near:
            out[i] = min(near, key=lambda x: x[:2])[2]['airlines']
    return out


def find(xplane_root, icao, gates, skip=(), global_apt=None):
    """({gate index: [codes]}, pack name) from the pack that covers the most gates, ({}, '') when there is none"""
    if not (xplane_root and icao and gates):
        return {}, ''
    best = ({}, '')
    for apt, name in _packs(xplane_root, skip):
        try:
            got = match(gates, ramp_starts(apt, icao))
        except OSError:
            continue
        if len(got) > len(best[0]):
            best = (got, name)
    if not best[0] and global_apt:
        try:
            best = (match(gates, ramp_starts(global_apt, icao)), "X-Plane's Global Airports")
        except OSError:
            pass
    return best if best[0] else ({}, '')
