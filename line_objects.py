"""Objects a package lays along a line: its fences, and the signs or lamps on them (shizumaat fork, MIT).

MSFS keeps such a line inside the airport record as record 0x5A: one model repeated along a polyline. Neither this converter nor
the app read it, so a package's own fences were missing (Noah, KPDX 2026-12-20: seven lines, 2.4 km). Layout, little endian,
read off KPDX, LSGG, KMRY and LPPT:
    u16 0x5A, u32 size (48 + 16 n), u16 n, 16-byte model GUID, f32 spacing in metres, f32 heading of the model against the line,
    f32 scale, f32 0, u32 flags, u32 0, then n points of f64 latitude, f64 longitude
Flags are not understood (0x20-0x270 seen) and not used.

A model about as long as its spacing is a panel: laid end to end on every straight of the line, the last one drawn back to end
at the corner. Anything shorter (a sign every 13 m) goes at its spacing along the whole line."""
import json
import math
import struct
from pathlib import Path

import geo_transform

RECORD = 0x5A
HEAD = 48
MAX_POINTS = 5000
PANEL_SHARE = 0.6             # a model at least this share of the spacing long is a fence panel
OVER_M = 0.10                 # share of a panel a straight may run past the last one before another is added
LINE = 'LineObject'           # a placement's 'source'


def decode(data, start=0, end=None):
    """the lines in data[start:end]: [dict(guid, spacing, hdg, scale, points [(lat, lon)])]"""
    end = len(data) if end is None else min(end, len(data))
    out, i, tag = [], start, struct.pack('<H', RECORD)
    while (i := data.find(tag, i, end)) >= 0:
        if i + HEAD > end:
            break
        size, n = struct.unpack_from('<IH', data, i + 2)
        if not (2 <= n <= MAX_POINTS and size == HEAD + 16 * n and i + size <= end):
            i += 1
            continue
        spacing, hdg, scale = struct.unpack_from('<3f', data, i + 24)
        pts = [struct.unpack_from('<2d', data, i + HEAD + 16 * k) for k in range(n)]
        if not (0.05 <= spacing <= 5000 and -360.01 <= hdg <= 360.01 and 0.001 < scale < 1000
                and all(abs(a) <= 90 and abs(o) <= 180 and (a or o) for a, o in pts)
                and all(abs(p[0] - pts[0][0]) < 1 and abs(p[1] - pts[0][1]) < 2 for p in pts)):
            i += 1
            continue
        out.append(dict(guid=data[i + 8:i + 24].hex().lower(), spacing=spacing, hdg=hdg % 360.0, scale=scale, points=pts))
        i += size
    return out


def model_box(path):
    """((x0, x1), (z0, z1)) of a .glb in metres (glTF: x to the left, z ahead), or None"""
    import numpy as np
    try:
        b = Path(path).read_bytes()
        n = struct.unpack_from('<I', b, 12)[0]
        g = json.JSONDecoder().raw_decode(b[20:20 + n].decode('utf-8', 'replace'))[0]
        nodes, acc, meshes = g.get('nodes', []), g.get('accessors', []), g.get('meshes', [])
        pts = []

        def walk(i, m, depth=0):
            nd = nodes[i]
            if 'matrix' in nd:
                k = np.array(nd['matrix'], float).reshape(4, 4).T
            else:
                x, y, z, w = nd.get('rotation') or (0, 0, 0, 1)
                r = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                              [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                              [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
                k = np.eye(4)
                k[:3, :3] = r * np.array(nd.get('scale') or (1, 1, 1))
                k[:3, 3] = nd.get('translation') or (0, 0, 0)
            m = m @ k
            if 'mesh' in nd:
                for p in meshes[nd['mesh']].get('primitives', []):
                    a = acc[p['attributes']['POSITION']]
                    if 'min' in a and 'max' in a:
                        lo, hi = a['min'], a['max']
                        for c in range(8):
                            v = [(hi if c >> j & 1 else lo)[j] for j in range(3)] + [1]
                            pts.append((m @ np.array(v, float))[:3])
            if depth < 64:
                for c in nd.get('children', []):
                    walk(c, m, depth + 1)
        for r in (g.get('scenes') or [{}])[g.get('scene', 0)].get('nodes', range(len(nodes))):
            walk(r, np.eye(4))
        P = np.array(pts)
        return (float(P[:, 0].min()), float(P[:, 0].max())), (float(P[:, 2].min()), float(P[:, 2].max()))
    except Exception:
        return None


def _along(box, hdg, scale):
    """(from, to) of a model along its line, metres from its origin"""
    h = math.radians(hdg)
    v = [(x * math.sin(h) + z * math.cos(h)) * scale for x in box[0] for z in box[1]]
    return min(v), max(v)


def places(line, box):
    """[(lat, lon, heading)] of one line's models"""
    s = line['spacing']
    lat0, lon0 = line['points'][0]
    m_lat, m_lon = geo_transform.metres_per_degree(lat0)
    P = [((o - lon0) * m_lon, (a - lat0) * m_lat) for a, o in line['points']]
    lo, hi = _along(box, line['hdg'], line['scale']) if box else (0.0, 0.0)
    mid, out = (lo + hi) / 2, []

    def put(p, u, at):
        d = at - mid                                              # the model's middle, not its origin, stands at `at`
        out.append((lat0 + (p[1] + u[1] * d) / m_lat, lon0 + (p[0] + u[0] * d) / m_lon,
                    (math.degrees(math.atan2(u[0], u[1])) + line['hdg']) % 360.0))
    panel = hi - lo >= PANEL_SHARE * s
    ahead = s / 2                                                 # to the next place of a short model
    for p, q in zip(P, P[1:]):
        L = math.hypot(q[0] - p[0], q[1] - p[1])
        if L < 0.05:
            continue
        u = ((q[0] - p[0]) / L, (q[1] - p[1]) / L)
        if panel:
            if L < OVER_M * s:
                continue
            n = max(1, math.ceil(L / s - OVER_M))
            for k in range(n):
                put(p, u, min((k + .5) * s, L - s / 2) if n > 1 else L / 2)
        else:
            while ahead <= L:
                put(p, u, ahead)
                ahead += s
            ahead -= L
    return out


def placements(lines, guid_map, model_path, log=print):
    """placement dicts for the lines whose model the package ships; model_path(guid) -> its .glb"""
    out, boxes, other = [], {}, 0
    for line in lines:
        g = line['guid']
        if g not in guid_map:
            other += 1
            continue
        if g not in boxes:
            f = model_path(g)
            boxes[g] = model_box(f) if f else None
        out += [dict(guid=g, title=None, livery=None, lat=a, lon=o, alt=0.0, height_offset=0.0, pitch=0.0, roll=0.0, hdg=h,
                     scale=line['scale'], is_agl=True, qmid1=0, qmid2=0, source=LINE) for a, o, h in places(line, boxes[g])]
    if lines:
        log(f"      {len(lines) - other} line(s) of fences and the like laid out as {len(out)} object(s)"
            + (f"; {other} line(s) use a model of MSFS's own library, which the package does not carry" if other else "") + ".", "info")
    return out
