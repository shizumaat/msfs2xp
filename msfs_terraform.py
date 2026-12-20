"""MSFS terraforming -> XPTerrainBuilder.

Decodes the TerrainVectorDb sections (BGL section 0x65) of an MSFS package: flatten polygons, terraform lines (ramps,
with width, falloff and a height profile), terraform heightmaps, and the exclusion / vegetation / rocks / material
polygons, all georeferenced. Writes them as GeoJSON and as an Ortho4XP / XPTerrainBuilder patch (.patch.osm).

Format (reverse-engineered on Jetbeam KPHX, 2026-12-16):
- subsection = 28-byte header (version, qmid, ...), a u32 count + that many TLV properties (16-byte type GUID, u32
  length, value), then more TLV properties: a property pool. Records reference pool entries by offset from byte 32.
- record: u32 1, u32 kind (2 line, 3 polygon), u16 n, n u32 property refs, u32 point count, u8 ?, u8 2, u8 bits,
  the points LSB-first bit-packed (bits per coordinate, x then y), then heights: one float (polygon) or one per point
  (line), metres above MSL.
- point coordinates: units of 1/2^23 of the subsection's QMID cell; the cell grid is 120/512 deg of longitude by
  180/1024 deg of latitude, u = even bits and v = odd bits of the QMID below its top bit, v counted from the north.
  lon = -180 + (u + x/2^23) * 120/512, lat = 90 - (v + 1 - y/2^23) * 180/1024.
- property names from the MSFS SDK Scenery XML Properties page; a terraform line's heightmap (b7dcea33) is u16 w, u16 h,
  f32 lo, f32 hi, then w*h int16, z = lo + v/32767 * (hi - lo), ellipsoid heights (MSL = z - geoid undulation).
"""
import json
import math
import re
import struct
import uuid
from pathlib import Path

import numpy as np

import bgl_extractor as B

NAMES = {
    'ce85242f': 'Version', '359c73e8': 'UniqueGUID', '1b6a15bb': 'Texture', '5548fdb5': 'FlattenFalloff',
    '065e9d4d': 'FlattenMode', '5c1a2387': 'ExcludeDetectedBuildings', 'f3c2635d': 'ExcludeOSMBuildings',
    'f78a3074': 'ExcludeMSBuildings', '18b58cbf': 'ExcludeTIN', '4cacc252': 'ExclusionFlags', '4c252581': 'BuildingOnTIN',
    '69a63edd': 'ForceDetectedBuilding', 'e5fa1b20': 'BiomeName', '0a685eb0': 'LandClassRemap', '6a043f59': 'VegetationScale',
    '41eff715': 'VegetationDensity', 'e82abe17': 'VegetationFalloff', '63040596': 'TreeBrightnessFactor',   # SDK table
    'cd28efd0': 'MaterialGUID', '58d2d4ff': 'MaterialTiling', 'c17ebbde': 'MaterialFalloff', 'a27e9c0f': 'MaterialRotation',
    '591218a9': 'MaterialOpacity', 'b140b3cc': 'MaterialColoration', 'f0de1339': 'MaterialStretchUV',
    'b3915523': 'MaterialUOffset', '970da755': 'MaterialVOffset', '9e2b4c3e': 'Layer', '684afc09': 'IsWater',
    '3f8514f8': 'WaterType', '972b7bac': 'IsWaterExclusion', '86a147e9': 'AirportSize', 'f8a7b13f': 'IsAirportInternational',
    '390e5e85': 'SubjectPhotoGUID', '4d2a51d4': 'PreciseTerraforming', 'f60dbbc7': 'AffectRocks', 'f104723a': 'ExcludeRocks',
    'd5f9fe69': 'RocksScale', 'dc8f839b': 'RocksDensity', 'dd4b2a9e': 'RocksFallOff', 'f0b11821': 'GeomeName',
    '1a383a76': 'UseOldFalloff', '10ac14e9': 'ExcludeSecondaryHeightmap', '9460843d': 'ForceElevation',
    '302ac02a': 'LineProfile', '99312e49': 'LineWidth', 'b7dcea33': 'Heightmap',
}
CELL_W, CELL_H = 120 / 512, 180 / 1024


def _qmid_uv(q):
    hb = q.bit_length() - 1; body = q & ((1 << hb) - 1); u = v = 0
    for i in range(hb):
        if i % 2 == 0: u |= ((body >> i) & 1) << (i // 2)
        else: v |= ((body >> i) & 1) << (i // 2)
    return u, v


def _unpack(data, nb, count):
    x = int.from_bytes(data, 'little'); m = (1 << nb) - 1
    return [(x >> (i * nb)) & m for i in range(count)]


def _value(name, v):
    if name in ('LineProfile', 'Heightmap'): return v
    if len(v) == 4:
        f = struct.unpack('<f', v)[0]; i = struct.unpack('<I', v)[0]
        return round(f, 4) if 1e-6 < abs(f) < 1e7 else i
    if len(v) == 1: return v[0]
    if len(v) == 16: return str(uuid.UUID(bytes_le=v))
    try: return v.decode('ascii').rstrip('\0')
    except Exception: return v.hex()


def decode(bgl_path, unit_bits=23):
    """[{kind: 'polygon'|'line', props: {name: value}, heights: [m MSL], points: [(lat, lon)],
    bits: the record's bits per coordinate}]. Records of 16 bits or fewer (KPDX, LIRF, LPPT, EFHK, LSGG, KMSP) count in
    1/2^15 of the cell: unit_bits=15 puts them where the airport is, 23 (KPHX) collapses them into the cell's corner."""
    d = Path(bgl_path).read_bytes(); out = []
    for s in B.parse_bgl(d):
        if s.type_name != 'TerrainVectorDb': continue
        for ss in s.subsections:
            b = d[ss.data_offset:ss.data_offset + ss.data_size]; u, v = _qmid_uv(ss.qmid1)
            props, pos = {}, 32
            while pos + 20 <= len(b):
                L = struct.unpack_from('<I', b, pos + 16)[0]
                if L > 4_000_000 or pos + 20 + L > len(b): break
                gid = str(uuid.UUID(bytes_le=b[pos:pos + 16]))[:8]; name = NAMES.get(gid, gid)
                props[pos - 32] = (name, _value(name, b[pos + 20:pos + 20 + L])); pos += 20 + L
            for m in re.finditer(rb'\x01\x00\x00\x00([\x02\x03])\x00\x00\x00(.)\x00', b, re.S):
                kind, n, p = m.group(1)[0], m.group(2)[0], m.end()
                if not 0 < n < 64 or p + 4 * n + 7 > len(b): continue
                refs = struct.unpack_from(f'<{n}I', b, p); p += 4 * n
                if not all(r in props for r in refs): continue
                npt = struct.unpack_from('<I', b, p)[0]; two, nb = b[p + 5], b[p + 6]
                if not (2 <= npt < 100000 and two == 2 and 8 <= nb <= 32): continue
                p += 7; L = (npt * 2 * nb + 7) // 8
                P = np.array(_unpack(b[p:p + L], nb, 2 * npt), float).reshape(npt, 2); p += L
                nh = npt if kind == 2 else 1
                if p + 4 * nh > len(b): continue
                hts = list(struct.unpack_from(f'<{nh}f', b, p))
                lon = -180 + (u + P[:, 0] / 2 ** unit_bits) * CELL_W; lat = 90 - (v + 1 - P[:, 1] / 2 ** unit_bits) * CELL_H
                out.append(dict(kind='line' if kind == 2 else 'polygon', props=dict(props[r] for r in refs),
                                heights=hts, bits=nb, points=list(zip(lat.tolist(), lon.tolist()))))
    return out


def decode_package(pkg_dir):
    feats = []
    for f in sorted(Path(pkg_dir).rglob('*')):
        if f.suffix.lower() == '.bgl':
            try:
                feats += decode(f)
            except Exception:
                pass
    return feats


def classify(f):
    p = f['props']
    if f['kind'] == 'line' and ('LineWidth' in p or 'Heightmap' in p): return 'terraform_line'
    if f['kind'] == 'polygon' and (p.get('FlattenMode') or p.get('ForceElevation')): return 'flatten'
    if 'MaterialGUID' in p: return 'material'
    if any(k.startswith('Exclude') or k == 'ExclusionFlags' for k in p): return 'exclusion'
    if 'AffectRocks' in p: return 'rocks'
    if 'VegetationScale' in p or 'VegetationDensity' in p: return 'vegetation'
    return 'other'


def _profile(raw):
    """LineProfile: 16-byte entries (height m MSL, t 0..1, nan, nan)"""
    if not isinstance(raw, (bytes, bytearray)) or len(raw) < 16: return None
    pts = [struct.unpack_from('<ff', raw, k) for k in range(0, len(raw) - 15, 16)]
    return sorted((t, h) for h, t in pts if not math.isnan(h) and not math.isnan(t))


def heightmap(raw):
    w, h = struct.unpack_from('<HH', raw, 0); lo, hi = struct.unpack_from('<ff', raw, 4)
    z = np.frombuffer(raw[12:12 + 2 * w * h], '<i2').reshape(h, w).astype(float) / 32767.0
    return lo + z * (hi - lo)


def _inside(pt, ring):
    y, x = pt; c = False
    for (y1, x1), (y2, x2) in zip(ring, ring[1:] + ring[:1]):
        if (y1 > y) != (y2 > y) and x < (x2 - x1) * (y - y1) / (y2 - y1) + x1: c = not c
    return c


def geoid_undulation(feats):
    """N (ellipsoid - MSL). Heightmaps are ellipsoid heights, everything else MSL: N = the heightmap's most common
    height (its untouched ground) minus the height of the flatten polygon nearest it (KPHX -30.2, HECA +15.5)."""
    flats = [f for f in feats if classify(f) == 'flatten']; ns = []
    for f in feats:
        raw = f['props'].get('Heightmap')
        if not isinstance(raw, (bytes, bytearray)): continue
        z = heightmap(raw); vals, cnt = np.unique(np.round(z, 1), return_counts=True); mode = vals[cnt.argmax()]
        c = tuple(np.mean(f['points'], axis=0)); fwd, _ = _enu(*c)
        def area(g):
            xy = np.array([fwd(a, o) for a, o in g['points']])
            return abs(0.5 * np.sum(xy[:, 0] * np.roll(xy[:, 1], -1) - np.roll(xy[:, 0], -1) * xy[:, 1]))
        near = sorted((math.dist(c, np.mean(g['points'], axis=0)), g['heights'][0]) for g in flats)
        if near and near[0][0] < 0.005:                  # the flatten polygon nearest the heightmap, within ~500 m
            ns.append(mode - near[0][1])
    return float(np.median(ns)) if ns else None


# ------------------------------------------------------------------ geometry
def _enu(lat0, lon0):
    ml = 111132.954 - 559.822 * math.cos(2 * math.radians(lat0)); mo = 111412.84 * math.cos(math.radians(lat0))
    fwd = lambda la, lo: ((lo - lon0) * mo, (la - lat0) * ml)
    inv = lambda x, y: (lat0 + y / ml, lon0 + x / mo)
    return fwd, inv


def _offset_ring(xy, d):
    """outward offset of a closed ring (no repeated end) by d metres, miter capped"""
    xy = np.asarray(xy, float); n = len(xy)
    area = 0.5 * np.sum(xy[:, 0] * np.roll(xy[:, 1], -1) - np.roll(xy[:, 0], -1) * xy[:, 1])
    s = 1.0 if area > 0 else -1.0; out = []
    for i in range(n):
        a, b, c = xy[i - 1], xy[i], xy[(i + 1) % n]
        e1 = (b - a) / max(np.linalg.norm(b - a), 1e-9); e2 = (c - b) / max(np.linalg.norm(c - b), 1e-9)
        n1 = s * np.array([e1[1], -e1[0]]); n2 = s * np.array([e2[1], -e2[0]])
        m = n1 + n2; m /= max(np.linalg.norm(m), 1e-9)
        k = min(1.0 / max(np.dot(m, n1), 0.3), 3.0)
        out.append(b + m * d * k)
    return np.array(out)


PATCH_CELL_M, PATCH_CELLS = 8.0, 32      # a heightmap in the patch: no finer than this, and at most this many cells a side


def _crosses_itself(q):
    n = len(q); e = [(q[i], q[(i + 1) % n]) for i in range(n)]
    side = lambda a, b, c: (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
    return any(side(*e[i], e[j][0]) * side(*e[i], e[j][1]) < 0 and side(*e[j], e[i][0]) * side(*e[j], e[i][1]) < 0
               for i in range(n) for j in range(i + 2, n) if (i, j) != (0, n - 1))


def _hull(q):
    """the convex hull of points (x, y), as a ring"""
    pts = sorted({(float(x), float(y)) for x, y in q}); out = []
    for seq in (pts, pts[::-1]):
        part = []
        for p in seq:
            while len(part) > 1 and (part[-1][0] - part[-2][0]) * (p[1] - part[-2][1]) <= (part[-1][1] - part[-2][1]) * (p[0] - part[-2][0]):
                part.pop()
            part.append(p)
        out += part[:-1]
    return out


def features_to_rings(feats, N=None, core_at=None):
    """[(ring [(lat, lon, alt_abs or None)], tags)] in layer order: falloff rings carry None (the DEM), or the height of the
    plate or ramp they run into (core_at, AuthoredGround's). Heightmaps are left out while the geoid is unknown."""
    if N is None: N = geoid_undulation(feats)
    def outer(inv, ring):
        if _crosses_itself(ring): ring = _hull(ring)      # Ortho4XP drops a ring that does
        pts = [inv(*q) for q in ring]
        hit = [core_at(*q) if core_at else None for q in pts]
        return [(*q, h[2] if h else None) for q, h in zip(pts, hit)]
    rings = []
    order = sorted(range(len(feats)), key=lambda i: (feats[i]['props'].get('Layer', 0) if isinstance(feats[i]['props'].get('Layer', 0), (int, float)) else 0, i))
    for i in order:
        f = feats[i]; c = classify(f); p = f['props']
        if c not in ('flatten', 'terraform_line'): continue
        pts = f['points']; lat0, lon0 = pts[0]; fwd, inv = _enu(lat0, lon0)
        fall = float(p.get('FlattenFalloff', 0) or 0)
        tags = {'role': f'msfs_{c}', 'msfs_layer': str(p.get('Layer', 0)), 'msfs_falloff': f'{fall:g}'}
        if c == 'flatten':
            xy = np.array([fwd(a, o) for a, o in pts])
            if np.allclose(xy[0], xy[-1]): xy = xy[:-1]
            if len(xy) < 3: continue
            h = f['heights'][0]
            rings.append(([(*inv(*q), h) for q in xy], dict(tags, cst_alt_abs=f'{h:.2f}')))
            if fall > 0.5:
                rings.append((outer(inv, _offset_ring(xy, fall)), dict(tags, role='msfs_falloff')))
            continue
        # terraform line: a ribbon of the line's width; heights from the heightmap, the profile or the points
        xy = np.array([fwd(a, o) for a, o in pts]); W = float(p.get('LineWidth', 10) or 10)
        seg = np.linalg.norm(np.diff(xy, axis=0), axis=1); s = np.concatenate([[0], np.cumsum(seg)]); Ltot = s[-1]
        if Ltot < 0.5: continue
        hm = p.get('Heightmap'); prof = _profile(p.get('LineProfile'))
        nsamp = max(2, min(200, int(Ltot / 4) + 2))
        ss_ = np.linspace(0, Ltot, nsamp)
        C = np.column_stack([np.interp(ss_, s, xy[:, 0]), np.interp(ss_, s, xy[:, 1])])
        T = np.gradient(C, axis=0); T /= np.maximum(np.linalg.norm(T, axis=1, keepdims=True), 1e-9)
        Nrm = np.column_stack([-T[:, 1], T[:, 0]])
        if isinstance(hm, (bytes, bytearray)):
            # footprint: a north-up square, side = LineWidth, centred on the line's midpoint; row 0 north, column 0 west
            # (best correlation with SRTM at HECA, r 0.48; unconfirmed elsewhere)
            if N is None: continue
            Z = heightmap(hm) - N; nh, nw = Z.shape; cx, cy = xy.mean(axis=0)
            X = lambda j: cx + W * (j / (nw - 1) - 0.5); Y = lambda i: cy + W * (0.5 - i / (nh - 1))
            cells = min(PATCH_CELLS, max(2, int(W / PATCH_CELL_M)))
            at = lambda n: sorted({int(round(k)) for k in np.linspace(0, n - 1, min(cells, n - 1) + 1)})    # edge to edge
            cols, rows = at(nw), at(nh)
            for j, j2 in zip(cols, cols[1:]):
                ring = [(*inv(X(j), Y(i)), float(Z[i, j])) for i in rows] + \
                       [(*inv(X(j2), Y(i)), float(Z[i, j2])) for i in reversed(rows)]
                rings.append((ring, dict(tags, role='msfs_heightmap')))
            outline = [np.array([X(0), Y(0)]), np.array([X(nw - 1), Y(0)]), np.array([X(nw - 1), Y(nh - 1)]), np.array([X(0), Y(nh - 1)])]
        else:
            if prof:
                tt = [t for t, _ in prof]; hh = [h for _, h in prof]
                Hs = np.interp(ss_ / Ltot, tt, hh)
            else:
                Hs = np.interp(ss_, s, f['heights'])
            left = [C[k] + Nrm[k] * W / 2 for k in range(nsamp)]; right = [C[k] - Nrm[k] * W / 2 for k in range(nsamp)]
            ring = [(*inv(*q), float(Hs[k])) for k, q in enumerate(left)] + \
                   [(*inv(*q), float(Hs[k])) for k, q in reversed(list(enumerate(right)))]
            rings.append((ring, tags))
            outline = left + right[::-1]
        if fall > 0.5:
            rings.append((outer(inv, _offset_ring(np.array(outline), fall)), dict(tags, role='msfs_falloff')))
    return rings


def write_patch_osm(rings, path, icao=''):
    lines = ["<?xml version='1.0' encoding='UTF-8'?>",
             f"<osm version='0.6' upload='false' generator='msfs2xp msfs_terraform' o4_icao='{icao}'>"]
    ways = []; nid = -1
    for ring, tags in rings:
        ids = []
        for la, lo, h in ring:
            # a tag on a line of its own: Ortho4XP reads the file line by line
            node = f"  <node id='{nid}' visible='true' lat='{la:.9f}' lon='{lo:.9f}'"
            lines += [node + " />"] if h is None else [node + ">", f"    <tag k='alt_abs' v='{h:.2f}' />", "  </node>"]
            ids.append(nid); nid -= 1
        ways.append((ids + [ids[0]], {k: v for k, v in tags.items() if k != 'cst_alt_abs'}))
    wid = -1_000_000
    for ids, tags in ways:
        lines.append(f"  <way id='{wid}' visible='true'>")
        lines += [f"    <nd ref='{i}' />" for i in ids]
        if tags.get('role') == 'msfs_falloff': tags = dict(tags, var_alt_rel='0')
        lines += [f"    <tag k='{k}' v='{v}' />" for k, v in tags.items()]
        lines.append("  </way>"); wid -= 1
    lines.append("</osm>")
    Path(path).write_text('\n'.join(lines))


def write_geojson(feats, path, N=None):
    fs = []
    for f in feats:
        c = classify(f); pts = [[lo, la] for la, lo in f['points']]
        geom = {'type': 'LineString', 'coordinates': pts} if f['kind'] == 'line' else \
               {'type': 'Polygon', 'coordinates': [pts if pts[0] == pts[-1] else pts + [pts[0]]]}
        props = {k: (v if not isinstance(v, (bytes, bytearray)) else f'<{len(v)} bytes>') for k, v in f['props'].items()}
        fs.append({'type': 'Feature', 'geometry': geom,
                   'properties': dict(props, msfs_class=c, heights_msl=[round(h, 3) for h in f['heights']])})
    Path(path).write_text(json.dumps({'type': 'FeatureCollection', 'geoid_undulation_m': N, 'features': fs}))


if __name__ == '__main__':
    import argparse
    from collections import Counter
    a = argparse.ArgumentParser(description='MSFS terraforming -> GeoJSON and XPTerrainBuilder patch')
    a.add_argument('package'); a.add_argument('out_dir'); a.add_argument('--icao', default='')
    x = a.parse_args()
    feats = decode_package(x.package); N = geoid_undulation(feats)
    print(len(feats), 'features', Counter(classify(f) for f in feats), 'geoid undulation', N)
    out = Path(x.out_dir); out.mkdir(parents=True, exist_ok=True)
    write_geojson(feats, out / f'{x.icao or "airport"}_msfs_terrain.geojson', N)
    rings = features_to_rings(feats, N)
    write_patch_osm(rings, out / f'{x.icao or "airport"}_msfs.patch.osm', x.icao)
    print(len(rings), 'patch rings written to', out)


# ------------------------------------------------------------------ XPTerrainBuilder authored ground
def _line_with_z(f):
    """[(lon, lat, z MSL)] along a terraform line: LineProfile (height, t along the line) where present, else the
    per-point heights; vertices at every profile break"""
    pts = f['points']; lat0, lon0 = pts[0]; fwd, inv = _enu(lat0, lon0)
    xy = np.array([fwd(a, o) for a, o in pts]); s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(xy, axis=0), axis=1))])
    L = s[-1] or 1.0; prof = _profile(f['props'].get('LineProfile'))
    ts = sorted(set((s / L).round(6).tolist()) | ({round(t, 6) for t, _ in prof} if prof else set()))
    out = []
    for t in ts:
        x, y = np.interp(t * L, s, xy[:, 0]), np.interp(t * L, s, xy[:, 1])
        z = np.interp(t, [p[0] for p in prof], [p[1] for p in prof]) if prof else np.interp(t * L, s, f['heights'])
        la, lo = inv(x, y); out.append([round(lo, 9), round(la, 9), round(float(z), 3)])
    return out


def authored_ground(feats, icao='', N=None, need=None):
    """XPTerrainBuilder's xptb.authored_ground/1 FeatureCollection: flatten plates, ribbons and heightmaps, every height
    metres MSL, every feature with its exact footprint; exclusions left out; raw MSFS properties under 'msfs'.
    need: {feature index: [ring of (lat, lon)]}, the footprints of the placements written MSL on that flatten plate
    (AuthoredGround.core_at gives the index); written unbuffered as properties.need, a MultiPolygon whose parts may
    overlap (the consumer unions and buffers by its own margin)."""
    if N is None: N = geoid_undulation(feats)
    out = []
    for f in feats:
        c = classify(f); p = f['props']
        raw = {k: (v if not isinstance(v, (bytes, bytearray)) else f'<{len(v)} bytes>') for k, v in p.items()}
        fall = float(p.get('FlattenFalloff') or 0)
        if c == 'flatten':
            ring = [[round(lo, 9), round(la, 9)] for la, lo in f['points']]
            if ring[0] != ring[-1]: ring.append(ring[0])
            props = {'kind': 'flatten', 'z_m': round(f['heights'][0], 3), 'falloff_m': fall,
                     'layer': p.get('Layer', 0), 'msfs': raw}
            if need is not None:
                rings = []
                for r in need.get(len(out), []):
                    rr = [[round(lo, 9), round(la, 9)] for la, lo in r]; rr.append(rr[0]); rings.append([rr])
                props['need'] = {'type': 'MultiPolygon', 'coordinates': rings}
                props['need_margin_m'] = 0.0
            out.append({'type': 'Feature', 'geometry': {'type': 'Polygon', 'coordinates': [ring]}, 'properties': props})
        elif c == 'terraform_line' and isinstance(p.get('Heightmap'), (bytes, bytearray)):
            if N is None: continue
            Z = heightmap(p['Heightmap']) - N; nh, nw = Z.shape; W = float(p.get('LineWidth') or 0)
            (la, lo) = np.mean(f['points'], axis=0); fwd, inv = _enu(la, lo)
            corners = [inv(-W / 2, W / 2), inv(W / 2, W / 2), inv(W / 2, -W / 2), inv(-W / 2, -W / 2)]
            ring = [[round(b, 9), round(a, 9)] for a, b in corners]; ring.append(ring[0])
            out.append({'type': 'Feature', 'geometry': {'type': 'Polygon', 'coordinates': [ring]},
                        'properties': {'kind': 'heightmap', 'rows': nh, 'cols': nw, 'row0': 'north', 'col0': 'west',
                                       'z_m': np.round(Z, 3).ravel().tolist(), 'falloff_m': fall,
                                       'footprint_confirmed': False, 'layer': p.get('Layer', 0), 'msfs': raw,
                                       # the terraform line the heightmap belongs to: [lon, lat] from its first point
                                       'line': [[round(b, 9), round(a, 9)] for a, b in f['points']],
                                       'line_width_m': W, 'line_profile': _profile(p.get('LineProfile'))}})
        elif c == 'terraform_line':
            out.append({'type': 'Feature', 'geometry': {'type': 'LineString', 'coordinates': _line_with_z(f)},
                        'properties': {'kind': 'ribbon', 'width_m': float(p.get('LineWidth') or 0), 'falloff_m': fall,
                                       'layer': p.get('Layer', 0), 'msfs': raw}})
    return {'type': 'FeatureCollection', 'schema': 'xptb.authored_ground/1', 'source': 'msfs', 'icao': icao,
            'height_datum': 'msl', 'geoid_undulation_m': None if N is None else round(N, 3), 'features': out}


def write_authored_ground(pkg_dirs, out_path, icao='', log=print, need=None):
    """Decode every BGL of the package(s) and write <pack>/msfs_terrain.geojson, and the same ground as an Ortho4XP patch
    beside it (<ICAO>_msfs.patch.osm, for the owner to copy into a Patches folder); nothing written without terrain."""
    feats = []
    for d in pkg_dirs:
        feats += decode_package(d)
    fc = authored_ground(feats, icao, need=need)
    if not fc['features']:
        return None
    Path(out_path).write_text(json.dumps(fc))
    write_patch_osm(features_to_rings(feats, fc['geoid_undulation_m'], AuthoredGround(fc).core_at),
                    Path(out_path).with_name(f"{icao or 'airport'}_msfs.patch.osm"), icao)
    from collections import Counter
    log(f"MSFS terrain: {dict(Counter(f['properties']['kind'] for f in fc['features']))}, geoid {fc['geoid_undulation_m']} m "
        f"-> {Path(out_path).name}")
    return out_path


class AuthoredGround:
    """Height lookup over the cores of the flatten plates and ribbons (falloff excluded): z_at(lat, lon) -> metres MSL
    or None. Where cores overlap, the higher MSFS layer wins."""

    def __init__(self, fc):
        self.items = []
        for fid, f in enumerate(fc.get('features', [])):
            k = f['properties'].get('kind'); layer = f['properties'].get('layer') or 0
            layer = layer if isinstance(layer, (int, float)) else 0
            if k == 'flatten':
                ring = f['geometry']['coordinates'][0]
                self.items.append(('flatten', layer, np.array(ring, float), float(f['properties']['z_m']), None, fid))
            elif k == 'ribbon':
                c = np.array(f['geometry']['coordinates'], float)
                self.items.append(('ribbon', layer, c, None, float(f['properties'].get('width_m') or 0), fid))
        self.items.sort(key=lambda t: -t[1])

    @classmethod
    def from_package(cls, pkg_dirs):
        feats = []
        for d in pkg_dirs:
            feats += decode_package(d)
        return cls(authored_ground(feats))

    def __bool__(self):
        return bool(self.items)

    def z_at(self, lat, lon):
        c = self.core_at(lat, lon)
        return None if c is None else c[2]

    def core_at(self, lat, lon):
        """(feature index, kind, z MSL) of the core under (lat, lon), or None"""
        for kind, _, g, z, w, fid in self.items:
            if kind == 'flatten':
                bb = g[:, 0].min(), g[:, 0].max(), g[:, 1].min(), g[:, 1].max()
                if not (bb[0] <= lon <= bb[1] and bb[2] <= lat <= bb[3]): continue
                if _inside((lat, lon), [(b, a) for a, b in g[:-1]]): return fid, kind, z
            else:
                fwd, _ = _enu(lat, lon); xy = np.array([fwd(b, a) for a, b in g[:, :2]])
                for i in range(len(xy) - 1):
                    # square caps: the segment extended by W/2 at each end of the line, W wide
                    a, b = xy[i], xy[i + 1]; d = b - a; L = float(np.hypot(*d)) or 1e-9; u = d / L
                    s_ = float(-(a @ u)); off = abs(float(a[0] * u[1] - a[1] * u[0]))
                    lo_ = -w / 2 if i == 0 else 0.0; hi_ = L + w / 2 if i == len(xy) - 2 else L
                    if lo_ <= s_ <= hi_ and off <= w / 2:
                        t = min(max(s_ / L, 0.0), 1.0)
                        return fid, kind, float(g[i, 2] + t * (g[i + 1, 2] - g[i, 2]))
        return None
