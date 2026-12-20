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


def decode(bgl_path, unit_bits=None):
    """[{kind: 'polygon'|'line', props: {name: value}, heights: [m MSL], points: [(lat, lon)],
    bits: the record's bits per coordinate}]. A file whose records all have 16 bits or fewer (KPDX, LIRF, LPPT, EFHK, LSGG, KMSP)
    counts in 1/2^15 of the cell, the others (KPHX, KDFW) in 1/2^23: read at 23, the first kind collapses into the cell's corner.
    unit_bits None picks by that."""
    if unit_bits is None:
        out = decode(bgl_path, 23)
        return decode(bgl_path, 15) if out and max(f['bits'] for f in out) <= 16 else out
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


def decode_package(pkg_dir, unit_bits=None):
    feats = []
    for f in sorted(Path(pkg_dir).rglob('*')):
        if f.suffix.lower() == '.bgl':
            try:
                feats += decode(f, unit_bits)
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
    """N (ellipsoid - MSL). Heightmaps are ellipsoid heights, flatten polygons MSL. A heightmap's line carries MSL heights of its own
    at most airports: N = the grid's ends minus the line's (KDFW -26.7, LIRF 48.3, LPPT 54.2). Where the line repeats the grid's
    (LSGG), N = the heightmap's most common height (its untouched ground) minus the height of the flatten polygon nearest it."""
    ends = []
    for f in feats:
        if isinstance(f['props'].get('Heightmap'), (bytes, bytearray)) and len(f['heights']) > 1:
            z = heightmap(f['props']['Heightmap']); c = z.shape[1] // 2
            ends += [z[0, c] - f['heights'][0], z[-1, c] - f['heights'][-1]]
    if ends and abs(np.median(ends)) > 2.0:
        return float(np.median(ends))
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


def _layer(p):
    """A record's Layer. Signed: the package stores -1 and -2 as 4294967295 and 4294967294 (KDFW's terminal plates), which are
    under layer 0, not over everything."""
    v = p.get('Layer', 0)
    return v - 2 ** 32 if isinstance(v, int) and v >= 2 ** 31 else v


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
                     'layer': _layer(p), 'msfs': raw}
            if need is not None:
                rings = []
                for r in need.get(len(out), []):
                    rr = [[round(lo, 9), round(la, 9)] for la, lo in r]; rr.append(rr[0]); rings.append([rr])
                props['need'] = {'type': 'MultiPolygon', 'coordinates': rings}
                props['need_margin_m'] = 0.0
            out.append({'type': 'Feature', 'geometry': {'type': 'Polygon', 'coordinates': [ring]}, 'properties': props})
        elif c == 'terraform_line' and isinstance(p.get('Heightmap'), (bytes, bytearray)):
            if N is None: continue
            # the grid lies along its line: rows from the first point to the last, columns from left to right over the width
            # (81 of 82 grids at LPPT have the line's proportions; neighbours agree within 0.05 m there, 0.01 m at LIRF)
            Z = heightmap(p['Heightmap']) - N; nh, nw = Z.shape; W = float(p.get('LineWidth') or 0)
            fwd, inv = _enu(*f['points'][0]); a, b = np.zeros(2), np.array(fwd(*f['points'][-1])); d = b - a
            if np.hypot(*d) < 1.0 or W < 1.0: continue
            r = np.array([d[1], -d[0]]) / np.hypot(*d) * W / 2
            corners = [inv(*q) for q in (a - r, a + r, b + r, b - r)]
            ring = [[round(o, 9), round(q, 9)] for q, o in corners]; ring.append(ring[0])
            out.append({'type': 'Feature', 'geometry': {'type': 'Polygon', 'coordinates': [ring]},
                        'properties': {'kind': 'heightmap', 'rows': nh, 'cols': nw, 'row0': 'line start', 'col0': 'left of the line',
                                       'z_m': np.round(Z, 3).ravel().tolist(), 'falloff_m': fall,
                                       'footprint_confirmed': True, 'layer': _layer(p), 'msfs': raw,
                                       # the terraform line the heightmap belongs to: [lon, lat] from its first point
                                       'line': [[round(b, 9), round(a, 9)] for a, b in f['points']],
                                       'line_width_m': W, 'line_profile': _profile(p.get('LineProfile'))}})
        elif c == 'terraform_line':
            out.append({'type': 'Feature', 'geometry': {'type': 'LineString', 'coordinates': _line_with_z(f)},
                        'properties': {'kind': 'ribbon', 'width_m': float(p.get('LineWidth') or 0), 'falloff_m': fall,
                                       'layer': _layer(p), 'msfs': raw}})
    return {'type': 'FeatureCollection', 'schema': 'xptb.authored_ground/1', 'source': 'msfs', 'icao': icao,
            'height_datum': 'msl', 'geoid_undulation_m': None if N is None else round(N, 3), 'features': out}


OPEN_CUTS = False   # owner 2026-12-20: the author's layers as MSFS draws them. KDFW's covered road (32.88505, -97.04126) was our
                    # own square strip ends over it, not the package's


def write_authored_ground(pkg_dirs, out_path, icao='', log=print, need=None, objects=None, keep=None):
    """Decode every BGL of the package(s) and write <pack>/msfs_terrain.geojson, and the same ground as an Ortho4XP patch
    beside it (<ICAO>_msfs.patch.osm, for the owner to copy into a Patches folder); nothing written without terrain.
    objects: (models, gates) of msfs_patch.ground: the patch then keeps only the ground they stand on. Returns that ground as
    f(lat, lon) -> bool, or None. keep: a dict that gets the ground itself as 'fc' and what objects stand on as 'kept' (terrain_write)."""
    feats = []
    for d in pkg_dirs:
        feats += decode_package(d)
    fc = authored_ground(feats, icao, need=need)
    if not fc['features']:
        return None
    inside = None
    try:
        import msfs_patch
        if objects is not None and OPEN_CUTS:
            cuts = msfs_patch.open_cuts(fc, objects[0])
            if cuts:
                log(f"MSFS terrain: {len(cuts)} cutting(s) under bridges that the package's own layers cover, opened")
    except Exception as e:
        log(f"(couldn't look for covered cuttings: {e})")
    if keep is not None:
        keep['fc'] = fc
    Path(out_path).write_text(json.dumps(fc))
    try:
        import msfs_patch
        kept = None
        if objects is not None:
            kept, inside = msfs_patch.object_ground(fc, *objects)
            if keep is not None:
                keep['kept'] = kept
        msfs_patch.write(fc, Path(out_path).with_name(f"{icao or 'airport'}_msfs.patch.osm"), icao, kept)
    except Exception as e:
        log(f"(couldn't write the Ortho4XP patch: {e})")
    from collections import Counter
    log(f"MSFS terrain: {dict(Counter(f['properties']['kind'] for f in fc['features']))}, geoid {fc['geoid_undulation_m']} m "
        f"-> {Path(out_path).name}")
    return inside


class AuthoredGround:
    """Height lookup over the cores of the flatten plates and ribbons (falloff excluded): z_at(lat, lon) -> metres MSL
    or None. Where cores overlap, the higher MSFS layer wins."""

    def __init__(self, fc):
        self.items = []; self.fc = fc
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
        self.hits = 0                                        # placements found on a core (count_hits)

    def count_hits(self, places):
        self.hits = sum(self.core_at(la, lo) is not None for la, lo in places)
        return self.hits

    @classmethod
    def from_package(cls, pkg_dirs):
        """For the objects' heights. Read at 1/2^23 for every package: where the records count in 1/2^15 (LSGG, LPPT, KPDX, LIRF)
        no object lies on a core then, and it keeps its height over the ground, which is right with and without the author's
        ground in the terrain. MSL heights there would be up to 4 m under X-Plane's own ground (LSGG, 578 places)."""
        feats = []
        for d in pkg_dirs:
            feats += decode_package(d, 23)
        return cls(authored_ground(feats))

    def __bool__(self):
        return bool(self.items)

    def z_at(self, lat, lon):
        c = self.core_at(lat, lon)
        return None if c is None else c[2]

    def under(self, p, lat, lon, agl=0.0, terrain=None):
        """The (core, kind, z) a placement's height above ground counts from, or None to leave it over its own ground. Its own
        origin's core (lat, lon is where the converted object stands, which moves with its recentred geometry); for a model
        attached to a container, the ground under the container. Where the author shaped none there, terrain(lat, lon) gives
        it, for models well above the ground: KDFW's terminals hang from one point between the concourses, and over their own
        ground each corridor missed its jetway. Models on the ground stay on their own."""
        if 'ground_z' in p:                                  # solved from the model itself (msfs_patch.Seats)
            return None, 'seated', p['ground_z']
        if 'ground_lat' not in p:
            a, o = p.get('lat', lat), p.get('lon', lon); c = self.core_at(a, o)
            if c is None and agl >= self.RAISED_M and terrain is not None and self.shaped:
                # one model raised over its origin is one height, also where it was split and its pieces stand elsewhere:
                # KDFW's road bridges, a model of 2.5 km in 66 pieces, broke up by 7 m
                z = terrain(a, o)
                if z is not None:
                    return None, 'terrain', z
            return c or self.core_at(lat, lon)
        a, o = p['ground_lat'], p['ground_lon']
        c = self.core_at(a, o)
        own = self.core_at(lat, lon)
        if c is not None and (own is not None or agl >= self.RAISED_M):
            return c
        if agl >= self.RAISED_M and terrain is not None and self.shaped:
            z = terrain(a, o)
            if z is not None:
                return None, 'terrain', z
        return own

    RAISED_M = 1.0

    @property
    def shaped(self):
        """Whether the cores lie where the placements are (they do not where the records count in 1/2^15, see from_package)."""
        return self.hits > 0

    def core_at(self, lat, lon):
        """(feature index, kind, z MSL) of the core under (lat, lon), or None"""
        for kind, _, g, z, w, fid in self.items:
            if kind == 'flatten':
                bb = g[:, 0].min(), g[:, 0].max(), g[:, 1].min(), g[:, 1].max()
                if not (bb[0] <= lon <= bb[1] and bb[2] <= lat <= bb[3]): continue
                if _inside((lat, lon), [(b, a) for a, b in g[:-1]]): return fid, kind, z
            else:
                fwd, _ = _enu(lat, lon); xy = np.array([fwd(b, a) for a, b in g[:, :2]])
                cap = 0.0                                   # the author's line ends where it ends (owner 2026-12-20)
                for i in range(len(xy) - 1):
                    # the segment, W wide; nothing past its ends
                    a, b = xy[i], xy[i + 1]; d = b - a; L = float(np.hypot(*d)) or 1e-9; u = d / L
                    s_ = float(-(a @ u)); off = abs(float(a[0] * u[1] - a[1] * u[0]))
                    lo_ = -cap if i == 0 else 0.0; hi_ = L + cap if i == len(xy) - 2 else L
                    if lo_ <= s_ <= hi_ and off <= w / 2:
                        t = min(max(s_ / L, 0.0), 1.0)
                        return fid, kind, float(g[i, 2] + t * (g[i + 1, 2] - g[i, 2]))
        return None
