"""The trees MSFS grows by itself, for an X-Plane pack (fork; owner 2026-12-20, KPDX without trees along its roads).

MSFS plants trees wherever its satellite pictures show some, so packages ship none: KPDX has two small tree polygons, and only
clears the trees around its terminal. X-Plane's forests are land-use areas and know neither a row along a road nor a tree in a
car park. The trees' places and heights are read from a public map instead, the 1 m canopy height map of Meta and the World
Resources Institute (v1, CC BY 4.0, https://registry.opendata.aws/dataforgood-fb-forests/), and each gets one of X-Plane's own
single trees of that size, as DSF forests in "points" mode.

The map is a set of Mercator GeoTIFFs of 65536 x 65536 bytes, one deflated strip per row, so only the rows of the airport are
fetched (KPDX: 34 MB); the cut-out is kept in the cache. Nothing but the map's tile name and byte ranges is sent."""
import math
import struct
import urllib.request
import zlib
from pathlib import Path

import numpy as np

URL = 'https://dataforgood-fb-data.s3.amazonaws.com/forests/v1/alsgedi_global_v6_float/chm/%s.tif'
N, ZOOM = 65536, 9                                  # pixels of a map tile, its zoom level
EARTH = 6378137.0
PX = 2 * math.pi * EARTH / (2 ** ZOOM * N)          # metres of Mercator per pixel: 1.19
MAX_SPAN = 9000                                     # px (about 7 km at 45 degrees): the most read, around the area's middle
MIN_HEIGHT = 3                                      # m: lower is shrub, or noise of the map
PER_POLYGON, GROUP_M = 200, 400.0                   # trees in one DSF polygon, and the ground it covers
POINTS_MODE = 2 * 256 + 255                         # DSF forest parameter: fill mode "points", full density

# X-Plane's single trees by the height they are drawn with: (under this many metres, broadleaf, conifer)
_B, _C = 'lib/vegetation/trees/deciduous/%s.for', 'lib/vegetation/trees/coniferous/%s.for'
SIZES = ((7.5, ('maple_small', 'black_locust_small'), ('fir_small', 'spruce_small')),
         (13.0, ('maple_medium', 'elm_medium', 'birch_medium', 'red_oak_medium'), ('fir_medium', 'spruce_medium', 'pine_medium')),
         (20.0, ('maple_big', 'elm_big', 'birch_big', 'oak_big'), ('fir_big', 'spruce_big', 'pine_big')),
         (1e9, ('elm_tall', 'oak_tall', 'birch_tall'), ('fir_tall', 'spruce_tall', 'pine_tall')))


def gx(lon):
    return (math.radians(lon) * EARTH + math.pi * EARTH) / PX


def gy(lat):
    return (math.pi * EARTH - math.asinh(math.tan(math.radians(lat))) * EARTH) / PX


def latlon(x, y):
    m = math.pi - y * PX / EARTH
    return math.degrees(math.atan(math.sinh(m))), math.degrees(x * PX / EARTH - math.pi)


def _get(url, start, size):
    req = urllib.request.Request(url, headers={'Range': f'bytes={start}-{start + size - 1}'})
    with urllib.request.urlopen(req, timeout=60) as r:
        data = r.read(size + 1)
    if len(data) != size:
        raise OSError(f'{len(data)} bytes instead of {size}')
    return data


def quadkey(tx, ty):
    return ''.join(str(((tx >> i) & 1) + 2 * ((ty >> i) & 1)) for i in range(ZOOM - 1, -1, -1))


def _strips(url, a, b, get):
    """rows a..b-1 of a map tile, undone to bytes (TIFF predictor 2: each byte is the difference from the one before)"""
    head = get(url, 0, 4096)
    if head[:4] != b'II+\0':
        raise ValueError('not the expected BigTIFF')
    ifd, = struct.unpack_from('<Q', head, 8)
    count, = struct.unpack_from('<Q', head, ifd)
    tags = {}
    for i in range(count):
        t, _k, c = struct.unpack_from('<HHQ', head, ifd + 8 + 20 * i)
        tags[t] = c, struct.unpack_from('<Q', head, ifd + 20 + 20 * i)[0]
    if tags[256][1] != N or tags[273][0] != N or tags[259][1] != 8 or tags[317][1] != 2:
        raise ValueError('the map tile has another layout')
    n = b - a
    at = struct.unpack(f'<{n}Q', get(url, tags[273][1] + 8 * a, 8 * n))
    size = struct.unpack(f'<{n}Q', get(url, tags[279][1] + 8 * a, 8 * n))
    start, end = min(at), max(o + s for o, s in zip(at, size))
    if end - start > 400_000_000:
        raise ValueError('rows of the map tile lie too far apart')
    blob = b''.join(get(url, k, min(16 << 20, end - k)) for k in range(start, end, 16 << 20))
    for o, s in zip(at, size):
        row = np.frombuffer(zlib.decompress(blob[o - start:o - start + s]), np.uint8)
        yield np.cumsum(row, dtype=np.uint8)


def heights(x0, y0, x1, y1, cache=None, get=_get):
    """canopy height in metres (uint8) of a window in map pixels"""
    path = Path(cache) / f'canopy_v1_{x0}_{y0}_{x1}_{y1}.npz' if cache else None
    if path and path.is_file():
        try:
            return np.load(path)['h']
        except Exception:
            pass
    out = np.zeros((y1 - y0, x1 - x0), np.uint8)
    for ty in range(y0 // N, (y1 - 1) // N + 1):
        a, b = max(y0 - ty * N, 0), min(y1 - ty * N, N)
        for tx in range(x0 // N, (x1 - 1) // N + 1):
            c, d = max(x0 - tx * N, 0), min(x1 - tx * N, N)
            for i, row in enumerate(_strips(URL % quadkey(tx, ty), a, b, get)):
                out[ty * N + a + i - y0, tx * N + c - x0:tx * N + d - x0] = row[c:d]
    if path:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix('.tmp.npz')
        np.savez_compressed(tmp, h=out)
        tmp.replace(path)
    return out


def _fill_rects(mask, rects, x0, y0, value):
    for r in rects:
        a, b = int(math.floor(gy(r['north']) - y0)), int(math.ceil(gy(r['south']) - y0))
        c, d = int(math.floor(gx(r['west']) - x0)), int(math.ceil(gx(r['east']) - x0))
        mask[max(a, 0):max(b, 0), max(c, 0):max(d, 0)] = value


def _fill_rings(mask, rings, x0, y0, value):
    from PIL import Image, ImageDraw
    im = Image.new('1', mask.shape[::-1])
    d = ImageDraw.Draw(im)
    for ring in rings:
        if len(ring) >= 3:
            d.polygon([(gx(lo) - x0, gy(la) - y0) for la, lo in ring], fill=1)
    mask[np.asarray(im, bool)] = value


def tops(h, ground_px):
    """[(row, col, height)] of single trees: the highest points first, none nearer another than its crown allows.
    ground_px: metres on the ground per pixel"""
    big = np.pad(h, 2)
    peak = h >= MIN_HEIGHT
    for dy in range(-2, 3):
        for dx in range(-2, 3):
            peak &= h >= big[2 + dy:2 + dy + h.shape[0], 2 + dx:2 + dx + h.shape[1]]
    rows, cols = np.nonzero(peak)
    z = h[rows, cols]
    order = np.lexsort(((cols * 7919 + rows * 104729) % 65537, -z.astype(int)))      # equal heights in a scattered order
    free = np.ones(h.shape, bool)
    discs, out = {}, []
    for r, c, v in zip(rows[order].tolist(), cols[order].tolist(), z[order].tolist()):
        if not free[r, c]:
            continue
        out.append((r, c, v))
        if v not in discs:
            k = max(1, int(round(min(9.0, 3.0 + 0.3 * v) / ground_px)))
            yy, xx = np.mgrid[-k:k + 1, -k:k + 1]
            discs[v] = k, yy * yy + xx * xx <= k * k
        k, disc = discs[v]
        a, b, e, f = max(r - k, 0), min(r + k + 1, h.shape[0]), max(c - k, 0), min(c + k + 1, h.shape[1])
        free[a:b, e:f] &= ~disc[a - r + k:b - r + k, e - c + k:f - c + k]
    return out


def conifer_share(near):
    """the part of conifers among the mapped trees: half of what it is in the forests X-Plane's default scenery plants nearby
    ({forest path: count}), since the trees along an airport's roads and car parks are mostly broadleaf"""
    n = {k: sum(v for p, v in near.items() if f'/{k}_' in p) for k in ('coni', 'broad', 'mixed')}
    total = sum(n.values())
    return 0.2 if not total else (n['coni'] + n['mixed'] / 2) / total / 2


def tree(height, share, dice):
    """library path of the single tree for a height; dice: any whole number"""
    for under, broad, coni in SIZES:
        if height < under:
            break
    kind, names = (_C, coni) if dice % 1000 < share * 1000 else (_B, broad)
    return kind % names[dice // 1000 % len(names)]


def plant(area, blocked, cleared, near, climate_forest, cache=None, get=_get):
    """[(forest path, DSF parameter, [(lat, lon), ...])] of the mapped trees.
    area, blocked: rectangles (west, east, south, north) where trees may and may not stand; cleared: rings of (lat, lon) the
    package keeps free; near: {default forest: count}; climate_forest: the forest used where X-Plane has no single trees of the
    climate (hot and tropical), or None"""
    if not area:
        return []
    x0, x1 = int(gx(min(r['west'] for r in area))), int(gx(max(r['east'] for r in area))) + 1
    y0, y1 = int(gy(max(r['north'] for r in area))), int(gy(min(r['south'] for r in area))) + 1
    mx = float(np.median([gx((r['west'] + r['east']) / 2) for r in area]))
    my = float(np.median([gy((r['south'] + r['north']) / 2) for r in area]))
    if x1 - x0 > MAX_SPAN:
        x0, x1 = max(x0, int(mx) - MAX_SPAN // 2), min(x1, int(mx) + MAX_SPAN // 2)
    if y1 - y0 > MAX_SPAN:
        y0, y1 = max(y0, int(my) - MAX_SPAN // 2), min(y1, int(my) + MAX_SPAN // 2)
    h = heights(x0, y0, x1, y1, cache, get)
    ok = np.zeros(h.shape, bool)
    _fill_rects(ok, area, x0, y0, True)
    _fill_rects(ok, blocked, x0, y0, False)
    _fill_rings(ok, cleared, x0, y0, False)
    ground = PX * math.cos(math.radians(latlon(x0, (y0 + y1) / 2)[0]))
    share, groups = conifer_share(near), {}
    cell = GROUP_M / ground
    for r, c, v in tops(np.where(ok, h, 0), ground):
        dice = (r * 73856093 ^ c * 19349663) & 0x7fffffff
        la, lo = latlon(x0 + c + 0.5, y0 + r + 0.5)
        key = climate_forest or tree(v, share, dice), math.floor(la), math.floor(lo), int(r // cell), int(c // cell)
        groups.setdefault(key, []).append((la, lo))
    return [(k[0], POINTS_MODE, pts[i:i + PER_POLYGON]) for k, pts in sorted(groups.items())
            for i in range(0, len(pts), PER_POLYGON)]
