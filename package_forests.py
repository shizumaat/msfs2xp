"""The trees a package plants, as X-Plane forests (fork option package_trees; owner 2026-12-19).

MSFS authors plant trees with polygons that set the vegetation's density, scale and biome (terrain vector records). Each
becomes a DSF forest polygon of the same outline and density. The species are X-Plane's own for the place: the forests its
default scenery plants nearby; a biome the author names (conifers, scrub...) picks the kind, the neighbourhood the climate.
Polygons that clear vegetation clear X-Plane's forests too, as do the planted ones, so the author's trees replace what
stood there. Single modelled trees inside a package's buildings stay part of the building."""
import math
import re
from pathlib import Path

import geo_transform
import msfs_terraform

FULL_DENSITY = 31                 # SDK: VegetationDensity 31 is 100 %, 0 none, 62 twice as many
CLIMATE = re.compile(r'_((?:vcld|cld|tmp|wrm|hot|vhot)_(?:dry|sdry|wet|rain))\.for$')
KINDS = (('shrb', r'scrub|shrub|chaparral|moor|steppe|tundra|desert|mineral|grass'), ('coni', r'conifer|cedrus|taiga|boreal|pine'),
         ('mixed', r'mixed'), ('broad', r'deciduous|eucalyptus|evergreen|cherry|riviera|forest'))
PALMS = 'lib/g8/palms.for'
MIN_M2 = 4.0


def area_m2(points):
    la0, lo0 = points[0]
    m_lat, m_lon = geo_transform.metres_per_degree(la0)
    q = [((lo - lo0) * m_lon, (la - la0) * m_lat) for la, lo in points]
    return abs(sum(q[i - 1][0] * q[i][1] - q[i][0] * q[i - 1][1] for i in range(len(q)))) / 2


def _layer(f):
    v = f['props'].get('Layer', 0)
    return v if isinstance(v, (int, float)) else 0


def polygons(pkg):
    """(planted, cleared): the package's vegetation polygons, trees an upper layer clears left out"""
    planted, cleared = [], []
    for bgl in sorted(p for p in Path(pkg).rglob('*') if p.suffix.lower() == '.bgl'):
        try:
            feats = msfs_terraform.decode(bgl)
            if feats and max(f['bits'] for f in feats) <= 16:
                feats = msfs_terraform.decode(bgl, unit_bits=15)     # 16-bit coordinates count 1/32768 of the cell
        except Exception:
            continue
        for f in feats:
            p = f['props']
            if f['kind'] != 'polygon' or len(f['points']) < 3 or not {'VegetationDensity', 'VegetationScale'} & set(p):
                continue
            (planted if p.get('VegetationDensity', FULL_DENSITY) and p.get('VegetationScale', 127) else cleared).append(f)
    keep = []
    for f in planted:
        c = tuple(sum(v) / len(v) for v in zip(*f['points']))
        if area_m2(f['points']) >= MIN_M2 and not any(
                _layer(g) > _layer(f) and msfs_terraform._inside(c, g['points']) for g in cleared):
            keep.append(f)
    return keep, cleared


def species(biome, near):
    """the X-Plane forest for a biome, given {forest path: count} of the default scenery nearby"""
    local = [n for n, _ in sorted(near.items(), key=lambda kv: -kv[1])]
    woods = [n for n in local if re.search(r'/(broad|coni|mixed)_', n)]
    climate = next((m[1] for m in map(CLIMATE.search, woods + local) if m), 'tmp_wet')
    b = (biome or '').lower()
    if re.search(r'palm|date_tree', b):
        return PALMS
    for kind, rx in KINDS:
        if b and re.search(rx, b):
            return f'lib/g8/{kind}_{climate}.for'
    return woods[0] if woods else f'lib/g8/mixed_{climate}.for'


def forests(planted, near):
    """[(forest path, density 1-255, [(lat, lon), ...])]"""
    out = []
    for f in planted:
        p, pts = f['props'], list(f['points'])
        if pts[0] == pts[-1]:
            pts.pop()
        if len(pts) < 3:
            continue
        la0, lo0 = pts[0]
        if sum((b[1] - lo0) * (c[0] - la0) - (c[1] - lo0) * (b[0] - la0) for b, c in zip(pts, pts[1:] + pts[:1])) < 0:
            pts.reverse()                                        # DSF outer rings run counter-clockwise
        dens = min(1.0, p.get('VegetationDensity', FULL_DENSITY) / FULL_DENSITY)
        biome = p.get('BiomeName')
        out.append((species(biome if isinstance(biome, str) else '', near), max(1, round(255 * dens)), pts))
    return out


def by_tile(items):
    out = {}
    for it in items:
        la, lo = it[2][0]
        out.setdefault((math.floor(la), math.floor(lo)), []).append(it)
    return out
