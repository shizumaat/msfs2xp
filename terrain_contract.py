"""msfs_terrain.geojson, schema 2: what XPTerrainBuilder needs to grade an airport around a converted package (owner 2026-12-20).

The converter decides every object's place; XPTerrainBuilder moves each structure (a building complex with its ground, cuts and
bridges) up or down by ONE height, the one that needs the least grade to the runways, and grades the pavement in between. So the file
says what belongs together, which ground it needs, and where pavement has to meet it. No falloffs, no slopes between shapes.

A GeoJSON FeatureCollection; coordinates are [lon, lat] or [lon, lat, metres MSL]. Top level:
  schema      SCHEMA
  icao        str
  structures  [{id: int, name: str}]
  converter   the msfs2xp commit that wrote it
  objects     {DSF file, relative to the pack: {sha256, rows, msl_rows, agp, facades, fixed: {structure id: [[first, last], ...]}}}
              rows: how many OBJECT, OBJECT_AGL and OBJECT_MSL lines DSFTool's dump of it has; a row is its 0-based place among them.
              msl_rows: its OBJECT_MSL rows;
              agp, facades: how many of its rows are .agp and how many facades it has, all of them on the drawn terrain.
              fixed: every OBJECT_MSL row, once; they move with their structure, which always has ground. All others follow the drawn terrain. No row is left to
              XPTerrainBuilder to place.
              stated_over_ground: {row: metres}, for each fixed row whose height the package gives over the ground: its own number, often 0 (for a model attached to
              a container the container's and its offset in it, together). height_unstated: [row], where the package says nothing. Any other fixed row is given in MSL
Every feature has properties.kind and properties.structure (an id):
  pad      Polygon, z: the ground under buildings; null where the package has none and nothing on
           it has a fixed height: XPTerrainBuilder picks the level. z_from: how a level the package does not give was found: 'joints'
           (floors shared with objects of fixed height), 'beside' (the ground next to it) or 'terrain' (X-Plane's)
  floor    Polygon with heights: a road or rail bed in a cut or tunnel, a ramp. A height at each of its points, as the author's strip has them (owner 2026-12-20: no plane)
           source: 'model' on a floor taken from a model that is itself the ground (terraces, terrain_models.py) where the author shaped
           none. Each may be left out, where the elevation data already shows that ground: no other feature and no object needs it, it
           touches no other ground, and is on no runway or taxi route, though it may lie on what apt.dat calls an apron
           (KMRY's outline takes in the hillside): there it counts, not the pavement. What is between two of them is a terrace's wall
  wall     LineString with the heights of its top; foot: [height at each point]; low: 'left' or 'right' of the line; thickness_m;
           flush: the top meets pavement and takes that pavement's height
           source: 'model' on a retaining wall a terrace model draws (terrain_models.walls): foot is how deep it is drawn, under
           the ground (KMRY: lower than the next wall's top), low_surface the ground the model draws on its low side beside each stretch of the line, or null. Nothing else in this file refers to it
  portal   LineString with the floor's heights, on the edge of what a floor goes under; roof: its underside, [height at each point]
  deck     Polygon with the heights of the surface a bridge carries, at each corner; under: [height at each point]. Never ground
           source: 'derived' on the surface of a road or ramp the objects draw off the author's ground, as it is seen from above: ground filled in
           there stays under `under`, the lowest height near each point. of: its structure in msfs_structures.json (structures.py), zero: that
           structure's zero as the DSFs draw it; they move with it. No bridge over pavement, and nothing else in this file refers to them
  contact  LineString with heights, where pavement outside meets the structure; meets: 'airside' or 'road'.
           No two airside contacts of a structure differ by more than SLOPE of their distance: what lies beside pavement at another
           level has a wall there
Pads and floors never overlap, and stay off taxiways, aprons and runways except under a deck or inside a building's walls (packages
draw the apron on under those: there the pad counts, not the pavement).
With all the author's ground as one unit (the converter's first version) pads and floors also lie under the aprons and taxiways the
package shaped, never on runways: the pavement the file then names as airside is what lies outside the author's ground.

What the converter writes now (owner 2026-12-21): 'content': 'author', terrain_patch.py. Only pads and floors, all of one structure, 'source': 'author' on
the author's own (runways and taxiways too) and 'model' on terraces. The top-level lists model_outlines, pavement and paths (terrain_patch.pavement) are no ground and have no heights. So have runways, taxi_routes and stands
(terrain_patch.sizes): the aircraft size of each and where it came from. The other kinds are of terrain_write.build, which is no longer called."""
import hashlib
import math
from pathlib import Path

import numpy as np
import shapely
from shapely.geometry import LineString, Polygon

SCHEMA = 'xptb.authored_ground/2'
AUTHOR = 'author'      # doc['content']: only the author's shapes (terrain_patch.py). Where two meet at two heights the author has a step there, and no wall says so
GROUND = ('pad', 'floor')
PLANAR = False          # floors may slope and bend: each point has its own height
SHAPES = {'pad': 'Polygon', 'floor': 'Polygon', 'deck': 'Polygon', 'wall': 'LineString', 'portal': 'LineString', 'contact': 'LineString'}
OVERLAP_M2, STEP_M, NEAR_M, SLOPE, THIN_M, AWAY_M = 0.5, 0.05, 0.6, 0.015, 0.1, 5.0
THINNED_M = 0.06      # two outlines that meet are each within 0.03 m of their ground (msfs_patch.LINE_TOL_M)
TOUCH_M, TOUCH_DZ = 0.05, 0.5     # a contact this near ground more than this above or below its height touches a drop


def _points(f):
    c = f['geometry']['coordinates']
    return c[0] if f['geometry']['type'] == 'Polygon' else c


def metres(doc):
    lon, lat = _points(doc['features'][0])[0][:2]
    k = np.array([111412.84 * math.cos(math.radians(lat)), 111132.954 - 559.822 * math.cos(2 * math.radians(lat))])
    return lambda q: (np.asarray(q, float)[:, :2] - [lon, lat]) * k


def _heights(f):
    """a feature's heights at its points, None where it has none"""
    p = f['properties']; c = _points(f)
    if p['kind'] == 'pad':
        return None if p.get('z') is None else [p['z']] * len(c)
    return [q[2] for q in c] if all(len(q) == 3 for q in c) else None


def _along(line, z, q):
    """the heights at points q (metres) of a line with a height at each point"""
    s = np.r_[0, np.cumsum(np.hypot(*np.diff(line, axis=0).T))]
    return np.interp(shapely.line_locate_point(LineString(line), shapely.points(q)), s, z)


def _height(xy, z, q):
    """The height at q of ground whose points xy carry heights z, each point its own (floors need not be planar): from the triangle
    of xy round q, else the nearest point's"""
    xy = np.asarray(xy, float)[:len(z)]; tris = shapely.get_parts(shapely.delaunay_triangles(shapely.multipoints(xy)))
    for t in tris:
        if t.covers(shapely.Point(q)):
            c = np.array(t.exterior.coords)[:3]; k = [int(np.argmin(np.hypot(*(xy - p).T))) for p in c]
            m = np.column_stack([c[1] - c[0], c[2] - c[0]])
            try:
                u, v = np.linalg.solve(m, q - c[0])
            except np.linalg.LinAlgError:
                break
            return float(z[k[0]] + u * (z[k[1]] - z[k[0]]) + v * (z[k[2]] - z[k[0]]))
    return float(z[int(np.argmin(np.hypot(*(xy - q).T)))])


def outside(name, text):
    """What stands outside its tile, as sentences: other tools drop such a row when they write the DSF again (KPHX, 2026-12-21).
    name: the DSF's path; text: the lines of DSFTool's text of it"""
    tile = Path(name).stem; la, lo = int(tile[:3]), int(tile[3:]); defs, bad, row = [], [], 0
    for line in text:
        w = line.split(None, 1)
        if not w:
            continue
        if w[0] == 'OBJECT_DEF':
            defs.append(w[1].strip())
        elif w[0] in ('OBJECT', 'OBJECT_AGL', 'OBJECT_MSL'):
            k, x, y = w[1].split()[:3]
            if not (lo <= float(x) <= lo + 1 and la <= float(y) <= la + 1):
                bad.append(f'{name}: row {row} ({defs[int(k)]}) stands at {y}, {x}, outside the tile')
            row += 1
    return bad


def check(doc, pack=None, airside=None, routes=None):
    """What is wrong with a file, as sentences; [] when nothing is. pack: the folder, to compare the DSFs; airside: the pavement
    pads and floors must stay off, as a shapely geometry in metres(doc);
    routes: the taxi routes, as lines, which cross a floor only on a deck."""
    bad = []
    if doc.get('schema') != SCHEMA:
        return [f"the schema is {doc.get('schema')!r}, not {SCHEMA!r}"]
    ids = [s['id'] for s in doc.get('structures', [])]
    if len(set(ids)) != len(ids):
        bad.append('two structures have the same id')
    for name, d in doc.get('objects', {}).items():
        rows = sorted((a, b, k) for k, runs in d['fixed'].items() for a, b in runs); last = -1
        for a, b, k in rows:
            if int(k) not in ids:
                bad.append(f'{name}: rows {a}-{b} belong to structure {k}, which is not there')
            if a <= last or b < a or b >= d['rows']:
                bad.append(f'{name}: rows {a}-{b} are listed twice or not in the file')
            last = max(last, b)
        if len(rows) and sum(b - a + 1 for a, b, _ in rows) != d.get('msl_rows') or not rows and d.get('msl_rows'):
            bad.append(f"{name}: {d.get('msl_rows')} OBJECT_MSL rows, but {sum(b - a + 1 for a, b, _ in rows)} in structures")
        if 'stated_over_ground' in d:
            over = {int(n): v for n, v in d['stated_over_ground'].items()}; no = list(d.get('height_unstated', ())); runs = [(a, b) for a, b, _ in rows]
            for n in [*over, *no]:
                if not any(a <= n <= b for a, b in runs):
                    bad.append(f'{name}: row {n} has a stated height but is not fixed')
            if set(over) & set(no) or len(set(no)) != len(no):
                bad.append(f'{name}: a row of height_unstated is listed twice')
            if not all(isinstance(v, (int, float)) and math.isfinite(v) for v in over.values()):
                bad.append(f'{name}: a stated height is no number')
        if pack is not None:
            p = Path(pack) / name
            if not p.is_file() or hashlib.sha256(p.read_bytes()).hexdigest() != d['sha256']:
                bad.append(f'{name} is not the file this was written for')
    if not doc.get('features'):
        return bad
    level = {}
    for f in doc['features']:
        p = f['properties']
        if p.get('kind') in GROUND and 'source' not in p:
            level.setdefault(p.get('structure'), []).append(p['kind'] == 'pad' and p.get('z') is None)
    for k in sorted({int(k) for d in doc.get('objects', {}).values() for k in d['fixed']}):
        if any(level.get(k, ())):                                     # one without ground of the author's stands as msfs_structures.json says
            bad.append(f'structure {k} has objects of fixed height and a pad without one')
    to_m = metres(doc); ground, lines, decks = [], {'wall': [], 'contact': [], 'portal': []}, []
    for n, f in enumerate(doc['features']):
        p = f['properties']; kind = p.get('kind'); what = f'feature {n} ({kind})'
        if SHAPES.get(kind) != f['geometry']['type']:
            bad.append(f"{what}: {f['geometry']['type']} is not its shape"); continue
        if p.get('structure') not in ids:
            bad.append(f"{what}: structure {p.get('structure')} is not there")
        z = _heights(f); xy = to_m(_points(f)); free = kind == 'pad' and p.get('z') is None
        if (z is None and not free) or (z is not None and not np.isfinite(z).all()):
            bad.append(f'{what}: no heights'); continue
        extra = {'wall': 'foot', 'portal': 'roof', 'deck': 'under'}.get(kind)
        if extra and (len(p.get(extra) or []) != len(xy) or (np.sign(np.array(z) - p[extra]) == (1 if kind == 'portal' else -1)).any()):
            bad.append(f"{what}: '{extra}' needs a height at each point, on the right side of the line's own"); continue
        if kind == 'wall' and (p.get('low') not in ('left', 'right') or not p.get('thickness_m', 0) >= THIN_M):
            bad.append(f'{what}: which side is low, and how thick it is'); continue
        if 'source' in p and (kind, p['source']) not in (('floor', 'model'), ('wall', 'model'), ('deck', 'derived'), ('pad', 'author'), ('floor', 'author')):
            bad.append(f"{what}: source {p['source']!r}"); continue
        if kind == 'contact' and p.get('meets') not in ('airside', 'road'):
            bad.append(f"{what}: what it meets"); continue
        if f['geometry']['type'] == 'Polygon':
            g = Polygon(xy)
            if not g.is_valid or f['geometry']['coordinates'][1:]:
                bad.append(f'{what}: the outline crosses itself or has holes'); continue
            if kind == 'deck' and 'source' in p:                   # a road's surface, no bridge of the author's ground: nothing rests on it here
                continue
            if kind == 'floor' and PLANAR:
                a = np.column_stack([xy - xy.mean(0), np.ones(len(xy))]); out = np.abs(a @ np.linalg.lstsq(a, np.array(z), rcond=None)[0] - z).max()
                if out > STEP_M:
                    bad.append(f'{what}: its corners are {out:.2f} m off one plane')
            (ground if kind in GROUND else decks).append((n, p['structure'], g, xy, z))
        elif 'source' not in p:                                    # a terrace model's own wall may stand where no ground of the file ends
            lines[kind].append((n, p['structure'], LineString(xy), xy, z))
    cover = shapely.union_all([d[2] for d in decks]) if decks else Polygon()
    walls = shapely.union_all([w[2].buffer(NEAR_M + doc['features'][w[0]]['properties']['thickness_m']) for w in lines['wall']]) if lines['wall'] else Polygon()
    tree = shapely.STRtree([g[2] for g in ground])
    for a, (n, s, g, xy, z) in enumerate(ground):
        if airside is not None and 'source' not in doc['features'][n]['properties'] and g.intersection(airside).difference(cover).area > OVERLAP_M2 + 0.005 * g.length:
            bad.append(f'feature {n} lies on taxiways or aprons')
        for b in tree.query(g, predicate='intersects'):
            if b <= a:
                continue
            m, t, h, xy2, z2 = ground[b]; both = g.intersection(h)
            if both.area > OVERLAP_M2 + 0.005 * min(g.length, h.length):
                bad.append(f'features {n} and {m} overlap by {both.area:.1f} m2')
            if s != t:
                bad.append(f'features {n} and {m} touch but belong to structures {s} and {t}')
            if z is None or z2 is None or doc.get('content') == AUTHOR:
                continue
            q = shapely.get_coordinates(both.boundary if both.geom_type == 'Polygon' else both)
            step = [abs(_along(xy, z, q[i:i + 1])[0] - _along(xy2, z2, q[i:i + 1])[0]) for i in range(len(q))]
            open_ = [k for k in range(len(q)) if step[k] > STEP_M + THINNED_M and not walls.intersects(shapely.Point(q[k]))]
            if open_:
                bad.append(f'features {n} and {m} meet {max(step[k] for k in open_):.2f} m apart, without a wall')
    for n, s, line, xy, z in lines['contact']:
        off = []
        for q, h in zip(xy, z):
            near = [abs(_along(x2, z2, q[None])[0] - h) for _, t, g, x2, z2 in ground + decks
                    if t == s and z2 is not None and g.boundary.distance(shapely.Point(q)) < NEAR_M]
            off.append(min(near) if near else math.inf)
        if max(off) > STEP_M:
            bad.append(f'feature {n} (contact) is ' + ('not on the edge of its structure' if math.isinf(max(off)) else f'{max(off):.2f} m off its structure'))
    for n, s, line, xy, z in lines['contact']:                              # no ground at another height where the pavement meets
        p = shapely.get_coordinates(shapely.segmentize(line, 1.0)); h = _along(xy, z, p)
        for _, _, g, x2, z2 in ground:
            if z2 is None or g.distance(line) > TOUCH_M:
                continue
            for q, hq in zip(p, h):
                if g.distance(shapely.Point(q)) <= TOUCH_M and not walls.intersects(shapely.Point(q).buffer(TOUCH_M)) and abs(_along(x2, z2, q[None])[0] - hq) > TOUCH_DZ:
                    bad.append(f'feature {n} (contact) touches ground {abs(_along(x2, z2, q[None])[0] - hq):.2f} m from its height'); break
            else:
                continue
            break
    meets = {}
    for n, s, line, xy, z in lines['contact']:
        if doc['features'][n]['properties']['meets'] == 'airside':
            p = shapely.get_coordinates(shapely.segmentize(line, 10.0)); meets.setdefault(s, []).append(np.column_stack([p, _along(xy, z, p)]))
    for s, parts in meets.items():
        a = np.concatenate(parts); count = 0; worst = (0.0, 0)
        for k in range(0, len(a), 500):
            over = np.abs(a[k:k + 500, None, 2] - a[None, :, 2]) - SLOPE * np.hypot(a[k:k + 500, None, 0] - a[None, :, 0], a[k:k + 500, None, 1] - a[None, :, 1])
            count += int((over > STEP_M).sum()); worst = max(worst, (float(over.max()), k))
        if count:
            bad.append(f'structure {s}: {count // 2} pairs of airside contacts no pavement of {SLOPE:.1%} can join, by up to {worst[0]:.2f} m')
    for n, s, line, xy, z in lines['contact']:
        if airside is not None and doc['features'][n]['properties']['meets'] == 'airside' and line.distance(airside) > AWAY_M:
            bad.append(f'feature {n} (contact) is {line.distance(airside):.0f} m from all airside pavement')
    plane = lambda g, q: float(g[4][0] if np.ptp(g[4]) < 1e-6 else _height(g[3], np.array(g[4], float), np.asarray(q, float)))
    for n, s, line, xy, z in lines['wall']:                                  # the ground on the low side is at the foot, not at the top
        p = doc['features'][n]['properties']; right = wrong = 0.0
        for i in range(len(xy) - 1):
            d = xy[i + 1] - xy[i]; size = float(np.hypot(*d)); top, foot = (z[i] + z[i + 1]) / 2, (p['foot'][i] + p['foot'][i + 1]) / 2
            if size < 0.5 or top - foot < 0.3:
                continue
            n_ = np.array([-d[1], d[0]]) / size * (1 if p['low'] == 'left' else -1)
            for out in (0.03, p['thickness_m'] + 0.1):                       # right beside the line, else past a gap
                q = (xy[i] + xy[i + 1]) / 2 + n_ * out
                beside = [k for k in tree.query(shapely.Point(q), predicate='intersects') if ground[k][1] == s and ground[k][4] is not None]
                if beside:
                    break
            for k in beside:
                if abs(plane(ground[k], q) - foot) <= abs(plane(ground[k], q) - top):
                    right += size
                else:
                    wrong += size
        if wrong > right:
            bad.append(f'feature {n} (wall): the ground on its low side is at its top')
    for n, s, g, xy, z in decks:
        under = doc['features'][n]['properties']['under']
        for k in tree.query(g, predicate='intersects'):
            m, t, h, xy2, z2 = ground[k]; both = g.intersection(h)
            if both.area < 5.0:
                continue
            if s != t and doc['features'][m]['properties'].get('z', 0) is not None:      # a pad with no height is the terrain's
                bad.append(f'feature {n} (deck) of structure {s} lies over feature {m} of structure {t}')
            if z2 is None:
                continue
            q = np.array(both.representative_point().coords[0]); low = plane(ground[k], q); floor_at = _along(xy, under, q[None])[0]; top = _along(xy, z, q[None])[0]
            if floor_at < low < top - 0.5:
                bad.append(f'feature {m} stands {low - floor_at:.2f} m into the deck over it, feature {n}')
    if routes is not None:
        for n, _, g, _, _ in ground:
            x = g.intersection(routes).difference(cover.buffer(NEAR_M))
            if x.length > 1.0 and doc['features'][n]['properties']['kind'] == 'floor':
                bad.append(f'feature {n}: {x.length:.1f} m of a taxi route over this floor, no deck')
    return bad
