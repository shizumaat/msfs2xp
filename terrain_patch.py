"""msfs_terrain.geojson as a straight port (owner 2026-12-21: "We just want to provide the author mesh patch for XPTerrainBuilder"): the ground the
package's author shaped, all of it, runways and taxiways included, with the author's outlines and heights, and nothing worked out from it. No walls,
decks, portals, contacts or levels for buildings: XPTerrainBuilder decides what to do with the ground, and everything outside these shapes is its own.

The one change to the author's shapes: a patch cannot have shapes that overlap, so where two do, the one MSFS draws on top (the higher layer; in one layer
the one the package lists first) keeps its whole outline and those under it lose that part. A hole is cut through, as an outline cannot have one.

The format stays terrain_contract's schema 2, with 'content': CONTENT and
  source  'author' on every shape the author made, with shape ('flatten', 'ribbon', 'heightmap'), layer, author_shape, its number among the package's, record,
          the kind of the package's record, and flags, that record's own values. The package has no names for them and does not say runway, taxiway or apron.
          'model' on ground taken from a visible terrace model where the author shaped none (terrain_models.py), as before
  terrain what the fixed heights that count from X-Plane's ground were read from: {tiles: {DSF: [the files, in the order they are asked]}}
  heights_from {what the height of a fixed row counts from: how many rows}, solved_ground [[lon, lat, metres MSL]] of containers, from their gates
  model_outlines [{tile: DSF, row, rows: all its rows (one for each material), model, outline: [ring of [lon, lat]]}] of every large standing model at a fixed height
          (16 m or more): the outer rings of what it covers in plan, gaps under 0.5 m closed, inner courts filled. They are no ground and not among the features
Shapes keep their own heights where they touch, so one point can have two: a step the author made.
All of it, and every object of fixed height, is one structure: they move together or not at all."""
import collections
import json
import math

import numpy as np
import shapely
from shapely.geometry import LineString, Polygon

import msfs_patch as P
import terrain_contract as C
import terrain_models as M
import terrain_write as W


SAME_M = 0.05                # two heights of his ground that are one
OUTLINE_M, OUTLINE_M2 = 0.25, 1.0      # an outline's gaps closed and its points thinned to within this; parts smaller than so many m2 are left out


def _plan(T):
    """The outer rings [N x 2] of what triangles (N x 3 x 3, x east, y up, z south) cover in plan, each closed"""
    t = T[:, :, [0, 2]]; e = t[:, 1:] - t[:, :1]; t = t[np.abs(e[:, 0, 0] * e[:, 1, 1] - e[:, 0, 1] * e[:, 1, 0]) > 0.02]
    if not len(t):
        return []
    try:
        g = shapely.union_all(shapely.polygons(t), grid_size=0.02)
    except shapely.errors.GEOSException:                                    # needles the grid folds over (KDFW)
        g = shapely.union_all(shapely.buffer(shapely.polygons(t), 0.01, join_style='mitre'))
    g = g.buffer(OUTLINE_M, join_style='mitre').buffer(-OUTLINE_M, join_style='mitre').simplify(OUTLINE_M)
    return [np.array(p.exterior.coords) for p in shapely.get_parts(g) if p.geom_type == 'Polygon' and p.area >= OUTLINE_M2]


def over_ground(dsf_tiles, mesh, core_at, log=print):
    """Owner 2026-12-21: the author's height holds under large standing models only. Small objects on his ground go back to the height over the ground he states,
    but for those within the plan outline of a large model at a fixed height (a garage and its cars have one base) and those whose height counts from a container on
    ground of another level. Changes the entries of dsf_tiles; mesh(name) -> (vertices, triangles) or (None, None); core_at(lat, lon) -> (_, _, height) or None.
    Returns ([{objects: [entry], at: (lat, lon), hdg, rings}] of the large ones, {what: how many rows})"""
    groups, count, plans, large, small = {}, collections.Counter(), {}, [], []
    for objects in dsf_tiles.values():
        for o in objects:
            groups.setdefault((id(o['_src']), o['lat'], o['lon']) if o.get('_src') else id(o), []).append(o)
    for es in groups.values():
        fixed = [e for e in es if e.get('msl') is not None]
        if not fixed:
            count['over ground'] += len(es); continue
        key = tuple(sorted(e['name'] for e in es if e.get('name')))
        if key not in plans:
            T = [v[t] for v, t in (mesh(k) for k in key) if v is not None and len(t)]; T = np.concatenate(T) if T else np.zeros((0, 3, 3))
            plans[key] = [T, len(T) > 0 and max(np.ptp(T[..., 0]), np.ptp(T[..., 2])) >= P.BIG_M, None]
        (large if plans[key][1] else small).append((es, fixed, key))
    out, rings = [], []
    for es, fixed, key in large:
        plan = plans[key]; plan[2] = _plan(plan[0]) if plan[2] is None else plan[2]; e = es[0]; h = math.radians(e['hdg']); c, s = math.cos(h), math.sin(h); k = _metres_per_degree(e['lat'])
        placed = [np.column_stack([e['lon'] + (r[:, 0] * c - r[:, 1] * s) / k[0], e['lat'] - (r[:, 0] * s + r[:, 1] * c) / k[1]]) for r in plan[2]]
        count['fixed: large models'] += len(fixed); count['over ground'] += len(es) - len(fixed); out.append({'objects': fixed, 'rings': placed}); rings += placed
    tree = shapely.STRtree([Polygon(r).buffer(0) for r in rings])
    for es, fixed, _ in small:
        e = fixed[0]; src = e.get('_src') or {}; count['over ground'] += len(es) - len(fixed)
        if e.get('_from') not in P_HIS:
            count['fixed: stated in MSL' if src.get('kind') == 'msl' else 'fixed: off his ground'] += len(fixed); continue
        la, lo = src.get('at', (e['lat'], e['lon']))
        if len(tree.query(shapely.Point(lo, la), predicate='intersects')) or len(tree.query(shapely.Point(e['lon'], e['lat']), predicate='intersects')):
            count['fixed: within the outline of a large model'] += len(fixed); continue
        own = core_at(e['lat'], e['lon'])
        if tuple(src.get('ground_at', (la, lo))) != (la, lo) and (own is None or abs(own[2] - e['_base']) > SAME_M):
            count['fixed: counts from a container on other ground'] += len(fixed); continue
        for f in fixed:
            up = f.pop('msl') - f['_base']; f['agl'] = 0.0 if abs(up) < 0.01 else up; count['over ground'] += 1
    log(f'Heights: {dict(count)} (rows)')
    return out, count


P_HIS = ('flatten', 'ribbon', 'heightmap')      # AuthoredGround.core_at's kinds: a height that counts from the author's ground


def _metres_per_degree(lat):
    return 111412.84 * math.cos(math.radians(lat)), 111132.954 - 559.822 * math.cos(2 * math.radians(lat))


RECORD = {'flatten': 'terraforming polygon', 'ribbon': 'terraforming line', 'heightmap': 'terraforming line with a heightmap'}      # msfs_terraform.classify


def build(fc, icao, tiles, apt_lines=(), log=print, bare=None, converter='', header=None, outlines=()):
    """The document, without the DSFs' sha256. fc: msfs_terraform.authored_ground's; tiles: {DSF: [row]} as terrain_write.rows gives them, whose heights stay as they
    are; outlines: over_ground's, with 'tile' and 'rows' in tiles' order; header: more to say at the top of the file; apt_lines: only for where runways and taxi routes run, which no terrace is; bare(lat, lon) -> X-Plane's own ground, for the terraces"""
    stack, origin = P.shapes(fc); fwd, back = P.metres(origin); feats = []

    def add(kind, xy, z, **more):
        c = [[round(float(a), 9), round(float(b), 9), round(float(h), 3)] for (a, b), h in zip(back(xy), z)]; c[-1] = c[0]
        if kind == 'pad':
            more['z'] = c[0][2]; c = [q[:2] for q in c]
        feats.append({'type': 'Feature', 'geometry': {'type': 'Polygon', 'coordinates': [c]}, 'properties': {'kind': kind, 'structure': 0, **more}})
    for g, s, _ in P.faces(stack):
        xy = np.array(g.exterior.coords); p = fc['features'][s.feature]['properties']
        add('pad' if s.kind == 'flatten' else 'floor', xy, s.z(xy), source='author', shape=s.kind, layer=s.layer, author_shape=s.feature, record=RECORD[s.kind],
            flags={k: v for k, v in (p.get('msfs') or {}).items() if not str(v).endswith('bytes>')})          # not a profile's or a heightmap's own data
    used = {f['properties']['author_shape'] for f in feats}; left = [n for n in range(len(fc['features'])) if n not in {s.feature for s in stack}]
    log(f"MSFS terrain: {len(used)} of the package's {len(fc['features'])} shapes written as the author made them, in {len(feats)} pieces; {len(stack) - len(used)} lie wholly under others, "
        f"{len(left)} have no usable outline or height")
    terraces = 0
    if bare is not None:
        _, lanes, _ = W.pavement(list(apt_lines), fwd); at = collections.defaultdict(list)
        for rs in tiles.values():
            for kind, la, lo, h, z, v, t in rs:
                if kind == 'msl' and v is not None and len(t):
                    at[la, lo, h, z].append((P._world(la, lo, h, v, fwd) + [0, 0, z], t))

        def terrain_at(q):
            z = [bare(b, a) for a, b in back(np.asarray(q, float))]
            return np.array([math.nan if x is None else x for x in z], float)
        way = shapely.union_all([W._runway_areas(list(apt_lines), fwd), *[l.buffer(W.LANE_M) for l in lanes]])
        taken = shapely.union_all([*[s.area for s in stack], way], grid_size=0.01)
        for g, z, _ in M.ground(at, terrain_at, taken, way):
            for q in P._polygons(g, P.STRIP_M2):
                for h in P._no_holes(q):
                    xy = np.array(h.exterior.coords); add('floor', xy, z(xy), source='model', record='terrace model'); terraces += 1
        if terraces:
            log(f'MSFS terrain: {terraces} pieces of ground taken from models the package has no ground under (terraces), marked source: model')
    fixed = {}
    for name, rs in tiles.items():
        runs = []
        for n, r in enumerate(rs):
            if r[0] == 'msl':
                if runs and runs[-1][1] == n - 1:
                    runs[-1][1] = n
                else:
                    runs.append([n, n])
        fixed[name] = {'fixed': {'0': runs} if runs else {}}
    return {'type': 'FeatureCollection', 'schema': C.SCHEMA, 'content': C.AUTHOR, 'converter': converter, 'icao': icao, **(header or {}),
            'structures': [{'id': 0, 'name': 'the airport as its author made it'}], 'objects': fixed,
            'model_outlines': [{'tile': o['tile'], 'row': o['rows'][0], 'rows': o['rows'], 'model': o['model'],
                                'outline': [[[round(float(x), 8), round(float(y), 8)] for x, y in r] for r in o['rings']]} for o in outlines], 'features': feats}
