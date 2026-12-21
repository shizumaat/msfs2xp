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


RECORD = {'flatten': 'terraforming polygon', 'ribbon': 'terraforming line', 'heightmap': 'terraforming line with a heightmap'}      # msfs_terraform.classify


def build(fc, icao, tiles, apt_lines=(), log=print, bare=None, converter='', header=None):
    """The document, without the DSFs' sha256. fc: msfs_terraform.authored_ground's; tiles: {DSF: [row]} as terrain_write.rows gives them, whose heights stay as they
    are; header: more to say at the top of the file; apt_lines: only for where runways and taxi routes run, which no terrace is; bare(lat, lon) -> X-Plane's own ground, for the terraces"""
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
            'structures': [{'id': 0, 'name': 'the airport as its author made it'}], 'objects': fixed, 'features': feats}
