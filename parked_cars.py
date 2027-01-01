"""Parked cars from X-Plane's library in place of a package's block cars (fork option parked_cars='xplane').

Many packages fill their car parks with one mesh of very simple cars (Flightbeam KPDX: 18-28 triangles each, a photo on
a box). With the option on, every such car is cut out of its mesh and X-Plane's random static car stands in its place,
at the same spot, height and direction. Detailed cars (hundreds of triangles) stay as they are."""
import dataclasses
import math
import re
from pathlib import Path

import numpy as np

import distance_models
import geo_transform
import lod_fold
from mesh_convert import mesh_ir

XPLANE_CAR = 'lib/cars/car_static.obj'         # X-Plane picks one of its static cars per place
CAR_RE = re.compile(r'(^|[^a-z])(cars?|vehicles?\d*|autos?)([^a-z]|$)', re.I)
LENGTH, WIDTH, HEIGHT = (3.4, 6.2), (1.4, 2.5), (1.0, 2.3)      # metres
MAX_TRIANGLES = 120                            # a car body with more is a real model
GROUND_M = 0.3                                 # a car this close to the terrain stands on it


def _components(pos, tris):
    """component id per triangle, vertices within 2 cm joined"""
    _, k = np.unique(np.round(pos / 0.02).astype(np.int64), axis=0, return_inverse=True)
    k = np.asarray(k).ravel()
    parent = list(range(int(k.max()) + 1))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a
    kt = k[tris]
    for a, b, c in kt.tolist():
        ra = find(a)
        parent[find(b)] = ra
        parent[find(c)] = find(ra)
    return np.array([find(a) for a in kt[:, 0].tolist()])


def find_cars(pos, indices):
    """([(x, y, z, forward x, forward z)], mask of the triangles that belong to them)"""
    tris = np.asarray(indices, np.int64).reshape(-1, 3)
    pos = np.asarray(pos, np.float64)
    gone = np.zeros(len(tris), bool)
    if not len(tris):
        return [], gone
    comp = _components(pos, tris)
    order = np.argsort(comp, kind='stable')
    groups = np.split(order, np.nonzero(np.diff(comp[order]))[0] + 1)
    cars, small = [], []
    for g in groups:
        p = pos[np.unique(tris[g])]
        h = float(np.ptp(p[:, 1]))
        q = p[:, [0, 2]]
        box = _box(q)
        if box is None:
            continue
        c, ax, ln, wd = box
        if (len(g) <= MAX_TRIANGLES and LENGTH[0] <= ln <= LENGTH[1] and WIDTH[0] <= wd <= WIDTH[1]
                and HEIGHT[0] <= h <= HEIGHT[1]):
            top = q[p[:, 1] > p[:, 1].min() + .75 * h]          # the cabin sits behind the middle: forward is away from it
            if len(top) and float((top.mean(0) - c) @ ax) > 0:
                ax = -ax
            cars.append((c[0], float(p[:, 1].min()), c[1], ax[0], ax[1], ln, wd, h))
            gone[g] = True
        elif ln < 2.5:
            small.append((g, c, float(p[:, 1].min())))
    if cars and small:                                          # wheels, plates and mirrors of those cars
        C = np.array(cars)
        for g, c, y in small:
            d = c - C[:, [0, 2]]
            along = np.abs((d * C[:, [3, 4]]).sum(1))
            across = np.abs(d[:, 0] * -C[:, 4] + d[:, 1] * C[:, 3])
            if ((along < C[:, 5] / 2 + .2) & (across < C[:, 6] / 2 + .2) & (y > C[:, 1] - .6) & (y < C[:, 1] + C[:, 7])).any():
                gone[g] = True
    return [(x, y, z, fx, fz) for x, y, z, fx, fz, *_ in cars], gone


def _box(q):
    """(centre, long axis, length, width) of the smallest rectangle round the points"""
    best = None
    for a in np.radians(np.arange(0, 90, 2.0)):
        u = np.array([math.cos(a), math.sin(a)])
        v = np.array([-u[1], u[0]])
        s, t = q @ u, q @ v
        w, h = np.ptp(s), np.ptp(t)
        if best is None or w * h < best[0]:
            c = u * (s.max() + s.min()) / 2 + v * (t.max() + t.min()) / 2
            best = (w * h, c, u if w >= h else v, float(max(w, h)), float(min(w, h)))
    return best[1:] if best else None


def replace(dsf_tiles, obj_dir, height=None, log=print):
    """Cut the block cars out of every placed mesh and add X-Plane's cars to dsf_tiles. height(lat, lon): the terrain
    in metres, or None where unknown. Returns the number of cars placed. A model's lighter version for far away shows the cars of
    the near one: they go with those, and none is placed for them (EFHK: 1,175 cars stood inside its detailed ones, Noah 2027-01-01)."""
    obj_dir = Path(obj_dir)
    found, n = {}, 0
    for name in {e['name'] for v in dsf_tiles.values() for e in v if e.get('name') and not distance_models.is_far(e['name'])}:
        found[name] = _cut(obj_dir, name)
    swapped = {lod_fold.model_of(name) for name, (cars, _) in found.items() if cars}
    for key, entries in list(dsf_tiles.items()):
        out = []
        for e in entries:
            name = e.get('name')
            if not name:
                out.append(e)
                continue
            if name not in found:
                found[name] = ([], _cut(obj_dir, name)[1] if lod_fold.model_of(name) in swapped else False)          # a lighter version
            cars, empty = found[name]
            if not empty:
                out.append(e)
            if not cars:
                continue
            m_lat, m_lon = geo_transform.metres_per_degree(e['lat'])
            h = math.radians(e['hdg'])
            g0 = height(e['lat'], e['lon']) if height else None
            for x, y, z, fx, fz in cars:
                lat = e['lat'] - (x * math.sin(h) + z * math.cos(h)) / m_lat
                lon = e['lon'] + (x * math.cos(h) - z * math.sin(h)) / m_lon
                car = {'name': None, 'library_path': XPLANE_CAR, 'lat': lat, 'lon': lon,
                       'hdg': (e['hdg'] + math.degrees(math.atan2(fx, -fz))) % 360.0, 'agl': 0.0}
                if 'msl' in e:
                    car['msl'] = e['msl'] + y
                else:
                    up = e.get('agl', 0.0) + y
                    g = height(lat, lon) if height and g0 is not None else None
                    if g is not None:
                        up += g0 - g
                    if abs(up) >= GROUND_M:
                        car['agl'] = up
                tile = (math.floor(lat), math.floor(lon))
                if tile == key:
                    out.append(car)
                else:
                    dsf_tiles.setdefault(tile, []).append(car)
                n += 1
        # cars other tiles put here meanwhile are kept
        dsf_tiles[key] = out + [e for e in dsf_tiles[key][len(entries):]]
    if n:
        log(f"{n} simple parked car(s) of the package replaced by X-Plane's own cars.", 'info')
    return n


def _cut(obj_dir, name):
    """(cars, whether nothing is left) of one object; its .obj is rewritten without them"""
    path = obj_dir / f'{name}.obj'
    sc = mesh_ir.sidecar_path_for(path)
    if not sc.exists():
        return [], False
    try:
        ir = mesh_ir.load(sc)
    except Exception:
        return [], False
    if (ir.draped or not len(ir.positions) or ir.lights
            or not (CAR_RE.search(Path(ir.texture or '').stem.replace('_', ' ')) or CAR_RE.search(name.replace('_', ' ')))):
        return [], False
    cars, gone = find_cars(ir.positions, ir.indices)
    if not cars:
        return [], False
    if gone.all():
        return cars, True
    tris = np.asarray(ir.indices, np.int64).reshape(-1, 3)[~gone]
    used, idx = np.unique(tris, return_inverse=True)
    new = dataclasses.replace(ir, positions=ir.positions[used], normals=ir.normals[used], uvs=ir.uvs[used],
                              indices=np.asarray(idx).reshape(-1))
    mesh_ir.write_obj8(new, path)
    mesh_ir.save(new, sc)
    return cars, False
