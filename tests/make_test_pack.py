"""The made-up airport TEST (test_terrain_write.airport) as a pack in the format of today, for the tests of XPTerrainBuilder's reader:

    python -m tests.make_test_pack FOLDER

writes FOLDER/msfs_terrain.geojson, FOLDER/msfs2xp_placements.csv, FOLDER/Earth nav data/apt.dat and its one DSF, by the pipeline's own functions and steps.
Made up here and not taken from a package: the shapes, the models (their .obj files are not written) and X-Plane's ground, which is level at BARE."""
import collections
import sys
from pathlib import Path
from unittest import mock

import numpy as np

import dsf_compiler
import msfs_terraform
import pipeline
import terrain_patch
import terrain_write as W
from tests.test_terrain_models import sheet
from tests.test_terrain_write import airport, at, box, plate

TILE, BARE, FIELD = (10, 20), 99.0, 100.584


def ground():
    """airport()'s three shapes, and: a line with a heightmap, and a plate with a lower one inside it on a higher layer"""
    fc, _, apt = airport()
    grid = np.add.outer(96.0 + 4.0 * np.linspace(0, 1, 7) ** 2, [0.0, 0.25, 0.5])                      # along the line, across it
    a, b, y, w = 300, 360, 50, 20.0
    ring = [at(a, y + w / 2), at(a, y - w / 2), at(b, y - w / 2), at(b, y + w / 2), at(a, y + w / 2)]
    fc['features'] += [{'type': 'Feature', 'geometry': {'type': 'Polygon', 'coordinates': [ring]},
                        'properties': {'kind': 'heightmap', 'rows': 7, 'cols': 3, 'z_m': grid.ravel().tolist(), 'falloff_m': 0, 'footprint_confirmed': True, 'layer': 1,
                                       'line': [at(a, y), at(b, y)], 'line_width_m': w}},
                       plate(400, 20, 460, 80, 98.0, 0), plate(420, 40, 440, 60, 97.0, 2)]
    for f in fc['features']:
        f['properties']['msfs'] = {'Layer': f['properties']['layer'], 'FlattenFalloff': 0.0}
    return fc, apt


def terraces():
    """two levels, 94 and 97 m, side by side, round the middle of the model"""
    v, t = zip(*(sheet(-30, -30, 0, 30, 0.0), sheet(0, -30, 30, 30, 3.0)))
    return np.concatenate(v)[:, [0, 2, 1]] * [1, 1, -1], np.concatenate([t[0], t[1] + 4])


# model, its parts {object: mesh round the model's origin}, origin (m east, north of 10 N 20 E), the height the package states, over the ground or MSL
MODELS = [
    ('hangar_unshaped', {'hangar_unshaped': box(-30, -20, 30, 20, 0, 12)}, (530, 520), 0.0, 'agl'),
    ('terminal', {'terminal_walls': box(-50, -39.75, 50, 39.75, 0, 15), 'terminal_glass': box(-49, -39, 49, 39, 1, 14)}, (70, 40.25), 0.0, 'agl'),
    ('bridge', {'bridge': box(-20, -20, 20, 20, -1, 0)}, (230, 130), 7.0, 'agl'),                         # over the road at 95
    ('chair', {'chair': box(-0.5, -0.5, 0.5, 0.5, 0, 1)}, (60.5, 40.5), 5.0, 'agl'),                      # in the terminal
    ('hangar', {'hangar': box(-40, -50.5, 40, -1, 0, 10)}, (70, 0.5), 2.0, 'agl'),             # its origin on the terminal's plate, in the DSF's tile
    ('light_off_his_ground', {'light': box(-0.2, -0.2, 0.2, 0.2, 0, 0.5)}, (800, 800), 1.0, 'agl'),
    ('cone_on_his_ground', {'cone': box(-0.2, -0.2, 0.2, 0.2, 0, 0.7)}, (180, 90), 0.0, 'agl'),
    ('beacon_msl', {'beacon': box(-0.5, -0.5, 0.5, 0.5, 0, 3)}, (700, 700), 108.0, 'msl'),
    ('terraces', {'terraces': terraces()}, (430, 520), 94.0, 'msl')]


def placed(core_at):
    """(the DSF's objects as the pipeline has them, what its placement report takes)"""
    objects, told = [], []
    for model, parts, (x, y), height, kind in MODELS:
        lon, lat = at(x, y); core = core_at(lat, lon) if kind == 'agl' else None
        src = {'model': model, 'at': (lat, lon), 'ground_at': (lat, lon), 'hdg': 0.0, 'kind': kind, 'height': height, 'lift': 0.0, 'stated': kind}; entries = {}
        for name, (v, _) in parts.items():
            o = {'name': name, 'lat': lat, 'lon': lon, 'hdg': 0.0, 'agl': 0.0 if kind == 'msl' or core else height, '_src': src, 'footprint_area': float(np.ptp(v[:, 0]) * np.ptp(v[:, 2]))}
            if kind == 'msl' or core:
                o.update(msl=height + (core[2] if core else 0.0), _from=core[1] if core else None, _base=core[2] if core else FIELD)
            objects.append(o); entries[name] = (o, o['footprint_area'], False, '')
        told.append({'model': model, 'title': model, 'source': 'made up', 'abs_lat': lat, 'abs_lon': lon, 'hdg': 0.0, 'alt': height, 'is_agl': kind == 'agl', 'src': src,
                     'height_offset': height - (FIELD if kind == 'msl' else 0.0), 'agl': objects[-1]['agl'], 'stem_entries': entries})
    return objects, told


def make(pack, log=print):
    pack = Path(pack); fc, apt = ground(); core_at = msfs_terraform.AuthoredGround(fc).core_at; objects, told = placed(core_at); tiles = {TILE: objects}
    known = {name: mesh for _, parts, *_ in MODELS for name, mesh in parts.items()}; mesh = lambda name: known[name]
    large, _ = terrain_patch.over_ground(tiles, mesh, core_at, log)
    (pack / 'Earth nav data').mkdir(parents=True, exist_ok=True)
    (pack / 'Earth nav data' / 'apt.dat').write_text('\n'.join(['I', '1100 made up', '', *apt, '99', '']), encoding='utf-8', newline='\n')
    pipeline._write_placement_report(pack / 'msfs2xp_placements.csv', told, pack / 'objects', tiles, FIELD)
    objects.sort(key=lambda o: o['footprint_area'], reverse=True)
    with mock.patch.object(W, 'meshes', lambda _: mesh):
        rows = W.rows(tiles, None)
    (name, rs), = rows.items(); number = {id(o): n for n, o in enumerate(objects)}
    outlines = [{'tile': name, 'rows': sorted(number[id(o)] for o in g['objects']), 'rings': g['rings'], 'model': g['objects'][0]['_src']['model']} for g in large]
    doc = terrain_patch.build(fc, 'TEST', rows, apt, log, bare=lambda la, lo: BARE, converter=pipeline._converter_version(), outlines=outlines, heights={name: terrain_patch.stated(objects)}, header={
        'terrain': {'tiles': {}}, 'heights_from': dict(collections.Counter(pipeline._fixed_from(o) for o in objects if o.get('msl') is not None)), 'solved_ground': []})
    order = W.follow_terrain(doc, rows, {})[name]
    (pack / name).parent.mkdir(parents=True, exist_ok=True); dsf_compiler.build_dsf(*TILE, objects, pack / name)
    W.write(doc, None, None, {name: [dsf_compiler.obj_ref(objects[n]) for n in order]}, {name: [rs[n] for n in order]}, pack, lambda m, *_: log(m))
    return doc


if __name__ == '__main__':
    make(sys.argv[1])
