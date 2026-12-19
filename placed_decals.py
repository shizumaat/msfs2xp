"""Ground decals a package places one by one (scenery record 0x1C: a library material on a rectangle), as draped polygons.

Flightbeam KPDX: 76 manhole covers and 55 stand stains of 40-86 m. They lie over the painted lines, as dirt does in MSFS.

Record, 92 bytes: u16 type, u16 size, u32 lon, u32 lat, i32 alt (mm), u16 flags, u16 pitch, u16 roll, u16 heading, 20 bytes,
material GUID at 44, then floats: width, depth (height), length, opacity, 1, 0."""
import math
import struct
import uuid
from pathlib import Path

import numpy as np
from PIL import Image

import geo_transform
import ground_materials
import pol_writer

RECORD, SIZE, SECTION = 0x1C, 92, 0x25
MAX_M = 500.0
OPACITY_STEP = 0.1


def read(data):
    """[{'lat', 'lon', 'hdg', 'width', 'length', 'opacity', 'guid'}] of one .bgl's bytes"""
    from bgl_extractor import decode_lonlat_dword
    out = []
    if len(data) < 56 or struct.unpack_from('<I', data)[0] != 0x19920201:
        return out
    for i in range(struct.unpack_from('<I', data, 20)[0]):
        if 76 + 20 * i > len(data):
            break
        kind, _, cnt, off, _ = struct.unpack_from('<5I', data, 56 + 20 * i)
        if kind != SECTION:
            continue
        for k in range(cnt):
            if off + 16 * (k + 1) > len(data):
                break
            _, _, at, size = struct.unpack_from('<4I', data, off + 16 * k)
            end = min(at + size, len(data))
            while at + 4 <= end:
                rt, rl = struct.unpack_from('<HH', data, at)
                if rl < 4:
                    break
                if rt == RECORD and rl == SIZE and at + rl <= end:
                    lo, la = struct.unpack_from('<II', data, at + 4)
                    hdg = struct.unpack_from('<H', data, at + 22)[0] * 360 / 65536
                    w, _, l, op = struct.unpack_from('<4f', data, at + 60)
                    if 0.05 < w < MAX_M and 0.05 < l < MAX_M and 0 < op <= 1:
                        out.append(dict(lat=decode_lonlat_dword(la, True), lon=decode_lonlat_dword(lo, False), hdg=hdg, width=w,
                                        length=l, opacity=op, guid=str(uuid.UUID(bytes_le=data[at + 44:at + 60]))))
                at += rl
    return out


def corners(d):
    """(lon, lat, s, t) of the rectangle, counter-clockwise; the image's top points along the heading"""
    m_lat, m_lon = geo_transform.metres_per_degree(d['lat'])
    h = math.radians(d['hdg']); c, s = math.cos(h), math.sin(h)
    out = []
    for u, v in ((0, 0), (1, 0), (1, 1), (0, 1)):
        x, y = (u - .5) * d['width'], (v - .5) * d['length']
        out.append((d['lon'] + (x * c + y * s) / m_lon, d['lat'] + (y * c - x * s) / m_lat, float(u), float(v)))
    return out


def _faded(tex_dir, name, opacity):
    """the texture at this opacity (a copy; opacities in steps of OPACITY_STEP)"""
    k = round(round(opacity / OPACITY_STEP) * OPACITY_STEP * 100)
    if k >= 100:
        return name
    out = f'{Path(name).stem}_op{k}.png'
    if not (Path(tex_dir) / out).exists():
        with Image.open(Path(tex_dir) / name) as im:
            a = np.array(im.convert('RGBA'))
        a[..., 3] = (a[..., 3] * (k / 100)).round().astype(np.uint8)
        Image.fromarray(a, 'RGBA').save(Path(tex_dir) / out)
    return out


def polygons(pkg, mats, tex_dir, polygons_dir, log=print):
    """{(tile lat, tile lon): [DSF polygon dicts]}"""
    out, done, n, missing = {}, set(), 0, 0
    for bgl in sorted(p for p in Path(pkg).rglob('*') if p.suffix.lower() == '.bgl'):
        for d in read(bgl.read_bytes()):
            m = mats.get(d['guid'])
            if m is None or m['texture'] is None:
                missing += 1
                continue
            try:
                tex = _faded(tex_dir, ground_materials._texture_png(m, tex_dir, done), d['opacity'])
            except (OSError, ValueError):
                missing += 1
                continue
            pol = pol_writer.write_pol_for_texture(polygons_dir, tex, layer_group='markings', layer_offset=5)
            q = corners(d)
            for tri in ((0, 1, 2), (0, 2, 3)):
                out.setdefault((math.floor(d['lat']), math.floor(d['lon'])), []).append(
                    {'pol_path': pol, 'points': [q[i] for i in tri]})
            n += 1
    if n or missing:
        log(f'Placed ground decals (stains, manhole covers): {n} draped'
            + (f', {missing} left out (material not in the package)' if missing else '') + '.', 'info')
    return out
