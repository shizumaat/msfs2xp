"""
MSFS jetways placed by the airport record (0x00DE, airport_layout.AirportLayout.jetways) as SimObjects of the
package (SimObjects/**/sim.cfg title -> model.cfg -> ModelInfo XML -> LOD0 glTF) -> working X-Plane 12 jetways
through jetway_rig, the same way rigged modelLib jetways are converted. Added in the shizumaat fork (MIT).
"""
import configparser, hashlib, re, tempfile
from pathlib import Path

import math

import numpy as np
from PIL import Image

import jetway_rig
from mesh_convert.convert import _EXTERNAL_TEXTURE_EXTENSIONS, clean_texture_stem


def _cfg(path):
    c = configparser.ConfigParser(strict=False, interpolation=None)
    try:
        c.read_string(Path(path).read_text(encoding='utf-8', errors='replace'))
    except Exception:
        return None
    return c


def index(pkg):
    """{title (lower): (model dir, ModelInfo xml path, the title's own texture dir or None)} for the package's SimObjects"""
    out = {}
    for sc in Path(pkg).rglob('sim.cfg'):
        c = _cfg(sc)
        if c is None:
            continue
        for sec in c.sections():
            if not sec.lower().startswith('fltsim.'):
                continue
            title = c.get(sec, 'title', fallback='').strip()
            model = c.get(sec, 'model', fallback='').strip()
            mdir = sc.parent / (f'model.{model}' if model else 'model')
            texture = c.get(sec, 'texture', fallback='').strip()
            tdir = next((d for d in sc.parent.iterdir() if d.name.lower() == f'texture.{texture.lower()}'), None) if texture else None
            if not title or not mdir.is_dir():
                continue
            mc = next((f for f in mdir.iterdir() if f.name.lower() == 'model.cfg'), None)
            xml = None
            if mc is not None and (m := _cfg(mc)) is not None:
                for s in m.sections():
                    if s.lower() == 'models' and m.get(s, 'normal', fallback=''):
                        xml = mdir / m.get(s, 'normal').strip()
            if xml is None or not xml.is_file():
                xml = next(iter(sorted(mdir.glob('*.xml'))), None)
            if xml is not None and xml.is_file():
                out[title.lower()] = (mdir, xml, tdir)
    return out


def _lod0(mdir, xml_text):
    files = re.findall(r'ModelFile\s*=\s*"([^"]+)"', xml_text)
    for f in files:
        p = mdir / f
        if p.is_file():
            return p
    return next(iter(sorted(mdir.glob('*.gltf')) + sorted(mdir.glob('*.glb'))), None)


def _own_textures(tdir, model):
    """{texture stem: file} of a title's own texture.<name> folder, the ones its model uses: a gate's number, an airline's logo"""
    try:
        files = {clean_texture_stem(f.name).lower(): f for f in sorted(tdir.iterdir()) if f.suffix.lower() in _EXTERNAL_TEXTURE_EXTENSIONS}
        wanted = {clean_texture_stem(u).lower() for u in re.findall(r'"uri"\s*:\s*"([^"]+)"', Path(model).read_text(encoding='utf-8', errors='replace'))}
    except OSError:
        return {}
    return {s: f for s, f in files.items() if s in wanted}


def _shared_looks(textures, work_dir):
    """{title: {texture stem: file}} (_own_textures) -> ({title: its look, as a short name}, {look: {stem: file}}).
    A picture nearly every gate has its own of is a gate number: one object per gate for it cost KDFW a third of the frame
    rate (154 jetway objects for 16 models), so those signs are blank (owner, 2026-12-20) and gates that share the rest, an
    airline's logo, share the object."""
    pictures = {}
    for files in textures.values():
        for stem, f in files.items():
            pictures.setdefault(stem, {}).setdefault(hashlib.md5(Path(f).read_bytes()).hexdigest(), f)
    users = {stem: sum(stem in files for files in textures.values()) for stem in pictures}
    blank = {stem: _blank_sign(list(p.values()), Path(work_dir) / f'{stem}.png') for stem, p in pictures.items()
             if len(p) >= 3 and len(p) > 0.6 * users[stem]}
    look_of, looks = {}, {}
    for title, files in textures.items():
        files = {stem: blank.get(stem) or f for stem, f in files.items()}
        look = hashlib.md5('|'.join(f'{stem}:' + hashlib.md5(Path(f).read_bytes()).hexdigest()
                                    for stem, f in sorted(files.items())).encode()).hexdigest()[:6]
        look_of[title] = look; looks[look] = files
    return look_of, looks


def _blank_sign(files, out, at_most=40):
    """the signs' common picture without their text: each pixel as it is on the signs where no letter covers it"""
    size, stack = None, []
    for f in files[::max(1, len(files) // at_most)]:
        im = jetway_rig._open_file(f)
        if im is not None:
            size = size or im.size; stack.append(np.asarray(im.resize(size)))
    if not stack:
        return None
    stack = np.array(stack); low, mid, high = (np.percentile(stack, q, axis=0) for q in (3, 50, 97))
    dark_text = np.abs(mid[..., :3] - low[..., :3]).mean() > np.abs(high[..., :3] - mid[..., :3]).mean()
    plate = high if dark_text else low
    row = np.median(plate, axis=1, keepdims=True)            # where a letter covers the same spot on every sign: the row's colour
    left = np.abs(plate[..., :3] - row[..., :3]).max(axis=-1, keepdims=True) > 24
    Image.fromarray(np.where(left, row, plate).round().astype(np.uint8), 'RGBA').save(out)
    return out


def add(jetways, pkg, obj_dir, tex_dir, ext_roots, instances, glass_opacity=None, log=print, lighter=True):
    """Convert each jetway type once and append (jetway, lat, lon, hdg) to instances. Returns the count placed."""
    idx = index(pkg); built = {}; placed = 0; missing = set()
    # Many gate titles (KDFW: 227) share a handful of models (KDFW: 16); the rig depends only on the model and its XML, so each
    # pair is converted once, all of them side by side. Titles with an airline's logo of their own get an object per logo, on
    # that model's one sheet (_shared_looks).
    jobs, of, first, own, name_of, textures, model_of, taken = {}, {}, {}, {}, {}, {}, {}, {}
    for _, _, _, title, *_gate in jetways:
        key = title.lower()
        if key in of:
            continue
        of[key] = None
        if key in idx:
            mdir, xml, tdir = idx[key]
            xml_text = xml.read_text(encoding='utf-8', errors='replace')
            src = _lod0(mdir, xml_text)
            if src is not None and jetway_rig.is_jetway_xml(xml_text):
                of[key] = same = (str(src).lower(), xml_text); first.setdefault(same, title)
                textures[key] = _own_textures(tdir, src) if tdir is not None else {}
                # one name per model: titles write the same folder as model.Type1_Long and model.Type1_long
                name = model_of[key] = taken.setdefault(same, re.sub(r'[^A-Za-z0-9_]+', '_', src.parent.name + '_' + src.stem))
                jobs.setdefault(same, (src, xml_text, obj_dir, tex_dir, [mdir.parent] + list(ext_roots),
                                       f"{name}_jetway", glass_opacity, None, lighter))
    work = tempfile.TemporaryDirectory()
    look_of, looks = _shared_looks(textures, work.name)
    for key, look in look_of.items():
        name_of[key] = f'{model_of[key]}_{look}_jetway'
        own.setdefault(of[key], {})[name_of[key]] = looks[look]
    for same, files in own.items():
        if any(files.values()):
            jobs[same] = jobs[same][:7] + (files, lighter)
        else:
            own[same] = None
    if jobs:
        log(f'Airport-record jetways: converting {len(jobs)} model(s) for {len(of)} jetway type(s)...', 'info')
    by_model = {}
    for same, (jw, error) in zip(jobs, jetway_rig.build_all(jobs.values())):
        by_model[same] = jw
        if error:
            log(f'Jetway {first[same]}: rig not converted ({error}).', 'warning')
    work.cleanup()
    for lat, lon, hdg, title, *_gate in jetways:
        key = title.lower()
        if key not in built:
            jw = by_model.get(of[key])
            if jw is not None and own[of[key]]:
                jw = jw[name_of[key]]
            built[key] = jw
            if jw is None:
                missing.add(title)
        if built[key] is not None:
            instances.append((built[key], lat, lon, hdg)); placed += 1
    ok = sum(1 for v in built.values() if v is not None); shared = len({v.obj_name for v in built.values() if v is not None})
    log(f'Airport-record jetways: {placed} of {len(jetways)} placed as working X-Plane jetways '
        f'({ok} jetway type(s) of the package SimObjects, {shared} object(s)).', 'info')
    if missing:
        log('Airport-record jetways not converted: ' + ', '.join(sorted(missing)), 'warning')
    return placed


# A stock MSFS jetway SimObject (e.g. "KJFK_Jetway_03", KMFR 2024) lives in the sim's own library, not in the package,
# so it can not be converted. It becomes one of X-Plane 12's own jetways, built the way WED builds one from a jetway
# facade (Noah, KMFR 2026-12-17: "a short straight segment with the building attachment that aligns more square to
# the building, then to a rotunda, then the telescoping jetway and cab"):
#   rotunda   at the MSFS placement point, the pivot MSFS turns the jetway about;
#   building  the terminal model's own jetway mount (jetway_mounts.find) if it has one, else the nearest wall;
#   walkway   when the two are over CONNECT_MIN_M apart, a fixed walkway (the facade's fixed walls, a DSF facade
#             chain) leaves the wall square for up to STUB_M, then runs to the rotunda;
#   tunnel    the apt.dat 1500 row at the rotunda: the smallest tunnel size whose reach covers the rotunda-to-stand
#             distance, parked at its shortest, pointing at the stand; the cab faces the fuselage.
STOCK_FACADE = "lib/airport/Ramp_Equipment/Jetways/Jetway_1_solid.fac"   # style 0 (#cabin 0), as the 1500 rows say
# Jetway_1_solid.fac walls, as WED's jetway chain uses them (developer.x-plane.com "Customizable Jetways"): a chain
# starts at the terminal wall; Rotunda_extension (>= 4 m) is a fixed bridge ending in a joint, Rotunda_jetway the
# last fixed piece, ending in the rotunda the tunnel turns about. Connection has no rotunda at its end (it is for
# joining existing rotundas), which left a gap before the tunnel. WED's export keeps these in the DSF and writes the
# tunnel and cab as the 1500 row.
FACADE_EXTENSION_WALL, FACADE_ROTUNDA_WALL, FACADE_TUNNEL_WALL0 = 0, 1, 4
CONNECT_MIN_M, STUB_M = 3.0, 4.0   # STUB_M: Rotunda_extension's shortest
DOOR_FWD, DOOR_LEFT = 0.33, 0.06   # front left door from the stand point, as shares of the span (A320: 11.5 m, 2 m)
STOCK_LENGTH = 17.0


def _bearing(lat1, lon1, lat2, lon2):
    m_lon = math.cos(math.radians(lat1))
    return math.degrees(math.atan2((lon2 - lon1) * m_lon, lat2 - lat1)) % 360.0


def stock_rows(jetways, pkg, have=(), stands=(), mount=None, wall=None, log=None):
    """For jetways whose SimObject title is not in the package (nor in have, the titles that were converted):
    (apt.dat 1500 rows, titles used, walkways) where walkways are DSF facade chains
    (STOCK_FACADE, [(lat, lon, wall index), ...]). stands: the layout's Parking list;
    mount(lat, lon) -> (lat, lon, radius, top) or None; wall(lat, lon) -> outward (east, north) normal or None."""
    idx = index(pkg)
    rows, used, walkways = [], set(), []
    for jw in jetways:
        lat, lon, hdg, title = jw[:4]
        key = title.lower()
        if key in idx or key in have or "jetway" not in key:
            continue
        m_lat = 111132.0
        m_lon = 111320.0 * math.cos(math.radians(lat))
        r_lat, r_lon = lat, lon                       # the rotunda: MSFS's pivot
        stand = None
        if len(jw) > 4 and jw[4]:
            name_code, number = jw[4]
            cands = [s for s in stands if s.number == number and s.name_code == name_code] or \
                    [s for s in stands if s.number == number]
            if cands:
                stand = min(cands, key=lambda s: (s.lat - lat) ** 2 + (s.lon - lon) ** 2)
        if stand is not None:
            # the aircraft's front left door: about a third of its length ahead of the stand point (its centre),
            # a little left of the centre line; the stand's radius is about half the wing span
            h = math.radians(stand.heading)
            span = 2.0 * (stand.radius_m or 18.0)
            fwd, left = DOOR_FWD * span, DOOR_LEFT * span
            de = fwd * math.sin(h) - left * math.cos(h)
            dn = fwd * math.cos(h) + left * math.sin(h)
            d_lat, d_lon = stand.lat + dn / m_lat, stand.lon + de / m_lon
            tunnel = _bearing(r_lat, r_lon, d_lat, d_lon)
            dist = math.hypot((d_lat - r_lat) * m_lat, (d_lon - r_lon) * m_lon)
            size = next((k for k, (lo_, hi_) in enumerate(jetway_rig.TUNNEL_SIZES) if hi_ >= dist),
                        len(jetway_rig.TUNNEL_SIZES) - 1)
            length = jetway_rig.TUNNEL_SIZES[size][0]
            cab = (stand.heading + 90.0) % 360.0      # the jetway serves the left side: the cab looks at it
        else:
            tunnel, cab = hdg % 360.0, hdg % 360.0
            size, length = jetway_rig.valid_size(0, STOCK_LENGTH)
        rows.append(f"1500 {r_lat:.8f} {r_lon:.8f} {tunnel:.1f} 0 {size} {tunnel:.1f} {length:.2f} {cab:.1f}")
        # the fixed walkway from the building
        found = mount(lat, lon) if mount else None
        how = "no walkway"
        if found:
            a_lat, a_lon = found[0], found[1]
            ax, ay = (a_lon - r_lon) * m_lon, (a_lat - r_lat) * m_lat
            d = math.hypot(ax, ay)
            if d >= CONNECT_MIN_M:
                chain = [(a_lat, a_lon, FACADE_ROTUNDA_WALL)]
                n = wall(a_lat, a_lon) if wall else None
                if n is not None:
                    # square off the wall: a stub along the wall's normal, as long as it still heads for the rotunda
                    along = (-ax) * n[0] + (-ay) * n[1]
                    if along >= STUB_M + 2.0 and along < d - 0.5:
                        sx, sy = ax + n[0] * STUB_M, ay + n[1] * STUB_M
                        chain[0] = (a_lat, a_lon, FACADE_EXTENSION_WALL)
                        chain.append((r_lat + sy / m_lat, r_lon + sx / m_lon, FACADE_ROTUNDA_WALL))
                chain.append((r_lat, r_lon, FACADE_TUNNEL_WALL0 + size))
                walkways.append((STOCK_FACADE, chain))
                how = f"{d:.0f} m walkway from the terminal's jetway mount"
            else:
                how = "rotunda on the terminal's jetway mount"
        if log:
            log(f"Stock jetway {title} at {stand.display_name if stand else 'an unknown stand'}: rotunda at its MSFS "
                f"pivot, {how}, tunnel size {size}.", "info")
        used.add(title)
    return rows, used, walkways
