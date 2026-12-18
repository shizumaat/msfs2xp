"""
MSFS jetways placed by the airport record (0x00DE, airport_layout.AirportLayout.jetways) as SimObjects of the
package (SimObjects/**/sim.cfg title -> model.cfg -> ModelInfo XML -> LOD0 glTF) -> working X-Plane 12 jetways
through jetway_rig, the same way rigged modelLib jetways are converted. Added in the shizumaat fork (MIT).
"""
import configparser, re
from pathlib import Path

import math

import jetway_rig


def _cfg(path):
    c = configparser.ConfigParser(strict=False, interpolation=None)
    try:
        c.read_string(Path(path).read_text(encoding='utf-8', errors='replace'))
    except Exception:
        return None
    return c


def index(pkg):
    """{title (lower): (model dir, ModelInfo xml path)} for the package's SimObjects"""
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
                out[title.lower()] = (mdir, xml)
    return out


def _lod0(mdir, xml_text):
    files = re.findall(r'ModelFile\s*=\s*"([^"]+)"', xml_text)
    for f in files:
        p = mdir / f
        if p.is_file():
            return p
    return next(iter(sorted(mdir.glob('*.gltf')) + sorted(mdir.glob('*.glb'))), None)


def add(jetways, pkg, obj_dir, tex_dir, ext_roots, instances, glass_opacity=None, log=print):
    """Convert each jetway type once and append (jetway, lat, lon, hdg) to instances. Returns the count placed."""
    idx = index(pkg); built = {}; placed = 0; missing = set(); by_model = {}
    n_types = len({jw[3].lower() for jw in jetways})
    for i, (lat, lon, hdg, title, *_gate) in enumerate(jetways, 1):
        key = title.lower()
        if key not in built:
            log(f'Airport-record jetway type {len(built) + 1}/{n_types}: converting {title} '
                f'(gate {i}/{len(jetways)})...', 'info')
            jw = None
            if key in idx:
                mdir, xml = idx[key]
                xml_text = xml.read_text(encoding='utf-8', errors='replace')
                src = _lod0(mdir, xml_text)
                if src is not None and jetway_rig.is_jetway_xml(xml_text):
                    # Many gate titles (KDFW: 227) share a handful of models
                    # (KDFW: 16); the rig depends only on the model and its
                    # XML, so each pair is converted once.
                    same = (str(src), xml_text)
                    if same in by_model:
                        jw = by_model[same]
                    else:
                        try:
                            jw = jetway_rig.build(src, xml_text, obj_dir, tex_dir, [mdir.parent] + list(ext_roots),
                                                  f"{re.sub(r'[^A-Za-z0-9_]+', '_', src.parent.name + '_' + src.stem)}_jetway", glass_opacity)
                        except Exception as e:
                            log(f'Jetway {title}: rig not converted ({e}).', 'warning')
                        by_model[same] = jw
            built[key] = jw
            if jw is None:
                missing.add(title)
        if built[key] is not None:
            instances.append((built[key], lat, lon, hdg)); placed += 1
    ok = sum(1 for v in built.values() if v is not None)
    log(f'Airport-record jetways: {placed} of {len(jetways)} placed as working X-Plane jetways '
        f'({ok} jetway type(s) converted from the package SimObjects).', 'info')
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
