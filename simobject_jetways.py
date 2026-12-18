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
# so it can not be converted. Its placement is then turned into one of X-Plane 12's own jetways (apt.dat 1500, no 1501
# row). Where the rotunda stands (Noah, KMFR 2026-12-17: "the model provides the point on the building where the
# jetways start"): on the terminal model's own jetway mount (jetway_mounts.find, a drum drawn with a jetway material),
# else at the placement point itself. The tunnel parks pointing at the stand the record names, else along the
# placement heading.
STOCK_LENGTH = 17.0
STOCK_RETRACT_M = 12.0     # the parked cab stops this far short of the stand's centre


def _bearing(lat1, lon1, lat2, lon2):
    m_lon = math.cos(math.radians(lat1))
    return math.degrees(math.atan2((lon2 - lon1) * m_lon, lat2 - lat1)) % 360.0


def stock_rows(jetways, pkg, have=(), stands=(), mount=None, log=None):
    """apt.dat 1500 rows for jetways whose SimObject title is not in the package (and not in have, the titles that
    were converted). stands: the layout's Parking list; mount(lat, lon) -> (lat, lon, radius, top) or None.
    Returns (rows, titles used)."""
    idx = index(pkg)
    rows, used = [], set()
    for jw in jetways:
        lat, lon, hdg, title = jw[:4]
        key = title.lower()
        if key in idx or key in have or "jetway" not in key:
            continue
        r_lat, r_lon, how = lat, lon, "placement point"
        found = mount(lat, lon) if mount else None
        if found:
            r_lat, r_lon, how = found[0], found[1], f"terminal's jetway mount ({found[2]:.1f} m drum)"
        stand = None
        if len(jw) > 4 and jw[4]:
            name_code, number = jw[4]
            cands = [s for s in stands if s.number == number and s.name_code == name_code] or \
                    [s for s in stands if s.number == number]
            if cands:
                stand = min(cands, key=lambda s: (s.lat - lat) ** 2 + (s.lon - lon) ** 2)
        if stand is not None:
            tunnel = _bearing(r_lat, r_lon, stand.lat, stand.lon)
            m_lat = 111132.0
            m_lon = 111320.0 * math.cos(math.radians(r_lat))
            dist = math.hypot((stand.lat - r_lat) * m_lat, (stand.lon - r_lon) * m_lon)
            want = max(5.0, min(STOCK_LENGTH, dist - STOCK_RETRACT_M))
        else:
            tunnel, want = hdg % 360.0, STOCK_LENGTH
        size, length = jetway_rig.valid_size(0, want)
        rows.append(f"1500 {r_lat:.8f} {r_lon:.8f} {tunnel:.1f} 0 {size} {tunnel:.1f} {length:.2f} {tunnel:.1f}")
        if log:
            log(f"Stock jetway {title} at gate {stand.display_name if stand else '?'}: rotunda on the {how}.", "info")
        used.add(title)
    return rows, used
