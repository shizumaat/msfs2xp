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
    n_types = len({t.lower() for _a, _b, _c, t in jetways})
    for i, (lat, lon, hdg, title) in enumerate(jetways, 1):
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
# row). Offsets measured at KMFR gates 4 and 5 against imagery: the rotunda stands about STOCK_FWD m ahead of and
# STOCK_RIGHT m to the right of the placement point along its heading, and the tunnel parks pointing back past it.
STOCK_FWD, STOCK_RIGHT, STOCK_TUNNEL_OFFSET, STOCK_LENGTH = 5.0, 16.0, -107.0, 17.0


def stock_rows(jetways, pkg, have=()):
    """apt.dat 1500 rows for jetways whose SimObject title is not in the package (and not in have, the titles that
    were converted). Returns (rows, titles used)."""
    idx = index(pkg)
    rows, used = [], set()
    for lat, lon, hdg, title in jetways:
        key = title.lower()
        if key in idx or key in have or "jetway" not in key:
            continue
        h = math.radians(hdg)
        de = STOCK_FWD * math.sin(h) + STOCK_RIGHT * math.cos(h)
        dn = STOCK_FWD * math.cos(h) - STOCK_RIGHT * math.sin(h)
        m_lat = 111132.0
        m_lon = 111320.0 * math.cos(math.radians(lat))
        r_lat, r_lon = lat + dn / m_lat, lon + de / m_lon
        tunnel = (hdg + STOCK_TUNNEL_OFFSET) % 360.0
        size, length = jetway_rig.valid_size(0, STOCK_LENGTH)
        rows.append(f"1500 {r_lat:.8f} {r_lon:.8f} {tunnel:.1f} 0 {size} {tunnel:.1f} {length:.2f} {tunnel:.1f}")
        used.add(title)
    return rows, used
