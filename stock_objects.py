#!/usr/bin/env python3
"""Stock MSFS library objects: GUID -> name table from the collector zip.

A placement in a third-party airport package often points at a stock MSFS
library model (a light pole, a fence panel, a tree) by GUID alone, with no
title. Those names exist only inside an MSFS install, so a friend with the
sim runs MSFS_Stock_Collector.exe (XPAirportBuilder repo,
tools/msfs_stock_collector) and sends back MSFS_stock_objects_<date>.zip.
This module turns that zip into data/msfs_stock_objects.json:

    {"objects": {"<32-hex guid>": {"name": ..., "package": ..., "size_m": [x, up, z],
                                   "lights": n, "tris": n}, ...}}

The GUID key is the 32-hex form bgl_extractor stores in a placement's
'guid' field (the raw 16 bytes, not the MS text form).

Used by pipeline.load_simprop_names (name fallback for blank-title
placements: unresolved_objects.json titles and keyword substitution) and
pick_replacements (shows the name and size).

    python stock_objects.py import MSFS_stock_objects_*.zip [--out data/msfs_stock_objects.json]
    python stock_objects.py report PACKAGE_DIR [...]       # coverage of unresolved_objects.json
    python stock_objects.py annotate                       # add msfs_name to data/object_replacements.json
"""
import argparse
import csv
import io
import json
import sys
import zipfile
from pathlib import Path

import app_paths

# Same data folder pipeline reads object_replacements.json from.
_SCRIPT_DIR = app_paths.program_dir()
DEFAULT_TABLE = _SCRIPT_DIR / "data" / "msfs_stock_objects.json"

_cache = {}


def norm_guid(g):
    """Any GUID spelling -> 32-hex stored form. Accepts the stored form
    itself (32 hex, no dashes) or the MS text form with dashes/braces,
    whose first three groups are little-endian."""
    s = str(g or "").strip().strip("{}").lower()
    if "-" not in s:
        return s if len(s) == 32 else ""
    x = s.replace("-", "")
    try:
        b = bytes.fromhex(x)
    except ValueError:
        return ""
    if len(b) != 16:
        return ""
    return (b[0:4][::-1] + b[4:6][::-1] + b[6:8][::-1] + b[8:16]).hex()


def _rows(z, name):
    try:
        text = z.read(name).decode("utf-8", errors="ignore")
    except KeyError:
        return []
    return list(csv.DictReader(io.StringIO(text)))


def _num(v):
    try:
        return round(float(v), 2)
    except (TypeError, ValueError):
        return None


def import_zips(zip_paths):
    """{guid_hex: entry} from one or more collector zips. Library models win
    over loose model XML and prop containers; a named entry wins over an
    unnamed one; earlier zips win ties."""
    objects, sources = {}, []

    def put(g, entry):
        g = norm_guid(g)
        if not g:
            return
        prev = objects.get(g)
        if prev is None or (not prev.get("name") and entry.get("name")):
            objects[g] = entry

    for zp in zip_paths:
        with zipfile.ZipFile(zp) as z:
            try:
                summary = json.loads(z.read("summary.json"))
            except (KeyError, ValueError):
                summary = {}
            sources.append({"zip": Path(zp).name, "tool_version": summary.get("tool_version"),
                            "scanned": summary.get("scanned"), "counts": summary.get("counts")})
            for r in _rows(z, "objects.csv"):
                size = [_num(r.get("size_x_m")), _num(r.get("size_y_up_m")), _num(r.get("size_z_m"))]
                e = {"name": r.get("name") or "", "package": r.get("package") or "", "kind": "model"}
                if all(v is not None for v in size):
                    e["size_m"] = size
                if (r.get("light_count") or "0") not in ("", "0"):
                    e["lights"] = int(r["light_count"])
                if r.get("triangles"):
                    e["tris"] = int(float(r["triangles"]))
                put(r.get("guid_hex") or r.get("guid_ms"), e)
            for fname, kind in (("model_xml.csv", "model_xml"), ("simprop_containers.csv", "simprop")):
                for r in _rows(z, fname):
                    g = norm_guid(r.get("guid_hex") or r.get("guid_ms"))
                    if g and g not in objects:
                        put(g, {"name": r.get("name") or "", "package": r.get("package") or "", "kind": kind})
    return objects, sources


def write_table(objects, sources, out=DEFAULT_TABLE):
    payload = {
        "_comment": "Stock MSFS library objects by placement GUID (32-hex stored form), imported "
                    "from MSFS_Stock_Collector zips by stock_objects.py. Names only: X-Plane "
                    "replacements live in object_replacements.json.",
        "sources": sources,
        "objects": dict(sorted(objects.items())),
    }
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, separators=(",", ":"), ensure_ascii=False), encoding="utf-8")
    _cache.clear()
    return out


def load_stock_objects(path=DEFAULT_TABLE):
    """{guid_hex: entry}; {} if the table isn't there. Cached per path."""
    key = str(path)
    if key not in _cache:
        try:
            raw = json.loads(Path(path).read_text(encoding="utf-8"))
            objs = raw.get("objects", {}) if isinstance(raw, dict) else {}
            _cache[key] = objs if isinstance(objs, dict) else {}
        except (OSError, ValueError):
            _cache[key] = {}
    return _cache[key]


def stock_names(path=DEFAULT_TABLE):
    """{guid_hex: name} for every named stock object."""
    return {g: e["name"] for g, e in load_stock_objects(path).items()
            if isinstance(e, dict) and e.get("name")}


def describe(guid, path=DEFAULT_TABLE):
    """'Light_Pole_01 (fs-base, 0.6 x 12 x 0.6 m, 2 lights)' or ''."""
    e = load_stock_objects(path).get(norm_guid(guid))
    if not e:
        return ""
    bits = [e.get("package") or ""]
    if e.get("size_m"):
        bits.append(" x ".join(f"{v:g}" for v in e["size_m"]) + " m")
    if e.get("lights"):
        bits.append(f"{e['lights']} light(s)")
    extra = ", ".join(b for b in bits if b)
    return f"{e.get('name') or '?'}" + (f" ({extra})" if extra else "")


def coverage(pkg_dir, path=DEFAULT_TABLE):
    """(rows, stats) for a package's unresolved_objects.json: each row is
    {key, count, title, stock_name, info, substitution}."""
    import pipeline  # only for the keyword table; keeps import of this module light
    raw = json.loads((Path(pkg_dir) / "unresolved_objects.json").read_text(encoding="utf-8"))
    table = load_stock_objects(path)
    rows, named_kinds, named_uses, total_uses = [], 0, 0, 0
    for o in raw.get("objects", []):
        g = norm_guid(o.get("guid") or o.get("key"))
        e = table.get(g) or {}
        name = e.get("name") or ""
        sub = pipeline.resolve_library_substitution(name) if name else None
        total_uses += o.get("count", 0)
        if name:
            named_kinds += 1
            named_uses += o.get("count", 0)
        rows.append({"key": o.get("key"), "count": o.get("count", 0), "title": o.get("title") or "",
                     "stock_name": name, "info": describe(g, path) if e else "",
                     "substitution": sub if isinstance(sub, str) else ""})
    stats = {"kinds": len(rows), "named_kinds": named_kinds, "uses": total_uses, "named_uses": named_uses,
             "auto_substituted": sum(1 for r in rows if r["substitution"])}
    return rows, stats


def annotate_replacements(path=DEFAULT_TABLE, repl=_SCRIPT_DIR / "data" / "object_replacements.json"):
    """Adds msfs_name (and msfs_size_m) to each GUID entry of the shipped
    object_replacements.json that the stock table names. library_path is
    never changed. Returns how many entries were annotated."""
    raw = json.loads(Path(repl).read_text(encoding="utf-8"))
    entries = raw.get("replacements", {})
    table = load_stock_objects(path)
    n = 0
    for k, v in entries.items():
        e = table.get(norm_guid(k))
        if not e or not e.get("name"):
            continue
        if not isinstance(v, dict):
            v = entries[k] = {"library_path": v}
        v["msfs_name"] = e["name"]
        if e.get("size_m"):
            v["msfs_size_m"] = e["size_m"]
        n += 1
    Path(repl).write_text(json.dumps(raw, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    return n


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("import", help="collector zip(s) -> data/msfs_stock_objects.json")
    a.add_argument("zips", nargs="+")
    a.add_argument("--out", default=str(DEFAULT_TABLE))
    r = sub.add_parser("report", help="how much of a package's unresolved_objects.json the table names")
    r.add_argument("packages", nargs="+")
    r.add_argument("--table", default=str(DEFAULT_TABLE))
    r.add_argument("--top", type=int, default=40)
    n = sub.add_parser("annotate", help="add msfs_name to data/object_replacements.json entries")
    n.add_argument("--table", default=str(DEFAULT_TABLE))
    args = ap.parse_args(argv)

    if args.cmd == "import":
        objects, sources = import_zips(args.zips)
        out = write_table(objects, sources, args.out)
        named = sum(1 for e in objects.values() if e.get("name"))
        print(f"{len(objects):,} stock objects ({named:,} named) -> {out}")
    elif args.cmd == "report":
        for pkg in args.packages:
            rows, st = coverage(pkg, args.table)
            print(f"\n{pkg}: {st['named_kinds']}/{st['kinds']} unresolved kinds named "
                  f"({st['named_uses']}/{st['uses']} placements); "
                  f"{st['auto_substituted']} now match the built-in keyword table")
            for row in rows[:args.top]:
                print(f"  {row['count']:>6}  {row['key']}  {row['info'] or '(not in stock table)'}"
                      + (f"  -> {row['substitution']}" if row["substitution"] else ""))
    elif args.cmd == "annotate":
        print(f"annotated {annotate_replacements(args.table)} entr(ies) in data/object_replacements.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
