"""
Fences from the X-Plane Global Airports (gateway) scenery added to a converted tile (shizumaat fork, MIT).

MSFS draws an airport's perimeter fence from stock library objects whose names are not known here, so a conversion
has no fence at all (Noah, KMFR 2026-12-17). When the gateway airport is the same airport (runways matched by
apt_native), its fence facades (lib/airport/Common_Elements/Fence_Facades/*.fac) near the airport are copied into the
converted DSF tile: the tile is turned to text with Laminar's DSFTool, the fence polygons appended, and encoded again.
Nothing changes when DSFTool or the gateway tile can't be found.
"""
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

FENCE_PREFIX = "lib/airport/Common_Elements/Fence_Facades/"


def dsftool():
    """Laminar's DSFTool: $DSFTOOL, then XPTerrainBuilder's copy, then PATH. None if missing."""
    sub, exe = {"darwin": ("mac", "DSFTool"), "win32": ("win", "DSFTool.exe")}.get(sys.platform, ("lin", "DSFTool"))
    for p in (os.environ.get("DSFTOOL"),
              os.path.join(os.environ.get("XPTB_ROOT") or os.path.expanduser("~/XPTerrainBuilder"), "Ortho4XP", "Utils", sub, exe),
              shutil.which(exe)):
        if p and os.path.isfile(p):
            return p
    return None


def _to_text(tool, dsf, txt):
    r = subprocess.run([tool, "--dsf2text", str(dsf), str(txt)], capture_output=True, text=True)
    return r.returncode == 0 and Path(txt).is_file()


def fence_polygons(text, box):
    """[(def path, [lines of one BEGIN_POLYGON..END_POLYGON block])] for fence facades with a point inside box
    (lat0, lat1, lon0, lon1)."""
    defs, out, cur = [], [], None
    for line in text.splitlines():
        f = line.split()
        if not f:
            continue
        if f[0] == "POLYGON_DEF":
            defs.append(f[1])
        elif f[0] == "BEGIN_POLYGON":
            d = defs[int(f[1])]
            cur = [d, [line], False] if d.startswith(FENCE_PREFIX) else None
        elif cur is not None:
            cur[1].append(line)
            if f[0] == "POLYGON_POINT":
                lon, lat = float(f[1]), float(f[2])
                if box[0] <= lat <= box[1] and box[2] <= lon <= box[3]:
                    cur[2] = True
            elif f[0] == "END_POLYGON":
                if cur[2]:
                    out.append((cur[0], cur[1]))
                cur = None
    return out


def add(dsf_path, xplane_root, box, log=print):
    """Copy the gateway's fences inside box into dsf_path (one converted tile). Returns the count added."""
    tool = dsftool()
    if tool is None or not xplane_root:
        return 0
    dsf_path = Path(dsf_path)
    gw = Path(xplane_root) / "Global Scenery" / "Global Airports" / "Earth nav data" / dsf_path.parent.name / dsf_path.name
    if not gw.is_file() or not dsf_path.is_file():
        return 0
    with tempfile.TemporaryDirectory() as td:
        gtxt, mtxt, out = Path(td) / "gw.txt", Path(td) / "mine.txt", Path(td) / "new.dsf"
        if not (_to_text(tool, gw, gtxt) and _to_text(tool, dsf_path, mtxt)):
            return 0
        fences = fence_polygons(gtxt.read_text(errors="replace"), box)
        if not fences:
            return 0
        lines = mtxt.read_text(errors="replace").splitlines()
        defs = [l.split()[1] for l in lines if l.startswith("POLYGON_DEF ")]
        new_defs = []
        for d, _b in fences:
            if d not in defs and d not in new_defs:
                new_defs.append(d)
        index = {d: i for i, d in enumerate(defs + new_defs)}
        last_def = max((i for i, l in enumerate(lines) if l.startswith(("POLYGON_DEF ", "OBJECT_DEF ",
                                                                         "TERRAIN_DEF ", "NETWORK_DEF ", "RASTER_DEF "))),
                       default=None)
        if last_def is None:
            return 0
        # DSFTool wants every POLYGON_DEF after the OBJECT_DEFs, in index order
        lines[last_def + 1:last_def + 1] = [f"POLYGON_DEF {d}" for d in new_defs]
        for d, block in fences:
            f = block[0].split()
            lines.append(" ".join(["BEGIN_POLYGON", str(index[d])] + f[2:]))
            lines += block[1:]
        mtxt.write_text("\n".join(lines) + "\n")
        r = subprocess.run([tool, "--text2dsf", str(mtxt), str(out)], capture_output=True, text=True)
        if r.returncode != 0 or not out.is_file() or out.stat().st_size == 0:
            log(f"Gateway fences not added to {dsf_path.name} (DSFTool: {(r.stderr or r.stdout).strip()[:200]}).", "warning")
            return 0
        shutil.copyfile(out, dsf_path)
    log(f"{len(fences)} fence(s) from the X-Plane gateway airport added to {dsf_path.name}.", "info")
    return len(fences)
