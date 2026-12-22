"""Our own plants in place of MSFS stock ones that X-Plane has nothing like (fork, owner 2026-12-22: KMRY's Del Monte Aviation "needs ...
vegetations", "following x-plane 12's style"). MSFS names no stock object in a package, only its GUID; data/plants/plants.json says which
plant each GUID was taken for and why.

Trees and shrubs become X-Plane 12 forests with one tree at each point: 3-D near, a billboard far off, wind, seasons. A forest stands on the
ground and can't scale a tree, so each size and depth the author used gets its own file, cut from ours. The planter and its palm are objects."""
import json
import math
import re
import shutil
from pathlib import Path

FOREST_DIR = "plants"
POINTS = 767                    # DSF: full density, one tree at each point
MAX_CUTS = 8                    # sizes and depths kept of one plant; nearer ones are rounded together
SEASONS = ("spr", "sum", "fal", "win")


def key(guid):
    return str(guid or "").strip().strip("{}").replace("-", "").lower()


def _listed(plants_dir):
    try:
        return {key(g): v["plant"] for g, v in json.loads((Path(plants_dir) / "plants.json").read_text(encoding="utf-8"))["plants"].items()}
    except (OSError, ValueError, KeyError):
        return {}


def cut(text, scale, sink):
    """a forest file's plant at this scale, sunk this many metres into the ground (negative: raised)"""
    out, height, span = [], None, None
    for line in text.splitlines():
        f = line.split()
        if f and f[0] == "SCALE_Y":
            span = float(f[1])
        elif f and f[0] == "VERTEX":
            x, y, z = (float(q) * scale for q in f[1:4]); line = " ".join(["VERTEX", f"{x:.4f}", f"{y - sink:.4f}", f"{z:.4f}", *f[4:]])
        elif f and f[0] == "MESH":                            # a small plant bends more: X-Plane's own go from 1 at 10 m to 2 at 1 m
            f[6] = f"{min(2.0, float(f[6]) * scale ** -.35):.2f}"; line = " ".join(f)
        elif f and f[0] == "TREE":
            t, h, tall = float(f[2]), float(f[4]), float(f[7]) * scale; height = tall - sink; low = h * max(0.0, sink) / tall
            f[2], f[4], f[7], f[8] = f"{t + low:.0f}", f"{h - low:.0f}", f"{height:.2f}", f"{height:.2f}"; line = " ".join(f)
        out.append(line)
    return "\n".join(out) + "\n"


def _rounded(sizes):
    """{(scale, sink): (scale, sink)}: at most MAX_CUTS different ones, rounded no more than that takes"""
    for step in (.02, .05, .1, .15, .2, .3, .5, 1.0):
        r = {s: (max(step, round(s[0] / step) * step) if step > .02 else s[0], round(s[1] / step) * step) for s in sizes}
        if len(set(r.values())) <= MAX_CUTS:
            break
    return r


def plant(placements, plants_dir, pack, picks=(), log=print):
    """(placements without the trees and shrubs, [(forest path, POINTS, [(lat, lon)])]): writes the forests, their pictures and the library
    entries that give them seasons into pack"""
    plants_dir, pack = Path(plants_dir), Path(pack); listed = _listed(plants_dir); chosen = {key(k) for k in picks}; use, rest = {}, []
    for p in placements:
        name = listed.get(key(p.get("guid"))); seasonal = name and (plants_dir / f"{name}_sum.for").is_file()
        if not name or key(p.get("guid")) in chosen or not (seasonal or (plants_dir / f"{name}.for").is_file()):
            rest.append(p); continue
        # a height the author gave above sea level says nothing about how deep it stands: on the ground then
        sink = 0.0 if p.get("is_agl") is False else -float(p.get("height_offset", 0.0) or 0.0)
        use.setdefault(name, []).append((p, (round(float(p.get("scale", 1.0) or 1.0), 3), round(sink, 2))))
    if not use:
        return rest, []
    folder = pack / FOREST_DIR; folder.mkdir(parents=True, exist_ok=True); exports, out = [], []
    where = "msfs2xp/" + re.sub(r"[^A-Za-z0-9]+", "_", pack.name).strip("_") + "/"              # this pack's own: two packs must not share a name
    for name, items in sorted(use.items()):
        sizes = _rounded({s for _p, s in items}); files = {s: plants_dir / f"{name}_{s}.for" for s in SEASONS} if (plants_dir / f"{name}_sum.for").is_file() else {None: plants_dir / f"{name}.for"}
        texts = {s: f.read_text(encoding="utf-8") for s, f in files.items()}; tall = float(re.search(r"^TREE (?:\S+ ){6}(\S+)", next(iter(texts.values())), re.M)[1])
        for t in {w for text in texts.values() for w in re.findall(r"\S+\.png", text)}:
            shutil.copyfile(plants_dir / t, folder / t)
        for n, size in enumerate(sorted(set(sizes.values())), 1):
            pts = [(p["lat"], p["lon"]) for p, s in items if sizes[s] == size]
            if tall * size[0] - size[1] < .15:                  # wholly under the ground: the author hid it
                continue
            for s, text in texts.items():
                f = f"{name}_{n}_{s}.for" if s else f"{name}_{n}.for"; (folder / f).write_text(cut(text, *size), encoding="utf-8", newline="\n")
                exports.append(f"EXPORT_SEASON {s} {where}{name}_{n}.for {FOREST_DIR}/{f}" if s else f"EXPORT {where}{name}_{n}.for {FOREST_DIR}/{f}")
            by = {}
            for q in pts:
                by.setdefault((math.floor(q[0]), math.floor(q[1])), []).append(q)
            out += [(f"{where}{name}_{n}.for", POINTS, q[i:i + 200]) for q in by.values() for i in range(0, len(q), 200)]
    lib = pack / "library.txt"; old = "\n".join(l for l in lib.read_text(encoding="utf-8").rstrip().splitlines() if where not in l) if lib.is_file() else "A\n800\nLIBRARY\n"
    lib.write_text(old + "\n" + "\n".join(exports) + "\n", encoding="utf-8", newline="\n")
    log(f"{sum(map(len, use.values()))} plant(s) MSFS only names by number planted as our own X-Plane 12 trees: {', '.join(sorted(use))} (guessed, see data/plants/plants.json).", "info")
    return rest, out


def register(placements, plants_dir, obj_dir, tex_dir, stems_map, guid_map, resolve, picks=(), log=print):
    """Copy the plants that are objects into the pack and add them to stems_map / guid_map, like models the package brought itself: the
    author's size, height and turn apply (obj_scale, pipeline). A model the package has and the user's own pick come first. Returns how many."""
    plants_dir = Path(plants_dir); plants = _listed(plants_dir); chosen = {key(k) for k in picks}; n = 0; stems = set()
    for p in placements:
        g = key(p.get("guid"))
        if g not in plants or g in chosen or resolve(p) in stems_map and resolve(p) not in stems or not (plants_dir / f"{plants[g]}.obj").is_file():
            continue
        stem = plants[g]
        if stem not in stems:
            text = (plants_dir / f"{stem}.obj").read_text(encoding="utf-8")
            texture = next(line.split()[1] for line in text.splitlines() if line.startswith("TEXTURE "))
            (Path(obj_dir) / f"{stem}.obj").write_text(text.replace(f"TEXTURE {texture}", f"TEXTURE ../textures/{texture}", 1), encoding="utf-8")
            shutil.copyfile(plants_dir / texture, Path(tex_dir) / texture)
            stems_map[stem] = [stem]; stems.add(stem)
        guid_map[p["guid"]] = stem; n += 1
    if n:
        log(f"{n} planter piece(s) MSFS only names by number placed as our own models: {', '.join(sorted(stems))}.", "info")
    return n
