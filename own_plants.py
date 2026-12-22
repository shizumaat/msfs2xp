"""Our own plants in place of MSFS stock ones that X-Plane has nothing like (fork, owner 2026-12-22: KMRY's Del Monte Aviation "needs ...
vegetations"). MSFS names no stock object in a package, only its GUID; data/plants/plants.json says which plant each GUID was taken for
and why. They are registered like models the package brought itself, so the author's size, height and turn apply (obj_scale, pipeline)."""
import json
import shutil
from pathlib import Path


def _key(guid):
    return str(guid or "").strip().strip("{}").replace("-", "").lower()


def register(placements, plants_dir, obj_dir, tex_dir, stems_map, guid_map, resolve, picks=(), log=print):
    """Copy the plants these placements need into the pack and add them to stems_map / guid_map. A model the package has, and the
    user's own pick for the object (picks), come first. Returns how many placements get a plant."""
    plants_dir = Path(plants_dir)
    try:
        plants = {_key(g): v["plant"] for g, v in json.loads((plants_dir / "plants.json").read_text(encoding="utf-8"))["plants"].items()}
    except (OSError, ValueError, KeyError):
        return 0
    chosen = {_key(k) for k in picks}; n = 0; stems = set()
    for p in placements:
        g = _key(p.get("guid"))
        if g not in plants or g in chosen or resolve(p) in stems_map and resolve(p) not in stems:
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
        log(f"{n} plant(s) MSFS only names by number placed as our own models: {', '.join(sorted(stems))} (guessed, see data/plants/plants.json).", "info")
    return n
