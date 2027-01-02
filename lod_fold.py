"""Distance models folded into the objects they take over from (shizumaat fork, owner 2027-01-01: EFHK at 20 frames a second).

distance_models places every lighter version as an object of its own, and each of those draws a 1 mm triangle where the near one is
drawn (mesh_ir.nothing_near). At EFHK that was one draw call in five near the terminal. Where a part of a lighter version has the
pictures of a part of the nearer one and stands in the same places, its mesh becomes a further ATTR_LOD range of that part: one
object, no triangle drawn for nothing. Runs on the finished pack, before the materials move to the header (repeat_draw); the far
object's placements leave the DSFs, the list of placements and the numbering of msfs_terrain.geojson."""
import collections
import csv
import hashlib
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

import distance_models
import gateway_fences
from mesh_convert import mesh_ir

_OBJECT = ("OBJECT", "OBJECT_AGL", "OBJECT_MSL")
_NO = ("ATTR_draped", "ATTR_layer_group_draped", "ATTR_manip", "ANIM_trans", "ANIM_rotate", "ANIM_keyframe", "LIGHT", "LINES", "EMITTER", "SMOKE", "MAGNET")
# what a range before may have set, back to how X-Plane starts an object
_RESET = (("ATTR_no_cull", "ATTR_cull"), ("ATTR_no_blend", "ATTR_blend"), ("ATTR_no_shadow", "ATTR_shadow"),
          ("ATTR_poly_os", "ATTR_poly_os 0"), ("ATTR_light_level", "ATTR_light_level_reset"), ("ATTR_shiny_rat", "ATTR_shiny_rat 0"))
_PICTURE = re.compile(r"^(TEXTURE\w*)\s+(.*\S)")


def model_of(stem):
    """The name the near model and its lighter versions share, without the ids"""
    return re.split(r"_FAR_|_[0-9a-f]{32}", stem)[0]


class Obj:
    """An OBJ in parts: header, VT rows, indices and, per range, (near, far, lines)"""

    def __init__(self, text):
        self.head, self.vt, self.idx, self.ranges = [], [], [], []
        self.ok, self.first = True, []; cur = self.first; counts = False
        for l in text.split("\n"):
            s = l.strip()
            if not s:
                continue
            w = s.split()
            if w[0] == "POINT_COUNTS":
                counts = True; self.ok &= w[2:4] == ["0", "0"]
            elif not counts:
                self.head.append(s)
            elif w[0] == "VT":
                self.vt.append(s)
            elif w[0] in ("IDX", "IDX10"):
                self.idx += w[1:]
            elif w[0] == "ATTR_LOD":
                cur = []; self.ranges.append((float(w[1]), float(w[2]), cur))
            else:
                cur.append(s)
        self.ok &= counts and bool(self.ranges)

    def filler(self):
        """Is the first range only the triangle drawn for nothing?"""
        if len(self.ranges) != 2:
            return False
        w = [l.split() for l in self.ranges[0][2]]; n = [int(l[2]) for l in w if l[0] == "TRIS"]           # twice where glass has a day and a night
        return 0 < sum(n) <= 9 and all(l[0] in ("TRIS", "ANIM_begin", "ANIM_end", "ANIM_hide", "ANIM_show") for l in w)

    def text(self):
        out = self.head + [f"POINT_COUNTS {len(self.vt)} 0 0 {len(self.idx)}", ""] + self.vt
        full = len(self.idx) // 10 * 10
        out += ["IDX10 " + " ".join(self.idx[i:i + 10]) for i in range(0, full, 10)] + [f"IDX {i}" for i in self.idx[full:]] + [""] + self.first
        for a, b, lines in self.ranges:
            out += [f"ATTR_LOD {a:.0f} {b:.0f}"] + lines
        return "\n".join(out) + "\n"


def _look(obj, folder, sums):
    """What two objects must share: the pictures by content and the rest of the header that says how they are read"""
    out = []
    for l in obj.head:
        m = _PICTURE.match(l)
        if m:
            f = (folder / m[2]).resolve()
            if f not in sums:
                sums[f] = hashlib.md5(f.read_bytes()).hexdigest() if f.is_file() else str(f)
            out.append((m[1], sums[f]))
        elif not l.startswith(("#", "DECAL")) and l not in ("I", "A", "800", "OBJ"):
            out.append((l, ""))
    return tuple(sorted(out))


def add_range(near, far):
    """far's mesh as the last range of near. Both keep their own triangles; the material is said again from nothing"""
    a, b, lines = far.ranges[-1]; v, i = len(near.vt), len(near.idx); last = near.ranges[-1][1]
    if a > last:                                           # a level between them is an object of its own
        near.vt += [l.rstrip("\n") for l in mesh_ir.nothing_near(near.vt[0].split()[1:4])]; near.idx += [str(v + k) for k in range(3)]
        near.ranges.append((last, a, [f"TRIS {i} 3"])); v, i = len(near.vt), len(near.idx)
    near.vt += far.vt; near.idx += [str(int(k) + v) for k in far.idx]
    state = lambda L: [l for l in L if not l.startswith(("TRIS", "LIGHT"))]
    said = {l.split()[0] for L in [near.first, *(r[2] for r in near.ranges)] for l in L}; own = far.first + lines
    if all(state(r[2]) in ([], state(own)) for r in near.ranges) and not state(near.first):
        said = set()                                       # the same material in every range: repeat_draw says it once, in the header
    new = [back for name, back in _RESET if name in said] + own
    near.ranges.append((a, b, [f"TRIS {int(l.split()[1]) + i} {l.split()[2]}" if l.startswith("TRIS") else l for l in new]))


def fold_files(obj_dir, places):
    """Folds the objects of a folder. places: {stem: its placements, sorted}. Returns {far stem: the stem that took it}"""
    obj_dir = Path(obj_dir); family = collections.defaultdict(list)
    for s in places:
        family[model_of(s)].append(s)
    taken, sums = {}, {}
    for model, stems in family.items():
        if not any(distance_models.is_far(s) for s in stems):
            continue
        objs = {}
        for s in stems:
            try:
                o = Obj((obj_dir / f"{s}.obj").read_text(encoding="utf-8", errors="replace"))
            except OSError:
                continue
            if o.ok and (not distance_models.is_far(s) or o.filler() and not any(l.startswith(_NO) for l in o.first + o.ranges[-1][2])) \
                    and not any(l.startswith(_NO[:6]) for l in o.first + [l for r in o.ranges for l in r[2]]):
                objs[s] = o
        at = collections.defaultdict(list); changed = set()
        for s in sorted(objs, key=lambda s: (distance_models.is_far(s), objs[s].ranges[-1][0], s)):
            o = objs[s]; key = (_look(o, obj_dir, sums), places[s])
            if distance_models.is_far(s):
                to = next((t for t in at[key] if objs[t].ranges[-1][1] <= o.ranges[-1][0]), None)
                if to:
                    add_range(objs[to], o); taken[s] = to; changed.add(to); continue
            at[key].append(s)
        for s in changed:
            (obj_dir / f"{s}.obj").write_text(objs[s].text(), encoding="utf-8")
    return taken


def _tile(text):
    """(definitions, [(line number, definition, its placement)]) of a DSF's text"""
    defs, rows = [], []
    for n, l in enumerate(text):
        w = l.split()
        if w and w[0] == "OBJECT_DEF":
            defs.append(l.split(None, 1)[1].strip())
        elif w and w[0] in _OBJECT:
            rows.append((n, int(w[1]), (w[0], *(w[2:]))))
    return defs, rows


def without(text, gone):
    """The DSF's text without the objects of these definitions"""
    defs, rows = _tile(text); keep = [d for d in defs if d not in gone]; number = {n: keep.index(d) for n, d in enumerate(defs) if d in set(keep)}
    drop = {n for n, d, _ in rows if d not in number}; of = {n: d for n, d, _ in rows}; out = []
    for n, l in enumerate(text):
        if n in drop or l.startswith("OBJECT_DEF ") and l.split(None, 1)[1].strip() in gone:
            continue
        if n in of:
            w = l.split(); w[1] = str(number[of[n]]); l = " ".join(w)
        out.append(l)
    return out


def leave_out(doc, names, tiles, gone):
    """Takes the rows of these objects out of the terrain file's numbers (terrain_write.write's doc, names and tiles)"""
    import terrain_write
    for name in list(names):
        kept = [n for n, ref in enumerate(names[name]) if ref not in gone]; at = {n: k for k, n in enumerate(kept)}; d = doc["objects"].get(name)
        if d is not None:
            for key, runs in d["fixed"].items():
                new = []
                for k in (at[n] for a, b in runs for n in range(a, b + 1) if n in at):
                    if new and new[-1][1] == k - 1:
                        new[-1][1] = k
                    else:
                        new.append([k, k])
                d["fixed"][key] = new
            d["fixed"] = {k: v for k, v in d["fixed"].items() if v}
            if "stated_over_ground" in d:
                d["stated_over_ground"] = {n: v for n, v in d["stated_over_ground"].items() if int(n) in at}
                if "height_unstated" in d:
                    d["height_unstated"] = [n for n in d["height_unstated"] if n in at]
            for o in doc.get("model_outlines", ()):
                if o["tile"] == name:
                    o["rows"] = [n for n in o["rows"] if n in at]
            if "model_outlines" in doc:
                doc["model_outlines"] = [o for o in doc["model_outlines"] if o["tile"] != name or o["rows"]]
            terrain_write._renumber(doc, name, at)
        names[name] = [names[name][n] for n in kept]; tiles[name] = [tiles[name][n] for n in kept]


def apply(pack, shaped=None, log=print):
    """Returns how many objects were folded. shaped: terrain_write.write's (doc, air, routes, names, tiles), changed to match"""
    pack = Path(pack); obj_dir = pack / "objects"; tool = gateway_fences.dsftool(); dsfs = sorted((pack / "Earth nav data").glob("*/*.dsf"))
    if tool is None or not dsfs:
        return 0
    with tempfile.TemporaryDirectory() as td:
        td = Path(td); texts, places = {}, collections.defaultdict(list)
        for k, f in enumerate(dsfs):
            if not gateway_fences._to_text(tool, f, td / f"{k}.txt"):
                return 0
            texts[f] = (td / f"{k}.txt").read_text(errors="replace").splitlines(); defs, rows = _tile(texts[f])
            for _, d, at in rows:
                if defs[d].startswith("objects/"):
                    places[defs[d][8:-4]].append((k, *at))
        saved = td / "objects"; saved.mkdir()
        models = {model_of(s) for s in places if distance_models.is_far(s)}
        for s in places:
            if model_of(s) in models and (obj_dir / f"{s}.obj").is_file():
                shutil.copy2(obj_dir / f"{s}.obj", saved / f"{s}.obj")
        try:
            taken = fold_files(obj_dir, {s: tuple(sorted(p)) for s, p in places.items()}); gone = {f"objects/{s}.obj" for s in taken}; new = {}
            for k, f in enumerate(dsfs):
                if gone & set(_tile(texts[f])[0]):
                    (td / f"{k}.txt").write_text("\n".join(without(texts[f], gone)) + "\n"); q = td / f"{k}.dsf"
                    r = subprocess.run([tool, "--text2dsf", str(td / f"{k}.txt"), str(q)], capture_output=True, text=True)
                    if r.returncode or not q.is_file() or not q.stat().st_size:
                        raise OSError((r.stderr or r.stdout).strip()[-300:])
                    new[f] = q
        except Exception:
            for p in saved.iterdir():                      # nothing half folded
                shutil.copy2(p, obj_dir / p.name)
            raise
        for f, q in new.items():
            shutil.copyfile(q, f)
    for s in taken:
        (obj_dir / f"{s}.obj").unlink()
    table = pack / "msfs2xp_placements.csv"
    if taken and table.is_file():
        with open(table, newline="", encoding="utf-8", errors="replace") as f:
            R = csv.DictReader(f); rows, fields = list(R), R.fieldnames
        for r in rows:
            r["final_parts"] = " ".join(p for p in (r.get("final_parts") or "").split() if p.split("@")[0] not in taken)
        with open(table, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fields); w.writeheader(); w.writerows(rows)
    if taken and shaped:
        leave_out(shaped[0], shaped[3], shaped[4], gone)
    if taken:
        log(f"Distance models: {len(taken)} object(s) folded into the one they take over from ({sum(len(places[s]) for s in taken)} placement(s) fewer).", "info")
    return len(taken)
