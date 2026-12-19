"""Objects placed more than once set their whole material in the header (GLOBAL_*), so X-Plane can draw the copies together
(shizumaat fork, owner 2026-12-19). Its OBJ8 specification: "Global attributes are hardware-instancing friendly", an ATTR_ is not,
and they are no better for an object used only once, so those stay as they are."""
import collections
import csv
import re

# the per-part line and the header line that says the same for a whole object
SAME = {'ATTR_no_blend': 'GLOBAL_no_blend', 'ATTR_shiny_rat': 'GLOBAL_specular', 'ATTR_no_shadow': 'GLOBAL_no_shadow'}
PLAIN = {'ATTR_LOD', 'ATTR_layer_group'}                    # neither is a state of the material
BODY = re.compile(r'^(ATTR_\w+|ANIM_\w+|LIGHT_\w+|LIGHTS|LINES|TRIS|EMITTER|MAGNET|SMOKE_\w+)\b')


def rewrite(lines):
    """the object's lines with its one material in the header; None when parts of it differ or it has more than a mesh"""
    tris = [i for i, l in enumerate(lines) if l.startswith('TRIS')]
    head = next((i for i, l in enumerate(lines) if l.startswith('POINT_COUNTS')), None)
    if len(tris) != 1 or head is None:
        return None
    new, drop = [], set()
    for i, l in enumerate(lines):
        m = BODY.match(l)
        if not m or m[1] in PLAIN or i == tris[0]:
            continue
        g = SAME.get(m[1])
        if not g or i > tris[0] or any(n.split()[0] == g for n in new):
            return None
        drop.add(i)
        if not any(h.split()[:1] == [g] for h in lines[:head]):
            new.append(' '.join([g] + l.split()[1:]))
    if not drop:
        return None
    return lines[:head] + new + [l for i, l in enumerate(lines[head:], head) if i not in drop]


def placed(pack):
    """{object file name: placements} from the list of what was placed (a part's name is followed by @height)"""
    out = collections.Counter()
    with open(pack / 'msfs2xp_placements.csv', newline='', errors='replace') as f:
        for row in csv.DictReader(f):
            out.update(part.split('@')[0] + '.obj' for part in (row.get('final_parts') or '').split())
    return out


def apply(pack, placed, log=lambda m, lvl='info': print(m)):
    """placed: {object file name: how often the scenery places it}. Returns (files rewritten, their placements)"""
    files = copies = 0
    for p in sorted((pack / 'objects').glob('*.obj')):
        n = placed.get(p.name, 0)
        if n < 2:
            continue
        out = rewrite(p.read_text(errors='replace').splitlines())
        if out:
            p.write_text('\n'.join(out) + '\n'); files += 1; copies += n
    if files:
        log(f"Repeated objects: {files} model part(s) placed {copies} time(s) now set their material once, so X-Plane can draw "
            f"the copies together.")
    return files, copies
