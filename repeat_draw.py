"""Objects placed more than once set their whole material in the header (GLOBAL_*), so X-Plane can draw the copies together
(shizumaat fork, owner 2026-12-19). Its OBJ8 specification: "Global attributes are hardware-instancing friendly", an ATTR_ is not,
and they are no better for an object used only once, so those stay as they are."""
import collections
import csv
import re

import finish_pool
import obj_numbers

# the per-part line and the header line that says the same for a whole object
SAME = {'ATTR_no_blend': 'GLOBAL_no_blend', 'ATTR_shiny_rat': 'GLOBAL_specular', 'ATTR_no_shadow': 'GLOBAL_no_shadow'}
PLAIN = {'ATTR_LOD', 'ATTR_layer_group'}                    # neither is a state of the material
BODY = re.compile(r'^(ATTR_\w+|ANIM_\w+|LIGHT_\w+|LIGHTS|LINES|TRIS|EMITTER|MAGNET|SMOKE_\w+)\b')


def rewrite(lines):
    """the object's lines with its one material in the header; None when parts of it differ or it has more than a mesh"""
    head = next((i for i, l in enumerate(lines) if l.startswith('POINT_COUNTS')), None)
    if head is None:
        return None
    parts = [[]]                                            # what each distance range draws
    for i, l in enumerate(lines[head + 1:], head + 1):
        if l.startswith('ATTR_LOD'):
            parts.append([])
        elif BODY.match(l) and BODY.match(l)[1] not in PLAIN:
            parts[-1].append(i)
    parts = [p for p in parts if p and not (len(p) == 1 and lines[p[0]].split()[::2] == ['TRIS', '3'])]                 # not a far model's nothing_near
    if not parts or any(not lines[p[-1]].startswith('TRIS') or sorted(lines[i] for i in p[:-1]) != sorted(lines[i] for i in parts[0][:-1]) for p in parts):
        return None
    ends = {p[-1] for p in parts}; told = {i for p in parts[1:] for i in p[:-1]}              # the same lines again in a further range
    fill = {i for i, l in enumerate(lines) if l.startswith('TRIS') and i not in ends and not any(i in p for p in parts)}
    new, drop = [], set()
    for i, l in enumerate(lines):
        m = BODY.match(l)
        if not m or m[1] in PLAIN or i in ends or i in fill:
            continue
        if i in told:
            drop.add(i); continue
        g = SAME.get(m[1])
        if not g or any(n.split()[0] == g for n in new):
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


# Copies of these get a slightly different brightness each (X-Plane's GLOBAL_tint: up to this much darker, per copy)
VARIED_RE = re.compile(r'(^|_)(cars?|vans?|trucks?|lorr(y|ies)|bus(es)?|cobus|gse|tugs?|carts?|dolly|dollies|trolleys?|uld|containers?|'
                       r'pallets?|crates?|box(es)?|cargo|baggage|luggage|loaders?|trailers?|vehicles?|cones?|barriers?)(_|\d|$)', re.I)
VARIETY = 0.18

# A part smaller than this share of its distance is a few pixels (5 on a 4K screen, 2.5 on an HD one): X-Plane stops drawing it
FADE_SHARE, FADE_LEAST_M = 0.0015, 300


def fade(lines):
    """the lines with a last distance that fits the part's size, or None where it has a nearer one, lights or moving parts"""
    if any(l.startswith(('LIGHT', 'ANIM_', 'ATTR_draped', 'TEXTURE_LIT', 'TEXTURE_DRAPED')) for l in lines):
        return None
    V = obj_numbers.vt('\n'.join(l for l in lines if l.startswith('VT ')))[:, :3]
    if not len(V):
        return None
    lo, hi = V.min(0).tolist(), V.max(0).tolist()
    far = max(FADE_LEAST_M, round(sum((b - a) ** 2 for a, b in zip(lo, hi)) ** .5 / FADE_SHARE, -1))
    at = [i for i, l in enumerate(lines) if l.startswith('ATTR_LOD ')]
    if at:
        near, old = map(float, lines[at[-1]].split()[1:3])
        if old <= far or near >= far:
            return None
        return lines[:at[-1]] + [f'ATTR_LOD {lines[at[-1]].split()[1]} {far:.0f}'] + lines[at[-1] + 1:]
    if far > 20000:
        return None
    first = next((i for i, l in enumerate(lines) if BODY.match(l) and not l.startswith('ATTR_layer_group')), None)
    return None if first is None else lines[:first] + [f'ATTR_LOD 0 {far:.0f}'] + lines[first:]


def _once(p, n):
    """One object, placed n times: (faded out when small, material set once, varied in brightness)"""
    L = p.read_text(errors='replace').splitlines(); near = fade(L); varied = False
    if near:
        L = near
    out = rewrite(L) if n > 1 else None
    if out and n > 2 and VARIED_RE.search(p.name):
        out.insert(next(i for i, l in enumerate(out) if l.startswith('POINT_COUNTS')), f'GLOBAL_tint {VARIETY} 0'); varied = True
    if near or out:
        p.write_text('\n'.join(out or L) + '\n')
    return bool(near), bool(out), varied


def apply(pack, placed, log=lambda m, lvl='info': print(m)):
    """placed: {object file name: how often the scenery places it}. Returns (files rewritten, their placements)"""
    P = sorted((pack / 'objects').glob('*.obj')); done = finish_pool.each(_once, [(p, placed.get(p.name, 0)) for p in P])
    faded, files, varied = (sum(d[k] for d in done) for k in range(3)); copies = sum(placed.get(p.name, 0) for p, d in zip(P, done) if d[1])
    if files:
        log(f"Repeated objects: {files} model part(s) placed {copies} time(s) now set their material once, so X-Plane can draw "
            f"the copies together; {varied} kind(s) of vehicle and cargo part vary a little in brightness.")
    if faded:
        log(f"Small parts: {faded} no longer drawn where they would be only a few pixels.")
    return files, copies
