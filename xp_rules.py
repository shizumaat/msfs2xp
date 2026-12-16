"""
XPAirportBuilder night and glass rules, applied to a finished pack (shizumaat fork).

The owner's standing rules for every airport (XP3DModelBuilder, kit/night_glass.py, kit/pbr.py):
  * Day glass is the kit default preset 'K' (owner, KRDM 2026-12-15; as KMCO draws its glass): 70 % opaque, metal 1.0,
    gloss .98, (81, 89, 97), in the blended layer; HIDDEN when the sun is below -2 deg, so at night the glass is
    see-through and lit interiors show through it.
  * Nothing on an exterior glows at night; light comes from light objects. Interiors may keep a soft glow (10-20 %).
    Fixture lenses, beacons, wig-wags, taxiway signs and vehicle lamps glow as real lamps do.

MSFS sceneries paint night windows and fake interiors as emissive maps on the outside of the building, which
X-Plane shows as glowing walls. This pass:
  1. replaces every blended glass object's texture with the kit's day glass (own albedo + normal map, no LIT)
     and wraps its triangles in ANIM_hide below DUSK,
  2. keeps lamp-like emissive maps (LAMP_RE), dims every other one to SOFT, and drops emissive DDS
     (factor-only emissives that light a whole facade).

Run on a pack: python xp_rules.py "<pack folder>"   (the pipeline also calls apply() at the end of a build).
"""
import re, sys
from pathlib import Path

import numpy as np
from PIL import Image

DUSK, DREF = -2.0, 'sim/graphics/scenery/sun_pitch_degrees'
DAY_RGBA = (81, 89, 97, 178)
DAY_F0, DAY_GLOSS = 1.0, 0.98
SOFT = 0.15
LAMP_RE = re.compile(r'taxiwaysign|light_?s?_?sources?|beacon|wigwag|dynlights|genvehicles|bridges1', re.I)
GLASS_RE = re.compile(r'_glass\d+\.png$', re.I)
# fork: a glass MATERIAL by name (msfs2xp names each object <model>_<material>.obj): SDG's M_Glass, Translucent_Glass_Gray
GLASS_NAME_RE = re.compile(r'_[^_]*(glass|glaz)[^/]*\.obj$', re.I)
SOFT_SUFFIX = '_xpsoft.png'
GLASS_TEX, GLASS_NML = 'xpab_day_glass.png', 'xpab_day_glass_nml.png'
MARK = '# xp_rules'


def _write_glass_textures(tex_dir):
    Image.new('RGBA', (8, 8), DAY_RGBA).save(tex_dir / GLASS_TEX)
    Image.new('RGBA', (8, 8), (128, 128, int(DAY_F0 * 255), int(DAY_GLOSS * 255))).save(tex_dir / GLASS_NML)


def _glass_obj(lines):
    out, n = [], 0
    for l in lines:
        w = l.split()
        if not w:
            out.append(l); continue
        if w[0] == 'TEXTURE':
            out += [f'TEXTURE ../textures/{GLASS_TEX}', f'TEXTURE_NORMAL ../textures/{GLASS_NML}', 'NORMAL_METALNESS',
                    'GLOBAL_specular 1.0']; continue
        if w[0] in ('TEXTURE_LIT', 'TEXTURE_NORMAL', 'NORMAL_METALNESS', 'ATTR_shiny_rat', 'GLOBAL_specular', 'BLEND_GLASS'):
            continue
        if w[0] == 'ATTR_layer_group':
            out.append('ATTR_layer_group blended'); continue
        if w[0] == 'ATTR_no_blend':                  # fork: opaque glass materials (SDG's M_Glass) become kit glass too
            out.append('ATTR_blend')
            if not any(x.startswith('ATTR_layer_group') for x in lines):
                out.append('ATTR_layer_group blended')
            continue
        if w[0] == 'TRIS':
            out += ['ANIM_begin', f'ANIM_hide -90 {DUSK} {DREF}', l, 'ANIM_end']; n += 1; continue
        out.append(l)
    return out, n


def _relit(refs, old, new):
    """point each object's TEXTURE_LIT at new (None: drop the line)"""
    for p in {p for p, _ in refs}:
        L = p.read_text(errors='replace').splitlines(); out = []
        for x in L:
            if x.startswith('TEXTURE_LIT ') and x.endswith('/' + old):
                if new is None: continue
                x = x[: -len(old)] + new
            out.append(x)
        p.write_text('\n'.join(out) + '\n')


BRIDGE_RE = re.compile(r'(?<!jet)bridge(?!beam)', re.I)
DECK_NY, DECK_Y = 0.85, 1.0      # an upward face (normal y) at least this high above the object's base is a deck


def _hard_decks(path):
    """Bridges: their up-facing faces above ground become hard concrete (ATTR_hard), so aircraft and vehicles roll on
    the deck instead of falling through to the terrain. Returns the number of deck triangles."""
    L = path.read_text(errors='replace').splitlines()
    if any(l.strip().startswith(('ATTR_draped', 'ATTR_hard')) for l in L): return 0
    V, I, head, body = [], [], [], []
    for l in L:
        w = l.split()
        if w[:1] == ['VT']: V.append([float(x) for x in w[1:9]])
        elif w[:1] in (['IDX10'], ['IDX']): I += [int(x) for x in w[1:]]
        elif w[:1] == ['POINT_COUNTS'] or not w: continue
        elif not V: head.append(l)
        else: body.append(l)
    if not V: return 0
    V = np.array(V); y0 = 0.0; NI, out, n = [], [], 0    # msfs2xp objects keep their origin on the ground
    for l in body:
        w = l.split()
        if w[:1] != ['TRIS']: out.append(l); continue
        st, cnt = int(w[1]), int(w[2]); T = np.array(I[st:st + cnt]).reshape(-1, 3)
        ny = V[T, 4].mean(1); hy = V[T, 1].min(1) - y0
        deck = (ny > DECK_NY) & (hy > DECK_Y)
        for grp, hard in ((T[~deck], False), (T[deck], True)):
            if not len(grp): continue
            a = len(NI); NI += grp.reshape(-1).tolist()
            if hard: out += ['ATTR_hard concrete', f'TRIS {a} {len(grp) * 3}', 'ATTR_no_hard']; n += len(grp)
            else: out.append(f'TRIS {a} {len(grp) * 3}')
    if not n: return 0
    txt = '\n'.join(head) + f'\nPOINT_COUNTS {len(V)} 0 0 {len(NI)}\n\n'
    txt += ''.join('VT %.4f %.4f %.4f %.4f %.4f %.4f %.6f %.6f\n' % tuple(v) for v in V) + '\n'
    k10 = len(NI) - len(NI) % 10
    txt += ''.join('IDX10 ' + ' '.join(map(str, NI[k:k + 10])) + '\n' for k in range(0, k10, 10))
    txt += ''.join(f'IDX {NI[k]}\n' for k in range(k10, len(NI)))
    path.write_text(txt + '\n' + '\n'.join(out) + '\n')
    return n


def apply(pack, log=lambda m, lvl='info': print(m)):
    pack = Path(pack); obj_dir, tex_dir = pack / 'objects', pack / 'textures'
    _write_glass_textures(tex_dir)
    glass = 0; lit_used = {}
    for p in sorted(obj_dir.glob('*.obj')):
        L = p.read_text(errors='replace').splitlines()
        for l in L:
            if l.startswith('TEXTURE_LIT '):
                lit_used.setdefault(l.split(None, 1)[1].split('/')[-1], []).append((p, 0))
        if any(l.startswith(MARK) for l in L[:6]):
            continue
        tex = next((l.split(None, 1)[1] for l in L if l.startswith('TEXTURE ') and len(l.split()) > 1), '')
        if (any(l.strip() == 'ATTR_blend' for l in L) and GLASS_RE.search(tex)) or GLASS_NAME_RE.search(p.name):
            L, n = _glass_obj(L)
            glass += 1
        L.insert(3, f'{MARK}: XPAirportBuilder glass/night rules')
        p.write_text('\n'.join(L) + '\n')
    decks = sum(_hard_decks(p) for p in sorted(obj_dir.glob('*.obj')) if BRIDGE_RE.search(p.name))
    kept = dimmed = dropped = 0
    for name, refs in lit_used.items():
        if LAMP_RE.search(name) or name.endswith(SOFT_SUFFIX):
            kept += not name.endswith(SOFT_SUFFIX); continue
        f = tex_dir / name
        if f.suffix.lower() == '.png' and f.exists():
            soft = f.with_name(f.stem + SOFT_SUFFIX)        # a dimmed copy: re-running never dims twice
            if not soft.exists() or soft.stat().st_mtime < f.stat().st_mtime:
                a = np.asarray(Image.open(f).convert('RGBA')).astype(np.float32)
                a[..., :3] *= SOFT
                Image.fromarray(a.round().astype(np.uint8), 'RGBA').save(soft)
            _relit(refs, name, soft.name); dimmed += 1
        else:                                  # emissive DDS: a factor-only facade glow -> no LIT
            _relit(refs, name, None); dropped += 1
    log(f'XP rules: {glass} glass object(s) -> kit day glass, hidden below {DUSK:g} deg sun; '
        f'emissive maps: {kept} lamp map(s) kept, {dimmed} dimmed to {int(SOFT * 100)} %, {dropped} dropped; '
        f'bridge decks: {decks} triangle(s) made hard.', 'info')
    return glass, kept, dimmed, dropped


if __name__ == '__main__':
    apply(sys.argv[1])
