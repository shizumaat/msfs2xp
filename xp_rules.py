"""
XPAirportBuilder night and glass rules, applied to a finished pack (shizumaat fork).

The owner's standing rules for every airport (XP3DModelBuilder, kit/night_glass.py, kit/pbr.py):
  * Glass the package authors as solid (OPAQUE, or a blended pane with no see-through texel) stays as authored: there is
    often nothing behind it (Flightbeam NZWN cargo, tower; owner 2026-12-19). See-through glass takes the author's tint and
    opacity (glass_look); the preset below is for glass that gives neither.
  * Day glass is the kit default preset 'K' (owner, KRDM 2026-12-15; as KMCO draws its glass): 70 % opaque, metal 1.0,
    gloss .98, (81, 89, 97), in the blended layer; HIDDEN when the sun is below -2 deg, so at night the glass is
    see-through and lit interiors show through it. In its place a thin pane of the author's tint shows from outside
    (NIGHT_CLEAR of his opacity) and a dark mirror from inside.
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
import bisect, contextlib, csv, functools, math, re, sys
from pathlib import Path

import numpy as np
from PIL import Image

import finish_pool
import obj_numbers
import under_roof

DUSK, DREF = -2.0, 'sim/graphics/scenery/sun_pitch_degrees'
DAY_RGBA = (81, 89, 97, 178)
DAY_F0, DAY_GLOSS = 1.0, 0.98
SOFT = 0.15
FAR_TAG = '_FAR_'     # distance_models
LAMP_RE = re.compile(r'taxiwaysign|(?<![a-z])lamps?(?![a-z])|light_?s?_?sources?|beacon|wigwag|dynlights|genvehicles|bridges1', re.I)
GLASS_RE = re.compile(r'_glass\d+\.png$', re.I)
# fork: a glass MATERIAL by name (msfs2xp names each object <model>_<material>.obj): SDG's M_Glass, Translucent_Glass_Gray
GLASS_NAME_RE = re.compile(r'_[^_]*(glass|glaz)[^/]*\.obj$', re.I)
SOFT_SUFFIX = '_xpsoft.png'
GLASS_TEX, GLASS_NML = 'xpab_day_glass.png', 'xpab_day_glass_nml.png'
# Glass whose tint the author painted on the model (vertex_shade: '_shade' in the name). Owner 2026-12-31 (EFHK): the control tower's green
# panes were white, all sky: a full metal mirrors it in place of its colour, so a coloured pane is TINT_F0 metal. And one wall was black
# with four green columns, where steelwork stood behind it: a pane PAINTED_SOLID or more opaque needs no stand-in for an empty room.
TINT_NML, TINT_F0, PAINTED, PAINTED_SOLID = 'xpab_day_glass_tint_nml.png', 0.3, '_shade', 144
MARK = '# xp_rules'


# inner pane at night (KMSO v40, kit.night_glass inside=, owner 2026-12-14: "you can see straight through the building"): an inward
# copy of every pane, shown only below DUSK, a dark mirror 65 % opaque (22, 24, 27), F0 .5, gloss .97 (kit.pbr INNER_N_*). Culled, so
# from outside the night glass stays invisible and lit interiors show; from inside the windows read as dark glass, not holes.
INNER_N_RGBA, INNER_N_F0, INNER_N_GLOSS = (22, 24, 27, 166), 0.5, 0.97
# Glass texture, GLASS_W x GLASS_H: [0, 32) day pane, [32, 64) inner night mirror, then ROOM_TILES 64-px room tiles. Panes with
# nothing modelled behind them (FSimStudios CYYC's Marriott is a shell: see-through by day, an empty cage at night) are opaque
# mirror glass by day and, at night, each pane shows one generic hotel/office room from the tiles: dark, curtains drawn, half
# open, lit (owner 2026-12-18: "a generic hotel lit texture ... some windows with closed curtains and others open randomly").
GLASS_W, GLASS_H, ROOM_TILE = 1024, 64, 64
DAY_UV, INNER_UV = (16 / GLASS_W, 0.5), (48 / GLASS_W, 0.5)
# outer pane at night (owner 2026-12-22: "keep some of" the author's tint and transparency "in the night glass, just continue to add our
# dark interior layer and dramatically increase transparency at night (not 100%)"): an outward copy of every pane below DUSK in the
# author's tint, NIGHT_CLEAR of his opacity. Never more than NIGHT_ALPHA's end: a pane 16 % opaque already read near black (KMSO v25).
NIGHT_X, NIGHT_CLEAR, NIGHT_ALPHA = (960, 992), 0.15, (10, 36)
NIGHT_UV = ((NIGHT_X[0] + 16) / GLASS_W, 0.5)
# room tiles: 0 dark (sheers, a faint warm glow), 1 dark + screen, 2/3 curtains drawn and lit, 4 half open, 5 open lit,
# 6 curtains dim, 7 office floor (cool, even), 8 stairwell (cool, bright), 9 work light (hangar, warehouse), 10 lobby (warm,
# bright), 11 curtains drawn, cool LED light
ROOM_TILES = 12
DARK, OFFICE, STAIR, WORK, LOBBY = 0, 7, 8, 9, 10
# hotel: owner 2026-12-18 reference photo of the CYYC Marriott at night: most rooms dark behind sheers (a faint warm glow, not
# black), about a quarter lit, nearly all of those with the curtains drawn glowing pale yellow, the odd one cool white
ROOM_PICK = {'hotel': [0] * 14 + [1, 2, 2, 3, 11, 4],
             'office': [0, 0, 0, 1, 7, 7, 7, 7, 7, 7],
             'work': [0, 0, 0, 0, 0, 9, 9]}
# late night (sim local time 00:30-05:30) a share of the lit rooms go dark: hotels half, offices most
LATE_OFF = (1800, 19800, 'sim/time/local_time_sec')
LATE_OFF_SHARE = {'hotel': 0.5, 'office': 0.8, 'work': 0.0}
KIND_RES = [('work', re.compile(r'hangar|warehouse|cargo|freight|maint|depot|garage|shed|fbo', re.I)),
            ('office', re.compile(r'office|admin|headquart|\bhq\b|tower', re.I))]
GLASS_LIT, GLASS_LUMINANCE = 'xpab_day_glass_lit.png', 1000
# shell panes are opaque mirror glass by day too (owner 2026-12-18, CYYC Marriott: "there's no interior, so we can't have any
# transparency"): blue-grey, fully opaque, the day pane's F0 and gloss
SHELL_RGBA = (62, 72, 82, 255)
SHELL_CELL_M, SHELL_MIN_PANES, SHELL_MAX_FURNISHED = 20.0, 12, 0.1
ROOM_MIN_STOREYS, ROOM_ROW_GAP_M, ROOM_GRID_CV = 3, 1.5, 0.35


def _room_tile(k):
    """LIT of room tile k (64 x 64, RGB 0-255 at GLASS_LUMINANCE); see ROOM_TILES. Owner 2026-12-18 on the first set: flat
    bright rectangles "don't look very realistic". A room seen at night from outside is dim, lit by one or two lamps (warm
    pools, a hot spot), with a darker floor band and furniture against the light; curtains glow softly with folds. Levels
    here are about half the first set."""
    S = ROOM_TILE; y, x = np.mgrid[0:S, 0:S] / (S - 1)                # y 0 at the top of the window
    warm, beige, room = np.array([255, 176, 104]), np.array([255, 214, 168]), np.array([255, 200, 140])
    cool = np.array([215, 232, 255])
    rng = np.random.default_rng(k)
    folds = 0.75 + 0.25 * np.cos(x * np.pi * (10 + k)) ** 2           # curtain folds
    def pool(cx, cy, r):                                                # a lamp's light pool
        return np.exp(-(((x - cx) / r) ** 2 + ((y - cy) / (r * 1.3)) ** 2))
    def furniture(a, level):                                            # a bed head / chair / desk against the light
        f = np.zeros_like(x, bool)
        for _ in range(2):
            x0 = rng.uniform(.05, .6); w = rng.uniform(.15, .35); top = rng.uniform(.62, .8)
            f |= (x > x0) & (x < x0 + w) & (y > top)
        a[f] *= level
        return a
    a = np.zeros((S, S, 3))
    if k == 0:                                                          # dark room behind sheers: faint warm
        a = np.array([255, 160, 90]) * (0.03 * folds * (0.8 + 0.2 * pool(.5, .5, .7)))[..., None]
    elif k == 1:                                                        # dark room, a TV's blue flicker
        a = np.array([60, 90, 170]) * (0.05 * pool(.45, .6, .35))[..., None]
    elif k == 2: a = np.array([255, 205, 120]) * (0.15 * folds * (0.75 + 0.25 * pool(.5, .4, .6)))[..., None]
    elif k == 3: a = beige * (0.13 * folds * (0.7 + 0.3 * pool(.3, .5, .5)))[..., None]
    elif k == 4:                                                        # curtains half open: room light in the gap
        a = warm * (0.04 * folds)[..., None]
        gap = (x > .38) & (x < .62)
        inner = room * (0.10 * (0.4 + 0.6 * pool(.5, .35, .4)))[..., None]
        a[gap] = furniture(inner, 0.35)[gap]
    elif k == 5:                                                        # open room: a bedside lamp and a ceiling wash
        a = room * (0.035 + 0.11 * pool(rng.uniform(.2, .8), .45, .3) + 0.03 * (1 - y))[..., None]
        a = furniture(a, 0.3)
        a[y > .85] *= 0.5                                               # floor / sill
    elif k == 6: a = warm * (0.025 * folds)[..., None]
    elif k == 7:                                                        # office: cool panels, desks, a few dark bays
        a = cool * (0.07 * (1.0 - 0.3 * y))[..., None]
        a[(y < .1) & ((x * 4) % 1 < .55)] = cool * 0.16
        a = furniture(a, 0.5)
    elif k == 8: a = cool * (0.09 * (1.0 - 0.25 * y))[..., None]          # stairwell
    elif k == 9: a = np.array([255, 196, 130]) * (0.06 * pool(.5, .2, .5))[..., None]   # work light
    elif k == 10:                                                       # lobby: warm, brighter, downlights
        a = room * (0.08 + 0.05 * (np.cos(x * np.pi * 6) ** 8) * (1 - y))[..., None]
        a = furniture(a, 0.6)
    elif k == 11: a = np.array([238, 240, 236]) * (0.12 * folds * (0.8 + 0.2 * pool(.5, .4, .6)))[..., None]
    a[:2] = a[-2:] = 0; a[:, :2] = a[:, -2:] = 0                         # a dark frame keeps rooms apart
    return np.clip(a, 0, 255).astype(np.uint8)


def _building_kind(name):
    """'work' (hangar, warehouse), 'office' or 'hotel' (the default for a storeyed shell) from the object's name."""
    return next((k for k, r in KIND_RES if r.search(name)), 'hotel')


def _night_rgba(look):
    """the outer pane at night of a day look (r, g, b, a)"""
    return tuple(look[:3]) + (int(min(NIGHT_ALPHA[1], max(NIGHT_ALPHA[0], round(look[3] * NIGHT_CLEAR)))),)


def _write_glass_textures(tex_dir):
    im = Image.new('RGBA', (GLASS_W, GLASS_H), SHELL_RGBA)
    im.paste(DAY_RGBA, (0, 0, 32, GLASS_H)); im.paste(INNER_N_RGBA, (32, 0, 64, GLASS_H))
    im.paste(_night_rgba(DAY_RGBA), (NIGHT_X[0], 0, NIGHT_X[1], GLASS_H)); im.save(tex_dir / GLASS_TEX)
    nm = Image.new('RGBA', (GLASS_W, GLASS_H), (128, 128, int(DAY_F0 * 255), int(DAY_GLOSS * 255)))
    nm.paste((128, 128, int(INNER_N_F0 * 255), int(INNER_N_GLOSS * 255)), (32, 0, 64, GLASS_H))
    nm.paste((128, 128, int(INNER_N_F0 * 255), int(INNER_N_GLOSS * 255)), (NIGHT_X[0], 0, NIGHT_X[1], GLASS_H)); nm.save(tex_dir / GLASS_NML)
    nm.paste((128, 128, int(TINT_F0 * 255), int(DAY_GLOSS * 255)), (0, 0, 32, GLASS_H)); nm.save(tex_dir / TINT_NML)
    lit = np.zeros((GLASS_H, GLASS_W, 3), np.uint8)
    for k in range(ROOM_TILES):
        lit[:, 64 + ROOM_TILE * k:64 + ROOM_TILE * (k + 1)] = _room_tile(k)
    Image.fromarray(lit, 'RGB').save(tex_dir / GLASS_LIT)


def _shell_panes(V, tris, kind='hotel'):
    """Vertices and indices for shell panes: tris (vertex index triples) grouped into panes (triangles sharing a corner), each
    pane flat-shaded with its mean normal (MSFS's twisted quads showed as light and dark triangles in one frame) and mapped
    whole onto one room tile. Panes are grouped into facades (same facing, same plane within 2 m) and the facade into rows
    and columns. Owner 2026-12-18 rules: rooms only on a facade of ROOM_MIN_STOREYS+ rows whose window heights and row
    spacing are regular (else dark; 'work' buildings light a few work lights instead); the bottom row is a lit lobby; the top
    row of 4+ is plant, dark; a column of narrow panes on 3+ rows is a lit stairwell; LATE_OFF_SHARE of the lit rooms go dark
    late at night. Appends to V; returns (always, until_late, after_late) index lists."""
    parent = {}
    def find(a):
        while parent.setdefault(a, a) != a:
            parent[a] = parent[parent[a]]; a = parent[a]
        return a
    keyv = lambda i: tuple(round(c, 2) for c in V[i][:3])
    for t in tris:
        r = find(keyv(t[0]))
        for i in t[1:]:
            parent[find(keyv(i))] = r
    panes = {}
    for t in tris:
        panes.setdefault(find(keyv(t[0])), []).append(t)
    recs = []
    for grp in panes.values():
        idx = [i for t in grp for i in t]
        P = np.array([V[i][:3] for i in idx]); N = np.array([V[i][3:6] for i in idx]).mean(0)
        N = N / (np.linalg.norm(N) or 1)
        h = np.array([-N[2], 0.0, N[0]]); h = h / (np.linalg.norm(h) or 1)
        recs.append(dict(idx=idx, P=P, N=N, h=h, c=P.mean(0), s=P @ h))
    fac = {}
    for n, r in enumerate(recs):
        N = r['N']
        az = int(round(np.degrees(np.arctan2(N[2], N[0])) / 15.0)) % 24 if abs(N[1]) < 0.7 else 99
        fac.setdefault((az, int(round(float(r['c'] @ N) / 2.0))), []).append(n)
    tile = {}
    for members in fac.values():
        hf = recs[members[0]]['h']
        for n in members:
            r = recs[n]; sp = r['P'] @ hf
            r['sc'], r['w'], r['yc'], r['ht'] = (sp.min() + sp.max()) / 2, np.ptp(sp), r['c'][1], np.ptp(r['P'][:, 1])
        order = sorted(members, key=lambda n: recs[n]['yc'])
        rows = [[order[0]]]
        for n in order[1:]:
            (rows[-1] if recs[n]['yc'] - recs[rows[-1][-1]]['yc'] < ROOM_ROW_GAP_M else rows.append([]) or rows[-1]).append(n)
        hts = np.array([recs[n]['ht'] for n in members]); ys = np.array([np.mean([recs[n]['yc'] for n in r]) for r in rows])
        gaps = np.diff(ys)
        grid = len(rows) >= ROOM_MIN_STOREYS and hts.std() / (hts.mean() or 1) <= ROOM_GRID_CV and \
            gaps.std() / (gaps.mean() or 1) <= ROOM_GRID_CV
        for n in members:
            c = recs[n]['c']
            hh = (int(np.floor(c[0] / 1.5)) * 73856093) ^ (int(np.floor(c[1] / 1.5)) * 19349663) ^ \
                (int(np.floor(c[2] / 1.5)) * 83492791)
            hh &= 0x7fffffff
            recs[n]['hash'] = hh
            if kind == 'work' or grid:
                pick = ROOM_PICK['work' if kind == 'work' else kind]
                tile[n] = pick[hh % len(pick)]
            else:
                tile[n] = DARK
        if not grid or kind == 'work': continue
        for n in rows[0]: tile[n] = LOBBY
        if len(rows) >= 4:
            for n in rows[-1]: tile[n] = DARK
        wmed = np.median([recs[n]['w'] for n in members])
        cols = {}
        for n in members:
            if recs[n]['w'] < 0.6 * wmed:
                cols.setdefault(int(round(recs[n]['sc'] / 1.0)), set()).add(next(k for k, r in enumerate(rows) if n in r))
        for n in members:
            r = recs[n]
            if r['w'] < 0.6 * wmed and len(cols.get(int(round(r['sc'] / 1.0)), ())) >= 3 and tile[n] != LOBBY:
                tile[n] = STAIR
    always, early, late = [], [], []
    def emit(r, k, dest):
        P, N, h, idx = r['P'], r['N'], r['h'], r['idx']
        s, yv = r['s'], P[:, 1]
        s0, s1, y0, y1 = s.min(), s.max(), yv.min(), yv.max()
        for j, i in enumerate(idx):
            u = (s[j] - s0) / ((s1 - s0) or 1); w = (yv[j] - y0) / ((y1 - y0) or 1)
            if (r['hash'] >> 4) & 1: u = 1 - u                          # mirror half the rooms: lamps not all on one side
            U = (64 + ROOM_TILE * k + 2 + u * (ROOM_TILE - 4)) / GLASS_W
            Vv = 1 - (2 + (1 - w) * (GLASS_H - 4)) / GLASS_H
            dest.append(len(V)); V.append(V[i][:3] + list(N) + [U, Vv])
    share = LATE_OFF_SHARE.get(kind, 0.0)
    for n, r in enumerate(recs):
        k = tile[n]
        if k in (2, 3, 4, 5, OFFICE, WORK) and ((r['hash'] >> 8) % 100) < share * 100:
            emit(r, k, early); emit(r, DARK if k != 4 else 6, late)
        else:
            emit(r, k, always)
    return always, early, late


def _inner_panes(lines, centre=None, cover=None, furnished=None, kind='hotel', shell=False):
    """Glass object lines (after _glass_obj): every pane gets one copy facing into the building (toward centre, the model's plan
    centre (x, z); skylights face down), drawn culled at night only. cover(V, tri, (nx, nz)): True if the pane's normal side is
    the building's inside, False if the other side is, None if it can't tell (then the plan centre decides). MSFS glass is often modelled twice, back to back: such twins
    get a single inner pane. furnished(c, inward (nx, nz), y): False where nothing is modelled behind the pane; such panes are
    kept at night as lit or dark rooms (_shell_panes) and get no inner pane. shell: no wall pane has a room behind it (MSFS's
    parallax windows paint one on the pane). Returns (lines, panes)."""
    V, I, head, body = [], [], [], []
    for l in lines:
        w = l.split()
        if w[:1] == ['VT']: V.append([float(x) for x in w[1:9]])
        elif w[:1] in (['IDX10'], ['IDX']): I += [int(x) for x in w[1:]]
        elif w[:1] == ['POINT_COUNTS'] or not w: continue
        elif not V: head.append(l)
        else: body.append(l)
    if not V: return lines, 0
    nv = len(V)
    for v in V[:nv]: v[6], v[7] = DAY_UV

    def inward_of(t):
        nx, ny, nz = (sum(V[i][3 + j] for i in t) / 3 for j in range(3))
        side = cover(V, t, (nx, nz)) if (cover is not None and abs(ny) <= 0.5) else None
        if side is not None: return side
        if abs(ny) > 0.5 or centre is None: return ny < 0
        cx, cz = (sum(V[i][0] for i in t) / 3, sum(V[i][2] for i in t) / 3)
        return nx * (centre[0] - cx) + nz * (centre[1] - cz) > 0

    # empty shells, by facade cell: a SHELL_CELL_M plan cell of panes is a shell only if almost none of its panes has
    # anything modelled behind it, so a furnished concourse with a few unmatched panes keeps its plain night glass
    shell_cells = set()
    if furnished is not None:
        tally = {}
        for k in range(0, len(I) - 2, 3):
            t = I[k:k + 3]
            if max(t) >= nv: continue
            nx, ny, nz = (sum(V[i][3 + j] for i in t) / 3 for j in range(3))
            if abs(ny) > 0.5: continue
            c = [sum(V[i][j] for i in t) / 3 for j in range(3)]
            f = furnished(c, (nx, nz) if inward_of(t) else (-nx, -nz), c[1])
            if f is None: continue
            cell = (int(np.floor(c[0] / SHELL_CELL_M)), int(np.floor(c[2] / SHELL_CELL_M)))
            a, b = tally.get(cell, (0, 0)); tally[cell] = (a + bool(f), b + 1)
        shell_cells = {cl for cl, (a, b) in tally.items() if b >= SHELL_MIN_PANES and a <= SHELL_MAX_FURNISHED * b}

    def bare(t):
        """nothing is modelled behind this triangle, in a cell of the facade that is an empty shell"""
        nx, ny, nz = (sum(V[i][3 + j] for i in t) / 3 for j in range(3)); c = [sum(V[i][j] for i in t) / 3 for j in range(3)]
        return (int(np.floor(c[0] / SHELL_CELL_M)), int(np.floor(c[2] / SHELL_CELL_M))) in shell_cells and abs(ny) <= 0.5 and \
            furnished(c, (nx, nz) if inward_of(t) else (-nx, -nz), c[1]) is False

    def long_edge(t):
        q = [tuple(round(c, 2) for c in V[i][:3]) for i in t]
        return tuple(sorted(max(((q[j], q[(j + 1) % 3]) for j in range(3)), key=lambda e: sum((a - b) ** 2 for a, b in zip(*e)))))

    # both halves of a window alike: each was asked for itself, and EFHK's skylights were half solid, half see-through (2026-12-30)
    solid_edges = {long_edge(I[k:k + 3]) for k in range(0, len(I) - 2, 3) if max(I[k:k + 3]) < nv and bare(I[k:k + 3])} if shell_cells else set()
    NI, out, n, no_cull, skip_end, seen = [], [], 0, False, False, set()
    for l in body:
        w = l.split()
        if skip_end and w[:1] == ['ANIM_end']: skip_end = False; continue     # the day pane's, already closed above
        if w[:1] == ['ATTR_no_cull']: no_cull = True
        elif w[:1] == ['ATTR_cull']: no_cull = False
        if w[:1] != ['TRIS']: out.append(l); continue
        st, cnt = int(w[1]), int(w[2]); a = len(NI)
        if out[-1:] != [f'ANIM_hide -90 {DUSK} {DREF}']:                  # only the day panes _glass_obj wrapped
            NI += I[st:st + cnt]; out.append(f'TRIS {a} {cnt}'); continue
        # back-to-back twins (MSFS models a pane twice, facing both ways): both drawn double-sided, they z-fight and the
        # window flickers; keep one
        keep, day_seen, solid_t, inner = [], set(), [], []
        for k in range(st, st + cnt - 2, 3):
            t = I[k:k + 3]
            key = tuple(sorted(tuple(round(c, 2) for c in V[i][:3]) for i in t))
            if key in day_seen: continue
            day_seen.add(key)
            nx, ny, nz = (sum(V[i][3 + j] for i in t) / 3 for j in range(3))
            inward = inward_of(t)
            c = [sum(V[i][j] for i in t) / 3 for j in range(3)]
            if shell and abs(ny) <= 0.5:
                solid_t.append(t)
                continue
            if abs(ny) <= 0.5 and solid_edges and long_edge(t) in solid_edges:
                solid_t.append(t)
                continue
            keep += t
            if key in seen: continue
            seen.add(key)
            for i in (t if inward else reversed(t)):
                x = V[i]; inner.append(len(V))
                V.append(x[:3] + (x[3:6] if inward else [-c for c in x[3:6]]) + list(INNER_UV))
            for i in (reversed(t) if inward else t):                      # and the author's glass, thin, on the outside
                x = V[i]; inner.append(len(V))
                V.append(x[:3] + ([-c for c in x[3:6]] if inward else x[3:6]) + list(NIGHT_UV))
        NI += keep
        if keep: out.append(f'TRIS {a} {len(keep)}')
        out.append('ANIM_end')
        if solid_t:
            solid, early, late = _shell_panes(V, solid_t, kind)
            out.append(f'TRIS {len(NI)} {len(solid)}'); NI += solid
            t0, t1, tdref = LATE_OFF
            if early:
                out += ['ANIM_begin', f'ANIM_hide {t0} {t1} {tdref}', f'TRIS {len(NI)} {len(early)}', 'ANIM_end']; NI += early
                out += ['ANIM_begin', f'ANIM_hide 0 {t0} {tdref}', f'ANIM_hide {t1} 86400 {tdref}',
                        f'TRIS {len(NI)} {len(late)}', 'ANIM_end']; NI += late
        b = len(NI); NI += inner; n += len(inner) // 6
        out += (['ATTR_cull'] if no_cull else []) + ['ANIM_begin', f'ANIM_hide {DUSK} 90 {DREF}', f'TRIS {b} {len(inner)}']
        out += ['ANIM_end'] + (['ATTR_no_cull'] if no_cull else []); skip_end = True
    res = head + [f'POINT_COUNTS {len(V)} 0 0 {len(NI)}', '']
    res += ['VT %.4f %.4f %.4f %.4f %.4f %.4f %.5f %.5f' % tuple(v) for v in V] + ['']
    res += ['IDX10 ' + ' '.join(map(str, NI[k:k + 10])) for k in range(0, len(NI) - len(NI) % 10, 10)]
    res += [f'IDX {i}' for i in NI[len(NI) - len(NI) % 10:]] + [''] + out
    return res, n


TINT_LUM, ALPHA_MIN = (64, 130), 77       # a tint's brightest channel is kept in this range: darker mirrors nothing, lighter is milk
PARALLAX_TAG = '_parallax_glass'
ROOMED_TAG = '_roomed_glass'                    # a painted window that has a built room: opaque in the package, glass here
_looks = {}


def glass_look(tex, uv):
    """(r, g, b, a) of the pane texels of a see-through glass texture, sampled at uv (n, 2) (v up); None when all are solid.
    A colourless bright pane (clear glass) gets the kit's colour with the author's opacity."""
    try:
        if tex not in _looks:
            with Image.open(tex) as im: _looks[tex] = np.asarray(im.convert('RGBA'))
        a = _looks[tex]
    except Exception:
        return DAY_RGBA
    h, w = a.shape[:2]
    px = a[(np.floor((1 - uv[:, 1] % 1) * h).astype(int)) % h, (np.floor(uv[:, 0] % 1 * w).astype(int)) % w].astype(float)
    pane = px[px[:, 3] < 250]
    if len(pane) < max(1, 0.05 * len(px)): return None
    c = np.median(pane, 0); top = c[:3].max()
    if top < 1 or (c[:3].min() > 160 and top - c[:3].min() < 12): rgb = np.array(DAY_RGBA[:3], float)
    elif top < TINT_LUM[0]: rgb = c[:3] + TINT_LUM[0] - top              # lifted, not scaled: scaling a near-black blows up its hue
    else: rgb = c[:3] * min(top, TINT_LUM[1]) / top
    q = lambda v: int(min(255, round(v / 8) * 8))                        # few distinct looks, so few textures
    return (q(rgb[0]), q(rgb[1]), q(rgb[2]), int(min(242, max(ALPHA_MIN, q(c[3])))))


def _pane_uv(L):
    """texture coordinates at the centre and near the corners of every triangle"""
    V = np.array([[float(x) for x in l.split()[7:9]] for l in L if l.startswith('VT ')])
    I = np.array(_tris(L)[2], int)
    I = I[:len(I) // 3 * 3].reshape(-1, 3)
    if not len(V) or not len(I) or I.max() >= len(V): return np.zeros((0, 2))
    T = V[I]
    W = np.array([[1, 1, 1], [.7, .15, .15], [.15, .7, .15], [.15, .15, .7]], float); W /= W.sum(1, keepdims=True)
    return np.einsum('kc,tcd->tkd', W, T).reshape(-1, 2)


def _look_of(p, L):
    """the author's look for glass object lines L: an RGBA, or None when the glass is solid"""
    if not any(l.strip() == 'ATTR_blend' for l in L): return None
    tex = next((l.split(None, 1)[1].strip() for l in L if l.startswith('TEXTURE ') and len(l.split()) > 1), '')
    uv = _pane_uv(L)
    if not tex or not len(uv): return DAY_RGBA
    return glass_look(p.parent / tex, uv)


def _tex_alpha(name):
    """the day pane's opacity in a glass texture _look_texture named"""
    m = re.search(r'_[0-9a-f]{6}([0-9a-f]{2})\.png$', name)
    return int(m.group(1), 16) if m else DAY_RGBA[3]


def _look_texture(tex_dir, look):
    """the glass texture with the day pane in this look"""
    if look == DAY_RGBA: return GLASS_TEX
    name = GLASS_TEX.replace('.png', '_%02x%02x%02x%02x.png' % look)
    if not (tex_dir / name).exists():
        im = Image.open(tex_dir / GLASS_TEX).convert('RGBA'); im.paste(look, (0, 0, 32, GLASS_H))
        im.paste(_night_rgba(look), (NIGHT_X[0], 0, NIGHT_X[1], GLASS_H)); im.save(tex_dir / name)
    return name


def _painted(p, tex):
    """(the author painted this pane's tint and it hides most of what is behind it, that tint is a colour)"""
    m = re.search(r'_([0-9a-f]{2})([0-9a-f]{2})([0-9a-f]{2})([0-9a-f]{2})\.png$', tex)
    if PAINTED not in p.name or not m: return False, False
    *c, a = (int(x, 16) for x in m.groups())
    return a >= PAINTED_SOLID, max(c) - min(c) >= .15 * max(c)


def _glass_obj(lines, tex=GLASS_TEX, nml=GLASS_NML):
    out, n = [], 0
    for l in lines:
        w = l.split()
        if not w:
            out.append(l); continue
        if w[0] == 'TEXTURE':
            out += [f'TEXTURE ../textures/{tex}', f'TEXTURE_LIT ../textures/{GLASS_LIT}',
                    f'TEXTURE_NORMAL ../textures/{nml}', 'NORMAL_METALNESS', 'GLOBAL_specular 1.0',
                    f'GLOBAL_luminance {GLASS_LUMINANCE}']; continue
        if w[0] in ('TEXTURE_LIT', 'TEXTURE_NORMAL', 'NORMAL_METALNESS', 'ATTR_shiny_rat', 'GLOBAL_specular', 'BLEND_GLASS',
                    'GLOBAL_luminance'):
            continue
        if w[0] == 'ATTR_layer_group':
            out.append('ATTR_layer_group blended'); continue
        if w[0] == 'TRIS':
            out += ['ANIM_begin', f'ANIM_hide -90 {DUSK} {DREF}', l, 'ANIM_end']; n += 1; continue
        out.append(l)
    return out, n


MODEL_RE = re.compile(r'^(.*_[0-9a-f]{32})_')
_covers = {}
COVER_CELL, COVER_STEPS = 1.0, (2.0, 4.0, 7.0, 11.0)


def _piece(p):
    """(model, split suffix) of an object: msfs2xp splits a big model into building pieces <model>_<material>_bNN.obj, each
    with its own origin, so geometry is only comparable within one piece."""
    m = MODEL_RE.match(p.name)
    return (m.group(1), SPLIT_RE.search(p.name).group(1) or '') if m else None


@functools.lru_cache(maxsize=4)
def _listing(obj_dir, _mtime):
    """the folder's object names, sorted (a folder's time changes when a file comes or goes, not when one is written)"""
    import os
    return sorted(n for n in os.listdir(obj_dir) if n.endswith('.obj'))


def _piece_files(obj_dir, piece):
    model, suf = piece
    names = _listing(str(obj_dir), obj_dir.stat().st_mtime_ns); start = model + '_'
    for k in range(bisect.bisect_left(names, start), len(names)):
        if not names[k].startswith(start): break
        q = obj_dir / names[k]
        if '__t' in q.name or 'dlrank' in q.name:
            continue
        if (SPLIT_RE.search(q.name).group(1) or '') == suf:
            yield q


def _raster(lo, hi, y, batch=4_000_000):
    """[(cells (n, 2), values (n,))]: every grid cell from lo to hi (inclusive, per row) with that row's y, in batches"""
    w = hi[:, 0] - lo[:, 0] + 1; h = hi[:, 1] - lo[:, 1] + 1; n = w * h
    out, start = [], 0
    ends = np.cumsum(n)
    while start < len(n):
        stop = int(np.searchsorted(ends, (ends[start - 1] if start else 0) + batch, 'right'))
        stop = max(stop, start + 1)
        nn = n[start:stop]; rows = np.repeat(np.arange(start, stop), nn)
        off = np.arange(int(nn.sum())) - np.repeat(np.cumsum(nn) - nn, nn)
        ww = w[rows]
        out.append((np.stack([lo[rows, 0] + off % ww, lo[rows, 1] + off // ww], 1), y[rows]))
        start = stop
    return out


def _model_cover(p, glass_files):
    """Which side of a wall pane is the building's inside: the side with the model's own (non-glass) geometry above the pane's
    middle a few metres out, i.e. under a roof or a floor above. The plan centre alone fails on long or L-shaped terminals
    (FSimStudios CYYC: 40 % of the inner night panes faced out, so from inside the glass read as clear and from outside as a
    dark mirror). Returns cover(V, tri, (nx, nz)) for _inner_panes, or None."""
    key = _piece(p)
    if not key: return None
    if key not in _covers:
        cells = []
        for q in _piece_files(p.parent, key):
            if q in glass_files or '_framelines' in q.name:          # mullions.py: frames in the pane's plane furnish nothing
                continue
            V, spans, I = _tris(q.read_text(errors='replace').splitlines())
            if not len(V) or not I:
                continue
            I = np.array(I[:len(I) // 3 * 3])
            if I.max() >= len(V):
                continue
            T = V[I].reshape(-1, 3, 3)
            lo = np.floor(T[:, :, [0, 2]].min(1) / COVER_CELL).astype(int)
            hi = np.floor(T[:, :, [0, 2]].max(1) / COVER_CELL).astype(int)
            ym = T[:, :, 1].max(1)
            huge = (hi[:, 0] - lo[:, 0] + 1) * (hi[:, 1] - lo[:, 1] + 1) > 2500     # a huge sheet: its middle only
            mid = (lo[huge] + hi[huge]) // 2; lo[huge] = mid; hi[huge] = mid
            cells += _raster(lo, hi, ym)
        top = {}
        if cells:                                                       # each cell's highest triangle (speed: no Python raster)
            K = np.concatenate([k for k, _ in cells]); Y = np.concatenate([y for _, y in cells])
            uk, inv = np.unique(K, axis=0, return_inverse=True)
            best = np.full(len(uk), -np.inf); np.maximum.at(best, inv.ravel(), Y)
            top = {(int(a), int(b)): y for (a, b), y in zip(uk, best)}
        _covers[key] = top
    top = _covers[key]
    if not top: return None

    def cover(V, t, n):
        cx, cy, cz = (sum(V[i][j] for i in t) / 3 for j in range(3))
        l = (n[0] ** 2 + n[1] ** 2) ** .5
        if l < 1e-6: return None
        ux, uz = n[0] / l, n[1] / l
        def hits(sgn):
            return sum(top.get((int(np.floor((cx + sgn * ux * s) / COVER_CELL)), int(np.floor((cz + sgn * uz * s) / COVER_CELL))),
                               -1e9) > cy + 0.5 for s in COVER_STEPS)
        a, b = hits(1), hits(-1)
        return None if a == b else a > b
    return cover
_centres = {}


_furnished = {}
FURNISH_STEPS, FURNISH_DY, SHELL_MIN_Y, SHELL_MIN_EXTENT = (1.5, 3.0, 5.0, 8.0, 12.0, 16.0), 6.0, 4.0, 40.0


def _model_furnished(p, glass_files):
    """furnished(c, inward, y) for _inner_panes: whether the piece has interior surfaces (INTERIOR_RE materials) behind a pane,
    within FURNISH_DY of its height. Only for building-sized pieces (opaque plan extent >= SHELL_MIN_EXTENT) and panes at least
    SHELL_MIN_Y up, so bus shelters and kiosks keep plain glass. None where it does not apply."""
    key = _piece(p)
    if not key: return None
    if key not in _furnished:
        grid, xs, zs, parts = {}, [], [], []
        for q in _piece_files(p.parent, key):
            if q in glass_files or '_framelines' in q.name:          # mullions.py: frames in the pane's plane furnish nothing
                continue
            V, spans, I = _tris(q.read_text(errors='replace').splitlines())
            I = I[:len(I) // 3 * 3]
            if not len(V) or not I or max(I) >= len(V):
                continue
            xs += [V[:, 0].min(), V[:, 0].max()]; zs += [V[:, 2].min(), V[:, 2].max()]
            if not INTERIOR_RE.search(q.name[len(key[0]):]):
                continue
            C = V[np.array(I)].reshape(-1, 3, 3).mean(1)
            parts.append((np.floor(C[:, [0, 2]] / 2).astype(np.int64), C[:, 1]))
        if parts:                                                       # each 2 m cell's lowest and highest interior point
            K = np.concatenate([k for k, _ in parts]); Y = np.concatenate([y for _, y in parts])
            uk, inv = np.unique(K, axis=0, return_inverse=True); inv = inv.ravel()
            lo = np.full(len(uk), 1e9); hi = np.full(len(uk), -1e9)
            np.minimum.at(lo, inv, Y); np.maximum.at(hi, inv, Y)
            for (a, b), l, h in zip(uk, lo, hi):
                grid[(int(a), int(b))] = (l, h)
        big = xs and max(max(xs) - min(xs), max(zs) - min(zs)) >= SHELL_MIN_EXTENT
        _furnished[key] = grid if big else None
    grid = _furnished[key]
    if grid is None: return None

    def furnished(c, n, y):
        if y < SHELL_MIN_Y: return None
        l = (n[0] ** 2 + n[1] ** 2) ** .5
        if l < 1e-6: return None
        for s in FURNISH_STEPS:
            k = (int(np.floor((c[0] + n[0] / l * s) / 2)), int(np.floor((c[2] + n[1] / l * s) / 2)))
            lo, hi = grid.get(k, (1e9, -1e9))
            if lo - FURNISH_DY <= y <= hi + FURNISH_DY:
                return True
        return False
    return furnished


def _model_centre(p):
    """Plan centre (x, z) of the bounding box of every object converted from p's model (msfs2xp: <model>_<hash>_<material>.obj)."""
    key = _piece(p)
    if not key: return None
    if key not in _centres:
        xs, zs = [], []
        for q in _piece_files(p.parent, key):
            for l in q.read_text(errors='replace').splitlines():
                if l.startswith('VT '):
                    w = l.split(); xs.append(float(w[1])); zs.append(float(w[3]))
        _centres[key] = ((min(xs) + max(xs)) / 2, (min(zs) + max(zs)) / 2) if xs else None
    return _centres[key]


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


GIANT_EDGE_M = 150.0     # a triangle edge longer than this, and 3x the size of everything else in the object, is a helper sheet


_sizes = {}


def _ordinary_extent(path):
    """(min, max) xyz of the triangles of one object with every edge under GIANT_EDGE_M, or None."""
    V, I = [], []
    for l in path.read_text(errors='replace').splitlines():
        w = l.split()
        if w[:1] == ['VT']: V.append([float(x) for x in w[1:4]])
        elif w[:1] in (['IDX10'], ['IDX']): I += [int(x) for x in w[1:]]
    if not V or len(I) < 3: return None
    V = np.array(V); T = np.array(I[:len(I) - len(I) % 3]).reshape(-1, 3); P = V[T]
    e = np.max([np.linalg.norm(P[:, a] - P[:, b], axis=1) for a, b in ((0, 1), (1, 2), (2, 0))], axis=0)
    T = T[e <= GIANT_EDGE_M]
    if not len(T): return None
    U = V[T.reshape(-1)]
    return U.min(0), U.max(0)


def _model_size(path):
    """Diagonal of everything ordinary in path's whole model (every <model>_<hash>_*.obj), m."""
    m = MODEL_RE.match(path.name)
    group = m.group(1) if m else path.stem
    if group not in _sizes:
        ext = [x for x in (_ordinary_extent(q) for q in (path.parent.glob(group + '_*.obj') if m else [path])) if x]
        _sizes[group] = float(np.linalg.norm(np.max([b for _, b in ext], 0) - np.min([a for a, _ in ext], 0))) if ext else 0.0
    return _sizes[group]


def _drop_giant_sheets(path):
    """MSFS helper quads (shadow catchers, placeholder planes: KPHX's piers, beacon, sky train dummies and every jetway
    carry one, 0.4-8 km^2, one-sided facing down) were drawn as solid geometry: seen from below, wherever the terrain
    dips under the object's origin, they covered the sky with a stretched concrete texture. Drops every triangle of a
    non-draped object with an edge longer than GIANT_EDGE_M. Returns the number dropped."""
    L = path.read_text(errors='replace').splitlines()
    if any(l.strip() == 'ATTR_draped' for l in L): return 0
    V, I, head, body = [], [], [], []
    for l in L:
        w = l.split()
        if w[:1] == ['VT']: V.append([float(x) for x in w[1:4]])
        elif w[:1] in (['IDX10'], ['IDX']): I += [int(x) for x in w[1:]]
        elif w[:1] == ['POINT_COUNTS'] or not w: continue
        elif not V: head.append(l)
        else: body.append(l)
    if not V or not I: return 0
    V = np.array(V); NI, out, n = [], [], 0
    def edges(T):
        P = V[T]
        return np.max([np.linalg.norm(P[:, a] - P[:, b], axis=1) for a, b in ((0, 1), (1, 2), (2, 0))], axis=0)
    # speed: the limit is never under GIANT_EDGE_M, so a file with no longer edge drops nothing and needs no model size
    # (the model-size walk re-reads every sibling OBJ: about a third of this pass at CYYC)
    whole = np.array(I[:len(I) - len(I) % 3], dtype=int).reshape(-1, 3)
    whole = whole[(whole < len(V)).all(1)] if len(whole) else whole
    if not len(whole) or not (edges(whole) > GIANT_EDGE_M).any(): return 0
    size = _model_size(path)
    limit = max(GIANT_EDGE_M, 3.0 * size)          # a terminal's own long roof panels stay
    for l in body:
        w = l.split()
        if w[:1] != ['TRIS']: out.append(l); continue
        st, cnt = int(w[1]), int(w[2]); T = np.array(I[st:st + cnt - cnt % 3], dtype=int).reshape(-1, 3)
        if not len(T): continue
        e = edges(T)
        keep = T[e <= limit]; n += int((e > limit).sum())
        if len(keep):
            out.append(f'TRIS {len(NI)} {keep.size}'); NI += keep.reshape(-1).tolist()
    if not n: return 0
    res = head + [f'POINT_COUNTS {len(V)} 0 0 {len(NI)}', '']
    res += [l for l in L if l.startswith('VT ')] + ['']
    res += ['IDX10 ' + ' '.join(map(str, NI[k:k + 10])) for k in range(0, len(NI) - len(NI) % 10, 10)]
    res += [f'IDX {i}' for i in NI[len(NI) - len(NI) % 10:]] + [''] + out
    tmp = path.with_name(path.name + '.xpab-tmp')                       # whole-file swap: a sibling's model size, read in another
    tmp.write_text('\n'.join(res) + '\n'); tmp.replace(path)          # process meanwhile, never sees half a file
    return n


def _drop_giant_sheets_all(paths):
    """_drop_giant_sheets on every file, spread over processes. Order does not matter: a file only loses triangles with an edge
    over GIANT_EDGE_M, which _ordinary_extent (the model sizes) already leaves out, so no file's result depends on another's."""
    _sizes.clear()
    return sum(finish_pool.each(_drop_giant_sheets, [(p,) for p in paths]))


BRIDGE_RE = re.compile(r'(?<!jet)bridge(?!beam)', re.I)
DECK_NY, DECK_Y = 0.85, 1.0      # an upward face (normal y) at least this high above the object's base is a deck
THIN_BRIDGE_M, THIN_DECK_Y = 3.0, 0.5      # a bridge no thicker than this that reaches below its own zero: a deck is this far above its lowest point


def _thin_bridges(paths):
    """{file: height its decks lie above} for the parts of thin bridges placed at road level (KPHX 42nd Street, 2 m thick: every deck is
    under DECK_Y, so none was hard)"""
    span = {}
    for p in paths:
        with open(p, errors='replace') as f: y = [float(l.split()[2]) for l in f if l.startswith('VT')]
        if y: lo, hi, ps = span.get(_piece(p) or p, (0, -9e9, [])); span[_piece(p) or p] = (min(lo, min(y)), max(hi, max(y)), ps + [p])
    return {p: lo + THIN_DECK_Y for lo, hi, ps in span.values() if lo < -.3 and hi - lo <= THIN_BRIDGE_M for p in ps}


def _hard_decks(path, above=DECK_Y):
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
    V = np.array(V); NI, out, n = [], [], 0    # msfs2xp objects keep their origin on the ground
    for l in body:
        w = l.split()
        if w[:1] != ['TRIS']: out.append(l); continue
        st, cnt = int(w[1]), int(w[2]); T = np.array(I[st:st + cnt], np.int64).reshape(-1, 3)   # none left when the glass step dropped them all (LIRF)
        ny = V[T, 4].mean(1); hy = V[T, 1].min(1)
        deck = (ny > DECK_NY) & (hy > above)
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


def _is_glass(p, L):
    tex = next((l.split(None, 1)[1] for l in L if l.startswith('TEXTURE ') and len(l.split()) > 1), '')
    if not any(l.strip() == 'ATTR_blend' for l in L): return False          # authored solid: stays as it is
    return bool(GLASS_RE.search(tex) or GLASS_NAME_RE.search(p.name))


def _tris(L):
    """(vertices (n, 3), [(line index, start, count)], indices) of an OBJ8's lines."""
    vt, ix, spans = [], [], []
    for k, l in enumerate(L):
        if l.startswith('VT '):
            vt.append(l)
        elif l.startswith('IDX'):
            ix.append(l)
        elif l.startswith('TRIS '):
            w = l.split(); spans.append((k, int(w[1]), int(w[2])))
    return _vt_xyz(vt), spans, _idx(ix)


def _vt_xyz(lines):
    """the x y z of VT lines, (n, 3)"""
    if not lines: return np.zeros((0, 3))
    a = obj_numbers.floats([l[3:].strip() for l in lines])
    return a[:, :3].copy() if a is not None else np.array([[float(x) for x in l.split()[1:4]] for l in lines], np.float64).reshape(-1, 3)


def _idx(lines):
    """the indices of IDX / IDX10 lines, in order, as a list of ints"""
    return obj_numbers.ints([l.split(None, 1)[1] for l in lines if len(l.split(None, 1)) > 1]).tolist()


def _drop_tris(L, drop):
    """L with the triangles whose first index position is in drop removed (IDX and TRIS rewritten)."""
    _, spans, I = _tris(L)
    NI, new_tris = [], {}
    for k, st, cnt in spans:
        a = len(NI)
        for t in range(st, st + cnt - 2, 3):
            if t not in drop:
                NI += I[t:t + 3]
        new_tris[k] = f'TRIS {a} {len(NI) - a}'
    out, idx_done = [], False
    for k, l in enumerate(L):
        if l.startswith('IDX'):
            if not idx_done:
                out += ['IDX10 ' + ' '.join(map(str, NI[j:j + 10])) for j in range(0, len(NI) - len(NI) % 10, 10)]
                out += [f'IDX {i}' for i in NI[len(NI) - len(NI) % 10:]]
                idx_done = True
            continue
        if l.startswith('POINT_COUNTS'):
            w = l.split(); w[4] = str(len(NI)); l = ' '.join(w)
        out.append(new_tris.get(k, l))
    return out


SPLIT_RE = re.compile(r'(_b\d+)?\.obj$')
GLAZING_M = 0.25                       # the two panes of double glazing: one window
COVER_STEP_M, COVER_STEPS_MAX, GLASS_CELL_M, EDGE_M, PARTLY = 1.0, 24, 2.0, 0.002, 0.2


def _pane_points(T):
    """points all over a triangle, just inside its edges, COVER_STEP_M apart (at most COVER_STEPS_MAX rows)"""
    m = int(min(COVER_STEPS_MAX, max(3, np.ceil(np.linalg.norm(T - np.roll(T, 1, 0), axis=1).max() / COVER_STEP_M))))
    i, j = np.meshgrid(np.arange(m + 1), np.arange(m + 1)); k = i + j <= m
    w = np.stack([i[k], j[k], m - i[k] - j[k]], 1) / m
    w = w * .97 + .01
    return w @ T


class _Panes:
    """the glass triangles of one building piece, found by place"""
    def __init__(self, T, N):
        self.T, self.N = T, N; self.on = np.zeros(len(T), bool); self.grid, self.wide = {}, []
        self.e, self.f = T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]
        d00, d01, d11 = (self.e ** 2).sum(1), (self.e * self.f).sum(1), (self.f ** 2).sum(1)
        den = np.maximum(d00 * d11 - d01 * d01, 1e-12); self.d = d00, d01, d11, den
        # metres inside each edge per barycentric unit
        self.h = [np.sqrt(den / np.maximum(x, 1e-12)) for x in (d11, d00, ((self.f - self.e) ** 2).sum(1))]

    def cells(self, k, pad=0.0):
        lo = np.floor((self.T[k].min(0) - pad) / GLASS_CELL_M).astype(int); hi = np.floor((self.T[k].max(0) + pad) / GLASS_CELL_M).astype(int)
        if np.prod(hi - lo + 1) > 4000: return None
        return [(x, y, z) for x in range(lo[0], hi[0] + 1) for y in range(lo[1], hi[1] + 1) for z in range(lo[2], hi[2] + 1)]

    def add(self, k):
        self.on[k] = True; c = self.cells(k, GLAZING_M)
        if c is None: self.wide.append(k)
        else:
            for q in c: self.grid.setdefault(q, []).append(k)

    def cover(self, k):
        """(share of triangle k under kept panes, the nearest such pane's distance behind it)"""
        c = self.cells(k)
        near = np.flatnonzero(self.on) if c is None else np.array(sorted({m for q in c for m in self.grid.get(q, ())} | set(self.wide)), int)
        near = near[self.on[near] & (near != k)] if len(near) else near
        if not len(near): return 0.0, 0.0
        n = self.N[k]; near = near[(np.abs(self.N[near] @ n) >= .995)]
        off = ((self.T[near, 0] - self.T[k].mean(0)) @ n) if len(near) else np.zeros(0)
        keep = np.abs(off) <= GLAZING_M + .05; near, off = near[keep], off[keep]
        if not len(near): return 0.0, 0.0
        P = _pane_points(self.T[k])[:, None] - self.T[near][None, :, 0]
        a, b = np.einsum('pti,ti->pt', P, self.e[near]), np.einsum('pti,ti->pt', P, self.f[near]); d00, d01, d11, den = (x[near] for x in self.d)
        v, w = (d11 * a - d01 * b) / den, (d00 * b - d01 * a) / den
        hv, hw, hu = (x[near] for x in self.h)
        hit = (v * hv >= -EDGE_M) & (w * hw >= -EDGE_M) & ((1 - v - w) * hu >= -EDGE_M) & (np.abs(np.einsum('pti,ti->pt', P, self.N[near])) <= GLAZING_M)
        used = hit.any(0)
        return float(hit.any(1).mean()), float(off[used][np.abs(off[used]).argmin()]) if used.any() else 0.0


def _drop_glass_overlaps(files, log, solid=None):
    """Panes of one model drawn twice by its glass objects (FSimStudios CYYC: 'Glass_Main' and 'Glass_Main_Interior' coplanar over
    13,000 m2; the two sheets of double glazing) z-fight or swap order: the windows flicker. Keep each pane once: exterior before
    interior, then the more solid glass (solid: {path: opacity}), then the larger object. A pane goes only where the kept ones cover
    all of it (its centre alone was asked once: EFHK's hotel lost facades of 900 m2 to one small pane, owner 2026-12-30). One partly
    covered in the same plane is moved SEPARATE_M off it. Returns triangles dropped."""
    groups = {}
    for p, L in files.items():
        m = MODEL_RE.match(p.name)
        if m:
            groups.setdefault((m.group(1), (SPLIT_RE.search(p.name).group(1) or '')), []).append(p)
    dropped = 0
    for key, ps in groups.items():
        ps.sort(key=lambda q: ('interior' in q.name.lower(), -(solid or {}).get(q, 0), -len(files[q])))
        T, of = [], []
        for q in ps:
            V, spans, I = _tris(files[q])
            for _, st, cnt in spans:
                for t in range(st, st + cnt - 2, 3):
                    if max(I[t:t + 3]) < len(V): T.append(V[I[t:t + 3]]); of.append((q, t))
        if len(T) < 2: continue
        T = np.array(T); N = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]); A = np.linalg.norm(N, axis=1); good = A > 1e-9
        N = N / np.maximum(A, 1e-9)[:, None]; panes = _Panes(T, N); drop, move = {}, {}
        for k in np.flatnonzero(good):
            if panes.cover(k)[0] >= 1: drop.setdefault(of[k][0], set()).add(of[k][1])
            else: panes.add(k)
        # a small pane kept before a wide one that covers it
        for k in sorted(np.flatnonzero(panes.on), key=lambda k: A[k]):
            share, off = panes.cover(k)
            if share >= 1: panes.on[k] = False; drop.setdefault(of[k][0], set()).add(of[k][1])
            elif share > PARTLY and abs(off) < SEPARATE_M and k not in move:
                move[k] = N[k] * (-SEPARATE_M if off >= 0 else SEPARATE_M); panes.T[k] += move[k]
        for q in ps:
            mine = {of[k][1]: d for k, d in move.items() if of[k][0] == q}
            if mine: files[q] = _move_tris(files[q], mine)
            if q in drop: files[q] = _drop_tris(files[q], drop[q]); dropped += len(drop[q])
    return dropped


def _move_tris(L, by):
    """L with the triangles whose first index position is in by {position: (x, y, z)} moved, on corners of their own"""
    vt = [k for k, l in enumerate(L) if l.startswith('VT ')]; _, _, I = _tris(L); extra = []
    for t, d in by.items():
        for j in range(3):
            w = L[vt[I[t + j]]].split(); extra.append('VT %.4f %.4f %.4f ' % tuple(float(w[1 + i]) + d[i] for i in range(3)) + ' '.join(w[4:]))
            I[t + j] = len(vt) + len(extra) - 1
    out, done = [], False
    for k, l in enumerate(L):
        if l.startswith('IDX'):
            if not done:
                m = len(I) - len(I) % 10; done = True
                out += ['IDX10 ' + ' '.join(map(str, I[j:j + 10])) for j in range(0, m, 10)] + [f'IDX {i}' for i in I[m:]]
            continue
        if l.startswith('POINT_COUNTS'):
            w = l.split(); w[1] = str(len(vt) + len(extra)); l = ' '.join(w)
        out.append(l)
        if k == vt[-1]: out += extra
    return out


COPLANAR_M, SEPARATE_M = 0.02, 0.04


def _bar_in_pane(T, n, flat):
    """does the middle of an opaque triangle lie on pane T (normal n), in its plane? Slim bars across a large pane miss the pane's own
    middle (EFHK, owner 2026-12-31 "still flickering": 94 m2 of slats on one terminal)."""
    C, N = flat; e, f = T[1] - T[0], T[2] - T[0]; lo, hi = T.min(0) - COPLANAR_M, T.max(0) + COPLANAR_M
    k = np.flatnonzero(((C >= lo) & (C <= hi)).all(1))
    if not len(k): return False
    r = C[k] - T[0]; k = (np.abs(N[k] @ n) >= .995) & (np.abs(r @ n) <= COPLANAR_M); r = r[k]
    ee, ef, ff, re, rf = e @ e, e @ f, f @ f, r @ e, r @ f; den = ee * ff - ef * ef
    if not len(r) or abs(den) < 1e-12: return False
    v, w = (ff * re - ef * rf) / den, (ee * rf - ef * re) / den
    return bool(((v > .001) & (w > .001) & (v + w < .999)).any())


def _separate_from_opaque(files, obj_dir):
    """Glass panes lying in the same plane as an opaque surface of their model (FSimStudios CYYC: 'Glass_Main' drawn exactly on
    the alpha-cut 'WindowFrames', 715 m2 of clerestory band) z-fight: the frames flicker through the glass. Such a pane's corners
    are moved SEPARATE_M behind it (toward the building's inside where that can be told, else against the pane's normal).
    Returns panes moved."""
    moved = 0
    by_model = {}
    for p in files:
        if _piece(p): by_model.setdefault(_piece(p), []).append(p)
    for key, ps in by_model.items():
        grid = {}
        for q in _piece_files(obj_dir, key):
            if q in files:
                continue
            V, spans, I = _tris(q.read_text(errors='replace').splitlines())
            I = I[:len(I) // 3 * 3]
            if not I or max(I) >= len(V):
                continue
            T = V[np.array(I)].reshape(-1, 3, 3)
            N = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]); A = np.linalg.norm(N, axis=1); ok = A > 1e-9
            T, N = T[ok], N[ok] / A[ok, None]
            if len(T):
                grid.setdefault('T', []).append(T); grid.setdefault('N', []).append(N)
        if not grid:
            continue
        # speed: each 2 m cell's triangles as arrays, so a pane's 27 neighbouring cells are screened at once; only those that
        # pass a slightly looser screen go through the exact test below, whose answer (any hit) does not depend on the order
        T, N = np.concatenate(grid['T']), np.concatenate(grid['N'])
        K = (T.mean(1) // 2).astype(int)
        uk, inv = np.unique(K, axis=0, return_inverse=True); inv = inv.ravel()
        order = np.argsort(inv, kind='stable'); parts = np.split(order, np.flatnonzero(np.diff(inv[order])) + 1)
        packed = {tuple(int(x) for x in uk[inv[g[0]]]): (T[g], N[g]) for g in parts}
        flat = T.mean(1), N
        for p in ps:
            L = files[p]
            V, spans, I = _tris(L)
            shift = {}
            for _, st, cnt in spans:
                for k in range(st, st + cnt - 2, 3):
                    t = I[k:k + 3]
                    if max(t) >= len(V): continue
                    T = V[t]; n = np.cross(T[1] - T[0], T[2] - T[0]); a = np.linalg.norm(n)
                    if a < 1e-9: continue
                    n = n / a; c = T.mean(0); cell = tuple((c // 2).astype(int)); hit = _bar_in_pane(T, n, flat)
                    near = [packed[k] for k in ((cell[0] + dx, cell[1] + dy, cell[2] + dz)
                                                for dx in (-1, 0, 1) for dy in (-1, 0, 1) for dz in (-1, 0, 1)) if k in packed]
                    if near and not hit:
                        UU = np.concatenate([u for u, _ in near]); UN = np.concatenate([un for _, un in near])
                        keep = (np.abs(UN @ n) >= 0.995 - 1e-6) & (np.abs(np.einsum('ij,ij->i', UN, c - UU[:, 0])) <= COPLANAR_M + 1e-6)
                        for U, un in zip(UU[keep], UN[keep]):
                            if abs(un @ n) < 0.995 or abs(un @ (c - U[0])) > COPLANAR_M: continue
                            v0, v1, v2 = U[1] - U[0], U[2] - U[0], c - U[0]
                            d00, d01, d11 = v0 @ v0, v0 @ v1, v1 @ v1; den = d00 * d11 - d01 * d01
                            if abs(den) < 1e-12: continue
                            v = (d11 * (v2 @ v0) - d01 * (v2 @ v1)) / den
                            w = (d00 * (v2 @ v1) - d01 * (v2 @ v0)) / den
                            if v >= -0.01 and w >= -0.01 and v + w <= 1.01: hit = True; break
                    if not hit: continue
                    cover = _model_cover(p, set(files))
                    side = cover(V, t, (n[0], n[2])) if cover and abs(n[1]) <= 0.5 else None
                    d = (n if side else -n) * SEPARATE_M          # inside is the normal's side -> move that way
                    for i in t: shift.setdefault(i, d)
                    moved += 1
            if shift:
                out, vi = [], 0
                for l in L:
                    if l.startswith('VT '):
                        if vi in shift:
                            w = l.split(); x = [float(w[1 + j]) + shift[vi][j] for j in range(3)]
                            l = 'VT %.4f %.4f %.4f ' % tuple(x) + ' '.join(w[4:])
                        vi += 1
                    out.append(l)
                files[p] = out
    return moved


LAMP_FRACTION = 0.03
# Night textures are dimmed to SOFT because a facade's windows glowed too much. Inside a terminal the same factor put out its lit
# signs, screens and ceiling strips (owner 2026-12-20, KPDX: "seems dark"). An interior object keeps its night texture as the package
# made it (and so does the building's main model where it shares that texture: KPDX's ceiling lights) unless that covers most of it: a whole room baked as glowing (ESSA's ceilings, Whitehorse's rooms) stays dimmed.
INDOOR_LIT = 0.30
LIT_SIGN_RE = re.compile(r'(^|_)(back)?lit_?signs?(_|\d|$)', re.I)
GLOW, GLOW_CEILING, GLOW_LUMINANCE, GLOW_MAX_PX, GLOW_SUFFIX = 0.20, 0.30, 1000, 1024, '_xpglow.png'
INTERIOR_RE = re.compile(r'interior|_inte_|_int\d*\.obj|ceiling|floor|carpet|terr?azzo|marble|granit|wallpaper|linoleum|'
                         r'restaurant|shops?\b|stands|bays|_seats?', re.I)


def _lit_share(f):
    """the share of a night texture that glows"""
    return float((np.asarray(Image.open(f).convert('RGB')).max(2) > 40).mean())


def _sparse(f):
    """An emissive map that is dark but for a few small spots (lamp lenses, sign letters): under LAMP_FRACTION of its pixels lit."""
    a = np.asarray(Image.open(f).convert('RGB'))
    return (a.max(2) > 40).mean() < LAMP_FRACTION


# Interior fixtures (owner 2026-12-18: "a more real physics based lighting would be nicer ... mindful of performance"): the
# pack's own lamp maps mark its ceiling fixtures (FSS *_LM: lens spots on the ceiling texture). A real X-Plane spill light
# hangs FIXTURE_DROP_M under the lenses, one per FIXTURE_SPACING_M plan cell and storey band, so floors get pools of light and
# furniture is lit; the flat albedo glow drops to a fill (GLOW_FILL) wherever fixtures were found.
FIXTURE_SPACING_M, FIXTURE_STOREY_M, FIXTURE_DROP_M, FIXTURE_MAX_PER_PIECE = 10.0, 3.0, 0.06, 600
FIXTURE_LIT_MIN, FIXTURE_REACH_M, FIXTURE_SEMI = 100, 15.0, 0.30
FIXTURE_RGB = (2.0, 1.8, 1.5)                    # warm white, HDR radiance (apron floods here 1.5-4.5)
GLOW_FILL, GLOW_FILL_CEILING = 0.10, 0.15
_BARY = [(1 / 3, 1 / 3, 1 / 3), (.6, .2, .2), (.2, .6, .2), (.2, .2, .6), (.8, .1, .1), (.1, .8, .1), (.1, .1, .8)]


def _fixture_lights(obj_dir, tex_dir, glass_files, sparse):
    """Spill lights under the lamp-map fixtures of each glazed piece's ceilings. sparse: names of the lamp maps that are dark
    but for small spots. Returns (lights, pieces lit)."""
    by = {}
    for p in glass_files:
        if _piece(p): by.setdefault(_piece(p), set()).add(p)
    got = finish_pool.each(_piece_fixtures, [(key, obj_dir, tex_dir, by[key], sparse) for key in sorted(by)], least=4)
    return sum(got), {key for key, n in zip(sorted(by), got) if n}


def _piece_fixtures(key, obj_dir, tex_dir, glass_files, sparse):
    """_fixture_lights for one piece: the number of lights"""
    total, maps = 0, {}
    for key in (key,):
        found = []                                       # (obj path, (x, y, z))
        for q in sorted(_piece_files(obj_dir, key)):
            if q in glass_files: continue
            L = q.read_text(errors='replace').splitlines()
            lit = next((l.split(None, 1)[1].strip() for l in L if l.startswith('TEXTURE_LIT ')), None)
            if not lit: continue
            f = tex_dir / lit.split('/')[-1]
            if f.suffix.lower() != '.png' or not f.exists() or f.name not in sparse: continue
            if f.name not in maps:
                A = np.asarray(Image.open(f).convert('RGB')).max(2) >= FIXTURE_LIT_MIN
                ys, xs = np.nonzero(A)
                maps[f.name] = np.c_[xs / A.shape[1], 1 - ys / A.shape[0]] if len(xs) else np.zeros((0, 2))
            spots = maps[f.name]
            if not len(spots): continue
            V, spans, I = _tris(L)
            UV = np.array([[float(x) for x in l.split()[7:9]] for l in L if l.startswith('VT ')])
            N = np.array([[float(x) for x in l.split()[4:7]] for l in L if l.startswith('VT ')])
            if not len(V): continue
            for _, st, cnt in spans:
                for k in range(st, st + cnt - 2, 3):
                    t = I[k:k + 3]
                    if max(t) >= len(V) or N[t, 1].mean() > -0.7: continue      # lenses face down (ceiling-mounted)
                    P, U = V[t], UV[t]
                    # does the lamp map put a lens inside this triangle? (the map tiles: large ceilings repeat it)
                    lo, hi = np.floor(U.min(0)), np.floor(U.max(0))
                    if (hi - lo + 1).prod() > 4:
                        has = True                                             # spans whole tiles: lenses certain
                    else:
                        d = U[1:] - U[0]; det = d[0, 0] * d[1, 1] - d[0, 1] * d[1, 0]
                        if abs(det) < 1e-12: continue
                        has = False
                        for ox in np.arange(lo[0], hi[0] + 1):
                            for oy in np.arange(lo[1], hi[1] + 1):
                                w = spots + (ox, oy) - U[0]
                                l1 = (w[:, 0] * d[1, 1] - w[:, 1] * d[1, 0]) / det
                                l2 = (w[:, 1] * d[0, 0] - w[:, 0] * d[0, 1]) / det
                                if np.any((l1 >= 0) & (l2 >= 0) & (l1 + l2 <= 1)): has = True; break
                            if has: break
                    if not has: continue
                    # fixture points over the triangle on the spacing grid (its centroid at least)
                    pts = [P.mean(0)]
                    e = P[1:, [0, 2]] - P[0, [0, 2]]; det = e[0, 0] * e[1, 1] - e[0, 1] * e[1, 0]
                    if abs(det) > 1e-9:
                        x0, z0 = P[:, [0, 2]].min(0); x1, z1 = P[:, [0, 2]].max(0)
                        for gx in np.arange(np.ceil(x0 / FIXTURE_SPACING_M), np.floor(x1 / FIXTURE_SPACING_M) + 1):
                            for gz in np.arange(np.ceil(z0 / FIXTURE_SPACING_M), np.floor(z1 / FIXTURE_SPACING_M) + 1):
                                qx, qz = (gx + .5) * FIXTURE_SPACING_M - P[0, 0], (gz + .5) * FIXTURE_SPACING_M - P[0, 2]
                                l1 = (qx * e[1, 1] - qz * e[1, 0]) / det; l2 = (qz * e[0, 0] - qx * e[0, 1]) / det
                                if l1 >= 0 and l2 >= 0 and l1 + l2 <= 1:
                                    pts.append(P[0] + l1 * (P[1] - P[0]) + l2 * (P[2] - P[0]))
                    found += [(q, tuple(p)) for p in pts]
        if not found: continue
        cells = {}
        for q, (x, y, z) in found:
            c = (int(np.floor(x / FIXTURE_SPACING_M)), int(np.floor(z / FIXTURE_SPACING_M)), int(np.floor(y / FIXTURE_STOREY_M)))
            cells.setdefault(c, []).append((q, (x, y, z)))
        chosen = sorted(cells.values(), key=len, reverse=True)[:FIXTURE_MAX_PER_PIECE]
        per_obj = {}
        for grp in chosen:
            P = np.array([p for _, p in grp])
            mid = P.mean(0); j = int(np.argmin(np.linalg.norm(P - mid, axis=1)))   # a real lens, not a point between two
            per_obj.setdefault(grp[j][0], []).append(P[j])
        for q, pts in per_obj.items():
            L = q.read_text(errors='replace').splitlines()
            L += [f'LIGHT_PARAM full_custom_halo_night {x:.4f} {y - FIXTURE_DROP_M:.4f} {z:.4f} '
                  f'{FIXTURE_RGB[0]:.3f} {FIXTURE_RGB[1]:.3f} {FIXTURE_RGB[2]:.3f} 1.0 {FIXTURE_REACH_M:.2f} '
                  f'0.00000 -1.00000 0.00000 {FIXTURE_SEMI:.4f}' for x, y, z in pts]
            q.write_text('\n'.join(L) + '\n'); total += len(pts)
    return total


# Mast lenses (owner 2026-12-18, CYYC: "zero visible change to the ramp lights"): FSimStudios' apron masts carry no
# macro_light at all, only lamp-map lenses on their heads (TermAssets_LM: 4 heads on the 18 m mast, ~14 concourse-roof masts
# at 15.5 m), tilted down and out (lens normal y -0.1 .. -0.95; ceiling fixtures face straight down and are left to
# _fixture_lights). Each head gets a stock-style apron flood (spot_params_sp_pm in candela, 60 deg below the horizon toward
# the lens's facing, plus a lamp glow), one per LENS_CELL_M cell.
LENS_MIN_Y, LENS_CELL_M, LENS_NY, LENS_MAX_AREA_M2 = 6.0, 3.0, (-0.95, -0.1), 1.5
LENS_CD_PER_M2, LENS_MIN_CD, LENS_MAX_CD, LENS_WIDTH, LENS_BB_CD = 400.0, 20000, 100000, 0.26, 3000
LENS_BB_WIDTH = 0.5            # the glow faces along the flood, as X-Plane's stock floods (mesh_convert MAST_FLOOD_BB_WIDTH)


BULB_OPEN, BULB_M2 = 0.3, 0.03           # a small ball's faces cancel out: its net area is under this share of the whole


@functools.lru_cache(maxsize=16)
def _lens_map(f, _mtime, least):
    return np.asarray(Image.open(f).convert('RGB')).max(2) >= least


# Lamps inside a building are no apron floods (owner 2026-12-20, KPDX: tall light posts and column lamps in the hall "way too
# bright"): the package gives them a glowing lens and no light, yet their lenses, 7-11 m up in a multi-storey model, were taken
# for mast heads: 40000-100000 cd each, and turned to the nearest stand with up to 150000 cd.
INDOORS_RE = re.compile(r'interior|indoor|inside|(?<![a-z])int(?![a-z])', re.I)       # as mesh_convert.convert._INDOORS


@functools.lru_cache(maxsize=2)
def _piece_tris(obj_dir, piece):
    T = [_read_tris(q) for q in _piece_files(obj_dir, piece)]
    return np.concatenate(T) if T else np.zeros((0, 3, 3))


def _indoors(path, points):
    """For each point of this object: is it inside the building the object belongs to (by the name, or the roof over it)?"""
    path = Path(path)
    if INDOORS_RE.search(path.stem):
        return [True] * len(points)
    piece = _piece(path) if len(points) else None
    return [x for _, x in under_roof.look(points, _piece_tris(path.parent, piece))] if piece else [False] * len(points)


def _lens_floods(obj_dir, tex_dir, sparse):
    """Apron floods at the lit lamp-map lenses of mast heads, appended to the OBJ that draws them. Returns the count."""
    return sum(finish_pool.each(_obj_lens_floods, [(q, tex_dir, sparse) for q in sorted(obj_dir.glob('*.obj'))
                                                   if not INDOORS_RE.search(q.stem)]))


def _obj_lens_floods(q, tex_dir, sparse):
    total = 0
    for q in (q,):
        L = q.read_text(errors='replace').splitlines()
        lit = next((l.split(None, 1)[1].strip() for l in L if l.startswith('TEXTURE_LIT ')), None)
        if not lit or any(l.startswith('LIGHT_PARAM spot_params_sp_pm') for l in L): continue
        f = tex_dir / lit.split('/')[-1]
        if f.suffix.lower() != '.png' or not f.exists(): continue
        dimmed = f.name.endswith(SOFT_SUFFIX) and _lamps_dimmed('\n'.join(L), f.name, _read_tris(q))
        if not dimmed and f.name not in sparse: continue
        A = _lens_map(str(f), f.stat().st_mtime_ns, FIXTURE_LIT_MIN * (SOFT if dimmed else 1)); H, W = A.shape
        rows = [l.split() for l in L if l.startswith('VT ')]
        if not rows: continue
        V = np.array([[float(x) for x in r[1:9]] for r in rows])
        I = []
        for l in L:
            if l.startswith('IDX'): I.extend(int(x) for x in l.split()[1:])
        I = np.array(I[:len(I) // 3 * 3]); I = I[I.reshape(-1, 3).max(1).repeat(3) < len(V)] if len(I) else I
        if not len(I): continue
        T = V[I].reshape(-1, 3, 8)
        c = T[:, :, :3].mean(1); n = T[:, :, 3:6].mean(1)
        n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-12
        area = 0.5 * np.linalg.norm(np.cross(T[:, 1, :3] - T[:, 0, :3], T[:, 2, :3] - T[:, 0, :3]), axis=1)
        sel = (c[:, 1] >= LENS_MIN_Y) & (n[:, 1] >= LENS_NY[0]) & (n[:, 1] <= LENS_NY[1])
        if not sel.any(): continue
        hit = np.zeros(len(T), bool)
        for b in _BARY[:4]:
            uv = b[0] * T[:, 0, 6:8] + b[1] * T[:, 1, 6:8] + b[2] * T[:, 2, 6:8]
            hit |= A[((1 - uv[:, 1] % 1) * (H - 1)).astype(int), ((uv[:, 0] % 1) * (W - 1)).astype(int)]
        sel &= hit
        if not sel.any(): continue
        # a warning bulb is a closed ball, not a lens: KPDX's masts carry one on top, which took the floods of their lamps
        k = np.where(hit & (c[:, 1] >= LENS_MIN_Y))[0]; X = T[k][:, :, :3]; group = _touching(X)
        flat = np.cross(X[:, 1] - X[:, 0], X[:, 2] - X[:, 0]) / 2
        for g in np.unique(group):
            m = group == g
            whole = area[k[m]].sum()
            if whole < BULB_M2 and np.linalg.norm(flat[m].sum(0)) < BULB_OPEN * whole: sel[k[m]] = False
        if not sel.any(): continue
        cells = {}
        for p, nn, ar in zip(c[sel], n[sel], area[sel]):
            cells.setdefault(tuple(np.floor(p / LENS_CELL_M).astype(int)), []).append((p, nn, ar))
        out = []
        heads = [np.mean([a for a, _, _ in grp], 0) for grp in cells.values()]
        for grp, inside in zip(list(cells.values()), _indoors(q, heads)):
            if inside: continue
            if sum(g[2] for g in grp) > LENS_MAX_AREA_M2: continue          # a lit window or sign, not a lamp head
            grp = [(a, b) for a, b, _ in grp]
            P = np.mean([a for a, _ in grp], 0); N = np.mean([b for _, b in grp], 0)
            hl = np.hypot(N[0], N[2])
            d = (0.5 * N[0] / hl, -0.86603, 0.5 * N[2] / hl) if hl > 0.05 else (0.0, -1.0, 0.0)
            cd = int(round(min(LENS_MAX_CD, max(LENS_MIN_CD, LENS_CD_PER_M2 * P[1] ** 2)), -2))
            out.append(f'LIGHT_PARAM spot_params_sp_pm {P[0]:.4f} {P[1]:.4f} {P[2]:.4f} 1.0000 0.9300 0.8200 1 {cd}cd '
                       f'{d[0]:.5f} {d[1]:.5f} {d[2]:.5f} {LENS_WIDTH:.4f}')
            out.append(f'LIGHT_PARAM spot_params_bb_pm {P[0]:.4f} {P[1]:.4f} {P[2]:.4f} 1.0000 0.9300 0.8200 {LENS_BB_CD}cd '
                       f'{d[0]:.5f} {d[1]:.5f} {d[2]:.5f} {LENS_BB_WIDTH:.4f}')
        q.write_text('\n'.join(L + out) + '\n'); total += len(out) // 2
    return total


# Lamp-headed masts with no light at all (owner 2026-12-18, CYYC old concourses: "dark masts that stand well above their
# roofs, with a larger rectangular housing at the top"): a slim vertical pole (plan extent <= MAST_POLE_EXT_M, MAST_MIN_H_M
# tall) carrying a separate housing on its axis (wider than the pole, at most MAST_HEAD_EXT_M) at its top, standing
# MAST_ABOVE_M above the roof or ground around it, gets a stock-style apron flood under the housing, aimed 60 deg below the
# horizon toward the lower side (the apron; straight down when the ground around is level). Heads already carrying a flood
# (macro lights, lamp-map lenses) within MAST_LIT_M are left alone.
MAST_POLE_EXT_M, MAST_MIN_H_M, MAST_HEAD_EXT_M, MAST_ABOVE_M, MAST_LIT_M = 1.2, 6.0, 3.0, 5.0, 4.0
# Heads on a bar (owner 2026-12-21: "a single light on a post with 4 lights"): MAST_BAR_HEADS or more unlit housings at one height
# (MAST_BAR_DY_M), within MAST_BAR_M of the pole's axis at its top, each get their own flood unless a light is within
# MAST_HEAD_LIT_M of that head. Lit heads are _light_lenses' work.
MAST_BAR_M, MAST_BAR_HEADS, MAST_BAR_DY_M, MAST_HEAD_LIT_M = 3.0, 2, 0.5, 1.0
# navaid masts, antennas, flags and interiors carry boxes on poles too
MAST_NOT_RE = re.compile(r'(^|_)(ils|vor|dme)|glide|locali[sz]er|antenna|radar|windsock|flag|interior', re.I)


def _components(V, I):
    """Connected triangle groups (by shared positions, 1 cm) of an OBJ's vertices: list of point arrays."""
    if not len(V) or not len(I): return []
    key = np.round(V / 0.01).astype(np.int64)
    _, inv = np.unique(key, axis=0, return_inverse=True); inv = inv.ravel()
    # speed: connected positions by min-label propagation with pointer jumping instead of a Python union-find
    TI = inv[I]
    lab = np.arange(inv.max() + 1)
    a, b = np.concatenate([TI[:, 0], TI[:, 1], TI[:, 2]]), np.concatenate([TI[:, 1], TI[:, 2], TI[:, 0]])
    while True:
        m = np.minimum(lab[a], lab[b])
        new = lab.copy(); np.minimum.at(new, a, m); np.minimum.at(new, b, m)
        new = new[new]
        while True:
            nn = new[new]
            if np.array_equal(nn, new): break
            new = nn
        if np.array_equal(new, lab): break
        lab = new
    tl = lab[TI[:, 0]]                                                  # each triangle's group
    order = np.argsort(tl, kind='stable'); st = tl[order]
    cut = np.flatnonzero(np.diff(st)) + 1
    parts = np.split(order, cut)                                        # triangle indices per group, by group label
    firsts = np.array([p[0] for p in parts])
    I = np.asarray(I)
    return [V[np.unique(I[parts[k]].ravel())] for k in np.argsort(firsts)]   # groups in order of their first triangle


def _mast_piece(files):
    """_mast_heads for one model piece's files (pieces are independent: each writes only its own files). Returns the count."""
    files = [Path(q) for q in files]
    total = 0
    geo, lit, glowing = {}, [], set()
    for q in files:
        L = q.read_text(errors='replace').splitlines()
        if any(l.startswith('TEXTURE_LIT') for l in L): glowing.add(q)
        rows = [l for l in L if l.startswith('VT ')]
        for l in L:
            if l.startswith('LIGHT_PARAM') and ('spot_params_sp' in l or 'full_custom_halo' in l):
                w = l.split(); lit.append((float(w[2]), float(w[3]), float(w[4])))
        if not rows: continue
        V = _vt_xyz(rows)
        I = _idx([l for l in L if l.startswith('IDX')])
        I = np.array(I[:len(I) // 3 * 3], dtype=int).reshape(-1, 3)
        geo[q] = (V, I[(I < len(V)).all(1)] if len(I) else I)
    if not geo: return 0
    allV = np.concatenate([V for V, _ in geo.values() if len(V)])
    if np.ptp(allV[:, 1]) < MAST_MIN_H_M: return 0
    ck = np.stack([np.floor(allV[:, 0] / 2), np.floor(allV[:, 2] / 2)], 1).astype(np.int64)
    uk, inv = np.unique(ck, axis=0, return_inverse=True)
    top_y = np.full(len(uk), -1e9); np.maximum.at(top_y, inv.ravel(), allV[:, 1])
    cells = {(int(a), int(b)): float(y) for (a, b), y in zip(uk, top_y)}
    ground = float(allV[:, 1].min())
    comps = {q: _components(V, I) for q, (V, I) in geo.items()}
    heads = [(P, q in glowing) for q, cs in comps.items() for P in cs
             if np.ptp(P[:, 1]) < 3.0 and 0.0 < max(np.ptp(P[:, 0]), np.ptp(P[:, 2])) <= MAST_HEAD_EXT_M]
    if not heads: return 0
    hc = np.array([[P[:, 0].mean(), P[:, 1].min(), P[:, 2].mean(), max(np.ptp(P[:, 0]), np.ptp(P[:, 2])), g] for P, g in heads])
    add = {}
    for q, cs in comps.items():
        for P in cs:
            ext = max(np.ptp(P[:, 0]), np.ptp(P[:, 2])); h = np.ptp(P[:, 1])
            if h < MAST_MIN_H_M or ext > MAST_POLE_EXT_M or h < 6 * max(ext, 0.05): continue
            cx, cz, top = P[:, 0].mean(), P[:, 2].mean(), P[:, 1].max()
            off = np.hypot(hc[:, 0] - cx, hc[:, 2] - cz); level = np.abs(hc[:, 1] - top) < 1.5
            near = (off < 0.5) & level & (hc[:, 3] > ext * 1.1)
            bar = (off >= 0.5) & (off <= MAST_BAR_M) & level & (hc[:, 3] <= MAST_POLE_EXT_M) & (hc[:, 4] == 0)
            if bar.sum() >= MAST_BAR_HEADS:                # heads on a bar: one height, each its own flood
                y0 = np.median(hc[bar][:, 1]); bar &= np.abs(hc[:, 1] - y0) <= MAST_BAR_DY_M
            if bar.sum() >= MAST_BAR_HEADS:
                hs = [cells[k] for dx in range(-5, 6) for dz in range(-5, 6) if max(abs(dx), abs(dz)) >= 2
                      and (k := (int(np.floor(cx / 2)) + dx, int(np.floor(cz / 2)) + dz)) in cells]
                if hs and top - np.median(hs) >= MAST_ABOVE_M:
                    for hx, hy, hz, _, _ in hc[bar]:
                        if any(math.dist((a, b, c), (hx, hy, hz)) < MAST_HEAD_LIT_M for a, b, c in lit): continue
                        d = (0.5 * (hx - cx) / max(np.hypot(hx - cx, hz - cz), 1e-6), -0.86603, 0.5 * (hz - cz) / max(np.hypot(hx - cx, hz - cz), 1e-6))
                        cd = int(round(min(LENS_MAX_CD, max(LENS_MIN_CD, LENS_CD_PER_M2 * (hy - ground) ** 2)), -2))
                        add.setdefault(q, []).append(
                            f'LIGHT_PARAM spot_params_sp_pm {hx:.4f} {hy - 0.1:.4f} {hz:.4f} 1.0000 0.9300 0.8200 1 {cd}cd '
                            f'{d[0]:.5f} {d[1]:.5f} {d[2]:.5f} {LENS_WIDTH:.4f}')
                        add[q].append(f'LIGHT_PARAM spot_params_bb_pm {hx:.4f} {hy - 0.1:.4f} {hz:.4f} 1.0000 0.9300 0.8200 '
                                      f'{LENS_BB_CD}cd {d[0]:.5f} {d[1]:.5f} {d[2]:.5f} {LENS_BB_WIDTH:.4f}')
                        lit.append((hx, hy, hz))
                    continue
            if not near.any(): continue
            ring = [(dx, dz, cells[k]) for dx in range(-5, 6) for dz in range(-5, 6) if max(abs(dx), abs(dz)) >= 2
                    and (k := (int(np.floor(cx / 2)) + dx, int(np.floor(cz / 2)) + dz)) in cells]
            if not ring: continue
            hs = np.array([r[2] for r in ring])
            if top - np.median(hs) < MAST_ABOVE_M: continue
            head_y = float(hc[near][:, 1].min())
            if any(np.hypot(a - cx, c - cz) < MAST_LIT_M and abs(b - head_y) < MAST_LIT_M for a, b, c in lit): continue
            w = np.clip(hs.max() - hs, 0, None)
            vx, vz = float(sum(r[0] * wi for r, wi in zip(ring, w))), float(sum(r[1] * wi for r, wi in zip(ring, w)))
            vl = np.hypot(vx, vz)
            d = (0.5 * vx / vl, -0.86603, 0.5 * vz / vl) if np.ptp(hs) > 2.0 and vl > 1e-6 else (0.0, -1.0, 0.0)
            cd = int(round(min(LENS_MAX_CD, max(LENS_MIN_CD, LENS_CD_PER_M2 * (head_y - ground) ** 2)), -2))
            add.setdefault(q, []).append(
                f'LIGHT_PARAM spot_params_sp_pm {cx:.4f} {head_y - 0.1:.4f} {cz:.4f} 1.0000 0.9300 0.8200 1 {cd}cd '
                f'{d[0]:.5f} {d[1]:.5f} {d[2]:.5f} {LENS_WIDTH:.4f}')
            add[q].append(f'LIGHT_PARAM spot_params_bb_pm {cx:.4f} {head_y - 0.1:.4f} {cz:.4f} 1.0000 0.9300 0.8200 '
                          f'{LENS_BB_CD}cd {d[0]:.5f} {d[1]:.5f} {d[2]:.5f} {LENS_BB_WIDTH:.4f}')
            lit.append((cx, head_y, cz))
    for q, out in add.items():
        q.write_text(q.read_text(errors='replace').rstrip('\n') + '\n' + '\n'.join(out) + '\n'); total += len(out) // 2
    return total


def _kit_glass(q):
    """does the object draw the kit's day glass (the glass pass gave it a see-through pane)?"""
    with open(q, errors='replace') as f:
        for l in f:
            if l.startswith('TEXTURE '): return 'xpab_day_glass' in l
            if l.startswith(('VT ', 'TRIS')): break
    return False


def _mast_heads(obj_dir):
    """Apron floods under the housings of unlit lamp masts. Returns the count."""
    pieces = {}
    for q in obj_dir.glob('*.obj'):
        if '_lights' in q.name or '__t' in q.name or 'dlrank' in q.name: continue
        if GLASS_NAME_RE.search(q.name) or _kit_glass(q): continue   # a skylight's frame is no mast (KPDX concourse C: 117,000 cd on the roof)
        k = _piece(q)
        if k and not MAST_NOT_RE.search(k[0]) and not INDOORS_RE.search(k[0]): pieces.setdefault(k, []).append(q)
    return sum(finish_pool.each(_mast_piece, [([str(q) for q in files],) for _, files in sorted(pieces.items())]))


def _interior_glow(obj_dir, tex_dir, glass_files, lit_pieces=()):
    """Lit interiors (KMSO kit.interior_glow, owner 'Interiors only'): MSFS lights a terminal's inside with its glass and a few
    lamp maps, so at night an X-Plane conversion is dark behind the windows. A model's interior surfaces (floors, ceilings,
    interior walls: INTERIOR_RE on the material, and mostly under the model's own geometry) with no emissive map get their
    albedo at GLOW as TEXTURE_LIT, so at night the inside reads lit through the glass. Never exteriors, never glass."""
    pieces = {_piece(p) for p in glass_files if _piece(p)}
    n, made = 0, {}
    for key in sorted(pieces):
        for q in sorted(_piece_files(obj_dir, key)):
            if q in glass_files or not INTERIOR_RE.search(q.name[len(key[0]):]) or 'rooms_dark' in q.name:
                continue
            L = q.read_text(errors='replace').splitlines()
            if any(l.startswith('TEXTURE_LIT') for l in L):
                continue
            tex = next((l.split(None, 1)[1].strip() for l in L if l.startswith('TEXTURE ') and len(l.split()) > 1), '')
            src = tex_dir / tex.split('/')[-1]
            if not tex or not src.exists():
                continue
            top = _covers.get(key)
            if top is None:
                _model_cover(q, glass_files); top = _covers.get(key) or {}
            V, spans, I = _tris(L)
            I = I[:len(I) // 3 * 3]
            if not I or max(I) >= len(V):
                continue
            C = V[np.array(I)].reshape(-1, 3, 3).mean(1)
            under = np.mean([top.get((int(np.floor(c[0] / COVER_CELL)), int(np.floor(c[2] / COVER_CELL))), -1e9) > c[1] + 0.5
                             for c in C[:: max(1, len(C) // 2000)]])
            if under < 0.6:
                continue
            if key in lit_pieces:
                level = GLOW_FILL_CEILING if 'ceiling' in q.name.lower() else GLOW_FILL
            else:
                level = GLOW_CEILING if 'ceiling' in q.name.lower() else GLOW
            mk = (src.name, level)
            if mk not in made:
                out = tex_dir / (src.stem + f'_{int(round(level * 100))}' + GLOW_SUFFIX)
                if not out.exists() or out.stat().st_mtime < src.stat().st_mtime:
                    im = Image.open(src).convert('RGB')
                    if max(im.size) > GLOW_MAX_PX:
                        im.thumbnail((GLOW_MAX_PX, GLOW_MAX_PX))
                    a = np.asarray(im).astype(np.float32) * level
                    Image.fromarray(a.round().astype(np.uint8), 'RGB').save(out)
                made[mk] = out.name
            k = next(i for i, l in enumerate(L) if l.startswith('TEXTURE '))
            L[k + 1:k + 1] = [f'TEXTURE_LIT ../textures/{made[mk]}', f'GLOBAL_luminance {GLOW_LUMINANCE}']
            q.write_text('\n'.join(L) + '\n'); n += 1
    return n


# Apron floods aimed at the stands they serve (owner 2026-12-18, CYYC: "ramp lights on buildings should be directed onto the
# ramp, not toward the building, and illuminate the area around the parking position for each gate"). Every spot_params_sp_pm
# flood of a piece placed once is turned toward the nearest apt.dat startup location (1300) within STAND_REACH_M of it, tilted
# down to meet the ground there (STAND_TILT_DEG clamp), with enough candela for STAND_LUX at that distance.
STAND_REACH_M, STAND_MIN_M, STAND_MIN_MOUNT_M = 90.0, 8.0, 6.0
STAND_TILT_DEG = (20.0, 70.0)
STAND_LUX, STAND_MIN_CD, STAND_MAX_CD = 30.0, 20000, 150000
STAND_WIDTH = 0.35


def _stands(pack):
    apt = pack / 'Earth nav data' / 'apt.dat'
    out = []
    try:
        for l in apt.read_text(errors='replace').splitlines():
            if l.startswith('1300 '):
                w = l.split()
                out.append((float(w[1]), float(w[2])))
    except (OSError, ValueError, IndexError):
        pass
    return np.array(out) if out else None


def _piece_placements(pack):
    """{piece obj stem: [(lat, lon, heading), ...]} from msfs2xp_placements.csv's final_parts column."""
    import csv
    out = {}
    try:
        with open(pack / 'msfs2xp_placements.csv', newline='', errors='replace') as f:
            for row in csv.DictReader(f):
                try:
                    at = (float(row['lat']), float(row['lon']), float(row['heading']))
                except (KeyError, TypeError, ValueError):
                    continue
                for part in (row.get('final_parts') or '').split():
                    out.setdefault(part.split('@')[0], []).append(at)
    except OSError:
        pass
    return out


SEAT_MIN_M, SEAT_MAX_M, SEAT_FRONT_M, SEAT_MOUNT_M = 0.15, 1.2, 0.05, 6.0
TWIN_M = 4.0      # a light with no fixture of its own this near another model's real lamp is a second copy of it


def _closest_on_tris(p, T):
    """Closest point to p on each triangle of T (n,3,3), vectorised (Ericson, Real-Time Collision Detection 5.1.5)."""
    a, b, c = T[:, 0], T[:, 1], T[:, 2]
    ab, ac, ap = b - a, c - a, p - a
    d1, d2 = (ab * ap).sum(1), (ac * ap).sum(1)
    bp = p - b; d3, d4 = (ab * bp).sum(1), (ac * bp).sum(1)
    cp = p - c; d5, d6 = (ab * cp).sum(1), (ac * cp).sum(1)
    va, vb, vc = d3 * d6 - d5 * d4, d5 * d2 - d1 * d6, d1 * d4 - d3 * d2
    den = va + vb + vc
    den = np.where(np.abs(den) < 1e-12, 1e-12, den)
    v, w = vb / den, vc / den
    out = a + ab * v[:, None] + ac * w[:, None]                              # inside the face
    with np.errstate(divide='ignore', invalid='ignore'):
        m = (vc <= 0) & (d1 >= 0) & (d3 <= 0); t = d1 / (d1 - d3)           # edge ab
        out = np.where(m[:, None], a + ab * np.nan_to_num(t)[:, None], out)
        m2 = (vb <= 0) & (d2 >= 0) & (d6 <= 0); t = d2 / (d2 - d6)          # edge ac
        out = np.where(m2[:, None], a + ac * np.nan_to_num(t)[:, None], out)
        m3 = (va <= 0) & ((d4 - d3) >= 0) & ((d5 - d6) >= 0); t = (d4 - d3) / ((d4 - d3) + (d5 - d6))   # edge bc
        out = np.where(m3[:, None], b + (c - b) * np.nan_to_num(t)[:, None], out)
    out = np.where(((d1 <= 0) & (d2 <= 0))[:, None], a, out)                 # vertex regions
    out = np.where(((d3 >= 0) & (d4 <= d3))[:, None], b, out)
    out = np.where(((d6 >= 0) & (d5 <= d6))[:, None], c, out)
    return out


def _read_mesh(path):
    """(text, VT numbers (n, 8), triangles (m, 3) whose corners all exist), or None for an object without any"""
    try:
        txt = path.read_text(errors='replace'); V = obj_numbers.vt(txt); I = obj_numbers.idx(txt)
    except (OSError, ValueError):
        return None
    if not len(V) or len(I) < 3:
        return None
    I = I[:len(I) // 3 * 3].reshape(-1, 3)
    return txt, V, I[(I < len(V)).all(1)]


def _obj_tris(path):
    m = _read_mesh(path)
    return np.zeros((0, 3, 3)) if m is None else m[1][:, :3][m[2]]


def _shape(path):
    """(low corner, high corner, plan reach) of an OBJ: the corners of all its vertices (None without any), and how far its triangles
    go from its origin (-1 for a flat ground sheet or none)"""
    try:
        txt = path.read_text(errors='replace'); V = obj_numbers.vt(txt)[:, :3]
    except (OSError, ValueError):
        return None, None, -1.0
    if not len(V):
        return None, None, -1.0
    I = obj_numbers.idx(txt); reach = -1.0
    if len(I) >= 3:
        I = I[:len(I) // 3 * 3].reshape(-1, 3); t = V[I[(I < len(V)).all(1)]]
        if len(t) and np.ptp(t[..., 1]) > 0.05: reach = float(np.hypot(t[..., 0], t[..., 2]).max())
    return V.min(0), V.max(0), reach


def _other_surfaces(pack, obj_dir, shapes):
    """(to_world, nearest) over the placed models. to_world(light stem, (x, y, z)) -> [(placement number, east, north, up)];
    nearest(light stem, (x, y, z)) -> that light's position on another placed model's surface within SEAT_MAX_M (in the light's
    own frame), or None: a terminal's lamps can be one model and its canopy another (ESSA's EXT / INT pairs). Heights are above
    ground, near enough between neighbours on one apron."""
    from geo_transform import metres_per_degree
    where, tris = {}, {}
    rows = []
    try:
        with open(Path(pack) / 'msfs2xp_placements.csv', newline='', encoding='utf-8') as f:
            for n, row in enumerate(csv.DictReader(f)):
                try:
                    at = float(row['lat']), float(row['lon']), math.radians(float(row['heading']))
                except (KeyError, TypeError, ValueError):
                    continue
                for part in (row.get('final_parts') or '').split():
                    s, _, lift = part.partition('@')
                    try:
                        lift = float(lift or 0)
                    except ValueError:
                        lift = 0.0
                    if _is_lights(obj_dir, s):
                        where.setdefault(s, []).append((n, at, lift))
                    else:
                        rows.append((n, s, at, lift))
    except OSError:
        pass
    if not rows:
        return (lambda stem, pos: []), (lambda stem, pos: None)
    la0, lo0 = rows[0][2][:2]; m_lat, m_lon = metres_per_degree(la0)

    def local(at):
        return (at[1] - lo0) * m_lon, (at[0] - la0) * m_lat

    def piece(s):
        if s not in tris:
            t = _obj_tris(obj_dir / f'{s}.obj'); tris[s] = t, t.min(1) - SEAT_MAX_M, t.max(1) + SEAT_MAX_M
        return tris[s]
    reach = np.array([shapes[r[1]][2] for r in rows])               # flat ground sheets (-1) are no fixture
    at_xy = np.array([local(r[2]) for r in rows])

    def to_world(stem, pos):
        out = []; x, y, z = (float(v) for v in pos)
        for n, at, lift in where.get(stem, []):
            c, si = math.cos(at[2]), math.sin(at[2]); e, nn = local(at)
            out.append((n, e + x * c - z * si, nn - x * si - z * c, y + lift))
        return out

    def nearest(stem, pos):
        if stem not in where:
            return None
        n, e, nn, up = to_world(stem, pos)[0]; best = None
        d = np.hypot(at_xy[:, 0] - e, at_xy[:, 1] - nn)
        for i in np.nonzero((d < 600.0) & (reach >= 0) & (d <= reach + SEAT_MAX_M))[0]:
            rn, s, rat, rl = rows[i]
            if rn == n:
                continue
            t, t_lo, t_hi = piece(s)
            c2, s2 = math.cos(rat[2]), math.sin(rat[2]); de, dn = e - at_xy[i, 0], nn - at_xy[i, 1]
            q = np.array([de * c2 - dn * s2, up - rl, -de * s2 - dn * c2])
            k = t[((q >= t_lo) & (q <= t_hi)).all(1)]
            if not len(k):
                continue
            C = _closest_on_tris(q, k); dist = np.linalg.norm(C - q, axis=1); j = int(dist.argmin())
            if dist[j] <= SEAT_MAX_M and (best is None or dist[j] < best[0]):
                v = C[j] - q                                  # the step onto the surface: that model's frame -> world -> the light's
                ve, vn = v[0] * c2 - v[2] * s2, -v[0] * s2 - v[2] * c2
                c, si = math.cos(where[stem][0][1][2]), math.sin(where[stem][0][1][2])
                best = (dist[j], np.array([float(a) for a in pos]) + [ve * c - vn * si, v[1], -ve * si - vn * c])
        return None if best is None else best[1]
    return to_world, nearest


LENS_FACING, LENS_LIT, LENS_REACH_M, LENS_MAX_M, LENS_AHEAD_M = 0.7, 0.2, 1.5, 2.5, 0.03
FIXTURE_MAX_M, HOUSING_REACH_M = 1.6, 0.6     # an unlit lamp housing's size, and how near its light must be


# Lamps in a dimmed night texture (owner 2026-12-20, KMSP and KDFW: ramp masts "have no light or a single light even for masts with
# multiple lenses"). Windows and lamps of a package share a night texture, so it was dimmed as a whole and its lenses no longer
# counted as lit. A material the author drives LAMP_FACTOR times or more ('_ef100p00_...' in its texture's name), or an object
# that is nothing but lamp-sized pieces (KDFW's 140 lenses on Terminal D's 28 masts), is lamps: it counts at full brightness.
# Moving objects (KDFW's trains) are left alone: a light added to one would hang where it started.
LAMP_FACTOR, LAMP_PIECES = 60, .9
_FACTOR_RE = re.compile(r'_ef(\d+)p\d+_(\d+)p\d+_(\d+)p\d+' + re.escape(SOFT_SUFFIX) + '$')


def _lamps_dimmed(txt, name, T=None):
    """whether a dimmed night texture is an object's lamps (its OBJ text, the texture's name, its triangles)"""
    if not name.endswith(SOFT_SUFFIX) or 'ANIM_begin' in txt:
        return False
    if (m := _FACTOR_RE.search(name)):
        return max(int(x) for x in m.groups()) >= LAMP_FACTOR
    if T is None or not len(T) or INTERIOR_RE.search(name):
        return False
    A = np.linalg.norm(np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]), axis=1) / 2
    if A[np.linalg.norm(np.ptp(T, axis=1), axis=1) <= MAST_LENS_M[1]].sum() < LAMP_PIECES * A.sum():
        return False                                      # quick: single triangles larger than a lamp already say no
    group = _touching(T); small = 0.0
    for g in np.unique(group):
        m = group == g
        if np.linalg.norm(T[m].max((0, 1)) - T[m].min((0, 1))) <= MAST_LENS_M[1]:
            small += A[m].sum()
    return small >= LAMP_PIECES * A.sum()


def _read_tris(path):
    mesh = _read_mesh(path)
    return mesh[1][:, :3][mesh[2]] if mesh is not None and len(mesh[2]) else np.zeros((0, 3, 3))


def _obj_lens_data(path):
    """(T, lit): an OBJ's triangles as _obj_tris gives them, and each one's mean brightness (0..1) in its night texture, or None
    when it has none."""
    mesh = _read_mesh(path)
    if mesh is None or not len(mesh[2]):
        return np.zeros((0, 3, 3)), None
    txt, V, I = mesh; T = V[:, :3][I]; m = re.search(r'^TEXTURE_LIT\s+(\S+)', txt, re.M)
    if not m:
        return T, None
    try:
        from PIL import Image
        im = np.asarray(Image.open(path.parent / m.group(1)).convert('L'), dtype=np.float32) / 255
        UV = V[:, 6:8][I]
    except Exception:
        return T, None
    if _lamps_dimmed(txt, m.group(1).split('/')[-1], T):
        im = np.minimum(im / SOFT, 1)
    H, W = im.shape; n = 5; tot = np.zeros(len(UV)); k = 0
    for a in range(n):
        for b in range(n - a):
            w = np.array([a + 1 / 3, b + 1 / 3, n - a - b - 2 / 3]) / n
            q = (UV * w[None, :, None]).sum(1)
            tot += im[((1 - q[:, 1]) % 1 * H).astype(int) % H, (q[:, 0] % 1 * W).astype(int) % W]; k += 1
    return T, tot / k


def _touching(T):
    """Label of the connected piece each triangle belongs to (corners within 1 cm are one)."""
    _, inv = np.unique(np.round(T.reshape(-1, 3), 2), axis=0, return_inverse=True); inv = inv.reshape(-1, 3)
    p = list(range(int(inv.max()) + 1))

    def root(a):
        while p[a] != a:
            p[a] = p[p[a]]; a = p[a]
        return a
    for a, b, c in inv.tolist():
        p[root(a)] = root(b); p[root(b)] = root(c)
    return np.array([root(a) for a in inv[:, 0].tolist()])


def _lens_centre(q, d, T, lit, taken=()):
    """Where a lamp's glow belongs: LENS_AHEAD_M in front of the middle of its lens, or None when no lens can be told. The lens is
    the nearest connected patch of faces that face along the beam and shine in the night texture; where none shines, the
    beam-facing side of a small fixture. Laminar's own floods hang their glows the same way, centred 2-30 cm ahead of the lens
    and none behind it: the lens is opaque, so a glow inside the housing would be hidden, while the lens face itself already
    shines (owner 2026-12-18, ESSA: glows up to 0.4 m off the lens centre, at the housing's edge). taken: lens places other
    glows of the model already have, so four glows find four lenses."""
    d = d / (np.linalg.norm(d) + 1e-12)
    k = (T.min(1) <= q + LENS_REACH_M).all(1) & (T.max(1) >= q - LENS_REACH_M).all(1)
    T = T[k]
    if not len(T):
        return None
    N = -np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]); A = np.linalg.norm(N, axis=1); N = N / np.maximum(A, 1e-12)[:, None]
    facing = (N @ d > LENS_FACING) & (A > 1e-6)

    def nearest(lens, group, reach):
        best = None
        for g in np.unique(group[lens]):
            m = lens & (group == g); P = T[m]
            if np.linalg.norm(P.max((0, 1)) - P.min((0, 1))) > LENS_MAX_M:
                continue
            flat = m & (N @ N[np.where(m)[0][A[m].argmax()]] > 0.97)               # its main face, without a turned lip
            m = flat; P = T[m]
            a = A[m]; c = (P.mean(1) * a[:, None]).sum(0) / a.sum()
            r = np.linalg.norm(_closest_on_tris(q, P) - q, axis=1).min()
            if any(np.linalg.norm(c - u) < 0.3 for u in taken):
                continue
            if r <= reach and np.linalg.norm(c - q) <= SEAT_MAX_M and (best is None or r < best[0]):
                best = (r, m, c)
        return best
    best = None
    if lit is not None:
        lens = facing & (lit[k] >= LENS_LIT); group = np.full(len(T), -1)
        if lens.any():
            group[lens] = _touching(T[lens]); best = nearest(lens, group, SEAT_MAX_M)
    if best is None:                                      # no shining lens: a fixture of its own size, not a canopy or a roof edge
        group = _touching(T)
        for g in np.unique(group):
            m = group == g
            if np.linalg.norm(T[m].max((0, 1)) - T[m].min((0, 1))) > FIXTURE_MAX_M:
                group[m] = -1
        best = nearest(facing & (group >= 0), group, HOUSING_REACH_M)
    if best is None:
        return None
    _, m, c = best
    n = (N[m] * A[m][:, None]).sum(0); n /= np.linalg.norm(n) + 1e-12
    rim = min(0.3, max(0.0, float(((T[m].reshape(-1, 3) - c) @ n).max())))     # clear of a recessed lens's own rim
    return c + (rim + LENS_AHEAD_M) * n


MAST_LENS_NITS = 1000          # GLOBAL_luminance of every stock flood_*.obj
MAST_LENS_MIN_Y, MAST_LENS_NY, MAST_LENS_M = 6.0, (-0.97, -0.15), (0.3, 2.0)
# a lens's least lit area: 0.08 m2 on a building, 0.03 on a mast. KPDX's concourse masts stand on the roof with four 0.3 x 0.15 m
# heads (0.044 m2), so three of each four stayed dark (owner 2026-12-21). A small lens on a building counts where it stands free
# like a mast head: open sky over it and SMALL_LENS_ABOVE_M over the surfaces around (garage ceilings, jetways, billboards
# and tower cabs don't).
MAST_LENS_LEAST_M2, BUILDING_LENS_M2, SMALL_LENS_ABOVE_M = 0.03, 0.08, 3.0
MAST_MODEL_M, MAST_DOWN_WIDTH = 9.0, 0.17     # a model this slim is a mast; a straight-down lamp's glow shows out to 80 deg
MAST_LENS_AT, STRAY_M = 0.2, 1.5        # a glow this near a lens is its own; one off every lens but this near one is a stray
LIGHTS_ON = 'sim/graphics/scenery/percent_lights_on'


def _lens_scan(path, whole):
    """(glows [(line, place, colour words)], whether the file could be read, lenses): what _light_lenses needs of one object"""
    glows = []
    try:
        for i, l in enumerate(path.read_text(errors='replace').split('\n')):
            if l.startswith('LIGHT_PARAM spot_params_bb_pm'):
                w = l.split(); glows.append((i, [float(x) for x in w[2:5]], w[5:9]))
    except (OSError, ValueError):
        return glows, False, None
    if INDOORS_RE.search(Path(path).stem):                # a lamp in a room is no mast's: it keeps its own brightness, no glow
        return glows, True, ([], None, None, None)
    found = _tilted_lenses(path, whole)
    if found[0]:
        found = ([l for l, inside in zip(found[0], _indoors(path, [l[1] for l in found[0]])) if not inside],) + tuple(found[1:])
    return glows, True, found if found[0] else ([], None, None, None)


def _light_lenses(pack, obj_dir, shapes=None):
    """Every tilted, lit lamp lens on a mast shines like X-Plane's own floods and has its own glow (owner 2026-12-18, LSGG: two
    orbs between a mast's four lamps, and lenses like dim painted panels: they "should be basically invisible at night because
    they would appear so bright"). The lens triangles draw at MAST_LENS_NITS: for the whole OBJ when nothing else in it is lit
    (GLOBAL_luminance, keeps instancing), else as a batch of their own between ATTR_light_level and its reset, since the same
    atlas holds signs and windows. A lens with no glow of any placed model at it gets one, coloured as the nearest; a glow that
    is on no lens but within STRAY_M of one goes, in every placement of its model (LSGG's satellites: the glows of one model
    hang beside the lamps of another). Returns (lenses brightened, glows added, strays dropped)."""
    from geo_transform import metres_per_degree
    rows, glows = [], []
    try:
        with open(Path(pack) / 'msfs2xp_placements.csv', newline='', encoding='utf-8') as f:
            for row in csv.DictReader(f):
                try:
                    la, lo, h = float(row['lat']), float(row['lon']), math.radians(float(row['heading']))
                    parts = [(a.partition('@')[0], float(a.partition('@')[2] or 0)) for a in (row.get('final_parts') or '').split()]
                except (KeyError, TypeError, ValueError):
                    continue
                rows.append((la, lo, h, parts))
    except OSError:
        return 0, 0, 0
    if not rows:
        return 0, 0, 0
    la0, lo0 = rows[0][:2]; per_lat, per_lon = metres_per_degree(la0)

    def world(r, P, lift):
        P = np.asarray(P, float).reshape(-1, 3); c, s = math.cos(r[2]), math.sin(r[2])
        return np.c_[(r[1] - lo0) * per_lon + P[:, 0] * c - P[:, 2] * s,
                     (la0 - r[0]) * per_lat + P[:, 0] * s + P[:, 2] * c, P[:, 1] + lift]
    sizes = {}; shapes = shapes or _placed_shapes(pack, obj_dir)
    for r in rows:
        whole = None                                      # the model's size, over all its parts
        for stem, _ in r[3]:
            if stem not in sizes:
                if whole is None:
                    B = [b for b in (shapes[q] for q, _ in r[3]) if b[0] is not None]
                    whole = np.max([b[1] for b in B], 0) - np.min([b[0] for b in B], 0) if B else np.zeros(3)
                sizes[stem] = whole
    scans = dict(zip(sizes, finish_pool.each(_lens_scan, [(obj_dir / f'{s}.obj', w) for s, w in sizes.items()])))
    own = {s: x[0] for s, x in scans.items()}; found = {s: x[2] for s, x in scans.items() if x[1]}
    at, of, lens_at = [], [], []                          # every glow and every lens on the airport
    for r in rows:
        for stem, lift in r[3]:
            if own[stem]:
                at.append(world(r, [g[1] for g in own[stem]], lift)); of += [(stem, n) for n in range(len(own[stem]))]
            if stem in found and found[stem][0]:
                P = world(r, [c for _, c, _ in found[stem][0]], lift); lens_at.append(P[P[:, 2] > MAST_LENS_MIN_Y])
    at = np.vstack(at) if at else np.zeros((0, 3)); lens_at = np.vstack(lens_at) if lens_at else np.zeros((0, 3))
    if not len(lens_at):
        return 0, 0, 0
    gap = np.array([np.linalg.norm(lens_at - g, axis=1).min() for g in at]) if len(at) else np.zeros(0)
    stray = {o: True for o in of}
    for o, d in zip(of, gap):
        stray[o] = stray[o] and MAST_LENS_AT < d <= STRAY_M
    keep = np.array([not stray[o] for o in of], bool)
    seen, bright, added = set(), 0, 0
    for r in rows:
        for stem, lift in r[3]:
            if stem in seen or stem not in found or not found[stem][0]:
                continue
            seen.add(stem); path = obj_dir / f'{stem}.obj'; lens, T, lit, A = found[stem]; used, add = [], []
            for m, c, n in lens:
                if c[1] + lift <= MAST_LENS_MIN_Y:
                    continue
                used.append(m); d = np.linalg.norm(at - world(r, c, lift), axis=1)
                if (d[keep] <= MAST_LENS_AT).any():
                    continue
                like = ['1.0000', '0.9300', '0.8200', f'{LENS_BB_CD}cd']
                if len(d) and d.min() <= 2 * TWIN_M:
                    o = of[int(d.argmin())]; like = own[o[0]][o[1]][2]
                c = c + LENS_AHEAD_M * n
                add.append('LIGHT_PARAM spot_params_bb_pm ' + ' '.join(f'{x:.5f}' for x in c) + ' ' + ' '.join(like) + ' '
                           + ' '.join(f'{x:.5f}' for x in n) + f' {MAST_DOWN_WIDTH if n[1] < MAST_LENS_NY[0] else LENS_BB_WIDTH:.4f}')
            if not used:
                continue
            L = path.read_text(errors='replace').split('\n'); pick = np.zeros(len(T), bool); pick[np.concatenate(used)] = True
            for n, (i, _, _) in enumerate(own[stem]):     # strays of this very file go before its lines move
                if stray[(stem, n)]:
                    L[i] = None
            L = [l for l in L if l is not None]
            other = (lit * A)[~pick & (lit > 0.05)].sum()
            M = _brighten(L, pick, other <= 0.1 * (lit * A)[pick].sum())
            bright += len(used) if M else 0; added += len(add)
            path.write_text('\n'.join(M or L).rstrip('\n') + '\n' + ''.join(l + '\n' for l in add))
    dropped = sum(stray.values())
    for stem in {o[0] for o, x in stray.items() if x} - seen:
        path = obj_dir / f'{stem}.obj'; L = path.read_text(errors='replace').split('\n')
        gone = {own[stem][n][0] for (q, n), x in stray.items() if x and q == stem}
        path.write_text('\n'.join(l for i, l in enumerate(L) if i not in gone))
    return bright, added, dropped


def _tilted_lenses(path, whole=None):
    """([(triangles, centre, normal)], T, lit, A): an OBJ's tilted, lit, lamp-sized faces. A model that is nothing but a mast
    (tall and slim) has smaller lamps and ones that face straight down too (KPDX); in a building those are ceiling lights."""
    T, lit = _obj_lens_data(path)
    if lit is None:
        return [], T, lit, None
    N = -np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]); A = np.linalg.norm(N, axis=1) / 2; N /= np.maximum(2 * A, 1e-12)[:, None]
    ext = whole if whole is not None else np.ptp(T.reshape(-1, 3), axis=0) if len(T) else np.zeros(3)
    mast = ext[1] >= MAST_LENS_MIN_Y and max(ext[0], ext[2]) <= min(MAST_MODEL_M, ext[1])
    low, least, size_min = (-1.01, MAST_LENS_LEAST_M2, 0.15) if mast else (MAST_LENS_NY[0], MAST_LENS_LEAST_M2, MAST_LENS_M[0])
    small = []
    k = np.where((lit >= LENS_LIT) & (N[:, 1] < MAST_LENS_NY[1]) & (N[:, 1] > low) & (A > 1e-5))[0]
    out = []
    if len(k):
        group = _touching(T[k])
        for g in np.unique(group):
            m = k[group == g]; size = np.linalg.norm(T[m].max((0, 1)) - T[m].min((0, 1)))
            if size_min <= size <= MAST_LENS_M[1] and A[m].sum() >= least:
                n = N[m[A[m].argmax()]]; f = m[N[m] @ n > 0.97]
                out.append((m, (T[f].mean(1) * A[f][:, None]).sum(0) / A[f].sum(), n))
                if not mast and A[m].sum() < BUILDING_LENS_M2: small.append(len(out) - 1)
    if small:
        piece = _piece(Path(path)); W = _piece_tris(Path(path).parent, piece) if piece else T
        free = under_roof.standing([out[i][1] for i in small], W if len(W) else T)
        drop = {i for i, (sky, up) in zip(small, free) if not sky or up is None or up < SMALL_LENS_ABOVE_M}
        out = [x for i, x in enumerate(out) if i not in drop]
    return out, T, lit, A


def _brighten(L, pick, whole):
    """The OBJ's lines with the picked triangles at MAST_LENS_NITS at night, or None when its layout isn't a plain one."""
    if any(l.startswith(('GLOBAL_luminance', 'ATTR_light_level', 'ANIM_begin')) for l in L):
        return None
    k = next((i for i, l in enumerate(L) if l.startswith('TEXTURE_LIT')), None); dimmed = k is not None and L[k].rstrip().endswith(SOFT_SUFFIX)
    nits = round(MAST_LENS_NITS / SOFT) if dimmed else MAST_LENS_NITS       # in a dimmed texture a lamp makes up for it
    if whole:
        if dimmed:                                        # nothing but lamps: the package's own texture, as bright as it is
            return L[:k] + [L[k].rstrip()[:-len(SOFT_SUFFIX)] + '.png', f'GLOBAL_luminance {MAST_LENS_NITS}'] + L[k + 1:]
        return L[:k + 1] + [f'GLOBAL_luminance {MAST_LENS_NITS}'] + L[k + 1:]
    I = [int(x) for l in L if l.startswith(('IDX ', 'IDX10 ')) for x in l.split()[1:]]
    if len(I) != 3 * len(pick):
        return None
    out, idx, tail = [], [], []
    for l in L:
        if l.startswith(('IDX ', 'IDX10 ')):
            continue
        w = l.split()
        if l.startswith('TRIS ') and len(w) == 3:
            a, n = int(w[1]) // 3, int(w[2]) // 3
            lens = [i for i in range(a, a + n) if pick[i]]; rest = [i for i in range(a, a + n) if not pick[i]]
            if not lens:
                tail.append((l, rest, [])); out.append(None); continue
            tail.append((l, rest, lens)); out.append(None); continue
        out.append(l)
    res, t = [], iter(tail)
    for l in out:
        if l is not None:
            res.append(l); continue
        _, rest, lens = next(t)
        if rest:
            res.append(f'TRIS {len(idx)} {3 * len(rest)}'); idx += [x for i in rest for x in I[3 * i:3 * i + 3]]
        if lens:
            res += [f'ATTR_light_level 0 1 {LIGHTS_ON} {nits}', f'TRIS {len(idx)} {3 * len(lens)}', 'ATTR_light_level_reset']
            idx += [x for i in lens for x in I[3 * i:3 * i + 3]]
    last = max(i for i, l in enumerate(res) if l.startswith('VT ')) + 1
    rows = ['IDX10 ' + ' '.join(map(str, idx[i:i + 10])) for i in range(0, len(idx) - len(idx) % 10, 10)]
    rows += [f'IDX {i}' for i in idx[len(idx) - len(idx) % 10:]]
    k = next(i for i, l in enumerate(res) if l.startswith('POINT_COUNTS')); w = res[k].split(); w[4] = str(len(idx)); res[k] = ' '.join(w)
    return res[:last] + rows + res[last:]


def _is_lights(obj_dir, stem):
    """Is this OBJ a model's lights-only file ('<model>_lights')? A mesh part can carry the same ending from its material's
    name: KPDX's ramp masts, tower and garages have an 'iby_lights' part, so the name alone took a whole mast for a bare lamp.
    building_split puts its '_L02' after the scale: KSLC's 277 warm lamps 26 to 30 m over the gates, on no mast, went unseen here and
    kept their glow (owner 2026-12-21)."""
    if not re.search(r'_lights(_L(\d+|rest)|_s\d+){0,2}(_tfit(link)?_[0-9a-f]+)?$', stem):
        return False
    p = Path(obj_dir) / f'{stem}.obj'
    try:
        return not _has_mesh(str(p), p.stat().st_mtime_ns)
    except OSError:
        return True


@functools.lru_cache(maxsize=None)
def _has_mesh(path, _mtime):
    with open(path, errors='replace') as f:
        return any(l.startswith('TRIS') for l in f)


def _near_lamps(path, lift, mesh):
    """What _seat_lights_in_fixtures needs of the model a light belongs to: (whether it has any triangles, those within reach of one of
    the lamps, their brightness at night or None)"""
    try:
        Q = [[float(x) for x in l.split()[2:5]] for l in path.read_text(errors='replace').split('\n') if _seated(l)]
    except (OSError, ValueError):
        Q = None
    T, lits, some = [], [], False
    for q, ml in mesh:
        t, shine = _obj_lens_data(q)
        if not len(t):
            continue
        some = True; t = t + np.array([0.0, ml - lift, 0.0])
        if Q is not None:
            lo, hi = t.min(1) - LENS_REACH_M - 0.1, t.max(1) + LENS_REACH_M + 0.1; k = np.zeros(len(t), bool)
            for at in {tuple(x) for x in Q}:
                k |= ((at >= lo) & (at <= hi)).all(1)
            t = t[k]; shine = None if shine is None else shine[k]
        T.append(t); lits.append((len(t), shine))
    shine = None                                          # any part's night texture marks the lenses; a part without one is dark
    if any(x is not None for _, x in lits):
        shine = np.concatenate([x if x is not None else np.zeros(n) for n, x in lits])
    return some, np.vstack(T) if T else None, shine


def _all_round(w):
    """Do the words of a spot_params_sp_pm line shine every way (no aim: mesh_convert's hall lights)? Such a light hangs in a
    room's air: it belongs on no fixture and is aimed at no stand."""
    return len(w) >= 13 and all(float(x) == 0 for x in w[10:13])


def _seated(l):
    return l.startswith('LIGHT_PARAM spot_params_sp_pm') and len(l.split()) >= 14 and not _all_round(l.split()) or \
        l.startswith('LIGHT_PARAM spot_params_bb_pm') and len(l.split()) >= 12


def _placed_shapes(pack, obj_dir):
    """{stem: _shape} of every object the scenery places"""
    stems = {}
    try:
        with open(Path(pack) / 'msfs2xp_placements.csv', newline='', encoding='utf-8') as f:
            for row in csv.DictReader(f):
                stems.update((part.partition('@')[0], 0) for part in (row.get('final_parts') or '').split())
    except OSError:
        pass
    return dict(zip(stems, finish_pool.each(_shape, [(obj_dir / f'{s}.obj',) for s in stems])))


def _seat_lights_in_fixtures(pack, obj_dir, shapes=None):
    """Move each mounted flood (SEAT_MOUNT_M+ up) of a placed model onto its own fixture's surface when it hangs
    SEAT_MIN_M..SEAT_MAX_M off it. MSFS draws a node with a non-uniform scale differently from what the converter can
    reproduce (Orbx ESSA's apron masts, scale 0.41/0.73/0.41: no single scale rule seats all their lamps), so the lamp
    heads come out up to ~0.7 m from the lights the package placed at their lenses, and the glows hung beside the masts
    (owner 2026-12-18). The surface the light is nearest is its fixture; the glow and spill sit SEAT_FRONT_M in front
    of it. Each glow (bb) is seated by itself, since a merged flood leaves glows without a spill of their own (LSGG's apron
    masts: 4 lamps, 1 flood). A glow further than SEAT_MAX_M from every surface, of its own model and of the other placed
    models, marks no fixture: it is a fill light MSFS never draws (LSGG's GVA Center, 2.2 m off the facade), so the glow
    goes and the spill stays (owner 2026-12-18). When another model's real lamp is within TWIN_M it is a second copy of that lamp
    and goes altogether: ESSA's terminals repeat the three lights of every mast beside them, ~1 m off, and X-Plane showed three
    orbs in the air next to each correct mast (owner's screenshot 2026-12-18). Returns (seated, hidden)."""
    groups = {}
    try:
        with open(Path(pack) / 'msfs2xp_placements.csv', newline='', encoding='utf-8') as f:
            for row in csv.DictReader(f):
                parts = []
                for part in (row.get('final_parts') or '').split():
                    stem, _, lift = part.partition('@')
                    try:
                        parts.append((stem, float(lift or 0)))
                    except ValueError:
                        parts.append((stem, 0.0))
                lights = [(s, l) for s, l in parts if _is_lights(obj_dir, s)]
                mesh = [(s, l) for s, l in parts if not _is_lights(obj_dir, s)]
                for s, l in lights:
                    if s not in groups:
                        groups[s] = (l, mesh)
    except OSError:
        return 0, 0
    seated = hidden = 0
    to_world, nearest = _other_surfaces(pack, obj_dir, shapes or _placed_shapes(pack, obj_dir))
    orphans, housed = {}, []
    lit_up = [s for s in sorted(groups) if any(map(_seated, _lamp_lines([obj_dir / f'{s}.obj']).get(obj_dir / f'{s}.obj', ())))]
    near_by = dict(zip(lit_up, finish_pool.each(_near_lamps, [
        (obj_dir / f'{s}.obj', groups[s][0], [(obj_dir / f'{q}.obj', ml) for q, ml in groups[s][1]]) for s in lit_up])))
    for stem, (lift, mesh) in sorted(groups.items()):
        p = obj_dir / f'{stem}.obj'
        try:
            L = p.read_text(errors='replace').split('\n')
        except OSError:
            continue
        lamps = []                                        # (line, words, index of the beam in them, is a glow)
        for i, l in enumerate(L):
            w = l.split()
            if l.startswith('LIGHT_PARAM spot_params_sp_pm') and len(w) >= 14 and not _all_round(w):
                lamps.append((i, w, 10, False))
            elif l.startswith('LIGHT_PARAM spot_params_bb_pm') and len(w) >= 12:
                lamps.append((i, w, 9, True))
        if not lamps:
            continue
        some, T, shine = near_by[stem]
        if not some:                                      # lights placed by themselves: the rest of a split building (ESSA's
            for i, w, di, glow in lamps:                  # hangar area), an overlay on another model's terminal (CYYC)
                try:
                    if float(w[3]) >= BARE_LAMP_MIN_M:
                        orphans.setdefault(stem, []).append((i, w, di, glow))
                except ValueError:
                    pass
            continue
        lo, hi = T.min(1) - SEAT_MAX_M, T.max(1) + SEAT_MAX_M
        changed, done, used = False, {}, []
        glow_at = {tuple(w[2:5]) for _, w, _, g in lamps if g}
        for i, w, di, glow in lamps:
            at = tuple(w[2:5])
            if at not in done:
                try:
                    q = np.array([float(x) for x in at]); d = np.array([float(x) for x in w[di:di + 3]])
                except ValueError:
                    continue
                near = T[((q >= lo) & (q <= hi)).all(1)]
                dist = np.zeros(0)
                if len(near):
                    C = _closest_on_tris(q, near); dist = np.linalg.norm(C - q, axis=1)
                k = int(dist.argmin()) if len(dist) else -1
                if k < 0 or dist[k] > SEAT_MAX_M:
                    done[at] = None                       # no fixture here
                elif (new := _lens_centre(q, d, T, shine, used if at in glow_at else ())) is not None:
                    if at in glow_at:                     # one glow per lens; a merged flood's spill takes no lens from a glow
                        used.append(new)
                    done[at] = tuple(f'{x:.5f}' for x in new)
                elif dist[k] <= SEAT_MIN_M:
                    done[at] = at
                else:
                    new = C[k] + SEAT_FRONT_M * d / (np.linalg.norm(d) + 1e-12)
                    done[at] = tuple(f'{x:.5f}' for x in new)
            to = done[at]
            if to is None:
                orphans.setdefault(stem, []).append((i, w, di, glow))
                continue
            if glow:
                housed.extend(to_world(stem, to))
            if to != at and (glow or float(at[1]) >= SEAT_MOUNT_M):
                w[2:5] = to; L[i] = ' '.join(w); seated += 1; changed = True
        if changed:
            p.write_text('\n'.join(L))
    H = np.array(housed) if housed else np.zeros((0, 4))
    for stem, lamps in orphans.items():
        p = obj_dir / f'{stem}.obj'; L = p.read_text(errors='replace').split('\n'); gone = set()
        for i, w, di, glow in lamps:
            at = to_world(stem, w[2:5])
            if at and len(H) and all(((np.linalg.norm(H[:, 1:] - a[1:], axis=1) < TWIN_M) & (H[:, 0] != a[0])).any() for a in at):
                gone.add(i); hidden += glow; continue      # a second copy of a real lamp, spill and all
            if not glow:
                continue
            on = nearest(stem, w[2:5]) if at else None
            if on is None:
                gone.add(i); hidden += 1
            elif len(at) == 1:                              # placed more than once: one seat can't suit every copy
                d = np.array([float(x) for x in w[di:di + 3]]); on = on + SEAT_FRONT_M * d / (np.linalg.norm(d) + 1e-12)
                w[2:5] = [f'{x:.5f}' for x in on]; L[i] = ' '.join(w); seated += 1
        p.write_text('\n'.join(l for i, l in enumerate(L) if i not in gone))
    return seated, hidden


BARE_LAMP_MIN_M = 3.0


def _hide_bare_lamps(pack, obj_dir):
    """A model that is one lamp and nothing else (no mesh, or only an untextured helper square flat on the ground that the
    merge leaves out: LSGG's 145 jsd_lsgg_light_yellow/white; no mesh of its own: Orbx ESSA's JSD_ESSA_lightwhite, 364 placed with the
    lamp 31.7 m up over car parks and roads, mast-less) is an invisible area light in MSFS. Its glow drew an orb hanging in
    the sky (owner 2026-12-18). Light from the pack's real fixtures is enough and truer, so it is dropped, spill and all
    (owner 2026-12-18; 434 of ESSA's 737 have a modelled light within 100 m). A lighting overlay of many lamps on another
    model's building (CYYC's TerminalNewLighting, 90 lamps) keeps its glows: those sit on a fixture."""
    known = {}

    def helper(stem):
        if stem not in known:
            try:
                t = (obj_dir / f'{stem}.obj').read_text(errors='replace')
            except OSError:
                t = ''
            known[stem] = ('ATTR_draped' in t and t.count('\nVT ') <= 4
                           and re.search(r'^TEXTURE\s+\S*_flat\.png\s*$', t, re.M) is not None)
        return known[stem]

    stems = set()
    try:
        with open(Path(pack) / 'msfs2xp_placements.csv', newline='', encoding='utf-8') as f:
            for row in csv.DictReader(f):
                parts = [x.split('@')[0] for x in (row.get('final_parts') or '').split()]
                if parts and all(_is_lights(obj_dir, x) or helper(x) for x in parts):
                    stems.update(x for x in parts if _is_lights(obj_dir, x))
    except OSError:
        return 0
    hidden = 0
    for stem in sorted(stems):
        p = obj_dir / f'{stem}.obj'
        try:
            L = p.read_text(errors='replace').split('\n')
        except OSError:
            continue
        sp = [l for l in L if l.startswith('LIGHT_PARAM spot_params_sp_pm')]
        bb = [i for i, l in enumerate(L) if l.startswith('LIGHT_PARAM spot_params_bb_pm')]
        if len(sp) != 1 or len(bb) != 1 or any(l.startswith('LIGHT_') and 'spot_params' not in l for l in L):
            continue
        try:
            if float(L[bb[0]].split()[3]) < BARE_LAMP_MIN_M:
                continue
        except (ValueError, IndexError):
            continue
        L = [l for l in L if not l.startswith('LIGHT_PARAM spot_params_')]
        p.write_text('\n'.join(L))
        hidden += 1
    return hidden


FLOAT_MIN_Y, FLOAT_CLEAR_M, FLOAT_MODEL_M = 12.0, 3.0, 20.0


# Light on the stands (owner 2026-12-22: "ramp lights should have relatively standard light requirements"). ICAO Annex 14 recommends
# an average of 20 lux on an aircraft stand. X-Plane's lamps are in candela and WIDTH is the cosine of the half angle, so it can be summed.
GATE_LUX, GATE_AIM_LUX, GATE_BRIGHT_LUX = 20.0, 25.0, 50.0
GATE_REACH_M, GATE_CD, GATE_SCALE = 200.0, 5000, (0.2, 8.0)
GATE_PEAK_LUX, GATE_KEEP = 300.0, 0.002        # straight below one lamp (X-Plane's own flood masts: 70 to 117); pull to the package's own level
SPAN_M = {'A': 15, 'B': 24, 'C': 36, 'D': 52, 'E': 65, 'F': 80}


def _stand_points(pack, la0, lo0, m_lat, m_lon):
    """(n, 49, 2) metres east and north over the aircraft on each parking stand of apt.dat (its own type is no guide: KMRY calls its airline gates general aviation)"""
    try: L = (Path(pack) / 'Earth nav data' / 'apt.dat').read_text(errors='replace').splitlines()
    except OSError: return np.zeros((0, 49, 2))
    out = []
    for i, l in enumerate(L):
        if not l.startswith('1300 '): continue
        w = l.split(); k = L[i + 1].split() if i + 1 < len(L) and L[i + 1].startswith('1301') else []
        r = SPAN_M.get(k[1] if len(k) > 1 else 'C', 36) / 2; h = math.radians(float(w[3])); u = np.linspace(-r, r, 7)
        a, b = (x.ravel() for x in np.meshgrid(u, u - .7 * r))
        out.append(np.column_stack(((float(w[2]) - lo0) * m_lon + a * math.cos(h) + b * math.sin(h),
                                    (float(w[1]) - la0) * m_lat - a * math.sin(h) + b * math.cos(h))))
    return np.array(out) if out else np.zeros((0, 49, 2))


def _lux(P, L):
    """light on the ground at points P (n, 2) from lamps L (m, 8: east, north, up, cd, beam east, north, up, cos half angle), (n, m)"""
    v = np.concatenate([P[:, None] - L[None, :, :2], np.broadcast_to(-L[None, :, 2:3], (len(P), len(L), 1))], 2)
    r = np.maximum(np.linalg.norm(v, axis=2), .5); c = np.einsum('nmk,mk->nm', v, L[:, 4:7]) / r
    return L[:, 3] / r ** 2 * np.clip(L[:, 2] / r, 0, 1) * np.clip((c - L[:, 7]) / np.maximum(1 - L[:, 7], 1e-3), 0, 1)


def _light_stands(pack, obj_dir):
    """Set the candela of the package's own mounted lamps so that every stand they reach gets GATE_LUX or more on
    average and none over GATE_BRIGHT_LUX. A lamp placed many times has one brightness: it settles between its stands. Lamps
    inside a building count but stay as they are. Returns (stands, dim before, dim after, of these without a lamp in reach, lamps set)."""
    from geo_transform import metres_per_degree
    rows, own = [], {}
    try:
        with open(Path(pack) / 'msfs2xp_placements.csv', newline='', encoding='utf-8') as f:
            for row in csv.DictReader(f):
                try:
                    la, lo, h = float(row['lat']), float(row['lon']), math.radians(float(row['heading']))
                    parts = [(a.partition('@')[0], float(a.partition('@')[2] or 0)) for a in (row.get('final_parts') or '').split()]
                except (KeyError, TypeError, ValueError):
                    continue
                mesh = [p for p in parts if not _is_lights(obj_dir, p[0])]
                for q, lift in parts:
                    rows.append((q, la, lo, h, lift)); own.setdefault(q, (lift, mesh))
    except OSError:
        return 0, 0, 0, 0, 0
    if not rows: return 0, 0, 0, 0, 0
    la0, lo0 = rows[0][1:3]; m_lat, m_lon = metres_per_degree(la0); S = _stand_points(pack, la0, lo0, m_lat, m_lon)
    if not len(S): return 0, 0, 0, 0, 0
    lines = _lamp_lines([obj_dir / f'{q}.obj' for q in own]); L, key = [], []
    for q, la, lo, h, lift in rows:
        c, si = math.cos(h), math.sin(h)
        for l in lines.get(obj_dir / f'{q}.obj', ()):
            w = l.split()
            if w[:2] != ['LIGHT_PARAM', 'spot_params_sp_pm'] or len(w) < 14: continue
            try: x, y, z, cd, dx, dy, dz, wd = (float(v.rstrip('cd')) for v in w[2:5] + w[9:14])
            except ValueError: continue
            n = math.sqrt(dx * dx + dy * dy + dz * dz)
            if n < 1e-6 or y + lift < .5: continue
            L.append(((lo - lo0) * m_lon + x * c - z * si, (la - la0) * m_lat - x * si - z * c, y + lift, cd,
                      (dx * c - dz * si) / n, (-dx * si - dz * c) / n, dy / n, wd)); key.append((q, l))
    if not L: return len(S), len(S), len(S), len(S), 0
    L = np.array(L); ids = {k: i for i, k in enumerate(dict.fromkeys(key))}; of = np.array([ids[k] for k in key]); names = list(ids)
    E = np.zeros((len(S), len(ids)))
    for i, P in enumerate(S):
        near = np.nonzero(np.hypot(L[:, 0] - P[24, 0], L[:, 1] - P[24, 1]) < GATE_REACH_M)[0]
        if len(near): np.add.at(E[i], of[near], _lux(P, L[near]).mean(0))
    cd = np.array([float(l.split()[9].rstrip('cd')) for _, l in names]); up = np.array([float(l.split()[3]) + own[q][0] for q, l in names])
    free = (up >= STAND_MIN_MOUNT_M) & (E.max(0) >= .5)
    for q in {names[j][0] for j in np.nonzero(free)[0]}:
        js = [j for j in np.nonzero(free)[0] if names[j][0] == q]; lift, mesh = own[q]
        T = [t + np.array([0, ml - lift, 0]) for m, ml in mesh if len(t := _obj_tris(obj_dir / f'{m}.obj'))]
        if T:
            for j, (_, roofed) in zip(js, under_roof.look([names[j][1].split()[2:5] for j in js], np.concatenate(T))):
                if roofed: free[j] = False
    # no lamp brighter than GATE_PEAK_LUX straight below it: a low lamp is not turned up to reach a far stand
    hi = np.minimum(GATE_SCALE[1], np.maximum(GATE_CD, GATE_PEAK_LUX * up ** 2) / cd); lo = np.minimum(hi, np.maximum(GATE_SCALE[0], np.minimum(1, GATE_CD / cd)))
    s = np.where(free, np.clip(1, lo, hi), 1.0); before = E.sum(1); reach = (E * np.where(free, hi, 1)).sum(1) >= GATE_LUX
    js = np.nonzero(free & ((E * reach[:, None]).max(0) >= .5))[0]; e = (E * s).sum(1)
    for _ in range(150):                                                  # least squares, a lamp at a time, within its limits
        for j in js:
            dim, glare = e < GATE_AIM_LUX, e > GATE_BRIGHT_LUX
            g = np.where(dim, E[:, j] / GATE_AIM_LUX, np.where(glare, E[:, j] / GATE_BRIGHT_LUX, 0)) * (reach | glare)
            r = np.where(dim, 1 - e / GATE_AIM_LUX, np.where(glare, 1 - e / GATE_BRIGHT_LUX, 0))
            t = min(hi[j], max(lo[j], s[j] + ((g * r).sum() - GATE_KEEP * (s[j] - 1)) / ((g * g).sum() + GATE_KEEP)))
            e = e + E[:, j] * (t - s[j]); s[j] = t
    after = (E * s).sum(1); new = {}
    for j in np.nonzero(np.abs(s - 1) > .05)[0]:
        w = names[j][1].split(); w[9] = f'{int(round(cd[j] * s[j], -2))}cd'; new.setdefault(names[j][0], {})[names[j][1]] = ' '.join(w)
    for q, m in new.items():
        p = obj_dir / f'{q}.obj'; p.write_text('\n'.join(m.get(l, l) for l in p.read_text(errors='replace').split('\n')))
    return len(S), int((before < GATE_LUX).sum()), int((after < GATE_LUX - .5).sum()), int((~reach).sum()), sum(map(len, new.values()))


def light_stands(pack, log=print):
    """after stand_points: a stand's point must be the aircraft's nose, X-Plane's, by then"""
    r = _light_stands(Path(pack), Path(pack) / 'objects')
    if r[0]:
        log(f'Ramp lights: {r[1]} of {r[0]} stand(s) had under {GATE_LUX:g} lux on average, now {r[2]}, of which '
            f'{r[3]} have no fixture of the package strong or near enough; {r[4]} lamp(s) set.', 'info')


def _drop_floating_lamps(pack, obj_dir, shapes):
    """A building's lamp hanging FLOAT_MIN_Y up in the open sky with no surface of any placed model within FLOAT_CLEAR_M is an
    invisible area light of MSFS (KSLC's terminals: 277 warm ones 26 to 30 m over the gates, on no mast). Light comes from real fixtures
    only (owner 2026-12-18, _hide_bare_lamps), so it goes with its spill. A model that reaches no further than FLOAT_MODEL_M is a
    mast or a prop: the flood its author hangs out in front of it is that fixture's own light and stays. Lamps under a roof
    stay too. Returns how many went."""
    from geo_transform import metres_per_degree
    rows, own, places = [], {}, {}
    try:
        with open(Path(pack) / 'msfs2xp_placements.csv', newline='', encoding='utf-8') as f:
            for row in csv.DictReader(f):
                try:
                    la, lo, h = float(row['lat']), float(row['lon']), math.radians(float(row['heading']))
                    parts = [(a.partition('@')[0], float(a.partition('@')[2] or 0)) for a in (row.get('final_parts') or '').split()]
                except (KeyError, TypeError, ValueError):
                    continue
                lights = [p for p in parts if _is_lights(obj_dir, p[0])]; mesh = [p for p in parts if p not in lights]
                reach = max((shapes[q][2] for q, _ in mesh), default=-1.0)
                for q, lift in lights:
                    places[q] = places.get(q, 0) + 1; own[q] = (la, lo, h, lift, reach)
                rows += [(la, lo, h, lift, q) for q, lift in mesh if shapes[q][2] >= 0]
    except OSError:
        return 0
    if not rows: return 0
    la0, lo0 = rows[0][:2]; m_lat, m_lon = metres_per_degree(la0); cand = []
    lamps = _lamp_lines([obj_dir / f'{q}.obj' for q in own])
    for q, (la, lo, h, lift, reach) in own.items():
        if places[q] != 1 or 0 <= reach <= FLOAT_MODEL_M: continue
        c, si = math.cos(h), math.sin(h)
        for at in {tuple(l.split()[2:5]) for l in lamps.get(obj_dir / f'{q}.obj', ()) if l.startswith('LIGHT_PARAM spot_params_')}:
            try: x, y, z = (float(v) for v in at)
            except ValueError: continue
            if y + lift >= FLOAT_MIN_Y:
                cand.append((q, at, (lo - lo0) * m_lon + x * c - z * si, (la - la0) * m_lat - x * si - z * c, y + lift))
    if not cand: return 0
    W = np.array([x[2:] for x in cand]); free = np.ones(len(W), bool); known = {}
    for la, lo, h, lift, q in rows:
        e, n = (lo - lo0) * m_lon, (la - la0) * m_lat
        k = np.nonzero(free & (np.hypot(W[:, 0] - e, W[:, 1] - n) <= shapes[q][2] + FLOAT_CLEAR_M)
                       & (W[:, 2] - FLOAT_CLEAR_M <= shapes[q][1][1] + lift))[0]
        if not len(k): continue
        if q not in known:
            t = _obj_tris(obj_dir / f'{q}.obj'); known[q] = t[t[..., 1].max(1) > FLOAT_MIN_Y - FLOAT_CLEAR_M - lift] if len(t) else t
        t = known[q]
        if not len(t): continue
        lo_t, hi_t = t.min(1), t.max(1); c, si = math.cos(h), math.sin(h)
        for i in k:
            de, dn = W[i, 0] - e, W[i, 1] - n; p = np.array([de * c - dn * si, W[i, 2] - lift, -de * si - dn * c]); r = FLOAT_CLEAR_M
            m = (lo_t[:, 0] <= p[0] + r) & (hi_t[:, 0] >= p[0] - r) & (lo_t[:, 2] <= p[2] + r) & (hi_t[:, 2] >= p[2] - r) & (hi_t[:, 1] >= p[1] - r)
            if not m.any(): continue
            u = t[m]
            if np.linalg.norm(_closest_on_tris(p, u) - p, axis=1).min() <= r or not under_roof.standing([p], u)[0][0]: free[i] = False
    gone = {}
    for (q, at, *_), x in zip(cand, free):
        if x: gone.setdefault(q, set()).add(at)
    for q, ats in gone.items():
        p = obj_dir / f'{q}.obj'
        p.write_text('\n'.join(l for l in p.read_text(errors='replace').split('\n')
                               if not (l.startswith('LIGHT_PARAM spot_params_') and tuple(l.split()[2:5]) in ats)))
    return sum(map(len, gone.values()))


def _aim_at_stands(pack, obj_dir):
    stands = _stands(pack)
    if stands is None:
        return 0
    places = _piece_placements(pack)
    lo_t, hi_t = (np.radians(a) for a in STAND_TILT_DEG)
    aimed = 0; files = sorted(obj_dir.glob('*.obj')); lamps = _lamp_lines(files)
    for p in files:
        if not any(l.startswith('LIGHT_PARAM spot_params_sp_pm') for l in lamps.get(p, ())):
            continue
        at = places.get(p.stem)
        if not at or len({(round(a, 6), round(b, 6), round(h, 1)) for a, b, h in at}) != 1:
            continue                              # not placed, or placed more than once: one aim can't suit every copy
        lat0, lon0, hdg = at[0]
        try:
            L = p.read_text(errors='replace').split('\n')
        except OSError:
            continue
        if not any(l.startswith('LIGHT_PARAM spot_params_sp_pm') for l in L):
            continue
        h = np.radians(hdg); ch, sh = np.cos(h), np.sin(h)
        mlat = 111320.0; mlon = 111320.0 * np.cos(np.radians(lat0))
        S = np.column_stack(((stands[:, 1] - lon0) * mlon, (stands[:, 0] - lat0) * mlat))   # stands, metres east/north
        changed = False; turned = {}
        for i, l in enumerate(L):
            if not l.startswith('LIGHT_PARAM spot_params_sp_pm'):
                continue
            w = l.split()
            try:
                x, y, z = float(w[2]), float(w[3]), float(w[4])
            except (ValueError, IndexError):
                continue
            if y < STAND_MIN_MOUNT_M or len(w) < 14 or _all_round(w):
                continue
            try:                                      # a smaller fixture than a mast (convert flood_ref): keeps its own aim
                if float(w[9].rstrip('cd')) < 0.9 * min(LENS_MAX_CD, max(LENS_MIN_CD, LENS_CD_PER_M2 * y * y)):
                    continue
            except ValueError:
                continue
            e, n = x * ch + (-z) * sh, -x * sh + (-z) * ch
            d = np.hypot(S[:, 0] - e, S[:, 1] - n); k = int(np.argmin(d))
            if d[k] > STAND_REACH_M:
                continue
            de, dn = S[k, 0] - e, S[k, 1] - n; dist = max(float(d[k]), STAND_MIN_M)
            hl = np.hypot(de, dn)
            if hl < 1e-6:
                continue
            tilt = float(np.clip(np.arctan2(y, dist), lo_t, hi_t))
            # world (east, north) back into the object's frame, then the down tilt
            lx = de * ch - dn * sh; lnz = de * sh + dn * ch          # local east, local north
            ux, uz = lx / hl, -lnz / hl
            dx, dy, dz = ux * np.cos(tilt), -np.sin(tilt), uz * np.cos(tilt)
            cd = int(round(min(max(STAND_LUX * (y * y + dist * dist), STAND_MIN_CD), STAND_MAX_CD), -2))
            w[9] = f'{cd}cd'; w[10], w[11], w[12] = f'{dx:.5f}', f'{dy:.5f}', f'{dz:.5f}'; w[13] = f'{STAND_WIDTH:.4f}'
            L[i] = ' '.join(w); changed = True; aimed += 1
            turned[(w[2], w[3], w[4])] = (w[10], w[11], w[12])
        for i, l in enumerate(L):                 # each lamp's glow faces the way its flood now points
            if l.startswith('LIGHT_PARAM spot_params_bb_pm'):
                w = l.split()
                k = turned.get(tuple(w[2:5]))
                if k and len(w) >= 13 and w[9:12] != ['0', '0', '0']:
                    w[9], w[10], w[11] = k; L[i] = ' '.join(w)
        if changed:
            p.write_text('\n'.join(L))
    return aimed


# Lights the passes above add where the pack already has its own (owner 2026-12-18, Orbx ESSA: "tons of extra floating light
# orbs ... an extra light source just offset maybe 1m", and night frame rates fell). Orbx keeps a lamp's macro lights in a
# separate <model>_lights OBJ (or another model placed on top, e.g. JSD_ESSA_lightwhite), so the lens and mast passes, which
# only look inside one piece's geometry files, put a second flood and glow 0.15-1.4 m from each of the pack's own (ESSA: 390
# of 461 added). An added light is dropped where, in at least half of its OBJ's placements, a light the pack itself placed
# lies within OWN_LIGHT_M of it in the world.
# 1.5 m since owner 2026-12-21 (KPDX concourse C): at 3 m the one light a package hangs on a mast's bar took the lights of the
# heads beside it; ESSA's doubles were all within 1.4 m.
OWN_LIGHT_M = 1.5


def _light_lines(obj_dir):
    """{obj path: set of its LIGHT_PARAM lines}, the lights before the passes above add any."""
    _lamps.clear()
    return {q: {l.strip() for l in L} for q, L in _lamp_lines(sorted(obj_dir.glob('*.obj'))).items()}


_lamps = {}


def _read_lamps(path):
    try:
        st = path.stat()
        return (st.st_mtime_ns, st.st_size), [l for l in path.read_text(errors='replace').split('\n') if l.startswith('LIGHT_PARAM')]
    except OSError:
        return None, None


def _lamp_lines(paths):
    """{path: its LIGHT_PARAM lines}; only files written since the last time are read again"""
    def now(p):
        try:
            st = p.stat(); return st.st_mtime_ns, st.st_size
        except OSError:
            return None
    old = [p for p in paths if p not in _lamps or _lamps[p][0] != now(p)]
    _lamps.update(zip(old, finish_pool.each(_read_lamps, [(p,) for p in old], least=200)))
    return {p: _lamps[p][1] for p in paths if _lamps[p][1] is not None}


def _xyz(line):
    w = line.split()
    try:
        return w[1], (float(w[2]), float(w[3]), float(w[4]))
    except (IndexError, ValueError):
        return w[1] if len(w) > 1 else '', None


def _drop_doubled_lights(pack, obj_dir, before):
    """Remove lights the passes above added within OWN_LIGHT_M of the pack's own placed lights. Returns the count."""
    import csv
    rows = []                                                         # (part stem, lat, lon, heading, lift)
    try:
        with open(pack / 'msfs2xp_placements.csv', newline='', errors='replace') as f:
            for row in csv.DictReader(f):
                try:
                    lat, lon, hdg = float(row['lat']), float(row['lon']), float(row['heading'])
                except (KeyError, TypeError, ValueError):
                    continue
                for part in (row.get('final_parts') or '').split():
                    stem, _, lift = part.partition('@')
                    try:
                        lift = float(lift or 0)
                    except ValueError:
                        lift = 0.0
                    rows.append((stem, lat, lon, hdg, lift))
    except OSError:
        return 0
    if not rows:
        return 0
    lat0, lon0 = rows[0][1], rows[0][2]
    mlat, mlon = 111320.0, 111320.0 * np.cos(np.radians(lat0))
    places = {}
    for stem, lat, lon, hdg, lift in rows:
        places.setdefault(stem, []).append(((lon - lon0) * mlon, (lat - lat0) * mlat, np.radians(hdg), lift))

    def world(x, y, z, at):
        e0, n0, h, lift = at
        return e0 + x * np.cos(h) - z * np.sin(h), n0 - x * np.sin(h) - z * np.cos(h), y + lift

    grid = {}
    for q, lines in before.items():
        for at in places.get(q.stem, ()):
            for l in lines:
                kind, p = _xyz(l)
                if p is None or kind == 'spot_params_bb_pm':
                    continue
                e, n, y = world(*p, at)
                grid.setdefault((int(e // OWN_LIGHT_M), int(n // OWN_LIGHT_M)), []).append((e, n, y))

    def owned(e, n, y):
        ci, cj = int(e // OWN_LIGHT_M), int(n // OWN_LIGHT_M)
        return any((a - e) ** 2 + (b - n) ** 2 + (c - y) ** 2 < OWN_LIGHT_M ** 2
                   for di in (-1, 0, 1) for dj in (-1, 0, 1) for a, b, c in grid.get((ci + di, cj + dj), ()))

    dropped = 0; files = sorted(obj_dir.glob('*.obj')); lamps = _lamp_lines(files)
    for q in files:
        at = places.get(q.stem)
        if not at or all(l.strip() in before.get(q, ()) for l in lamps.get(q, ())):
            continue
        L = q.read_text(errors='replace').split('\n')
        old = before.get(q, set())
        new = [i for i, l in enumerate(L) if l.startswith('LIGHT_PARAM') and l.strip() not in old]
        if not new:
            continue
        gone = set()
        for i in new:
            kind, p = _xyz(L[i])
            if p is None or kind == 'spot_params_bb_pm':
                continue
            if 2 * sum(owned(*world(*p, a)) for a in at) >= len(at):
                gone.add(p); dropped += 1
        if gone:
            L = [l for i, l in enumerate(L) if not (i in new and _xyz(l)[1] in gone)]
            q.write_text('\n'.join(L))
    return dropped


# Pack floods packed close together (owner 2026-12-18, ESSA night frame rate): Orbx lights canopies, soffits and pier
# undersides with rows of downlights 2-4 m apart, each a stock-style apron flood (spot_params_sp_pm) whose spill is drawn
# over tens of metres of screen; ESSA placed ~2900 of them, 1100 with another within 3 m. Floods of one OBJ within
# FLOOD_MERGE_M of each other (plan), FLOOD_MERGE_DY_M in height and aimed alike become one spill carrying their summed
# candela (the same light on the ground), at the member nearest the group's middle; every lamp keeps its glow (bb_pm).
FLOOD_MERGE_M, FLOOD_MERGE_DY_M, FLOOD_MERGE_COS, FLOOD_MERGE_MAX_CD = 4.0, 2.0, 0.8, 150000


def _merge_floods(obj_dir):
    """Merge each OBJ's close spot_params_sp_pm floods into one. Returns the number of spills removed."""
    removed = 0; files = sorted(obj_dir.glob('*.obj')); lamps = _lamp_lines(files)
    for q in files:
        if sum(l.startswith('LIGHT_PARAM spot_params_sp_pm') for l in lamps.get(q, ())) < 2:
            continue
        L = q.read_text(errors='replace').split('\n')
        F = []                                                        # (line index, pos, cd, dir)
        for i, l in enumerate(L):
            if not l.startswith('LIGHT_PARAM spot_params_sp_pm'):
                continue
            w = l.split()
            try:
                F.append((i, np.array([float(w[2]), float(w[3]), float(w[4])]), float(w[9].rstrip('cd')),
                          np.array([float(w[10]), float(w[11]), float(w[12])]), [float(x) for x in w[5:8]]))
            except (IndexError, ValueError):
                continue
        if len(F) < 2:
            continue
        P = np.array([f[1] for f in F]); D = np.array([f[3] for f in F]); C = np.array([f[4] for f in F])
        D /= np.linalg.norm(D, axis=1, keepdims=True) + 1e-12
        left = np.ones(len(F), bool); drop = set()
        for k in np.argsort([-f[2] for f in F], kind='stable'):
            if not left[k]:
                continue
            g = np.nonzero(left & (np.hypot(P[:, 0] - P[k, 0], P[:, 2] - P[k, 2]) < FLOOD_MERGE_M)
                           & (np.abs(P[:, 1] - P[k, 1]) < FLOOD_MERGE_DY_M) & (D @ D[k] > FLOOD_MERGE_COS)
                           & (np.abs(C - C[k]).max(1) < 0.35))[0]     # a mast's red beacon took its white floods in (LIRF)
            left[g] = False
            if len(g) < 2:
                continue
            j = g[int(np.argmin(np.linalg.norm(P[g] - P[g].mean(0), axis=1)))]
            cd = int(round(min(FLOOD_MERGE_MAX_CD, sum(F[m][2] for m in g)), -2))
            w = L[F[j][0]].split(); w[9] = f'{cd}cd'; L[F[j][0]] = ' '.join(w)
            drop |= {F[m][0] for m in g if m != j}
        if drop:
            q.write_text('\n'.join(l for i, l in enumerate(L) if i not in drop)); removed += len(drop)
    return removed


@contextlib.contextmanager
def _far_models_aside(obj_dir):
    """The far-away versions of models (distance_models) carry no lights: out of the folder while lights are worked out, or
    their lamps would get a second set."""
    away = obj_dir / '_far'; away.mkdir(exist_ok=True)
    for p in obj_dir.glob(f'*{FAR_TAG}*.obj'):
        p.rename(away / p.name)
    try:
        yield
    finally:
        for p in away.iterdir():
            p.rename(obj_dir / p.name)
        away.rmdir()


def _first_look(p):
    """(a solid pane object?, the names of its night textures, (look, painted room) of a see-through glass object not done yet)"""
    _looks.clear()
    L = p.read_text(errors='replace').splitlines()
    solid = bool(GLASS_NAME_RE.search(p.name)) and not any(l.strip() == 'ATTR_blend' for l in L); found = None
    if not any(l.startswith(MARK) for l in L[:6]) and _is_glass(p, L):
        parallax = any(l.startswith('TEXTURE ') and PARALLAX_TAG in l for l in L)
        look = DAY_RGBA if parallax else _look_of(p, L)
        if look is None and any(l.startswith('TEXTURE ') and ROOMED_TAG in l for l in L): look = DAY_RGBA
        if look is None: solid += 1
        else: found = look, parallax
    return int(solid), [l.split(None, 1)[1].split('/')[-1] for l in L if l.startswith('TEXTURE_LIT ')], found


def _set_back(ps):
    """The solid panes of one building piece (dark glass drawn as a solid sheet) moved off the bars in their plane, as see-through ones"""
    files = {p: p.read_text(errors='replace').splitlines() for p in ps}; was = dict(files); n = _separate_from_opaque(files, ps[0].parent)
    for p in ps:
        if files[p] is not was[p]: p.write_text('\n'.join(files[p]) + '\n')
    return n


def _mark(p):
    L = p.read_text(errors='replace').splitlines()
    if not any(l.startswith(MARK) for l in L[:6]):
        L.insert(3, f'{MARK}: XPAirportBuilder glass/night rules'); p.write_text('\n'.join(L) + '\n')


def _glaze(todo):
    """The glass objects [(path, texture, painted room)] of one building piece: panes two of them both draw kept once, those in an
    opaque surface's plane moved off it, then the day and night glass. Returns (dropped, moved, objects, night panes, the piece's roofs)."""
    files = {p: p.read_text(errors='replace').splitlines() for p, _, _ in todo}; glass = set(files); inner = 0
    dropped = _drop_glass_overlaps(files, None, {p: _tex_alpha(t) for p, t, _ in todo}); moved = _separate_from_opaque(files, todo[0][0].parent)
    if dropped or moved:                                  # the measuring below reads them from the folder
        for p, L in files.items():
            p.write_text('\n'.join(L) + '\n')
    for p, tex, parallax in todo:
        filled, coloured = _painted(p, tex); L, _ = _glass_obj(files[p], tex, TINT_NML if coloured else GLASS_NML)
        L, k = _inner_panes(L, _model_centre(p), _model_cover(p, glass), None if filled else _model_furnished(p, glass), _building_kind(p.name), shell=parallax)
        inner += k; L.insert(3, f'{MARK}: XPAirportBuilder glass/night rules'); p.write_text('\n'.join(L) + '\n')
    key = _piece(todo[0][0])
    return dropped, moved, len(todo), inner, {key: _covers[key]} if key in _covers else {}


def _soften(f):
    """(the name of a dimmed copy of a night texture, whether that one is dark but for small spots); re-running never dims twice"""
    soft = f.with_name(f.stem + SOFT_SUFFIX)
    if not soft.exists() or soft.stat().st_mtime < f.stat().st_mtime:
        a = np.asarray(Image.open(f).convert('RGBA')).astype(np.float32)
        a[..., :3] *= SOFT
        Image.fromarray(a.round().astype(np.uint8), 'RGBA').save(soft)
    return soft.name, _sparse(soft)


def _ids(q):
    """a number for every distinct corner of triangles q (n, 3, 3), as (n, 3)"""
    return np.unique(q.reshape(-1, 3), axis=0, return_inverse=True)[1].reshape(-1, 3)


DAY_GLASS = GLASS_TEX[:-4]


def _one_side_each(p):
    """A pane modelled twice, back to back, in an object drawn from both sides: both copies lie at the same depth, so the first in the file
    covers the other, and in half of KSLC's panes that is a different copy for each of the two triangles. One half was then lit
    with a normal facing away: a dark triangle across the window (owner 2026-12-21). X-Plane lights a face from its own normal
    only, so where a mesh has such twins every triangle gets one copy per side, each drawn from its own. -> panes put right"""
    s = p.read_text(errors='replace')
    if 'ATTR_no_cull' not in s or 'ATTR_draped' in s: return 0
    L = s.splitlines(); vt = [k for k, l in enumerate(L) if l.startswith('VT ')]
    V, _, I = _tris(L)
    if not len(V) or not I: return 0
    A = np.array([[float(x) for x in L[k].split()[1:9]] for k in vt]); I = np.array(I)
    NI, new_tris, extra, n, no_cull = [], {}, [], 0, False
    glass = 'ATTR_blend' in s
    for k, l in enumerate(L):
        w = l.split()
        if w[:1] == ['ATTR_no_cull']: no_cull = True
        elif w[:1] == ['ATTR_cull']: no_cull = False
        if w[:1] != ['TRIS']: continue
        st, cnt = int(w[1]), int(w[2]); T = I[st:st + cnt - cnt % 3].reshape(-1, 3); at = len(NI)
        keep = T
        if no_cull and len(T):
            q = np.round(V[T] * 100).astype(np.int64)                                # to the centimetre
            order = np.lexsort((q[..., 2], q[..., 1], q[..., 0]), axis=1)
            _, key = np.unique(np.take_along_axis(q, order[..., None], 1).reshape(len(T), 9), axis=0, return_inverse=True)
            key = key.ravel(); N = A[T, 3:6].sum(1); face = np.cross(V[T[:, 1]] - V[T[:, 0]], V[T[:, 2]] - V[T[:, 0]])
            first = np.full(key.max() + 1, -1); first[key[::-1]] = np.arange(len(T))[::-1]
            back = np.einsum('ij,ij->i', face, face[first[key]]) < 0                 # wound the other way than the first of its place
            twin = np.zeros(len(first), bool); twin[key[back & (np.einsum('ij,ij->i', N, N[first[key]]) < 0)]] = True
            if not twin.any() and glass:
                # one copy was kept of each such pane (_inner_panes, _drop_glass_overlaps), and not always the same one for the
                # two halves: KSLC's windows still had the triangle (owner 2026-12-22)
                e = np.sort(np.stack([_ids(q)[:, [0, 1]], _ids(q)[:, [1, 2]], _ids(q)[:, [2, 0]]], 1), 2).reshape(-1, 2)
                size = np.linalg.norm(face, axis=1); unit = face / np.maximum(size, 1e-9)[:, None]
                o = np.lexsort(e.T); at_t = o // 3; same = (e[o][1:] == e[o][:-1]).all(1)
                pair = np.stack([at_t[1:], at_t[:-1]], 1)[same]
                turned = (np.einsum('ij,ij->i', unit[pair[:, 0]], unit[pair[:, 1]]) < -.999) & (size[pair].min(1) > 1e-3)
                if turned.any(): twin[key[pair[turned, 0]]] = True
            if DAY_GLASS in s:
                # a pane modelled once shows its one normal from both sides: the middle of KSLC's concourse front faces inward and
                # was lit as if seen from behind, beside two halves that were right (owner 2026-12-22). MSFS turns the normal.
                twin[:] = True
            if twin.any():
                n += int(twin.sum())
                b1 = np.full(len(first), -1); b1[key[back][::-1]] = np.flatnonzero(back)[::-1]
                lone = first[b1 < 0]                                                 # one copy only: its back is made here
                made = len(A) + len(extra) + np.arange(len(lone) * 3).reshape(-1, 3)
                x = A[T[lone][:, ::-1]].reshape(-1, 8).copy(); x[:, 3:6] *= -1; extra += x.tolist()
                keep = np.vstack([T[np.sort(np.concatenate([first, b1[b1 >= 0]]))], made])
        NI += keep.ravel().tolist()
        new_tris[k] = f'TRIS {at} {keep.size}' if keep is T else f'ATTR_cull\nTRIS {at} {keep.size}\nATTR_no_cull'
    if not n: return 0
    out, idx_done = [], False
    for k, l in enumerate(L):
        if l.startswith('IDX'):
            if not idx_done:
                m = len(NI) - len(NI) % 10; idx_done = True
                out += ['IDX10 ' + ' '.join(map(str, NI[j:j + 10])) for j in range(0, m, 10)] + [f'IDX {i}' for i in NI[m:]]
            continue
        if l.startswith('POINT_COUNTS'):
            w = l.split(); w[1], w[4] = str(len(vt) + len(extra)), str(len(NI)); l = ' '.join(w)
        out.append(new_tris.get(k, l))
        if k == vt[-1]: out += [('VT' + ' %.5f' * 8) % tuple(x) for x in extra]
    p.write_text('\n'.join(out) + '\n')
    return n


def apply(pack, log=lambda m, lvl='info': print(m)):
    with finish_pool.open_pool():
        return _apply(pack, log)


# Light shafts modelled as a mesh (owner 2026-12-22, LPPT: "looks like a light cast texture in the air, which we don't want"): MK-STUDIOS hangs
# seven cones from each apron mast down to the ground, a picture at most 5 % opaque that glows at night. MSFS adds that glow to the
# scene; X-Plane draws the cones as surfaces. The mast's own lamps give the light. Small discs of the kind are lamp halos and stay.
SHAFT_ALPHA, SHAFT_MIN_H, SHAFT_MIN_W = 32, 6.0, 6.0


def _alpha_top(f):
    try:
        with Image.open(f) as im: return im.convert('RGBA').getchannel('A').getextrema()[1]
    except Exception: return 255                                # a picture this reader has not: taken for a solid one


def _is_shaft(p):
    """the texture of an object that is see-through, glows at night and is as big as a light shaft, else None"""
    tex = lit = None; blend = False; xyz = []
    for l in p.read_text(errors='replace').splitlines():
        if l.startswith('VT '):
            if not (tex and lit): return None
            xyz.append(l.split()[1:4])
        elif l.startswith('TEXTURE '): tex = l[8:].strip()
        elif l.startswith('TEXTURE_LIT '): lit = True
        elif l.startswith('ATTR_blend'): blend = True
        elif l.startswith('ATTR_draped'): return None
    if not blend or not xyz: return None
    w, h, d = np.ptp(np.array(xyz, float), axis=0)
    return tex.split('/')[-1] if h >= SHAFT_MIN_H and max(w, d) >= SHAFT_MIN_W else None


def _drop_light_shafts(obj_dir, tex_dir):
    """Objects that are nothing but light shafts draw nothing any more. Returns the count."""
    files = sorted(obj_dir.glob('*.obj')); of = {}
    for p, t in zip(files, finish_pool.each(_is_shaft, [(p,) for p in files])):
        if t: of.setdefault(t, []).append(p)
    n = 0
    for t, ps in of.items():
        if _alpha_top(tex_dir / t) > SHAFT_ALPHA: continue
        for p in ps:
            L = p.read_text(errors='replace').splitlines()
            p.write_text('\n'.join('POINT_COUNTS 0 0 0 0' if l.startswith('POINT_COUNTS') else l for l in L
                                   if not l.startswith(('VT ', 'IDX', 'TRIS', 'TEXTURE'))) + '\n'); n += 1
    return n


def _apply(pack, log):
    pack = Path(pack); obj_dir, tex_dir = pack / 'objects', pack / 'textures'
    _write_glass_textures(tex_dir); _covers.clear(); _furnished.clear(); _centres.clear(); _looks.clear()
    shafts = _drop_light_shafts(obj_dir, tex_dir)
    if shafts: log(f'XP rules: {shafts} object(s) that paint light shafts in the air dropped.', 'info')
    glass = inner = solid = 0; lit_used = {}; looks = {}; pieces = {}; sheets = {}
    files = sorted(obj_dir.glob('*.obj'))
    for p, (is_solid, lits, look) in zip(files, finish_pool.each(_first_look, [(p,) for p in files])):
        solid += is_solid
        if is_solid and _piece(p) and GLASS_NAME_RE.search(p.name) and not look: sheets.setdefault(_piece(p), []).append(p)
        for l in lits: lit_used.setdefault(l, []).append((p, 0))
        if look:
            looks[p] = look; pieces.setdefault(_piece(p) or p, []).append(p)
    glass_files = set(looks)
    jobs = [([(p, _look_texture(tex_dir, looks[p][0]), looks[p][1]) for p in ps],) for ps in pieces.values()]
    overlaps = separated = 0
    for key, (o, m, n, k, top) in zip(pieces, finish_pool.each(_glaze, jobs, least=4)):
        overlaps += o; separated += m; glass += n; inner += k; _covers.update(top)
    separated += sum(finish_pool.each(_set_back, [(ps,) for ps in sheets.values()], least=4))
    finish_pool.each(_mark, [(p,) for p in files if p not in glass_files])
    bridges = [p for p in files if BRIDGE_RE.search(p.name)]; thin = _thin_bridges(bridges)
    decks = sum(finish_pool.each(_hard_decks, [(p, thin.get(p, DECK_Y)) for p in bridges]))
    giants = _drop_giant_sheets_all(files)
    kept = dimmed = dropped = 0
    indoors = {n: [r for r in refs if INDOORS_RE.search(r[0].stem)] for n, refs in lit_used.items()}
    indoors = {n: r for n, r in indoors.items() if r and n.lower().endswith('.png') and (tex_dir / n).exists()
               and not n.endswith((SOFT_SUFFIX, GLOW_SUFFIX)) and not n.startswith('xpab_')}
    few = dict(zip(indoors, finish_pool.each(_lit_share, [(tex_dir / n,) for n in indoors], least=4)))
    maps = [f for f in (tex_dir / n for n in {**lit_used, GLASS_LIT: 0}) if f.suffix.lower() == '.png' and f.exists()]
    sparse = {f.name for f, x in zip(maps, finish_pool.each(_sparse, [(f,) for f in maps])) if x}
    soften, relit = {}, []                      # {texture: None}, [(objects, its name, a dimmed copy instead or none)]
    for p in sorted(obj_dir.glob('*parallax_interior_rooms*.obj')):             # mesh_convert/rooms.py: lit by its own picture
        L = p.read_text(errors='replace').splitlines()
        k = next((i for i, l in enumerate(L) if l.startswith('TEXTURE_LIT ')), None)
        if k is not None and not any(l.startswith('GLOBAL_luminance') for l in L):
            L.insert(k + 1, f'GLOBAL_luminance {GLOW_LUMINANCE}'); p.write_text('\n'.join(L) + '\n')
    for name, refs in lit_used.items():
        refs = [r for r in refs if 'parallax_interior_rooms' not in r[0].name]
        if few.get(name, 1) < INDOOR_LIT:            # lit signs and lamps in a room, also those the building's own model holds
            refs = [r for r in refs if r not in indoors[name] and (r[0] in glass_files or GLASS_NAME_RE.search(r[0].name))]
        if not refs:
            kept += 1; continue
        if LAMP_RE.search(name) or name.endswith(SOFT_SUFFIX) or name.startswith('xpab_') or name.endswith(GLOW_SUFFIX):
            kept += not name.endswith(SOFT_SUFFIX); continue
        f = tex_dir / name
        if f.suffix.lower() == '.png' and f.exists() and name in sparse:
            panes = [x for x in refs if x[0] not in glass_files and GLASS_NAME_RE.search(x[0].name)]
            if panes: soften[f] = 1; relit.append((panes, name, True)); dimmed += 1        # a few lit windows on solid glass are no lamps
            kept += 1; continue                  # lamp lenses and signs on a dark map (FSS *_LM): the fixtures glow themselves
        if f.suffix.lower() == '.png' and f.exists():
            soften[f] = 1; relit.append((refs, name, True)); dimmed += 1
        else:                                  # emissive DDS: a factor-only facade glow -> no LIT
            refs = [r for r in refs if not LIT_SIGN_RE.search(r[0].stem)]      # lit by their own picture (KPDX)
            if not refs: kept += 1; continue
            relit.append((refs, name, False)); dropped += 1
    soft = dict(zip((f.name for f in soften), finish_pool.each(_soften, [(f,) for f in soften], least=4)))
    finish_pool.each(_relit, [([r], n, soft[n][0] if dim else None) for refs, n, dim in relit for r in refs])
    sparse |= {n for n, x in soft.values() if x}
    with _far_models_aside(obj_dir):
        own_lights = _light_lines(obj_dir)
        fixtures, lit_pieces = _fixture_lights(obj_dir, tex_dir, glass_files, sparse)
        floods = _lens_floods(obj_dir, tex_dir, sparse)
        masts = _mast_heads(obj_dir)
        doubled = _drop_doubled_lights(Path(pack), obj_dir, own_lights)
        floating = _drop_floating_lamps(Path(pack), obj_dir, _placed_shapes(pack, obj_dir))
        merged = _merge_floods(obj_dir)
        aimed = _aim_at_stands(Path(pack), obj_dir)
        bare = _hide_bare_lamps(Path(pack), obj_dir)
        shapes = _placed_shapes(pack, obj_dir)
        seated, unhoused = _seat_lights_in_fixtures(Path(pack), obj_dir, shapes)
        lenses, lens_glows, strays = _light_lenses(Path(pack), obj_dir, shapes)
    glow = _interior_glow(obj_dir, tex_dir, glass_files, lit_pieces)
    twins = sum(finish_pool.each(_one_side_each, [(p,) for p in sorted(obj_dir.glob('*.obj'))]))
    if twins: log(f'XP rules: {twins} pane triangle(s) modelled back to back now lit from their own side each.', 'info')
    log(f'XP rules: {glass} see-through glass object(s) -> kit day glass in {len({k for k, _ in looks.values()})} tint(s) of the package, '
        f'{solid} solid one(s) left as authored; hidden below {DUSK:g} deg sun, {inner} pane(s) dark from inside and thinly tinted from outside at night; '
        f'{overlaps} pane(s) another glass object of the model already draws dropped, {separated} moved off an opaque surface '
        f'they lay on (z-fighting); '
        f'emissive maps: {kept} lamp map(s) kept, {dimmed} dimmed to {int(SOFT * 100)} %, {dropped} dropped; '
        f'{glow} interior surface object(s) given a {int(GLOW * 100)} % night glow ({int(GLOW_CEILING * 100)} % ceilings) at '
        f'{GLOW_LUMINANCE} nits ({int(GLOW_FILL * 100)} % fill where the pack marks fixtures); {fixtures} interior fixture '
        f'light(s) under its lamp maps; {floods} apron flood(s) at mast-head lamp lenses, {masts} at unlit lamp masts, {doubled} of these '
        f'dropped beside the pack\'s own lights, {merged} flood(s) merged into a neighbour within {FLOOD_MERGE_M:g} m, '
        f'{aimed} aimed at the stand nearest them, {bare} mast-less lamp model(s) and {floating} lamp(s) of a building floating in the open sky dropped, {seated} light(s) moved onto their fixture, {unhoused} glow(s) with no fixture within {SEAT_MAX_M:g} m hidden (spill kept); '
        f'{lenses} mast lens(es) at {MAST_LENS_NITS} nits, {lens_glows} of them given a missing glow, {strays} stray glow(s) beside them dropped; '
        f'bridge decks: {decks} triangle(s) made hard; {giants} helper-sheet triangle(s) over {GIANT_EDGE_M:g} m dropped.', 'info')
    return glass, kept, dimmed, dropped


if __name__ == '__main__':
    apply(sys.argv[1])
