"""Real materials for the stand-ins, cut from the user's own X-Plane installation (fork, shizumaat/msfs2xp, MIT).

X-Plane's hangars, terminals, fences and houses come with painted and photographed walls and roofs, each with its relief, metalness
and gloss (owner 2026-12-20: "check if there's a way to use any of x-planes resources"). Nothing of Laminar's is in this
repository or the app: the pieces are read from the installation while a package is converted. Each is cut to the size the
missing texture has on a wall, made to repeat without a seam, evened out so its repeats don't show, and given the close-up
grain X-Plane itself lays over these images as a decal (they hold 24-80 pixels a metre, the grain 240).

tile(name, metres, seed) -> (rgb 0-1, normal x/y -1..1 as X-Plane has them: y up the image, metal 0-1, gloss 0-1), each SIDE x SIDE, or None without X-Plane.
"""
import functools
import os
from pathlib import Path

import numpy as np
from PIL import Image

SIDE = 1024
AIRPORT, HOUSES, DECALS = 'airport scenery/textures/', '1000 autogen/EU/textures/', '1000 decals/textures/'
GRAIN_M = 85.33 / 20             # bld_hangar_1/2.dcl: 20 repeats over an 85 m atlas
# name: (image, box in it as fractions from the top left, metres across the whole image, grain, its strength)
PIECES = {
    'steel': (AIRPORT + 'hangars_5', (.474, .70, .606, .855), 85.3, 'RGBA_paint_zinc_1', 1.0),
    'steel_grey': (AIRPORT + 'hangars_5', (.773, .475, .908, .665), 85.3, 'RGBA_paint_zinc_1', 1.0),
    'steel_old': (AIRPORT + 'hangars_5', (.325, .245, .595, .43), 85.3, 'RGBA_paint_zinc_1', 1.0),
    'steel_fine': (AIRPORT + 'hangars_1', (.02, .03, .28, .27), 85.3, 'RGBA_paint_zinc_1', 1.0),
    'steel_seam': (AIRPORT + 'hangars_1', (.315, .665, .585, .94), 85.3, 'RGBA_paint_zinc_1', 1.0),
    'panels': (AIRPORT + 'buildings_1', (.385, .555, .497, .70), 51.2, 'RGBA_paint_zinc_1', 1.0),
    'concrete': (AIRPORT + 'buildings_1', (.172, .82, .285, .985), 51.2, 'RGBA_plaster_zinc_1', 1.5),
    'slabs': (AIRPORT + 'buildings_1', (.298, .818, .432, .965), 51.2, 'RGBA_plaster_zinc_1', 1.5),
    'plaster': (AIRPORT + 'ceiling_1', (0, 0, 1, 1), 10.0, 'RGBA_plaster_zinc_1', 1.5),
    'brick': (AIRPORT + 'fencing_2', (.01, .243, .375, .33), 25.0, 'RGBA_plaster_zinc_1', 1.0),
    'stone': (AIRPORT + 'fencing_2', (.515, .512, .742, .576), 25.0, 'RGBA_stone_dirt_1', 1.0),
    'wood': (AIRPORT + 'fencing_2', (.385, .338, .75, .432), 25.0, 'RGBA_wood_planks', .8),
    'roof_light': (AIRPORT + 'roof_flat_2a', (0, 0, 1, 1), 28.0, 'RGBA_plaster_zinc_1', 1.5),
    'roof_grey': (AIRPORT + 'roof_flat_1b', (0, 0, 1, 1), 28.0, 'RGBA_plaster_zinc_1', 1.5),
    'roof_dark': (AIRPORT + 'roof_flat_3a', (0, 0, 1, 1), 28.0, 'RGBA_plaster_zinc_1', 1.5),
    'tiles': (HOUSES + 'bld_EUhse1', (.0075, .942, .118, .994), 68.0, 'RGBA_plaster_zinc_1', 1.5),
    'tiles_grey': (HOUSES + 'bld_EUhse1', (.633, .942, .742, .994), 68.0, 'RGBA_plaster_zinc_1', 1.5),
    'asphalt': (AIRPORT + 'asphalt_1a', (0, 0, 1, 1), 5.0, None, 0),
    'grass': ('1000 autogen/common_textures/ground/grass_wet_TRN', (0, 0, 1, 1), 30.0, 'RGBA_LF_grass1', .8),
    'paint': (None, (0, 0, 1, 1), GRAIN_M, 'RGBA_paint_zinc_1', 1.5),
}
MATT = {'roof_light': .12, 'roof_grey': .12, 'roof_dark': .15, 'asphalt': .1, 'grass': .05, 'paint': .4, 'tiles': .12, 'tiles_grey': .12}   # their relief maps hold no gloss
# (the houses' map reads as polished tile leaning one way: roofs mirrored the sky, KMRY 2026-12-22)
_root = None
FOUND = 'MSFS2XP_XPLANE_FOUND'       # the pipeline's own find, for its worker processes


def use(xplane_root):
    """Where X-Plane is; the pieces come from there"""
    global _root
    _root = Path(xplane_root) / 'Resources' / 'default scenery' if xplane_root else None
    _image.cache_clear(); tile.cache_clear()


def find():
    """X-Plane's default scenery: of the folder the app is set to (MSFS2XP_XPLANE_ROOT), else the one this conversion found
    (pipeline), else the one X-Plane's installer noted. Two installations: never the other one's."""
    if _root is not None:
        return _root
    for v in ('MSFS2XP_XPLANE_ROOT', FOUND):
        r = os.environ.get(v, '').strip()
        if r and (Path(r) / 'Resources' / 'default scenery').is_dir():
            return Path(r) / 'Resources' / 'default scenery'
    from apt_dat import find_installed_xplane_root
    r = find_installed_xplane_root()
    return Path(r) / 'Resources' / 'default scenery' if r else Path('/nowhere')


@functools.lru_cache(maxsize=24)
def _image(stem, kind):
    for ext in ('.dds', '.png'):
        p = find() / (stem + kind + ext)
        if p.is_file():
            try:
                return np.asarray(Image.open(p).convert('RGBA'), np.float32) / 255
            except Exception:
                return None
    return None


def _resize_tile(a, w, h):
    """a repeating tile enlarged or shrunk so that it still repeats: its other end is there to blend with"""
    H, W = a.shape[:2]; i, j = min(8, H), min(8, W); f = Image.LANCZOS if W < w else Image.BOX
    b = np.pad(a, ((i, i), (j, j), (0, 0)), 'wrap'); out = []
    for c in range(a.shape[2]):
        out.append(np.asarray(Image.fromarray(b[..., c].astype(np.float32), 'F').resize((w, h), f, box=(j, i, j + W, i + H))))
    return np.dstack(out)


def _resize(a, w, h):
    f = Image.LANCZOS if a.shape[1] < w else Image.BOX
    return np.dstack([np.asarray(Image.fromarray(a[..., c].astype(np.float32), 'F').resize((w, h), f)) for c in range(a.shape[2])])


def _period(a, want, band):
    """(start, length) of the stretch near `want` long whose two ends, `band` wide, look most alike: whole ribs, whole courses.
    a: rows along the axis to cut, anything across."""
    n = len(a); best = None
    lo, hi = max(band + 2, int(want * .8)), min(n - band, int(want * 1.2))
    if hi <= lo:
        lo, hi = max(2, int((n - band) * .7)), n - band
    for L in range(lo, hi + 1, max(1, (hi - lo) // 60)):
        for s in range(0, n - L - band + 1, max(1, (n - L - band) // 12 or 1)):
            e = float(np.abs(a[s:s + band] - a[s + L:s + L + band]).mean()) * (1 + .3 * abs(L / want - 1))
            if best is None or e < best[0]:
                best = (e, s, L)
    return best[1:] if best else (0, n)


def _seamless(a, want_h, want_w):
    """The piece of a (H x W x C) nearest the wanted size that repeats both ways, its ends faded into each other"""
    for ax, want in ((0, want_h), (1, want_w)):
        b = np.moveaxis(a, ax, 0); band = max(2, int(min(want, len(b)) * .14))
        s, L = _period(b[:, ::max(1, b.shape[1] // 96), :3].reshape(len(b), -1), want, band)
        out = b[s:s + L].copy(); t = np.linspace(0, 1, band + 2)[1:-1].reshape(-1, *[1] * (b.ndim - 1))
        tail = b[s + L:s + L + band]; k = len(tail)
        out[:k] = tail * (1 - t[:k]) + out[:k] * t[:k]                  # what follows the end runs into the start
        a = np.moveaxis(out, 0, ax)
    return a


def _blur(a, cycles):
    """a tile's slow changes: everything slower than `cycles` across it"""
    f = np.fft.fft2(a, axes=(0, 1)); h, w = a.shape[:2]
    k = np.hypot(np.fft.fftfreq(h, 1 / h)[:, None], np.fft.fftfreq(w, 1 / w)[None])
    return np.fft.ifft2(f * np.exp(-(k / cycles) ** 2).reshape(h, w, *[1] * (a.ndim - 2)), axes=(0, 1)).real


@functools.lru_cache(maxsize=64)
def tile(name, metres, seed=0):
    stem, (x0, y0, x1, y1), across, grain, strength = PIECES[name]
    A = np.full((64, 64, 4), .75, np.float32) if stem is None else _image(stem, '_ALB')
    if A is None and stem:
        A = _image(stem, '')
    if A is None or (grain and _image(DECALS + grain, '') is None):
        return None
    H, W = A.shape[:2]; box = lambda M: M[int(y0 * M.shape[0]):int(y1 * M.shape[0]), int(x0 * M.shape[1]):int(x1 * M.shape[1])]
    a = box(A)[..., :3]; n = _image(stem, '_NML') if stem else None
    n = _resize(box(n), a.shape[1], a.shape[0]) if n is not None else np.broadcast_to(np.float32([.5, .5, 0, .25]), (*a.shape[:2], 4))
    px = W / across * metres
    if min(x1 - x0, y1 - y0) < 1:                              # a whole image repeats as it is
        p = _seamless(np.dstack([a, n]), px, px)
    else:
        p = np.dstack([a, n])
    k = [max(1, round(px / s)) for s in p.shape[:2]]
    p = _resize_tile(p, SIDE // k[1], SIDE // k[0]); p = np.tile(p, (*k, 1)); p = _resize_tile(p, SIDE, SIDE) if p.shape[:2] != (SIDE, SIDE) else p
    rgb = p[..., :3]; slow = _blur(rgb, 2.0 * max(k)); rgb = rgb - .85 * (slow - slow.mean((0, 1)))
    xy = p[..., 3:5] * 2 - 1; metal, gloss = p[..., 5], p[..., 6]
    if name in MATT:
        xy = xy - xy.mean((0, 1)); metal, gloss = np.zeros_like(metal), np.full_like(gloss, MATT[name])
    g = _image(DECALS + grain, '') if grain else None
    if g is not None:
        r = max(1, round(metres / GRAIN_M)); s = SIDE // r if metres > GRAIN_M else SIDE
        m = min(1.0, metres / GRAIN_M); c = int(g.shape[0] * m)
        d = g if c >= g.shape[0] * .9 else _seamless(g, c, c)
        d = np.tile(_resize_tile(d, s, s), (r, r, 1)); d = _resize_tile(d, SIDE, SIDE) if d.shape[:2] != (SIDE, SIDE) else d
        v = d[..., :3].mean(2) + .5 * d[..., 3]; v = v - v.mean(); rgb = rgb * (1 + strength * .6 * v[..., None])
        e = strength * .8 * v; xy = xy + np.dstack([np.roll(e, 1, 1) - np.roll(e, -1, 1), np.roll(e, -1, 0) - np.roll(e, 1, 0)])
        gloss = gloss * (1 + .3 * v)
    return rgb.clip(0, 1), xy.clip(-.95, .95), metal.clip(0, 1), gloss.clip(0, 1)
