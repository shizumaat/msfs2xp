"""Stand-ins for textures a package uses but doesn't hold (fork, shizumaat/msfs2xp, MIT).

MSFS packages borrow the simulator's own shared materials (MICROSOFT_R_TILE_MetalSheets_01, ..._RoofTopAsset_05): 430 of the
750 images KMRY's models use are in MSFS, not in the package. Their names say what they are, so each gets a plain, tileable
image of that kind (ribs, bricks, roofing, plaster), in a neutral colour the material's own tint is then multiplied over, and a
normal map of the same relief. What can't be guessed from a name (a decal's stains, a sign's text) is left out: see-through.

Where X-Plane is installed the walls and roofs are real ones, cut from its own buildings (xp_materials); the drawn patterns
below stay for a machine without it. Stains are drawn: streaks under a ledge, blotches on a roof, see-through between them.

The stand-in must not carry the tint itself. It used to: the tint was applied a second time over it, and every other material
sharing the image got the first one's tint as well (KMRY's hangars came out black, 19 of 255).
"""
import re
import zlib

import numpy as np
from PIL import Image

from . import xp_materials

SIDE = 256
# the same names to X-Plane's materials: (words, piece, metres the missing image covers on a building; measured at KMRY)
REAL = [
    (r'wheel|tyre|tire|cable|wirefence|chainlink|decal|grunge|leaking|dirt|rust|detail|alpha_|sign|sticker|puddle|blinds|glass|window', None, 0),
    (r'black|asset|trim_|props|gliderbuild|pushback|interior_|interior$|airportsinterior|fireprotection|extinguisher|plastic|tent|gastank|metalpaint|metalpure|alumin', 'paint', 4.27),
    (r'metalrooftile', 'steel_seam', 8), (r'rooftilesstone', 'tiles_grey', 3.5), (r'rooftile', 'tiles', 3.5),
    (r'bitumen|roofold|gravelroof|tile_roof', 'roof_grey', 7),
    (r'limestone|stone(?!tile)|pebble|rock', 'stone', 3.8), (r'stonetile|interiorfloor|floortile|concretepanel|slab|concretestripe', 'slabs', 5),
    (r'brick', 'brick', 4.4), (r'metalpanel|panel_metal|metalsheet\d*x', 'panels', 4),
    (r'widesteel|profiled', 'steel', 3.1), (r'corrugat|metalsheet|metalstripe', 'steel_fine', 5), (r'steel|metal', 'steel_seam', 5),
    (r'concrete|curb|cement', 'concrete', 6), (r'plaster|paintedwall|stucco|wall', 'plaster', 4.5),
    (r'wood|plank|board', 'wood', 4), (r'asphalt|tarmac', 'asphalt', 5), (r'grass|lawn|moss', 'grass', 30),
]
REAL_SIDE = 1024
# (words in the name, pattern, sRGB colour, relief): the first match counts
KINDS = [
    (r'wheel|tyre|tire|cable', 'plain', (42, 42, 43), 0),
    (r'wirefence|chainlink', 'mesh', (150, 152, 154), 0),
    (r'decal|grunge|leaking|dirt|rust|detail|alpha_|sign|sticker|puddle', 'clear', (128, 128, 128), 0),
    (r'blinds', 'rows16', (200, 198, 190), 1),
    (r'glass|window', 'plain', (72, 86, 94), 0),
    (r'fireprotection|extinguisher', 'plain', (165, 44, 38), 0),
    (r'black', 'plain', (46, 46, 47), 0),
    (r'asset|trim_|props|gliderbuild|pushback|interior_|interior$|airportsinterior', 'plain', (168, 169, 168), 0),
    (r'metalrooftile', 'ribs8', (170, 168, 164), 2),
    (r'rooftilesstone', 'tiles', (138, 134, 128), 2),
    (r'rooftile', 'tiles', (160, 108, 84), 2),
    (r'bitumen|roofold|gravelroof|tile_roof', 'grain', (124, 121, 117), 1),
    (r'limestone', 'bricks4', (190, 180, 158), 1),
    (r'stonetile|interiorfloor|floortile', 'squares', (166, 161, 152), 1),
    (r'stone|pebble|rock', 'bricks6', (150, 141, 126), 3),
    (r'brick', 'bricks12', (146, 98, 82), 1),
    (r'gastank|metalpanel|metalpaint|metalpure|alumin|panel_metal', 'squares', (192, 194, 196), 1),
    (r'corrugat|profiled|metalsheet|metalstripe|steel|metal', 'ribs12', (196, 198, 200), 3),
    (r'concretepanel|slab|concretestripe', 'squares', (170, 167, 160), 1),
    (r'concrete|curb|cement', 'grain', (168, 165, 158), 1),
    (r'plaster|paintedwall|stucco|wall', 'grain', (206, 202, 193), 1),
    (r'wood|plank|board', 'planks', (142, 112, 82), 1),
    (r'plastic|tent', 'plain', (206, 206, 203), 0),
    (r'asphalt|tarmac', 'grain', (92, 91, 90), 1),
    (r'grass|lawn|moss', 'grain', (96, 99, 62), 2),
    (r'gravel|dirt|soil|sand', 'grain', (158, 144, 120), 2),
]
OTHER = ('plain', (178, 178, 176), 0)
# A colour read off MSFS itself (owner 2026-12-22: a picture of KMRY's Del Monte Aviation, "tune our textures from this reference"): the lit
# roof against the lit wall and pavement beside it, the author's tint taken out. The wall and the hangar's steel came out as KINDS has them.
MEASURED = {'microsoft_tile_rooftiles_02': (152, 96, 56)}


def kind(stem):
    """(pattern, colour, relief) for a texture's name"""
    s = stem.lower()
    return next(((p, c, r) for words, p, c, r in KINDS if re.search(words, s)), OTHER)


def _family(stem):
    """the name without its slot, so a colour and its normal map share one pattern"""
    return re.sub(r'_(albd|alb|albedo|norm|nrm|normal|comp|emis|emissive|basecolor|color)(?=_|$).*', '', stem.lower())


def _noise(rng, fine):
    """tileable noise, mean 0, spread 1: fine = cycles across the image it fades out at"""
    f = np.fft.fft2(rng.standard_normal((SIDE, SIDE))); k = np.hypot(*np.meshgrid(*[np.fft.fftfreq(SIDE, 1 / SIDE)] * 2))
    n = np.fft.ifft2(f * np.exp(-(k / fine) ** 2)).real
    return (n - n.mean()) / (n.std() or 1.0)


def _pattern(name, rng):
    """(height 0-1, shade around 1, alpha 0-1)"""
    v, u = np.mgrid[0:SIDE, 0:SIDE] / SIDE; one = np.ones((SIDE, SIDE)); n = int(re.sub(r'\D', '', name) or 0); flat = one * .5
    coarse, fine = _noise(rng, 6), _noise(rng, 90)
    if name == 'clear':
        return flat, one, one * 0
    if name == 'plain':
        return flat, 1 + .012 * coarse, one
    if name == 'mesh':                                         # wires 5 % of the gap apart, both ways
        d = np.minimum(*[np.abs((a * 16) % 1 - .5) for a in (u + v, u - v)])
        return flat, one, (d < .07).astype(float)
    if name.startswith('ribs'):
        p = (u * n) % 1; h = np.clip((np.abs(p - .5) - .12) / .13, 0, 1)
        return h, (.93 + .09 * h) * (1 + .015 * coarse), one
    if name.startswith('rows'):
        p = (v * n) % 1
        return 1 - p, 1.05 - .16 * p, one
    if name == 'grain':
        return np.clip(.5 + .12 * fine, 0, 1), 1 + .025 * coarse + .03 * fine, one
    # joints: rows of pieces, each its own shade
    rows, cols, shift, gap, spread = {'squares': (2, 2, 0, .008, .02), 'planks': (8, 1, .37, .035, .07), 'tiles': (10, 10, .5, .05, .07)
                                      }.get(name, (n, max(2, n // 3 if n > 6 else n // 2), .5, .06, .08))
    r = np.floor(v * rows).astype(int); x = u * cols + (r * shift) % 1; c = np.floor(x).astype(int) % cols
    shade = 1 + spread * rng.standard_normal((rows, cols)).clip(-2, 2)[r, c]
    e = np.minimum((v * rows) % 1, 1 - (v * rows) % 1); w = np.minimum(x % 1, 1 - x % 1) * rows / cols
    joint = np.minimum(e, w) < gap
    h = np.where(joint, 0.0, 1 - ((v * rows) % 1) * .6 if name == 'tiles' else .9)
    return h, np.where(joint, .8, shade) * (1 + .02 * coarse + .02 * fine), one


def _rng(stem):
    return np.random.default_rng(zlib.crc32(_family(stem).encode()))


def real(stem):
    """X-Plane's material for this name (xp_materials.tile), or None"""
    s = stem.lower(); piece, metres = next(((p, m) for words, p, m in REAL if re.search(words, s)), ('paint', 4.27))
    return xp_materials.tile(piece, float(metres)) if piece else None


def _stains(stem, rng):
    """(rgb 0-1, alpha 0-1) of a stain overlay, tileable: streaks that run down for leaks and rust on walls, blotches for roofs and
    dirt. Faint: what the package lays it over must still be seen."""
    s = stem.lower(); n = REAL_SIDE; v = np.arange(n)[:, None] / n

    def noise(fy, fx):
        f = np.fft.fft2(rng.standard_normal((n, n))); ky, kx = np.meshgrid(*[np.fft.fftfreq(n, 1 / n)] * 2, indexing='ij')
        a = np.fft.ifft2(f * np.exp(-(ky / fy) ** 2 - (kx / fx) ** 2)).real
        return (a - a.mean()) / (a.std() or 1)
    if re.search(r'leak|corrugat|hullrust|streak', s):
        # soft runs of several widths, thicker in patches; the material's own opacity comes on top (KMRY .6)
        a = (.45 * noise(1.2, 14) + .35 * noise(1.6, 40) + .12 * noise(3, 130) + .4 * noise(2, 3) - .25).clip(0, 2.4) / 2.4 * (.92 + .08 * noise(90, 200)); most = .55
    elif re.search(r'grunge|dirt|rust|puddle', s):
        a = (.6 * noise(4, 4) + .4 * noise(14, 14) + .25 * noise(60, 60) - .35).clip(0, 2) / 2 * (.9 + .1 * noise(200, 200)); most = .35
    else:
        return None
    c = np.array((.40, .24, .13) if 'rust' in s else (.25, .19, .13) if 'leak' in s else (.22, .20, .17))
    return np.broadcast_to(c, (n, n, 3)) * (1 + .06 * noise(40, 40))[..., None], most * (1 - np.exp(-1.4 * a))


def _windows(rng):
    """trim_glasswindows: rows of separate windows, nine across and four down (read from how KMRY's walls use them)"""
    n = REAL_SIDE; rgb = np.full((n, n, 3), .62); gloss = np.full((n, n), .4)
    for y0, y1 in ((.02, .19), (.26, .48), (.52, .71), (.78, .97)):
        for k in range(9):
            x0 = .006 + k * .1105; X0, X1, Y0, Y1 = [int(q * n) for q in (x0, x0 + .1, y0, y1)]; b = max(3, n // 170)
            rgb[Y0:Y1, X0:X1] = .74; g = slice(Y0 + b, Y1 - b), slice(X0 + b, X1 - b); h = Y1 - Y0 - 2 * b
            sky = np.linspace(1.15, .8, h)[:, None, None] * rng.uniform(.85, 1.1)
            rgb[g] = np.array((.20, .25, .29)) * sky; gloss[g] = .95
            rgb[Y0 + (Y1 - Y0) // 2:Y0 + (Y1 - Y0) // 2 + b, X0:X1] = .72; gloss[Y0 + (Y1 - Y0) // 2:Y0 + (Y1 - Y0) // 2 + b, X0:X1] = .4
    return rgb, gloss


def colour(stem):
    """RGBA image to stand for the missing base colour texture"""
    p, c, _ = kind(stem); t = real(stem); rng = _rng(stem)
    if 'glasswindows' in stem.lower():
        return _rgba(_windows(rng)[0], None)
    if t is not None:                                  # X-Plane's material, its colour moved to the named one's: a tint may follow
        rgb = t[0]; m = rgb.mean((0, 1)); want = np.array(c) / 255.0
        want = np.array(MEASURED[_family(stem)]) / 255.0 if _family(stem) in MEASURED else want if p not in ('bricks6', 'bricks12', 'tiles', 'planks') else .5 * want + .5 * m
        return _rgba(rgb * (want / np.maximum(m, .02)), None)
    if p == 'clear':
        s = _stains(stem, rng)
        if s is not None:
            return _rgba(*s)
    _, shade, a = _pattern(p, rng)
    return _rgba(np.array(c, float)[None, None] / 255 * shade[..., None], a)


def _rgba(rgb, a):
    a = np.ones(rgb.shape[:2]) if a is None else a
    return Image.fromarray((np.dstack([rgb, a]) * 255).clip(0, 255).round().astype(np.uint8), 'RGBA')


def comp(stem):
    """MSFS's occlusion/roughness/metal image for the missing one, or None"""
    if 'glasswindows' in stem.lower():
        g = _windows(_rng(stem))[1]; return _rgba(np.dstack([np.ones_like(g), 1 - g, g * 0]), None)
    t = real(stem)
    return None if t is None else _rgba(np.dstack([np.ones_like(t[3]), 1 - t[3], t[2]]), None)


def normal(stem):
    """normal map (MSFS's own layout) of the same relief, or None when it is flat"""
    t = real(stem)
    if t is not None:
        x, y = t[1][..., 0], -t[1][..., 1]; z = np.sqrt((1 - x * x - y * y).clip(.05))
        return _rgba(np.dstack([x, y, z]) * .5 + .5, None)
    p, _, relief = kind(stem)
    if not relief:
        return None
    h = _pattern(p, _rng(stem))[0] * relief * 2.0
    x, y = [(np.roll(h, 1, k) - np.roll(h, -1, k)) / 2 for k in (1, 0)]; z = 1 / np.sqrt(1 + x * x + y * y)
    return _rgba(np.dstack([x * z, y * z, z]) * .5 + .5, None)
