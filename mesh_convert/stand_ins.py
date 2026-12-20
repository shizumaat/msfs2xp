"""Stand-ins for textures a package uses but doesn't hold (fork, shizumaat/msfs2xp, MIT).

MSFS packages borrow the simulator's own shared materials (MICROSOFT_R_TILE_MetalSheets_01, ..._RoofTopAsset_05): 430 of the
750 images KMRY's models use are in MSFS, not in the package. Their names say what they are, so each gets a plain, tileable
image of that kind (ribs, bricks, roofing, plaster), in a neutral colour the material's own tint is then multiplied over, and a
normal map of the same relief. What can't be guessed from a name (a decal's stains, a sign's text) is left out: see-through.

The stand-in must not carry the tint itself. It used to: the tint was applied a second time over it, and every other material
sharing the image got the first one's tint as well (KMRY's hangars came out black, 19 of 255).
"""
import re
import zlib

import numpy as np
from PIL import Image

SIDE = 256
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


def colour(stem):
    """RGBA image to stand for the missing base colour texture"""
    p, c, _ = kind(stem); _, shade, a = _pattern(p, _rng(stem))
    rgb = np.array(c, float)[None, None] * shade[..., None]
    return Image.fromarray(np.dstack([rgb, a * 255]).clip(0, 255).round().astype(np.uint8), 'RGBA')


def normal(stem):
    """normal map (MSFS's own layout) of the same relief, or None when it is flat"""
    p, _, relief = kind(stem)
    if not relief:
        return None
    h = _pattern(p, _rng(stem))[0] * relief * 2.0
    x, y = [(np.roll(h, 1, k) - np.roll(h, -1, k)) / 2 for k in (1, 0)]; z = 1 / np.sqrt(1 + x * x + y * y)
    out = np.dstack([x * z, y * z, z]) * 127.5 + 127.5
    return Image.fromarray(np.dstack([out, np.full(h.shape, 255.0)]).clip(0, 255).round().astype(np.uint8), 'RGBA')
