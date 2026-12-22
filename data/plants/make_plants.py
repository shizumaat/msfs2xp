"""Draws our own plants for MSFS stock ones X-Plane has nothing like (shizumaat/msfs2xp fork, MIT): python data/plants/make_plants.py

Trees and shrubs are X-Plane 12 forests (.for, version 1200), built as X-Plane builds its own: a 3-D plant to 500 m (finer to 100 m), one
billboard drawn from it beyond, wind weights, and for the leafy ones a texture per season. own_plants.py cuts them to the size and depth
an author gave each. The planter and its little palm are plain objects, as X-Plane's planters are.

Everything is original: textures are drawn here, shapes are built here. Sizes are MSFS's at scale 1, worked out from where KMRY's author put
them beside Del Monte Aviation and a picture of that place (owner, 2026-12-22)."""
import math
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

HERE, SS = Path(__file__).parent, 3
SEASONS = ('spr', 'sum', 'fal', 'win')
# boxes in pixels: x0, y0, x1, y1 from the top left. The dragon tree's sheet:
TRUNK, LIMB, FAN, FAN_DARK = (0, 0, 1024, 1024), (1024, 0, 1536, 1024), (1536, 0, 2048, 256), (1536, 256, 2048, 512)
DISC, DISC_DARK, DISC_DRY, TREE_CARD = (1536, 512, 2048, 1024), (1024, 1024, 1536, 1536), (1536, 1024, 2048, 1536), (0, 1024, 1024, 2048)
# the shrubs' sheet
SPRIG, SPRIG_DARK, LEAFY, LEAFY_DARK = (0, 0, 512, 512), (512, 0, 1024, 512), (1024, 0, 1536, 512), (1536, 0, 2048, 512)
OVAL, OVAL_DARK, STEM, LOW_CARD = (0, 512, 512, 1024), (512, 512, 1024, 1024), (1984, 512, 2048, 1024), (1024, 512, 1536, 853)
LEAFY_CARD, ROUND_CARD = (0, 1024, 960, 2024), (1024, 1024, 1904, 2032)
# the planter's
FROND, POT, SOIL = (0, 0, 512, 128), (0, 256, 256, 512), (256, 256, 384, 384)


# ---- drawing
def _shade(c, k):
    return tuple(int(min(255, max(0, v * k))) for v in c)


def _blade(d, x, y, a, length, width, colour, belly=.35):
    """one tapering leaf from (x, y) towards angle a, lit on one half"""
    ex, ey = x + math.cos(a) * length, y - math.sin(a) * length; nx, ny = math.sin(a) * width / 2, math.cos(a) * width / 2
    mx, my = x + math.cos(a) * length * belly, y - math.sin(a) * length * belly
    d.polygon([(x - nx * .6, y - ny * .6), (mx - nx, my - ny), (ex, ey), (mx, my), (x, y)], fill=_shade(colour, 1.14) + (255,))
    d.polygon([(x + nx * .6, y + ny * .6), (mx + nx, my + ny), (ex, ey), (mx, my), (x, y)], fill=_shade(colour, .82) + (255,))


def _canvas(box):
    im = Image.new('RGBA', ((box[2] - box[0]) * SS, (box[3] - box[1]) * SS), (0, 0, 0, 0)); return im, ImageDraw.Draw(im)


def _sword(d, x, y, a, length, width, colour):
    """a dragon tree's leaf: long, stiff, pale along the middle, a rusty foot"""
    _blade(d, x, y, a, length, width, colour, .3); c, s = math.cos(a), math.sin(a)
    d.line([(x + c * length * .1, y - s * length * .1), (x + c * length * .8, y - s * length * .8)], fill=_shade(colour, 1.35) + (255,), width=max(1, int(width * .16)))
    d.line([(x, y), (x + c * length * .09, y - s * length * .09)], fill=(116, 84, 48, 255), width=max(1, int(width * .6)))


def _leaf_tone(rng, k, layer):
    c = np.array((92, 112, 40)) * (.60 + .2 * layer) * k * rng.uniform(.8, 1.18)
    return tuple(np.array((168, 146, 84)) * k * rng.uniform(.7, 1)) if rng.random() < .05 else tuple(c)


def _fan(rng, k):
    im, d = _canvas(FAN); w, h = im.size
    for layer in range(3):
        for a in np.linspace(.05, math.pi - .05, 21) + rng.normal(0, .06, 21):
            _sword(d, w / 2 + rng.normal(0, w * .012), h * .985, a, h * rng.uniform(.72, .96) * (1 - .1 * layer), w * .024, _leaf_tone(rng, k, layer))
    return im


def _disc(rng, k, dry=0.0):
    im, d = _canvas(DISC); w, h = im.size
    for layer in range(3):
        for a in np.linspace(0, 2 * math.pi, 30, endpoint=False) + rng.normal(0, .07, 30):
            c = _leaf_tone(rng, k, layer); c = tuple(np.array((158, 132, 78)) * rng.uniform(.6, 1)) if rng.random() < dry else c
            _sword(d, w / 2, h / 2, a, w * rng.uniform(.37, .49) * (1 - .2 * layer), w * .026, c)
    return im


def _sprig(rng, k, season):
    """rosemary-like: thin upright stems thick with needles; paler tips in spring, duller in winter"""
    im, d = _canvas(SPRIG); w, h = im.size; base = {'spr': (90, 100, 48), 'sum': (86, 92, 46), 'fal': (88, 88, 46), 'win': (78, 80, 46)}[season]
    for _ in range(26):
        x = w * rng.uniform(.3, .7); lean = (x / w - .5) * 1.5 + rng.normal(0, .1); L = h * rng.uniform(.6, .96); tone = rng.uniform(.75, 1.15) * k
        d.line([(x, h), (x + lean * L * .52, h * .99 - L * .97 * math.cos(lean * .5))], fill=(70, 56, 38, 255), width=max(2, w // 260))
        for t in np.linspace(.04, 1, 58):
            px, py = x + lean * L * t * .55, h * .99 - L * t * math.cos(lean * .5)
            for s in (-1, 1):
                q = np.array(base) * tone * (.7 + .4 * t) * rng.uniform(.85, 1.15) * ((1.18, 1.14, .8) if season == 'spr' and t > .8 else (1, 1, 1))
                _blade(d, px, py, math.pi / 2 - lean * .6 + s * rng.uniform(.35, .85), h * .055 * (1.1 - .45 * t), h * .0085, tuple(q))
    return im


FALL = ((150, 124, 52), (138, 98, 46), (122, 76, 42), (118, 116, 50))


def _oval(d, x, y, a, l, wide, colour, rng):
    """an oval leaf with its middle rib"""
    n = 9; t = np.linspace(0, 1, n); half = np.sin(np.pi * t ** .8) * l * wide / 2; c, s = math.cos(a), math.sin(a); bend = rng.normal(0, .08) * l
    m = [(x + c * l * q + s * bend * q * q, y - s * l * q + c * bend * q * q) for q in t]
    for side, k in ((-1, 1.12), (1, .86)):
        d.polygon(m + [(px + s * side * w, py + c * side * w) for (px, py), w in reversed(list(zip(m, half)))], fill=_shade(colour, k) + (255,))
    d.line(m, fill=_shade(colour, 1.32) + (255,), width=max(1, int(l * .03)))


def _branch(rng, k, season, box, leaf, wide, base, deciduous):
    """a branch with side twigs and oval leaves. A deciduous one, taken for a coastal shrub, turns in part in autumn and thins in winter"""
    im, d = _canvas(box); w, h = im.size; bark = (84, 68, 48)
    tint = {'spr': (1.04, 1.06, .94), 'sum': (1, 1, 1), 'fal': (1, .96, .95), 'win': (.9, .88, .92)}[season]
    for _ in range(7):
        a0 = rng.normal(math.pi / 2, .36); L = h * rng.uniform(.62, .9); x, y = w / 2 + rng.normal(0, w * .04), h * .995
        for b in range(10):
            t = .1 + .9 * b / 9; s = -1 if b % 2 else 1; a = a0 + s * rng.uniform(.45, .8) * (1 - .6 * t); l = L * .3 * (1.15 - .7 * t)
            sx, sy = x + math.cos(a0) * L * t, y - math.sin(a0) * L * t
            d.line([(sx, sy), (sx + math.cos(a) * l, sy - math.sin(a) * l)], fill=_shade(bark, k) + (255,), width=max(2, w // 300))
            for u in np.linspace(.25, 1, 5):
                for side in (-1, 1):
                    r = rng.random(3); tone = k * (.7 + .36 * t) * (.8 + .4 * r[0]); c = np.array(base) * tint; q = a + side * rng.uniform(.3, 1.0)
                    if deciduous and season == 'fal' and r[1] < .4:
                        c = np.array(FALL[int(r[2] * 4)])
                    if deciduous and season == 'win':
                        if r[1] < .5:
                            continue
                        if r[1] < .68:
                            c = np.array((116, 94, 56))
                    _oval(d, sx + math.cos(a) * l * u, sy - math.sin(a) * l * u, q, h * leaf * rng.uniform(.8, 1.15), wide, tuple(c * tone), rng)
        d.line([(x, y), (x + math.cos(a0) * L, y - math.sin(a0) * L)], fill=_shade(bark, k) + (255,), width=max(2, w // 170))
    return im


def _frond(rng):
    im, d = _canvas(FROND); w, h = im.size
    for t in np.linspace(.08, .97, 60):
        for s in (-1, 1):
            _blade(d, w * t, h / 2, s * rng.uniform(.75, .95) * (1 - .45 * t), h * .62 * math.sin(math.pi * min(1, .22 + t * .72)) ** .7, h * .05,
                   tuple(np.array((104, 122, 56)) * rng.uniform(.8, 1.15)))
    d.line([(0, h / 2), (w * .97, h / 2)], fill=(134, 138, 78, 255), width=h // 34)
    return im


def _noise(rng, shape, fy, fx):
    """smooth noise that repeats across the picture, about fy bumps down it and fx across"""
    ky, kx = np.meshgrid(np.fft.fftfreq(shape[0], 1 / shape[0]), np.fft.fftfreq(shape[1], 1 / shape[1]), indexing='ij')
    a = np.fft.ifft2(np.fft.fft2(rng.standard_normal(shape)) * np.exp(-(ky / fy) ** 2 - (kx / fx) ** 2)).real; return (a - a.mean()) / a.std()


def _bark(rng, box, plates, metres):
    """old fibrous bark: colour and relief. Long plates split by wandering furrows, each plate combed into strands, a few cracks across.
    It joins up left to right (a trunk is wrapped once); metres: how wide and tall the piece is on the tree"""
    H, W = box[3] - box[1], box[2] - box[0]; n = lambda fy, fx: _noise(rng, (H, W), fy, fx); wide, tall = metres
    x = np.arange(W)[None] + W * (.012 * n(.8 * tall, 2) + .0035 * n(3 * tall, 9)); take = lambda a: np.take_along_axis(a, np.round(x).astype(int) % W, 1)       # the grain wanders
    f = lambda fy, fx: np.abs(take(n(fy, fx)))
    furrow = np.minimum(f(1.0 * tall, plates) / .5, f(1.7 * tall, plates * 1.8) / .34).clip(0, 1) ** .8
    strand = np.minimum(f(2.2 * tall, plates * 4) / .7, 1); fibre = take(n(5 * tall, plates * 16)); chip = (take(n(2.5 * tall, plates * 2.5)) > 1.1) * 1.0
    h = .52 * furrow + .28 * strand * (.4 + .6 * furrow) + .07 * fibre + .10 * take(n(.8 * tall, plates * .6)) - .10 * chip * furrow
    h = (h - np.percentile(h, 1)) / (np.percentile(h, 99) - np.percentile(h, 1)); h = h.clip(0, 1)
    stops = np.array((0, .22, .55, .85, 1)); C = np.array(((30, 23, 17), (62, 49, 37), (104, 86, 67), (138, 118, 95), (168, 149, 125)), float)
    rgb = np.dstack([np.interp(h, stops, C[:, i]) for i in range(3)])
    a = n(3 * tall, 3 * wide)[..., None]; b = n(5 * tall, plates)[..., None]
    rgb *= 1 + .07 * a * np.array((1.3, 1, .6)) + .05 * b; g = (.5 + .5 * np.tanh(n(2.5 * tall, 4 * wide) * 1.4 - 1.1))[..., None]; rgb = rgb * (1 - g * .35) + g * .35 * np.array((150, 142, 128)) * (.45 + .75 * h[..., None])
    p = W / wide; gx = (np.roll(h, -1, 1) - np.roll(h, 1, 1)) * .5 * p; gy = (np.roll(h, -1, 0) - np.roll(h, 1, 0)) * .5 * H / tall; deep = .035
    N = np.dstack([-gx * deep, gy * deep, np.ones_like(h)]); return rgb, N / np.linalg.norm(N, axis=2, keepdims=True)


class Sheet:
    """a colour picture and its normal map (red, green: the normal; blue: how much light a leaf lets through)"""
    def __init__(self, w, h):
        self.a = np.zeros((h, w, 4), np.float32); self.n = np.zeros((h, w, 3), np.float32); self.n[..., :2] = .5

    def leaf(self, box, im, through=1.0):
        x0, y0, x1, y1 = box; a = np.asarray(im.resize((x1 - x0, y1 - y0), Image.LANCZOS), np.float32); self.a[y0:y1, x0:x1] = a
        g = a[..., :3].mean(2); g = np.asarray(Image.fromarray(g.astype(np.uint8)).filter(ImageFilter.GaussianBlur(1)), np.float32) / 255
        self.n[y0:y1, x0:x1, 0] = .5 - .8 * np.gradient(g, axis=1).clip(-.3, .3); self.n[y0:y1, x0:x1, 1] = .5 + .8 * np.gradient(g, axis=0).clip(-.3, .3)
        self.n[y0:y1, x0:x1, 2] = through

    def solid(self, box, rgb, N=None):
        x0, y0, x1, y1 = box; self.a[y0:y1, x0:x1, :3] = rgb; self.a[y0:y1, x0:x1, 3] = 255; self.n[y0:y1, x0:x1, 2] = 0
        if N is not None:
            self.n[y0:y1, x0:x1, :2] = N[..., :2] * .5 + .5

    def card(self, box, rgba, N, through):
        x0, y0, x1, y1 = box; self.a[y0:y1, x0:x1] = rgba; self.n[y0:y1, x0:x1, :2] = N[..., :2] * .5 + .5; self.n[y0:y1, x0:x1, 2] = through

    def save(self, name, normal=True):
        a = self.a; al = a[..., 3:] / 255; fill = a[..., :3] * (al > .02); have = (al[..., 0] > .02)                     # leaf colour spread under
        for r in (2, 5, 12, 30, 80):                                                                                     # the clear parts: no dark rims far off
            k = lambda m: np.asarray(Image.fromarray(m.clip(0, 255).astype(np.uint8)).filter(ImageFilter.BoxBlur(r)), np.float32)
            w = k(al[..., 0] * 255); c = np.dstack([k(a[..., i] * al[..., 0]) for i in range(3)]); new = ~have & (w > 1); fill[new] = (c / np.maximum(w, 1)[..., None] * 255)[new]; have |= new
        Image.fromarray(np.dstack([fill, a[..., 3]]).clip(0, 255).round().astype(np.uint8), 'RGBA').save(HERE / f'{name}_ALB.png', optimize=True)
        if normal:
            Image.fromarray((self.n * 255).clip(0, 255).round().astype(np.uint8), 'RGB').save(HERE / f'{name}_NML.png', optimize=True)


# ---- shapes: y up, metres, standing on y = 0
def _unit(v):
    v = np.array(v, float); return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-9)


class Mesh:
    """v: x y z, nx ny nz, u v, then the wind weights: how far it moves, up and down, when (0-1)"""
    def __init__(self, size=(2048, 2048)):
        self.v, self.t, self.size = [], [], size

    def uv(self, x, y):
        return x / self.size[0], 1 - y / self.size[1]

    def quad(self, P, N, box, wind=(0, 0, 0), foot=None, flip=False):
        """a leaf card with two faces, each lit from its own side as X-Plane's trees do. P: bottom left, bottom right, top right, top left"""
        x0, y0, x1, y1 = [q + s for q, s in zip(box, (1, 1, -1, -1))]; foot = wind if foot is None else foot
        if flip:
            x0, x1 = x1, x0
        for p, n, (x, y), w in zip(P, N, ((x0, y1), (x1, y1), (x1, y0), (x0, y0)), (foot, foot, wind, wind)):
            self.v.append((*p, *n, *self.uv(x, y), *w))
        k = len(self.v) - 4; self.both((k, k + 2, k + 1), (k, k + 3, k + 2))

    def both(self, *tris):
        self.t += [q for a, b, c in tris for q in ((a, b, c), (a, c, b))]

    def rows(self, R):
        """a skin over rows of equally many vertices, facing outwards; triangles turn clockwise seen from outside, as X-Plane's do"""
        k, m = len(self.v), len(R[0]); self.v += [v for r in R for v in r]
        for i in range(len(R) - 1):
            for s in range(m - 1):
                q = k + i * m + s; self.t += [(q, q + m + 1, q + 1), (q, q + m, q + m + 1)]

    def tube(self, path, radii, vs, sides, box, wind=lambda p: (0, 0, 0)):
        """a round pipe with the picture once round it"""
        path = np.array(path, float); x0, y0, x1, y1 = box; R = []
        for i, (p, r, w) in enumerate(zip(path, radii, vs)):
            d = _unit(path[min(i + 1, len(path) - 1)] - path[max(i - 1, 0)]); a = _unit(np.cross(d, (0, 0, 1) if abs(d[2]) < .9 else (1, 0, 0))); b = np.cross(d, a)
            R.append([(*(p + n * r), *n, *self.uv(x0 + 2 + (x1 - x0 - 4) * s / sides, y1 - 2 - (y1 - y0 - 4) * w), *wind(p))
                      for s in range(sides + 1) for q in [2 * math.pi * s / sides] for n in [a * math.cos(q) + b * math.sin(q)]])
        self.rows(R)


def _cards(m, at, up, size, n, box, rng, centre, wide=1.0, wind=None):
    """n upright cards crossed about the stem direction; normals point out of the plant, so it is lit as one round body"""
    at, up = np.array(at, float), _unit(up); side = _unit(np.cross(up, _unit(rng.normal(size=3)))); fwd = np.cross(up, side)
    for k in range(n):
        q = math.pi * k / n; s = (side * math.cos(q) + fwd * math.sin(q)) * size * wide / 2
        P = [at - s, at + s, at + s + up * size, at - s + up * size]; w0, w1 = (wind(P[0]), wind(P[2])) if wind else ((0, 0, 0),) * 2
        m.quad(P, [_unit(_unit(p - centre) + (0, .35, 0)) for p in P], box, w1, w0, rng.random() < .5)


# ---- the dragon tree
class Wood:
    """limbs as one body: round cones melted together, so a fork swells like grown wood and has no seam"""
    def __init__(self, k):
        self.s, self.k = [], k

    def add(self, path, radii):
        self.s += [(*a, *b, ra, rb) for a, b, ra, rb in zip(path, path[1:], radii, radii[1:])]

    def at(self, P):
        S = np.array(self.s); A, B, ra, rb = S[:, :3], S[:, 3:6], S[:, 6], S[:, 7]; D = B - A; out = []
        for Q in np.array_split(P, max(1, len(P) // 400)):
            t = (((Q[:, None] - A) * D).sum(2) / (D * D).sum(1)).clip(0, 1); d = np.linalg.norm(Q[:, None] - A - t[..., None] * D, axis=2) - (ra + (rb - ra) * t)
            lo = d.min(1, keepdims=True); out.append(lo[:, 0] - self.k * np.log(np.exp(-(d - lo) / self.k).sum(1)))
        return np.concatenate(out)

    def normal(self, P, e=.006):
        return _unit(np.stack([self.at(P + o) - self.at(P - o) for o in np.eye(3) * e], 1))


def _smooth(P, n):
    """a curve through the points, n steps to each stretch"""
    P = np.array(P, float); E = np.vstack([2 * P[0] - P[1], P, 2 * P[-1] - P[-2]]); out = []
    for i in range(1, len(E) - 2):
        a, b, c, d = E[i - 1:i + 3]
        for t in np.linspace(0, 1, n, endpoint=False):
            out.append(.5 * (2 * b + (c - a) * t + (2 * a - 5 * b + 4 * c - d) * t * t + (3 * b - a - 3 * c + d) * t ** 3))
    return np.array(out + [P[-1]])


CROWN = 2.62


def _dome(r):
    """height of the branch tips under the crown, r from its middle"""
    return 4.25 + 1.62 * math.sqrt(max(0, 1 - (r / (CROWN + .05)) ** 2.1))


def _dragon_limbs():
    """[(points, radii, tips it carries)] and the tips [(place, direction)]: nine stems twisted into one trunk, each forking its way to an even crown"""
    rng = np.random.default_rng(12); n = 128; T = []
    for k in range(n):
        r = (CROWN - .42) * math.sqrt((k + .5) / n); a = k * 2.399963 + rng.normal(0, .12); T.append((r * math.cos(a), _dome(r) - .3 + rng.normal(0, .07), r * math.sin(a)))
    T = np.array(T); A = np.arctan2(T[:, 2], T[:, 0]) % (2 * math.pi); R = np.hypot(T[:, 0], T[:, 2]); groups = [(i, 'in') for i in range(3)] + [(i, 'out') for i in range(7)]; paths, ends = [], []
    rad = lambda c: .034 * c ** .46

    def grow(p, came, idx, path, radii):
        """carry the limb on to its tips: the larger half keeps the limb, the other leaves it"""
        while len(idx) > 1:
            Q = T[idx]; c = Q.mean(0); ax = np.linalg.svd(Q - c, full_matrices=False)[2][0]; side = (Q - c) @ ax; cut = np.median(side) + rng.normal(0, .08); a, b = idx[side <= cut], idx[side > cut]
            if not len(a) or not len(b):
                a, b = idx[:1], idx[1:]
            f = .40 if len(idx) > 8 else .46; q = p + (c - (0, .1, 0) - p) * f + rng.normal(0, .035, 3) + came * .12 * np.linalg.norm(c - p); came = _unit(q - p); path.append(q); radii.append(rad(len(idx)))
            a, b = (a, b) if len(a) >= len(b) else (b, a); grow(q, came, b, [p * .25 + q * .75, q], [rad(len(b)) * .8, rad(len(b)) * 1.02]); p, idx = q, a
        path.append(T[idx[0]]); radii.append(.03); paths.append((path, radii)); ends.append((T[idx[0]], _unit(T[idx[0]] - path[-2])))
    twist = 1.7; m = len(groups)
    for g, (i, kind) in enumerate(groups):
        inner = R < CROWN * .42; idx = np.nonzero(inner & (A // (2 * math.pi / 3) == i) if kind == 'in' else ~inner & (((A + .3) % (2 * math.pi)) // (2 * math.pi / 7) == i))[0]
        out = T[idx].mean(0); a1 = math.atan2(out[2], out[0]); path, radii = [], []
        for y, r, w in ((-.25, .62, .16), (.0, .52, .15), (.22, .37, .135), (.55, .275, .12), (1.0, .235, .112), (1.5, .225, .11), (2.0, .25, .112), (2.4, .35, .11)):
            r = r * (.42 if kind == 'in' else 1); a = a1 - twist * (1 - min(1, max(0, y) / 2.4)) + .16 * math.sin(2.6 * y + 2.1 * g); r += .02 * math.sin(2.3 * y + 1.7 * g); path.append(np.array((r * math.cos(a), y, r * math.sin(a)))); radii.append(w * (1 + .12 * math.sin(g * 2.1)))
        grow(path[-1], _unit(path[-1] - path[-2]), idx, path, radii)
    return paths, ends


def dragon_tree():
    """(mesh to 500 m, what is added within 100 m): an umbrella 5.4 m wide on a twisted trunk, 6.3 m tall"""
    rng = np.random.default_rng(3); m, fine = Mesh(), Mesh(); paths, ends = _dragon_limbs(); wood = Wood(.022)
    curves = []
    for P, r in paths:
        C = _smooth(P, 2) if len(P) > 4 else np.array(P); q = np.interp(np.linspace(0, len(P) - 1, len(C)), range(len(P)), r); curves.append((C, q)); wood.add(C, q)
    wind = lambda p: (max(0, (p[1] - 2.4) / 3.9) ** 1.5 * .55, max(0, math.hypot(p[0], p[2]) / CROWN * (p[1] > 2.6)) * .5, (math.atan2(p[2], p[0]) / (2 * math.pi)) % 1)
    ys = np.concatenate([[-.12, .0, .08, .18, .32], np.linspace(.5, 2.5, 12)]); S = 42; x0, y0, x1, y1 = TRUNK; O, D = [], []
    for y in ys:
        for s in range(S + 1):
            q = -2 * math.pi * s / S + .32 * y; O.append((0, y, 0)); D.append((math.cos(q), 0, math.sin(q)))
    O, D = np.array(O, float), np.array(D); t = np.full(len(O), .75)
    for _ in range(60):
        t = (t - wood.at(O + D * t[:, None]) * .7).clip(.02)
    P = O + D * t[:, None]; N = wood.normal(P); m.rows([[(*P[k], *N[k], *m.uv(x0 + 1 + (x1 - x0 - 2) * s / S, y1 - 2 - (y1 - y0 - 4) * max(0, y) / 2.62), *wind(P[k])) for s in range(S + 1) for k in [i * (S + 1) + s]]
                        for i, y in enumerate(ys)])
    top = [(.02 * math.cos(q), 2.56, .02 * math.sin(q), 0, 1, 0, *m.uv(x0 + 1 + (x1 - x0 - 2) * s / S, y0 + 2), *wind((0, 2.56, 0))) for s in range(S + 1) for q in [-2 * math.pi * s / S]]; k = len(m.v) - S - 1
    m.v += top; m.t += [t_ for s in range(S) for q in [k + s] for t_ in ((q, q + S + 2, q + 1), (q, q + S + 1, q + S + 2))]                      # its top, between the limbs
    ring = t.reshape(len(ys), S + 1)[:, :-1]; wide = np.mean([np.roll(ring, k, 1) for k in range(-4, 5)], 0); m.groove = (ys, ((wide - ring) / .035).clip(-.6, 1))   # how deep between the stems
    x0, y0, x1, y1 = LIMB
    for (C, q) in curves:
        k0 = int(np.argmax(C[:, 1] > 2.2)); C, q = C[k0:], q[k0:]; sides = 10 if q[0] > .1 else 5 if q[0] > .045 else 3
        if q.max() < .055 and len(C) > 4:
            C, q = C[[0, len(C) // 2, -1]], q[[0, len(q) // 2, -1]]
        along = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(C, axis=0), axis=1))]); v0 = rng.uniform(0, max(0, .98 - along[-1] / 3.2)); O, D = [], []; b = None
        for i, p in enumerate(C):
            d = _unit(C[min(i + 1, len(C) - 1)] - C[max(i - 1, 0)]); b = np.cross(d, (0, 0, 1) if abs(d[2]) < .9 else (1, 0, 0)) if b is None else b; a = _unit(b - d * (b @ d)); b = a; c = np.cross(d, a)   # carried along: no twist
            for s in range(sides + 1):
                z = 2 * math.pi * s / sides; O.append(p); D.append(a * math.cos(z) + c * math.sin(z))
        O, D = np.array(O), np.array(D); r = np.repeat(q, sides + 1); t = r.copy()
        for _ in range(24):
            t = (t - wood.at(O + D * t[:, None]) * .8).clip(.01, r * 1.7)
        P = O + D * t[:, None]; N = wood.normal(P); inside = (.05 * (1 - (O[:, 1] - 2.25) / .3)).clip(0, .05) if k0 else 0; P = P - N * np.reshape(inside, (-1, 1))
        (m if q.max() > .04 else fine).rows([[(*P[k], *N[k], *m.uv(x0 + 2 + (x1 - x0 - 4) * s / sides, y1 - 2 - (y1 - y0 - 4) * min(1, v0 + along[i] / 3.2)), *wind(P[k])) for s in range(sides + 1) for k in [i * (sides + 1) + s]] for i in range(len(C))])
    centre = np.array((0, 3.1, 0))

    def head(at, up, size, disc, fan, dry=False):
        """a tuft of sword leaves: a cupped star seen from outside, two crossed fans, two more close up"""
        up = _unit(up); side = _unit(np.cross(up, _unit(rng.normal(size=3)))); fwd = np.cross(up, side); c = at + up * size * .12; w = wind(at + up * size)
        E = [c + (side * math.cos(q) + fwd * math.sin(q)) * size * 1.42 + up * size * .34 for q in np.arange(4) * math.pi / 2 + .785]; n = _unit(_unit(at - centre) + up * .5)
        x0, y0, x1, y1 = disc; k = len(m.v); m.v.append((*c, *n, *m.uv((x0 + x1) / 2, (y0 + y1) / 2), *w))
        for p, (x, y) in zip(E, ((x0 + 1, y1 - 1), (x1 - 1, y1 - 1), (x1 - 1, y0 + 1), (x0 + 1, y0 + 1))):
            m.v.append((*p, *_unit(n + _unit(p - c) * .5), *m.uv(x, y), *w))
        m.both(*[(k, k + 1 + j, k + 1 + (j + 1) % 4) for j in range(4)])
        for j in range(4):
            q = math.pi * j / 4 + .3; s = (side * math.cos(q) + fwd * math.sin(q)) * size; lean = np.cross(up, _unit(s)) * size * .25 * (-1) ** j; P = [at - s, at + s, at + s + up * size + lean, at - s + up * size + lean]
            (m if j % 2 == 0 else fine).quad(P, [_unit(_unit(p - centre) + (0, .4, 0)) for p in P], fan, w, wind(at), rng.random() < .5)
    for p, d in ends:
        r = math.hypot(p[0], p[2]); up = _unit(_unit((p[0], 0, p[2])) * (.25 + 1.0 * (r / CROWN) ** 2) + (0, 1, 0) + rng.normal(0, .13, 3)); head(p - up * .03, up, rng.uniform(.43, .52), DISC if rng.random() > .1 else DISC_DRY, FAN)
    for k in range(76):                                            # leaf heads between and under them, in the crown's shade; the rim hangs a little
        rim = k < 26; a = k * 2 * math.pi / 26 + rng.normal(0, .08) if rim else k * 2.399963; r = CROWN - .42 if rim else CROWN - .72 if k < 46 else (CROWN - .8) * math.sqrt((k - 45.5) / 30)
        p = np.array((r * math.cos(a), _dome(r) - (.42 if rim else .78 if k < 46 else .52), r * math.sin(a))); head(p, (math.cos(a) * (1.5 if k < 46 else .5), .15 if rim else -.1 if k < 46 else .8, math.sin(a) * (1.5 if k < 46 else .5)), rng.uniform(.42, .5), DISC if rim and k % 2 else DISC_DRY if rim and k % 5 == 0 else DISC if 26 <= k < 46 and k % 3 else DISC_DARK, FAN_DARK)
    return m, fine


# ---- shrubs
def _bush(seed, height, width, n, size, light, dark, spread, stems, lobes):
    """leaf cards round a dome; lobes: how far single shoots stand out of it or fall short"""
    rng = np.random.default_rng(seed); shoot = [(_unit(np.array((math.cos(b), rng.uniform(.1, 1.3), math.sin(b)))), rng.uniform(-1, 1)) for b in rng.uniform(0, 2 * math.pi, 14)]; m, fine = Mesh(), Mesh(); c = np.array((0, height * .25, 0))
    wind = lambda p: ((max(0, p[1]) / height) ** 1.4 * .6, min(1, math.hypot(p[0], p[2]) / width * 2) * .5, (math.atan2(p[2], p[0]) / (2 * math.pi)) % 1)
    for k in range(stems):
        a = k * 2.399963 + .4; r = width * .5 * rng.uniform(.35, .75); h = height * rng.uniform(.6, .8); q = np.array((math.cos(a) * r, h, math.sin(a) * r)); s = q * (.12, 0, .12)
        m.tube([s - (0, .1, 0), s * .6 + q * (.45, .5, .45), q], [.028, .019, .007], [0, .5, 1], 4, STEM, wind)
    for k in range(n):
        t = (k + .5) / n; a = k * 2.399963; e = math.acos(1 - t * 1.02 if t < .98 else 0); d = np.array((math.sin(e) * math.cos(a), math.cos(e), math.sin(e) * math.sin(a)))
        f = rng.uniform(.3, 1) ** .6 * (1 + lobes * max(-1, min(.45, sum(w * max(0, float(d @ q)) ** 14 for q, w in shoot)))); p = d * (width / 2 - size * .45 * spread, height - size * .8, width / 2 - size * .45 * spread) * f * rng.uniform(.86, 1.08)
        _cards(m if k % 2 == 0 else fine, (p[0], max(-.05, p[1]), p[2]), d * (spread, .4, spread) + (0, .75, 0), size * rng.uniform(.85, 1.15), 2, dark if f < .6 or p[1] < height * .12 else light, rng, c, wind=wind)
    return m, fine


def low_shrub():
    return _bush(11, 1.6, 2.4, 170, .72, SPRIG, SPRIG_DARK, .7, 5, .35)


def leafy_shrub():
    return _bush(12, 2.5, 2.4, 120, .92, LEAFY, LEAFY_DARK, 1.0, 11, .5)


def round_shrub():
    return _bush(14, 2.75, 2.4, 230, .78, OVAL, OVAL_DARK, 1.1, 7, .3)


# ---- the planter: plain objects
def pot(far=False):
    """a round planter 2 m high with its soil (its author uses it at a third of the size)"""
    m = Mesh((512, 512)); prof = [(0, .55), (.1, .6), (1.7, .92), (1.72, 1.0), (2.0, 1.0), (2.0, .86), (1.8, .84)]; s = 8 if far else 20
    m.tube([(0, y + 1e-4 * i, 0) for i, (y, _) in enumerate(prof)], [r for _, r in prof], [i / 6 for i in range(7)], s, POT)
    k = len(m.v); x0, y0, x1, y1 = SOIL
    m.v += [(.84 * math.cos(a), 1.82, .84 * math.sin(a), 0, 1, 0, *m.uv((x0 + x1) / 2 + 60 * math.cos(a), (y0 + y1) / 2 + 60 * math.sin(a))) for a in np.linspace(0, 2 * math.pi, s, endpoint=False)]
    m.t += [(k, k + i, k + i + 1) for i in range(1, s - 1)]; return m


def small_palm(far=False):
    """arching fronds from one foot, 3.4 m high and as wide (used at a third of the size, in the pot)"""
    rng = np.random.default_rng(5); m = Mesh((512, 512)); n, seg = (9, 2) if far else (22, 5); X = FROND
    for k in range(n):
        a = k * 2.399963; rise = 1.5 - .8 * k / n + rng.normal(0, .06); L = rng.uniform(3.0, 3.7); p = np.zeros(3); side = np.array((-math.sin(a), 0, math.cos(a))); row = [p.copy()]
        for i in range(seg):
            e = rise - 1.15 * (i / seg) ** 1.6; p = p + np.array((math.cos(a) * math.cos(e), math.sin(e), math.sin(a) * math.cos(e))) * L / seg; row.append(p)
        for i in range(seg):
            u = [X[0] + (X[2] - X[0]) * (i + j) / seg for j in (0, 1)]; k0 = len(m.v); up = _unit(np.cross(side, row[i + 1] - row[i]) * -1); up = up if up[1] > 0 else -up
            for j in (0, 1):
                for s, w in ((-1, X[1] + 1), (1, X[3] - 1)):
                    m.v.append((*(row[i + j] + side * s * .34), *up, *m.uv(u[j], w)))
            m.both((k0, k0 + 1, k0 + 3), (k0, k0 + 3, k0 + 2))
    return m


def write_obj(name, shape, near, end, texture):
    M = [shape(), shape(True)]; V = [v[:8] for m in M for v in m.v]; I, k = [], 0
    for m in M:
        I.append([i + k for t in m.t for i in t]); k += len(m.v)
    flat = I[0] + I[1]
    with open(HERE / f'{name}.obj', 'w', newline='\n') as f:
        f.write(f'I\n800\nOBJ\n\nTEXTURE {texture}\n\nPOINT_COUNTS {len(V)} 0 0 {len(flat)}\n\n')
        for v in V:
            f.write('VT ' + ' '.join(f'{q:.4f}' for q in v) + '\n')
        for i in range(0, len(flat) - len(flat) % 10, 10):
            f.write('IDX10 ' + ' '.join(map(str, flat[i:i + 10])) + '\n')
        for i in flat[len(flat) - len(flat) % 10:]:
            f.write(f'IDX {i}\n')
        at = 0
        for d0, d1, idx in ((0, near, I[0]), (near, end, I[1])):
            f.write(f'\nATTR_LOD {d0} {d1}\nATTR_no_blend 0.4\nATTR_shiny_rat 0\nTRIS {at} {len(idx)}\n'); at += len(idx)


# ---- forests
def _frame(M):
    """metres to each side and up that hold the whole plant"""
    V = np.concatenate([[v[:3] for v in m.v] for m in M]); return float(np.abs(V[:, 0]).max()) * 1.01, float(V[:, 1].max()) * 1.005


def photograph(M, sheet, box):
    """a plant seen from the side, without light, into its billboard's box: colour, normal, translucency"""
    half, top = _frame(M)
    w, h = (box[2] - box[0]) * 2, (box[3] - box[1]) * 2; Z = np.full((h, w), -1e9, np.float32); C = np.zeros((h, w, 4), np.float32); N = np.zeros((h, w, 3), np.float32); T = np.zeros((h, w), np.float32)
    H, W = sheet.a.shape[:2]
    for m in M:
        V = np.array(m.v); X, Y = (V[:, 0] + half) / (2 * half) * w, (top - V[:, 1]) / top * h
        for t in np.array(m.t):
            x, y = X[t], Y[t]; area = (x[1] - x[0]) * (y[2] - y[0]) - (x[2] - x[0]) * (y[1] - y[0])
            x0, x1, y0, y1 = max(0, int(x.min())), min(w - 1, int(x.max()) + 1), max(0, int(y.min())), min(h - 1, int(y.max()) + 1)
            if area <= 1e-6 or x1 < x0 or y1 < y0:                                                                     # one face of each leaf is enough
                continue
            gx, gy = np.meshgrid(np.arange(x0, x1 + 1) + .5, np.arange(y0, y1 + 1) + .5)
            b = ((x[2] - x[1]) * (gy - y[1]) - (y[2] - y[1]) * (gx - x[1])) / area; c = ((x[0] - x[2]) * (gy - y[2]) - (y[0] - y[2]) * (gx - x[2])) / area; B = np.stack([b, c, 1 - b - c], 2)
            q = B @ V[t]; tx = (q[..., 6] * W).astype(int).clip(0, W - 1); ty = ((1 - q[..., 7]) * H).astype(int).clip(0, H - 1); col = sheet.a[ty, tx]; z = Z[y0:y1 + 1, x0:x1 + 1]
            ok = (B.min(2) >= -1e-4) & (q[..., 2] > z) & (col[..., 3] > 110)
            if ok.any():
                nn = q[..., 3:6]; nn = nn * np.sign(nn[..., 2:3] + 1e-6) if sheet.n[ty[ok][0], tx[ok][0], 2] < .5 else nn; dn = sheet.n[ty, tx, :2] - .5
                z[ok] = q[..., 2][ok]; C[y0:y1 + 1, x0:x1 + 1][ok] = col[ok]; e = nn.copy(); e[..., :2] += dn; N[y0:y1 + 1, x0:x1 + 1][ok] = e[ok]; T[y0:y1 + 1, x0:x1 + 1][ok] = sheet.n[ty, tx, 2][ok]
    a = (C[..., 3] > 0).astype(np.float32); C[..., :3] *= (.62 + .38 * ((Z - Z[a > 0].min()) / (Z[a > 0].max() - Z[a > 0].min() + 1e-6)).clip(0, 1) ** .7)[..., None]       # its depth is lost on a flat card
    half_ = lambda q: q.reshape(h // 2, 2, w // 2, 2, -1).mean((1, 3)); A = half_(a); s = np.maximum(A, 1e-3); n = _unit(half_(N * a[..., None]) / s + (0, 0, .15)); n[A[..., 0] == 0] = (0, 0, 1)
    sheet.card(box, np.dstack([half_(C[..., :3] * a[..., None]) / s, (A * 255 * 1.15).clip(0, 255)]), n, (half_(T * a) / s)[..., 0])


def write_forest(name, tex, M, box, bend, seasons, size=(2048, 2048), far=9000):
    """NAME.for; with seasons NAME_spr.for and so on, each fading into the next one's colours"""
    def shader(n, s):
        t = f'{tex}_{s}' if s else tex; L = [f'SHADER_{n}D', f'\tTEXTURE {t}_ALB.png']
        if s:
            L.append(f'\tSEASONAL {tex}_{SEASONS[(SEASONS.index(s) + 1) % 4]}_ALB.png')
        return L + [f'\tTEXTURE_NORMAL 1 {tex}_NML.png', '\tBLEND_HASH 0.5', '\tSUPER_ROUGHNESS 1.0', '\tNORMAL_TRANSLUCENCY', '']
    x0, y0, x1, y1 = box; w = size[0]; body = []; top = round(_frame(M)[1], 2)
    for m, tag, end in zip(M, ('3D', 'near'), (500, 100)):
        flat = [i for t in m.t for i in t]; body.append(f'MESH {tag}_{name} 0 {end} {len(m.v)} {len(flat)} {bend[0]} {bend[1]} 10.0')
        body += ['VERTEX ' + ' '.join(f'{q:.4f}' for q in v) for v in m.v] + ['IDX ' + ' '.join(map(str, flat[i:i + 10])) for i in range(0, len(flat), 10)] + ['']
    for s in seasons or (None,):
        head = ['A', '1200', 'FOREST', ''] + shader(2, s) + shader(3, s) + [f'LOD {far}', f'SCALE_X {w}', f'SCALE_Y {size[1]}', 'SPACING 8 8', 'RANDOM 0 0', '']
        tree = ['#TREE s t w h offset percent min_height max_height quads layer name', f'TREE {x0} {size[1] - y1} {x1 - x0} {y1 - y0} {(x1 - x0) // 2} 100 {top} {top} 1 0 {name}', f'MESH_3D 3D_{name}', f'MESH_3D near_{name}', '', 'SKIP_SURFACE water']
        (HERE / (f'{name}_{s}.for' if s else f'{name}.for')).write_text('\n'.join(head + body + tree) + '\n', encoding='utf-8', newline='\n')
    print(name, 'triangles to 500 m', len(M[0].t), ', more within 100 m', len(M[1].t))


def draw_tree():
    rng = np.random.default_rng(7); S = Sheet(2048, 2048); S.solid(TRUNK, *_bark(rng, TRUNK, 13, (2.4, 2.62))); S.solid(LIMB, *_bark(rng, LIMB, 6, (.8, 3.2)))
    S.a[TRUNK[1]:TRUNK[3], TRUNK[0]:TRUNK[2], :3] *= np.interp(np.arange(1024), (0, 850, 1024), (1, .95, .72))[:, None, None]           # damp and dirt at the foot
    for box, im in ((FAN, _fan(rng, 1)), (FAN_DARK, _fan(rng, .55)), (DISC, _disc(rng, 1)), (DISC_DARK, _disc(rng, .55)), (DISC_DRY, _disc(rng, .9, .35))):
        S.leaf(box, im)
    M = dragon_tree(); ys, g = M[0].groove; H, W = TRUNK[3] - TRUNK[1], TRUNK[2] - TRUNK[0]; up = (H - np.arange(H)) / H * 2.62
    g = np.stack([np.interp(up, ys, g[:, k]) for k in range(g.shape[1])], 1); g = np.stack([np.interp(np.arange(W) / W * g.shape[1], range(g.shape[1] + 1), [*r, r[0]]) for r in g])
    S.a[TRUNK[1]:TRUNK[3], TRUNK[0]:TRUNK[2], :3] *= (1 - .55 * g.clip(0, 1) + .22 * (-g).clip(0, 1))[..., None]                      # dark between the grown-together stems
    photograph(M, S, TREE_CARD); S.save('dragon_tree'); write_forest('dragon_tree', 'dragon_tree', M, TREE_CARD, (1.4, .5), ())


def _shrubs():
    return (('low_shrub', low_shrub(), LOW_CARD, (2.0, .5)), ('leafy_shrub', leafy_shrub(), LEAFY_CARD, (2.0, .6)), ('round_shrub', round_shrub(), ROUND_CARD, (1.9, .5)))


def _season(s):
    """the shrubs' sheet of one season: the same numbers each time, so a leaf keeps its place and only its colour turns"""
    S = Sheet(2048, 2048); S.solid(STEM, *_bark(np.random.default_rng(4), STEM, 3, (.12, 1.4)))
    for i, (box, draw) in enumerate(((SPRIG, lambda r, k: _sprig(r, k, s)), (LEAFY, lambda r, k: _branch(r, k, s, LEAFY, .068, .56, (76, 95, 42), True)), (OVAL, lambda r, k: _branch(r, k, s, OVAL, .055, .72, (66, 84, 40), False)))):
        S.leaf(box, draw(np.random.default_rng(20 + i), 1)); dark = (box[0] + 512, box[1], box[2] + 512, box[3]); S.leaf(dark, draw(np.random.default_rng(30 + i), .55))
    for _, M, box, _b in _shrubs():
        photograph(M, S, box)
    S.save(f'shrubs_{s}', False)
    if s == 'sum':
        Image.fromarray((S.n * 255).clip(0, 255).round().astype(np.uint8), 'RGB').save(HERE / 'shrubs_NML.png', optimize=True)


def draw_shrubs():
    with ProcessPoolExecutor(4) as pool:
        list(pool.map(_season, SEASONS))
    for name, M, box, bend in _shrubs():
        write_forest(name, 'shrubs', M, box, bend, SEASONS, far=5000)


def draw_planter():
    rng = np.random.default_rng(7); P = Sheet(512, 512); P.leaf(FROND, _frond(rng)); flat = lambda box, c, f, k: np.array(c)[None, None] * (1 + k * _noise(rng, (box[3] - box[1], box[2] - box[0]), f, f))[..., None]
    P.solid(POT, flat(POT, (178, 172, 160), 20, .035)); P.solid(SOIL, flat(SOIL, (88, 64, 46), 60, .15)); P.save('planter', False)
    write_obj('plant_pot', pot, 60, 500, 'planter_ALB.png'); write_obj('plant_small_palm', small_palm, 60, 600, 'planter_ALB.png')


if __name__ == '__main__':
    draw_tree(); draw_shrubs(); draw_planter()
