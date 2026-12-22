"""Draws our own plants for MSFS stock ones X-Plane has nothing like (shizumaat/msfs2xp fork, MIT): python data/plants/make_plants.py

Everything is original: the texture is drawn here, the shapes are built here. Sizes are MSFS's at scale 1, worked out from where KMRY's author put
them beside Del Monte Aviation and a picture of that place (owner, 2026-12-22). Each plant has a near and a far version (ATTR_LOD)."""
import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

HERE, SIDE, SS, TEXTURE = Path(__file__).parent, 1024, 3, 'msfs2xp_plants.png'
# atlas boxes in pixels: x0, y0, x1, y1 from the top left
FAN, FAN_DARK, DISC, BARK = (0, 0, 512, 256), (0, 256, 512, 512), (512, 0, 768, 256), (768, 0, 1024, 512)
SPRIG, SPRIG_DARK, LEAFY, LEAFY_DARK = (512, 256, 768, 512), (0, 512, 256, 768), (256, 512, 512, 768), (512, 512, 768, 768)
FROND, POT, SOIL, LEAFY_MID = (0, 768, 512, 896), (768, 512, 1024, 768), (512, 896, 640, 1024), (640, 768, 896, 1024)


# ---- the texture
def _shade(c, k):
    return tuple(int(min(255, max(0, v * k))) for v in c)


def _blade(d, x, y, a, length, width, colour, belly=.35):
    """one tapering leaf from (x, y) towards angle a, lit on one half"""
    ex, ey = x + math.cos(a) * length, y - math.sin(a) * length; nx, ny = math.sin(a) * width / 2, math.cos(a) * width / 2
    mx, my = x + math.cos(a) * length * belly, y - math.sin(a) * length * belly
    d.polygon([(x - nx * .6, y - ny * .6), (mx - nx, my - ny), (ex, ey), (mx, my), (x, y)], fill=_shade(colour, 1.14) + (255,))
    d.polygon([(x + nx * .6, y + ny * .6), (mx + nx, my + ny), (ex, ey), (mx, my), (x, y)], fill=_shade(colour, .82) + (255,))


def _sheet(box):
    im = Image.new('RGBA', ((box[2] - box[0]) * SS, (box[3] - box[1]) * SS), (0, 0, 0, 0)); return im, ImageDraw.Draw(im)


def _fan(rng, k):
    im, d = _sheet(FAN); w, h = im.size
    for layer in range(3):
        for a in np.linspace(.03, math.pi - .03, 26) + rng.normal(0, .05, 26):
            c = np.array((96, 116, 50)) * (.62 + .19 * layer) * k * rng.uniform(.85, 1.12)
            _blade(d, w / 2 + rng.normal(0, w * .012), h * .985, a, h * rng.uniform(.74, .95) * (1 - .1 * layer), w * .021, tuple(c))
    return im


def _disc(rng):
    im, d = _sheet(DISC); w, h = im.size
    for layer in range(3):
        for a in np.linspace(0, 2 * math.pi, 34, endpoint=False) + rng.normal(0, .06, 34):
            c = np.array((100, 120, 52)) * (.66 + .19 * layer) * rng.uniform(.85, 1.12)
            _blade(d, w / 2, h / 2, a, w * rng.uniform(.38, .48) * (1 - .2 * layer), w * .034, tuple(c))
    return im


def _sprig(rng, k):
    """rosemary-like: thin upright stems thick with needles"""
    im, d = _sheet(SPRIG); w, h = im.size
    for _ in range(26):
        x = w * rng.uniform(.3, .7); lean = (x / w - .5) * 1.5 + rng.normal(0, .1); L = h * rng.uniform(.6, .96); tone = rng.uniform(.75, 1.15) * k
        for t in np.linspace(.04, 1, 46):
            px, py = x + lean * L * t * .55, h * .99 - L * t * math.cos(lean * .5)
            for s in (-1, 1):
                _blade(d, px, py, math.pi / 2 - lean * .6 + s * rng.uniform(.35, .85), h * .062 * (1.1 - .45 * t), h * .0115,
                       tuple(np.array((88, 92, 46)) * tone * (.7 + .4 * t) * rng.uniform(.85, 1.15)))
    return im


def _leafy(rng, k):
    """a branch of small oval leaves"""
    im, d = _sheet(LEAFY); w, h = im.size
    for _ in range(9):
        a0 = rng.normal(math.pi / 2, .38); L = h * rng.uniform(.6, .93); x, y = w / 2 + rng.normal(0, w * .05), h * .99
        d.line([(x, y), (x + math.cos(a0) * L * .95, y - math.sin(a0) * L * .95)], fill=(74, 60, 40, 255), width=max(2, w // 130))
        for t in np.linspace(.12, 1, 11):
            for s in (-1, 1):
                a = a0 + s * rng.uniform(.4, 1.1); l = h * rng.uniform(.09, .125)
                c = np.array((84, 104, 42)) * k * (.68 + .42 * t) * rng.uniform(.8, 1.2)
                _blade(d, x + math.cos(a0) * L * t, y - math.sin(a0) * L * t, a, l, l * .55, tuple(c), .5)
    return im


def _frond(rng):
    im, d = _sheet(FROND); w, h = im.size
    for t in np.linspace(.08, .97, 60):
        for s in (-1, 1):
            _blade(d, w * t, h / 2, s * rng.uniform(.75, .95) * (1 - .45 * t), h * .62 * math.sin(math.pi * min(1, .22 + t * .72)) ** .7, h * .05,
                   tuple(np.array((104, 122, 56)) * rng.uniform(.8, 1.15)))
    d.line([(0, h / 2), (w * .97, h / 2)], fill=(134, 138, 78, 255), width=h // 34)
    return im


def _noise(rng, shape, fy, fx):
    ky, kx = np.meshgrid(np.fft.fftfreq(shape[0], 1 / shape[0]), np.fft.fftfreq(shape[1], 1 / shape[1]), indexing='ij')
    a = np.fft.ifft2(np.fft.fft2(rng.standard_normal(shape)) * np.exp(-(ky / fy) ** 2 - (kx / fx) ** 2)).real; return (a - a.mean()) / a.std()


def _solid(rng, box, colour, fy, fx, much):
    s = (box[3] - box[1], box[2] - box[0]); n = _noise(rng, s, fy, fx) * .7 + _noise(rng, s, fy * 4, fx * 3) * .4
    return np.array(colour)[None, None] * (1 + much * n)[..., None]


def texture():
    rng = np.random.default_rng(7); A = Image.new('RGBA', (SIDE, SIDE), (0, 0, 0, 0))
    for box, im in ((FAN, _fan(rng, 1)), (FAN_DARK, _fan(rng, .5)), (DISC, _disc(rng)), (SPRIG, _sprig(rng, 1)), (SPRIG_DARK, _sprig(rng, .55)),
                    (LEAFY, _leafy(rng, 1)), (LEAFY_DARK, _leafy(rng, .5)), (LEAFY_MID, _leafy(rng, .72)), (FROND, _frond(rng))):
        A.paste(im.resize((box[2] - box[0], box[3] - box[1]), Image.LANCZOS), box[:2])
    a = np.asarray(A).astype(float); rgb, al = a[..., :3], a[..., 3:] / 255; wide, near = rgb * al, al         # leaf colour spread under the clear
    fill = rgb * al
    for r in (2, 5, 12, 30):                                                                                # parts, so far mips have no dark rim
        g = lambda m: np.dstack([np.asarray(Image.fromarray((m[..., i] * (255 / top)).clip(0, 255).astype(np.uint8)).filter(ImageFilter.BoxBlur(r)), float) * top / 255
                                 for i in range(m.shape[2]) for top in [max(1, m.max())]])
        c, w = g(wide), g(near); fill = np.where(al > .02, rgb, np.where((w > 1e-3) & (fill.sum(2, keepdims=True) < 1), c / np.maximum(w, 1e-3), fill))
    a[..., :3] = fill
    bark = _solid(rng, BARK, (118, 98, 76), 4, 18, .2); h = bark.shape[0]; up = np.linspace(1, 0, h)[:, None, None]              # row 0 is the top
    bark *= np.where(up < .5, 1, 1 - 1.15 * (up - .5))
    for box, part in ((BARK, bark), (POT, _solid(rng, POT, (178, 172, 160), 9, 9, .035)), (SOIL, _solid(rng, SOIL, (88, 64, 46), 30, 30, .15))):
        a[box[1]:box[3], box[0]:box[2], :3] = part; a[box[1]:box[3], box[0]:box[2], 3] = 255
    Image.fromarray(a.clip(0, 255).round().astype(np.uint8), 'RGBA').save(HERE / TEXTURE, optimize=True)


# ---- shapes: y up, metres, standing on y = 0
class Mesh:
    def __init__(self):
        self.v, self.t = [], []

    def quad(self, P, N, box, flip=False):
        """a leaf card, both sides lit alike. P: bottom left, bottom right, top right, top left"""
        x0, y0, x1, y1 = [q + s for q, s in zip(box, (1, 1, -1, -1))]; k = len(self.v)
        if flip:
            x0, x1 = x1, x0
        for p, n, (u, w) in zip(P, N, ((x0, y1), (x1, y1), (x1, y0), (x0, y0))):
            self.v.append((*p, *n, u / SIDE, 1 - w / SIDE))
        self.both((k, k + 2, k + 1), (k, k + 3, k + 2))

    def both(self, *tris):
        self.t += [q for a, b, c in tris for q in ((a, b, c), (a, c, b))]

    def tube(self, path, radii, vs, sides=8, twist=0.0, lobes=0.0, box=BARK):
        path = np.array(path, float); k = len(self.v); x0, y0, x1, y1 = box
        for i, (p, r, w) in enumerate(zip(path, radii, vs)):
            d = path[min(i + 1, len(path) - 1)] - path[max(i - 1, 0)]; d /= np.linalg.norm(d); a = np.cross(d, (0, 0, 1) if abs(d[2]) < .9 else (1, 0, 0))
            a /= np.linalg.norm(a); b = np.cross(d, a)
            for s in range(sides + 1):
                q = 2 * math.pi * s / sides + twist * i; n = a * math.cos(q) + b * math.sin(q); rr = r * (1 + lobes * math.cos(4 * (q - twist * i)))
                self.v.append((*(p + n * rr), *n, (x0 + 2 + (x1 - x0 - 4) * abs(2 * s / sides - 1)) / SIDE, 1 - (y1 - 2 - (y1 - y0 - 4) * w) / SIDE))
        for i in range(len(path) - 1):
            for s in range(sides):
                q = k + i * (sides + 1) + s; self.t += [(q, q + sides + 2, q + 1), (q, q + sides + 1, q + sides + 2)]


def _unit(v):
    v = np.array(v, float); return v / max(np.linalg.norm(v), 1e-9)


def _cards(m, at, up, size, n, box, rng, centre, wide=1.0):
    """n upright cards crossed about the stem direction; normals point out of the plant, so it is lit as one round body"""
    at, up = np.array(at, float), _unit(up); side = _unit(np.cross(up, _unit(rng.normal(size=3)))); fwd = np.cross(up, side)
    for k in range(n):
        q = math.pi * k / n; s = (side * math.cos(q) + fwd * math.sin(q)) * size * wide / 2
        P = [at - s, at + s, at + s + up * size, at - s + up * size]; m.quad(P, [_unit(_unit(p - centre) + (0, .35, 0)) for p in P], box, rng.random() < .5)


def dragon_tree(far=False):
    """an umbrella 5.6 m wide on a twisted trunk, 6.3 m tall"""
    rng = np.random.default_rng(3); m = Mesh(); H = 5.75; tall = 4.9; ys = [0, .12, .4, .9, 1.6, 2.2, 2.75]; sides = 5 if far else 12
    m.tube([(.05 * math.sin(y * 2), y - (.15 if y == 0 else 0), .05 * math.cos(y * 1.7)) for y in ys], [.88, .74, .58, .5, .46, .43, .22], [y / tall for y in ys],
           sides, .22, 0 if far else .09)
    tips = []
    for k in range(7):                                             # great limbs, then two forkings
        a = 2 * math.pi * k / 7 + rng.normal(0, .12); reach = rng.uniform(1.15, 1.4) if k % 7 else .3; p0 = np.array((math.cos(a) * .22, 1.95, math.sin(a) * .22))
        p2 = np.array((math.cos(a) * reach, 3.65 + (.35 if reach < 1 else 0), math.sin(a) * reach)); p1 = p0 * .42 + p2 * .58 + (-math.cos(a) * reach * .16, -.05, -math.sin(a) * reach * .16)
        m.tube([p0, p1, p2], [.27, .22, .16], [p[1] / tall for p in (p0, p1, p2)], 4 if far else 8)
        for j in (-1, 1):
            b = a + j * rng.uniform(.2, .34); r2 = reach + rng.uniform(.5, .75) * (1 if j > 0 else .55); q = np.array((math.cos(b) * r2, 4.2 + .1 * rng.random(), math.sin(b) * r2))
            m.tube([p2, (p2 + q) / 2 + (0, -.05, 0), q], [.15, .12, .1], [min(1, p[1] / tall) for p in (p2, (p2 + q) / 2, q)], 3 if far else 6)
            for i in (() if far else (-1, 1)):
                c = b + i * rng.uniform(.1, .2); r3 = r2 + rng.uniform(.1, .4); w = np.array((math.cos(c) * r3, 4.62, math.sin(c) * r3)); m.tube([q, w], [.08, .05], [.92, 1], 5)
    centre = np.array((0, 2.9, 0)); R, n = 2.5, 60 if far else 330
    for k in range(n):                                             # leaf heads evenly over a flattened dome
        r = R * math.sqrt((k + .5) / n); a = k * 2.399963 + rng.normal(0, .1); y = H - 1.3 + .62 * math.sqrt(max(0, 1 - (r / R) ** 2.4)) + rng.normal(0, .06)
        p = np.array((r * math.cos(a), y - .12, r * math.sin(a))); up = _unit((p[0] * .5, 1.0 - .28 * (r / R) ** 3, p[2] * .5)); s = rng.uniform(.5, .62) * (1.9 if far else 1)
        _cards(m, p, up, s, 2, FAN, rng, centre, 2.0)
        if not far:
            e = _unit(np.cross(up, (.3, .1, 1))) * s * .85; f = np.cross(up, e); c = p + up * s * .3; m.quad([c - e - f, c + e - f, c + e + f, c - e + f], [up] * 4, DISC)
    for k in range(20 if far else 90):                             # the shaded leaves under the rim
        r = R * math.sqrt((k + .5) / (20 if far else 90)) * .97; a = k * 2.399963 + .7
        _cards(m, (r * math.cos(a), H - 1.5 + .35 * (1 - (r / R) ** 2), r * math.sin(a)), (math.cos(a) * .9, .35, math.sin(a) * .9), .55 * (1.7 if far else 1), 2, FAN_DARK, rng, centre, 2.0)
    return m


def _bush(seed, height, width, n, size, light, dark, far, spread):
    rng = np.random.default_rng(seed); m = Mesh(); n = n // 5 if far else n; size = size * (1.75 if far else 1); c = np.array((0, height * .25, 0))
    for k in range(n):
        t = (k + .5) / n; a = k * 2.399963; e = math.acos(1 - t * 1.02 if t < .98 else 0); d = np.array((math.sin(e) * math.cos(a), math.cos(e), math.sin(e) * math.sin(a)))
        f = rng.uniform(.3, 1) ** .6; p = d * (width / 2 - size * .45 * spread, height - size * .8, width / 2 - size * .45 * spread) * f * rng.uniform(.88, 1.06)
        _cards(m, (p[0], max(-.05, p[1]), p[2]), d * (spread, .4, spread) + (0, .75, 0), size * rng.uniform(.85, 1.15), 2, dark if f < .62 or p[1] < height * .12 else light, rng, c)
    return m


def low_shrub(far=False):
    return _bush(11, 1.6, 2.4, 170, .72, SPRIG, SPRIG_DARK, far, .7)


def leafy_shrub(far=False):
    return _bush(12, 2.5, 2.4, 260, .74, LEAFY, LEAFY_DARK, far, 1.0)


def round_shrub(far=False):
    return _bush(14, 2.75, 2.4, 300, .7, LEAFY_MID, LEAFY_DARK, far, 1.1)


def pot(far=False):
    """a round planter 2 m high with its soil (its author uses it at a third of the size)"""
    m = Mesh(); prof = [(0, .55), (.1, .6), (1.7, .92), (1.72, 1.0), (2.0, 1.0), (2.0, .86), (1.8, .84)]; s = 8 if far else 20
    m.tube([(0, y + 1e-4 * i, 0) for i, (y, _) in enumerate(prof)], [r for _, r in prof], [i / 6 for i in range(7)], s, box=POT)
    k = len(m.v); x0, y0, x1, y1 = SOIL; m.v += [(.84 * math.cos(a), 1.82, .84 * math.sin(a), 0, 1, 0, ((x0 + x1) / 2 + 60 * math.cos(a)) / SIDE, 1 - ((y0 + y1) / 2 + 60 * math.sin(a)) / SIDE)
                                                for a in np.linspace(0, 2 * math.pi, s, endpoint=False)]
    m.t += [(k, k + i, k + i + 1) for i in range(1, s - 1)]; return m


def small_palm(far=False):
    """arching fronds from one foot, 3.4 m high and as wide (used at a third of the size, in the pot)"""
    rng = np.random.default_rng(5); m = Mesh(); n, seg = (9, 2) if far else (22, 5); X = FROND
    for k in range(n):
        a = k * 2.399963; rise = 1.5 - .8 * k / n + rng.normal(0, .06); L = rng.uniform(3.0, 3.7); p = np.zeros(3); side = np.array((-math.sin(a), 0, math.cos(a))); row = [p.copy()]
        for i in range(seg):
            e = rise - 1.15 * (i / seg) ** 1.6; p = p + np.array((math.cos(a) * math.cos(e), math.sin(e), math.sin(a) * math.cos(e))) * L / seg; row.append(p)
        for i in range(seg):
            u = [X[0] + (X[2] - X[0]) * (i + j) / seg for j in (0, 1)]; k0 = len(m.v); up = _unit(np.cross(side, row[i + 1] - row[i]) * -1); up = up if up[1] > 0 else -up
            for j in (0, 1):
                for s, w in ((-1, X[1] + 1), (1, X[3] - 1)):
                    m.v.append((*(row[i + j] + side * s * .34), *up, u[j] / SIDE, 1 - w / SIDE))
            m.both((k0, k0 + 1, k0 + 3), (k0, k0 + 3, k0 + 2))
    return m


# name: (shape, metres the near version is drawn to, metres the far one is drawn to)
PLANTS = {'plant_dragon_tree': (dragon_tree, 160, 2500), 'plant_low_shrub': (low_shrub, 60, 900), 'plant_leafy_shrub': (leafy_shrub, 80, 1200),
          'plant_round_shrub': (round_shrub, 80, 1200),
          'plant_pot': (pot, 60, 500), 'plant_small_palm': (small_palm, 60, 600)}


def write(name):
    shape, near, end = PLANTS[name]; M = [shape(), shape(True)]; V = [v for m in M for v in m.v]; I, k = [], 0
    for m in M:
        I.append([i + k for t in m.t for i in t]); k += len(m.v)
    flat = I[0] + I[1]
    with open(HERE / f'{name}.obj', 'w', newline='\n') as f:
        f.write(f'I\n800\nOBJ\n\nTEXTURE {TEXTURE}\n\nPOINT_COUNTS {len(V)} 0 0 {len(flat)}\n\n')
        for v in V:
            f.write('VT ' + ' '.join(f'{q:.4f}' for q in v) + '\n')
        for i in range(0, len(flat) - len(flat) % 10, 10):
            f.write('IDX10 ' + ' '.join(map(str, flat[i:i + 10])) + '\n')
        for i in flat[len(flat) - len(flat) % 10:]:
            f.write(f'IDX {i}\n')
        at = 0
        for d0, d1, idx in ((0, near, I[0]), (near, end, I[1])):
            f.write(f'\nATTR_LOD {d0} {d1}\nATTR_no_blend 0.4\nATTR_shiny_rat 0\nTRIS {at} {len(idx)}\n'); at += len(idx)
    print(name, 'triangles near, far:', len(I[0]) // 3, len(I[1]) // 3, 'top %.2f m' % max(v[1] for v in V))


if __name__ == '__main__':
    texture()
    for plant in PLANTS:
        write(plant)
