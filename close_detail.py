"""X-Plane's close-up detail on big walls and roofs (shizumaat fork, owner 2026-12-19).

A package's wall texture often holds under 50 pixels a metre (85 % of the big surfaces at ESSA, 88 % at KPDX) and blurs when you stand
by it. X-Plane 12.1 lays a fine grey pattern over an object's texture in the shader (DECAL_PARAMS, as its own hangars and terminals
do), which keeps the author's colours: mid-grey leaves them as they are. Each object's scale comes from how many metres its
texture covers, so the grain is the same size everywhere."""
import functools
import re

import numpy as np
from PIL import Image

import finish_pool
import obj_numbers

NAME, SIDE, TILE_M = 'xpab_close_detail.png', 1024, 2.5
STRENGTH = 0.7                               # what X-Plane's own hangar walls use
SHARP_PX_M, LEAST_M2, LEAST_SIZE_M = 150, 50, 10
UNEVEN = 6                                   # a texture stretched this much more in places would show it
SKIP_RE = re.compile(r'(^|_)(interior|aircraft|plane|boeing|airbus|[ab]7\d7|a3\d\d|tree|grass|bush|people|human|pax|car|bus|truck|van|vehicle)'
                     r's?\d*(_|\.|$)', re.I)


def grain():
    """a tiling grey pattern: fine grain with soft blotches, mean 127.5, about as strong as X-Plane's plaster"""
    rng = np.random.default_rng(12); f = np.hypot(np.fft.fftfreq(SIDE)[:, None], np.fft.fftfreq(SIDE)[None]) * SIDE
    out = np.zeros((SIDE, SIDE))
    for centre, share in ((6, .35), (60, .45), (260, .6)):                          # repeats over the tile
        n = np.fft.ifft2(np.fft.fft2(rng.standard_normal((SIDE, SIDE))) * np.exp(-((f - centre) / (centre * .5)) ** 2)).real
        out += share * n / n.std()
    return Image.fromarray((127.5 + 8 * out / out.std()).round().clip(0, 255).astype(np.uint8), 'L')


def scale_of(lines, width):
    """detail repeats per repeat of the object's texture, or None where it's sharp, small or too unevenly mapped"""
    text = '\n'.join(lines); V = obj_numbers.vt(text); I = obj_numbers.idx(text)
    if len(V) == 0 or len(I) < 3 or np.linalg.norm(np.ptp(V[:, :3], 0)) < LEAST_SIZE_M:
        return None
    T = V[I[:len(I) // 3 * 3].reshape(-1, 3)]; a, b = T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]
    m2 = np.linalg.norm(np.cross(a[:, :3], b[:, :3]), axis=1) / 2; uv = np.abs(a[:, 6] * b[:, 7] - a[:, 7] * b[:, 6]) / 2
    ok = (uv > 1e-9) & (m2 > 1e-6); m2, uv = m2[ok], uv[ok]
    if m2.sum() < LEAST_M2:
        return None
    m = np.sqrt(m2 / uv); order = np.argsort(m); share = np.cumsum(m2[order]) / m2.sum()
    lo, mid, hi = (m[order][min(np.searchsorted(share, q), len(m) - 1)] for q in (.1, .5, .9))
    return None if width / mid >= SHARP_PX_M or hi / lo > UNEVEN else max(1, mid / TILE_M)


@functools.lru_cache(maxsize=None)
def _width(f):
    try:
        with Image.open(f) as im:
            return im.width
    except OSError:
        return None


def _detail(p, tex):
    """1 if this object got the detail"""
    L = p.read_text(errors='replace').splitlines()
    # 0.5: an opaque material; a cut-out one (fence, leaves) is written with three decimals
    if 'ATTR_no_blend 0.5' not in L or any(l.startswith(('ATTR_draped', 'ATTR_blend', 'ATTR_light_level', 'ANIM_begin',
                                                         'GLOBAL_luminance')) or NAME in l for l in L) \
            or sum(l.startswith('DECAL') for l in L) > 1:          # X-Plane has room for two
        return 0
    t = next((i for i, l in enumerate(L) if l.startswith('TEXTURE ') and len(l.split()) > 1), None)
    if t is None:
        return 0
    width = _width(tex / L[t].split()[1].split('/')[-1]); s = scale_of(L, width) if width else None
    if s:
        at = next(i for i, l in enumerate(L) if l.startswith('POINT_COUNTS'))
        L.insert(at, f"DECAL_PARAMS {s:.2f} 0 0 0 0 0 0 0 0 0 0 0 0 {STRENGTH} ../textures/{NAME}")
        p.write_text('\n'.join(L) + '\n')
    return int(bool(s))


def apply(pack, log=lambda m, lvl='info': print(m)):
    """number of objects given the detail"""
    tex = pack / 'textures'
    n = sum(finish_pool.each(_detail, [(p, tex) for p in sorted((pack / 'objects').glob('*.obj'))
                                       if '_FAR_' not in p.name and not SKIP_RE.search(p.name)]))
    if n:
        grain().save(tex / NAME)
        log(f"Close-up detail: {n} big wall and roof part(s) with a coarse texture given X-Plane's fine grain.")
    return n
