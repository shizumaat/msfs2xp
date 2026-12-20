"""Startup locations (apt.dat 1300) moved from MSFS's point to X-Plane's (shizumaat fork).

MSFS puts the middle of the aircraft on a parking position, X-Plane puts its nose there. The package's point written as it is leaves
an airliner 12 to 32 m short of its stop mark (owner 2026-12-20, KPDX; 13 converted airports against other X-Plane packs: median 8 m on
width class B stands, 12 on C, 17 on D, 28 on E, 32 on F, about 0.78 of the radius).
Each stand goes forward to the stop bars painted on its lead-in line where the pack has them, else by that share of its radius."""
import math
import os
import re
import tempfile
from pathlib import Path

import numpy as np

import geo_transform

SHARE, SMALL_SHARE, SMALL_R = 0.78, 0.3, 7.5     # of the stand's radius; below SMALL_R light aircraft, whose nose is near their middle
BAR_FROM, BAR_TO = 0.45, 1.3                     # stop bars are looked for this far ahead, in radii
BAR_RANK = 0.75                                  # of several bars, nearest first: the larger types a stand is used by, not its largest
BAR_WIDE = 1.0                                   # a band longer than this along the line is paint of another kind
STEP = 0.1
SIDE = np.array([-1.1, -0.9, -0.7, -0.5, 0.5, 0.7, 0.9, 1.1])


def pick(bars, radius):
    """the metres ahead of the package's point for a stand with stop bars at these distances"""
    near = sorted(b for b in bars if BAR_FROM * radius <= b <= BAR_TO * radius)
    if near and radius >= SMALL_R:
        return near[math.ceil(BAR_RANK * (len(near) - 1))]
    return radius * (SHARE if radius >= SMALL_R else SMALL_SHARE)


def _yellow(px):
    px = px.astype(np.int16); r, g, b, a = (px[..., k] for k in range(4))
    return (a > 60) & (r > 1.5 * b) & (g > 1.25 * b) & (r > 90) & (g > .55 * r)


def _texture(pack, name, cache):
    """where the texture is yellow paint, or None when nowhere"""
    if name not in cache:
        from PIL import Image
        f = pack / 'objects' / name
        f = next((q for q in (f, f.with_suffix('.png'), f.with_suffix('.dds')) if q.exists()), None); y = None
        if f is not None:
            try:
                with Image.open(f) as im: y = _yellow(np.asarray(im.convert('RGBA')))
            except Exception:                                 # a format this reader has not: no bars from this texture
                y = None
        cache[name] = y if y is not None and y.any() else None
    return cache[name]


def _draped(path):
    """(texture, x/z/u/v of every draped triangle) of an object, None without any"""
    tex = draped_tex = ''; V, I, runs, on = [], [], [], False
    text = path.read_text(errors='replace')
    if 'ATTR_draped' not in text:
        return None
    for l in text.splitlines():
        w = l.split()
        if not w: continue
        if w[0] == 'VT': V.append((float(w[1]), float(w[3]), float(w[7]), float(w[8])))
        elif w[0] in ('IDX', 'IDX10'): I += map(int, w[1:])
        elif w[0] == 'TEXTURE' and len(w) > 1: tex = l.split(None, 1)[1].strip()
        elif w[0] == 'TEXTURE_DRAPED' and len(w) > 1: draped_tex = l.split(None, 1)[1].strip()
        elif w[0] == 'ATTR_draped': on = True
        elif w[0] == 'ATTR_no_draped': on = False
        elif w[0] == 'TRIS' and on: runs.append((int(w[1]), int(w[2])))
    name = draped_tex or tex
    if not runs or not name or not V:
        return None
    I = np.array(I); return name, np.array(V)[np.concatenate([I[s:s + c] for s, c in runs]).reshape(-1, 3)]


def placed(pack, tool):
    """[(object path, lat, lon, heading)] of the pack's DSFs, own objects only"""
    import gateway_fences
    out = []
    for dsf in sorted((pack / 'Earth nav data').glob('*/*.dsf')):
        with tempfile.TemporaryDirectory() as d:
            txt = os.path.join(d, 'a.txt'); gateway_fences._to_text(tool, dsf, txt); defs = []
            with open(txt, errors='replace') as f:
                for l in f:
                    if l.startswith('OBJECT_DEF'): defs.append(l.split(None, 1)[1].strip())
                    elif l.startswith('OBJECT'):
                        w = l.split(); n = defs[int(w[1])]
                        if n.startswith('objects/'): out.append((n, float(w[3]), float(w[2]), float(w[-1])))     # longitude comes first
    return out


class Paint:
    """the yellow paint of a pack's draped objects, in metres about one point"""
    def __init__(self, pack, placements, origin):
        self.origin = origin; self.ky, self.kx = geo_transform.metres_per_degree(origin[0]); cache, objs = {}, {}
        X, U, T, self.tex = [], [], [], []
        for n, lat, lon, hdg in placements:
            if n not in objs:
                o = _draped(pack / n) if (pack / n).exists() else None
                objs[n] = o if o and _texture(pack, o[0], cache) is not None else None
            if objs[n] is None: continue
            name, Q = objs[n]; a = math.radians(hdg); e, m = self.xy(lat, lon); s, c = math.sin(a), math.cos(a)
            X.append(np.stack([e + Q[..., 0] * c - Q[..., 1] * s, m - Q[..., 0] * s - Q[..., 1] * c], -1)); U.append(Q[..., 2:])
            if name not in self.tex: self.tex.append(name)
            T.append(np.full(len(Q), self.tex.index(name)))
        self.X = np.concatenate(X) if X else np.zeros((0, 3, 2)); self.U = np.concatenate(U) if U else self.X
        self.T = np.concatenate(T) if T else np.zeros(0, int); self.tex = [cache[n] for n in self.tex]
        self.lo, self.hi = self.X.min(1), self.X.max(1)

    def xy(self, lat, lon):
        return (lon - self.origin[1]) * self.kx, (lat - self.origin[0]) * self.ky

    def bars(self, lat, lon, hdg, reach):
        """metres ahead of the point, along its heading, of each yellow bar that crosses the line on both sides"""
        a = math.radians(hdg); f = np.arange(2.0, reach, STEP); s, c = math.sin(a), math.cos(a)
        P = np.array(self.xy(lat, lon)) + f[:, None, None] * np.array([s, c]) + SIDE[None, :, None] * np.array([c, -s])
        hit = np.zeros(P.shape[:2], bool); lo, hi = P.min((0, 1)), P.max((0, 1))
        for k in np.where((self.hi > lo).all(1) & (self.lo < hi).all(1))[0]:
            (p0, p1, p2), uv = self.X[k], self.U[k]; d1, d2 = p1 - p0, p2 - p0; det = d1[0] * d2[1] - d1[1] * d2[0]
            if abs(det) < 1e-6: continue
            q = P - p0; u = (q[..., 0] * d2[1] - q[..., 1] * d2[0]) / det; v = (d1[0] * q[..., 1] - d1[1] * q[..., 0]) / det
            m = (u >= 0) & (v >= 0) & (u + v <= 1)
            if not m.any(): continue
            st = uv[0] + u[m][:, None] * (uv[1] - uv[0]) + v[m][:, None] * (uv[2] - uv[0]); t = self.tex[self.T[k]]
            hit[m] |= t[((1 - st[:, 1] % 1) * (t.shape[0] - 1)).astype(int), (st[:, 0] % 1 * (t.shape[1] - 1)).astype(int)]
        on = (hit[:, :4].mean(1) >= .5) & (hit[:, 4:].mean(1) >= .5); out = []; i = 0
        while i < len(f):
            j = i
            while j < len(f) and on[j]: j += 1
            if j > i and (j - i) * STEP < BAR_WIDE: out.append(round(float(f[(i + j - 1) // 2]), 1))
            i = j + 1
        return out


def apply(pack, parkings, log=print):
    """move the 1300 rows written from these MSFS stands (apt_native._ramp_rows); rows of any other source are left"""
    pack = Path(pack); apt = pack / 'Earth nav data' / 'apt.dat'
    lines = apt.read_text(encoding='utf-8', errors='surrogateescape').split('\n')
    own = {f'{p.lat:.8f} {p.lon:.8f} {p.heading % 360.0:.2f}': p for p in parkings}; at = []
    for i, l in enumerate(lines):
        w = l.split(None, 4)
        if w[:1] == ['1300'] and len(w) > 4 and ' '.join(w[1:4]) in own: at.append((i, w, own[' '.join(w[1:4])]))
    if not at:
        return 0
    paint = None
    try:
        import gateway_fences
        tool = gateway_fences.dsftool()
        if tool: paint = Paint(pack, placed(pack, tool), (at[0][2].lat, at[0][2].lon))
    except Exception as e:
        log(f'Stop bars could not be read ({e}): stands are moved by their size.')
    found = 0
    for i, w, p in at:
        r = p.radius_m; bars = paint.bars(p.lat, p.lon, p.heading, BAR_TO * r + 1) if paint is not None and r >= SMALL_R else []
        d = pick(bars, r); found += any(BAR_FROM * r <= b <= BAR_TO * r for b in bars); a = math.radians(p.heading)
        ky, kx = geo_transform.metres_per_degree(p.lat)
        lines[i] = f'1300 {p.lat + d * math.cos(a) / ky:.8f} {p.lon + d * math.sin(a) / kx:.8f} {w[3]} {w[4]}'
    apt.write_text('\n'.join(lines), encoding='utf-8', errors='surrogateescape', newline='')
    log(f"Startup locations: {len(at)} moved from the aircraft's middle (MSFS) to its nose (X-Plane), {found} of them onto painted stop bars.")
    return len(at)
