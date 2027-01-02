"""Where a package's lighter version of a model may take over without being seen to (shizumaat fork, owner 2027-01-01, EFHK:
"swapping to a simpler model should be nearly invisible").

MSFS's own distances are no guide to that. Of EFHK's 732 changes 190 altered a plainly visible area: lighter versions leave whole
walls out, and MK-STUDIOS paints them in plain vertex colours that do not match the textured walls they stand for. So the painted
triangles take the colours of the nearer model where they lie (repaint), and both are drawn as they look from a distance, from four
sides, culled as X-Plane culls: a version takes over only where next to nothing of the picture changes, or never (settle)."""
import itertools
import math
from pathlib import Path

import numpy as np

from mesh_convert import mesh_ir

PIXEL = 0.0004            # radians: 2,560 pixels across 59 degrees
LOOKS = ((5, .09), (15, .05))        # (pixels averaged over, change of a colour channel that is seen): edges and details, whole walls
SEEN_PX, SEEN_SHARE = 150, .005      # so many changed pixels, or this share of the model's, pass
SMALL_PX, SMALL_SHARE = 20, .15      # ... but of a small thing no more than this: 150 pixels were over half of a de-icing truck 680 m away (owner)
FARTHEST_M, NEXT = 12_000.0, 1.5     # a version is not worth keeping for beyond this; the next one this many times farther out at least
LEAST_GAIN, LEAST_SAVED = 0.8, 1000  # ... and with at most this share of the triangles drawn before it; a second one saves so many
MOST = 2                  # versions of a model: at EFHK two save all but 3 % of what every one would, and each change is one more to see (owner)
MOST_HOSTS, OFF = 4, .05    # parts of the near model that may share a painted version out; how far off its colours may be
WIDEST = 1400             # pixels across: larger models are drawn coarser
AZIMUTHS, ELEVATION = (0.5, 2.07, 3.64, 5.21), math.radians(8)
SKY, CELL, MAX_COLOURS, BLOCK = np.array([.62, .68, .74], np.float32), 4, 1024, 2_000_000
_LUM = np.array([.4, .8, .45])

_linear = lambda s: np.where(s <= .04045, s / 12.92, ((s + .055) / 1.055) ** 2.4)
_srgb = lambda l: np.where(l <= .0031308, l * 12.92, 1.055 * np.clip(l, 0, None) ** (1 / 2.4) - .055)


class Part:
    """One object's triangles: T (n, 3, 8: position, normal, uv), its picture (h, w, 4) and whether both sides are drawn"""

    def __init__(self, T, picture, both, until=math.inf, glass=False):
        self.T, self.picture, self.both, self.until, self.glass = T, picture, both, until, glass


def picture(path, cache):
    path = str(path)
    if path not in cache:
        from PIL import Image
        try:
            with Image.open(path) as im:
                im = im.convert("RGBA"); k = max(1, max(im.size) // 512); cache[path] = np.asarray(im.reduce(k) if k > 1 else im, np.float32) / 255
        except Exception:
            cache[path] = np.full((1, 1, 4), (.5, .5, .5, 1), np.float32)
    return cache[path]


def pane(path, cache):
    """picture() of see-through glass in the colour the finished pack gives it (xp_rules.glass_look): EFHK's clear glass is light grey in the
    package and dark in X-Plane, and its buses got light grey windows half a kilometre away (owner 2027-01-01)"""
    key = f"{path}|pane"
    if key not in cache:
        from xp_rules import DAY_RGBA, TINT_LUM
        im = picture(path, cache).copy(); c = im[..., :3] * 255; top, low = c.max(2), c.min(2); clear = im[..., 3] < .98
        plain = clear & ((top < 1) | (low > 160) & (top - low < 12)); dark = clear & ~plain & (top < TINT_LUM[0]); bright = clear & ~plain & (top > TINT_LUM[1])
        c[dark] += (TINT_LUM[0] - top)[dark][:, None]; c[bright] *= (TINT_LUM[1] / np.maximum(top, 1))[bright][:, None]; c[plain] = DAY_RGBA[:3]
        im[..., :3] = c / 255; cache[key] = im
    return cache[key]


def part(ir, obj_dir, cache, shift=(0, 0, 0), until=math.inf):
    """a Part of a MeshIR, or None when it has nothing standing"""
    if ir.draped or len(ir.indices) < 3 or not len(ir.positions):
        return None
    n = min(len(ir.positions), len(ir.normals), len(ir.uvs)); I = np.asarray(ir.indices, np.int64); I = I[:len(I) // 3 * 3]
    if not n or I.max() >= n:
        return None
    V = np.c_[np.asarray(ir.positions, float)[:n] + np.asarray(shift, float), np.asarray(ir.normals, float)[:n], np.asarray(ir.uvs, float)[:n]]
    f = Path(obj_dir) / (ir.texture or "")
    return Part(V[I].reshape(-1, 3, 8), pane(f, cache) if ir.is_glass else picture(f, cache), ir.double_sided, until, ir.is_glass)


def _texel(im, uv, glass=False):
    """(colour, is there anything, how much of what is behind it hides)"""
    h, w = im.shape[:2]
    c = im[((1 - uv[:, 1] % 1) * h).astype(int) % h, (uv[:, 0] % 1 * w).astype(int) % w]
    there = (c[:, 3] > .5) | (im[..., 3].mean() < .5)                    # holes are cut out; a pane counts as a surface
    return (c[:, :3], c[:, 3] > .02, c[:, 3]) if glass else (c[:, :3], there, np.ones(len(c), np.float32))


def _spread(counts, seed):
    """(triangle, barycentric weights) of so many points on each triangle"""
    i = np.repeat(np.arange(len(counts)), counts); r = np.random.default_rng(seed).random((len(i), 2)); m = r.sum(1) > 1; r[m] = 1 - r[m]
    return i, np.stack([1 - r.sum(1), r[:, 0], r[:, 1]], 1)


def _front(T):
    """twice the area times the normal of the side X-Plane draws (clockwise)"""
    return np.cross(T[:, 2, :3] - T[:, 0, :3], T[:, 1, :3] - T[:, 0, :3])


def _cast(parts, lo, hi, azimuth, px, elevation=ELEVATION):
    """(covered, colours without light, light, which triangle of all the parts', how deep) of the model seen from afar, a pixel px metres wide"""
    c, s, ce, se = math.cos(azimuth), math.sin(azimuth), math.cos(elevation), math.sin(elevation)
    right, into = np.array([c, 0, s]), np.array([-s * ce, -se, c * ce]); up = np.cross(into, right); up = up if up[1] > 0 else -up
    box = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])]); u, v = box @ right, box @ up
    W, H = int(np.ptp(u) / px) + 3, int(np.ptp(v) / px) + 3; Z = np.full(W * H, np.inf); out = np.tile(SKY, (W * H, 1)); lit = np.ones(W * H); who = np.full(W * H, -1)
    start = dict(zip(map(id, parts), np.cumsum([0] + [len(p.T) for p in parts])))
    for p in sorted(parts, key=lambda p: p.glass):         # glass last, over what is behind it
        n = _front(p.T); a = n @ into; k = np.abs(a) > 1e-9 if p.both else a < -1e-9; T, n = p.T[k], n[k]; ids = start[id(p)] + np.nonzero(k)[0]
        x = (T[:, :, :3] @ right - u.min()) / px + 1; y = (T[:, :, :3] @ up - v.min()) / px + 1; z = T[:, :, :3] @ into        # pixel centres lie on whole numbers
        x0, y0 = np.ceil(x.min(1)).astype(int), np.ceil(y.min(1)).astype(int); w, h = np.floor(x.max(1)).astype(int) - x0 + 1, np.floor(y.max(1)).astype(int) - y0 + 1
        size = np.maximum(w, 0) * np.maximum(h, 0); light = .55 + .45 * np.abs(n @ _LUM / np.maximum(np.linalg.norm(n, axis=1), 1e-12)); some = np.nonzero(size)[0]
        blocks = np.cumsum(size[some]) // BLOCK            # triangles at a time, as many as their boxes of pixels allow
        for t in (some[blocks == b] for b in np.unique(blocks)):
            i = np.repeat(t, size[t]); at = np.arange(len(i)) - np.repeat(np.cumsum(size[t]) - size[t], size[t]); X, Y = x0[i] + at % w[i], y0[i] + at // w[i]
            dx, dy = x - x[:, :1], y - y[:, :1]; D = dx[i, 1] * dy[i, 2] - dx[i, 2] * dy[i, 1]; D = np.where(np.abs(D) < 1e-12, np.inf, D); ex, ey = X - x[i, 0], Y - y[i, 0]
            b = (ex * dy[i, 2] - ey * dx[i, 2]) / D; c_ = (ey * dx[i, 1] - ex * dy[i, 1]) / D; inside = (b >= -1e-6) & (c_ >= -1e-6) & (b + c_ <= 1 + 1e-6) & np.isfinite(D)
            i, X, Y, W3 = i[inside], X[inside], Y[inside], np.stack([1 - b - c_, b, c_], 1)[inside]
            depth = (W3 * z[i]).sum(1); rgb, solid, thick = _texel(p.picture, np.einsum("ij,ijk->ik", W3, T[i][:, :, 6:8]), p.glass); at = (Y * W + X)[solid]; depth = depth[solid]
            order = np.argsort(-depth); best = np.full(W * H, -1); best[at[order]] = order             # the nearest comes last
            f = np.nonzero(best >= 0)[0]; f = f[depth[best[f]] < Z[f]]; Z[f] = depth[best[f]]; j = best[f]; t_ = thick[solid][j]; out[f] = rgb[solid][j] * t_[:, None] + out[f] * (1 - t_)[:, None]; lit[f] = light[i][solid][j] * t_ + lit[f] * (1 - t_); who[f] = ids[i][solid][j]
    return np.isfinite(Z).reshape(H, W), out.reshape(H, W, 3), lit.reshape(H, W), who.reshape(H, W), Z.reshape(H, W)


def draw(parts, lo, hi, azimuth, px):
    """(covered, colours) of the model seen from afar, a pixel px metres wide"""
    covered, rgb, light, *_ = _cast(parts, lo, hi, azimuth, px); return covered, (rgb * light[..., None]).astype(np.float32)


def changed(a, b, metres):
    """(pixels that change when parts b take over from a this far away, pixels the model covers), from the worst side"""
    from scipy.ndimage import uniform_filter
    P = np.concatenate([p.T[:, :, :3].reshape(-1, 3) for p in a + b]); lo, hi = P.min(0) - 1, P.max(0) + 1; true = metres * PIXEL
    px = max(true, float(np.ptp(P, 0).max()) / WIDEST); k = (px / true) ** 2; worst = (0.0, 1.0)
    for az in AZIMUTHS:
        (ma, ca), (_, cb) = draw(a, lo, hi, az, px), draw(b, lo, hi, az, px); d = ca - cb
        n = max(float((np.abs(uniform_filter(d, (w, w, 0), mode="nearest")).max(2) > t).sum()) for w, t in LOOKS) * k
        worst = max(worst, (n, float(ma.sum()) * k))
    return worst


def may_change(covered):
    """how many of the pixels a model covers may change at once"""
    return max(SEEN_SHARE * covered, min(SEEN_PX, max(SMALL_PX, SMALL_SHARE * covered)))


def settle(a, b, metres):
    """The distance from which b may stand in for a: metres, or farther out as the picture needs, or None"""
    for _ in range(6):
        if metres > FARTHEST_M:
            return None
        n, all_of_it = changed(a, b, metres); most = may_change(all_of_it)
        if n <= most:
            return metres
        metres *= min(4.0, max(1.15, math.sqrt(n / most)))
    return None


def is_painted(ir, obj_dir, cache):
    """no picture of its own: one plain colour"""
    return bool(ir.texture) and not ir.texture_lit and ir.alpha_mode != "BLEND" and not ir.is_glass and not ir.draped \
        and max(picture(Path(obj_dir) / ir.texture, cache).shape[:2]) <= 4


def colours_from(near, T, most=250_000):
    """sRGB colour of each triangle of T: what the nearer model shows where it lies, facing the same way"""
    from scipy.spatial import cKDTree
    A = [np.linalg.norm(_front(p.T), axis=1) / 2 for p in near]; step = sum(a.sum() for a in A) / most; P, N, C = [], [], []
    if not step > 0:
        return None
    for p, a in zip(near, A):
        i, w = _spread(np.floor(a / step + np.random.default_rng(2).random(len(a))).astype(int), 3)
        if len(i):
            q = np.einsum("ij,ijk->ik", w, p.T[i]); rgb, solid, _ = _texel(p.picture, q[:, 6:8]); n = _front(p.T)[i]
            P.append(q[solid, :3]); N.append((n / np.maximum(np.linalg.norm(n, axis=1), 1e-12)[:, None])[solid]); C.append(_linear(rgb[solid]))
    P, N, C = np.concatenate(P), np.concatenate(N), np.concatenate(C)
    if not len(P):
        return None
    k = float(np.clip(np.ptp(P, 0).max() * .015, 1.0, 4.0))             # metres that facing the other way counts as
    n = _front(T); area = np.linalg.norm(n, axis=1) / 2; i, w = _spread(np.clip(np.ceil(area / 2), 6, 200).astype(int), 4); n /= np.maximum(2 * area, 1e-12)[:, None]
    _, j = cKDTree(np.c_[P, N * k]).query(np.c_[np.einsum("ij,ijk->ik", w, T[i][:, :, :3]), n[i] * k]); count = np.bincount(i, minlength=len(T))
    return _srgb(np.stack([np.bincount(i, weights=C[j][:, c], minlength=len(T)) / count for c in range(3)], 1))


def colours_seen(near, T, both):
    """colours_from, but what shows where each triangle lies when both models are looked at from around: windows are as dark as what is
    behind them, and the seat behind a wall is not in the wall's colour. Triangles hidden from all sides keep colours_from's"""
    rgb = colours_from(near, T)
    if rgb is None:
        return None
    P = np.concatenate([p.T[:, :, :3].reshape(-1, 3) for p in near] + [T[:, :, :3].reshape(-1, 3)]); lo, hi = P.min(0) - 1, P.max(0) + 1
    px = float(np.ptp(P, 0).max()) / 400; reach = max(.3, 16 * px); far = [Part(T, np.full((1, 1, 4), 1, np.float32), both)]; total, n = np.zeros((len(T), 3)), np.zeros(len(T))
    for elevation in (ELEVATION, math.radians(40)):
        for az in np.arange(8) * math.pi / 4 + .3:
            there, c, _, _, z = _cast(near, lo, hi, az, px, elevation); *_, who, zf = _cast(far, lo, hi, az, px, elevation)
            k = there & (who >= 0); k[k] = np.abs(z[k] - zf[k]) < reach       # not the truck behind a gap in the boom
            w = who[k]; c = _linear(c[k]); n += np.bincount(w, minlength=len(T)); total += np.stack([np.bincount(w, weights=c[:, i], minlength=len(T)) for i in range(3)], 1)
    k = n >= 4; rgb[k] = _srgb(total[k] / n[k, None]); return rgb


def repaint(near, irs, obj_dir, name, cache):
    """The painted ones of a lighter version's {stem: MeshIR} become one object with a palette of the near model's colours, in place.
    irs stand on the near model's origin. Returns (the stems to write, the stems that went)"""
    from PIL import Image
    obj_dir = Path(obj_dir); groups = {}
    for s, ir in irs.items():
        if is_painted(ir, obj_dir, cache):
            groups.setdefault((ir.double_sided, ir.alpha_mode, ir.texture_normal, ir.normal_metalness, ir.shiny, ir.no_shadow), []).append(s)
    made, gone = [], []
    for g, stems in enumerate(groups.values()):
        new = irs[stems[0]]; V = []
        for s in stems:
            p = part(irs[s], obj_dir, cache)
            if p is None:
                V = None; break
            V.append(p.T)
        rgb = colours_seen(near, np.concatenate(V), new.double_sided) if V else None
        if rgb is None:
            continue
        V = np.concatenate(V)
        for steps in (48, 32, 16, 10):
            U, which = np.unique((np.clip(rgb, 0, 1) * steps).round().astype(int), axis=0, return_inverse=True)
            if len(U) <= MAX_COLOURS:
                break
        which = which.reshape(-1); across = 1 << math.ceil(math.log2(max(1, math.sqrt(len(U))))); down = 1 << math.ceil(math.log2(max(1, math.ceil(len(U) / across))))
        im = np.zeros((down, across, 3), np.uint8); im.reshape(-1, 3)[:len(U)] = (U / steps * 255).round()
        old = Path(new.texture); tex = str(old.with_name(f"{name}_colours{g or ''}.png")); f = (obj_dir / tex).resolve()
        Image.fromarray(im.repeat(CELL, 0).repeat(CELL, 1)).save(f)
        V[:, :, 6] = ((which % across + .5) / across)[:, None]; V[:, :, 7] = 1 - ((which // across + .5) / down)[:, None]
        rows, back = np.unique(V.reshape(-1, 8).round(5), axis=0, return_inverse=True)
        new.positions, new.normals, new.uvs, new.indices, new.texture = rows[:, :3], rows[:, 3:6], rows[:, 6:], back.reshape(-1).astype(np.int64), tex
        cache.pop(str(obj_dir / tex), None); made.append(stems[0])
        for s in stems[1:]:
            (obj_dir / f"{s}.obj").unlink(missing_ok=True); mesh_ir.sidecar_path_for(obj_dir / f"{s}.obj").unlink(missing_ok=True); irs.pop(s); gone.append(s)
    return made, gone


def hosts_of(irs, obj_dir, cache):
    """The near model's parts that may carry its painted versions: the solid ones with a picture, largest first"""
    def size(ir):
        p = part(ir, obj_dir, cache); return 0.0 if p is None else float(np.linalg.norm(_front(p.T), axis=1).sum())
    able = [ir for ir in irs if ir.texture and ir.alpha_mode != "BLEND" and not ir.is_glass and not ir.draped and not ir.lights and not ir.tilted
            and not ir.decal and max(picture(Path(obj_dir) / ir.texture, cache).shape[:2]) > 4]
    able = sorted((ir for ir in able if size(ir) > 0), key=size, reverse=True)
    return [ir for ir in able if ir.double_sided == able[0].double_sided][:MOST_HOSTS]


def _plain_cells(host, obj_dir, cache):
    """cells of the host's picture (as picture() reduces it) that are one solid, unlit colour: (h, w) of bool"""
    from PIL import Image
    im = picture(Path(obj_dir) / host.texture, cache); h, w = im.shape[:2]
    with Image.open(Path(obj_dir) / host.texture) as f:
        full = np.asarray(f.convert("RGBA"), np.float32) / 255
    k = max(1, max(full.shape[:2]) // 512); H, W = full.shape[0] // k, full.shape[1] // k; c = full[:H * k, :W * k].reshape(H, k, W, k, 4)
    ok = np.zeros((h, w), bool); ok[:H, :W] = (np.ptp(c[..., :3], axis=(1, 3)).max(2) < .12) & (c[..., 3].min((1, 3)) > .9)
    if host.texture_lit:
        lit = picture(Path(obj_dir) / host.texture_lit, cache)[..., :3].max(2); y, x = np.indices((h, w))
        ok &= lit[y * lit.shape[0] // h, x * lit.shape[1] // w] < .05
    return ok


def _spots(host, V, rgb, obj_dir, cache):
    """(how far off the colour is, uv of the corners) for each triangle of V on a plain spot of the host's picture that has its colour, or None"""
    from scipy.spatial import cKDTree
    own = part(host, obj_dir, cache); h, w = own.picture.shape[:2]; ok = _plain_cells(host, obj_dir, cache); a = np.linalg.norm(_front(own.T), axis=1)
    i, b = _spread(np.clip(np.ceil(a / max(a.sum(), 1e-9) * 120_000), 1, 400).astype(int), 5); q = np.einsum("ij,ijk->ik", b, own.T[i])
    y, x = ((1 - q[:, 7] % 1) * h).astype(int) % h, (q[:, 6] % 1 * w).astype(int) % w; use = ok[y, x]
    if not use.any():
        return None
    q, y, x = q[use], y[use], x[use]; n = _front(own.T)[i[use]]; n /= np.maximum(np.linalg.norm(n, axis=1), 1e-12)[:, None]; C = own.picture[y, x, :3]
    k = float(np.clip(np.ptp(q[:, :3], 0).max() * .015, 1.0, 4.0)); m = _front(V); m /= np.maximum(np.linalg.norm(m, axis=1), 1e-12)[:, None]; many = min(64, len(q))
    _, j = cKDTree(np.c_[q[:, :3], n * k]).query(np.c_[V[:, :, :3].mean(1), m * k], k=many); j = j.reshape(len(V), many)
    off = np.abs(C[j] - rgb[:, None]).max(2); best = j[np.arange(len(V)), off.argmin(1)]; off = off.min(1)     # a spot nearby: the same material too
    far = off > OFF
    if far.any():
        g = cKDTree(C).query(rgb[far], p=np.inf); best[far] = g[1]; off[far] = g[0]
    # a small triangle on the spot, not a point: a normal map needs a direction
    return off, np.stack([(x[best, None] + .5 + np.array([-.2, .2, 0])) / w, 1 - (y[best, None] + .5 + np.array([.2, .2, -.2])) / h], 2)


def borrow(hosts, near, irs, obj_dir, cache):
    """The painted ones of a lighter version's {stem: MeshIR} become objects with the near model's own pictures and materials, each
    triangle on a spot that has its colour: all on the largest part where its picture has the colours, else shared out over the parts
    (EFHK's carts). lod_fold then makes each a range of that part. As an object of its own, EFHK's de-icing trucks vanished and came back
    on the approach to runway 15 where it took over (owner 2027-01-01): X-Plane draws repeated objects in groups, and nothing makes two
    objects change at the same moment. Returns as repaint, ([], []) where the colours are missing"""
    import dataclasses
    obj_dir = Path(obj_dir); stems = [s for s, ir in irs.items() if is_painted(ir, obj_dir, cache)]
    if not hosts or not stems:
        return [], []
    V = []
    for s in stems:
        p = part(irs[s], obj_dir, cache)
        if p is None:
            return [], []
        V.append(p.T)
        if irs[s].double_sided and not hosts[0].double_sided:
            back = p.T[:, ::-1].copy(); back[:, :, 3:6] *= -1; V.append(back)
    V = np.concatenate(V); rgb = colours_seen(near, V, hosts[0].double_sided); area = np.linalg.norm(_front(V), axis=1)
    if rgb is None or not area.sum() > 0:
        return [], []
    off, uv, on = np.full(len(V), np.inf), np.zeros((len(V), 3, 2)), np.zeros(len(V), int)
    for h, host in enumerate(hosts):
        got = _spots(host, V, rgb, obj_dir, cache)
        if got:
            k = got[0] < off - OFF if h else got[0] < off; off[k], uv[k], on[k] = got[0][k], got[1][k], h
        if (np.minimum(off, 1) * area).sum() / area.sum() <= OFF:
            break
    else:
        return [], []
    V[:, :, 6:8] = uv; keep = irs[stems[0]]; names = stems[:1] + [f"{stems[0]}_p{h}" for h in range(1, len(hosts))]; made = []
    for s in stems:
        irs.pop(s)
    for name, h in zip(names, np.unique(on)):
        rows, back = np.unique(V[on == h].reshape(-1, 8).round(5), axis=0, return_inverse=True); made.append(name)
        irs[name] = dataclasses.replace(hosts[h], name=keep.name, positions=rows[:, :3], normals=rows[:, 3:6], uvs=rows[:, 6:],
                                        indices=back.reshape(-1).astype(np.int64), lod_far=keep.lod_far, lod_near=keep.lod_near)
    for s in stems[1:]:
        (obj_dir / f"{s}.obj").unlink(missing_ok=True); mesh_ir.sidecar_path_for(obj_dir / f"{s}.obj").unlink(missing_ok=True)
    return made, stems[1:]


def _chain(close, versions, parts_of):
    """[metres or None] per version (metres, triangles): each takes over from the last that did"""
    now, had, last, out = close, None, 0.0, []
    for k, (metres, has) in enumerate(versions):
        start = max(metres, last * NEXT); before = [p for p in now if p.until > start]; had = sum(len(p.T) for p in before)
        if not before or not has or has > LEAST_GAIN * had or last and had - has < LEAST_SAVED:
            out.append(None); continue
        far = parts_of(k); at = settle(before, far, start) if far else None; out.append(at)
        if at:
            now, last = far, at
    return out


def _best(close, versions, at):
    """the MOST versions that draw least, over distances as far apart as they are far"""
    usable = [k for k, d in enumerate(at) if d]; D = 30 * 1.25 ** np.arange(25)
    if len(usable) <= MOST:
        return usable
    drawn = lambda ks: sum(min([close] + [versions[k][1] for k in ks if d >= at[k]]) for d in D)
    return list(min(itertools.combinations(usable, MOST), key=drawn))


def levels(job):
    """One model. job: (obj_dir, {near stem: metres it is drawn to}, [(metres, name, [part stems], shift onto the near model's origin)]
    nearest first). Repaints the versions; returns [(metres or None, [part stems])] in the same order, at most MOST with metres."""
    obj_dir, near, versions = job; obj_dir = Path(obj_dir); cache = {}; load = lambda s: mesh_ir.load(mesh_ir.sidecar_path_for(obj_dir / f"{s}.obj"))
    own = {s: load(s) for s in near}; hosts = hosts_of(own.values(), obj_dir, cache)
    close = [q for s, until in near.items() if (q := part(own[s], obj_dir, cache, until=until))]; sets = [{s: load(s) for s in v[2]} for v in versions]; ready = {}
    size = [(v[0], sum(len(ir.indices) // 3 for ir in irs.values())) for v, irs in zip(versions, sets)]

    def parts_of(k):
        if k not in ready:
            _, name, _, shift = versions[k]; irs = sets[k]; shift = np.asarray(shift, float)
            for ir in irs.values():
                ir.positions = np.asarray(ir.positions, float) + shift
            made, _ = borrow(hosts, close, irs, obj_dir, cache); made = made or repaint(close, irs, obj_dir, name, cache)[0]; ready[k] = [q for ir in irs.values() if (q := part(ir, obj_dir, cache))]
            for s in made:                                 # back on its own origin: attach moves it
                ir = irs[s]; ir.positions = np.asarray(ir.positions, float) - shift; mesh_ir.write_obj8(ir, obj_dir / f"{s}.obj"); mesh_ir.save(ir, mesh_ir.sidecar_path_for(obj_dir / f"{s}.obj"))
        return ready[k]

    at = _chain(close, size, parts_of); keep = _best(sum(len(p.T) for p in close), size, at)
    if len(keep) < sum(a is not None for a in at):         # one between them is gone: look again at what now follows what
        again = iter(_chain(close, [size[k] for k in keep], lambda j: parts_of(keep[j]))); at = [next(again) if k in keep else None for k in range(len(at))]
    return [(a, list(irs)) for a, irs in zip(at, sets)]
