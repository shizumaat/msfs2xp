"""Trace a raster mask into apt.dat pavement rings (fork, shizumaat/msfs2xp, MIT).

Used by the ground overlay mode: where the package paints its pavement as a mesh (Jetbeam's blended ground layers), the
pavement's own outline becomes X-Plane apt.dat pavement, so X-Plane's surface (close-up detail, rain, puddles, snow)
sits under the baked grime. Pure numpy; no image libraries beyond what msfs2xp already uses.
"""
import numpy as np


def box_blur(a, r):
    """Mean over a (2r+1)^2 box, edges clamped."""
    if r <= 0:
        return a.astype(np.float32)
    p = np.pad(a.astype(np.float32), r + 1, mode='edge')
    c = p.cumsum(0).cumsum(1)
    k = 2 * r + 1
    s = c[k:, k:] - c[:-k, k:] - c[k:, :-k] + c[:-k, :-k]
    return s[:a.shape[0], :a.shape[1]] / (k * k)


def clean(mask, r=2, min_px=400):
    """Majority filter (smooths speckle and 1-2 px slivers), then drop islands and holes under min_px."""
    m = box_blur(mask, r) > 0.5
    return _drop_small(~_drop_small(~m, min_px), min_px)


def _drop_small(m, min_px):
    """Remove 4-connected components of m smaller than min_px."""
    lab = _components(m)
    keep = np.bincount(lab.ravel()) >= min_px
    keep[0] = False
    return keep[lab]


def _components(m):
    """The 4-connected components of m, each pixel numbered by its own (0: not in m; iterative label by run union)."""
    H, W = m.shape
    lab = np.zeros((H, W), np.int32)
    parent = [0]

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    for y in range(H):
        row = m[y]
        if not row.any():
            continue
        d = np.diff(np.concatenate(([0], row.view(np.int8), [0])))
        starts, ends = np.where(d == 1)[0], np.where(d == -1)[0]
        prev = lab[y - 1] if y else None
        for s, e in zip(starts, ends):
            ids = set(np.unique(prev[s:e])) - {0} if prev is not None else set()
            if ids:
                roots = sorted({find(i) for i in ids})
                r0 = roots[0]
                for r in roots[1:]:
                    parent[r] = r0
            else:
                r0 = len(parent)
                parent.append(r0)
            lab[y, s:e] = r0
    roots = np.array([find(i) for i in range(len(parent))], np.int32)
    return roots[lab]


def settle(labels, r=2, min_px=400):
    """clean() for surfaces that lie side by side (labels: 0 nothing, 1, 2 ... a surface each). Every surface is cleaned as
    if alone; what no surface keeps then, pavement all the same (a spot under min_px, a strip too thin for the filter), goes
    to the surface beside it. Left to neither, as before, it was a hole in the pavement (KDFW: 2,986 of them under 25 m2)."""
    out = np.zeros_like(labels)
    for s in range(1, int(labels.max(initial=0)) + 1):
        out[clean(labels == s, r, min_px)] = s
    L = np.pad(out, 1); flat = L.ravel(); w = L.shape[1]
    left = np.flatnonzero(np.pad((box_blur(labels > 0, r) > .5) & (out == 0), 1))
    while len(left):                                       # grown from the surfaces' edges inwards, a pixel at a time
        near = flat[left[:, None] + np.array([-w, w, -1, 1])]
        votes = np.stack([(near == s).sum(1) for s in range(1, int(flat.max(initial=0)) + 1)] or [np.zeros(len(left), int)])
        got = votes.max(0) > 0
        if not got.any(): break
        flat[left[got]] = votes.argmax(0)[got] + 1
        left = left[~got]
    if len(left) >= min_px:                                # surfaces so mixed that none was kept: the piece is what most of it is
        rest = np.zeros(L.shape, bool); rest.ravel()[left] = True
        lab = _components(_drop_small(rest, min_px)); was = np.pad(labels, 1)
        for k in np.unique(lab[lab > 0]):
            m = lab == k; L[m] = max(1, int(np.bincount(was[m])[1:].argmax()) + 1) if was[m].any() else 0
    return L[1:-1, 1:-1]


def fill_pinches(mask):
    """Fill one pixel of every diagonal-only contact (2x2 [[1,0],[0,1]]): there a traced ring passes the same corner
    twice and comes out figure-eight, which X-Plane draws with holes or not at all."""
    m = mask.copy()
    for _ in range(8):
        a, b, c, d = m[:-1, :-1], m[:-1, 1:], m[1:, :-1], m[1:, 1:]
        p1 = a & d & ~b & ~c
        p2 = b & c & ~a & ~d
        if not (p1.any() or p2.any()):
            break
        m[:-1, 1:] |= p1                       # fill the top-right pixel of the pinch
        m[:-1, :-1] |= p2                      # fill the top-left pixel of the pinch
    return m


def part_pinches(labels):
    """fill_pinches() for surfaces side by side: no surface touches itself at a corner only. A pixel only ever goes to a
    higher number, so this ends."""
    L = labels.copy()
    while True:
        done = True
        for s in range(1, int(L.max(initial=0)) + 1):
            a, b, c, d = L[:-1, :-1], L[:-1, 1:], L[1:, :-1], L[1:, 1:]
            for p, q, u, v, uy, ux, vy, vx in ((a, d, b, c, 0, 1, 1, 0), (b, c, a, d, 0, 0, 1, 1)):
                y, x = np.nonzero((p == s) & (q == s) & (u != s) & (v != s) & ((u < s) | (v < s)))
                if not len(y): continue
                first = L[y + uy, x + ux] < s              # as fill_pinches: the upper pixel, unless it is a higher surface's
                L[np.where(first, y + uy, y + vy), np.where(first, x + ux, x + vx)] = s
                done = False
        if done: return L


def rings(mask):
    """Closed boundary rings of a boolean mask, in pixel-corner coordinates (x right, y down), each a list of (x, y)
    with the inside on the left when walking in +y-down image space; outer rings and holes have opposite winding."""
    m = np.pad(mask, 1).astype(np.int8)
    # directed edges: walk with the inside on the right in image coords
    nxt = {}
    H, W = m.shape
    # horizontal edges between rows y-1 and y at x..x+1
    dv = m[1:, :] - m[:-1, :]            # +1: inside below, -1: inside above
    ys, xs = np.nonzero(dv == 1)         # inside below: walk right->left (x+1 -> x) along y+1
    for y, x in zip(ys.tolist(), xs.tolist()):
        nxt.setdefault((x + 1, y + 1), []).append((x, y + 1))
    ys, xs = np.nonzero(dv == -1)        # inside above: walk left->right
    for y, x in zip(ys.tolist(), xs.tolist()):
        nxt.setdefault((x, y + 1), []).append((x + 1, y + 1))
    dh = m[:, 1:] - m[:, :-1]            # +1: inside to the right
    ys, xs = np.nonzero(dh == 1)         # inside right: walk down
    for y, x in zip(ys.tolist(), xs.tolist()):
        nxt.setdefault((x + 1, y), []).append((x + 1, y + 1))
    ys, xs = np.nonzero(dh == -1)        # inside left: walk up
    for y, x in zip(ys.tolist(), xs.tolist()):
        nxt.setdefault((x + 1, y + 1), []).append((x + 1, y))
    out = []
    def take(v):
        lst = nxt[v]
        w = lst.pop()
        if not lst:
            del nxt[v]
        return w
    while nxt:
        start = next(iter(nxt))
        ring = [start]
        cur = take(start)
        while cur != start and cur in nxt:
            ring.append(cur)
            cur = take(cur)
        if len(ring) >= 4:
            out.append([(x - 1, y - 1) for x, y in ring])
    return out


def simplify(ring, tol):
    """Douglas-Peucker on a closed ring; tol: one tolerance, or one per ring point."""
    pts = np.asarray(ring, np.float64)
    if len(pts) < 5:
        return ring
    tol = np.broadcast_to(np.asarray(tol, np.float64), (len(pts),))
    # split at the point farthest from the first
    far = int(np.argmax(((pts - pts[0]) ** 2).sum(1)))
    a = _dp(pts[:far + 1], tol[:far + 1])
    b = _dp(np.vstack([pts[far:], pts[:1]]), np.concatenate([tol[far:], tol[:1]]))
    return [tuple(p) for p in np.vstack([a[:-1], b[:-1]])]


def _dp(pts, tol):
    keep = np.zeros(len(pts), bool)
    keep[0] = keep[-1] = True
    stack = [(0, len(pts) - 1)]
    while stack:
        i, j = stack.pop()
        if j <= i + 1:
            continue
        a, b = pts[i], pts[j]
        ab = b - a
        L = np.hypot(*ab)
        seg = pts[i + 1:j]
        if L < 1e-9:
            d = np.hypot(*(seg - a).T)
        else:
            d = np.abs(ab[0] * (seg[:, 1] - a[1]) - ab[1] * (seg[:, 0] - a[0])) / L
        k = int(np.argmax(d - tol[i + 1:j]))
        if d[k] > tol[i + 1 + k]:
            keep[i + 1 + k] = True
            stack += [(i, i + 1 + k), (i + 1 + k, j)]
    return pts[keep]


def area(ring):
    p = np.asarray(ring)
    return 0.5 * float((p[:, 0] * np.roll(p[:, 1], -1) - np.roll(p[:, 0], -1) * p[:, 1]).sum())


def inside(pt, ring):
    x, y = pt
    p = np.asarray(ring)
    xi, yi = p[:, 0], p[:, 1]
    xj, yj = np.roll(xi, 1), np.roll(yi, 1)
    c = ((yi > y) != (yj > y)) & (x < (xj - xi) * (y - yi) / (yj - yi + 1e-12) + xi)
    return bool(c.sum() % 2)


def polygons(mask, tol=0.75):
    """[(outer ring, [hole rings])] in pixel coordinates; rings simplified to tol pixels."""
    return _nest([simplify(r, tol) for r in rings(fill_pinches(mask))])


def _nest(rs):
    rs = [r for r in rs if len(r) >= 3 and abs(area(r)) > 1.0]
    if not rs:
        return []
    sgn = np.sign(sum(area(r) for r in rs))     # the outers dominate the total area
    outers = [r for r in rs if np.sign(area(r)) == sgn]
    holes = [r for r in rs if np.sign(area(r)) != sgn]
    res = [(o, []) for o in outers]
    for h in holes:
        best = None
        for i, (o, _) in enumerate(res):
            if inside(h[0], o) and (best is None or abs(area(o)) < abs(area(res[best][0]))):
                best = i
        if best is not None:
            res[best][1].append(h)
    return res


# ---------------------------------------------------------------- snapping to the package's own mesh edges ---
class EdgeIndex:
    """The boundary edges of the package's pavement mesh (pixel coords), bucketed by cell for nearest-edge queries.
    A traced ring follows the 1 m raster in steps; snapped onto these edges it follows the mesh's own straight borders
    (Tailwind CYXY 'Asphalt_1': a 1.25 km layer whose outline came out saw-toothed every 3 to 5 m)."""

    def __init__(self, segs, cell=4.0):
        self.s = np.asarray(segs, np.float64).reshape(-1, 4)
        self.cell = cell; self.grid = {}
        for k, (x0, y0, x1, y1) in enumerate(self.s):
            L = max(abs(x1 - x0), abs(y1 - y0))
            n = int(L / cell) + 2
            for t in np.linspace(0.0, 1.0, n):
                c = (int((x0 + (x1 - x0) * t) // cell), int((y0 + (y1 - y0) * t) // cell))
                for dx in (-1, 0, 1):
                    for dy in (-1, 0, 1):
                        self.grid.setdefault((c[0] + dx, c[1] + dy), set()).add(k)

    def nearest(self, p, max_d):
        """(segment index, projected point, t) of the nearest edge within max_d of p, else None."""
        ks = self.grid.get((int(p[0] // self.cell), int(p[1] // self.cell)))
        if not ks:
            return None
        S = self.s[list(ks)]
        a, b = S[:, :2], S[:, 2:]
        ab = b - a; L2 = (ab ** 2).sum(1)
        t = np.clip(((p - a) * ab).sum(1) / np.maximum(L2, 1e-12), 0.0, 1.0)
        q = a + ab * t[:, None]
        d = np.hypot(*(q - p).T)
        i = int(np.argmin(d))
        if d[i] > max_d:
            return None
        return list(ks)[i], q[i], t[i]

    def corner(self, p, max_d):
        """the mesh's nearest corner within max_d of p, else None"""
        ks = self.grid.get((int(p[0] // self.cell), int(p[1] // self.cell)))
        if not ks or not max_d: return None
        E = self.s[sorted(ks)].reshape(-1, 2); d = np.hypot(*(E - np.asarray(p, np.float64)).T); i = int(np.argmin(d))
        return tuple(map(float, E[i])) if d[i] <= max_d else None

    def at(self, p, max_d):
        """p moved onto the nearest mesh edge within max_d, else p itself"""
        h = self.nearest(np.asarray(p, np.float64), max_d)
        return tuple(map(float, h[1] if h else p))


def boundary_edges(X, Y, T):
    """Edges used by one triangle only (the outline of a triangle set), as (x0, y0, x1, y1)."""
    T = np.asarray(T, np.int64).reshape(-1, 3)
    if not len(T):
        return np.zeros((0, 4))
    e = np.vstack([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]])
    # identical positions under different indices are one vertex: key edges by rounded coordinates
    P = np.round(np.c_[X, Y] * 1000).astype(np.int64)
    a, b = P[e[:, 0]], P[e[:, 1]]
    swap = (a[:, 0] > b[:, 0]) | ((a[:, 0] == b[:, 0]) & (a[:, 1] > b[:, 1]))
    lo = np.where(swap[:, None], b, a); hi = np.where(swap[:, None], a, b)
    key = np.c_[lo, hi]
    _, inv, cnt = np.unique(key, axis=0, return_inverse=True, return_counts=True)
    one = cnt[inv.ravel()] == 1
    e = e[one]
    return np.c_[X[e[:, 0]], Y[e[:, 0]], X[e[:, 1]], Y[e[:, 1]]]


def snap(ring, index, max_d=1.6, flags=False):
    """Move a traced ring onto the mesh edges it follows: each step's edge midpoint is projected onto the nearest mesh
    edge within max_d px; where two neighbours land on different edges that meet, the mesh corner goes between them.
    Points with no edge nearby (an outline the texture's alpha cuts) keep their midpoint."""
    p = np.asarray(ring, np.float64)
    if len(p) < 4:
        return (ring, [False] * len(p)) if flags else ring
    out, on = _snap_steps((p + np.roll(p, -1, 0)) / 2, index, max_d, True)
    return (out, on) if flags else out


def _snap_steps(mid, index, max_d, closed):
    """snap() for a row of step midpoints; closed: the last one's neighbour is the first."""
    hits = [index.nearest(m, max_d) for m in mid]
    out, on = [], []
    for i, h in enumerate(hits):
        out.append(tuple(h[1]) if h else tuple(mid[i])); on.append(bool(h))
        h2 = hits[(i + 1) % len(hits)] if closed or i + 1 < len(hits) else None
        if h and h2 and h[0] != h2[0]:
            s1, s2 = index.s[h[0]], index.s[h2[0]]
            ends1 = (s1[:2], s1[2:]); ends2 = (s2[:2], s2[2:])
            best = min(((np.hypot(*(u - v)), u) for u in ends1 for v in ends2), key=lambda z: z[0])
            if best[0] < 1e-3 and np.hypot(*(best[1] - h[1])) < 3 * max_d:
                out.append(tuple(best[1])); on.append(True)
    return out, on


def polygons_snapped(mask, index, tol=0.3, max_d=1.6, loose=1.25):
    """polygons(), with every ring snapped onto the mesh's own edges before simplifying. Stretches with no mesh edge
    nearby are still raster steps: they simplify at `loose` px (CYXY: 490 of 946 vertices were 1 m steps at tol)."""
    rs = []
    for r in rings(fill_pinches(mask)):
        pts, on = snap(r, index, max_d, flags=True)
        pts, on = _tidy(pts, on)
        ring = unspike(simplify(pts, np.where(on, tol, max(loose, tol)))) if len(pts) >= 3 else []
        if len(ring) < 3 or crossings(ring):
            # a snapped ring that folds over itself (two steps snapped onto one mesh corner, a corner put in the wrong
            # place) is dropped or drawn with holes by X-Plane (CYYC: 90 of 280 rings, terrain photo showing through)
            ring = unspike(simplify(r, max(loose, tol)))
        rs.append(ring)
    return _nest(rs)


def polygons_shared(labels, index=None, tol=0.3, max_d=1.6, loose=1.25):
    """{surface: polygons} of surfaces that lie side by side (labels as settle() leaves them), traced as polygons_snapped()
    does (as polygons() without an index), but every stretch of outline between two surfaces ONCE: both get the same points.
    Traced for each surface alone, the two copies of an edge were thinned to different points and left slivers between them.
    An outline is cut into stretches at the corners where three areas meet; such a corner lies on the package's mesh corner
    where there is one. Only a stretch that crosses another of its ring is traced again, closer to the raster."""
    L = part_pinches(labels)
    P = np.pad(L, 1); q = np.sort(np.stack([P[:-1, :-1], P[:-1, 1:], P[1:, :-1], P[1:, 1:]]), 0)
    nodes = (np.diff(q, axis=0) != 0).sum(0) >= 2          # by corner (y, x): three areas or more meet
    tols = (tol, loose, loose / 3, 1e-6) if index is not None else (None, tol, tol / 3, 1e-6)
    level, start, at, lines = {}, 0 if index is not None else 1, {}, {}

    def side(p, o):                                        # the area on the other side of the ring's step p -> o, and the ring's own
        x, y = int(min(p[0], o[0])), int(min(p[1], o[1]))
        return {int(P[y + 1, x + 1]), int(P[y, x + 1] if p[1] == o[1] else P[y + 1, x])}

    found = []                                             # (surface, [(stretch key, forward)])
    for s in range(1, int(L.max(initial=0)) + 1):
        for r in rings(L == s):
            cut = [i for i, (x, y) in enumerate(r) if nodes[y, x]]
            if cut:
                r = r[cut[0]:] + r[:cut[0]] + [r[cut[0]]]; cut = [i - cut[0] for i in cut] + [len(r) - 1]; parts = []
                for i, j in zip(cut, cut[1:]):
                    a = r[i:j + 1]; fwd = (a[0], a[1]) <= (a[-1], a[-2]); a = a if fwd else a[::-1]
                    k = (a[0], a[1]); lines[k] = (a, False); parts.append((k, fwd))
                    for n in (a[0], a[-1]): at.setdefault(n, set()).add(k)
            else:
                fwd = True
                if 0 not in side(r[0], r[1]):              # all of it borders one other surface: the same start and way round for both
                    i = r.index(min(r)); r = r[i:] + r[:i]; fwd = r[1] <= r[-1]; r = r if fwd else [r[0]] + r[:0:-1]
                k = (r[0], r[1]); lines[k] = (r, True); parts = [(k, fwd)]
            found.append((s, parts))
    level = dict.fromkeys(lines, start); spot = {}
    if index is not None:                                  # a mesh corner only where every stretch follows the mesh from there on (not a runway's cut)
        def on_mesh(k, n):
            a = lines[k][0]; i = min(4, len(a) - 1); p = a[i] if a[0] == n else a[-1 - i]
            return index.nearest(np.asarray(p, np.float64), max_d) is not None
        spot = {n: index.corner(n, max_d if all(on_mesh(k, n) for k in ks) else 0) or index.at(n, max_d) for n, ks in at.items()}
    made = {}

    def end(n):
        return tuple(map(float, n)) if start or any(level[k] for k in at[n]) else spot[n]

    def line(k):
        """the stretch's points: an open one with both its ends, a closed one as a ring"""
        a, closed = lines[k]; v = level[k]; ends = None if closed else (end(a[0]), end(a[-1]))
        if made.get(k, (None,))[0] != (v, ends):
            if closed:
                if v == 0:
                    pts, on = _tidy(*snap(a, index, max_d, flags=True))
                    pts = unspike(simplify(pts, np.where(on, tol, max(loose, tol)))) if len(pts) >= 3 else []
                else:
                    pts = simplify(a, max(tols[v], tol) if v == 1 else tols[v]); pts = unspike(pts) if index is not None else pts
            else:
                g = np.asarray(a, np.float64)
                if v == 0:
                    pts, on = _snap_steps((g[:-1] + g[1:]) / 2, index, max_d, False)
                    # steps nearer to the corner than it was moved itself would lie behind it: the line folds back
                    keep = [i for i, p in enumerate(pts) if min(np.hypot(p[0] - e[0], p[1] - e[1]) for e in ends) > max_d]
                    pts, on = [pts[i] for i in keep], [on[i] for i in keep]
                    pts, on = _tidy_open([ends[0]] + pts + [ends[1]], [True] + on + [True]); t = np.where(on, tol, max(loose, tol))
                else:
                    pts = [ends[0]] + [tuple(p) for p in g[1:-1]] + [ends[1]]; t = np.full(len(pts), max(tols[v], tol) if v == 1 else tols[v])
                pts = [tuple(p) for p in _dp(np.asarray(pts, np.float64), t)]
                if v < 3: pts, _ = _tidy_open(pts, pts)
            made[k] = ((v, ends), pts)
        return made[k][1]

    def ring(parts):
        """the ring's points, and which stretch each of its edges belongs to"""
        pts, own = [], []
        for k, fwd in parts:
            a = line(k); closed = lines[k][1]
            a = a if fwd else ([a[0]] + a[:0:-1] if closed and a else a[::-1])
            for p in a if closed else a[:-1]:
                pts.append(p); own.append(k)
        keep = [i for i in range(len(pts)) if pts[i] != pts[(i + 1) % len(pts)]]
        return [pts[i] for i in keep], [own[i] for i in keep]

    seen = [None] * len(found); again = index is not None
    while again:
        again = False
        for i, (s, parts) in enumerate(found):
            pts, own = ring(parts)
            if pts == seen[i]: continue                    # looked at already, and nothing crossed
            if len(pts) < 3: bad = {k for k, _ in parts}
            else:
                bad = {own[e] for pair in _crossing_edges(pts) for e in pair}
                bad |= {o for j in range(len(pts)) if own[j - 1] != own[j] and _spike(pts[j - 1], pts[j], pts[(j + 1) % len(pts)])
                        for o in (own[j - 1], own[j]) if not level[o]}      # folded back at a corner of three areas
            up = [k for k in bad if level[k] < 3]
            for k in up: level[k] += 1
            if up: again = True
            else: seen[i] = pts
    out = {}
    for s, parts in found: out.setdefault(s, []).append(ring(parts)[0])
    return {s: _nest(rs) for s, rs in out.items()}


def _tidy_open(pts, on, eps=0.05):
    """_tidy() for a stretch whose two ends stay where they are."""
    P, F = [pts[0]], [on[0]]
    for p, f in zip(pts[1:-1], on[1:-1]):
        if np.hypot(p[0] - P[-1][0], p[1] - P[-1][1]) < eps: continue
        P.append(p); F.append(f)
        while len(P) >= 3 and _spike(*P[-3:]): del P[-2], F[-2]
    while len(P) > 1 and np.hypot(P[-1][0] - pts[-1][0], P[-1][1] - pts[-1][1]) < eps: P.pop(); F.pop()
    P.append(pts[-1]); F.append(on[-1])
    while len(P) >= 3 and _spike(*P[-3:]): del P[-2], F[-2]
    return P, F


def _spike(a, b, c, min_deg=12.0):
    """whether a -> b -> c goes out to b and straight back (as unspike)"""
    ux, uy, vx, vy = a[0] - b[0], a[1] - b[1], c[0] - b[0], c[1] - b[1]
    return ux * vx + uy * vy > np.cos(np.radians(min_deg)) * np.hypot(ux, uy) * np.hypot(vx, vy)


def _tidy(pts, on, eps=0.05):
    """Drop repeated points and spikes (a point its neighbours both sit on) from a closed ring."""
    P = [tuple(p) for p in pts]; F = list(on)
    changed = True
    while changed and len(P) >= 3:
        changed = False
        keep_p, keep_f = [], []
        n = len(P)
        for i in range(n):
            a, b = np.array(P[i - 1]), np.array(P[i])
            if np.hypot(*(a - b)) < eps:
                changed = True
                continue
            keep_p.append(P[i]); keep_f.append(F[i])
        P, F = keep_p, keep_f
        n = len(P)
        if n < 3:
            break
        out_p, out_f = [], []
        for i in range(n):
            a, b, c = np.array(P[i - 1]), np.array(P[i]), np.array(P[(i + 1) % n])
            u, v = b - a, c - b
            cross = u[0] * v[1] - u[1] * v[0]
            if abs(cross) < 1e-9 * max(1.0, np.hypot(*u) * np.hypot(*v)) and np.dot(u, v) < 0:
                changed = True                      # a spike: the ring goes out to b and straight back
                continue
            out_p.append(P[i]); out_f.append(F[i])
        P, F = out_p, out_f
    return P, F


def unspike(ring, eps=0.05, min_deg=12.0):
    """Drop points nearer than eps to the one before, and spikes: points where the ring turns back on itself (the angle
    between the way in and the way out under min_deg; A, B, A' with A' a millimetre off A once written as lat/lon)."""
    P = [tuple(p) for p in ring]
    cos_min = np.cos(np.radians(min_deg))
    changed = True
    while changed and len(P) >= 3:
        changed = False
        for i in range(len(P)):
            a, b, c = np.array(P[i - 1]), np.array(P[i]), np.array(P[(i + 1) % len(P)])
            u, v = a - b, c - b
            lu, lv = np.hypot(*u), np.hypot(*v)
            if lu < eps or (lv > 1e-12 and lu > 1e-12 and (u @ v) / (lu * lv) > cos_min):
                del P[i]; changed = True
                break
    return P


def crossings(ring):
    """Number of pairs of non-adjacent edges of a closed ring that cross or touch."""
    return len(_crossing_edges(ring))


def _crossing_edges(ring):
    """Those pairs, as (edge, edge); edge i goes from point i to the next."""
    P = np.asarray(ring, np.float64); n = len(P)
    if n < 4:
        return []
    A, B = P, np.roll(P, -1, 0)

    def orient(p, q, r):
        v = (q[..., 0] - p[..., 0]) * (r[..., 1] - p[..., 1]) - (q[..., 1] - p[..., 1]) * (r[..., 0] - p[..., 0])
        return np.where(np.abs(v) < 1e-7, 0, np.sign(v))   # a point ON an edge touches it, whichever side rounding puts it
    bad = []
    for i in range(n):
        a, b = A[i], B[i]
        o1, o2 = orient(a, b, A), orient(a, b, B)
        o3, o4 = orient(A, B, a[None]), orient(A, B, b[None])
        x = (o1 * o2 <= 0) & (o3 * o4 <= 0)
        # collinear non-overlapping pairs are not touches
        col = (o1 == 0) & (o2 == 0)
        if col.any():
            lo = np.minimum(A, B); hi = np.maximum(A, B)
            sep = (np.maximum(a, b) < lo).any(1) | (np.minimum(a, b) > hi).any(1)
            x &= ~(col & sep)
        x[i] = x[(i - 1) % n] = x[(i + 1) % n] = False
        bad += [(i, i + 1 + int(j)) for j in np.flatnonzero(x[i + 1:])]
    return bad
