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
    """Remove 4-connected components of m smaller than min_px (iterative label by run union)."""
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
    lab = roots[lab]
    counts = np.bincount(lab.ravel())
    keep = counts >= min_px
    keep[0] = False
    return keep[lab]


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
        return ring
    mid = (p + np.roll(p, -1, 0)) / 2
    hits = [index.nearest(m, max_d) for m in mid]
    out, on = [], []
    for i, h in enumerate(hits):
        out.append(tuple(h[1]) if h else tuple(mid[i])); on.append(bool(h))
        h2 = hits[(i + 1) % len(hits)]
        if h and h2 and h[0] != h2[0]:
            s1, s2 = index.s[h[0]], index.s[h2[0]]
            ends1 = (s1[:2], s1[2:]); ends2 = (s2[:2], s2[2:])
            best = min(((np.hypot(*(u - v)), u) for u in ends1 for v in ends2), key=lambda z: z[0])
            if best[0] < 1e-3 and np.hypot(*(best[1] - h[1])) < 3 * max_d:
                out.append(tuple(best[1])); on.append(True)
    return (out, on) if flags else out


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
    P = np.asarray(ring, np.float64); n = len(P)
    if n < 4:
        return 0
    A, B = P, np.roll(P, -1, 0)

    def orient(p, q, r):
        return np.sign((q[..., 0] - p[..., 0]) * (r[..., 1] - p[..., 1]) - (q[..., 1] - p[..., 1]) * (r[..., 0] - p[..., 0]))
    bad = 0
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
        bad += int(x[i + 1:].sum())
    return bad
