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
    """Douglas-Peucker on a closed ring."""
    pts = np.asarray(ring, np.float64)
    if len(pts) < 5:
        return ring
    # split at the point farthest from the first
    far = int(np.argmax(((pts - pts[0]) ** 2).sum(1)))
    a = _dp(pts[:far + 1], tol)
    b = _dp(np.vstack([pts[far:], pts[:1]]), tol)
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
        k = int(np.argmax(d))
        if d[k] > tol:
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
    rs = [simplify(r, tol) for r in rings(mask)]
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
