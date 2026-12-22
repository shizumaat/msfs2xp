"""Is a point inside a building? Told from the triangles over it (shizumaat fork, owner 2026-12-20, KPDX's terminal hall)."""
import math

import numpy as np

RING_M, COVERED, ROOF_M = 8.0, 7, 30.0       # roofed over at most of 8 points this far around: no eave, canopy edge or facade


def look(points, T, lift=0.05):
    """[(metres up to the ceiling or None, roofed over all around?)] for each point (x, y, z). T: triangles (n, 3, 3). The ceiling's
    height is the middle one of those around the point: right above it may hang its own fixture."""
    points = [tuple(float(v) for v in p) for p in points]
    if not points or not len(T):
        return [(None, False)] * len(points)
    P = np.array(points); reach = RING_M + 0.01
    lo, hi = T.min(1), T.max(1)
    k = (hi[:, 1] > P[:, 1].min()) & (hi[:, 0] >= P[:, 0].min() - reach) & (lo[:, 0] <= P[:, 0].max() + reach) \
        & (hi[:, 2] >= P[:, 2].min() - reach) & (lo[:, 2] <= P[:, 2].max() + reach)
    T, lo, hi = T[k], lo[k], hi[k]
    a, b, c = T[:, 0], T[:, 1], T[:, 2]
    det = (b[:, 0] - a[:, 0]) * (c[:, 2] - a[:, 2]) - (c[:, 0] - a[:, 0]) * (b[:, 2] - a[:, 2])
    k = np.abs(det) > 1e-9                                   # walls have no plan area
    a, b, c, det, lo, hi = a[k], b[k], c[k], det[k], lo[k], hi[k]

    def above(near, x, y, z):
        k = near[(lo[near, 0] <= x) & (hi[near, 0] >= x) & (lo[near, 2] <= z) & (hi[near, 2] >= z)]
        u = ((x - a[k, 0]) * (c[k, 2] - a[k, 2]) - (c[k, 0] - a[k, 0]) * (z - a[k, 2])) / det[k]
        v = ((b[k, 0] - a[k, 0]) * (z - a[k, 2]) - (x - a[k, 0]) * (b[k, 2] - a[k, 2])) / det[k]
        h = a[k, 1] + u * (b[k, 1] - a[k, 1]) + v * (c[k, 1] - a[k, 1]) - y
        h = h[(u >= -1e-6) & (v >= -1e-6) & (u + v <= 1 + 1e-6) & (h > lift)]
        return float(h.min()) if len(h) else None

    out = []
    for x, y, z in points:
        near = np.nonzero((hi[:, 1] > y) & (lo[:, 0] <= x + reach) & (hi[:, 0] >= x - reach) & (lo[:, 2] <= z + reach) & (hi[:, 2] >= z - reach))[0]
        ring = [above(near, x + RING_M * math.cos(t), y, z + RING_M * math.sin(t)) for t in np.arange(8) * math.pi / 4]
        ring = sorted(r for r in ring if r is not None and r <= ROOF_M)
        out.append((ring[len(ring) // 2] if ring else None, len(ring) >= COVERED))
    return out


def standing(points, T, ring_m=6.0, lift=0.5):
    """[(open sky above?, metres above what is around)] for each point: nothing of T higher than lift over the point itself, and
    the point's height over the middle of the highest surfaces at 8 points ring_m around it (None where nothing is around)"""
    points = [tuple(float(v) for v in p) for p in points]
    if not points or not len(T):
        return [(True, None)] * len(points)
    a, b, c = T[:, 0], T[:, 1], T[:, 2]
    det = (b[:, 0] - a[:, 0]) * (c[:, 2] - a[:, 2]) - (c[:, 0] - a[:, 0]) * (b[:, 2] - a[:, 2])
    k = np.abs(det) > 1e-9
    a, b, c, det = a[k], b[k], c[k], det[k]; lo, hi = np.minimum(np.minimum(a, b), c), np.maximum(np.maximum(a, b), c)

    def heights(x, z):
        k = np.nonzero((lo[:, 0] <= x) & (hi[:, 0] >= x) & (lo[:, 2] <= z) & (hi[:, 2] >= z))[0]
        u = ((x - a[k, 0]) * (c[k, 2] - a[k, 2]) - (c[k, 0] - a[k, 0]) * (z - a[k, 2])) / det[k]
        v = ((b[k, 0] - a[k, 0]) * (z - a[k, 2]) - (x - a[k, 0]) * (b[k, 2] - a[k, 2])) / det[k]
        h = a[k, 1] + u * (b[k, 1] - a[k, 1]) + v * (c[k, 1] - a[k, 1])
        return h[(u >= -1e-6) & (v >= -1e-6) & (u + v <= 1 + 1e-6)]

    out = []
    for x, y, z in points:
        over = heights(x, z)
        ring = [heights(x + ring_m * math.cos(t), z + ring_m * math.sin(t)) for t in np.arange(8) * math.pi / 4]
        ring = [float(h.max()) for h in ring if len(h)]
        out.append((not (over > y + lift).any(), y - float(np.median(ring)) if ring else None))
    return out
