"""Decals that lie on a model's own walls and roofs (fork, owner 2026-12-22: "needs the little details ... dirt/rain stains").

A decal-named material away from the ground was always left out as a "projector", a sheet floating over what it is thrown on. Gaya's
KMRY draws its rain streaks and grime as real faces 1-2 mm off the walls instead: 1,650 m2 on Del Monte Aviation, 6,900 m2 on
the hangar next to it, all dropped. on_surface() tells the two apart by where the faces are; lay() puts the kept ones LIFT_M in front of the wall.
"""
import numpy as np

NEAR_M, MOST, SAMPLES, LIFT_M, POLY_OS = 0.05, 0.6, 150, 0.006, 2


def _triangles(b):
    V = np.asarray(b.vertices, float)[:, :3]
    return V[np.asarray(b.indices, int).reshape(-1, 3)]


def _normals(T):
    n = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]); L = np.linalg.norm(n, axis=1)
    return n / np.maximum(L, 1e-12)[:, None], L / 2


def surfaces(builders):
    """(triangles, unit normals) of what a decal can lie on: the model's solid, still parts"""
    P = [_triangles(b) for b in builders if b.indices and b.alpha_mode != "BLEND" and not b.is_dropped_elevated_decal and not b.is_decal
         and not (b.anim_rotate_keys or b.anim_translate_keys)]
    if not P:
        return np.zeros((0, 3, 3)), np.zeros((0, 3))
    T = np.concatenate(P); n, a = _normals(T); ok = a > 1e-8
    return T[ok], n[ok]


def on_surface(builder, faces):
    """True when most of the decal's area lies within NEAR_M of the model's own faces, turned the same way"""
    T, n = faces
    if not len(T) or not builder.indices:
        return False
    D = _triangles(builder); dn, area = _normals(D)
    if area.sum() < 1e-6:
        return False
    pick = np.searchsorted(np.cumsum(area), (np.arange(SAMPLES) + .5) / SAMPLES * area.sum()).clip(0, len(D) - 1)      # even over the area
    at, times = np.unique(pick, return_counts=True); hit = 0; far = (T * n[:, None]).sum(2)[:, 0]
    for k, w in zip(at, times):
        c = D[k].mean(0); gap = n @ c - far; near = np.flatnonzero((np.abs(gap) < NEAR_M) & (n @ dn[k] > .9))
        q, m = T[near], n[near]; p = c - gap[near, None] * m; inside = np.ones(len(near), bool)
        for a in range(3):
            e = q[:, (a + 1) % 3] - q[:, a]; inside &= (np.cross(e, p - q[:, a]) * m).sum(1) > -1e-3 * np.linalg.norm(e, axis=1)
        hit += w * bool(inside.any())
    return hit >= MOST * times.sum()


def lay(builders):
    """Keep the dropped decals that lie on the model, a hair in front of it. Returns how many."""
    dropped = [b for b in builders if b.is_dropped_elevated_decal and b.alpha_mode == "BLEND" and b.indices]
    faces = surfaces(builders) if dropped else None; kept = 0
    for b in dropped:
        if on_surface(b, faces):
            V, N = np.asarray(b.vertices, float), np.asarray(b.normals, float)
            b.vertices = [tuple(v) for v in V + N * LIFT_M]; b.is_dropped_elevated_decal = False; b.poly_os = POLY_OS; b.no_shadow = True; kept += 1
    return kept
