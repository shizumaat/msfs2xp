"""Decals that lie on a model's own walls and roofs (fork, owner 2026-12-22: "needs the little details ... dirt/rain stains").

A decal-named material away from the ground was always left out as a "projector", a sheet floating over what it is thrown on. Gaya's
KMRY draws its rain streaks and grime as real faces 1-2 mm off the walls instead: 1,650 m2 on Del Monte Aviation, 6,900 m2 on
the hangar next to it, all dropped. on_surface() tells the two apart by where the faces are; lay() puts the kept ones LIFT_M in front of the wall.

Upright decals are never ground paint: the picture on a parking sign, the number on a belt loader. Nor are stains on a pitched roof. They
have no level part, so no height to compare with the ground, and were draped: 229 of KMRY's objects, every sign face among them, lay flat in
the road under a blank plate. off_ground() finds such triangles, and split() parts them from paint of the same material that is on the ground.
"""
import copy

import numpy as np

NEAR_M, MOST, SAMPLES, LIFT_M, POLY_OS = 0.05, 0.6, 150, 0.006, 2
UP_M, LEAST = 2.0, 0.02            # paint this far above the model's foot is on the model; a smaller share of the area stays with the rest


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


def off_ground(builder, sheet):
    """per triangle: stands up or, unless the whole model is a sheet that follows the ground, lies above UP_M; with the areas"""
    T = _triangles(builder); n, a = _normals(T); up = np.abs(n[:, 1]) < .5
    return up if sheet else up | (T[:, :, 1].min(1) > UP_M), a


def split(builders, sheet=False):
    """{key: builder}: the part of each ground decal that is not on the ground gets a builder of its own. Returns the off-ground ones."""
    out = []
    for key, b in list(builders.items()):
        if not b.is_decal or not b.indices:
            continue
        off, a = off_ground(b, sheet); share = a[off].sum() / max(a.sum(), 1e-12)
        if share < LEAST:
            continue
        if share <= 1 - LEAST:
            d = copy.copy(b); I = np.asarray(b.indices, int); shape = I.shape; T = I.reshape(-1, 3); used, new = np.unique(T[off], return_inverse=True)
            for k in ("vertices", "normals", "uvs", "authored_ys"):
                v = getattr(b, k, None)
                if v is not None and len(v) == len(b.vertices):
                    setattr(d, k, [v[i] for i in used])
            back = (lambda t: [tuple(r) for r in t.tolist()]) if len(shape) == 2 else (lambda t: t.reshape(-1).tolist())
            d.indices, b.indices = back(new.reshape(-1, 3)), back(T[~off]); d.name = f"{b.name}_up"; d.vertex_blocks, d.block_footprint_areas = {}, []
            builders[(key if isinstance(key, tuple) else (key,)) + ("up",)] = d; b = d
        b.is_decal = b.is_near_ground_flat = b.all_source_nodes_flat = False; b.is_dropped_elevated_decal = True; out.append(b)
    return out


def lay(builders, sheet=False):
    """Keep the decals that lie on the model, a hair in front of it. builders: {key: builder}. Returns how many.

    Call it before what is draped is decided."""
    was_paint = {id(b) for b in split(builders, sheet)}
    there = [b for b in builders.values() if b.indices and b.is_dropped_elevated_decal and (b.alpha_mode == "BLEND" or id(b) in was_paint)]
    faces = surfaces(builders.values()) if there else None; kept = 0
    for b in there:
        # a decal model with nothing under it (a number for another model's vehicle) and a cut-out or solid face are real faces too
        if on_surface(b, faces) or (id(b) in was_paint and (b.alpha_mode != "BLEND" or not len(faces[0]))):
            V, N = np.asarray(b.vertices, float), np.asarray(b.normals, float)
            b.vertices = [tuple(v) for v in V + N * LIFT_M]; b.is_dropped_elevated_decal = False; b.poly_os = POLY_OS; b.no_shadow = True; kept += 1
    return kept
