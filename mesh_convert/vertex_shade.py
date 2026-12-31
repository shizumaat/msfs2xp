"""Colours painted on a model's vertices, baked into textures (shizumaat fork, owner 2026-12-19).

MSFS multiplies a part's texture by its COLOR_0; MK-Studios and Jetbeam shade walls, garages and clutter that way (LIRF 15 % and
LPPT 23 % of all surface). X-Plane's OBJ has no vertex colour. Nearly every face is one shade (a visible gradient inside a face
covers 0.4 % of LIRF's surface and 0.2 % of LPPT's), so split() sorts a material's triangles into a few shades and gives each a
copy of the material with the shade in its baseColorFactor, which the converter already bakes into a texture copy.

Ground layers are left alone: ground_bake reads their colours per vertex. Blended materials too (decals), but for untextured glass,
whose tint is painted there (_tinted_glass)."""
import numpy as np

from .lod_sheet import _add, _prims

# Greys: few steps, the same for every model, because each is one more copy of a texture that models share (six steps, coloured ones
# too, took LIRF's textures from 1.9 to 4.8 gigapixels). Copies over SHADED_SIDE pixels are half size.
# Colours keep their hue (owner 2026-12-22, KMRY's Del Monte Aviation: "a sickly greenish yellow"): on three steps a channel its tan
# walls (.80, .62, .36) became olive (.6, .6, .25), the hangar's tan sheet pink, and its dark green window frames grey. A coloured
# shade is the mean of what was painted, to 1/COLOUR_STEPS as the eye sees it (sRGB), so near-equal paints still share a copy.
STEPS, COLOUR_STEPS, SAME = np.array([0.05, 0.2, 0.45, 0.72, 1.0]), 20, 0.1
# A shade needs LEAST_M2, or SMALL_SHARE of a small part: lamps, ash cans and trash cans never have 2 m2 (KMRY's bronze lamps, 0.8 m2
# painted 3 %, came out in the texture's own near white).
MAX_SHADES, GREY, LEAST_SHARE, LEAST_M2, SMALL_SHARE, GROUND_M = 3, 0.06, 0.08, 2.0, 0.25, 0.5
SHADED_SIDE, TAG = 1024, "_shade"


def _colours(gltf, buffers, read, i):
    """COLOR_0 as 0..1 floats; MSFS stores half floats labelled unsigned short"""
    a = gltf["accessors"][i]
    if a["componentType"] == 5123 and not a.get("normalized"):
        gltf["accessors"].append(dict(a, componentType=5122))
        C = read(gltf, buffers, len(gltf["accessors"]) - 1, force_normalized=True); gltf["accessors"].pop()
        return C
    return read(gltf, buffers, i, force_normalized=True)


def _seen(c):
    """linear to sRGB: even steps to the eye"""
    return np.where(c <= .0031308, c * 12.92, 1.055 * np.maximum(c, 1e-9) ** (1 / 2.4) - .055)


def _linear(s):
    return np.where(s <= .04045, s / 12.92, ((s + .055) / 1.055) ** 2.4)


def _shades(c, area):
    """each triangle's shade (linear): a grey step, or for clearly coloured ones the mean colour of the paints close to it"""
    m = c.mean(1)[:, None]; out = np.repeat(STEPS[np.abs(m - STEPS).argmin(1)][:, None], 3, 1); s = _seen(c)
    left = np.ptp(s, axis=1) >= GREY; Q, inv = np.unique((s * COLOUR_STEPS).round(), axis=0, return_inverse=True); inv = inv.reshape(-1)
    w = np.bincount(inv, weights=area * left, minlength=len(Q)); done = np.zeros(len(Q), bool); has = np.bincount(inv, weights=left, minlength=len(Q)) > 0
    for k in np.argsort(-w):                                       # the most painted colour first, with its near ones
        if done[k] or not has[k]:
            continue
        near = ~done & has & (np.abs(Q - Q[k]).max(1) / COLOUR_STEPS <= SAME); done |= near; t = left & near[inv]
        mean = np.average(c[t], axis=0, weights=area[t] + 1e-9)
        out[t] = _linear((_seen(mean) * COLOUR_STEPS).round() / COLOUR_STEPS)
    return out


# Glass (owner 2026-12-31, EFHK: "most glass seems nearly completely transparent"): MSFS darkens what is behind a pane by its tint,
# and MK-STUDIOS paints it on the vertices of one white 15 % material: (.08, .20, .20) is a wall of dark green glass. X-Plane only
# has colour and opacity: the pane hides what the tint takes away. Vertex alpha says how much of it counts. A painted colour is shown at
# its own strength, as warm room light comes through it (ROOM): at a fixed dark level the panes read black (owner 2026-12-31: "not
# nearly as green as in MSFS"), and X-Plane's panes mirror a blue sky where MSFS's show the room. Grey tints stay at GLASS_TOP.
ROOM = np.array([1.0, .93, .78])
GLASS_TOP, GLASS_MOST, CLEAR = 64 / 255, 0.95, 0.9          # the pane's brightest channel (sRGB), most opaque, and the tint that is none
LUMA = np.array([.2126, .7152, .0722])


def _is_tinted_kind(m):
    return (m.get("alphaMode") == "BLEND" and "baseColorTexture" not in (m.get("pbrMetallicRoughness") or {})
            and any("glass" in k.lower() for k in (m.get("extensions") or {})))


def _glass_shades(c, area):
    """each triangle's glass (r, g, b linear, opacity) from its painted (r, g, b, a); opacity 0: as the material says"""
    hide = np.clip(c[:, 3], 0, 1) * (1 - c[:, :3] @ LUMA); s = _seen(c[:, :3]); top = s.max(1, keepdims=True)
    hue = np.where(top > 1e-3, s / np.maximum(top, 1e-3), 1.0)          # black glass has no hue: grey
    grey = (np.ptp(hue, axis=1) < .1)[:, None]
    rgb = np.where(grey, (hue * 10).round() / 10 * GLASS_TOP, (_seen(c[:, :3] * ROOM) * 32).round() / 32)
    out = np.c_[_linear(rgb), np.minimum((hide * 10).round() / 10, GLASS_MOST)]
    out[hide < 1 - CLEAR] = [1, 1, 1, 0]
    return out


def split(gltf, buffers, world, read):
    """Give shaded triangles materials of their own, in place. Returns how many materials were added."""
    mats = gltf.get("materials") or []; jobs = {}; seen = set(); pos, col = {}, {}
    for W, p in _prims(gltf, world):
        i, m = p["attributes"].get("COLOR_0"), p.get("material")
        if i is None or m is None or m >= len(mats) or id(p) in seen or (
                mats[m].get("alphaMode") == "BLEND" and not _is_tinted_kind(mats[m])):
            continue
        seen.add(id(p)); a = p["attributes"]["POSITION"]
        if a not in pos:
            pos[a] = read(gltf, buffers, a)
        if i not in col:
            col[i] = np.clip(np.nan_to_num(_colours(gltf, buffers, read, i), nan=1.0), 0, 1)
        e = (p.get("extras") or {}).get("ASOBO_primitive") or {}
        I = read(gltf, buffers, p["indices"]).astype(np.int64).reshape(-1); s = e.get("StartIndex", 0)
        I = I[s:s + e["PrimitiveCount"] * 3] if "PrimitiveCount" in e else I[s:]
        T = I[:len(I) // 3 * 3].reshape(-1, 3); base = e.get("BaseVertexIndex", 0)
        if not len(T) or T.max() + base >= min(len(pos[a]), len(col[i])):
            continue
        V = pos[a][T + base] @ W[:3, :3].T + W[:3, 3]
        glass = _is_tinted_kind(mats[m])
        if np.ptp(V[:, :, 1]) < GROUND_M and not glass:
            continue
        area = np.linalg.norm(np.cross(V[:, 1] - V[:, 0], V[:, 2] - V[:, 0]), axis=1) / 2
        c = col[i] if col[i].shape[1] > 3 else np.c_[col[i], np.ones(len(col[i]))]
        jobs.setdefault(m, []).append((p, T, base, c[T + base].mean(1)[:, :4 if glass else 3], area))
    added = 0
    for m, parts in jobs.items():
        A = np.concatenate([x[4] for x in parts]); glass = _is_tinted_kind(mats[m])
        S = (_glass_shades if glass else _shades)(np.vstack([s for *_, s, _ in parts]), A); plain = lambda u: (u[:3] == 1).all()
        near = (lambda u: np.concatenate([_seen(u[..., :3]), u[..., 3:] * 4], -1)) if glass else _seen          # glass: how much it hides comes first
        U, inv = np.unique(S, axis=0, return_inverse=True); inv = inv.reshape(-1); w = np.bincount(inv, weights=A)
        big = [k for k in np.argsort(-w) if w[k] >= max(min(LEAST_M2, SMALL_SHARE * w.sum()), LEAST_SHARE * w.sum())][:MAX_SHADES]
        if not big or (len(big) == 1 and plain(U[big[0]])):
            continue
        to = np.array([big[int(np.abs(near(U[big]) - near(u)).sum(-1).argmin())] for u in U]); lab = to[inv]; mat_of = {}
        for k in big:
            if plain(U[k]):
                mat_of[k] = m; continue
            c = dict(mats[m]); pbr = dict(c.get("pbrMetallicRoughness") or {}); f = list(pbr.get("baseColorFactor") or [1, 1, 1, 1])
            alpha = f[3] if len(f) > 3 else 1.0
            pbr["baseColorFactor"] = [float(f[j] * U[k][j]) for j in range(3)] + [float(max(alpha, U[k][3])) if glass else alpha]
            c["pbrMetallicRoughness"] = pbr; c["name"] = f"{c.get('name') or 'material'}{TAG}" + "".join(
                f"{round(x * 100):02d}" for x in (U[k][:1] if np.ptp(U[k]) == 0 else U[k]))
            if glass: c["name"] = f"{mats[m].get('name') or 'material'}{TAG}" + "".join(f"{round(x * 255):02x}" for x in [*_seen(U[k][:3]), U[k][3]])
            mats.append(c); mat_of[k] = len(mats) - 1; added += 1
        at = 0
        for p, T, base, s, _ in parts:
            mine = lab[at:at + len(T)]; at += len(T); ks = list(np.unique(mine)); more = []
            for n, k in enumerate(ks):
                tri = T[mine == k]; gltf["accessors"].append(_add(gltf, buffers, tri.reshape(-1, 1).astype("<u4"), "SCALAR"))
                q = p if n == 0 else dict(p, attributes=dict(p["attributes"]))
                new = dict(indices=len(gltf["accessors"]) - 1, material=mat_of[k], extras=dict(p.get("extras") or {}, ASOBO_primitive=dict(
                    StartIndex=0, PrimitiveCount=len(tri), BaseVertexIndex=base)))
                more.append((q, new))
            for q, new in more:
                q.update(new)
            if len(more) > 1:
                for mesh in gltf["meshes"]:
                    if any(x is p for x in mesh.get("primitives", [])):
                        mesh["primitives"] += [q for q, _ in more[1:]]
    return added
