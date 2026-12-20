"""Window frames painted on see-through glass. X-Plane's glass replaces the package's pane texture with one plain look, so the
frames painted on it disappeared (owner 2026-12-20, KMSP: "all the concourses are missing their window mullions"; Flightbeam
paints them solid, alpha 1, on panes of alpha 0.85). Each such glass surface gets a second one in its place that holds only the
frames, cut out, so they stay solid by day and night while the glass keeps X-Plane's look."""
import re

import numpy as np
from PIL import Image

from .rooms import _half

GLASS = re.compile(r"glass|glaz|window", re.I)
NAME = "framelines"                             # no 'glass' in it: xp_rules goes by names
SOLID, PANE_LEAST, FRAME_SHARE, APART = .95, .3, (.03, .6), 12


def frames(rgba, uv=None):
    """(H, W, 4) holding only the solid frames between see-through panes, or None when the texture has none. uv: (n, 2) places the
    glass uses (v down), so the rest of an atlas doesn't count."""
    a = rgba.astype(np.float32); H, W = a.shape[:2]
    px = a.reshape(-1, 4) if uv is None else a[(uv[:, 1] % 1 * H).astype(int) % H, (uv[:, 0] % 1 * W).astype(int) % W]
    if not len(px):
        return None
    solid = px[:, 3] >= SOLID * 255; pane = ~solid & (px[:, 3] > 12)
    if pane.mean() < PANE_LEAST or not FRAME_SHARE[0] <= solid.mean() <= FRAME_SHARE[1]:
        return None
    glass = np.median(px[pane], 0)
    if glass[3] > .93 * 255 or np.abs(np.median(px[solid][:, :3], 0) - glass[:3]).max() < APART:
        return None
    keep = ((a[..., 3] - glass[3]) / (255 - glass[3]) >= .5) & (np.abs(a[..., :3] - glass[:3]).max(-1) >= APART)
    out = rgba.copy(); out[..., 3] = np.where(keep, 255, 0)
    out[~keep, :3] = np.median(a[keep][:, :3], 0).astype(np.uint8) if keep.any() else 0       # smaller sizes blend in no glass colour
    return out


def _places(gltf, buffers, read, p, tex, n=3000):
    """(n, 2) texture places spread over a primitive by area"""
    a = p["attributes"]; key = f"TEXCOORD_{tex.get('texCoord', 0)}"; e = (p.get("extras") or {}).get("ASOBO_primitive") or {}
    if key not in a or p.get("mode", 4) != 4 or "indices" not in p:
        return None
    I = read(gltf, buffers, p["indices"]).astype(np.int64).reshape(-1); s = e.get("StartIndex", 0)
    I = I[s:s + e["PrimitiveCount"] * 3] if "PrimitiveCount" in e else I[s:]
    I = I[:len(I) // 3 * 3] + e.get("BaseVertexIndex", 0); P = np.asarray(read(gltf, buffers, a["POSITION"]), float)
    if not len(I) or I.max() >= len(P):
        return None
    T, U = P[I].reshape(-1, 3, 3), _half(gltf, buffers, read, a[key])[I].reshape(-1, 3, 2)
    A = np.linalg.norm(np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]), axis=1)
    if A.sum() <= 0:
        return None
    rng = np.random.default_rng(0); t = rng.choice(len(T), n, p=A / A.sum()); r = rng.random((n, 2)); q = np.sqrt(r[:, :1])
    uv = (np.concatenate([1 - q, q * (1 - r[:, 1:]), q * r[:, 1:]], 1)[:, :, None] * U[t]).sum(1)
    x = (tex.get("extensions") or {}).get("KHR_texture_transform") or {}
    return uv * np.array(x.get("scale", [1, 1])) + np.array(x.get("offset", [0, 0]))


def add(gltf, buffers, read, image_of, textures_dir, cache):
    """Give the glass with painted frames its frames. image_of(texture index) -> (image index, file name in textures_dir);
    cache: convert's {image index: file name}. Returns how many surfaces got them."""
    mats = gltf.get("materials") or []; use = {}
    for me in gltf.get("meshes") or []:
        for p in me.get("primitives", []):
            m = p.get("material")
            if m is None or m >= len(mats) or mats[m].get("alphaMode") != "BLEND":
                continue
            tex = (mats[m].get("pbrMetallicRoughness") or {}).get("baseColorTexture") or {}
            if "index" in tex and "ASOBO_material_parallax_window" not in (mats[m].get("extensions") or {}):
                use.setdefault(m, []).append((me, p, tex))
    added = 0
    for m, ps in use.items():
        tex = ps[0][2]; idx, name = image_of(tex["index"])
        if name is None or not (GLASS.search(mats[m].get("name") or "") or GLASS.search(name)):
            continue
        uv = [u for _, p, _ in ps if (u := _places(gltf, buffers, read, p, tex)) is not None]
        try:
            with Image.open(textures_dir / name) as im:
                rgba = np.asarray(im.convert("RGBA"))
        except Exception:
            continue
        out = frames(rgba, np.concatenate(uv)) if uv else None
        if out is None:
            continue
        file = f"{name.rsplit('.', 1)[0]}_{NAME}.png"
        if not (textures_dir / file).exists():
            part = textures_dir / f"{file}.{id(gltf)}.part"; Image.fromarray(out, "RGBA").save(part, "PNG"); part.replace(textures_dir / file)
        gltf["images"].append({"name": file[:-4]}); cache[len(gltf["images"]) - 1] = file
        gltf["textures"].append({"source": len(gltf["images"]) - 1}); pbr = mats[m]["pbrMetallicRoughness"]
        mats.append({"name": f"{NAME}{m}", "alphaMode": "MASK", "alphaCutoff": .5, "doubleSided": True,
                     "pbrMetallicRoughness": {"baseColorTexture": dict(tex, index=len(gltf["textures"]) - 1), "metallicFactor": 0.0,
                                              "roughnessFactor": .6, "baseColorFactor": list(pbr.get("baseColorFactor", [1, 1, 1, 1]))[:3] + [1.0]}})
        for me, p, _ in ps:
            me["primitives"].append(dict(p, material=len(mats) - 1)); added += 1
    return added
