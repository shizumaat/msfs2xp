"""ASOBO_material_detail_map colours blended into the base texture (shizumaat fork, owner 2026-12-19: "could we merge the two
textures during the conversion to create one layer for x-plane?").

MSFS lays a second, tiling texture over a wall's own (KDFW's terminals: soft grime, its alpha the strength, repeating every 1.2 to
2.3 tiles of the wall). X-Plane's OBJ has one colour texture and one set of UVs, so the two become one picture. Where the grime is
broader than one tile, the picture covers TILES tiles each way and the UVs shrink to match; its repeat is rounded to fit that.

MODE "layer" keeps the second texture as a layer instead: X-Plane 12.1 lays a grey pattern over an object's texture at any repeat
(DECAL_PARAMS: mid-grey changes nothing), so the grime becomes such a pattern: full sharpness, its own repeat, one small file."""
import io
import os

import numpy as np
from PIL import Image

MAX_SIDE, MAX_REPEATS = 4096, 4       # a finer pattern (ESSA's asphalt grain, 15 a tile) would blur to an even tint
LEAST_STRENGTH = 0.02
MODE = os.environ.get("MSFS2XP_DETAIL", "layer")        # "layer" or "merge"


def grey(detail, base_rgb):
    """the detail as X-Plane's grey pattern: 127 where it leaves a wall of colour base_rgb (0..255) alone, darker where it dirties it"""
    d = np.asarray(detail, np.float32) / 255; w = np.array([.2126, .7152, .0722], np.float32)
    was = max(float(np.asarray(base_rgb, np.float32) @ w) / 255, 0.05); now = was * (1 - d[..., 3]) + (d[..., :3] @ w) * d[..., 3]
    return (127.5 * now / was).clip(0, 255).round().astype(np.uint8)


def line(scale, name):
    return f"DECAL_PARAMS {scale:.3f} 0 0 0 0 0 0 0 0 0 0 0 0 1 ../textures/{name}"


def layout(scale, side):
    """(tiles per side, repeats of the detail over them): the fewest tiles that hold the pattern within a quarter of its size"""
    for k in (1, 2):
        n = max(1, round(k * scale))
        if abs(n / (k * scale) - 1) <= (0.12 if k == 1 else 0.25) or k * 2 * side > 2 * MAX_SIDE:
            return k, n
    return 2, max(1, round(2 * scale))


def blend(base, detail, scale, linear, srgb):
    """(base with the detail over it, tiles per side); RGBA uint8 arrays"""
    k, n = layout(scale, base.shape[0]); h, w = base.shape[:2]
    H, W = min(h * k, MAX_SIDE), min(w * k, MAX_SIDE); cell = max(1, round(W / n)), max(1, round(H / n))
    out = np.tile(base, (k, k, 1))
    if out.shape[:2] != (H, W):
        out = np.asarray(Image.fromarray(out, "RGBA").resize((W, H), Image.BOX))
    d = np.asarray(Image.fromarray(detail, "RGBA").resize(cell, Image.BILINEAR))
    d = np.tile(d, (H // cell[1] + 1, W // cell[0] + 1, 1))[:H, :W].astype(np.float32) / 255
    b = out.astype(np.float32) / 255; a = d[..., 3:]
    rgb = srgb(linear(b[..., :3]) * (1 - a) + linear(d[..., :3]) * a)
    return np.dstack([(rgb * 255 + .5).clip(0, 255).astype(np.uint8), out[..., 3]]), k


def repeat(img, k):
    """a normal or night map tiled like the base"""
    w, h = img.size; out = Image.new(img.mode, (w * k, h * k))
    for i in range(k):
        for j in range(k):
            out.paste(img, (i * w, j * h))
    return out.resize((min(w * k, MAX_SIDE), min(h * k, MAX_SIDE)), Image.BOX) if max(w, h) * k > MAX_SIDE else out


def scale_of(detail):
    s = detail.get("UVScale")
    s = s[0] if isinstance(s, (list, tuple)) and s else s
    return abs(float(s)) if isinstance(s, (int, float)) and s else 1.0


def wanted(mat):
    """the material's detail map when it lies over a base texture of its own and has no mask saying where, or None"""
    d = (mat.get("extensions") or {}).get("ASOBO_material_detail_map") or {}
    if "index" not in (d.get("detailColorTexture") or {}) or "baseColorTexture" not in (mat.get("pbrMetallicRoughness") or {}):
        return None
    if "blendMaskTexture" in d or not 0 < scale_of(d) <= (MAX_REPEATS if MODE == "merge" else 40) or mat.get("alphaMode", "OPAQUE") == "BLEND":
        return None
    return d


def read(path, decode_dds):
    """a texture file as an image, a passed-through .dds too"""
    b = path.read_bytes()
    if b[:4] == b"DDS ":
        tmp = path.with_name(f"{path.stem}.{np.random.default_rng().integers(1 << 62):x}.png"); decode_dds(b, tmp)
        try:
            return Image.open(io.BytesIO(tmp.read_bytes())).convert("RGBA")
        finally:
            tmp.unlink(missing_ok=True)
    return Image.open(io.BytesIO(b)).convert("RGBA")
