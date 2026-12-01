"""Photorealistic 3D physical-world photo presentation scenes (exact CPU NumPy & CUDA/MPS PyTorch parity).

All 10 physical scenes adhere to real-world optics and materials:
- Printed photographs stay permanently locked inside paper/emulsion fibers (zero digital zooming inside print borders).
- Real multi-plane 3D camera ray intersection (horizontal & tilted planes, parallax shadows, curved/beveled surfaces).
- Tactile procedural studio materials (oiled walnut, Venetian plaster, Belgian linen, mitered oak & brass, glazed ceramic).

Upgraded existing modes (4):
  1. passepartout_shadowbox — 3D mitered oak/brass shadowbox with recessed print, deep 45° mat parallax & museum glass
  2. vintage_postcard_deck  — 3D walnut desk with thick linen travel postcards, postmark card, live shadow & 3D orbit
  3. museum_acrylic_float   — 3D beveled Diasec acrylic block + brass wall standoffs over Venetian plaster + 3D orbit
  4. polaroid_scrapbook     — 3D glossy SX-70 instant-film prints with subtle physical curl resting on studio linen desk

Brand-new 3D physical modes (6):
  5. museum_easel_studio    — Mitered oak & brass frame leaning 10° on sunlit oak console with drifting foliage shadows
  6. analog_projector_slide — 35mm Leica slide optically projected onto warm textured plaster with focus lock & dust motes
  7. linen_portfolio_box    — Open Belgian linen museum clamshell box on walnut desk with stacked rag prints & silk ribbon
  8. film_contact_loupe_3d  — 3D angled backlit 5000K lightbox with 120 film strip & gliding convex brass optical loupe
  9. sunlit_glass_vitrine   — Recessed matted print under crystal-clear beveled architectural glass top with 3D sky parallax
 10. darkroom_tray_ripples  — Fiber-base print submerged in glazed ceramic darkroom tray with refractive liquid ripples
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Callable, Optional

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageOps

try:
    import torch
    import torch.nn.functional as F
except Exception:  # pragma: no cover
    torch = None  # type: ignore[assignment]
    F = None  # type: ignore[assignment]


PHYSICAL_3D_UPGRADED_MODES: tuple[str, ...] = (
    "passepartout_shadowbox",
    "vintage_postcard_deck",
    "museum_acrylic_float",
    "polaroid_scrapbook",
)

PHYSICAL_3D_NEW_MODES: tuple[str, ...] = (
    "museum_easel_studio",
    "analog_projector_slide",
    "linen_portfolio_box",
    "film_contact_loupe_3d",
    "sunlit_glass_vitrine",
    "darkroom_tray_ripples",
)

ALL_PHYSICAL_3D_MODES: frozenset[str] = frozenset(PHYSICAL_3D_UPGRADED_MODES + PHYSICAL_3D_NEW_MODES)


# ==============================================================================
# 1. SHARED 3D CAMERA MATH & EXACT BILINEAR SAMPLING (CPU <-> GPU PARITY)
# ==============================================================================


def make_3d_camera(
    pitch_deg: float,
    yaw_deg: float,
    cam_dist: float,
    f_len: float,
    target_xyz: tuple[float, float, float] = (0.0, 0.0, 0.0),
    roll_deg: float = 0.0,
) -> dict[str, Any]:
    """Build exact orthonormal right-handed camera basis `(right, down, fwd)` looking from +Z toward Z=0."""
    p_r = math.radians(pitch_deg)
    y_r = math.radians(yaw_deg)
    target = np.array(target_xyz, dtype=np.float32)
    cam_pos = np.array(
        [
            target[0] + cam_dist * math.sin(y_r),
            target[1] + cam_dist * math.sin(p_r) * math.cos(y_r),
            target[2] + cam_dist * math.cos(p_r) * math.cos(y_r),
        ],
        dtype=np.float32,
    )
    fwd = target - cam_pos
    fwd = fwd / max(1e-6, float(np.linalg.norm(fwd)))
    world_down = np.array([0.0, 1.0, 0.0], dtype=np.float32)
    right = np.cross(fwd, world_down)
    right = right / max(1e-6, float(np.linalg.norm(right)))
    down = np.cross(right, fwd)
    down = down / max(1e-6, float(np.linalg.norm(down)))
    if abs(roll_deg) > 1e-4:
        r_r = math.radians(roll_deg)
        cr, sr = math.cos(r_r), math.sin(r_r)
        right_new = right * cr + down * sr
        down = -right * sr + down * cr
        right = right_new
    return {
        "cam_pos": cam_pos,
        "right": right,
        "down": down,
        "fwd": fwd,
        "f_len": float(f_len),
    }


def bilinear_sample_np(src: np.ndarray, gx: np.ndarray, gy: np.ndarray) -> np.ndarray:
    """Exact NumPy equivalent of PyTorch `F.grid_sample(..., mode='bilinear', padding_mode='zeros', align_corners=False)`."""
    sh, sw = src.shape[0], src.shape[1]
    u = (gx + 1.0) * (0.5 * float(sw)) - 0.5
    v = (gy + 1.0) * (0.5 * float(sh)) - 0.5
    x0 = np.floor(u).astype(np.int32)
    y0 = np.floor(v).astype(np.int32)
    wx = (u - x0).astype(np.float32)
    wy = (v - y0).astype(np.float32)
    x1 = x0 + 1
    y1 = y0 + 1

    def _fetch(yi: np.ndarray, xi: np.ndarray) -> np.ndarray:
        valid = (xi >= 0) & (xi < sw) & (yi >= 0) & (yi < sh)
        xc = np.clip(xi, 0, sw - 1)
        yc = np.clip(yi, 0, sh - 1)
        out = src[yc, xc].astype(np.float32)
        out[~valid] = 0.0
        return out

    c00 = _fetch(y0, x0)
    c10 = _fetch(y0, x1)
    c01 = _fetch(y1, x0)
    c11 = _fetch(y1, x1)
    if src.ndim == 3:
        w00 = ((1.0 - wx) * (1.0 - wy))[..., None]
        w10 = (wx * (1.0 - wy))[..., None]
        w01 = ((1.0 - wx) * wy)[..., None]
        w11 = (wx * wy)[..., None]
    else:
        w00 = (1.0 - wx) * (1.0 - wy)
        w10 = wx * (1.0 - wy)
        w01 = (1.0 - wx) * wy
        w11 = wx * wy
    return c00 * w00 + c10 * w10 + c01 * w01 + c11 * w11


def _rays_np(width: int, height: int, aspect: float, cam: dict[str, Any]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    sx = ((np.arange(width, dtype=np.float32) + 0.5) / float(width) - 0.5) * aspect
    sy = ((np.arange(height, dtype=np.float32) + 0.5) / float(height) - 0.5)
    sx_g = sx[None, :]
    sy_g = sy[:, None]
    f_len = float(cam["f_len"])
    fwd, right, down = cam["fwd"], cam["right"], cam["down"]
    dx = f_len * fwd[0] + sx_g * right[0] + sy_g * down[0]
    dy = f_len * fwd[1] + sx_g * right[1] + sy_g * down[1]
    dz = f_len * fwd[2] + sx_g * right[2] + sy_g * down[2]
    inv = 1.0 / np.sqrt(np.maximum(1e-10, dx * dx + dy * dy + dz * dz))
    return dx * inv, dy * inv, dz * inv


def _rays_torch(
    sx_g: Any,
    sy_g: Any,
    cam: dict[str, Any],
) -> tuple[Any, Any, Any]:
    f_len = float(cam["f_len"])
    fwd, right, down = cam["fwd"], cam["right"], cam["down"]
    dx = f_len * float(fwd[0]) + sx_g * float(right[0]) + sy_g * float(down[0])
    dy = f_len * float(fwd[1]) + sx_g * float(right[1]) + sy_g * float(down[1])
    dz = f_len * float(fwd[2]) + sx_g * float(right[2]) + sy_g * float(down[2])
    inv = torch.rsqrt((dx * dx + dy * dy + dz * dz).clamp_(min=1e-10))
    return dx * inv, dy * inv, dz * inv


def _smoothstep_np(edge0: float, edge1: float, x: np.ndarray) -> np.ndarray:
    t = np.clip((x - edge0) / max(1e-6, edge1 - edge0), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _smoothstep_torch(edge0: float, edge1: float, x: Any) -> Any:
    t = ((x - edge0) / max(1e-6, edge1 - edge0)).clamp(0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


# ==============================================================================
# 2. TACTILE PROCEDURAL STUDIO MATERIALS
# ==============================================================================


def build_walnut_tabletop_rgb(
    width: int,
    height: int,
    seed: int = 1202,
    base_rgb: tuple[float, float, float] = (48.0, 37.0, 29.0),
) -> Image.Image:
    """Sleek dark oiled walnut studio tabletop with elongated horizontal wood grain & soft 50mm lens falloff."""
    rng = np.random.default_rng(seed)
    gw, gh = max(128, width // 4), max(72, height // 4)
    yy, xx = np.mgrid[0:gh, 0:gw].astype(np.float32)
    nx = xx / max(1.0, float(gw - 1))
    ny = yy / max(1.0, float(gh - 1))

    coarse = rng.normal(0.0, 1.0, (max(8, gh // 3), max(6, gw // 24))).astype(np.float32)
    coarse_img = Image.fromarray(np.clip(coarse * 42.0 + 128.0, 0, 255).astype(np.uint8), mode="L").resize(
        (gw, gh), Image.Resampling.BICUBIC
    )
    warp = (np.asarray(coarse_img, dtype=np.float32) - 128.0) / 42.0
    fiber_phase = ny * 52.0 + 1.35 * warp + 0.30 * np.sin(nx * 2.6 + ny * 2.2)
    grain_bands = 0.52 * np.sin(fiber_phase) + 0.31 * np.sin(fiber_phase * 2.2 + 0.9) + 0.17 * np.sin(fiber_phase * 4.7)

    fine_rows = rng.normal(0.0, 1.0, (gh, max(10, gw // 18))).astype(np.float32)
    fine_img = Image.fromarray(np.clip(fine_rows * 36.0 + 128.0, 0, 255).astype(np.uint8), mode="L").resize(
        (gw, gh), Image.Resampling.BILINEAR
    )
    fine_streaks = (np.asarray(fine_img, dtype=np.float32) - 128.0) / 36.0

    win_light = 1.0 + 0.20 * np.exp(-(((nx - 0.24) / 0.50) ** 2 + ((ny - 0.16) / 0.48) ** 2))
    vign = 1.0 - 0.25 * (((nx - 0.48) * 1.15) ** 2 + ((ny - 0.48) * 1.15) ** 2)

    tone = grain_bands * 3.8 + fine_streaks * 2.4
    arr = np.empty((gh, gw, 3), dtype=np.float32)
    arr[:, :, 0] = (base_rgb[0] + tone * 1.14) * win_light * vign
    arr[:, :, 1] = (base_rgb[1] + tone * 0.94) * win_light * vign
    arr[:, :, 2] = (base_rgb[2] + tone * 0.76) * win_light * vign
    table = Image.fromarray(np.clip(arr, 10.0, 220.0).astype(np.uint8), mode="RGB").resize(
        (width, height), Image.Resampling.BICUBIC
    )
    table = table.filter(ImageFilter.GaussianBlur(radius=max(0.8, 1.3 * (width / 1920.0))))
    t_arr = np.asarray(table, dtype=np.float32)
    micro = rng.normal(0.0, 0.85, (height, width, 1)).astype(np.float32)
    return Image.fromarray(np.clip(t_arr + micro, 10.0, 230.0).astype(np.uint8), mode="RGB")


def build_plaster_wall_rgb(
    width: int,
    height: int,
    base_rgb: tuple[float, float, float] = (224.0, 219.0, 210.0),
    seed: int = 2101,
    trowel_amp: float = 5.0,
    light_pos: tuple[float, float] = (0.28, 0.15),
) -> Image.Image:
    """Warm architectural Venetian museum plaster / limewash wall with soft organic trowel clouds & skylight falloff."""
    rng = np.random.default_rng(seed)
    gw, gh = max(128, width // 4), max(72, height // 4)
    yy, xx = np.mgrid[0:gh, 0:gw].astype(np.float32)
    nx = xx / max(1.0, float(gw - 1))
    ny = yy / max(1.0, float(gh - 1))

    # Multi-scale trowel clouds
    c1 = rng.normal(0.0, 1.0, (max(6, gh // 10), max(6, gw // 12))).astype(np.float32)
    c2 = rng.normal(0.0, 1.0, (max(10, gh // 4), max(10, gw // 5))).astype(np.float32)
    i1 = Image.fromarray(np.clip(c1 * 45.0 + 128.0, 0, 255).astype(np.uint8), mode="L").resize((gw, gh), Image.Resampling.BICUBIC)
    i2 = Image.fromarray(np.clip(c2 * 45.0 + 128.0, 0, 255).astype(np.uint8), mode="L").resize((gw, gh), Image.Resampling.BICUBIC)
    cloud = ((np.asarray(i1, dtype=np.float32) - 128.0) / 45.0) * 0.65 + ((np.asarray(i2, dtype=np.float32) - 128.0) / 45.0) * 0.35

    sky_pool = 1.0 + 0.08 * np.exp(-(((nx - light_pos[0]) / 0.58) ** 2 + ((ny - light_pos[1]) / 0.56) ** 2))
    vign = 1.0 - 0.13 * (((nx - 0.50) * 1.12) ** 2 + ((ny - 0.48) * 1.12) ** 2)

    arr = np.empty((gh, gw, 3), dtype=np.float32)
    arr[:, :, 0] = (base_rgb[0] + cloud * trowel_amp * 1.04) * sky_pool * vign
    arr[:, :, 1] = (base_rgb[1] + cloud * trowel_amp * 1.00) * sky_pool * vign
    arr[:, :, 2] = (base_rgb[2] + cloud * trowel_amp * 0.94) * sky_pool * vign
    wall = Image.fromarray(np.clip(arr, 8.0, 248.0).astype(np.uint8), mode="RGB").resize((width, height), Image.Resampling.BICUBIC)
    w_arr = np.asarray(wall, dtype=np.float32)
    micro = rng.normal(0.0, 1.35, (height, width, 1)).astype(np.float32)
    return Image.fromarray(np.clip(w_arr + micro, 6.0, 250.0).astype(np.uint8), mode="RGB")


def build_linen_cloth_rgb(
    width: int,
    height: int,
    base_rgb: tuple[float, float, float] = (196.0, 188.0, 175.0),
    scale_factor: float = 1.0,
    seed: int = 2201,
    weave_amp: float = 3.2,
) -> Image.Image:
    """Fine orthogonal Belgian archival linen fabric texture with warm studio shading."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
    pitch = max(2.2, 3.0 * scale_factor)
    slub_x = rng.normal(0.0, 1.0, (1, width)).astype(np.float32)
    slub_y = rng.normal(0.0, 1.0, (height, 1)).astype(np.float32)
    weave = (
        weave_amp * 0.55 * np.sin((xx / pitch) * math.pi * 2.0)
        + weave_amp * 0.55 * np.sin((yy / pitch) * math.pi * 2.0)
        + slub_x * (weave_amp * 0.32)
        + slub_y * (weave_amp * 0.32)
        + rng.normal(0.0, 1.1, (height, width)).astype(np.float32)
    )
    nx = xx / max(1.0, float(width - 1))
    ny = yy / max(1.0, float(height - 1))
    grad = 1.0 + 0.06 * (0.5 - ny) + 0.04 * (0.4 - nx)
    arr = np.empty((height, width, 3), dtype=np.float32)
    arr[:, :, 0] = (base_rgb[0] + weave * 1.02) * grad
    arr[:, :, 1] = (base_rgb[1] + weave * 0.99) * grad
    arr[:, :, 2] = (base_rgb[2] + weave * 0.94) * grad
    return Image.fromarray(np.clip(arr, 10.0, 248.0).astype(np.uint8), mode="RGB")


def build_mitered_oak_frame_rgba(
    outer_w: int,
    outer_h: int,
    frame_w: int,
    scale_factor: float,
    brass_fillet: bool = True,
    dark_walnut: bool = False,
    seed: int = 2301,
) -> Image.Image:
    """Handcrafted 4-rail mitered wooden museum frame with directional rail wood grain, 45° corner seams & brass fillet."""
    rng = np.random.default_rng(seed)
    fw = max(6, int(frame_w))
    arr = np.zeros((outer_h, outer_w, 4), dtype=np.float32)
    yy, xx = np.mgrid[0:outer_h, 0:outer_w].astype(np.float32)

    d_left = xx
    d_right = (outer_w - 1) - xx
    d_top = yy
    d_bot = (outer_h - 1) - yy
    d_edge = np.minimum(np.minimum(d_left, d_right), np.minimum(d_top, d_bot))
    in_frame = d_edge < float(fw)

    # Identify which mitered rail each pixel belongs to (true 45° diagonal miters at all 4 corners!)
    is_top = (d_top <= d_left) & (d_top <= d_right) & (d_top <= d_bot)
    is_bot = (d_bot < d_top) & (d_bot <= d_left) & (d_bot <= d_right)
    is_horiz = is_top | is_bot

    # Wood grain runs horizontally on top/bottom rails, vertically on left/right rails
    g_h = np.sin(yy * (0.55 / max(0.5, scale_factor)) + 0.12 * np.sin(xx * 0.04)) * 4.5 + np.sin(yy * (1.3 / max(0.5, scale_factor))) * 2.2
    g_v = np.sin(xx * (0.55 / max(0.5, scale_factor)) + 0.12 * np.sin(yy * 0.04)) * 4.5 + np.sin(xx * (1.3 / max(0.5, scale_factor))) * 2.2
    grain = np.where(is_horiz, g_h, g_v) + rng.normal(0.0, 1.4, (outer_h, outer_w)).astype(np.float32)

    base = np.array([76.0, 56.0, 41.0], dtype=np.float32) if dark_walnut else np.array([176.0, 142.0, 103.0], dtype=np.float32)

    # Directional studio lighting across the 4 beveled rails (light from upper-left)
    rail_shade = np.ones((outer_h, outer_w), dtype=np.float32)
    rail_shade = np.where(is_top, 1.07, rail_shade)
    rail_shade = np.where(is_bot, 0.87, rail_shade)
    rail_shade = np.where((~is_horiz) & (d_left <= d_right), 1.02, rail_shade)
    rail_shade = np.where((~is_horiz) & (d_right < d_left), 0.90, rail_shade)

    # Subtle rounded outer bevel & deep inner rabbet shadow
    u_r = d_edge / max(1.0, float(fw))
    bevel = 1.0 + 0.10 * np.exp(-((u_r / 0.16) ** 2)) - 0.18 * np.exp(-(((1.0 - u_r) / 0.14) ** 2))

    # Crisp 45° diagonal corner miter seams strictly inside the 4 mitered corner squares
    in_corner = ((d_left < float(fw) * 1.05) | (d_right < float(fw) * 1.05)) & (
        (d_top < float(fw) * 1.05) | (d_bot < float(fw) * 1.05)
    )
    miter_dist = np.minimum(
        np.minimum(np.abs(d_left - d_top), np.abs(d_right - d_top)),
        np.minimum(np.abs(d_left - d_bot), np.abs(d_right - d_bot)),
    )
    miter_seam = np.where(in_corner, 1.0 - 0.28 * np.exp(-((miter_dist / max(0.8, 0.9 * scale_factor)) ** 2)), 1.0)

    shade_tot = rail_shade * bevel * miter_seam
    for ch_i, mult in enumerate((1.05, 0.96, 0.84)):
        arr[:, :, ch_i] = np.where(in_frame, np.clip((base[ch_i] + grain * mult) * shade_tot, 14.0, 245.0), 0.0)
    arr[:, :, 3] = np.where(in_frame, 255.0, 0.0)

    # Delicate brushed-brass museum fillet liner hugging the inner rabbet
    if brass_fillet:
        fillet_w = max(1.5, 3.0 * scale_factor)
        in_fillet = (d_edge >= float(fw) - fillet_w) & (d_edge < float(fw))
        brass_sheen = 1.0 + 0.18 * np.sin((xx + yy) * (0.008 / max(0.5, scale_factor)))
        arr[:, :, 0] = np.where(in_fillet, np.clip(198.0 * brass_sheen * rail_shade, 40.0, 250.0), arr[:, :, 0])
        arr[:, :, 1] = np.where(in_fillet, np.clip(166.0 * brass_sheen * rail_shade, 35.0, 238.0), arr[:, :, 1])
        arr[:, :, 2] = np.where(in_fillet, np.clip(104.0 * brass_sheen * rail_shade, 25.0, 195.0), arr[:, :, 2])

    return Image.fromarray(np.clip(arr, 0.0, 255.0).astype(np.uint8), mode="RGBA")


def _fit_inside_box(im: Image.Image, max_w: int, max_h: int) -> tuple[int, int]:
    a = im.width / max(1.0, float(im.height))
    if max_w / max(1.0, float(max_h)) >= a:
        return max(16, int(round(max_h * a))), max(16, max_h)
    return max(16, max_w), max(16, int(round(max_w / max(0.2, a))))


def _bake_photo_into_paper(
    page_img: Image.Image,
    photo_rgb: Image.Image,
    ix: int,
    iy: int,
    iw: int,
    ih: int,
    paper_fiber: Optional[np.ndarray] = None,
    deboss: bool = True,
    matte_lift: float = 4.2,
) -> None:
    """Permanently print `photo_rgb` onto cotton-rag paper with micro-fiber ink integration & blind deboss."""
    fit_im = ImageOps.fit(photo_rgb, (iw, ih), method=Image.Resampling.LANCZOS)
    arr_i = np.asarray(fit_im, dtype=np.float32)
    printed = arr_i * (1.0 - matte_lift / 255.0) + matte_lift
    if paper_fiber is not None:
        fh, fw = paper_fiber.shape[0], paper_fiber.shape[1]
        y0, x0 = max(0, iy), max(0, ix)
        y1, x1 = min(fh, iy + ih), min(fw, ix + iw)
        if y1 - y0 == ih and x1 - x0 == iw:
            printed = printed + paper_fiber[y0:y1, x0:x1] * 0.50
    page_img.paste(Image.fromarray(np.clip(printed, 0.0, 255.0).astype(np.uint8), mode="RGB"), (ix, iy))
    if deboss:
        d = ImageDraw.Draw(page_img)
        d.line([(ix - 1, iy - 1), (ix + iw, iy - 1)], fill=(174, 168, 158), width=1)
        d.line([(ix - 1, iy - 1), (ix - 1, iy + ih)], fill=(174, 168, 158), width=1)
        d.line([(ix, iy + ih), (ix + iw, iy + ih)], fill=(246, 242, 236), width=1)
        d.line([(ix + iw, iy), (ix + iw, iy + ih)], fill=(246, 242, 236), width=1)


def _make_dual_shadow_l(
    width: int,
    height: int,
    box: tuple[int, int, int, int],
    scale_factor: float,
    broad_offset: tuple[float, float] = (14.0, 18.0),
    broad_blur: float = 26.0,
    contact_blur: float = 7.0,
    broad_alpha: int = 140,
    contact_alpha: int = 175,
    radius_px: float = 6.0,
) -> Image.Image:
    x0, y0, x1, y1 = box
    rad = max(2, int(round(radius_px * scale_factor)))
    sh_b = Image.new("L", (width, height), 0)
    ImageDraw.Draw(sh_b).rounded_rectangle(
        [
            int(round(x0 + broad_offset[0] * scale_factor * 0.55)),
            int(round(y0 + broad_offset[1] * scale_factor * 0.55)),
            int(round(x1 + broad_offset[0] * scale_factor)),
            int(round(y1 + broad_offset[1] * scale_factor)),
        ],
        radius=rad,
        fill=broad_alpha,
    )
    sh_b = sh_b.filter(ImageFilter.GaussianBlur(radius=max(6, int(round(broad_blur * scale_factor)))))

    sh_c = Image.new("L", (width, height), 0)
    ImageDraw.Draw(sh_c).rounded_rectangle(
        [
            int(round(x0 - 2 * scale_factor)),
            int(round(y0 + 2 * scale_factor)),
            int(round(x1 + 4 * scale_factor)),
            int(round(y1 + 5 * scale_factor)),
        ],
        radius=rad,
        fill=contact_alpha,
    )
    sh_c = sh_c.filter(ImageFilter.GaussianBlur(radius=max(2, int(round(contact_blur * scale_factor)))))
    comb = np.clip(np.maximum(np.asarray(sh_b, dtype=np.float32), np.asarray(sh_c, dtype=np.float32)), 0.0, 225.0).astype(
        np.uint8
    )
    return Image.fromarray(comb, mode="L")


def _render_rotated_card_with_shadow(
    card_rgba: Image.Image,
    angle_deg: float,
    scale_factor: float = 1.0,
) -> tuple[Image.Image, Image.Image]:
    """Rotate an RGBA card smoothly and return `(padded_card_rgba, soft_blurred_shadow_l)` sharing exact UV bounds."""
    rot = card_rgba.rotate(angle_deg, resample=Image.Resampling.BICUBIC, expand=True) if abs(angle_deg) >= 0.05 else card_rgba
    pad = max(14, int(round(32 * scale_factor)))
    pw, ph = (rot.width + pad * 2) & ~1, (rot.height + pad * 2) & ~1
    ox, oy = (pw - rot.width) // 2, (ph - rot.height) // 2
    padded = Image.new("RGBA", (pw, ph), (0, 0, 0, 0))
    padded.paste(rot, (ox, oy))
    alpha_ch = padded.split()[3]
    sh_broad = alpha_ch.filter(ImageFilter.GaussianBlur(radius=max(6, int(round(15 * scale_factor)))))
    sh_contact = alpha_ch.filter(ImageFilter.GaussianBlur(radius=max(2, int(round(4.5 * scale_factor)))))
    sh_arr = np.clip(
        np.asarray(sh_broad, dtype=np.float32) * 0.72 + np.asarray(sh_contact, dtype=np.float32) * 0.45,
        0.0,
        255.0,
    ).astype(np.uint8)
    return padded, Image.fromarray(sh_arr, mode="L")


# ==============================================================================
# 3. SCENE BUILDERS (ALL 10 MODES: 4 UPGRADED + 6 NEW)
# ==============================================================================


def build_physical_3d_scene_assets(
    mode: str,
    raw_primary: Image.Image,
    kb: Any,
    width: int,
    height: int,
    scale_factor: float,
    pal: dict[str, Any],
    focal_uv: tuple[float, float],
    load_font_fn: Callable[..., Any],
    wrap_text_fn: Callable[..., list[str]],
    clean_badge_fn: Callable[[str], str],
    load_secondary_fn: Callable[[], Optional[Image.Image]],
    load_tertiary_fn: Callable[[], Optional[Image.Image]],
    make_surface_fn: Callable[..., Image.Image],
) -> dict[str, Any]:
    """Build static high-res physical textures and 3D world geometry for any of the 10 physical 3D modes."""
    aspect = float(width) / max(1.0, float(height))
    is_dark_pal = not bool(pal.get("is_light", True))

    # ------------------------------------------------------------------
    # UPGRADED #1: passepartout_shadowbox (3D Mitered Oak/Brass Frame + Recessed Print + Deep Mat Parallax + Museum Glass)
    # ------------------------------------------------------------------
    if mode == "passepartout_shadowbox":
        wall_base = (44.0, 42.0, 40.0) if is_dark_pal else (228.0, 223.0, 214.0)
        wall_rgb = build_plaster_wall_rgb(width, height, base_rgb=wall_base, seed=3101, trowel_amp=2.6)

        # Frame outer dimensions in world space (table/wall covers [-0.70*A, 0.70*A] x [-0.70, 0.70])
        wall_hx, wall_hy = 0.70 * aspect, 0.70
        frame_hw = 0.405 * aspect
        frame_hh = 0.415

        fw_px = max(128, int(round(width * 0.82)) & ~1)
        fh_px = max(128, int(round(height * 0.84)) & ~1)
        wood_w = max(10, int(round(26 * scale_factor)))

        # Mat board with recessed bevel-cut window (center opening is transparent alpha=0 so Z=0.012 recessed photo shows behind!)
        mat_base = (38, 39, 43) if is_dark_pal else (240, 236, 228)
        mat_rgb = make_surface_fn(fw_px, fh_px, mat_base, seed=3102, grad_top=2.5, grad_bot=-3.0, grain_std=1.5)
        mat_rgba = mat_rgb.convert("RGBA")

        # Generous architectural mat borders
        pad_x = max(24, int(round(88 * scale_factor)))
        pad_top = max(20, int(round(68 * scale_factor)))
        pad_bot = max(30, int(round(98 * scale_factor)))
        avail_w = max(64, fw_px - (wood_w + pad_x) * 2)
        avail_h = max(64, fh_px - wood_w * 2 - pad_top - pad_bot)
        pw_in, ph_in = _fit_inside_box(raw_primary, avail_w, avail_h)
        wx0 = (fw_px - pw_in) // 2
        wy0 = wood_w + pad_top + (avail_h - ph_in) // 2
        wx1, wy1 = wx0 + pw_in, wy0 + ph_in

        # Carve 45° beveled museum mat aperture (alpha=0 inside window, beveled cotton core around lip!)
        m_arr = np.asarray(mat_rgba, dtype=np.float32)
        bev = max(3, int(round(7 * scale_factor)))
        yy_m, xx_m = np.mgrid[0:fh_px, 0:fw_px].astype(np.float32)
        in_hole = (xx_m >= wx0) & (xx_m < wx1) & (yy_m >= wy0) & (yy_m < wy1)
        m_arr[in_hole, 3] = 0.0

        # 45° white cotton core bevel slopes catching upper-left gallery light
        in_bev = (xx_m >= wx0 - bev) & (xx_m < wx1 + bev) & (yy_m >= wy0 - bev) & (yy_m < wy1 + bev) & (~in_hole)
        dl = wx0 - xx_m
        dr = xx_m - (wx1 - 1)
        dt = wy0 - yy_m
        db = yy_m - (wy1 - 1)
        core_col = np.array([218.0, 214.0, 206.0] if is_dark_pal else [248.0, 245.0, 239.0], dtype=np.float32)
        bev_shade = np.ones((fh_px, fw_px), dtype=np.float32)
        bev_shade = np.where((dt > 0) & (dt >= dl) & (dt >= dr), 0.80, bev_shade)  # top bevel faces down -> shadowed
        bev_shade = np.where((dl > 0) & (dl > dt) & (dl >= db), 0.86, bev_shade)   # left bevel faces right -> soft shadow
        bev_shade = np.where((db > 0) & (db > dl) & (db >= dr), 1.04, bev_shade)   # bottom bevel faces up -> catches skylight
        bev_shade = np.where((dr > 0) & (dr > dt) & (dr > db), 0.99, bev_shade)
        for ci in range(3):
            m_arr[:, :, ci] = np.where(in_bev, np.clip(core_col[ci] * bev_shade, 20.0, 252.0), m_arr[:, :, ci])

        mat_rgba = Image.fromarray(np.clip(m_arr, 0, 255).astype(np.uint8), mode="RGBA")
        md = ImageDraw.Draw(mat_rgba)
        # Subtle museum exhibition pencil title neatly inscribed on lower mat border
        t_str = (kb.caption_title or "").strip()
        s_str = (kb.caption_subtitle or "").strip()
        ink_main = (232, 228, 220, 235) if is_dark_pal else (48, 45, 42, 235)
        ink_sub = (176, 170, 162, 220) if is_dark_pal else (106, 100, 92, 220)
        if t_str:
            f_t = load_font_fn(max(10, int(round(16 * scale_factor))), bold=True, serif=True, text=t_str)
            lns = wrap_text_fn(md, t_str, f_t, pw_in, max_lines=1)
            if lns:
                md.text((wx0, wy1 + max(10, int(round(20 * scale_factor)))), lns[0], font=f_t, fill=ink_main)
        if s_str:
            f_s = load_font_fn(max(9, int(round(12 * scale_factor))), bold=False, serif=False, text=s_str)
            lns_s = wrap_text_fn(md, s_str, f_s, pw_in, max_lines=1)
            if lns_s:
                md.text((wx0, wy1 + max(24, int(round(44 * scale_factor)))), lns_s[0], font=f_s, fill=ink_sub)

        # Composite handcrafted mitered oak & brushed-brass gallery frame over the mat perimeter
        frame_oak = build_mitered_oak_frame_rgba(fw_px, fh_px, wood_w, scale_factor, brass_fillet=True, dark_walnut=is_dark_pal, seed=3103)
        mat_rgba.alpha_composite(frame_oak)

        # Build recessed photo canvas (slightly over-bleed behind the mat window so 3D parallax NEVER shows a gap!)
        bleed = max(16, int(round(44 * scale_factor)))
        recess_rgb = Image.new("RGB", (fw_px, fh_px), (22, 20, 18))
        p_rec = ImageOps.fit(raw_primary, (pw_in + bleed * 2, ph_in + bleed * 2), method=Image.Resampling.LANCZOS)
        # Subtle archival rag matte finish
        p_arr = np.asarray(p_rec, dtype=np.float32) * 0.985 + 3.5
        recess_rgb.paste(Image.fromarray(np.clip(p_arr, 0, 255).astype(np.uint8), mode="RGB"), (wx0 - bleed, wy0 - bleed))

        # Cast shadow of the frame onto the plaster wall
        sx0 = int(round((0.5 - frame_hw / (2.0 * wall_hx)) * width))
        sx1 = int(round((0.5 + frame_hw / (2.0 * wall_hx)) * width))
        sy0 = int(round((0.5 - frame_hh / (2.0 * wall_hy)) * height))
        sy1 = int(round((0.5 + frame_hh / (2.0 * wall_hy)) * height))
        wall_shadow_l = _make_dual_shadow_l(
            width, height, (sx0, sy0, sx1, sy1), scale_factor,
            broad_offset=(20.0, 24.0), broad_blur=28.0, contact_blur=8.0, broad_alpha=125, contact_alpha=170, radius_px=3.0,
        )

        # Normalized mat window rect in frame u,v in [-1, 1] for physical interior shadow on recessed print
        win_u0 = 2.0 * (wx0 / float(fw_px)) - 1.0
        win_u1 = 2.0 * (wx1 / float(fw_px)) - 1.0
        win_v0 = 2.0 * (wy0 / float(fh_px)) - 1.0
        win_v1 = 2.0 * (wy1 / float(fh_px)) - 1.0

        return {
            "kind": "passepartout_shadowbox",
            "wall_rgb": wall_rgb,
            "wall_shadow_l": wall_shadow_l,
            "recess_rgb": recess_rgb,
            "mat_frame_rgba": mat_rgba,
            "wall_hx": wall_hx,
            "wall_hy": wall_hy,
            "frame_hw": frame_hw,
            "frame_hh": frame_hh,
            "win_uv": (win_u0, win_v0, win_u1, win_v1),
            "aspect": aspect,
        }

    # ------------------------------------------------------------------
    # UPGRADED #2: vintage_postcard_deck (3D Walnut Desk + Thick Linen Postcards + Authentic Postmark Back)
    # ------------------------------------------------------------------
    if mode == "vintage_postcard_deck":
        desk_rgb = build_walnut_tabletop_rgb(width, height, seed=3201, base_rgb=(50.0, 39.0, 31.0))
        desk_hx, desk_hy = 0.72 * aspect, 0.72
        sec_img = load_secondary_fn()

        cw_p = max(140, int(round(width * 0.46)) & ~1)
        ch_p = max(100, int(round(cw_p * 0.69)) & ~1)
        bor = max(8, int(round(20 * scale_factor)))
        bot_extra = max(12, int(round(28 * scale_factor)))

        def _make_linen_postcard(photo_in: Image.Image, cap_txt: str, seed_c: int, is_back_only: bool = False) -> Image.Image:
            card_rgb = build_linen_cloth_rgb(cw_p, ch_p, base_rgb=(241.0, 235.0, 222.0), scale_factor=scale_factor, seed=seed_c, weave_amp=2.2)
            c_arr = np.asarray(card_rgb, dtype=np.float32)
            fiber = c_arr - np.mean(c_arr, axis=(0, 1), keepdims=True)
            cd = ImageDraw.Draw(card_rgb)

            if is_back_only:
                # Authentic vintage European linen postcard reverse side (zero duplicated photo!)
                f_hdr = load_font_fn(max(11, int(round(16 * scale_factor))), bold=True, serif=True, text="POST CARD")
                hdr_w = cd.textbbox((0, 0), "POST  CARD", font=f_hdr)[2]
                cd.text(((cw_p - hdr_w) // 2, int(round(24 * scale_factor))), "POST  CARD", font=f_hdr, fill=(116, 106, 94))
                mid_x = int(round(cw_p * 0.54))
                cd.line([(mid_x, int(round(58 * scale_factor))), (mid_x, ch_p - int(round(28 * scale_factor)))], fill=(176, 166, 152), width=max(1, int(round(1.3 * scale_factor))))
                # Postage stamp & circular postmark in upper-right
                st_w, st_h = max(24, int(round(56 * scale_factor))), max(28, int(round(68 * scale_factor)))
                sx0, sy0 = cw_p - st_w - int(round(28 * scale_factor)), int(round(24 * scale_factor))
                cd.rectangle([sx0, sy0, sx0 + st_w, sy0 + st_h], fill=(226, 214, 196), outline=(146, 134, 120), width=max(1, int(round(1.5 * scale_factor))))
                cd.rectangle([sx0 + 4, sy0 + 4, sx0 + st_w - 4, sy0 + st_h - 4], fill=(164, 126, 102))
                # Wavy postmark cancellation lines + circular stamp
                pm_r = max(14, int(round(28 * scale_factor)))
                pm_cx, pm_cy = sx0 - int(round(16 * scale_factor)), sy0 + st_h // 2 + int(round(6 * scale_factor))
                cd.ellipse([pm_cx - pm_r, pm_cy - pm_r, pm_cx + pm_r, pm_cy + pm_r], outline=(112, 104, 96), width=max(1, int(round(1.5 * scale_factor))))
                for li in range(3):
                    ly_w = pm_cy - int(round(10 * scale_factor)) + li * int(round(10 * scale_factor))
                    cd.line([(pm_cx + pm_r - 2, ly_w), (sx0 + st_w - 6, ly_w)], fill=(124, 114, 104), width=1)
                # Correspondence lines on right
                for li in range(4):
                    ly_r = sy0 + st_h + int(round((34 + li * 30) * scale_factor))
                    if ly_r < ch_p - int(round(24 * scale_factor)):
                        cd.line([(mid_x + int(round(18 * scale_factor)), ly_r), (cw_p - int(round(28 * scale_factor)), ly_r)], fill=(188, 178, 164), width=1)
                # Editorial title/note on left correspondence half
                note_t = (kb.caption_title or "Travel Keepsake").strip()
                note_s = (kb.caption_subtitle or "").strip()
                f_nt = load_font_fn(max(11, int(round(18 * scale_factor))), bold=True, serif=True, text=note_t)
                ny_c = int(round(76 * scale_factor))
                for ln in wrap_text_fn(cd, note_t, f_nt, mid_x - int(round(48 * scale_factor)), max_lines=2):
                    cd.text((int(round(28 * scale_factor)), ny_c), ln, font=f_nt, fill=(58, 52, 46))
                    ny_c += max(14, int(round(25 * scale_factor)))
                if note_s:
                    f_ns = load_font_fn(max(9, int(round(13 * scale_factor))), bold=False, serif=False, text=note_s)
                    ny_c += int(round(8 * scale_factor))
                    for ln in wrap_text_fn(cd, note_s, f_ns, mid_x - int(round(48 * scale_factor)), max_lines=3):
                        cd.text((int(round(28 * scale_factor)), ny_c), ln, font=f_ns, fill=(104, 96, 86))
                        ny_c += max(12, int(round(19 * scale_factor)))
            else:
                slot_w = cw_p - bor * 2
                slot_h = ch_p - bor - bot_extra - bor
                _bake_photo_into_paper(card_rgb, photo_in, bor, bor, slot_w, slot_h, paper_fiber=fiber, deboss=True, matte_lift=4.5)
                if cap_txt:
                    f_c = load_font_fn(max(9, int(round(13 * scale_factor))), bold=False, serif=True, text=cap_txt)
                    lns = wrap_text_fn(cd, cap_txt, f_c, slot_w - int(round(56 * scale_factor)), max_lines=1)
                    if lns:
                        cd.text((bor + 2, bor + slot_h + max(5, int(round(10 * scale_factor)))), lns[0], font=f_c, fill=(76, 70, 62))
                # Delicate vintage postal airmail stamp mark in lower-right margin
                pm_r = max(7, int(round(13 * scale_factor)))
                px_c, py_c = cw_p - bor - pm_r - 2, ch_p - max(10, int(round(20 * scale_factor)))
                cd.ellipse([px_c - pm_r, py_c - pm_r, px_c + pm_r, py_c + pm_r], outline=(164, 152, 138), width=1)

            # Thick cotton-card beveled rim
            cd.rectangle([0, 0, cw_p - 1, ch_p - 1], outline=(186, 178, 165), width=max(1, int(round(1.6 * scale_factor))))
            cd.line([(1, 1), (cw_p - 2, 1)], fill=(250, 246, 238), width=1)
            cd.line([(1, 1), (1, ch_p - 2)], fill=(250, 246, 238), width=1)
            return card_rgb.convert("RGBA")

        if sec_img is not None:
            card1_raw = _make_linen_postcard(raw_primary, (kb.caption_title or "").strip(), seed_c=3202, is_back_only=False)
            card2_raw = _make_linen_postcard(sec_img, (kb.caption_subtitle or "").strip(), seed_c=3203, is_back_only=False)
        else:
            # Lower card = authentic vintage postcard back; Upper card = crisp uncropped hero print!
            card1_raw = _make_linen_postcard(raw_primary, "", seed_c=3202, is_back_only=True)
            card2_raw = _make_linen_postcard(raw_primary, (kb.caption_title or "").strip(), seed_c=3203, is_back_only=False)

        c1_rot, c1_sh = _render_rotated_card_with_shadow(card1_raw, -5.2, scale_factor)
        c2_rot, c2_sh = _render_rotated_card_with_shadow(card2_raw, 3.6, scale_factor)
        c1_hw = (c1_rot.width / float(width)) * 0.50 * aspect
        c1_hh = (c1_rot.height / float(height)) * 0.50
        c2_hw = (c2_rot.width / float(width)) * 0.50 * aspect
        c2_hh = (c2_rot.height / float(height)) * 0.50

        return {
            "kind": "vintage_postcard_deck",
            "desk_rgb": desk_rgb,
            "card1_rgba": c1_rot,
            "card2_rgba": c2_rot,
            "card1_shadow_l": c1_sh,
            "card2_shadow_l": c2_sh,
            "desk_hx": desk_hx,
            "desk_hy": desk_hy,
            "c1_hw": c1_hw,
            "c1_hh": c1_hh,
            "c2_hw": c2_hw,
            "c2_hh": c2_hh,
            "has_two_photos": sec_img is not None,
            "aspect": aspect,
        }

    # ------------------------------------------------------------------
    # UPGRADED #3: museum_acrylic_float (3D Beveled Diasec Acrylic Block + Brass Wall Standoffs over Venetian Plaster)
    # ------------------------------------------------------------------
    if mode == "museum_acrylic_float":
        wall_base = (40.0, 42.0, 46.0) if is_dark_pal else (225.0, 221.0, 214.0)
        wall_rgb = build_plaster_wall_rgb(width, height, base_rgb=wall_base, seed=3301, trowel_amp=2.4)
        wall_hx, wall_hy = 0.70 * aspect, 0.70

        max_w = int(round(width * 0.66))
        max_h = int(round(height * 0.72))
        pw_in, ph_in = _fit_inside_box(raw_primary, max_w, max_h)
        bevel_px = max(5, int(round(10 * scale_factor)))
        aw, ah = (pw_in + bevel_px * 2) & ~1, (ph_in + bevel_px * 2) & ~1
        pw_in, ph_in = aw - bevel_px * 2, ah - bevel_px * 2

        # Crystal-clear Diasec beveled acrylic edge frame + glossy face-mounted photograph
        acr = Image.new("RGBA", (aw, ah), (0, 0, 0, 0))
        p_fit = ImageOps.fit(raw_primary, (pw_in, ph_in), method=Image.Resampling.LANCZOS)
        # Beveled translucent edge catches refracted edge photo tones + crisp bright glass rim
        edge_bg = p_fit.resize((aw, ah), Image.Resampling.BILINEAR).filter(ImageFilter.GaussianBlur(radius=max(2, int(round(4 * scale_factor)))))
        eb_arr = np.asarray(edge_bg, dtype=np.float32) * 0.68 + 86.0
        acr.paste(Image.fromarray(np.clip(eb_arr, 0, 255).astype(np.uint8), mode="RGB").convert("RGBA"), (0, 0))
        acr.paste(p_fit.convert("RGBA"), (bevel_px, bevel_px))

        ad = ImageDraw.Draw(acr)
        # Crisp beveled glass double-edge highlights
        ad.rectangle([0, 0, aw - 1, ah - 1], outline=(242, 246, 252, 235), width=max(1, int(round(2.0 * scale_factor))))
        ad.rectangle([bevel_px - 1, bevel_px - 1, aw - bevel_px, ah - bevel_px], outline=(232, 238, 246, 175), width=1)

        # 4 machined brushed-brass wall standoff caps with subtle specular gradient
        inset = max(14, int(round(30 * scale_factor)))
        sr = max(5, int(round(9.5 * scale_factor)))
        for sx_c, sy_c in ((inset, inset), (aw - inset, inset), (inset, ah - inset), (aw - inset, ah - inset)):
            # Shadow ring under brass standoff cap
            ad.ellipse([sx_c - sr - 1, sy_c - sr + 1, sx_c + sr + 3, sy_c + sr + 4], fill=(20, 18, 16, 130))
            ad.ellipse([sx_c - sr, sy_c - sr, sx_c + sr, sy_c + sr], fill=(192, 166, 114, 255), outline=(112, 92, 56, 255), width=max(1, int(round(1.5 * scale_factor))))
            ad.ellipse([sx_c - sr // 2, sy_c - sr // 2, sx_c + sr // 5, sy_c + sr // 5], fill=(244, 228, 188, 240))

        # World footprint (acrylic block floats 3.8cm off plaster wall!)
        acr_hw = (aw / float(width)) * 0.48 * aspect
        acr_hh = (ah / float(height)) * 0.48
        sx0 = int(round((0.5 - acr_hw / (2.0 * wall_hx)) * width))
        sx1 = int(round((0.5 + acr_hw / (2.0 * wall_hx)) * width))
        sy0 = int(round((0.5 - acr_hh / (2.0 * wall_hy)) * height))
        sy1 = int(round((0.5 + acr_hh / (2.0 * wall_hy)) * height))
        wall_shadow_l = _make_dual_shadow_l(
            width, height, (sx0, sy0, sx1, sy1), scale_factor,
            broad_offset=(24.0, 28.0), broad_blur=34.0, contact_blur=14.0, broad_alpha=120, contact_alpha=138, radius_px=4.0,
        )

        return {
            "kind": "museum_acrylic_float",
            "wall_rgb": wall_rgb,
            "wall_shadow_l": wall_shadow_l,
            "acrylic_rgba": acr,
            "wall_hx": wall_hx,
            "wall_hy": wall_hy,
            "acr_hw": acr_hw,
            "acr_hh": acr_hh,
            "aspect": aspect,
        }

    # ------------------------------------------------------------------
    # UPGRADED #4: polaroid_scrapbook (3D SX-70 Glossy Instant-Film Prints with Subtle Physical Curl on Studio Linen)
    # ------------------------------------------------------------------
    if mode == "polaroid_scrapbook":
        linen_base = (54.0, 50.0, 46.0) if is_dark_pal else (196.0, 188.0, 175.0)
        desk_rgb = build_linen_cloth_rgb(width, height, base_rgb=linen_base, scale_factor=scale_factor, seed=3401, weave_amp=3.4)
        desk_hx, desk_hy = 0.72 * aspect, 0.72
        sec_img = load_secondary_fn()

        def _make_sx70_polaroid(photo_in: Image.Image, caption_txt: str, seed_p: int) -> Image.Image:
            # Classic generous Polaroid proportion (supports wide or square cleanly without awkward distortion)
            is_port = photo_in.height > photo_in.width * 1.05
            if is_port:
                img_w = max(120, int(round(width * 0.27)))
                img_h = max(140, int(round(img_w * 1.18)))
            else:
                img_w = max(140, int(round(width * 0.34)))
                img_h = max(110, int(round(img_w * 0.78)))
            side_b = max(10, int(round(20 * scale_factor)))
            top_b = max(10, int(round(22 * scale_factor)))
            chin_b = max(34, int(round(82 * scale_factor)))
            pw_t, ph_t = (img_w + side_b * 2) & ~1, (img_h + top_b + chin_b) & ~1
            img_w = pw_t - side_b * 2
            img_h = ph_t - top_b - chin_b

            card = make_surface_fn(pw_t, ph_t, (245, 242, 236), seed=seed_p, grad_top=2.5, grad_bot=-3.5, grain_std=1.1)
            cd = ImageDraw.Draw(card)
            # Subtle recessed Polaroid plastic emulsion well
            cd.rectangle([side_b - 2, top_b - 2, side_b + img_w + 1, top_b + img_h + 1], fill=(214, 209, 200))
            p_fit = ImageOps.fit(photo_in, (img_w, img_h), method=Image.Resampling.LANCZOS)
            card.paste(p_fit, (side_b, top_b))
            # Delicate inner dark shadow along top/left lip of the Polaroid plastic mask
            cd.line([(side_b, top_b), (side_b + img_w - 1, top_b)], fill=(48, 46, 44), width=max(1, int(round(1.5 * scale_factor))))
            cd.line([(side_b, top_b), (side_b, top_b + img_h - 1)], fill=(64, 60, 56), width=max(1, int(round(1.2 * scale_factor))))
            # Subtle white chin inscription
            if caption_txt:
                f_chin = load_font_fn(max(10, int(round(15 * scale_factor))), bold=False, serif=True, text=caption_txt)
                lns = wrap_text_fn(cd, caption_txt, f_chin, img_w - 8, max_lines=1)
                if lns:
                    tw = cd.textbbox((0, 0), lns[0], font=f_chin)[2]
                    cd.text(((pw_t - tw) // 2, top_b + img_h + max(12, int(round(26 * scale_factor)))), lns[0], font=f_chin, fill=(68, 64, 60))
            cd.rectangle([0, 0, pw_t - 1, ph_t - 1], outline=(198, 192, 184), width=1)
            return card.convert("RGBA")

        if sec_img is not None:
            p1_card, p1_sh = _render_rotated_card_with_shadow(_make_sx70_polaroid(raw_primary, (kb.caption_title or "").strip(), 3402), -5.0, scale_factor)
            p2_card, p2_sh = _render_rotated_card_with_shadow(_make_sx70_polaroid(sec_img, (kb.caption_subtitle or "").strip(), 3403), 4.2, scale_factor)
            has_two = True
        else:
            # Single proud hero Polaroid resting slightly angled over a blank cream archival keepsake mat card
            p1_card, p1_sh = _render_rotated_card_with_shadow(_make_sx70_polaroid(raw_primary, (kb.caption_title or "").strip(), 3402), -2.4, scale_factor)
            # Subtle blank cream stationery card tucked behind for tactile depth
            nc_w, nc_h = max(120, int(round(p1_card.width * 0.80)) & ~1), max(100, int(round(p1_card.height * 0.74)) & ~1)
            note_c = make_surface_fn(nc_w, nc_h, (236, 230, 219), seed=3404, grad_top=2.0, grad_bot=-3.0, grain_std=1.5)
            nd = ImageDraw.Draw(note_c)
            nd.rectangle([0, 0, nc_w - 1, nc_h - 1], outline=(188, 180, 168), width=1)
            sub_t = (kb.caption_subtitle or "").strip()
            if sub_t:
                f_ns = load_font_fn(max(9, int(round(13 * scale_factor))), bold=False, serif=False, text=sub_t)
                lns = wrap_text_fn(nd, sub_t, f_ns, nc_w - int(round(48 * scale_factor)), max_lines=2)
                ny_n = nc_h - max(28, int(round(56 * scale_factor)))
                for ln in lns:
                    nd.text((int(round(24 * scale_factor)), ny_n), ln, font=f_ns, fill=(96, 90, 82))
                    ny_n += max(12, int(round(18 * scale_factor)))
            p2_card, p2_sh = _render_rotated_card_with_shadow(note_c.convert("RGBA"), 4.8, scale_factor)
            has_two = False

        c1_hw = (p1_card.width / float(width)) * 0.50 * aspect
        c1_hh = (p1_card.height / float(height)) * 0.50
        c2_hw = (p2_card.width / float(width)) * 0.50 * aspect
        c2_hh = (p2_card.height / float(height)) * 0.50

        return {
            "kind": "polaroid_scrapbook",
            "desk_rgb": desk_rgb,
            "card1_rgba": p1_card,
            "card2_rgba": p2_card,
            "card1_shadow_l": p1_sh,
            "card2_shadow_l": p2_sh,
            "desk_hx": desk_hx,
            "desk_hy": desk_hy,
            "c1_hw": c1_hw,
            "c1_hh": c1_hh,
            "c2_hw": c2_hw,
            "c2_hh": c2_hh,
            "has_two": has_two,
            "aspect": aspect,
        }

    # ------------------------------------------------------------------
    # NEW #1: museum_easel_studio (Handcrafted Oak & Brass Frame Leaning 10° on Sunlit Oak Console + Window Foliage)
    # ------------------------------------------------------------------
    if mode == "museum_easel_studio":
        # Sunlit gallery studio backdrop: warm Venetian plaster wall upper 76% + oiled natural oak console ledge lower 24%
        wall_rgb = build_plaster_wall_rgb(width, height, base_rgb=(228.0, 222.0, 212.0), seed=3501, trowel_amp=2.6, light_pos=(0.22, 0.14))
        shelf_y = int(round(height * 0.745))
        shelf_h = height - shelf_y
        oak_ledge = build_walnut_tabletop_rgb(width, shelf_h, seed=3502, base_rgb=(156.0, 124.0, 89.0))
        wall_rgb.paste(oak_ledge, (0, shelf_y))
        wd = ImageDraw.Draw(wall_rgb)
        # Crisp sunlit bevel edge where oak console shelf meets plaster wall
        wd.line([(0, shelf_y), (width - 1, shelf_y)], fill=(118, 94, 68), width=max(1, int(round(2.5 * scale_factor))))
        wd.line([(0, shelf_y + max(2, int(round(3 * scale_factor)))), (width - 1, shelf_y + max(2, int(round(3 * scale_factor))))], fill=(192, 162, 124), width=max(1, int(round(1.5 * scale_factor))))

        wall_hx, wall_hy = 0.68 * aspect, 0.68

        # Build complete matted oak & brass gallery frame canvas (tilted 10° in 3D!)
        fw_px = max(140, int(round(width * 0.66)) & ~1)
        fh_px = max(140, int(round(height * 0.74)) & ~1)
        wood_w = max(10, int(round(26 * scale_factor)))
        mat_p = make_surface_fn(fw_px, fh_px, (242, 238, 230), seed=3503, grad_top=2.0, grad_bot=-2.5, grain_std=1.4)
        p_arr_m = np.asarray(mat_p, dtype=np.float32)
        fiber_m = p_arr_m - np.mean(p_arr_m, axis=(0, 1), keepdims=True)
        pad_x = max(20, int(round(62 * scale_factor)))
        pad_y = max(18, int(round(52 * scale_factor)))
        pw_in, ph_in = _fit_inside_box(raw_primary, fw_px - (wood_w + pad_x) * 2, fh_px - (wood_w + pad_y) * 2)
        ix, iy = (fw_px - pw_in) // 2, (fh_px - ph_in) // 2 - int(round(6 * scale_factor))
        _bake_photo_into_paper(mat_p, raw_primary, ix, iy, pw_in, ph_in, paper_fiber=fiber_m, deboss=True, matte_lift=3.8)
        frame_rgba = mat_p.convert("RGBA")
        oak_rim = build_mitered_oak_frame_rgba(fw_px, fh_px, wood_w, scale_factor, brass_fillet=True, dark_walnut=False, seed=3504)
        frame_rgba.alpha_composite(oak_rim)

        frame_hw = (fw_px / float(width)) * 0.49 * aspect
        frame_hh = (fh_px / float(height)) * 0.49
        # Grounded shadow on plaster wall & oak shelf behind leaning frame
        sx0 = int(round((0.5 - frame_hw / (2.0 * wall_hx)) * width))
        sx1 = int(round((0.5 + frame_hw / (2.0 * wall_hx)) * width))
        sy0 = int(round((0.48 - frame_hh / (2.0 * wall_hy)) * height))
        sy1 = int(round((0.48 + frame_hh / (2.0 * wall_hy)) * height))
        wall_shadow_l = _make_dual_shadow_l(
            width, height, (sx0, sy0, sx1, sy1), scale_factor,
            broad_offset=(28.0, 14.0), broad_blur=30.0, contact_blur=9.0, broad_alpha=120, contact_alpha=168, radius_px=3.0,
        )

        # Precompute organic soft window-foliage gobo mask (drifts gently across plaster wall & glass!)
        gw_f, gh_f = max(96, width // 6), max(54, height // 6)
        gobo = Image.new("L", (gw_f, gh_f), 0)
        gd = ImageDraw.Draw(gobo)
        rng_g = np.random.default_rng(3509)
        for _ in range(18):
            cx_l = float(rng_g.uniform(-0.1, 1.1) * gw_f)
            cy_l = float(rng_g.uniform(-0.1, 0.95) * gh_f)
            rx_l = float(rng_g.uniform(0.05, 0.16) * gw_f)
            ry_l = float(rng_g.uniform(0.025, 0.08) * gh_f)
            gd.ellipse([cx_l - rx_l, cy_l - ry_l, cx_l + rx_l, cy_l + ry_l], fill=int(rng_g.integers(90, 185)))
        # Window mullion bar shadow
        gd.line([(0, int(gh_f * 0.36)), (gw_f, int(gh_f * 0.18))], fill=165, width=max(3, gw_f // 36))
        gobo = gobo.filter(ImageFilter.GaussianBlur(radius=max(4, gw_f // 22)))

        return {
            "kind": "museum_easel_studio",
            "wall_rgb": wall_rgb,
            "wall_shadow_l": wall_shadow_l,
            "frame_rgba": frame_rgba,
            "foliage_gobo_l": gobo,
            "wall_hx": wall_hx,
            "wall_hy": wall_hy,
            "frame_hw": frame_hw,
            "frame_hh": frame_hh,
            "aspect": aspect,
        }

    # ------------------------------------------------------------------
    # NEW #2: analog_projector_slide (35mm Leica Carousel Slide Projected on Warm Textured Plaster Wall)
    # ------------------------------------------------------------------
    if mode == "analog_projector_slide":
        # Dim architectural salon wall with tactile warm plaster texture
        wall_dark = build_plaster_wall_rgb(width, height, base_rgb=(42.0, 39.0, 36.0), seed=3601, trowel_amp=6.5, light_pos=(0.50, 0.45))
        # High-frequency plaster texture relief (normalized around 1.0) so projected image reveals genuine wall texture!
        w_gray = np.asarray(wall_dark.convert("L"), dtype=np.float32)
        w_relief = (w_gray - np.mean(w_gray)) / max(1.0, float(np.std(w_gray)))
        relief_u8 = np.clip(128.0 + w_relief * 22.0, 64.0, 192.0).astype(np.uint8)
        relief_l = Image.fromarray(relief_u8, mode="L")

        # Fit projected 35mm slide frame generously onto the plaster wall with authentic rounded slide-mount corners
        max_w = int(round(width * 0.80))
        max_h = int(round(height * 0.80))
        pw_in, ph_in = _fit_inside_box(raw_primary, max_w, max_h)
        pw_in, ph_in = pw_in & ~1, ph_in & ~1
        slide_sharp = ImageOps.fit(raw_primary, (pw_in, ph_in), method=Image.Resampling.LANCZOS)
        # Initial slightly out-of-focus lens state (locks sharply in the first 0.7s like a real Leica Pradovit!)
        blur_r = max(2.2, 5.2 * scale_factor)
        slide_defocus = slide_sharp.filter(ImageFilter.GaussianBlur(radius=blur_r))

        # Authentic soft-feathered 35mm slide mount gate mask + warm projector lamp vignette
        gate = Image.new("L", (pw_in, ph_in), 0)
        pad_g = max(4, int(round(8 * scale_factor)))
        ImageDraw.Draw(gate).rounded_rectangle(
            [pad_g, pad_g, pw_in - 1 - pad_g, ph_in - 1 - pad_g],
            radius=max(10, int(round(26 * scale_factor))),
            fill=255,
        )
        gate = gate.filter(ImageFilter.GaussianBlur(radius=max(3, int(round(6.5 * scale_factor)))))

        # Embed sharp & defocused projected slides into full-frame canvas centered cleanly
        px0, py0 = (width - pw_in) // 2, (height - ph_in) // 2
        proj_sharp = Image.new("RGB", (width, height), (0, 0, 0))
        proj_defoc = Image.new("RGB", (width, height), (0, 0, 0))
        gate_full = Image.new("L", (width, height), 0)
        proj_sharp.paste(slide_sharp, (px0, py0))
        proj_defoc.paste(slide_defocus, (px0, py0))
        gate_full.paste(gate, (px0, py0))

        # Floating dust motes inside the warm projector beam
        rng_d = np.random.default_rng(3608)
        n_motes = 24
        motes = {
            "mx0": rng_d.uniform(0.14, 0.86, n_motes).astype(np.float32),
            "my0": rng_d.uniform(0.12, 0.88, n_motes).astype(np.float32),
            "m_rad": rng_d.uniform(0.0028, 0.0068, n_motes).astype(np.float32),
            "m_ph": rng_d.uniform(0.0, 2.0 * math.pi, n_motes).astype(np.float32),
        }

        return {
            "kind": "analog_projector_slide",
            "wall_rgb": wall_dark,
            "relief_l": relief_l,
            "proj_sharp_rgb": proj_sharp,
            "proj_defoc_rgb": proj_defoc,
            "gate_l": gate_full,
            "motes": motes,
            "aspect": aspect,
        }

    # ------------------------------------------------------------------
    # NEW #3: linen_portfolio_box (Open Belgian Linen Archival Clamshell Box on Walnut Desk + Stacked Prints + Silk Ribbon)
    # ------------------------------------------------------------------
    if mode == "linen_portfolio_box":
        desk_rgb = build_walnut_tabletop_rgb(width, height, seed=3701, base_rgb=(46.0, 36.0, 29.0))
        desk_hx, desk_hy = 0.72 * aspect, 0.72

        bw = max(140, int(round(width * 0.78)) & ~1)
        bh = max(140, int(round(height * 0.84)) & ~1)
        box_hw = 0.39 * aspect
        box_hh = 0.42

        # Outer Belgian linen clamshell box rim
        linen_col = (64.0, 62.0, 58.0) if is_dark_pal else (188.0, 180.0, 166.0)
        box_rgb = build_linen_cloth_rgb(bw, bh, base_rgb=linen_col, scale_factor=scale_factor, seed=3702, weave_amp=3.6)
        bd = ImageDraw.Draw(box_rgb)
        rim = max(14, int(round(34 * scale_factor)))

        # Deep recessed inner archival tray well (darkened interior walls casting soft depth!)
        well_x0, well_y0 = rim, rim
        well_x1, well_y1 = bw - 1 - rim, bh - 1 - rim
        bd.rectangle([well_x0, well_y0, well_x1, well_y1], fill=(58, 54, 50) if is_dark_pal else (138, 130, 118))
        # Inner bevel highlights on bottom/right inner tray walls
        bd.line([(well_x0, well_y1), (well_x1, well_y1)], fill=(214, 206, 194) if not is_dark_pal else (92, 88, 84), width=max(1, int(round(2.0 * scale_factor))))
        bd.line([(well_x1, well_y0), (well_x1, well_y1)], fill=(208, 200, 188) if not is_dark_pal else (86, 82, 78), width=max(1, int(round(2.0 * scale_factor))))
        # Crisp outer linen box edges
        bd.rectangle([0, 0, bw - 1, bh - 1], outline=(112, 106, 98) if not is_dark_pal else (32, 30, 28), width=max(1, int(round(2.0 * scale_factor))))
        bd.line([(2, 2), (bw - 3, 2)], fill=(226, 218, 206) if not is_dark_pal else (106, 102, 98), width=1)
        bd.line([(2, 2), (2, bh - 3)], fill=(222, 214, 202) if not is_dark_pal else (102, 98, 94), width=1)

        # Delicate champagne grosgrain silk lifting ribbon emerging cleanly along the right inner tray edge
        rib_h = max(10, int(round(22 * scale_factor)))
        rib_y0 = bh // 2 - rib_h // 2
        bd.rectangle([well_x1 - int(round(46 * scale_factor)), rib_y0, bw - 1, rib_y0 + rib_h], fill=(204, 188, 158))
        for ry_s in range(rib_y0 + 2, rib_y0 + rib_h - 1, max(2, int(round(3 * scale_factor)))):
            bd.line([(well_x1 - int(round(46 * scale_factor)), ry_s), (bw - 1, ry_s)], fill=(182, 166, 138), width=1)

        # Stacked cotton-rag deckle-edge prints inside the clamshell tray (5 subtle stepped paper edges beneath hero print!)
        in_pad = max(10, int(round(22 * scale_factor)))
        st_x0, st_y0 = well_x0 + in_pad, well_y0 + in_pad
        st_x1, st_y1 = well_x1 - in_pad, well_y1 - in_pad
        for si in range(5):
            off = (4 - si) * max(2, int(round(3.5 * scale_factor)))
            lum = 204 + si * 7
            bd.rectangle([st_x0 + off, st_y0 + off, st_x1 - off // 2, st_y1 + off], fill=(lum + 4, lum, lum - 7), outline=(lum - 30, lum - 34, lum - 40), width=1)

        # Hero fine-art archival print card (floats cleanly at Z=0.036 inside the open linen box!)
        pw_card = max(96, (st_x1 - st_x0) & ~1)
        ph_card = max(96, (st_y1 - st_y0) & ~1)
        hero_sheet = make_surface_fn(pw_card, ph_card, (242, 238, 230), seed=3703, grad_top=2.0, grad_bot=-2.5, grain_std=1.5)
        hs_arr = np.asarray(hero_sheet, dtype=np.float32)
        fiber_h = hs_arr - np.mean(hs_arr, axis=(0, 1), keepdims=True)
        m_side = max(18, int(round(50 * scale_factor)))
        m_top = max(16, int(round(44 * scale_factor)))
        m_bot = max(32, int(round(88 * scale_factor)))
        pi_w, pi_h = _fit_inside_box(raw_primary, pw_card - m_side * 2, ph_card - m_top - m_bot)
        pix, piy = (pw_card - pi_w) // 2, m_top + (ph_card - m_top - m_bot - pi_h) // 2
        _bake_photo_into_paper(hero_sheet, raw_primary, pix, piy, pi_w, pi_h, paper_fiber=fiber_h, deboss=True, matte_lift=4.0)
        hd = ImageDraw.Draw(hero_sheet)
        t_cap = (kb.caption_title or "").strip()
        s_cap = (kb.caption_subtitle or "").strip()
        if t_cap:
            f_t = load_font_fn(max(10, int(round(16 * scale_factor))), bold=True, serif=True, text=t_cap)
            lns = wrap_text_fn(hd, t_cap, f_t, pi_w, max_lines=1)
            if lns:
                hd.text((pix, piy + pi_h + max(8, int(round(16 * scale_factor)))), lns[0], font=f_t, fill=(40, 37, 34))
        if s_cap:
            f_s = load_font_fn(max(9, int(round(12 * scale_factor))), bold=False, serif=False, text=s_cap)
            lns = wrap_text_fn(hd, s_cap, f_s, pi_w, max_lines=1)
            if lns:
                hd.text((pix, piy + pi_h + max(22, int(round(40 * scale_factor)))), lns[0], font=f_s, fill=(96, 90, 82))
        hd.rectangle([0, 0, pw_card - 1, ph_card - 1], outline=(196, 189, 178), width=1)

        # Grounded cast shadow of the clamshell box on the walnut desk
        sx0 = int(round((0.5 - box_hw / (2.0 * desk_hx)) * width))
        sx1 = int(round((0.5 + box_hw / (2.0 * desk_hx)) * width))
        sy0 = int(round((0.5 - box_hh / (2.0 * desk_hy)) * height))
        sy1 = int(round((0.5 + box_hh / (2.0 * desk_hy)) * height))
        desk_shadow_l = _make_dual_shadow_l(
            width, height, (sx0, sy0, sx1, sy1), scale_factor,
            broad_offset=(18.0, 22.0), broad_blur=28.0, contact_blur=8.0, broad_alpha=155, contact_alpha=190, radius_px=4.0,
        )

        card_hw = box_hw * (pw_card / float(bw))
        card_hh = box_hh * (ph_card / float(bh))
        return {
            "kind": "linen_portfolio_box",
            "desk_rgb": desk_rgb,
            "desk_shadow_l": desk_shadow_l,
            "box_rgba": box_rgb.convert("RGBA"),
            "print_rgba": hero_sheet.convert("RGBA"),
            "desk_hx": desk_hx,
            "desk_hy": desk_hy,
            "box_hw": box_hw,
            "box_hh": box_hh,
            "card_hw": card_hw,
            "card_hh": card_hh,
            "aspect": aspect,
        }

    # ------------------------------------------------------------------
    # NEW #4: film_contact_loupe_3d (3D Angled 5000K Backlit Lightbox + 120 Film Strip + Gliding Convex Brass Optical Loupe)
    # ------------------------------------------------------------------
    if mode == "film_contact_loupe_3d":
        # Dark anodized darkroom workbench with glowing 5000K museum light table in center
        bench_rgb = make_surface_fn(width, height, (18, 20, 24), seed=3801, grad_top=2.0, grad_bot=-3.0, grain_std=1.3)
        bench_hx, bench_hy = 0.72 * aspect, 0.72

        lw = max(160, int(round(width * 0.88)) & ~1)
        lh = max(120, int(round(height * 0.72)) & ~1)
        lb_hw = 0.44 * aspect
        lb_hh = 0.36

        # Illuminated 5000K milky acrylic lightbox glass panel inside brushed dark-aluminum bezel
        lb_img = Image.new("RGBA", (lw, lh), (22, 24, 28, 255))
        bez = max(10, int(round(20 * scale_factor)))
        # Luminous warm-neutral 5000K glass panel (slight center-bright falloff like real LED diffuser!)
        gy, gx = np.mgrid[0:lh, 0:lw].astype(np.float32)
        gnx = (gx / max(1.0, float(lw - 1))) - 0.5
        gny = (gy / max(1.0, float(lh - 1))) - 0.5
        glow = 1.0 - 0.14 * (gnx * gnx * 2.2 + gny * gny * 2.6)
        in_glass = (gx >= bez) & (gx < lw - bez) & (gy >= bez) & (gy < lh - bez)
        lb_arr = np.asarray(lb_img, dtype=np.float32)
        lb_arr[:, :, 0] = np.where(in_glass, np.clip(246.0 * glow, 190.0, 252.0), 26.0)
        lb_arr[:, :, 1] = np.where(in_glass, np.clip(243.0 * glow, 188.0, 250.0), 28.0)
        lb_arr[:, :, 2] = np.where(in_glass, np.clip(236.0 * glow, 182.0, 246.0), 33.0)
        lb_img = Image.fromarray(np.clip(lb_arr, 0, 255).astype(np.uint8), mode="RGBA")
        ld = ImageDraw.Draw(lb_img)
        ld.rectangle([0, 0, lw - 1, lh - 1], outline=(72, 76, 84, 255), width=max(1, int(round(2.0 * scale_factor))))
        ld.rectangle([bez - 1, bez - 1, lw - bez, lh - bez], outline=(10, 12, 16, 255), width=max(1, int(round(2.0 * scale_factor))))

        # 120 Medium-Format Positive Transparency Strip resting across the backlit glass
        strip_y0 = bez + max(18, int(round(36 * scale_factor)))
        strip_y1 = lh - bez - max(18, int(round(36 * scale_factor)))
        strip_x0 = bez + max(10, int(round(20 * scale_factor)))
        strip_x1 = lw - bez - max(10, int(round(20 * scale_factor)))
        ld.rectangle([strip_x0, strip_y0, strip_x1, strip_y1], fill=(15, 16, 19, 255))

        reb_h = max(14, int(round(28 * scale_factor)))
        gap_f = max(10, int(round(20 * scale_factor)))
        frame_h = max(48, (strip_y1 - strip_y0) - reb_h * 2)
        frame_w = max(48, int((strip_x1 - strip_x0 - gap_f * 4) / 3))

        sec_img = load_secondary_fn()
        tert_img = load_tertiary_fn()
        # Center frame (02A) is ALWAYS the full uncropped hero primary photo!
        left_im = sec_img if sec_img is not None else raw_primary
        right_im = tert_img if tert_img is not None else (sec_img if sec_img is not None else raw_primary)
        frames_3 = [left_im, raw_primary, right_im]
        f_reb = load_font_fn(max(8, int(round(11 * scale_factor))), bold=True, serif=False)

        hero_u_bounds = (-0.30, 0.30)
        for fi, im_f in enumerate(frames_3):
            fx0 = strip_x0 + gap_f + fi * (frame_w + gap_f)
            fy0 = strip_y0 + reb_h
            fit_f = ImageOps.fit(im_f, (frame_w, frame_h), method=Image.Resampling.LANCZOS)
            # Side companion frames slightly dimmed if duplicated so center hero frame 02A commands attention
            if fi != 1 and sec_img is None:
                f_arr_s = np.clip(np.asarray(fit_f, dtype=np.float32) * 0.72, 0, 255).astype(np.uint8)
                fit_f = Image.fromarray(f_arr_s, mode="RGB")
            lb_img.paste(fit_f.convert("RGBA"), (fx0, fy0))
            ld.text((fx0 + 4, strip_y0 + max(3, int(round(6 * scale_factor)))), f"KODAK PORTRA 400   {fi + 1:02d}A", font=f_reb, fill=(218, 152, 68, 225))
            ld.text((fx0 + 4, strip_y1 - reb_h + max(3, int(round(6 * scale_factor)))), f"120 POSITIVE  ·  FRAME 0{fi + 1}", font=f_reb, fill=(186, 134, 66, 200))
            if fi == 1:
                hero_u_bounds = (2.0 * (fx0 / float(lw)) - 1.0, 2.0 * ((fx0 + frame_w) / float(lw)) - 1.0)

        # Soft ambient glow bleeding from the 5000K lightbox onto the dark workbench
        sx0 = int(round((0.5 - lb_hw / (2.0 * bench_hx)) * width))
        sx1 = int(round((0.5 + lb_hw / (2.0 * bench_hx)) * width))
        sy0 = int(round((0.5 - lb_hh / (2.0 * bench_hy)) * height))
        sy1 = int(round((0.5 + lb_hh / (2.0 * bench_hy)) * height))
        glow_l = Image.new("L", (width, height), 0)
        ImageDraw.Draw(glow_l).rectangle([sx0, sy0, sx1, sy1], fill=95)
        glow_l = glow_l.filter(ImageFilter.GaussianBlur(radius=max(14, int(round(42 * scale_factor)))))

        # Loupe trajectory cleanly across the center hero 120 frame in book/lightbox normalized coords
        hu0, hu1 = hero_u_bounds
        fu_clamp = max(0.25, min(0.75, float(focal_uv[0])))
        fv_clamp = max(0.28, min(0.72, float(focal_uv[1])))
        target_u = hu0 + (hu1 - hu0) * fu_clamp
        target_v = (fv_clamp - 0.5) * 0.58

        return {
            "kind": "film_contact_loupe_3d",
            "bench_rgb": bench_rgb,
            "bench_glow_l": glow_l,
            "lightbox_rgba": lb_img,
            "bench_hx": bench_hx,
            "bench_hy": bench_hy,
            "lb_hw": lb_hw,
            "lb_hh": lb_hh,
            "loupe_start_uv": (max(hu0 + 0.08, target_u - 0.14), max(-0.28, target_v - 0.05)),
            "loupe_end_uv": (min(hu1 - 0.08, target_u + 0.14), min(0.28, target_v + 0.05)),
            "aspect": aspect,
        }

    # ------------------------------------------------------------------
    # NEW #5: sunlit_glass_vitrine (Recessed Matted Print 3.5cm Below Beveled Architectural Glass Top + Brass Trim)
    # ------------------------------------------------------------------
    if mode == "sunlit_glass_vitrine":
        desk_rgb = build_walnut_tabletop_rgb(width, height, seed=3901, base_rgb=(54.0, 43.0, 35.0))
        desk_hx, desk_hy = 0.72 * aspect, 0.72

        vw = max(140, int(round(width * 0.80)) & ~1)
        vh = max(140, int(round(height * 0.82)) & ~1)
        vit_hw = 0.40 * aspect
        vit_hh = 0.41

        # Recessed museum display base (Z=0.012): dark walnut velvet display bed + cream cotton matted hero print!
        base_img = make_surface_fn(vw, vh, (34, 32, 30), seed=3902, grad_top=2.0, grad_bot=-3.0, grain_std=1.6)
        bd = ImageDraw.Draw(base_img)
        tray_m = max(16, int(round(40 * scale_factor)))
        # Cream fine-art mat resting centered inside the walnut vitrine bed
        mat_w = vw - tray_m * 2
        mat_h = vh - tray_m * 2
        mat_im = make_surface_fn(mat_w, mat_h, (240, 236, 228), seed=3903, grad_top=2.0, grad_bot=-2.0, grain_std=1.4)
        mf_arr = np.asarray(mat_im, dtype=np.float32)
        fiber_v = mf_arr - np.mean(mf_arr, axis=(0, 1), keepdims=True)
        in_x, in_top, in_bot = max(18, int(round(56 * scale_factor))), max(16, int(round(46 * scale_factor))), max(30, int(round(82 * scale_factor)))
        pi_w, pi_h = _fit_inside_box(raw_primary, mat_w - in_x * 2, mat_h - in_top - in_bot)
        pix, piy = (mat_w - pi_w) // 2, in_top + (mat_h - in_top - in_bot - pi_h) // 2
        _bake_photo_into_paper(mat_im, raw_primary, pix, piy, pi_w, pi_h, paper_fiber=fiber_v, deboss=True, matte_lift=3.8)
        md = ImageDraw.Draw(mat_im)
        t_cap = (kb.caption_title or "").strip()
        s_cap = (kb.caption_subtitle or "").strip()
        if t_cap:
            f_t = load_font_fn(max(10, int(round(16 * scale_factor))), bold=True, serif=True, text=t_cap)
            lns = wrap_text_fn(md, t_cap, f_t, pi_w, max_lines=1)
            if lns:
                md.text((pix, piy + pi_h + max(8, int(round(16 * scale_factor)))), lns[0], font=f_t, fill=(38, 35, 32))
        if s_cap:
            f_s = load_font_fn(max(9, int(round(12 * scale_factor))), bold=False, serif=False, text=s_cap)
            lns = wrap_text_fn(md, s_cap, f_s, pi_w, max_lines=1)
            if lns:
                md.text((pix, piy + pi_h + max(22, int(round(38 * scale_factor)))), lns[0], font=f_s, fill=(92, 86, 78))
        # Subtle shadow under mat card inside velvet bed
        bd.rectangle([tray_m + 3, tray_m + 4, tray_m + mat_w + 5, tray_m + mat_h + 6], fill=(16, 15, 14))
        base_img.paste(mat_im, (tray_m, tray_m))
        bd.rectangle([0, 0, vw - 1, vh - 1], outline=(98, 78, 56), width=max(2, int(round(4 * scale_factor))))

        # Top suspended crystal-clear beveled glass & brushed-brass vitrine lid (Z=0.054 -> genuine 3D spatial parallax!)
        glass_top = Image.new("RGBA", (vw, vh), (0, 0, 0, 0))
        gd = ImageDraw.Draw(glass_top)
        bev_w = max(8, int(round(18 * scale_factor)))
        # Subtle transparent crystal-glass edge refraction rim + crisp architectural bevel lines
        gd.rectangle([0, 0, vw - 1, bev_w], fill=(238, 245, 252, 48))
        gd.rectangle([0, vh - bev_w, vw - 1, vh - 1], fill=(208, 222, 236, 40))
        gd.rectangle([0, 0, bev_w, vh - 1], fill=(234, 242, 250, 44))
        gd.rectangle([vw - bev_w, 0, vw - 1, vh - 1], fill=(204, 218, 232, 38))
        # Thin brushed-brass vitrine outer bezel + 4 brass L-brackets + inner bevel glass catchlight
        brass_w = max(2, int(round(5 * scale_factor)))
        gd.rectangle([0, 0, vw - 1, vh - 1], outline=(196, 168, 114, 245), width=brass_w)
        gd.rectangle([bev_w, bev_w, vw - 1 - bev_w, vh - 1 - bev_w], outline=(248, 252, 255, 145), width=max(1, int(round(1.5 * scale_factor))))
        # 45° glass bevel miter lines at the 4 corners
        gd.line([(brass_w, brass_w), (bev_w, bev_w)], fill=(252, 254, 255, 190), width=max(1, int(round(1.5 * scale_factor))))
        gd.line([(vw - brass_w, brass_w), (vw - bev_w, bev_w)], fill=(238, 244, 250, 165), width=max(1, int(round(1.5 * scale_factor))))
        gd.line([(brass_w, vh - brass_w), (bev_w, vh - bev_w)], fill=(224, 234, 244, 155), width=max(1, int(round(1.5 * scale_factor))))
        gd.line([(vw - brass_w, vh - brass_w), (vw - bev_w, vh - bev_w)], fill=(214, 226, 238, 145), width=max(1, int(round(1.5 * scale_factor))))

        sx0 = int(round((0.5 - vit_hw / (2.0 * desk_hx)) * width))
        sx1 = int(round((0.5 + vit_hw / (2.0 * desk_hx)) * width))
        sy0 = int(round((0.5 - vit_hh / (2.0 * desk_hy)) * height))
        sy1 = int(round((0.5 + vit_hh / (2.0 * desk_hy)) * height))
        desk_shadow_l = _make_dual_shadow_l(
            width, height, (sx0, sy0, sx1, sy1), scale_factor,
            broad_offset=(18.0, 22.0), broad_blur=28.0, contact_blur=8.0, broad_alpha=155, contact_alpha=190, radius_px=3.0,
        )

        return {
            "kind": "sunlit_glass_vitrine",
            "desk_rgb": desk_rgb,
            "desk_shadow_l": desk_shadow_l,
            "base_rgba": base_img.convert("RGBA"),
            "glass_top_rgba": glass_top,
            "desk_hx": desk_hx,
            "desk_hy": desk_hy,
            "vit_hw": vit_hw,
            "vit_hh": vit_hh,
            "aspect": aspect,
        }

    # ------------------------------------------------------------------
    # NEW #6: darkroom_tray_ripples (Glazed Ceramic Darkroom Developing Tray + Submerged Fiber Print + Liquid Ripples)
    # ------------------------------------------------------------------
    # Dark slate darkroom sink bench
    bench_rgb = make_surface_fn(width, height, (26, 28, 32), seed=4001, grad_top=3.0, grad_bot=-4.0, grain_std=1.8)
    bench_hx, bench_hy = 0.72 * aspect, 0.72

    tw = max(140, int(round(width * 0.84)) & ~1)
    th = max(140, int(round(height * 0.84)) & ~1)
    tray_hw = 0.42 * aspect
    tray_hh = 0.42

    # Sculpted glazed warm-ivory ceramic darkroom tray with subtle glossy ceramic rim & interior basin wall
    tray_arr = np.zeros((th, tw, 4), dtype=np.float32)
    yy_t, xx_t = np.mgrid[0:th, 0:tw].astype(np.float32)
    corner_r = max(12.0, 28.0 * scale_factor)
    dx_c = np.maximum(0.0, np.maximum(corner_r - xx_t, xx_t - (tw - 1 - corner_r)))
    dy_c = np.maximum(0.0, np.maximum(corner_r - yy_t, yy_t - (th - 1 - corner_r)))
    dist_c = np.sqrt(dx_c * dx_c + dy_c * dy_c)
    tray_alpha = np.clip((corner_r + 0.8 - dist_c) / 1.5, 0.0, 1.0)

    rim_w = max(16.0, 36.0 * scale_factor)
    d_edge = np.minimum(np.minimum(xx_t, (tw - 1) - xx_t), np.minimum(yy_t, (th - 1) - yy_t))
    # Smooth sculpted rolled ceramic rim lip (bright glossy crest, deeper wet inner basin wall)
    rim_profile = np.sin(np.clip(d_edge / rim_w, 0.0, 1.0) * math.pi)
    basin_depth = np.clip((d_edge - rim_w) / max(8.0, 26.0 * scale_factor), 0.0, 1.0)
    cer_lum = 210.0 + 26.0 * rim_profile - 28.0 * (1.0 - np.clip(d_edge / (rim_w * 1.45), 0.0, 1.0)) * (d_edge > rim_w * 0.75)
    cer_lum = np.where(d_edge > rim_w * 1.35, 224.0 - 8.0 * (1.0 - basin_depth), cer_lum)
    # Subtle studio light gradient across glazed porcelain
    cer_grad = 1.0 + 0.05 * (0.45 - xx_t / float(tw)) + 0.05 * (0.40 - yy_t / float(th))
    tray_arr[:, :, 0] = np.clip(cer_lum * 1.01 * cer_grad, 30.0, 250.0)
    tray_arr[:, :, 1] = np.clip(cer_lum * 0.99 * cer_grad, 30.0, 248.0)
    tray_arr[:, :, 2] = np.clip(cer_lum * 0.95 * cer_grad, 30.0, 242.0)
    tray_arr[:, :, 3] = tray_alpha * 255.0
    tray_rgba = Image.fromarray(np.clip(tray_arr, 0, 255).astype(np.uint8), mode="RGBA")

    # Submerged fiber-base archival print (both final living-color version & initial soft selenium-silver developing state!)
    basin_pad = int(round(rim_w * 1.55))
    sub_w = max(80, tw - basin_pad * 2)
    sub_h = max(80, th - basin_pad * 2)
    # White fiber paper print border around submerged photograph
    p_bor = max(12, int(round(24 * scale_factor)))
    pi_w, pi_h = _fit_inside_box(raw_primary, sub_w - p_bor * 2, sub_h - p_bor * 2)
    card_w, card_h = pi_w + p_bor * 2, pi_h + p_bor * 2
    cx_p = (tw - card_w) // 2
    cy_p = (th - card_h) // 2

    # Build full-tray color & selenium-silver submerged layers (same coordinates so liquid refraction warps cleanly!)
    tray_color_rgb = tray_rgba.convert("RGB")
    td_c = ImageDraw.Draw(tray_color_rgb)
    # Subtle wet paper drop shadow on porcelain basin floor
    td_c.rectangle([cx_p + 3, cy_p + 4, cx_p + card_w + 5, cy_p + card_h + 6], fill=(168, 165, 158))
    td_c.rectangle([cx_p, cy_p, cx_p + card_w, cy_p + card_h], fill=(242, 239, 232), outline=(202, 198, 190), width=1)
    fit_col = ImageOps.fit(raw_primary, (pi_w, pi_h), method=Image.Resampling.LANCZOS)
    tray_color_rgb.paste(fit_col, (cx_p + p_bor, cy_p + p_bor))

    # Selenium-silver developing emergence state (warm archival monochrome -> smoothly develops into natural color!)
    fit_gray = np.asarray(fit_col.convert("L"), dtype=np.float32)
    sel_arr = np.stack((fit_gray * 0.98 + 10.0, fit_gray * 0.94 + 8.0, fit_gray * 0.87 + 7.0), axis=-1)
    fit_sel = Image.fromarray(np.clip(sel_arr, 0, 255).astype(np.uint8), mode="RGB")
    tray_dev_rgb = tray_color_rgb.copy()
    tray_dev_rgb.paste(fit_sel, (cx_p + p_bor, cy_p + p_bor))

    tray_col_rgba = tray_color_rgb.convert("RGBA")
    tray_col_rgba.putalpha(tray_rgba.split()[3])
    tray_dev_rgba = tray_dev_rgb.convert("RGBA")
    tray_dev_rgba.putalpha(tray_rgba.split()[3])

    # Liquid mask (strictly inside the ceramic rim walls so ripples stay realistically inside the tray water!)
    water_u_max = 1.0 - (rim_w * 1.15) / (0.5 * float(tw))
    water_v_max = 1.0 - (rim_w * 1.15) / (0.5 * float(th))

    sx0 = int(round((0.5 - tray_hw / (2.0 * bench_hx)) * width))
    sx1 = int(round((0.5 + tray_hw / (2.0 * bench_hx)) * width))
    sy0 = int(round((0.5 - tray_hh / (2.0 * bench_hy)) * height))
    sy1 = int(round((0.5 + tray_hh / (2.0 * bench_hy)) * height))
    bench_shadow_l = _make_dual_shadow_l(
        width, height, (sx0, sy0, sx1, sy1), scale_factor,
        broad_offset=(16.0, 20.0), broad_blur=26.0, contact_blur=8.0, broad_alpha=155, contact_alpha=195, radius_px=24.0,
    )

    return {
        "kind": "darkroom_tray_ripples",
        "bench_rgb": bench_rgb,
        "bench_shadow_l": bench_shadow_l,
        "tray_col_rgba": tray_col_rgba,
        "tray_dev_rgba": tray_dev_rgba,
        "bench_hx": bench_hx,
        "bench_hy": bench_hy,
        "tray_hw": tray_hw,
        "tray_hh": tray_hh,
        "water_u_max": water_u_max,
        "water_v_max": water_v_max,
        "aspect": aspect,
    }


# ==============================================================================
# 4. EXACT CPU RENDERERS (ALL 10 MODES)
# ==============================================================================


def render_physical_3d_scene_cpu(
    scene: dict[str, Any],
    width: int,
    height: int,
    t_norm: float,
    eased: float,
) -> Image.Image:
    """CPU reference renderer for all 10 photorealistic 3D scenes (exact mathematical parity with GPU)."""
    kind = str(scene["kind"])
    aspect = float(scene["aspect"])

    # ------------------------------------------------------------------
    # UPGRADED #1: passepartout_shadowbox
    # ------------------------------------------------------------------
    if kind == "passepartout_shadowbox":
        cam = make_3d_camera(
            pitch_deg=4.2 - 1.6 * eased,
            yaw_deg=-4.8 + 9.6 * eased,
            cam_dist=2.76,
            f_len=2.65,
            target_xyz=((eased - 0.5) * 0.036, 0.0, 0.022),
        )
        dx, dy, dz = _rays_np(width, height, aspect, cam)
        dz_s = np.minimum(dz, -1e-4)
        cp = cam["cam_pos"]

        whx, why = float(scene["wall_hx"]), float(scene["wall_hy"])
        fhw, fhh = float(scene["frame_hw"]), float(scene["frame_hh"])

        # Plane 0 (Z=0): Venetian plaster wall + soft directional cast shadow
        t0 = -cp[2] / dz_s
        x0, y0 = cp[0] + t0 * dx, cp[1] + t0 * dy
        wall_rgb = bilinear_sample_np(np.asarray(scene["wall_rgb"], dtype=np.float32), np.clip(x0 / whx, -1.0, 1.0), np.clip(y0 / why, -1.0, 1.0))
        sh_dx = 0.014 - 0.010 * eased
        sh_dy = 0.016
        sh_v = bilinear_sample_np(np.asarray(scene["wall_shadow_l"], dtype=np.float32), (x0 - sh_dx) / whx, (y0 - sh_dy) / why) / 255.0
        canvas = wall_rgb * (1.0 - 0.66 * sh_v[..., None])

        # Plane 1 (Z=0.012): Recessed archival cotton-rag photograph sitting BEHIND the mat window!
        t1 = (0.012 - cp[2]) / dz_s
        u1 = (cp[0] + t1 * dx) / fhw
        v1 = (cp[1] + t1 * dy) / fhh
        rec_rgb = bilinear_sample_np(np.asarray(scene["recess_rgb"], dtype=np.float32), u1, v1)
        in_f1 = ((np.abs(u1) <= 1.0) & (np.abs(v1) <= 1.0)).astype(np.float32)[..., None]

        # Real directional shadow cast by the deep 45° beveled mat onto the recessed photograph!
        wu0, wv0, wu1, wv1 = scene["win_uv"]
        # Shadow projects down-right from upper-left window light onto recessed print
        d_top = np.clip((v1 - wv0) / 0.052, 0.0, 1.0)
        d_left = np.clip((u1 - wu0) / 0.044, 0.0, 1.0)
        in_win = (u1 >= wu0) & (u1 <= wu1) & (v1 >= wv0) & (v1 <= wv1)
        mat_sh = np.where(in_win, 0.80 + 0.20 * np.minimum(d_top, d_left), 1.0)
        rec_rgb = rec_rgb * mat_sh[..., None]
        canvas = canvas * (1.0 - in_f1) + rec_rgb * in_f1

        # Plane 2 (Z=0.040): Deep bevel-cut museum mat + mitered oak & brass gallery frame
        t2 = (0.040 - cp[2]) / dz_s
        u2 = (cp[0] + t2 * dx) / fhw
        v2 = (cp[1] + t2 * dy) / fhh
        mf_rgba = bilinear_sample_np(np.asarray(scene["mat_frame_rgba"], dtype=np.float32), u2, v2)
        mf_a = np.clip(mf_rgba[..., 3:4] / 255.0, 0.0, 1.0)
        # Subtle gallery light sweep across oak frame & mat
        lit2 = (0.98 + 0.045 * (-u2 * (0.65 - 0.30 * eased) - v2 * 0.35))[..., None]
        canvas = canvas * (1.0 - mf_a) + np.clip(mf_rgba[..., :3] * lit2, 0.0, 255.0) * mf_a

        # Plane 3 (Z=0.048): Whisper-subtle anti-reflective museum glass skylight reflection
        t3 = (0.048 - cp[2]) / dz_s
        u3 = (cp[0] + t3 * dx) / fhw
        v3 = (cp[1] + t3 * dy) / fhh
        in_glass = ((np.abs(u3) <= 0.94) & (np.abs(v3) <= 0.94)).astype(np.float32)
        diag = (u3 - (-0.42 + 0.88 * eased)) + v3 * 0.42
        glint = (np.exp(-((diag / 0.22) ** 2)) * 13.0 + np.exp(-(((diag - 0.34) / 0.09) ** 2)) * 6.5) * in_glass
        canvas = canvas + glint[..., None] * np.array([1.0, 0.98, 0.94], dtype=np.float32)
        return Image.fromarray(np.clip(canvas, 0.0, 255.0).astype(np.uint8), mode="RGB")

    # ------------------------------------------------------------------
    # UPGRADED #2: vintage_postcard_deck
    # ------------------------------------------------------------------
    if kind == "vintage_postcard_deck":
        cam = make_3d_camera(
            pitch_deg=14.5 - 2.6 * eased,
            yaw_deg=-4.4 + 8.8 * eased,
            cam_dist=2.84,
            f_len=2.66,
            target_xyz=((eased - 0.5) * 0.042, 0.008, 0.016),
        )
        dx, dy, dz = _rays_np(width, height, aspect, cam)
        dz_s = np.minimum(dz, -1e-4)
        cp = cam["cam_pos"]
        dhx, dhy = float(scene["desk_hx"]), float(scene["desk_hy"])

        # Gentle physical settling slide of the two linen postcards
        slide = float(min(1.0, t_norm / 0.58))
        slide_e = slide * slide * slide * (slide * (slide * 6.0 - 15.0) + 10.0)
        if scene["has_two_photos"]:
            c1_cx, c1_cy = -0.24 - 0.04 * slide_e, -0.015
            c2_cx, c2_cy = 0.22 + 0.045 * slide_e, 0.025
        else:
            # Vintage postcard back tucked neatly to upper-left, hero printed postcard front-right
            c1_cx, c1_cy = -0.22 - 0.035 * slide_e, -0.035
            c2_cx, c2_cy = 0.16 + 0.035 * slide_e, 0.030

        c1_hw, c1_hh = float(scene["c1_hw"]), float(scene["c1_hh"])
        c2_hw, c2_hh = float(scene["c2_hw"]), float(scene["c2_hh"])
        c1_arr = np.asarray(scene["card1_rgba"], dtype=np.float32)
        c2_arr = np.asarray(scene["card2_rgba"], dtype=np.float32)

        # Plane 0 (Z=0): Walnut tabletop + soft studio-diffused cast shadows of BOTH cards
        t0 = -cp[2] / dz_s
        x0, y0 = cp[0] + t0 * dx, cp[1] + t0 * dy
        canvas = bilinear_sample_np(np.asarray(scene["desk_rgb"], dtype=np.float32), np.clip(x0 / dhx, -1.0, 1.0), np.clip(y0 / dhy, -1.0, 1.0))

        sh1_arr = np.asarray(scene["card1_shadow_l"], dtype=np.float32)
        sh2_arr = np.asarray(scene["card2_shadow_l"], dtype=np.float32)
        sh_dx, sh_dy = 0.015 - 0.007 * eased, 0.018
        sh1_a = bilinear_sample_np(sh1_arr, (x0 - c1_cx - sh_dx) / c1_hw, (y0 - c1_cy - sh_dy) / c1_hh) / 255.0
        sh2_a = bilinear_sample_np(sh2_arr, (x0 - c2_cx - sh_dx * 1.30) / c2_hw, (y0 - c2_cy - sh_dy * 1.30) / c2_hh) / 255.0
        canvas = canvas * (1.0 - 0.62 * np.maximum(sh1_a, sh2_a)[..., None])

        # Plane 1 (Z=0.012): Lower thick linen postcard + soft diffused shadow cast onto it by upper postcard!
        t1 = (0.012 - cp[2]) / dz_s
        x1, y1 = cp[0] + t1 * dx, cp[1] + t1 * dy
        u1, v1 = (x1 - c1_cx) / c1_hw, (y1 - c1_cy) / c1_hh
        c1_s = bilinear_sample_np(c1_arr, u1, v1)
        c1_a = np.clip(c1_s[..., 3:4] / 255.0, 0.0, 1.0)
        sh_over1 = bilinear_sample_np(sh2_arr, (x1 - c2_cx - sh_dx * 0.72) / c2_hw, (y1 - c2_cy - sh_dy * 0.72) / c2_hh) / 255.0
        win1 = (1.0 + 0.045 * (-x1 * 0.65 - y1 * 0.35 + (eased - 0.5) * 0.16))[..., None]
        c1_lit = np.clip(c1_s[..., :3] * win1 * (1.0 - 0.36 * sh_over1[..., None]), 0.0, 255.0)
        canvas = canvas * (1.0 - c1_a) + c1_lit * c1_a

        # Plane 2 (Z=0.026): Upper thick linen postcard
        t2 = (0.026 - cp[2]) / dz_s
        x2, y2 = cp[0] + t2 * dx, cp[1] + t2 * dy
        u2, v2 = (x2 - c2_cx) / c2_hw, (y2 - c2_cy) / c2_hh
        c2_s = bilinear_sample_np(c2_arr, u2, v2)
        c2_a = np.clip(c2_s[..., 3:4] / 255.0, 0.0, 1.0)
        win2 = (1.01 + 0.050 * (-x2 * 0.65 - y2 * 0.35 + (eased - 0.5) * 0.16))[..., None]
        canvas = canvas * (1.0 - c2_a) + np.clip(c2_s[..., :3] * win2, 0.0, 255.0) * c2_a
        return Image.fromarray(np.clip(canvas, 0.0, 255.0).astype(np.uint8), mode="RGB")

    # ------------------------------------------------------------------
    # UPGRADED #3: museum_acrylic_float
    # ------------------------------------------------------------------
    if kind == "museum_acrylic_float":
        cam = make_3d_camera(
            pitch_deg=3.5 - 1.5 * eased,
            yaw_deg=-5.2 + 10.4 * eased,
            cam_dist=2.76,
            f_len=2.64,
            target_xyz=((eased - 0.5) * 0.035, 0.0, 0.022),
        )
        dx, dy, dz = _rays_np(width, height, aspect, cam)
        dz_s = np.minimum(dz, -1e-4)
        cp = cam["cam_pos"]
        whx, why = float(scene["wall_hx"]), float(scene["wall_hy"])
        ahw, ahh = float(scene["acr_hw"]), float(scene["acr_hh"])
        acr_arr = np.asarray(scene["acrylic_rgba"], dtype=np.float32)

        # Plane 0 (Z=0): Gallery Venetian plaster wall + floating 3.8cm standoff drop shadow
        t0 = -cp[2] / dz_s
        x0, y0 = cp[0] + t0 * dx, cp[1] + t0 * dy
        canvas = bilinear_sample_np(np.asarray(scene["wall_rgb"], dtype=np.float32), np.clip(x0 / whx, -1.0, 1.0), np.clip(y0 / why, -1.0, 1.0))
        sh_dx = 0.030 - 0.024 * eased
        sh_dy = 0.024
        sh_v = bilinear_sample_np(np.asarray(scene["wall_shadow_l"], dtype=np.float32), (x0 - sh_dx) / whx, (y0 - sh_dy) / why) / 255.0
        canvas = canvas * (1.0 - 0.64 * sh_v[..., None])

        # Plane 1 (Z=0.024): Thick translucent back-side prism of the Diasec acrylic block (gives visible 3D acrylic slab edge!)
        t1 = (0.024 - cp[2]) / dz_s
        u1, v1 = (cp[0] + t1 * dx) / ahw, (cp[1] + t1 * dy) / ahh
        in_slab = ((np.abs(u1) <= 1.006) & (np.abs(v1) <= 1.006)).astype(np.float32)[..., None]
        slab_col = np.array([218.0, 224.0, 232.0], dtype=np.float32)
        canvas = canvas * (1.0 - in_slab * 0.65) + slab_col * (in_slab * 0.65)

        # Plane 2 (Z=0.038): Face-mounted glossy print + beveled acrylic rim + brushed brass wall standoffs
        t2 = (0.038 - cp[2]) / dz_s
        u2, v2 = (cp[0] + t2 * dx) / ahw, (cp[1] + t2 * dy) / ahh
        acr_s = bilinear_sample_np(acr_arr, u2, v2)
        acr_a = np.clip(acr_s[..., 3:4] / 255.0, 0.0, 1.0)
        # Soft diagonal overhead gallery track-light specular sheen gliding smoothly across acrylic face
        diag = (u2 - (-0.55 + 1.15 * eased)) + v2 * 0.36
        sheen = (np.exp(-((diag / 0.16) ** 2)) * 22.0 + np.exp(-(((diag - 0.28) / 0.07) ** 2)) * 9.0)[..., None]
        lit_acr = np.clip(acr_s[..., :3] + sheen * np.array([1.0, 0.99, 0.96], dtype=np.float32), 0.0, 255.0)
        canvas = canvas * (1.0 - acr_a) + lit_acr * acr_a
        return Image.fromarray(np.clip(canvas, 0.0, 255.0).astype(np.uint8), mode="RGB")

    # ------------------------------------------------------------------
    # UPGRADED #4: polaroid_scrapbook
    # ------------------------------------------------------------------
    if kind == "polaroid_scrapbook":
        cam = make_3d_camera(
            pitch_deg=15.0 - 2.5 * eased,
            yaw_deg=-4.2 + 8.4 * eased,
            cam_dist=2.84,
            f_len=2.66,
            target_xyz=((eased - 0.5) * 0.040, 0.008, 0.015),
        )
        dx, dy, dz = _rays_np(width, height, aspect, cam)
        dz_s = np.minimum(dz, -1e-4)
        cp = cam["cam_pos"]
        dhx, dhy = float(scene["desk_hx"]), float(scene["desk_hy"])
        c1_arr = np.asarray(scene["card1_rgba"], dtype=np.float32)
        c2_arr = np.asarray(scene["card2_rgba"], dtype=np.float32)
        c1_hw, c1_hh = float(scene["c1_hw"]), float(scene["c1_hh"])
        c2_hw, c2_hh = float(scene["c2_hw"]), float(scene["c2_hh"])

        sh1_arr = np.asarray(scene["card1_shadow_l"], dtype=np.float32)
        sh2_arr = np.asarray(scene["card2_shadow_l"], dtype=np.float32)
        if scene["has_two"]:
            c1_cx, c1_cy = -0.22, -0.015
            c2_cx, c2_cy = 0.21, 0.020
            # Lower card = c1 (Z=0.012), Upper card = c2 (Z=0.025)
            bot_arr, bot_sh, bot_cx, bot_cy, bot_hw, bot_hh = c1_arr, sh1_arr, c1_cx, c1_cy, c1_hw, c1_hh
            top_arr, top_sh, top_cx, top_cy, top_hw, top_hh = c2_arr, sh2_arr, c2_cx, c2_cy, c2_hw, c2_hh
        else:
            # Cream keepsake stationery underneath (c2), single proud hero Polaroid on top (c1)
            bot_arr, bot_sh, bot_cx, bot_cy, bot_hw, bot_hh = c2_arr, sh2_arr, 0.14, 0.035, c2_hw, c2_hh
            top_arr, top_sh, top_cx, top_cy, top_hw, top_hh = c1_arr, sh1_arr, -0.04, -0.010, c1_hw, c1_hh

        # Plane 0 (Z=0): Studio Belgian linen desk + soft diffused cast shadows
        t0 = -cp[2] / dz_s
        x0, y0 = cp[0] + t0 * dx, cp[1] + t0 * dy
        canvas = bilinear_sample_np(np.asarray(scene["desk_rgb"], dtype=np.float32), np.clip(x0 / dhx, -1.0, 1.0), np.clip(y0 / dhy, -1.0, 1.0))
        sh_dx, sh_dy = 0.015 - 0.007 * eased, 0.018
        sh_b = bilinear_sample_np(bot_sh, (x0 - bot_cx - sh_dx) / bot_hw, (y0 - bot_cy - sh_dy) / bot_hh) / 255.0
        sh_t = bilinear_sample_np(top_sh, (x0 - top_cx - sh_dx * 1.30) / top_hw, (y0 - top_cy - sh_dy * 1.30) / top_hh) / 255.0
        canvas = canvas * (1.0 - 0.50 * np.maximum(sh_b, sh_t)[..., None])

        # Plane 1 (Z=0.012): Lower card
        t1 = (0.012 - cp[2]) / dz_s
        x1, y1 = cp[0] + t1 * dx, cp[1] + t1 * dy
        u1, v1 = (x1 - bot_cx) / bot_hw, (y1 - bot_cy) / bot_hh
        b_s = bilinear_sample_np(bot_arr, u1, v1)
        b_a = np.clip(b_s[..., 3:4] / 255.0, 0.0, 1.0)
        sh_ov = bilinear_sample_np(top_sh, (x1 - top_cx - sh_dx * 0.75) / top_hw, (y1 - top_cy - sh_dy * 0.75) / top_hh) / 255.0
        b_lit = np.clip(b_s[..., :3] * (1.0 - 0.32 * sh_ov[..., None]), 0.0, 255.0)
        canvas = canvas * (1.0 - b_a) + b_lit * b_a

        # Plane 2 (Z=0.025 + gentle physical Polaroid corner curl): Top glossy SX-70 instant-film print
        t2 = (0.025 - cp[2]) / dz_s
        x2, y2 = cp[0] + t2 * dx, cp[1] + t2 * dy
        u2, v2 = (x2 - top_cx) / top_hw, (y2 - top_cy) / top_hh
        # Subtle 1-step physical corner curl on top Polaroid (corners curl up +0.008 off the desk!)
        curl_z = 0.025 + 0.008 * np.clip((u2 * u2 + v2 * v2) * 0.55, 0.0, 1.0)
        t2c = (curl_z - cp[2]) / dz_s
        x2c, y2c = cp[0] + t2c * dx, cp[1] + t2c * dy
        u2c, v2c = (x2c - top_cx) / top_hw, (y2c - top_cy) / top_hh
        t_s = bilinear_sample_np(top_arr, u2c, v2c)
        t_a = np.clip(t_s[..., 3:4] / 255.0, 0.0, 1.0)
        # Subtle glossy emulsion window reflection gliding gently across Polaroid surface
        diag = (u2c - (-0.50 + 1.05 * eased)) + v2c * 0.45
        gloss = (np.exp(-((diag / 0.24) ** 2)) * 16.0)[..., None]
        t_lit = np.clip(t_s[..., :3] * (1.0 + 0.035 * (-u2c * 0.5 - v2c * 0.3))[..., None] + gloss, 0.0, 255.0)
        canvas = canvas * (1.0 - t_a) + t_lit * t_a
        return Image.fromarray(np.clip(canvas, 0.0, 255.0).astype(np.uint8), mode="RGB")

    # ------------------------------------------------------------------
    # NEW #1: museum_easel_studio (Leaning 10° Oak & Brass Frame on Sunlit Console + Drifting Window Foliage)
    # ------------------------------------------------------------------
    if kind == "museum_easel_studio":
        cam = make_3d_camera(
            pitch_deg=3.0 - 1.2 * eased,
            yaw_deg=-5.0 + 10.0 * eased,
            cam_dist=2.76,
            f_len=2.66,
            target_xyz=((eased - 0.5) * 0.036, 0.0, 0.035),
        )
        dx, dy, dz = _rays_np(width, height, aspect, cam)
        dz_s = np.minimum(dz, -1e-4)
        cp = cam["cam_pos"]
        whx, why = float(scene["wall_hx"]), float(scene["wall_hy"])
        fhw, fhh = float(scene["frame_hw"]), float(scene["frame_hh"])

        # Plane 0 (Z=0): Warm Venetian plaster wall + oak console ledge + frame cast shadow
        t0 = -cp[2] / dz_s
        x0, y0 = cp[0] + t0 * dx, cp[1] + t0 * dy
        wall_rgb = bilinear_sample_np(np.asarray(scene["wall_rgb"], dtype=np.float32), np.clip(x0 / whx, -1.0, 1.0), np.clip(y0 / why, -1.0, 1.0))
        sh_v = bilinear_sample_np(np.asarray(scene["wall_shadow_l"], dtype=np.float32), (x0 - 0.024) / whx, (y0 - 0.008) / why) / 255.0
        canvas = wall_rgb * (1.0 - 0.56 * sh_v[..., None])

        # Gently drifting dappled afternoon window foliage shadow across the plaster wall!
        gobo_arr = np.asarray(scene["foliage_gobo_l"], dtype=np.float32)
        g_u = np.clip((x0 / whx) - 0.08 * eased + 0.04, -1.0, 1.0)
        g_v = np.clip((y0 / why) - 0.025 * math.sin(math.pi * eased), -1.0, 1.0)
        gobo_w = bilinear_sample_np(gobo_arr, g_u, g_v) / 255.0
        canvas = canvas * (1.0 - 0.24 * gobo_w[..., None])

        # Plane 1 (Tilted 10° back leaning against the plaster wall!): Exact tilted 3D ray-plane intersection!
        tilt_r = math.radians(10.0)
        # Bottom rests forward on console (Z=0.075), top leans back near plaster wall (Z=0.010)
        n_y, n_z = -math.sin(tilt_r), math.cos(tilt_r)
        p0_y, p0_z = 0.008, 0.042
        denom = np.minimum(dy * n_y + dz * n_z, -1e-4)
        t_f = ((p0_y - cp[1]) * n_y + (p0_z - cp[2]) * n_z) / denom
        xf = cp[0] + t_f * dx
        yf = cp[1] + t_f * dy
        # Project onto frame's tilted local Y axis
        vf_local = (yf - p0_y) / max(1e-4, math.cos(tilt_r))
        uf, vf = xf / fhw, vf_local / fhh

        fr_s = bilinear_sample_np(np.asarray(scene["frame_rgba"], dtype=np.float32), uf, vf)
        fr_a = np.clip(fr_s[..., 3:4] / 255.0, 0.0, 1.0)
        # Subtle warm afternoon sunlight & whisper-soft foliage shadow kissing the outer glass edge
        diag = (uf - (-0.45 + 0.92 * eased)) + vf * 0.40
        glint = (np.exp(-((diag / 0.22) ** 2)) * 14.0)[..., None]
        gobo_glass = bilinear_sample_np(gobo_arr, np.clip(uf * 0.65 - 0.08 * eased, -1.0, 1.0), np.clip(vf * 0.65, -1.0, 1.0)) / 255.0
        fr_lit = np.clip(fr_s[..., :3] * (1.0 - 0.07 * gobo_glass[..., None]) + glint * np.array([1.0, 0.97, 0.91], dtype=np.float32), 0.0, 255.0)
        canvas = canvas * (1.0 - fr_a) + fr_lit * fr_a
        return Image.fromarray(np.clip(canvas, 0.0, 255.0).astype(np.uint8), mode="RGB")

    # ------------------------------------------------------------------
    # NEW #2: analog_projector_slide (35mm Leica Slide Projected on Warm Textured Plaster Wall)
    # ------------------------------------------------------------------
    if kind == "analog_projector_slide":
        # Subtle calm tripod/room camera drift over the textured plaster wall (zero tacky zoom!)
        cam = make_3d_camera(
            pitch_deg=1.5 - 0.8 * eased,
            yaw_deg=-2.4 + 4.8 * eased,
            cam_dist=2.72,
            f_len=2.68,
            target_xyz=((eased - 0.5) * 0.020, 0.0, 0.0),
        )
        dx, dy, dz = _rays_np(width, height, aspect, cam)
        dz_s = np.minimum(dz, -1e-4)
        cp = cam["cam_pos"]
        t0 = -cp[2] / dz_s
        wx, wy = cp[0] + t0 * dx, cp[1] + t0 * dy
        gx = wx / (0.50 * aspect)
        gy = wy / 0.50
        wgx = np.clip(wx / (0.64 * aspect), -1.0, 1.0)
        wgy = np.clip(wy / 0.64, -1.0, 1.0)

        wall_rgb = bilinear_sample_np(np.asarray(scene["wall_rgb"], dtype=np.float32), wgx, wgy)
        relief = (bilinear_sample_np(np.asarray(scene["relief_l"], dtype=np.float32), wgx, wgy) - 128.0) / 128.0

        # Silky Leica Pradovit optical focus lock during the opening 18% of the clip!
        foc_t = float(min(1.0, t_norm / 0.18))
        foc_e = foc_t * foc_t * foc_t * (foc_t * (foc_t * 6.0 - 15.0) + 10.0)
        p_sh = bilinear_sample_np(np.asarray(scene["proj_sharp_rgb"], dtype=np.float32), gx, gy)
        p_df = bilinear_sample_np(np.asarray(scene["proj_defoc_rgb"], dtype=np.float32), gx, gy)
        gate = bilinear_sample_np(np.asarray(scene["gate_l"], dtype=np.float32), gx, gy) / 255.0

        proj = p_df * (1.0 - foc_e) + p_sh * foc_e
        # Authentic optical tungsten projector falloff & subtle plaster wall micro-relief showing through light!
        r2 = gx * gx * 0.52 + gy * gy * 0.65
        lamp_falloff = (1.0 - 0.16 * r2) * (1.0 + 0.012 * math.sin(t_norm * 19.0))
        # Subtle warm tungsten tint + wall micro-relief modulation
        proj_lit = proj * lamp_falloff[..., None] * np.array([1.02, 0.995, 0.955], dtype=np.float32) * (1.0 + 0.055 * relief[..., None])

        # Optical additive light projection onto dim architectural plaster wall!
        wall_amb = wall_rgb * (1.0 - 0.25 * gate[..., None])
        # Soft spill halo around the bright slide gate illuminating surrounding plaster
        halo = (np.exp(-((r2 / 0.85) ** 2)) * 14.0)[..., None] * np.array([1.0, 0.94, 0.84], dtype=np.float32)
        out = wall_amb + halo + proj_lit * gate[..., None]

        # Delicate floating dust motes glowing softly ONLY inside the illuminated projector beam!
        m = scene["motes"]
        nx_q = (gx + 1.0) * 0.5
        ny_q = (gy + 1.0) * 0.5
        # Compute at 1/4 res for speed & silky bokeh
        qw, qh = max(48, width // 4), max(27, height // 4)
        ny_s, nx_s = np.mgrid[0:qh, 0:qw].astype(np.float32)
        nx_s /= max(1.0, float(qw - 1))
        ny_s /= max(1.0, float(qh - 1))
        m_acc = np.zeros((qh, qw), dtype=np.float32)
        for mx0, my0, mrad, mph in zip(m["mx0"], m["my0"], m["m_rad"], m["m_ph"]):
            cx_m = mx0 + 0.018 * math.sin(mph + eased * 3.8)
            cy_m = (my0 - 0.055 * eased) % 1.0
            twk = 0.60 + 0.40 * math.sin(mph + eased * 6.5)
            d2 = ((nx_s - cx_m) * aspect) ** 2 + (ny_s - cy_m) ** 2
            m_acc += np.exp(-d2 / (mrad * mrad)) * twk
        m_full = np.asarray(
            Image.fromarray(np.clip(m_acc * 90.0, 0, 255).astype(np.uint8), mode="L").resize((width, height), Image.Resampling.BILINEAR),
            dtype=np.float32,
        ) / 255.0
        out = out + (m_full * gate * 32.0)[..., None] * np.array([1.0, 0.95, 0.85], dtype=np.float32)
        return Image.fromarray(np.clip(out, 0.0, 255.0).astype(np.uint8), mode="RGB")

    # ------------------------------------------------------------------
    # NEW #3: linen_portfolio_box (Open Belgian Linen Clamshell Box + Stacked Prints + Silk Ribbon)
    # ------------------------------------------------------------------
    if kind == "linen_portfolio_box":
        cam = make_3d_camera(
            pitch_deg=14.0 - 2.6 * eased,
            yaw_deg=-4.6 + 9.2 * eased,
            cam_dist=2.84,
            f_len=2.68,
            target_xyz=((eased - 0.5) * 0.040, 0.008, 0.022),
        )
        dx, dy, dz = _rays_np(width, height, aspect, cam)
        dz_s = np.minimum(dz, -1e-4)
        cp = cam["cam_pos"]
        dhx, dhy = float(scene["desk_hx"]), float(scene["desk_hy"])
        bhw, bhh = float(scene["box_hw"]), float(scene["box_hh"])
        chw, chh = float(scene["card_hw"]), float(scene["card_hh"])

        # Plane 0 (Z=0): Oiled walnut tabletop + soft clamshell box shadow
        t0 = -cp[2] / dz_s
        x0, y0 = cp[0] + t0 * dx, cp[1] + t0 * dy
        canvas = bilinear_sample_np(np.asarray(scene["desk_rgb"], dtype=np.float32), np.clip(x0 / dhx, -1.0, 1.0), np.clip(y0 / dhy, -1.0, 1.0))
        sh_dx, sh_dy = 0.015 - 0.010 * eased, 0.018
        sh_v = bilinear_sample_np(np.asarray(scene["desk_shadow_l"], dtype=np.float32), (x0 - sh_dx) / dhx, (y0 - sh_dy) / dhy) / 255.0
        canvas = canvas * (1.0 - 0.78 * sh_v[..., None])

        # Plane 1 (Z=0.020): Open linen clamshell archival box + recessed tray + stacked paper edges + silk ribbon
        t1 = (0.020 - cp[2]) / dz_s
        u1, v1 = (cp[0] + t1 * dx) / bhw, (cp[1] + t1 * dy) / bhh
        bx_s = bilinear_sample_np(np.asarray(scene["box_rgba"], dtype=np.float32), u1, v1)
        bx_a = np.clip(bx_s[..., 3:4] / 255.0, 0.0, 1.0)
        win1 = (1.0 + 0.055 * (-u1 * (0.65 - 0.30 * eased) - v1 * 0.35))[..., None]
        canvas = canvas * (1.0 - bx_a) + np.clip(bx_s[..., :3] * win1, 0.0, 255.0) * bx_a

        # Plane 2 (Z=0.036): Top hero deckle-edge cotton-rag print floating cleanly on top of the stack!
        t2 = (0.036 - cp[2]) / dz_s
        u2, v2 = (cp[0] + t2 * dx) / chw, (cp[1] + t2 * dy) / chh
        pr_s = bilinear_sample_np(np.asarray(scene["print_rgba"], dtype=np.float32), u2, v2)
        pr_a = np.clip(pr_s[..., 3:4] / 255.0, 0.0, 1.0)
        win2 = (1.01 + 0.055 * (-u2 * (0.65 - 0.30 * eased) - v2 * 0.35))[..., None]
        # Subtle warm afternoon sunlight band drifting gently across the open portfolio
        beam = np.exp(-((((u2 - (-0.35 + 0.75 * eased)) + v2 * 0.32) / 0.45) ** 2)) * 9.5
        pr_lit = np.clip(pr_s[..., :3] * win2 + beam[..., None] * np.array([1.0, 0.96, 0.90], dtype=np.float32), 0.0, 255.0)
        canvas = canvas * (1.0 - pr_a) + pr_lit * pr_a
        return Image.fromarray(np.clip(canvas, 0.0, 255.0).astype(np.uint8), mode="RGB")

    # ------------------------------------------------------------------
    # NEW #4: film_contact_loupe_3d (3D Angled Backlit 5000K Lightbox + 120 Film Strip + Gliding Convex Brass Loupe)
    # ------------------------------------------------------------------
    if kind == "film_contact_loupe_3d":
        cam = make_3d_camera(
            pitch_deg=15.0 - 2.2 * eased,
            yaw_deg=-3.6 + 7.2 * eased,
            cam_dist=2.82,
            f_len=2.66,
            target_xyz=((eased - 0.5) * 0.032, 0.006, 0.018),
        )
        dx, dy, dz = _rays_np(width, height, aspect, cam)
        dz_s = np.minimum(dz, -1e-4)
        cp = cam["cam_pos"]
        bhx, bhy = float(scene["bench_hx"]), float(scene["bench_hy"])
        lhw, lhh = float(scene["lb_hw"]), float(scene["lb_hh"])
        lb_arr = np.asarray(scene["lightbox_rgba"], dtype=np.float32)

        # Plane 0 (Z=0): Darkroom bench + warm 5000K lightbox glass ambient spill glow
        t0 = -cp[2] / dz_s
        x0, y0 = cp[0] + t0 * dx, cp[1] + t0 * dy
        bench = bilinear_sample_np(np.asarray(scene["bench_rgb"], dtype=np.float32), np.clip(x0 / bhx, -1.0, 1.0), np.clip(y0 / bhy, -1.0, 1.0))
        glow_v = bilinear_sample_np(np.asarray(scene["bench_glow_l"], dtype=np.float32), np.clip(x0 / bhx, -1.0, 1.0), np.clip(y0 / bhy, -1.0, 1.0)) / 255.0
        canvas = bench + glow_v[..., None] * np.array([110.0, 106.0, 98.0], dtype=np.float32)

        # Plane 1 (Z=0.018): Backlit 5000K lightbox + 120 Kodak Portra film strip
        t1 = (0.018 - cp[2]) / dz_s
        x1, y1 = cp[0] + t1 * dx, cp[1] + t1 * dy
        u1, v1 = x1 / lhw, y1 / lhh
        lb_s = bilinear_sample_np(lb_arr, u1, v1)
        lb_a = np.clip(lb_s[..., 3:4] / 255.0, 0.0, 1.0)

        # Gliding physical 3D machined-brass & black-anodized optical loupe (Z=0.044)
        su, sv = scene["loupe_start_uv"]
        eu, ev = scene["loupe_end_uv"]
        lu = su + (eu - su) * eased
        lv = sv + (ev - sv) * eased - 0.025 * math.sin(math.pi * eased)
        loupe_wx, loupe_wy = lu * lhw, lv * lhh

        # Directional cast shadow of the cylindrical brass loupe resting on the backlit lightbox (Z=0.018)
        sh_r = 0.145
        d_sh = np.sqrt((x1 - (loupe_wx + 0.024)) ** 2 + (y1 - (loupe_wy + 0.026)) ** 2)
        loupe_sh = 1.0 - 0.42 * (1.0 - _smoothstep_np(sh_r * 0.72, sh_r * 1.25, d_sh))
        canvas = canvas * (1.0 - lb_a) + (lb_s[..., :3] * loupe_sh[..., None]) * lb_a

        # Plane 2 (Z=0.044): Top lens aperture of the physical machined-brass optical loupe!
        t2 = (0.044 - cp[2]) / dz_s
        x2, y2 = cp[0] + t2 * dx, cp[1] + t2 * dy
        rx_l = x2 - loupe_wx
        ry_l = y2 - loupe_wy
        r_l = np.sqrt(rx_l * rx_l + ry_l * ry_l)

        r_lens = 0.122
        r_brass = 0.136
        r_body = 0.156

        # True optical convex barrel glass magnification (1.72x center + subtle spherical barrel curvature near edge!)
        r_norm = np.clip(r_l / r_lens, 0.0, 1.0)
        mag_fac = 1.0 / (1.72 - 0.16 * (r_norm * r_norm))
        u_mag = (loupe_wx + rx_l * mag_fac) / lhw
        v_mag = (loupe_wy + ry_l * mag_fac) / lhh
        mag_s = bilinear_sample_np(lb_arr, u_mag, v_mag)[..., :3]
        # Crisp bright backlit glass + subtle curved optical lens edge specular highlight
        lens_gloss = np.exp(-(((rx_l + 0.045) ** 2 + (ry_l + 0.045) ** 2) / (0.055 ** 2))) * 26.0
        lens_rgb = np.clip(mag_s * 1.06 + lens_gloss[..., None], 0.0, 255.0)

        # Machined brushed-brass bezel + knurled matte-black optical barrel ring
        ang = np.arctan2(ry_l, rx_l)
        brass_sheen = 0.72 + 0.34 * np.cos(ang + 0.85 - 0.4 * eased)
        brass_col = np.stack((196.0 * brass_sheen, 162.0 * brass_sheen, 98.0 * brass_sheen), axis=-1)
        body_sheen = 0.75 + 0.25 * np.cos(ang + 0.85)
        body_col = np.stack((34.0 * body_sheen, 36.0 * body_sheen, 40.0 * body_sheen), axis=-1)

        m_body = 1.0 - _smoothstep_np(r_body - 0.004, r_body + 0.004, r_l)
        m_brass = 1.0 - _smoothstep_np(r_brass - 0.003, r_brass + 0.003, r_l)
        m_lens = 1.0 - _smoothstep_np(r_lens - 0.003, r_lens + 0.003, r_l)

        canvas = canvas * (1.0 - m_body[..., None]) + body_col * m_body[..., None]
        canvas = canvas * (1.0 - m_brass[..., None]) + brass_col * m_brass[..., None]
        canvas = canvas * (1.0 - m_lens[..., None]) + lens_rgb * m_lens[..., None]
        return Image.fromarray(np.clip(canvas, 0.0, 255.0).astype(np.uint8), mode="RGB")

    # ------------------------------------------------------------------
    # NEW #5: sunlit_glass_vitrine (Recessed Matted Print 3.5cm Below Beveled Architectural Glass Top)
    # ------------------------------------------------------------------
    if kind == "sunlit_glass_vitrine":
        cam = make_3d_camera(
            pitch_deg=14.5 - 2.6 * eased,
            yaw_deg=-5.0 + 10.0 * eased,
            cam_dist=2.82,
            f_len=2.66,
            target_xyz=((eased - 0.5) * 0.044, 0.008, 0.028),
        )
        dx, dy, dz = _rays_np(width, height, aspect, cam)
        dz_s = np.minimum(dz, -1e-4)
        cp = cam["cam_pos"]
        dhx, dhy = float(scene["desk_hx"]), float(scene["desk_hy"])
        vhw, vhh = float(scene["vit_hw"]), float(scene["vit_hh"])

        # Plane 0 (Z=0): Oiled walnut studio table + grounded vitrine case shadow
        t0 = -cp[2] / dz_s
        x0, y0 = cp[0] + t0 * dx, cp[1] + t0 * dy
        canvas = bilinear_sample_np(np.asarray(scene["desk_rgb"], dtype=np.float32), np.clip(x0 / dhx, -1.0, 1.0), np.clip(y0 / dhy, -1.0, 1.0))
        sh_dx, sh_dy = 0.016 - 0.010 * eased, 0.018
        sh_v = bilinear_sample_np(np.asarray(scene["desk_shadow_l"], dtype=np.float32), (x0 - sh_dx) / dhx, (y0 - sh_dy) / dhy) / 255.0
        canvas = canvas * (1.0 - 0.76 * sh_v[..., None])

        # Plane 1 (Z=0.012): Recessed museum cotton-matted photograph resting on walnut velvet bed
        t1 = (0.012 - cp[2]) / dz_s
        u1, v1 = (cp[0] + t1 * dx) / vhw, (cp[1] + t1 * dy) / vhh
        bs_s = bilinear_sample_np(np.asarray(scene["base_rgba"], dtype=np.float32), u1, v1)
        bs_a = np.clip(bs_s[..., 3:4] / 255.0, 0.0, 1.0)
        canvas = canvas * (1.0 - bs_a) + bs_s[..., :3] * bs_a

        # Plane 2 (Z=0.054): Crystal-clear beveled architectural glass lid suspended 4.2cm above! (Genuine 3D parallax!)
        t2 = (0.054 - cp[2]) / dz_s
        u2, v2 = (cp[0] + t2 * dx) / vhw, (cp[1] + t2 * dy) / vhh
        gt_s = bilinear_sample_np(np.asarray(scene["glass_top_rgba"], dtype=np.float32), u2, v2)
        gt_a = np.clip(gt_s[..., 3:4] / 255.0, 0.0, 1.0)
        canvas = canvas * (1.0 - gt_a) + gt_s[..., :3] * gt_a

        # Soft architectural window-sky reflection gliding at the TOP glass plane Z=0.054
        in_lid = ((np.abs(u2) <= 0.99) & (np.abs(v2) <= 0.99)).astype(np.float32)
        diag = (u2 - (-0.48 + 0.96 * eased)) + v2 * 0.44
        refl = (np.exp(-((diag / 0.24) ** 2)) * 18.0 + np.exp(-(((diag - 0.36) / 0.09) ** 2)) * 9.0) * in_lid
        canvas = canvas + refl[..., None] * np.array([0.96, 0.98, 1.02], dtype=np.float32)
        return Image.fromarray(np.clip(canvas, 0.0, 255.0).astype(np.uint8), mode="RGB")

    # ------------------------------------------------------------------
    # NEW #6: darkroom_tray_ripples (Glazed Ceramic Tray + Submerged Print + Physically Refractive Liquid Ripples)
    # ------------------------------------------------------------------
    cam = make_3d_camera(
        pitch_deg=14.0 - 2.4 * eased,
        yaw_deg=-4.0 + 8.0 * eased,
        cam_dist=2.84,
        f_len=2.66,
        target_xyz=((eased - 0.5) * 0.036, 0.008, 0.018),
    )
    dx, dy, dz = _rays_np(width, height, aspect, cam)
    dz_s = np.minimum(dz, -1e-4)
    cp = cam["cam_pos"]
    bhx, bhy = float(scene["bench_hx"]), float(scene["bench_hy"])
    thw, thh = float(scene["tray_hw"]), float(scene["tray_hh"])
    wum, wvm = float(scene["water_u_max"]), float(scene["water_v_max"])

    # Plane 0 (Z=0): Dark slate bench + ceramic tray cast shadow
    t0 = -cp[2] / dz_s
    x0, y0 = cp[0] + t0 * dx, cp[1] + t0 * dy
    canvas = bilinear_sample_np(np.asarray(scene["bench_rgb"], dtype=np.float32), np.clip(x0 / bhx, -1.0, 1.0), np.clip(y0 / bhy, -1.0, 1.0))
    sh_dx, sh_dy = 0.014 - 0.008 * eased, 0.018
    sh_v = bilinear_sample_np(np.asarray(scene["bench_shadow_l"], dtype=np.float32), (x0 - sh_dx) / bhx, (y0 - sh_dy) / bhy) / 255.0
    canvas = canvas * (1.0 - 0.74 * sh_v[..., None])

    # Plane 1 (Z=0.022): Glazed ceramic darkroom tray + physically refracted submerged fiber print!
    t1 = (0.022 - cp[2]) / dz_s
    u1, v1 = (cp[0] + t1 * dx) / thw, (cp[1] + t1 * dy) / thh

    # Smooth water basin mask (ripples stay strictly inside the tray water!)
    mw_u = 1.0 - _smoothstep_np(wum - 0.04, wum + 0.01, np.abs(u1))
    mw_v = 1.0 - _smoothstep_np(wvm - 0.04, wvm + 0.01, np.abs(v1))
    w_mask = mw_u * mw_v

    # Dual gentle studio developer wavelets (concentric + slow diagonal swell) -> refractive gradient (gx_w, gy_w)
    r_w = np.sqrt((u1 + 0.22) ** 2 + (v1 + 0.14) ** 2)
    ph1 = r_w * 20.0 - t_norm * 9.5
    ph2 = (u1 * 9.5 + v1 * 12.0) - t_norm * 7.2
    # Wave slopes (dH/du, dH/dv)
    inv_rw = 1.0 / np.maximum(0.06, r_w)
    dh_du = (np.cos(ph1) * 0.55 * (u1 + 0.22) * inv_rw + np.cos(ph2) * 0.45) * w_mask
    dh_dv = (np.cos(ph1) * 0.55 * (v1 + 0.14) * inv_rw + np.cos(ph2) * 0.55) * w_mask

    # Gentle Snell refraction offset (~2px at 1080p) keeping faces & print detail crystal clear while liquid breathes!
    u_ref = u1 + dh_du * 0.0038
    v_ref = v1 + dh_dv * 0.0038

    col_s = bilinear_sample_np(np.asarray(scene["tray_col_rgba"], dtype=np.float32), u_ref, v_ref)
    dev_s = bilinear_sample_np(np.asarray(scene["tray_dev_rgba"], dtype=np.float32), u_ref, v_ref)
    # Smooth archival development bloom (first 42% emerges from warm selenium silver into crisp full natural color!)
    dev_p = float(min(1.0, t_norm / 0.42))
    dev_e = dev_p * dev_p * dev_p * (dev_p * (dev_p * 6.0 - 15.0) + 10.0)
    tr_rgb = dev_s[..., :3] * (1.0 - dev_e) + col_s[..., :3] * dev_e
    tr_a = np.clip(col_s[..., 3:4] / 255.0, 0.0, 1.0)

    # Overhead studio lamp specular glints dancing delicately along liquid ripple crests!
    crest = np.clip(dh_du * -0.58 + dh_dv * -0.62, 0.0, 1.0)
    spec = (crest ** 4.0) * 28.0 * w_mask
    # Subtle soft overhead studio ceiling reflection across the liquid surface
    liq_sheen = np.exp(-(((u1 + 0.18 - 0.36 * eased) / 0.52) ** 2 + ((v1 + 0.22) / 0.55) ** 2)) * 9.0 * w_mask
    tr_lit = np.clip(tr_rgb + (spec + liq_sheen)[..., None] * np.array([1.0, 0.97, 0.92], dtype=np.float32), 0.0, 255.0)
    canvas = canvas * (1.0 - tr_a) + tr_lit * tr_a
    return Image.fromarray(np.clip(canvas, 0.0, 255.0).astype(np.uint8), mode="RGB")


# ==============================================================================
# 5. EXACT CUDA / MPS PYTORCH GPU UPLOAD & RENDERER (ALL 10 MODES)
# ==============================================================================


def upload_physical_3d_textures_gpu(
    scene: dict[str, Any],
    width: int,
    height: int,
    device: Any,
    pil_to_tensor_fn: Callable[..., Any],
) -> dict[str, Any]:
    """Upload all PIL textures for a physical 3D scene to float32 GPU tensors (called once per clip)."""
    t: dict[str, Any] = {}
    aspect = float(scene["aspect"])
    t["p3d_sx"] = ((torch.arange(width, device=device, dtype=torch.float32) + 0.5) / float(width) - 0.5).view(1, 1, width) * aspect
    t["p3d_sy"] = ((torch.arange(height, device=device, dtype=torch.float32) + 0.5) / float(height) - 0.5).view(1, height, 1)
    for k, v in scene.items():
        if isinstance(v, Image.Image):
            t[f"p3d_{k}"] = pil_to_tensor_fn(v, device, torch.float32, v.mode)
    if scene["kind"] == "analog_projector_slide":
        m = scene["motes"]
        t["p3d_mx0"] = torch.from_numpy(m["mx0"]).to(device=device, dtype=torch.float32)
        t["p3d_my0"] = torch.from_numpy(m["my0"]).to(device=device, dtype=torch.float32)
        t["p3d_mrad"] = torch.from_numpy(m["m_rad"]).to(device=device, dtype=torch.float32)
        t["p3d_mph"] = torch.from_numpy(m["m_ph"]).to(device=device, dtype=torch.float32)
    return t


def _gs(src_t: Any, gx: Any, gy: Any) -> Any:
    grid = torch.stack((gx, gy), dim=-1)
    return F.grid_sample(src_t, grid, mode="bilinear", padding_mode="zeros", align_corners=False)


def render_physical_3d_scene_gpu(
    scene: dict[str, Any],
    tex: dict[str, Any],
    width: int,
    height: int,
    t_norms: list[float],
    eased_list: list[float],
    device: Any,
    work_dtype: Any,
) -> Any:
    """Exact PyTorch CUDA/MPS batched GPU renderer mirroring `render_physical_3d_scene_cpu` frame-for-frame."""
    kind = str(scene["kind"])
    aspect = float(scene["aspect"])
    batch_n = len(t_norms)
    sx_g = tex["p3d_sx"]
    sy_g = tex["p3d_sy"]
    out = torch.empty((batch_n, 3, height, width), device=device, dtype=work_dtype)

    for b, (t_norm, eased) in enumerate(zip(t_norms, eased_list)):
        if kind == "passepartout_shadowbox":
            cam = make_3d_camera(4.2 - 1.6 * eased, -4.8 + 9.6 * eased, 2.76, 2.65, ((eased - 0.5) * 0.036, 0.0, 0.022))
            dx, dy, dz = _rays_torch(sx_g, sy_g, cam)
            dz_s = dz.clamp(max=-1e-4)
            cx, cy, cz = float(cam["cam_pos"][0]), float(cam["cam_pos"][1]), float(cam["cam_pos"][2])
            whx, why = float(scene["wall_hx"]), float(scene["wall_hy"])
            fhw, fhh = float(scene["frame_hw"]), float(scene["frame_hh"])

            t0 = -cz / dz_s
            x0, y0 = cx + t0 * dx, cy + t0 * dy
            wall = _gs(tex["p3d_wall_rgb"], (x0 / whx).clamp(-1.0, 1.0), (y0 / why).clamp(-1.0, 1.0))
            sh_dx, sh_dy = 0.014 - 0.010 * eased, 0.016
            sh_v = _gs(tex["p3d_wall_shadow_l"], (x0 - sh_dx) / whx, (y0 - sh_dy) / why) / 255.0
            canvas = wall * (1.0 - 0.66 * sh_v)

            t1 = (0.012 - cz) / dz_s
            u1, v1 = (cx + t1 * dx) / fhw, (cy + t1 * dy) / fhh
            rec = _gs(tex["p3d_recess_rgb"], u1, v1)
            in_f1 = ((u1.abs() <= 1.0) & (v1.abs() <= 1.0)).to(dtype=torch.float32).unsqueeze(1)
            wu0, wv0, wu1, wv1 = scene["win_uv"]
            d_top = ((v1 - wv0) / 0.052).clamp(0.0, 1.0)
            d_left = ((u1 - wu0) / 0.044).clamp(0.0, 1.0)
            in_win = (u1 >= wu0) & (u1 <= wu1) & (v1 >= wv0) & (v1 <= wv1)
            mat_sh = torch.where(in_win, 0.80 + 0.20 * torch.minimum(d_top, d_left), torch.ones_like(d_top)).unsqueeze(1)
            rec = rec * mat_sh
            canvas = canvas * (1.0 - in_f1) + rec * in_f1

            t2 = (0.040 - cz) / dz_s
            u2, v2 = (cx + t2 * dx) / fhw, (cy + t2 * dy) / fhh
            mf = _gs(tex["p3d_mat_frame_rgba"], u2, v2)
            mf_a = (mf[:, 3:4] / 255.0).clamp(0.0, 1.0)
            lit2 = (0.98 + 0.045 * (-u2 * (0.65 - 0.30 * eased) - v2 * 0.35)).unsqueeze(1)
            canvas = canvas * (1.0 - mf_a) + (mf[:, :3] * lit2).clamp(0.0, 255.0) * mf_a

            t3 = (0.048 - cz) / dz_s
            u3, v3 = (cx + t3 * dx) / fhw, (cy + t3 * dy) / fhh
            in_g = ((u3.abs() <= 0.94) & (v3.abs() <= 0.94)).to(dtype=torch.float32)
            diag = (u3 - (-0.42 + 0.88 * eased)) + v3 * 0.42
            glint = (torch.exp(-((diag / 0.22) ** 2)) * 13.0 + torch.exp(-(((diag - 0.34) / 0.09) ** 2)) * 6.5) * in_g
            tint = torch.tensor([1.0, 0.98, 0.94], device=device, dtype=torch.float32).view(1, 3, 1, 1)
            comp = (canvas + glint.unsqueeze(1) * tint).clamp(0.0, 255.0)

        elif kind == "vintage_postcard_deck":
            cam = make_3d_camera(14.5 - 2.6 * eased, -4.4 + 8.8 * eased, 2.84, 2.66, ((eased - 0.5) * 0.042, 0.008, 0.016))
            dx, dy, dz = _rays_torch(sx_g, sy_g, cam)
            dz_s = dz.clamp(max=-1e-4)
            cx, cy, cz = float(cam["cam_pos"][0]), float(cam["cam_pos"][1]), float(cam["cam_pos"][2])
            dhx, dhy = float(scene["desk_hx"]), float(scene["desk_hy"])
            slide = float(min(1.0, t_norm / 0.58))
            slide_e = slide * slide * slide * (slide * (slide * 6.0 - 15.0) + 10.0)
            if scene["has_two_photos"]:
                c1_cx, c1_cy = -0.24 - 0.04 * slide_e, -0.015
                c2_cx, c2_cy = 0.22 + 0.045 * slide_e, 0.025
            else:
                c1_cx, c1_cy = -0.22 - 0.035 * slide_e, -0.035
                c2_cx, c2_cy = 0.16 + 0.035 * slide_e, 0.030
            c1_hw, c1_hh = float(scene["c1_hw"]), float(scene["c1_hh"])
            c2_hw, c2_hh = float(scene["c2_hw"]), float(scene["c2_hh"])
            c1_t, c2_t = tex["p3d_card1_rgba"], tex["p3d_card2_rgba"]
            sh1_t, sh2_t = tex["p3d_card1_shadow_l"], tex["p3d_card2_shadow_l"]

            t0 = -cz / dz_s
            x0, y0 = cx + t0 * dx, cy + t0 * dy
            canvas = _gs(tex["p3d_desk_rgb"], (x0 / dhx).clamp(-1.0, 1.0), (y0 / dhy).clamp(-1.0, 1.0))
            sh_dx, sh_dy = 0.015 - 0.007 * eased, 0.018
            sh1_a = _gs(sh1_t, (x0 - c1_cx - sh_dx) / c1_hw, (y0 - c1_cy - sh_dy) / c1_hh) / 255.0
            sh2_a = _gs(sh2_t, (x0 - c2_cx - sh_dx * 1.30) / c2_hw, (y0 - c2_cy - sh_dy * 1.30) / c2_hh) / 255.0
            canvas = canvas * (1.0 - 0.62 * torch.maximum(sh1_a, sh2_a))

            t1 = (0.012 - cz) / dz_s
            x1, y1 = cx + t1 * dx, cy + t1 * dy
            c1_s = _gs(c1_t, (x1 - c1_cx) / c1_hw, (y1 - c1_cy) / c1_hh)
            c1_a = (c1_s[:, 3:4] / 255.0).clamp(0.0, 1.0)
            sh_ov = _gs(sh2_t, (x1 - c2_cx - sh_dx * 0.72) / c2_hw, (y1 - c2_cy - sh_dy * 0.72) / c2_hh) / 255.0
            win1 = (1.0 + 0.045 * (-x1 * 0.65 - y1 * 0.35 + (eased - 0.5) * 0.16)).unsqueeze(1)
            canvas = canvas * (1.0 - c1_a) + (c1_s[:, :3] * win1 * (1.0 - 0.36 * sh_ov)).clamp(0.0, 255.0) * c1_a

            t2 = (0.026 - cz) / dz_s
            x2, y2 = cx + t2 * dx, cy + t2 * dy
            c2_s = _gs(c2_t, (x2 - c2_cx) / c2_hw, (y2 - c2_cy) / c2_hh)
            c2_a = (c2_s[:, 3:4] / 255.0).clamp(0.0, 1.0)
            win2 = (1.01 + 0.050 * (-x2 * 0.65 - y2 * 0.35 + (eased - 0.5) * 0.16)).unsqueeze(1)
            comp = (canvas * (1.0 - c2_a) + (c2_s[:, :3] * win2).clamp(0.0, 255.0) * c2_a).clamp(0.0, 255.0)

        elif kind == "museum_acrylic_float":
            cam = make_3d_camera(3.5 - 1.5 * eased, -5.2 + 10.4 * eased, 2.76, 2.64, ((eased - 0.5) * 0.035, 0.0, 0.022))
            dx, dy, dz = _rays_torch(sx_g, sy_g, cam)
            dz_s = dz.clamp(max=-1e-4)
            cx, cy, cz = float(cam["cam_pos"][0]), float(cam["cam_pos"][1]), float(cam["cam_pos"][2])
            whx, why = float(scene["wall_hx"]), float(scene["wall_hy"])
            ahw, ahh = float(scene["acr_hw"]), float(scene["acr_hh"])

            t0 = -cz / dz_s
            x0, y0 = cx + t0 * dx, cy + t0 * dy
            canvas = _gs(tex["p3d_wall_rgb"], (x0 / whx).clamp(-1.0, 1.0), (y0 / why).clamp(-1.0, 1.0))
            sh_dx, sh_dy = 0.030 - 0.024 * eased, 0.024
            sh_v = _gs(tex["p3d_wall_shadow_l"], (x0 - sh_dx) / whx, (y0 - sh_dy) / why) / 255.0
            canvas = canvas * (1.0 - 0.64 * sh_v)

            t1 = (0.024 - cz) / dz_s
            u1, v1 = (cx + t1 * dx) / ahw, (cy + t1 * dy) / ahh
            in_sl = ((u1.abs() <= 1.006) & (v1.abs() <= 1.006)).to(dtype=torch.float32).unsqueeze(1)
            slab_col = torch.tensor([218.0, 224.0, 232.0], device=device, dtype=torch.float32).view(1, 3, 1, 1)
            canvas = canvas * (1.0 - in_sl * 0.65) + slab_col * (in_sl * 0.65)

            t2 = (0.038 - cz) / dz_s
            u2, v2 = (cx + t2 * dx) / ahw, (cy + t2 * dy) / ahh
            acr_s = _gs(tex["p3d_acrylic_rgba"], u2, v2)
            acr_a = (acr_s[:, 3:4] / 255.0).clamp(0.0, 1.0)
            diag = (u2 - (-0.55 + 1.15 * eased)) + v2 * 0.36
            sheen = (torch.exp(-((diag / 0.16) ** 2)) * 22.0 + torch.exp(-(((diag - 0.28) / 0.07) ** 2)) * 9.0).unsqueeze(1)
            tint = torch.tensor([1.0, 0.99, 0.96], device=device, dtype=torch.float32).view(1, 3, 1, 1)
            lit = (acr_s[:, :3] + sheen * tint).clamp(0.0, 255.0)
            comp = (canvas * (1.0 - acr_a) + lit * acr_a).clamp(0.0, 255.0)

        elif kind == "polaroid_scrapbook":
            cam = make_3d_camera(15.0 - 2.5 * eased, -4.2 + 8.4 * eased, 2.84, 2.66, ((eased - 0.5) * 0.040, 0.008, 0.015))
            dx, dy, dz = _rays_torch(sx_g, sy_g, cam)
            dz_s = dz.clamp(max=-1e-4)
            cx, cy, cz = float(cam["cam_pos"][0]), float(cam["cam_pos"][1]), float(cam["cam_pos"][2])
            dhx, dhy = float(scene["desk_hx"]), float(scene["desk_hy"])
            c1_t, c2_t = tex["p3d_card1_rgba"], tex["p3d_card2_rgba"]
            sh1_t, sh2_t = tex["p3d_card1_shadow_l"], tex["p3d_card2_shadow_l"]
            c1_hw, c1_hh = float(scene["c1_hw"]), float(scene["c1_hh"])
            c2_hw, c2_hh = float(scene["c2_hw"]), float(scene["c2_hh"])
            if scene["has_two"]:
                bot_t, bot_sh, bot_cx, bot_cy, bot_hw, bot_hh = c1_t, sh1_t, -0.22, -0.015, c1_hw, c1_hh
                top_t, top_sh, top_cx, top_cy, top_hw, top_hh = c2_t, sh2_t, 0.21, 0.020, c2_hw, c2_hh
            else:
                bot_t, bot_sh, bot_cx, bot_cy, bot_hw, bot_hh = c2_t, sh2_t, 0.14, 0.035, c2_hw, c2_hh
                top_t, top_sh, top_cx, top_cy, top_hw, top_hh = c1_t, sh1_t, -0.04, -0.010, c1_hw, c1_hh

            t0 = -cz / dz_s
            x0, y0 = cx + t0 * dx, cy + t0 * dy
            canvas = _gs(tex["p3d_desk_rgb"], (x0 / dhx).clamp(-1.0, 1.0), (y0 / dhy).clamp(-1.0, 1.0))
            sh_dx, sh_dy = 0.015 - 0.007 * eased, 0.018
            sh_b = _gs(bot_sh, (x0 - bot_cx - sh_dx) / bot_hw, (y0 - bot_cy - sh_dy) / bot_hh) / 255.0
            sh_t = _gs(top_sh, (x0 - top_cx - sh_dx * 1.30) / top_hw, (y0 - top_cy - sh_dy * 1.30) / top_hh) / 255.0
            canvas = canvas * (1.0 - 0.50 * torch.maximum(sh_b, sh_t))

            t1 = (0.012 - cz) / dz_s
            x1, y1 = cx + t1 * dx, cy + t1 * dy
            b_s = _gs(bot_t, (x1 - bot_cx) / bot_hw, (y1 - bot_cy) / bot_hh)
            b_a = (b_s[:, 3:4] / 255.0).clamp(0.0, 1.0)
            sh_ov = _gs(top_sh, (x1 - top_cx - sh_dx * 0.75) / top_hw, (y1 - top_cy - sh_dy * 0.75) / top_hh) / 255.0
            canvas = canvas * (1.0 - b_a) + (b_s[:, :3] * (1.0 - 0.32 * sh_ov)).clamp(0.0, 255.0) * b_a

            t2 = (0.025 - cz) / dz_s
            u2, v2 = (cx + t2 * dx - top_cx) / top_hw, (cy + t2 * dy - top_cy) / top_hh
            curl_z = 0.025 + 0.008 * ((u2 * u2 + v2 * v2) * 0.55).clamp(0.0, 1.0)
            t2c = (curl_z - cz) / dz_s
            u2c, v2c = (cx + t2c * dx - top_cx) / top_hw, (cy + t2c * dy - top_cy) / top_hh
            t_s = _gs(top_t, u2c, v2c)
            t_a = (t_s[:, 3:4] / 255.0).clamp(0.0, 1.0)
            diag = (u2c - (-0.50 + 1.05 * eased)) + v2c * 0.45
            gloss = (torch.exp(-((diag / 0.24) ** 2)) * 16.0).unsqueeze(1)
            lit = (t_s[:, :3] * (1.0 + 0.035 * (-u2c * 0.5 - v2c * 0.3)).unsqueeze(1) + gloss).clamp(0.0, 255.0)
            comp = (canvas * (1.0 - t_a) + lit * t_a).clamp(0.0, 255.0)

        elif kind == "museum_easel_studio":
            cam = make_3d_camera(3.0 - 1.2 * eased, -5.0 + 10.0 * eased, 2.76, 2.66, ((eased - 0.5) * 0.036, 0.0, 0.035))
            dx, dy, dz = _rays_torch(sx_g, sy_g, cam)
            dz_s = dz.clamp(max=-1e-4)
            cx, cy, cz = float(cam["cam_pos"][0]), float(cam["cam_pos"][1]), float(cam["cam_pos"][2])
            whx, why = float(scene["wall_hx"]), float(scene["wall_hy"])
            fhw, fhh = float(scene["frame_hw"]), float(scene["frame_hh"])

            t0 = -cz / dz_s
            x0, y0 = cx + t0 * dx, cy + t0 * dy
            wall = _gs(tex["p3d_wall_rgb"], (x0 / whx).clamp(-1.0, 1.0), (y0 / why).clamp(-1.0, 1.0))
            sh_v = _gs(tex["p3d_wall_shadow_l"], (x0 - 0.024) / whx, (y0 - 0.008) / why) / 255.0
            canvas = wall * (1.0 - 0.56 * sh_v)
            gobo_w = _gs(
                tex["p3d_foliage_gobo_l"],
                ((x0 / whx) - 0.08 * eased + 0.04).clamp(-1.0, 1.0),
                ((y0 / why) - 0.025 * math.sin(math.pi * eased)).clamp(-1.0, 1.0),
            ) / 255.0
            canvas = canvas * (1.0 - 0.24 * gobo_w)

            tilt_r = math.radians(10.0)
            n_y, n_z = -math.sin(tilt_r), math.cos(tilt_r)
            p0_y, p0_z = 0.008, 0.042
            denom = (dy * n_y + dz * n_z).clamp(max=-1e-4)
            t_f = ((p0_y - cy) * n_y + (p0_z - cz) * n_z) / denom
            xf, yf = cx + t_f * dx, cy + t_f * dy
            uf, vf = xf / fhw, ((yf - p0_y) / max(1e-4, math.cos(tilt_r))) / fhh
            fr_s = _gs(tex["p3d_frame_rgba"], uf, vf)
            fr_a = (fr_s[:, 3:4] / 255.0).clamp(0.0, 1.0)
            diag = (uf - (-0.45 + 0.92 * eased)) + vf * 0.40
            glint = (torch.exp(-((diag / 0.22) ** 2)) * 14.0).unsqueeze(1)
            gobo_g = _gs(tex["p3d_foliage_gobo_l"], (uf * 0.65 - 0.08 * eased).clamp(-1.0, 1.0), (vf * 0.65).clamp(-1.0, 1.0)) / 255.0
            tint = torch.tensor([1.0, 0.97, 0.91], device=device, dtype=torch.float32).view(1, 3, 1, 1)
            fr_lit = (fr_s[:, :3] * (1.0 - 0.07 * gobo_g) + glint * tint).clamp(0.0, 255.0)
            comp = (canvas * (1.0 - fr_a) + fr_lit * fr_a).clamp(0.0, 255.0)

        elif kind == "analog_projector_slide":
            cam = make_3d_camera(1.5 - 0.8 * eased, -2.4 + 4.8 * eased, 2.72, 2.68, ((eased - 0.5) * 0.020, 0.0, 0.0))
            dx, dy, dz = _rays_torch(sx_g, sy_g, cam)
            dz_s = dz.clamp(max=-1e-4)
            cx, cy, cz = float(cam["cam_pos"][0]), float(cam["cam_pos"][1]), float(cam["cam_pos"][2])
            t0 = -cz / dz_s
            wx, wy = cx + t0 * dx, cy + t0 * dy
            gx, gy = wx / (0.50 * aspect), wy / 0.50
            wgx, wgy = (wx / (0.64 * aspect)).clamp(-1.0, 1.0), (wy / 0.64).clamp(-1.0, 1.0)

            wall = _gs(tex["p3d_wall_rgb"], wgx, wgy)
            relief = (_gs(tex["p3d_relief_l"], wgx, wgy) - 128.0) / 128.0
            foc_t = float(min(1.0, t_norm / 0.18))
            foc_e = foc_t * foc_t * foc_t * (foc_t * (foc_t * 6.0 - 15.0) + 10.0)
            p_sh = _gs(tex["p3d_proj_sharp_rgb"], gx, gy)
            p_df = _gs(tex["p3d_proj_defoc_rgb"], gx, gy)
            gate = _gs(tex["p3d_gate_l"], gx, gy) / 255.0
            proj = p_df * (1.0 - foc_e) + p_sh * foc_e
            r2 = (gx * gx * 0.52 + gy * gy * 0.65).unsqueeze(1)
            lamp = (1.0 - 0.16 * r2) * (1.0 + 0.012 * math.sin(t_norm * 19.0))
            w_tint = torch.tensor([1.02, 0.995, 0.955], device=device, dtype=torch.float32).view(1, 3, 1, 1)
            proj_lit = proj * lamp * w_tint * (1.0 + 0.055 * relief)
            h_tint = torch.tensor([1.0, 0.94, 0.84], device=device, dtype=torch.float32).view(1, 3, 1, 1)
            halo = torch.exp(-((r2 / 0.85) ** 2)) * 14.0 * h_tint
            res = wall * (1.0 - 0.25 * gate) + halo + proj_lit * gate

            qw, qh = max(48, width // 4), max(27, height // 4)
            ny_q = torch.linspace(0.0, 1.0, qh, device=device, dtype=torch.float32).view(1, 1, qh, 1)
            nx_q = torch.linspace(0.0, 1.0, qw, device=device, dtype=torch.float32).view(1, 1, 1, qw)
            mx0 = tex["p3d_mx0"].view(1, -1, 1, 1)
            my0 = tex["p3d_my0"].view(1, -1, 1, 1)
            mrad = tex["p3d_mrad"].view(1, -1, 1, 1)
            mph = tex["p3d_mph"].view(1, -1, 1, 1)
            cx_m = mx0 + 0.018 * torch.sin(mph + eased * 3.8)
            cy_m = torch.remainder(my0 - 0.055 * eased, 1.0)
            twk = 0.60 + 0.40 * torch.sin(mph + eased * 6.5)
            d2 = (((nx_q - cx_m) * aspect) ** 2) + ((ny_q - cy_m) ** 2)
            m_q = ((torch.exp(-d2 / (mrad * mrad)) * twk).sum(dim=1, keepdim=True) * 90.0).clamp(0.0, 255.0) / 255.0
            m_f = F.interpolate(m_q, size=(height, width), mode="bilinear", align_corners=False)
            d_tint = torch.tensor([1.0, 0.95, 0.85], device=device, dtype=torch.float32).view(1, 3, 1, 1)
            comp = (res + m_f * gate * 32.0 * d_tint).clamp(0.0, 255.0)

        elif kind == "linen_portfolio_box":
            cam = make_3d_camera(14.0 - 2.6 * eased, -4.6 + 9.2 * eased, 2.84, 2.68, ((eased - 0.5) * 0.040, 0.008, 0.022))
            dx, dy, dz = _rays_torch(sx_g, sy_g, cam)
            dz_s = dz.clamp(max=-1e-4)
            cx, cy, cz = float(cam["cam_pos"][0]), float(cam["cam_pos"][1]), float(cam["cam_pos"][2])
            dhx, dhy = float(scene["desk_hx"]), float(scene["desk_hy"])
            bhw, bhh = float(scene["box_hw"]), float(scene["box_hh"])
            chw, chh = float(scene["card_hw"]), float(scene["card_hh"])

            t0 = -cz / dz_s
            x0, y0 = cx + t0 * dx, cy + t0 * dy
            canvas = _gs(tex["p3d_desk_rgb"], (x0 / dhx).clamp(-1.0, 1.0), (y0 / dhy).clamp(-1.0, 1.0))
            sh_dx, sh_dy = 0.015 - 0.010 * eased, 0.018
            sh_v = _gs(tex["p3d_desk_shadow_l"], (x0 - sh_dx) / dhx, (y0 - sh_dy) / dhy) / 255.0
            canvas = canvas * (1.0 - 0.78 * sh_v)

            t1 = (0.020 - cz) / dz_s
            u1, v1 = (cx + t1 * dx) / bhw, (cy + t1 * dy) / bhh
            bx_s = _gs(tex["p3d_box_rgba"], u1, v1)
            bx_a = (bx_s[:, 3:4] / 255.0).clamp(0.0, 1.0)
            win1 = (1.0 + 0.055 * (-u1 * (0.65 - 0.30 * eased) - v1 * 0.35)).unsqueeze(1)
            canvas = canvas * (1.0 - bx_a) + (bx_s[:, :3] * win1).clamp(0.0, 255.0) * bx_a

            t2 = (0.036 - cz) / dz_s
            u2, v2 = (cx + t2 * dx) / chw, (cy + t2 * dy) / chh
            pr_s = _gs(tex["p3d_print_rgba"], u2, v2)
            pr_a = (pr_s[:, 3:4] / 255.0).clamp(0.0, 1.0)
            win2 = (1.01 + 0.055 * (-u2 * (0.65 - 0.30 * eased) - v2 * 0.35)).unsqueeze(1)
            beam = (torch.exp(-((((u2 - (-0.35 + 0.75 * eased)) + v2 * 0.32) / 0.45) ** 2)) * 9.5).unsqueeze(1)
            tint = torch.tensor([1.0, 0.96, 0.90], device=device, dtype=torch.float32).view(1, 3, 1, 1)
            pr_lit = (pr_s[:, :3] * win2 + beam * tint).clamp(0.0, 255.0)
            comp = (canvas * (1.0 - pr_a) + pr_lit * pr_a).clamp(0.0, 255.0)

        elif kind == "film_contact_loupe_3d":
            cam = make_3d_camera(15.0 - 2.2 * eased, -3.6 + 7.2 * eased, 2.82, 2.66, ((eased - 0.5) * 0.032, 0.006, 0.018))
            dx, dy, dz = _rays_torch(sx_g, sy_g, cam)
            dz_s = dz.clamp(max=-1e-4)
            cx, cy, cz = float(cam["cam_pos"][0]), float(cam["cam_pos"][1]), float(cam["cam_pos"][2])
            bhx, bhy = float(scene["bench_hx"]), float(scene["bench_hy"])
            lhw, lhh = float(scene["lb_hw"]), float(scene["lb_hh"])
            lb_t = tex["p3d_lightbox_rgba"]

            t0 = -cz / dz_s
            x0, y0 = cx + t0 * dx, cy + t0 * dy
            bench = _gs(tex["p3d_bench_rgb"], (x0 / bhx).clamp(-1.0, 1.0), (y0 / bhy).clamp(-1.0, 1.0))
            glow_v = _gs(tex["p3d_bench_glow_l"], (x0 / bhx).clamp(-1.0, 1.0), (y0 / bhy).clamp(-1.0, 1.0)) / 255.0
            g_col = torch.tensor([110.0, 106.0, 98.0], device=device, dtype=torch.float32).view(1, 3, 1, 1)
            canvas = bench + glow_v * g_col

            t1 = (0.018 - cz) / dz_s
            x1, y1 = cx + t1 * dx, cy + t1 * dy
            lb_s = _gs(lb_t, x1 / lhw, y1 / lhh)
            lb_a = (lb_s[:, 3:4] / 255.0).clamp(0.0, 1.0)
            su, sv = scene["loupe_start_uv"]
            eu, ev = scene["loupe_end_uv"]
            lu = su + (eu - su) * eased
            lv = sv + (ev - sv) * eased - 0.025 * math.sin(math.pi * eased)
            loupe_wx, loupe_wy = lu * lhw, lv * lhh

            sh_r = 0.145
            d_sh = torch.sqrt((x1 - (loupe_wx + 0.024)) ** 2 + (y1 - (loupe_wy + 0.026)) ** 2)
            loupe_sh = (1.0 - 0.42 * (1.0 - _smoothstep_torch(sh_r * 0.72, sh_r * 1.25, d_sh))).unsqueeze(1)
            canvas = canvas * (1.0 - lb_a) + (lb_s[:, :3] * loupe_sh) * lb_a

            t2 = (0.044 - cz) / dz_s
            rx_l = cx + t2 * dx - loupe_wx
            ry_l = cy + t2 * dy - loupe_wy
            r_l = torch.sqrt(rx_l * rx_l + ry_l * ry_l)
            r_lens, r_brass, r_body = 0.122, 0.136, 0.156
            r_norm = (r_l / r_lens).clamp(0.0, 1.0)
            mag_fac = 1.0 / (1.72 - 0.16 * (r_norm * r_norm))
            mag_s = _gs(lb_t[:, :3], (loupe_wx + rx_l * mag_fac) / lhw, (loupe_wy + ry_l * mag_fac) / lhh)
            lens_gloss = (torch.exp(-(((rx_l + 0.045) ** 2 + (ry_l + 0.045) ** 2) / (0.055 ** 2))) * 26.0).unsqueeze(1)
            lens_rgb = (mag_s * 1.06 + lens_gloss).clamp(0.0, 255.0)

            ang = torch.atan2(ry_l, rx_l)
            b_sh = (0.72 + 0.34 * torch.cos(ang + 0.85 - 0.4 * eased)).unsqueeze(1)
            brass_col = b_sh * torch.tensor([196.0, 162.0, 98.0], device=device, dtype=torch.float32).view(1, 3, 1, 1)
            bd_sh = (0.75 + 0.25 * torch.cos(ang + 0.85)).unsqueeze(1)
            body_col = bd_sh * torch.tensor([34.0, 36.0, 40.0], device=device, dtype=torch.float32).view(1, 3, 1, 1)

            m_body = (1.0 - _smoothstep_torch(r_body - 0.004, r_body + 0.004, r_l)).unsqueeze(1)
            m_brass = (1.0 - _smoothstep_torch(r_brass - 0.003, r_brass + 0.003, r_l)).unsqueeze(1)
            m_lens = (1.0 - _smoothstep_torch(r_lens - 0.003, r_lens + 0.003, r_l)).unsqueeze(1)
            canvas = canvas * (1.0 - m_body) + body_col * m_body
            canvas = canvas * (1.0 - m_brass) + brass_col * m_brass
            comp = (canvas * (1.0 - m_lens) + lens_rgb * m_lens).clamp(0.0, 255.0)

        elif kind == "sunlit_glass_vitrine":
            cam = make_3d_camera(14.5 - 2.6 * eased, -5.0 + 10.0 * eased, 2.82, 2.66, ((eased - 0.5) * 0.044, 0.008, 0.028))
            dx, dy, dz = _rays_torch(sx_g, sy_g, cam)
            dz_s = dz.clamp(max=-1e-4)
            cx, cy, cz = float(cam["cam_pos"][0]), float(cam["cam_pos"][1]), float(cam["cam_pos"][2])
            dhx, dhy = float(scene["desk_hx"]), float(scene["desk_hy"])
            vhw, vhh = float(scene["vit_hw"]), float(scene["vit_hh"])

            t0 = -cz / dz_s
            x0, y0 = cx + t0 * dx, cy + t0 * dy
            canvas = _gs(tex["p3d_desk_rgb"], (x0 / dhx).clamp(-1.0, 1.0), (y0 / dhy).clamp(-1.0, 1.0))
            sh_dx, sh_dy = 0.016 - 0.010 * eased, 0.018
            sh_v = _gs(tex["p3d_desk_shadow_l"], (x0 - sh_dx) / dhx, (y0 - sh_dy) / dhy) / 255.0
            canvas = canvas * (1.0 - 0.76 * sh_v)

            t1 = (0.012 - cz) / dz_s
            bs_s = _gs(tex["p3d_base_rgba"], (cx + t1 * dx) / vhw, (cy + t1 * dy) / vhh)
            bs_a = (bs_s[:, 3:4] / 255.0).clamp(0.0, 1.0)
            canvas = canvas * (1.0 - bs_a) + bs_s[:, :3] * bs_a

            t2 = (0.054 - cz) / dz_s
            u2, v2 = (cx + t2 * dx) / vhw, (cy + t2 * dy) / vhh
            gt_s = _gs(tex["p3d_glass_top_rgba"], u2, v2)
            gt_a = (gt_s[:, 3:4] / 255.0).clamp(0.0, 1.0)
            canvas = canvas * (1.0 - gt_a) + gt_s[:, :3] * gt_a
            in_lid = ((u2.abs() <= 0.99) & (v2.abs() <= 0.99)).to(dtype=torch.float32)
            diag = (u2 - (-0.48 + 0.96 * eased)) + v2 * 0.44
            refl = ((torch.exp(-((diag / 0.24) ** 2)) * 18.0 + torch.exp(-(((diag - 0.36) / 0.09) ** 2)) * 9.0) * in_lid).unsqueeze(1)
            tint = torch.tensor([0.96, 0.98, 1.02], device=device, dtype=torch.float32).view(1, 3, 1, 1)
            comp = (canvas + refl * tint).clamp(0.0, 255.0)

        else:  # darkroom_tray_ripples
            cam = make_3d_camera(14.0 - 2.4 * eased, -4.0 + 8.0 * eased, 2.84, 2.66, ((eased - 0.5) * 0.036, 0.008, 0.018))
            dx, dy, dz = _rays_torch(sx_g, sy_g, cam)
            dz_s = dz.clamp(max=-1e-4)
            cx, cy, cz = float(cam["cam_pos"][0]), float(cam["cam_pos"][1]), float(cam["cam_pos"][2])
            bhx, bhy = float(scene["bench_hx"]), float(scene["bench_hy"])
            thw, thh = float(scene["tray_hw"]), float(scene["tray_hh"])
            wum, wvm = float(scene["water_u_max"]), float(scene["water_v_max"])

            t0 = -cz / dz_s
            x0, y0 = cx + t0 * dx, cy + t0 * dy
            canvas = _gs(tex["p3d_bench_rgb"], (x0 / bhx).clamp(-1.0, 1.0), (y0 / bhy).clamp(-1.0, 1.0))
            sh_dx, sh_dy = 0.014 - 0.008 * eased, 0.018
            sh_v = _gs(tex["p3d_bench_shadow_l"], (x0 - sh_dx) / bhx, (y0 - sh_dy) / bhy) / 255.0
            canvas = canvas * (1.0 - 0.74 * sh_v)

            t1 = (0.022 - cz) / dz_s
            u1, v1 = (cx + t1 * dx) / thw, (cy + t1 * dy) / thh
            mw_u = 1.0 - _smoothstep_torch(wum - 0.04, wum + 0.01, u1.abs())
            mw_v = 1.0 - _smoothstep_torch(wvm - 0.04, wvm + 0.01, v1.abs())
            w_mask = mw_u * mw_v

            r_w = torch.sqrt((u1 + 0.22) ** 2 + (v1 + 0.14) ** 2)
            ph1 = r_w * 20.0 - t_norm * 9.5
            ph2 = (u1 * 9.5 + v1 * 12.0) - t_norm * 7.2
            inv_rw = 1.0 / r_w.clamp(min=0.06)
            dh_du = (torch.cos(ph1) * 0.55 * (u1 + 0.22) * inv_rw + torch.cos(ph2) * 0.45) * w_mask
            dh_dv = (torch.cos(ph1) * 0.55 * (v1 + 0.14) * inv_rw + torch.cos(ph2) * 0.55) * w_mask
            u_ref, v_ref = u1 + dh_du * 0.0038, v1 + dh_dv * 0.0038

            col_s = _gs(tex["p3d_tray_col_rgba"], u_ref, v_ref)
            dev_s = _gs(tex["p3d_tray_dev_rgba"], u_ref, v_ref)
            dev_p = float(min(1.0, t_norm / 0.42))
            dev_e = dev_p * dev_p * dev_p * (dev_p * (dev_p * 6.0 - 15.0) + 10.0)
            tr_rgb = dev_s[:, :3] * (1.0 - dev_e) + col_s[:, :3] * dev_e
            tr_a = (col_s[:, 3:4] / 255.0).clamp(0.0, 1.0)

            crest = (dh_du * -0.58 + dh_dv * -0.62).clamp(0.0, 1.0)
            spec = torch.pow(crest, 4.0) * 28.0 * w_mask
            liq = torch.exp(-(((u1 + 0.18 - 0.36 * eased) / 0.52) ** 2 + ((v1 + 0.22) / 0.55) ** 2)) * 9.0 * w_mask
            tint = torch.tensor([1.0, 0.97, 0.92], device=device, dtype=torch.float32).view(1, 3, 1, 1)
            tr_lit = (tr_rgb + (spec + liq).unsqueeze(1) * tint).clamp(0.0, 255.0)
            comp = (canvas * (1.0 - tr_a) + tr_lit * tr_a).clamp(0.0, 255.0)

        out[b : b + 1] = comp.to(dtype=work_dtype)
    return out
