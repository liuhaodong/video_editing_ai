"""Timeless 3D slideshow & optical kinetic photo scenes (exact CPU NumPy & CUDA/MPS PyTorch parity).

Implements 9 curated exhibition/cinema photo presentation modes inspired by DSLR freeze-frame HUDs
and 3D motion-design galleries, elevated to physical studio optics and zero-artifact parity:

  1. snapshot_freeze_hud       — Camera flash into blurred B&W backdrop + CCW-tilted color card & live viewfinder HUD
  2. coverflow_stage_3d        — iTunes-style 3D Cover Flow card stage over glossy dark obsidian reflective floor
  3. carousel_ring_3d          — 3D circular orbital gallery ring with rear depth dimming, optical DOF & floor reflection
  4. helix_spiral_3d           — 3D corkscrew helical photo tower with vertical camera climb & rack focus
  5. depth_cloud_flythrough_3d — 3D Z-depth floating rounded card cloud with optical rack-focus flythrough
  6. photo_wall_swoop_3d       — 5x3 white-bordered gallery collage wall on dark walnut planks with 3D camera swoop
  7. hexagon_mosaic_gallery    — Matte warm cotton-paper hexagonal honeycomb mosaic with staggered photo reveal
  8. concentric_iris_mask      — Expanding concentric circular iris rings with hairline dividers & differential scale
  9. diagonal_slice_parallax   — 42-degree diagonal multi-panel editorial slice parallax sliding into unified alignment
"""

from __future__ import annotations

import math
from typing import Any, Callable, Optional

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageOps

try:
    import torch
    import torch.nn.functional as F
except Exception:  # pragma: no cover
    torch = None  # type: ignore[assignment]
    F = None  # type: ignore[assignment]

from .physical_3d_scenes import (
    _rays_np,
    _rays_torch,
    _smoothstep_np,
    _smoothstep_torch,
    bilinear_sample_np,
    build_walnut_tabletop_rgb,
    make_3d_camera,
)


SLIDESHOW_3D_CORE_MODES: tuple[str, ...] = (
    "snapshot_freeze_hud",
    "coverflow_stage_3d",
    "carousel_ring_3d",
    "helix_spiral_3d",
    "depth_cloud_flythrough_3d",
    "photo_wall_swoop_3d",
    "hexagon_mosaic_gallery",
    "concentric_iris_mask",
    "diagonal_slice_parallax",
)

ALL_SLIDESHOW_3D_MODES: frozenset[str] = frozenset(SLIDESHOW_3D_CORE_MODES)

MULTI_CARD_SLIDESHOW_MODES: frozenset[str] = frozenset(
    {
        "coverflow_stage_3d",
        "carousel_ring_3d",
        "helix_spiral_3d",
        "depth_cloud_flythrough_3d",
        "photo_wall_swoop_3d",
        "hexagon_mosaic_gallery",
    }
)


# ==============================================================================
# 1. SHARED GEOMETRY, DOF PYRAMID & CARD TEXTURE HELPERS
# ==============================================================================


def _card_basis(yaw_deg: float, pitch_deg: float = 0.0, roll_deg: float = 0.0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build orthonormal right-handed local basis (U_right, V_down, N_front) for a 3D card."""
    cy, sy = math.cos(math.radians(yaw_deg)), math.sin(math.radians(yaw_deg))
    cp, sp = math.cos(math.radians(pitch_deg)), math.sin(math.radians(pitch_deg))
    cr, sr = math.cos(math.radians(roll_deg)), math.sin(math.radians(roll_deg))

    # Apply R_y(yaw) @ R_x(pitch) @ R_z(roll) to (1,0,0), (0,1,0), (0,0,1)
    ry = np.array([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]], dtype=np.float32)
    rx = np.array([[1.0, 0.0, 0.0], [0.0, cp, -sp], [0.0, sp, cp]], dtype=np.float32)
    rz = np.array([[cr, -sr, 0.0], [sr, cr, 0.0], [0.0, 0.0, 1.0]], dtype=np.float32)
    rot = ry @ rx @ rz
    u_vec = rot[:, 0]
    v_vec = rot[:, 1]
    n_vec = rot[:, 2]
    return u_vec, v_vec, n_vec


def _card_screen_roi(
    center: np.ndarray,
    u_vec: np.ndarray,
    v_vec: np.ndarray,
    hw: float,
    hh: float,
    cam: dict[str, Any],
    width: int,
    height: int,
    aspect: float,
    margin_mul: float = 1.04,
) -> Optional[tuple[int, int, int, int]]:
    """Project a 3D card's 4 corners onto pixel space to obtain a tight clamped ROI `(x0, x1, y0, y1)`."""
    cam_pos = cam["cam_pos"]
    right, down, fwd = cam["right"], cam["down"], cam["fwd"]
    f_len = float(cam["f_len"])

    hw_m, hh_m = hw * margin_mul, hh * margin_mul
    corners = [
        center - hw_m * u_vec - hh_m * v_vec,
        center + hw_m * u_vec - hh_m * v_vec,
        center + hw_m * u_vec + hh_m * v_vec,
        center - hw_m * u_vec + hh_m * v_vec,
    ]
    cam_pts: list[tuple[float, float, float]] = []
    for c_pt in corners:
        rel = c_pt - cam_pos
        cam_pts.append((float(np.dot(rel, right)), float(np.dot(rel, down)), float(np.dot(rel, fwd))))

    if all(z <= 0.12 for _, _, z in cam_pts):
        return None

    # Clip polygon edges against near plane z = 0.12 so partially behind-camera cards never invert bboxes
    z_near = 0.12
    clipped: list[tuple[float, float, float]] = []
    for idx in range(4):
        a = cam_pts[idx]
        b = cam_pts[(idx + 1) % 4]
        a_in = a[2] > z_near
        b_in = b[2] > z_near
        if a_in:
            clipped.append(a)
        if a_in != b_in:
            t = (z_near - a[2]) / (b[2] - a[2])
            clipped.append((a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1]), z_near))

    if not clipped:
        return None

    xs: list[float] = []
    ys: list[float] = []
    for xc, yc, zc in clipped:
        sx = (f_len * xc) / zc
        sy = (f_len * yc) / zc
        xs.append((sx / aspect + 0.5) * width)
        ys.append((sy + 0.5) * height)

    pad = 4
    x0 = max(0, int(math.floor(min(xs))) - pad)
    x1 = min(width, int(math.ceil(max(xs))) + pad)
    y0 = max(0, int(math.floor(min(ys))) - pad)
    y1 = min(height, int(math.ceil(max(ys))) + pad)
    if x1 <= x0 or y1 <= y0:
        return None
    return x0, x1, y0, y1


def _fit_card_rgb(
    src: Image.Image,
    card_w: int,
    card_h: int,
    dim_factor: float = 1.0,
    desaturate: float = 0.0,
) -> Image.Image:
    """Aspect-safe, head-safe fit of a photograph to card resolution with optional tonal echo grading."""
    fitted = ImageOps.fit(src.convert("RGB"), (card_w, card_h), method=Image.Resampling.LANCZOS, centering=(0.5, 0.38))
    if desaturate <= 0.0 and abs(dim_factor - 1.0) < 1e-3:
        return fitted
    arr = np.asarray(fitted, dtype=np.float32)
    if desaturate > 0.0:
        luma = arr[:, :, 0:1] * 0.299 + arr[:, :, 1:2] * 0.587 + arr[:, :, 2:3] * 0.114
        arr = arr * (1.0 - desaturate) + luma * desaturate
    arr = np.clip(arr * dim_factor, 0.0, 255.0)
    return Image.fromarray(arr.astype(np.uint8), mode="RGB")


def _build_framed_card_rgba(
    photo_rgb: Image.Image,
    border_px: int = 0,
    corner_radius: int = 0,
    edge_darken: bool = False,
) -> Image.Image:
    """Wrap fitted photo RGB into crisp RGBA card texture with optional hairline matte border or rounded mask."""
    pw, ph = photo_rgb.size
    if border_px > 0:
        cw, ch = pw + border_px * 2, ph + border_px * 2
        card = Image.new("RGBA", (cw, ch), (244, 242, 236, 255))
        card.paste(photo_rgb.convert("RGBA"), (border_px, border_px))
        if edge_darken:
            dr = ImageDraw.Draw(card)
            dr.rectangle([0, 0, cw - 1, ch - 1], outline=(218, 214, 206, 255), width=max(1, border_px // 5))
    else:
        cw, ch = pw, ph
        card = photo_rgb.convert("RGBA")
        if edge_darken:
            dr = ImageDraw.Draw(card)
            dr.rectangle([0, 0, cw - 1, ch - 1], outline=(255, 255, 255, 220), width=1)

    if corner_radius > 0:
        mask = Image.new("L", (cw, ch), 0)
        ImageDraw.Draw(mask).rounded_rectangle([0, 0, cw - 1, ch - 1], radius=corner_radius, fill=255)
        card.putalpha(mask)
    return card


def _build_dof_pyramid(card_rgba: Image.Image, sf: float) -> dict[str, Image.Image]:
    """Precompute 3-level optical blur pyramid (sharp, mid, far) with matching alpha channel."""
    mid_r = max(1.2, 2.8 * sf)
    far_r = max(2.8, 8.2 * sf)
    rgb = card_rgba.convert("RGB")
    alpha = card_rgba.getchannel("A")

    def _merge(blurred_rgb: Image.Image) -> Image.Image:
        out = blurred_rgb.convert("RGBA")
        out.putalpha(alpha)
        return out

    return {
        "sharp": card_rgba,
        "mid": _merge(rgb.filter(ImageFilter.GaussianBlur(radius=mid_r))),
        "far": _merge(rgb.filter(ImageFilter.GaussianBlur(radius=far_r))),
    }


def _collect_card_pool(
    raw_primary: Image.Image,
    companions: list[Image.Image],
    card_w: int,
    card_h: int,
    target_count: int,
    border_px: int = 0,
    corner_radius: int = 0,
) -> list[Image.Image]:
    """Assemble `target_count` cards using distinct companions first, then tasteful tonal echoes."""
    sources: list[Image.Image] = [raw_primary] + list(companions)
    cards: list[Image.Image] = []
    for idx in range(target_count):
        src = sources[idx % len(sources)]
        is_fallback = idx >= len(sources)
        if is_fallback:
            dim = 0.76 if idx % 2 == 1 else 0.84
            desat = 0.25
        else:
            dim = 1.0
            desat = 0.0
        rgb = _fit_card_rgb(src, card_w, card_h, dim_factor=dim, desaturate=desat)
        cards.append(_build_framed_card_rgba(rgb, border_px=border_px, corner_radius=corner_radius, edge_darken=True))
    return cards


def _project_card_into_roi_cpu(
    canvas: np.ndarray,
    pyramids_np: dict[str, np.ndarray],
    center: np.ndarray,
    u_vec: np.ndarray,
    v_vec: np.ndarray,
    n_vec: np.ndarray,
    hw: float,
    hh: float,
    cam: dict[str, Any],
    sx_full: np.ndarray,
    sy_full: np.ndarray,
    width: int,
    height: int,
    aspect: float,
    coc: float,
    brightness: float = 1.0,
    alpha_mul: float = 1.0,
    mirror_v: bool = False,
    fade_floor: bool = False,
) -> None:
    """Ray-intersect one 3D card inside its tight screen ROI and composite onto float32 `canvas`."""
    roi = _card_screen_roi(center, u_vec, v_vec, hw, hh, cam, width, height, aspect)
    if roi is None:
        return
    x0, x1, y0, y1 = roi

    sx_r = sx_full[:, x0:x1]
    sy_r = sy_full[y0:y1, :]
    f_len = float(cam["f_len"])
    fwd, right, down = cam["fwd"], cam["right"], cam["down"]
    dx = f_len * fwd[0] + sx_r * right[0] + sy_r * down[0]
    dy = f_len * fwd[1] + sx_r * right[1] + sy_r * down[1]
    dz = f_len * fwd[2] + sx_r * right[2] + sy_r * down[2]
    inv = 1.0 / np.sqrt(np.maximum(1e-10, dx * dx + dy * dy + dz * dz))
    dx, dy, dz = dx * inv, dy * inv, dz * inv

    denom = dx * n_vec[0] + dy * n_vec[1] + dz * n_vec[2]
    rel_c = center - cam["cam_pos"]
    num = float(np.dot(rel_c, n_vec))
    safe_denom = np.where(np.abs(denom) < 1e-5, 1e-5, denom)
    t_hit = num / safe_denom

    px = t_hit * dx - rel_c[0]
    py = t_hit * dy - rel_c[1]
    pz = t_hit * dz - rel_c[2]

    u = (px * u_vec[0] + py * u_vec[1] + pz * u_vec[2]) / max(1e-5, hw)
    v = (px * v_vec[0] + py * v_vec[1] + pz * v_vec[2]) / max(1e-5, hh)
    v_samp = -v if mirror_v else v

    valid = (t_hit > 0.05) & (np.abs(denom) >= 1e-5) & (np.abs(u) <= 1.02) & (np.abs(v_samp) <= 1.02)
    if not np.any(valid):
        return

    coc_c = float(max(0.0, min(1.0, coc)))
    if coc_c <= 0.02:
        samp = bilinear_sample_np(pyramids_np["sharp"], u, v_samp)
    elif coc_c < 0.5:
        w_m = coc_c * 2.0
        samp = bilinear_sample_np(pyramids_np["sharp"], u, v_samp) * (1.0 - w_m) + bilinear_sample_np(pyramids_np["mid"], u, v_samp) * w_m
    elif coc_c < 0.98:
        w_f = (coc_c - 0.5) * 2.0
        samp = bilinear_sample_np(pyramids_np["mid"], u, v_samp) * (1.0 - w_f) + bilinear_sample_np(pyramids_np["far"], u, v_samp) * w_f
    else:
        samp = bilinear_sample_np(pyramids_np["far"], u, v_samp)

    edge_aa = (1.0 - _smoothstep_np(0.986, 1.002, np.abs(u))) * (1.0 - _smoothstep_np(0.986, 1.002, np.abs(v_samp)))
    alpha = (samp[:, :, 3] / 255.0) * edge_aa * alpha_mul
    if fade_floor:
        # Reflection fades downward cleanly (`v_samp` goes +1 near mirror seam down to -1 at top of card)
        refl_fade = np.exp(-np.clip(1.0 - v_samp, 0.0, 2.0) * 1.65)
        alpha = alpha * refl_fade
    alpha = np.where(valid, np.clip(alpha, 0.0, 1.0), 0.0)[..., None]

    dst_roi = canvas[y0:y1, x0:x1]
    src_rgb = np.clip(samp[:, :, :3] * brightness, 0.0, 255.0)
    canvas[y0:y1, x0:x1] = dst_roi * (1.0 - alpha) + src_rgb * alpha


def _project_card_into_roi_gpu(
    canvas: Any,
    pyramids_t: dict[str, Any],
    center: np.ndarray,
    u_vec: np.ndarray,
    v_vec: np.ndarray,
    n_vec: np.ndarray,
    hw: float,
    hh: float,
    cam: dict[str, Any],
    sx_full: Any,
    sy_full: Any,
    width: int,
    height: int,
    aspect: float,
    coc: float,
    brightness: float = 1.0,
    alpha_mul: float = 1.0,
    mirror_v: bool = False,
    fade_floor: bool = False,
) -> None:
    """Exact GPU ROI ray-plane card projection matching `_project_card_into_roi_cpu` (`canvas`: 1x3xHxW float32)."""
    roi = _card_screen_roi(center, u_vec, v_vec, hw, hh, cam, width, height, aspect)
    if roi is None:
        return
    x0, x1, y0, y1 = roi

    sx_r = sx_full[:, x0:x1]
    sy_r = sy_full[y0:y1, :]
    f_len = float(cam["f_len"])
    fwd, right, down = cam["fwd"], cam["right"], cam["down"]
    dx = f_len * float(fwd[0]) + sx_r * float(right[0]) + sy_r * float(down[0])
    dy = f_len * float(fwd[1]) + sx_r * float(right[1]) + sy_r * float(down[1])
    dz = f_len * float(fwd[2]) + sx_r * float(right[2]) + sy_r * float(down[2])
    inv = torch.rsqrt((dx * dx + dy * dy + dz * dz).clamp_(min=1e-10))
    dx, dy, dz = dx * inv, dy * inv, dz * inv

    nx, ny, nz = float(n_vec[0]), float(n_vec[1]), float(n_vec[2])
    denom = dx * nx + dy * ny + dz * nz
    rel_c = center - cam["cam_pos"]
    num = float(np.dot(rel_c, n_vec))
    safe_denom = torch.where(denom.abs() < 1e-5, torch.full_like(denom, 1e-5), denom)
    t_hit = num / safe_denom

    px = t_hit * dx - float(rel_c[0])
    py = t_hit * dy - float(rel_c[1])
    pz = t_hit * dz - float(rel_c[2])

    inv_hw = 1.0 / max(1e-5, hw)
    inv_hh = 1.0 / max(1e-5, hh)
    u = (px * float(u_vec[0]) + py * float(u_vec[1]) + pz * float(u_vec[2])) * inv_hw
    v = (px * float(v_vec[0]) + py * float(v_vec[1]) + pz * float(v_vec[2])) * inv_hh
    v_samp = -v if mirror_v else v

    valid = (t_hit > 0.05) & (denom.abs() >= 1e-5) & (u.abs() <= 1.02) & (v_samp.abs() <= 1.02)
    grid = torch.stack((u, v_samp), dim=-1).unsqueeze(0)

    def _sample(tex_t: Any) -> Any:
        return F.grid_sample(tex_t.float(), grid, mode="bilinear", padding_mode="zeros", align_corners=False)

    coc_c = float(max(0.0, min(1.0, coc)))
    if coc_c <= 0.02:
        samp = _sample(pyramids_t["sharp"])
    elif coc_c < 0.5:
        w_m = coc_c * 2.0
        samp = _sample(pyramids_t["sharp"]) * (1.0 - w_m) + _sample(pyramids_t["mid"]) * w_m
    elif coc_c < 0.98:
        w_f = (coc_c - 0.5) * 2.0
        samp = _sample(pyramids_t["mid"]) * (1.0 - w_f) + _sample(pyramids_t["far"]) * w_f
    else:
        samp = _sample(pyramids_t["far"])

    edge_aa = (1.0 - _smoothstep_torch(0.986, 1.002, u.abs())) * (1.0 - _smoothstep_torch(0.986, 1.002, v_samp.abs()))
    alpha = (samp[:, 3:4] / 255.0) * edge_aa.unsqueeze(0).unsqueeze(0) * alpha_mul
    if fade_floor:
        refl_fade = torch.exp(-(1.0 - v_samp).clamp(0.0, 2.0) * 1.65).unsqueeze(0).unsqueeze(0)
        alpha = alpha * refl_fade
    alpha = torch.where(valid.unsqueeze(0).unsqueeze(0), alpha.clamp(0.0, 1.0), torch.zeros_like(alpha))

    dst_roi = canvas[:, :, y0:y1, x0:x1]
    src_rgb = (samp[:, :3] * brightness).clamp(0.0, 255.0)
    canvas[:, :, y0:y1, x0:x1] = dst_roi * (1.0 - alpha) + src_rgb * alpha


# ==============================================================================
# 2. MODE-SPECIFIC ASSET BUILDERS
# ==============================================================================


def _build_stage_backdrop_rgb(
    width: int,
    height: int,
    top_rgb: tuple[float, float, float],
    mid_rgb: tuple[float, float, float],
    bot_rgb: tuple[float, float, float],
    horizon_y: float = 0.62,
    floor_top_rgb: tuple[float, float, float] | None = None,
) -> Image.Image:
    """Build sleek obsidian studio stage backdrop with subtle radial spotlight & optional reflective floor."""
    yy = np.linspace(0.0, 1.0, height, dtype=np.float32)[:, None]
    xx = np.linspace(0.0, 1.0, width, dtype=np.float32)[None, :]
    glow = np.exp(-(((xx - 0.5) / 0.42) ** 2 + ((yy - horizon_y * 0.72) / 0.36) ** 2))
    grad = np.zeros((height, width, 3), dtype=np.float32)

    t_upper = np.clip(yy / max(0.05, horizon_y), 0.0, 1.0)
    t_lower = np.clip((yy - horizon_y) / max(0.05, 1.0 - horizon_y), 0.0, 1.0)
    in_floor = yy >= horizon_y

    for c in range(3):
        upper_c = top_rgb[c] * (1.0 - t_upper) + mid_rgb[c] * t_upper + glow * (mid_rgb[c] - top_rgb[c]) * 0.65
        if floor_top_rgb is not None:
            lower_c = floor_top_rgb[c] * (1.0 - t_lower) + bot_rgb[c] * t_lower
        else:
            lower_c = mid_rgb[c] * (1.0 - t_lower) + bot_rgb[c] * t_lower
        grad[:, :, c] = np.where(in_floor, lower_c, upper_c)

    if floor_top_rgb is not None:
        hy = int(round(horizon_y * height))
        if 0 <= hy < height:
            grad[hy, :, :] = grad[hy, :, :] * 0.65 + np.array([38.0, 44.0, 54.0], dtype=np.float32) * 0.35

    return Image.fromarray(np.clip(grad, 0.0, 255.0).astype(np.uint8), mode="RGB")


def _build_snapshot_hud_assets(
    raw_primary: Image.Image,
    width: int,
    height: int,
    sf: float,
    fps: int,
    load_font_fn: Callable[..., Any],
) -> dict[str, Any]:
    """Build blurred B&W backdrop, white-bordered color snapshot + soft drop shadow, vector camera HUD, and timecode digit atlas."""
    # 1. Monochrome blurred backdrop (oversized 1.15x for smooth zero-edge-bar drift)
    bw_w = int(round(width * 1.15))
    bw_h = int(round(height * 1.15))
    bw_fit = ImageOps.fit(raw_primary.convert("RGB"), (bw_w, bw_h), method=Image.Resampling.LANCZOS, centering=(0.5, 0.45))
    bw_arr = np.asarray(bw_fit, dtype=np.float32)
    luma = bw_arr[:, :, 0:1] * 0.299 + bw_arr[:, :, 1:2] * 0.587 + bw_arr[:, :, 2:3] * 0.114
    luma = np.clip(luma * 0.88 + 14.0, 0.0, 245.0)
    bw_rgb = Image.fromarray(np.repeat(luma, 3, axis=2).astype(np.uint8), mode="RGB").filter(
        ImageFilter.GaussianBlur(radius=max(6.0, 18.0 * sf))
    )

    # 2. Foreground white-bordered color snapshot card (fit aspect inside 0.72W x 0.74H)
    max_pw = int(round(width * 0.68))
    max_ph = int(round(height * 0.70))
    scale_fit = min(max_pw / max(1, raw_primary.width), max_ph / max(1, raw_primary.height))
    inner_w = max(64, int(round(raw_primary.width * scale_fit)))
    inner_h = max(64, int(round(raw_primary.height * scale_fit)))
    photo_rgb = raw_primary.convert("RGB").resize((inner_w, inner_h), Image.Resampling.LANCZOS)

    border_px = max(6, int(round(13.0 * sf)))
    pad_sh = max(24, int(round(48.0 * sf)))
    card_w = inner_w + border_px * 2
    card_h = inner_h + border_px * 2
    full_w = card_w + pad_sh * 2
    full_h = card_h + pad_sh * 2

    # Multi-pass soft cast shadow in full_w x full_h RGBA
    shadow_l = Image.new("L", (full_w, full_h), 0)
    sh_ox = int(round(10.0 * sf))
    sh_oy = int(round(16.0 * sf))
    ImageDraw.Draw(shadow_l).rectangle(
        [pad_sh + sh_ox, pad_sh + sh_oy, pad_sh + card_w + sh_ox, pad_sh + card_h + sh_oy],
        fill=148,
    )
    shadow_l = shadow_l.filter(ImageFilter.GaussianBlur(radius=max(8.0, 20.0 * sf)))
    card_rgba = Image.new("RGBA", (full_w, full_h), (0, 0, 0, 0))
    sh_layer = Image.new("RGBA", (full_w, full_h), (8, 10, 14, 255))
    sh_layer.putalpha(shadow_l)
    card_rgba = Image.alpha_composite(card_rgba, sh_layer)

    # Crisp pure-white photo border + crisp full-color photo
    card_body = Image.new("RGBA", (card_w, card_h), (248, 248, 246, 255))
    card_body.paste(photo_rgb.convert("RGBA"), (border_px, border_px))
    card_rgba.paste(card_body, (pad_sh, pad_sh))

    # Crisp vector camera viewfinder HUD overlay inside the photo frame (with subtle 1px shadow for bright-sky legibility)
    hud = Image.new("RGBA", (full_w, full_h), (0, 0, 0, 0))
    hd = ImageDraw.Draw(hud)
    px0 = pad_sh + border_px
    py0 = pad_sh + border_px
    px1 = px0 + inner_w
    py1 = py0 + inner_h
    m = max(14, int(round(24.0 * sf)))
    bk_len = max(16, int(round(32.0 * sf)))
    stk = max(2, int(round(2.6 * sf)))
    wh = (255, 255, 255, 245)
    sh_c = (0, 0, 0, 170)
    sd = max(1, int(round(1.6 * sf)))

    # Outer L-brackets with subtle shadow
    x_l, y_t, x_r, y_b = px0 + m, py0 + m, px1 - m, py1 - m
    for ox_s, oy_s, col in ((sd, sd, sh_c), (0, 0, wh)):
        hd.line([(x_l + ox_s, y_t + bk_len + oy_s), (x_l + ox_s, y_t + oy_s), (x_l + bk_len + ox_s, y_t + oy_s)], fill=col, width=stk)
        hd.line([(x_r - bk_len + ox_s, y_t + oy_s), (x_r + ox_s, y_t + oy_s), (x_r + ox_s, y_t + bk_len + oy_s)], fill=col, width=stk)
        hd.line([(x_l + ox_s, y_b - bk_len + oy_s), (x_l + ox_s, y_b + oy_s), (x_l + bk_len + ox_s, y_b + oy_s)], fill=col, width=stk)
        hd.line([(x_r - bk_len + ox_s, y_b + oy_s), (x_r + ox_s, y_b + oy_s), (x_r + ox_s, y_b - bk_len + oy_s)], fill=col, width=stk)

    # Subtle inner AF safe brackets & center crosshair '+'
    af_w = int(round(inner_w * 0.34))
    af_h = int(round(inner_h * 0.34))
    cx_i = (px0 + px1) // 2
    cy_i = (py0 + py1) // 2
    af_l, af_r = cx_i - af_w // 2, cx_i + af_w // 2
    af_t, af_b = cy_i - af_h // 2, cy_i + af_h // 2
    af_arm = max(10, int(round(18.0 * sf)))
    af_col = (255, 255, 255, 220)
    for ox_s, oy_s, col in ((sd, sd, (0, 0, 0, 145)), (0, 0, af_col)):
        for ax0, ay0, dx_s, dy_s in ((af_l, af_t, 1, 1), (af_r, af_t, -1, 1), (af_l, af_b, 1, -1), (af_r, af_b, -1, -1)):
            hd.line([(ax0 + ox_s, ay0 + dy_s * af_arm + oy_s), (ax0 + ox_s, ay0 + oy_s), (ax0 + dx_s * af_arm + ox_s, ay0 + oy_s)], fill=col, width=max(1, stk - 1))
        ch_len = max(8, int(round(12.0 * sf)))
        hd.line([(cx_i - ch_len + ox_s, cy_i + oy_s), (cx_i + ch_len + ox_s, cy_i + oy_s)], fill=col, width=max(1, stk - 1))
        hd.line([(cx_i + ox_s, cy_i - ch_len + oy_s), (cx_i + ox_s, cy_i + ch_len + oy_s)], fill=col, width=max(1, stk - 1))

    # Top bar: ● REC, HD 4K FPS, Battery 99%
    f_hud = load_font_fn(max(13, int(round(19.0 * sf))), bold=True, serif=False, text="REC HD 4K 99%")
    rec_x = x_l + max(12, int(round(16.0 * sf)))
    rec_y = y_t + max(8, int(round(12.0 * sf)))
    dot_r = max(5, int(round(7.5 * sf)))
    hd.text((rec_x + dot_r * 2 + int(round(8 * sf)) + sd, rec_y - int(round(2 * sf)) + sd), "REC", font=f_hud, fill=sh_c)
    hd.text((rec_x + dot_r * 2 + int(round(8 * sf)), rec_y - int(round(2 * sf))), "REC", font=f_hud, fill=wh)
    hd.ellipse([rec_x, rec_y + int(round(2 * sf)), rec_x + dot_r * 2, rec_y + dot_r * 2 + int(round(2 * sf))], fill=(235, 52, 46, 255))

    fps_str = f"HD  4K  {fps}FPS"
    hd.text((cx_i + int(round(inner_w * 0.04)) + sd, rec_y - int(round(2 * sf)) + sd), fps_str, font=f_hud, fill=sh_c)
    hd.text((cx_i + int(round(inner_w * 0.04)), rec_y - int(round(2 * sf))), fps_str, font=f_hud, fill=wh)

    # Green 99% battery pill top-right
    bat_w = max(24, int(round(36.0 * sf)))
    bat_h = max(12, int(round(17.0 * sf)))
    bat_x = x_r - bat_w - max(12, int(round(16.0 * sf)))
    bat_y = rec_y + int(round(2 * sf))
    hd.rounded_rectangle([bat_x + sd, bat_y + sd, bat_x + bat_w + sd, bat_y + bat_h + sd], radius=3, outline=sh_c, width=max(1, int(round(2 * sf))))
    hd.rounded_rectangle([bat_x, bat_y, bat_x + bat_w, bat_y + bat_h], radius=3, outline=wh, width=max(1, int(round(2 * sf))))
    hd.rectangle([bat_x + bat_w, bat_y + bat_h // 3, bat_x + bat_w + max(2, int(round(3 * sf))), bat_y + (bat_h * 2) // 3], fill=wh)
    hd.rectangle([bat_x + 3, bat_y + 3, bat_x + bat_w - 4, bat_y + bat_h - 3], fill=(64, 214, 108, 255))
    hd.text((bat_x - int(round(46.0 * sf)) + sd, rec_y - int(round(2 * sf)) + sd), "99%", font=f_hud, fill=sh_c)
    hd.text((bat_x - int(round(46.0 * sf)), rec_y - int(round(2 * sf))), "99%", font=f_hud, fill=wh)

    # Bottom-left MENU ≡
    menu_x = rec_x
    menu_y = y_b - max(22, int(round(34.0 * sf)))
    hd.text((menu_x + sd, menu_y + sd), "MENU", font=f_hud, fill=sh_c)
    hd.text((menu_x, menu_y), "MENU", font=f_hud, fill=wh)
    hb_x = menu_x + max(42, int(round(62.0 * sf)))
    for bar_i in range(3):
        by = menu_y + int(round((3 + bar_i * 5.5) * sf))
        hd.line([(hb_x + sd, by + sd), (hb_x + max(12, int(round(18.0 * sf))) + sd, by + sd)], fill=sh_c, width=max(2, int(round(2.2 * sf))))
        hd.line([(hb_x, by), (hb_x + max(12, int(round(18.0 * sf))), by)], fill=wh, width=max(2, int(round(2.2 * sf))))

    tc_str = f"00:00:14:{min(fps - 1, 8):02d}"
    tc_bbox = hd.textbbox((0, 0), tc_str, font=f_hud)
    tc_w = tc_bbox[2] - tc_bbox[0]
    hd.text((cx_i - tc_w // 2 + sd, menu_y + sd), tc_str, font=f_hud, fill=sh_c)
    hd.text((cx_i - tc_w // 2, menu_y), tc_str, font=f_hud, fill=wh)

    card_with_hud = Image.alpha_composite(card_rgba, hud)
    pyr = {"sharp": card_with_hud, "mid": card_with_hud, "far": card_with_hud}

    return {
        "kind": "snapshot_freeze_hud",
        "bw_bg_rgb": bw_rgb,
        "card_pyr": pyr,
        "card_hw": 0.50 * (full_w / max(1, height)),
        "card_hh": 0.50 * (full_h / max(1, height)),
    }


def _build_walnut_wall_assets(
    raw_primary: Image.Image,
    companions: list[Image.Image],
    width: int,
    height: int,
    sf: float,
    make_surface_fn: Optional[Callable[..., Image.Image]],
) -> dict[str, Any]:
    """Build 5x3 white-bordered print collage wall resting on dark oiled walnut planks (hero centered)."""
    wall_w = max(1920, int(round(width * 1.45)))
    wall_h = max(1080, int(round(height * 1.45)))
    if make_surface_fn is not None:
        walnut = build_walnut_tabletop_rgb(wall_w, wall_h, seed=3107, base_rgb=(44.0, 34.0, 27.0))
    else:
        walnut = build_walnut_tabletop_rgb(wall_w, wall_h, seed=3107, base_rgb=(44.0, 34.0, 27.0))

    # Subtle horizontal wood-plank shadow seams for architectural depth
    dr_w = ImageDraw.Draw(walnut)
    plank_rows = 6
    for r_i in range(1, plank_rows):
        py = int(round(r_i * wall_h / plank_rows))
        dr_w.line([(0, py), (wall_w, py)], fill=(24, 18, 14), width=max(2, int(round(2.5 * sf))))
        dr_w.line([(0, py + max(2, int(round(2.5 * sf)))), (wall_w, py + max(2, int(round(2.5 * sf))))], fill=(60, 48, 39), width=1)

    wall_rgba = walnut.convert("RGBA")
    cols, rows = 5, 3
    cell_w = wall_w / float(cols)
    cell_h = wall_h / float(rows)
    tile_photo_w = int(round(cell_w * 0.76))
    tile_photo_h = int(round(cell_h * 0.74))
    border_px = max(7, int(round(12.0 * sf)))

    sources = [raw_primary] + list(companions)
    comp_idx = 0
    for r_i in range(rows):
        for c_i in range(cols):
            is_hero = (r_i == 1 and c_i == 2)
            if is_hero:
                src = raw_primary
                tile_tilt = 0.0
                hero_rgb = _fit_card_rgb(src, tile_photo_w, tile_photo_h, dim_factor=1.0, desaturate=0.0)
            else:
                if len(sources) > 1:
                    src = sources[1 + (comp_idx % (len(sources) - 1))]
                    desat = 0.08
                    dim = 0.90
                else:
                    src = raw_primary
                    desat = 0.25
                    dim = 0.76
                comp_idx += 1
                tile_tilt = ((r_i * 5 + c_i) % 5 - 2) * 0.65
                hero_rgb = _fit_card_rgb(src, tile_photo_w, tile_photo_h, dim_factor=dim, desaturate=desat)

            print_card = Image.new("RGBA", (tile_photo_w + border_px * 2, tile_photo_h + border_px * 2), (246, 244, 238, 255))
            print_card.paste(hero_rgb.convert("RGBA"), (border_px, border_px))
            ImageDraw.Draw(print_card).rectangle(
                [0, 0, print_card.width - 1, print_card.height - 1],
                outline=(212, 208, 198, 255),
                width=max(1, border_px // 6),
            )

            sh_pad = int(round(22.0 * sf))
            tile_full = Image.new("RGBA", (print_card.width + sh_pad * 2, print_card.height + sh_pad * 2), (0, 0, 0, 0))
            sh_mask = Image.new("L", tile_full.size, 0)
            ox, oy = int(round(7 * sf)), int(round(11 * sf))
            ImageDraw.Draw(sh_mask).rectangle(
                [sh_pad + ox, sh_pad + oy, sh_pad + print_card.width + ox, sh_pad + print_card.height + oy],
                fill=145,
            )
            sh_mask = sh_mask.filter(ImageFilter.GaussianBlur(radius=max(5.0, 10.0 * sf)))
            sh_rgba = Image.new("RGBA", tile_full.size, (8, 6, 5, 255))
            sh_rgba.putalpha(sh_mask)
            tile_full = Image.alpha_composite(tile_full, sh_rgba)
            tile_full.paste(print_card, (sh_pad, sh_pad), print_card)
            if abs(tile_tilt) > 0.05:
                tile_full = tile_full.rotate(tile_tilt, resample=Image.Resampling.BICUBIC, expand=True)

            cx = int(round((c_i + 0.5) * cell_w))
            cy = int(round((r_i + 0.5) * cell_h))
            wall_rgba.paste(tile_full, (cx - tile_full.width // 2, cy - tile_full.height // 2), tile_full)

    wall_rgb = wall_rgba.convert("RGB")
    wall_rgba_full = wall_rgb.convert("RGBA")
    return {
        "kind": "photo_wall_swoop_3d",
        "wall_pyr": {"sharp": wall_rgba_full, "mid": wall_rgba_full, "far": wall_rgba_full},
        "wall_hw": 0.50 * (wall_w / max(1, height)) * 1.72,
        "wall_hh": 0.50 * (wall_h / max(1, height)) * 1.72,
    }


def _build_hexagon_mosaic_assets(
    raw_primary: Image.Image,
    companions: list[Image.Image],
    kb: Any,
    width: int,
    height: int,
    sf: float,
    load_font_fn: Callable[..., Any],
) -> dict[str, Any]:
    """Precompute matte cotton-paper canvas + full-bleed companion textures & exact flat-top hex cell map."""
    rng = np.random.default_rng(4422)
    paper_base = np.array([243.0, 240.0, 234.0], dtype=np.float32)
    grain = rng.normal(0.0, 2.2, (height, width, 1)).astype(np.float32)
    paper_rgb = Image.fromarray(np.clip(paper_base[None, None, :] + grain, 210.0, 254.0).astype(np.uint8), mode="RGB")

    hex_r = max(68.0, height * 0.165)
    sqrt3 = math.sqrt(3.0)
    ox = width * 0.5
    oy = height * 0.5
    inrad = hex_r * (sqrt3 * 0.5)

    # Build a crisp matte-paper typography tile centered inside hex cell (q=1, r=0)
    typo_rgb = paper_rgb.copy()
    td = ImageDraw.Draw(typo_rgb)
    raw_title = (getattr(kb, "caption_title", None) or "CURATED MOMENTS").split("·")[0].strip().upper()
    words = raw_title.split()
    line1 = " ".join(words[:2])[:14] if words else "CURATED"
    line2 = " ".join(words[2:4])[:14] if len(words) > 2 else ""
    cx_t = int(round(ox + hex_r * 1.5))
    cy_t = int(round(oy + hex_r * sqrt3 * 0.5))
    dm = max(4, int(round(6.5 * sf)))
    dy_dm = cy_t - int(round(28.0 * sf))
    td.polygon(
        [(cx_t, dy_dm - dm), (cx_t + dm, dy_dm), (cx_t, dy_dm + dm), (cx_t - dm, dy_dm)],
        fill=(42, 44, 48),
    )
    f_t = load_font_fn(max(13, int(round(19.0 * sf))), bold=True, serif=False, text=line1 + line2)
    b1 = td.textbbox((0, 0), line1, font=f_t)
    w1 = b1[2] - b1[0]
    td.text((cx_t - w1 // 2, cy_t - int(round(8.0 * sf))), line1, font=f_t, fill=(38, 40, 44))
    if line2:
        b2 = td.textbbox((0, 0), line2, font=f_t)
        w2 = b2[2] - b2[0]
        td.text((cx_t - w2 // 2, cy_t + int(round(18.0 * sf))), line2, font=f_t, fill=(88, 90, 95))

    # Build 5 full-frame aspect-safe layer textures (layer 0 = hero, layers 1..3 = companions, layer 4 = 1:1 typo paper)
    fit_w = int(round(width * 1.06))
    fit_h = int(round(height * 1.06))
    sources = [raw_primary] + list(companions)
    layer_imgs: list[Image.Image] = [_fit_card_rgb(raw_primary, fit_w, fit_h)]
    for k in range(1, 4):
        src = sources[k % len(sources)]
        dim = 0.90 if k >= len(sources) else 1.0
        desat = 0.22 if k >= len(sources) else 0.0
        layer_imgs.append(_fit_card_rgb(src, fit_w, fit_h, dim_factor=dim, desaturate=desat))
    layer_imgs.append(typo_rgb)

    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
    px = xx - ox
    py = yy - oy

    # Axial fractional coords for flat-top hexagons of circumradius hex_r
    qf = ((2.0 / 3.0) * px) / hex_r
    rf = ((-1.0 / 3.0) * px + (sqrt3 / 3.0) * py) / hex_r
    sf_hex = -qf - rf

    qi = np.round(qf)
    ri = np.round(rf)
    si = np.round(sf_hex)

    dq = np.abs(qi - qf)
    dr = np.abs(ri - rf)
    ds = np.abs(si - sf_hex)

    swap_q = (dq > dr) & (dq > ds)
    swap_r = (~swap_q) & (dr > ds)
    qi = np.where(swap_q, -ri - si, qi)
    ri = np.where(swap_r, -qi - si, ri)

    cx_cell = ox + hex_r * 1.5 * qi
    cy_cell = oy + hex_r * sqrt3 * (ri + qi * 0.5)
    dx_c = np.abs(xx - cx_cell)
    dy_c = np.abs(yy - cy_cell)
    hex_dist = np.maximum(dy_c, 0.5 * dy_c + (sqrt3 * 0.5) * dx_c)
    grout = max(4.2, 6.5 * sf)
    edge_edge = inrad - grout
    hex_fill_mask = 1.0 - _smoothstep_np(edge_edge - 1.5, edge_edge + 1.5, hex_dist)
    # Recessed die-cut inner paper bevel shadow along outer rim of each hex cell
    hex_bevel_occ = (1.0 - 0.14 * _smoothstep_np(edge_edge - 4.8 * sf, edge_edge - 0.6 * sf, hex_dist)).astype(np.float32)

    q_int = qi.astype(np.int32)
    r_int = ri.astype(np.int32)
    ring_dist = np.maximum(np.abs(q_int), np.maximum(np.abs(r_int), np.abs(-q_int - r_int)))

    is_typo_cell = (q_int == 1) & (r_int == 0)
    is_hero_cell = (ring_dist == 0) | ((q_int == -1) & (r_int == 0)) | ((q_int == 0) & (r_int == 1))
    hash_v = ((q_int * 73 + r_int * 151) % 3 + 3) % 3
    layer_idx = np.where(is_typo_cell, 4, np.where(is_hero_cell, 0, 1 + hash_v)).astype(np.int32)

    delay_map = np.clip(ring_dist.astype(np.float32) * 0.08 + ((np.abs(q_int * 31 + r_int * 17) % 5) * 0.025), 0.0, 0.40).astype(np.float32)

    return {
        "kind": "hexagon_mosaic_gallery",
        "paper_bg_rgb": paper_rgb,
        "layer_imgs": layer_imgs,
        "hex_fill_mask": hex_fill_mask.astype(np.float32),
        "hex_bevel_occ": hex_bevel_occ,
        "layer_idx": layer_idx,
        "delay_map": delay_map,
    }


def _build_fullbleed_base(raw_primary: Image.Image, width: int, height: int, factor: float = 1.12) -> Image.Image:
    bw = max(width, int(round(width * factor)))
    bh = max(height, int(round(height * factor)))
    return ImageOps.fit(raw_primary.convert("RGB"), (bw, bh), method=Image.Resampling.LANCZOS, centering=(0.5, 0.45))


def build_slideshow_3d_scene_assets(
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
    clean_badge_fn: Callable[..., str],
    load_companions_fn: Callable[[], list[Image.Image]],
    make_surface_fn: Optional[Callable[..., Image.Image]] = None,
    fps: int = 30,
) -> dict[str, Any]:
    """Prepare CPU & GPU assets for any of the 9 slideshow/3D photo modes."""
    sf = float(scale_factor)
    companions = load_companions_fn() if mode in MULTI_CARD_SLIDESHOW_MODES else []

    if mode == "snapshot_freeze_hud":
        return _build_snapshot_hud_assets(raw_primary, width, height, sf, fps=fps, load_font_fn=load_font_fn)

    if mode in ("coverflow_stage_3d", "carousel_ring_3d", "helix_spiral_3d", "depth_cloud_flythrough_3d"):
        card_w = max(220, int(round(width * 0.44)))
        card_h = max(145, int(round(card_w * 0.66)))

        if mode == "coverflow_stage_3d":
            bg_rgb = _build_stage_backdrop_rgb(
                width,
                height,
                top_rgb=(9.0, 11.0, 16.0),
                mid_rgb=(24.0, 29.0, 39.0),
                bot_rgb=(5.0, 6.0, 9.0),
                horizon_y=0.64,
                floor_top_rgb=(13.0, 16.0, 22.0),
            )
            n_cards = 7
            border_px = max(2, int(round(3.0 * sf)))
            corner_r = 0
        elif mode == "carousel_ring_3d":
            bg_rgb = _build_stage_backdrop_rgb(
                width,
                height,
                top_rgb=(8.0, 10.0, 15.0),
                mid_rgb=(22.0, 27.0, 38.0),
                bot_rgb=(6.0, 7.0, 11.0),
                horizon_y=0.66,
                floor_top_rgb=(12.0, 15.0, 21.0),
            )
            n_cards = 8
            border_px = max(3, int(round(4.0 * sf)))
            corner_r = 0
        elif mode == "helix_spiral_3d":
            bg_rgb = _build_stage_backdrop_rgb(
                width,
                height,
                top_rgb=(8.0, 10.0, 15.0),
                mid_rgb=(24.0, 28.0, 38.0),
                bot_rgb=(7.0, 8.0, 12.0),
                horizon_y=0.52,
                floor_top_rgb=None,
            )
            n_cards = 7
            border_px = max(3, int(round(4.0 * sf)))
            corner_r = 0
        else:  # depth_cloud_flythrough_3d
            amb = _fit_card_rgb(raw_primary, max(128, width // 4), max(72, height // 4), dim_factor=0.22)
            amb = amb.filter(ImageFilter.GaussianBlur(radius=max(10.0, 24.0 * sf / 4.0))).resize(
                (width, height), Image.Resampling.BICUBIC
            )
            # Soft radial vignette darkening corners cleanly
            yy = np.linspace(-1.0, 1.0, height, dtype=np.float32)[:, None]
            xx = np.linspace(-1.0, 1.0, width, dtype=np.float32)[None, :]
            vign = np.clip(1.0 - 0.42 * (xx * xx + yy * yy), 0.35, 1.0)[..., None]
            bg_rgb = Image.fromarray(np.clip(np.asarray(amb, dtype=np.float32) * vign, 4.0, 95.0).astype(np.uint8), mode="RGB")
            n_cards = 8
            border_px = 0
            corner_r = max(6, int(round(14.0 * sf)))

        cards = _collect_card_pool(
            raw_primary, companions, card_w, card_h, target_count=n_cards, border_px=border_px, corner_radius=corner_r
        )
        pyramids = [_build_dof_pyramid(c, sf) for c in cards]
        full_w, full_h = cards[0].size
        card_hh = 0.31
        card_hw = card_hh * (full_w / max(1.0, float(full_h)))
        return {
            "kind": mode,
            "bg_rgb": bg_rgb,
            "pyramids": pyramids,
            "card_hw": card_hw,
            "card_hh": card_hh,
        }

    if mode == "photo_wall_swoop_3d":
        return _build_walnut_wall_assets(raw_primary, companions, width, height, sf, make_surface_fn)

    if mode == "hexagon_mosaic_gallery":
        return _build_hexagon_mosaic_assets(raw_primary, companions, kb, width, height, sf, load_font_fn)

    if mode == "concentric_iris_mask":
        base_img = _build_fullbleed_base(raw_primary, width, height, factor=1.18)
        outer_soft_rgb = base_img.filter(ImageFilter.GaussianBlur(radius=max(1.8, 3.2 * sf)))
        fx_u = max(0.46, min(0.54, float(focal_uv[0])))
        fy_v = max(0.42, min(0.52, float(focal_uv[1])))
        return {
            "kind": mode,
            "base_rgb": base_img,
            "outer_soft_rgb": outer_soft_rgb,
            "focal_uv": (fx_u, fy_v),
        }

    # diagonal_slice_parallax
    base_img = _build_fullbleed_base(raw_primary, width, height, factor=1.25)
    return {
        "kind": "diagonal_slice_parallax",
        "base_rgb": base_img,
    }


# ==============================================================================
# 3. PER-MODE POSE & RENDERING (EXACT CPU <-> GPU MATH)
# ==============================================================================


def _compute_scene_cards(
    kind: str,
    scene: dict[str, Any],
    t_norm: float,
    eased: float,
    duration: float,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Compute camera parameters + sorted 3D card specs for a given normalized frame time."""
    if kind == "snapshot_freeze_hud":
        cam = make_3d_camera(0.0, 1.5 - 2.0 * eased, 1.18 + 0.06 * (1.0 - eased), 1.18, (0.0, 0.0, 0.0))
        roll = -4.2 + 2.5 * eased
        u_vec, v_vec, n_vec = _card_basis(yaw_deg=2.2 - 3.0 * eased, pitch_deg=0.0, roll_deg=roll)
        cards = [
            {
                "pyr_idx": 0,
                "center": np.array([0.0, 0.0, 0.0], dtype=np.float32),
                "u": u_vec,
                "v": v_vec,
                "n": n_vec,
                "hw": float(scene["card_hw"]),
                "hh": float(scene["card_hh"]),
                "coc": 0.0,
                "brightness": 1.0,
                "alpha": 1.0,
                "mirror": False,
                "fade_floor": False,
            }
        ]
        return cam, cards

    if kind == "photo_wall_swoop_3d":
        pitch = 17.0 - 15.5 * eased
        yaw = -13.0 + 13.0 * eased
        dist = 2.25 - 1.07 * eased
        cam = make_3d_camera(pitch, yaw, dist, 1.48, ((1.0 - eased) * 0.06, (1.0 - eased) * -0.02, 0.0))
        u_vec, v_vec, n_vec = _card_basis(0.0, 0.0, 0.0)
        cards = [
            {
                "pyr_idx": 0,
                "center": np.array([0.0, 0.0, 0.0], dtype=np.float32),
                "u": u_vec,
                "v": v_vec,
                "n": n_vec,
                "hw": float(scene["wall_hw"]),
                "hh": float(scene["wall_hh"]),
                "coc": 0.0,
                "brightness": 1.0,
                "alpha": 1.0,
                "mirror": False,
                "fade_floor": False,
            }
        ]
        return cam, cards

    hw = float(scene["card_hw"])
    hh = float(scene["card_hh"])

    if kind == "coverflow_stage_3d":
        cam = make_3d_camera(6.5 - 1.5 * eased, -3.5 + 3.5 * eased, 2.25, 2.10, (0.0, 0.06, 0.0))
        # Slide `shift` smoothly from +1.18 (hero starts cleanly on right wing) to 0.0 (hero locks at center)
        shift = (1.0 - eased) * 1.18
        cards_out: list[dict[str, Any]] = []
        # 7 cards indexed -3..+3 where slot 0 (center) uses pyr_idx=0 (hero photo)
        slot_offsets = [0, -1, 1, -2, 2, -3, 3]
        floor_y = 0.34
        for pyr_idx, slot in enumerate(slot_offsets):
            s = float(slot) + shift
            # Smooth coverflow curve: wing cards push back in Z, rotate inward, stack nicely
            abs_s = abs(s)
            sign_s = 1.0 if s >= 0.0 else -1.0
            wing_t = min(1.0, abs_s)
            wing_smooth = wing_t * wing_t * (3.0 - 2.0 * wing_t)
            x_c = s * 0.44 + sign_s * wing_smooth * 0.30
            z_c = -0.58 * wing_smooth - max(0.0, abs_s - 1.0) * 0.14
            yaw = sign_s * (-54.0) * wing_smooth
            u_vec, v_vec, n_vec = _card_basis(yaw_deg=yaw, pitch_deg=0.0, roll_deg=0.0)
            coc = min(0.65, wing_smooth * 0.38)
            bright = max(0.55, 1.0 - wing_smooth * 0.28 - max(0.0, abs_s - 1.0) * 0.08)

            center_pt = np.array([x_c, floor_y - hh, z_c], dtype=np.float32)
            # Reflected floor mirror just beneath floor_y
            refl_pt = np.array([x_c, floor_y + hh + 0.012, z_c], dtype=np.float32)
            cards_out.append(
                {
                    "pyr_idx": pyr_idx,
                    "center": refl_pt,
                    "u": u_vec,
                    "v": v_vec,
                    "n": n_vec,
                    "hw": hw,
                    "hh": hh,
                    "coc": max(0.35, coc + 0.22),
                    "brightness": bright * 0.62,
                    "alpha": 0.40,
                    "mirror": True,
                    "fade_floor": True,
                }
            )
            cards_out.append(
                {
                    "pyr_idx": pyr_idx,
                    "center": center_pt,
                    "u": u_vec,
                    "v": v_vec,
                    "n": n_vec,
                    "hw": hw,
                    "hh": hh,
                    "coc": coc,
                    "brightness": bright,
                    "alpha": 1.0,
                    "mirror": False,
                    "fade_floor": False,
                }
            )
        # Painter's sort back-to-front by camera Z
        cards_out.sort(key=lambda c: (-float(np.dot(c["center"] - cam["cam_pos"], cam["fwd"])), 0 if c["mirror"] else 1))
        return cam, cards_out

    if kind == "carousel_ring_3d":
        radius = 1.92
        ring_cz = -1.92
        cam = make_3d_camera(7.5 - 3.0 * eased, -2.0 + 2.0 * eased, 1.95, 2.05, (0.0, 0.02, 0.0))
        orbit_deg = (1.0 - eased) * 52.0
        cards_out = []
        n_total = len(scene["pyramids"])
        # Hero card (pyr_idx=0) sits elevated at front terrace (-0.065) so rear-arc cards cleanly sit below
        for k in range(n_total):
            ang = math.radians(k * (360.0 / n_total) + orbit_deg)
            x_c = radius * math.sin(ang)
            z_c = ring_cz + radius * math.cos(ang)
            y_c = -0.065 * math.cos(ang)
            yaw = math.degrees(ang)
            u_vec, v_vec, n_vec = _card_basis(yaw_deg=yaw, pitch_deg=0.0, roll_deg=0.0)
            depth_from_front = (1.0 - math.cos(ang)) * 0.5  # 0 at dead front, 1 at dead back
            coc = min(1.0, depth_from_front * 1.15)
            bright = max(0.32, 1.0 - depth_from_front * 0.68)

            center_pt = np.array([x_c, y_c, z_c], dtype=np.float32)
            refl_pt = np.array([x_c, y_c + hh * 1.64 + 0.015, z_c], dtype=np.float32)
            if math.cos(ang) > -0.25:
                cards_out.append(
                    {
                        "pyr_idx": k,
                        "center": refl_pt,
                        "u": u_vec,
                        "v": v_vec,
                        "n": n_vec,
                        "hw": hw * 0.82,
                        "hh": hh * 0.82,
                        "coc": max(0.42, coc + 0.25),
                        "brightness": bright * 0.55,
                        "alpha": 0.34,
                        "mirror": True,
                        "fade_floor": True,
                    }
                )
            cards_out.append(
                {
                    "pyr_idx": k,
                    "center": center_pt,
                    "u": u_vec,
                    "v": v_vec,
                    "n": n_vec,
                    "hw": hw * 0.82,
                    "hh": hh * 0.82,
                    "coc": coc,
                    "brightness": bright,
                    "alpha": 1.0,
                    "mirror": False,
                    "fade_floor": False,
                }
            )
        cards_out.sort(key=lambda c: (-float(np.dot(c["center"] - cam["cam_pos"], cam["fwd"])), 0 if c["mirror"] else 1))
        return cam, cards_out

    if kind == "helix_spiral_3d":
        n_total = len(scene["pyramids"])
        hero_k = n_total // 2
        radius = 1.32
        helix_cz = -1.32
        cam_y = 0.22 * (1.0 - eased)
        cam_yaw = -24.0 * (1.0 - eased)
        cam = make_3d_camera(4.0 - 3.0 * eased, cam_yaw, 2.15, 2.05, (0.0, 0.14 * (1.0 - eased), 0.0))
        cam["cam_pos"][1] += cam_y

        cards_out = []
        for k in range(n_total):
            rel_k = k - hero_k
            ang = math.radians(rel_k * 26.0)
            x_c = radius * math.sin(ang)
            z_c = helix_cz + radius * math.cos(ang)
            y_c = rel_k * 0.27
            yaw = max(-38.0, min(38.0, math.degrees(ang) * 0.38))
            u_vec, v_vec, n_vec = _card_basis(yaw_deg=yaw, pitch_deg=-4.0, roll_deg=0.0)
            pyr_idx = 0 if rel_k == 0 else (rel_k if rel_k > 0 else n_total + rel_k)
            c_pt = np.array([x_c, y_c, z_c], dtype=np.float32)
            z_cam = float(np.dot(c_pt - cam["cam_pos"], cam["fwd"]))
            z_hero = float(np.dot(np.array([0.0, 0.0, 0.0], dtype=np.float32) - cam["cam_pos"], cam["fwd"]))
            dist_focus = abs(z_cam - z_hero) + 0.18 * abs(y_c - cam["cam_pos"][1] * 0.25)
            coc = min(1.0, max(0.0, (dist_focus - 0.16) / 1.35)) if rel_k != 0 else max(0.0, 0.20 * (1.0 - eased))
            bright = 1.0 if rel_k == 0 else max(0.34, 1.0 - coc * 0.58)
            sz_mul = 0.94 if rel_k == 0 else 0.76
            cards_out.append(
                {
                    "pyr_idx": pyr_idx % n_total,
                    "center": c_pt,
                    "u": u_vec,
                    "v": v_vec,
                    "n": n_vec,
                    "hw": hw * sz_mul,
                    "hh": hh * sz_mul,
                    "coc": coc,
                    "brightness": bright,
                    "alpha": 1.0,
                    "mirror": False,
                    "fade_floor": False,
                }
            )
        cards_out.sort(key=lambda c: -float(np.dot(c["center"] - cam["cam_pos"], cam["fwd"])))
        return cam, cards_out

    # depth_cloud_flythrough_3d
    cam_z = 2.68 - 1.68 * eased
    cam_x = -0.20 * (1.0 - eased)
    cam = make_3d_camera(2.2 * (1.0 - eased), -4.5 * (1.0 - eased), cam_z, 2.05, (cam_x * 0.25, 0.0, -0.35))
    z_focus = -0.10 - 0.90 * eased  # racks smoothly onto hero at z = -1.00

    # Stratified (pyr_idx, x, y, z, yaw) placements avoiding occlusion on hero center (0, 0, -1.00)
    placements = [
        (0, 0.00, 0.00, -1.00, 0.0),
        (1, -0.78, -0.36, -0.25, 6.0),
        (2, 0.82, 0.34, -0.52, -7.0),
        (3, -0.92, 0.36, -1.55, 5.0),
        (4, 0.90, -0.38, -1.85, -5.0),
        (5, -0.38, -0.50, -2.35, 3.0),
        (6, 0.42, 0.48, -2.65, -3.0),
        (7, 0.05, -0.45, -3.20, 1.5),
    ]
    cards_out = []
    for pyr_idx, cx_p, cy_p, cz_p, yaw_p in placements:
        u_vec, v_vec, n_vec = _card_basis(yaw_deg=yaw_p, pitch_deg=0.0, roll_deg=0.0)
        c_pt = np.array([cx_p, cy_p, cz_p], dtype=np.float32)
        dist_f = abs(cz_p - z_focus)
        coc = min(1.0, max(0.0, (dist_f - 0.14) / 1.15))
        bright = max(0.55, 1.0 - max(0.0, -cz_p - 1.0) * 0.15)
        cards_out.append(
            {
                "pyr_idx": pyr_idx,
                "center": c_pt,
                "u": u_vec,
                "v": v_vec,
                "n": n_vec,
                "hw": hw * (0.94 if pyr_idx == 0 else 0.78),
                "hh": hh * (0.94 if pyr_idx == 0 else 0.78),
                "coc": coc,
                "brightness": bright,
                "alpha": 1.0,
                "mirror": False,
                "fade_floor": False,
            }
        )
    cards_out.sort(key=lambda c: -float(np.dot(c["center"] - cam["cam_pos"], cam["fwd"])))
    return cam, cards_out


def _sample_cropped_bg_np(src_rgb: np.ndarray, out_w: int, out_h: int, zoom: float, cx: float, cy: float) -> np.ndarray:
    """Crop+zoom full-bleed backdrop in exact correspondence with PyTorch F.grid_sample."""
    sh, sw = src_rgb.shape[0], src_rgb.shape[1]
    crop_w = min(float(sw), float(sw) / zoom)
    crop_h = min(float(sh), float(sh) / zoom)
    x0 = min(max(0.0, cx * sw - crop_w * 0.5), sw - crop_w)
    y0 = min(max(0.0, cy * sh - crop_h * 0.5), sh - crop_h)
    ox = (np.arange(out_w, dtype=np.float32) + 0.5) / float(out_w)
    oy = (np.arange(out_h, dtype=np.float32) + 0.5) / float(out_h)
    u = x0 + ox[None, :] * crop_w
    v = y0 + oy[:, None] * crop_h
    gx = (2.0 / float(sw)) * u - 1.0
    gy = (2.0 / float(sh)) * v - 1.0
    return bilinear_sample_np(src_rgb, gx, gy)


def _sample_cropped_bg_gpu(src_t: Any, out_w: int, out_h: int, zoom: float, cx: float, cy: float, device: Any) -> Any:
    """Exact GPU equivalent of `_sample_cropped_bg_np` returning `(1, 3, H, W)` float32."""
    _, _, sh, sw = src_t.shape
    crop_w = min(float(sw), float(sw) / zoom)
    crop_h = min(float(sh), float(sh) / zoom)
    x0 = min(max(0.0, cx * sw - crop_w * 0.5), sw - crop_w)
    y0 = min(max(0.0, cy * sh - crop_h * 0.5), sh - crop_h)
    ox = (torch.arange(out_w, device=device, dtype=torch.float32) + 0.5) / float(out_w)
    oy = (torch.arange(out_h, device=device, dtype=torch.float32) + 0.5) / float(out_h)
    gx = ((2.0 / float(sw)) * (x0 + ox * crop_w) - 1.0).view(1, 1, out_w).expand(1, out_h, out_w)
    gy = ((2.0 / float(sh)) * (y0 + oy * crop_h) - 1.0).view(1, out_h, 1).expand(1, out_h, out_w)
    grid = torch.stack((gx, gy), dim=-1)
    return F.grid_sample(src_t.float(), grid, mode="bilinear", padding_mode="zeros", align_corners=False)


def render_slideshow_3d_scene_cpu(
    scene: dict[str, Any],
    width: int,
    height: int,
    t_norm: float,
    eased: float,
    duration: float = 3.0,
    fps: int = 30,
) -> Image.Image:
    """Render one frame of any slideshow 3D / kinetic scene on CPU (float32 NumPy reference)."""
    kind = scene["kind"]
    sf = width / 1920.0
    t_sec = t_norm * max(0.1, float(duration))

    if kind == "hexagon_mosaic_gallery":
        bg = np.asarray(scene["paper_bg_rgb"], dtype=np.float32).copy()
        fill_mask = scene["hex_fill_mask"]
        bevel_occ = scene["hex_bevel_occ"][..., None]
        delay_map = scene["delay_map"]
        layer_idx = scene["layer_idx"]

        local_p = np.clip((eased + 0.22 - delay_map) / 0.42, 0.0, 1.0)
        reveal = local_p * local_p * (3.0 - 2.0 * local_p)
        pan_cx = 0.515 - 0.030 * eased

        out = bg
        for l_i, img in enumerate(scene["layer_imgs"]):
            m = fill_mask * reveal * (layer_idx == l_i).astype(np.float32)
            if np.any(m > 1e-4):
                if l_i == 4:
                    sampled = np.asarray(img, dtype=np.float32)
                else:
                    sampled = _sample_cropped_bg_np(np.asarray(img, dtype=np.float32), width, height, 1.04 - 0.02 * eased, pan_cx, 0.50) * bevel_occ
                m3 = m[..., None]
                out = out * (1.0 - m3) + sampled * m3
        return Image.fromarray(np.clip(out, 0.0, 255.0).astype(np.uint8), mode="RGB")

    if kind == "concentric_iris_mask":
        src_np = np.asarray(scene["base_rgb"], dtype=np.float32)
        soft_np = np.asarray(scene["outer_soft_rgb"], dtype=np.float32)
        fx_u, fy_v = scene["focal_uv"]
        outer = _sample_cropped_bg_np(soft_np, width, height, 1.02 + 0.03 * eased, 0.50 + 0.015 * (fx_u - 0.5), 0.50 + 0.015 * (fy_v - 0.5))
        mid = _sample_cropped_bg_np(src_np, width, height, 1.055 + 0.025 * eased, fx_u, fy_v)
        inner = _sample_cropped_bg_np(src_np, width, height, 1.11 - 0.045 * eased, fx_u, fy_v)

        yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
        cx_px, cy_px = fx_u * width, fy_v * height
        dist = np.sqrt((xx - cx_px) ** 2 + (yy - cy_px) ** 2)

        r2 = height * (0.41 + 0.11 * eased)
        r1 = height * (0.24 + 0.09 * eased)
        stroke = max(1.3, 1.7 * sf)
        ivory = np.array([246.0, 242.0, 232.0], dtype=np.float32).reshape(1, 1, 3)

        canvas = np.clip(outer * 0.86, 0.0, 255.0)
        m2 = (1.0 - _smoothstep_np(r2 - 1.5, r2 + 1.5, dist))[..., None]
        canvas = canvas * (1.0 - m2) + mid * m2
        sh2 = np.exp(-(((dist - (r2 + 2.0 * sf)) / (stroke * 1.4)) ** 2))[..., None]
        canvas = canvas * (1.0 - 0.22 * sh2)
        ring2 = np.exp(-(((dist - r2) / stroke) ** 2))[..., None]
        canvas = canvas * (1.0 - 0.82 * ring2) + ivory * (0.82 * ring2)

        m1 = (1.0 - _smoothstep_np(r1 - 1.5, r1 + 1.5, dist))[..., None]
        canvas = canvas * (1.0 - m1) + inner * m1
        sh1 = np.exp(-(((dist - (r1 + 2.0 * sf)) / (stroke * 1.4)) ** 2))[..., None]
        canvas = canvas * (1.0 - 0.22 * sh1)
        ring1 = np.exp(-(((dist - r1) / stroke) ** 2))[..., None]
        canvas = canvas * (1.0 - 0.85 * ring1) + ivory * (0.85 * ring1)
        return Image.fromarray(np.clip(canvas, 0.0, 255.0).astype(np.uint8), mode="RGB")

    if kind == "diagonal_slice_parallax":
        src_np = np.asarray(scene["base_rgb"], dtype=np.float32)
        sh, sw = src_np.shape[0], src_np.shape[1]
        yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
        nx = (xx + 0.5) / float(width) - 0.5
        ny = (yy + 0.5) / float(height) - 0.5
        # Rotate axes 42° so cuts run bottom-left -> top-right cleanly
        ang = math.radians(-42.0)
        ca, sa = math.cos(ang), math.sin(ang)
        u_rot = nx * ca - ny * sa

        cuts = (-0.28, 0.00, 0.28)
        band = np.zeros((height, width), dtype=np.int32)
        band = np.where(u_rot > cuts[0], 1, band)
        band = np.where(u_rot > cuts[1], 2, band)
        band = np.where(u_rot > cuts[2], 3, band)

        slide_rem = 1.0 - eased
        offsets_v = (-0.055 * slide_rem, 0.048 * slide_rem, -0.048 * slide_rem, 0.055 * slide_rem)
        shift_uv = np.zeros_like(u_rot)
        for bi, ov in enumerate(offsets_v):
            shift_uv = np.where(band == bi, ov, shift_uv)

        dx_shift = -sa * shift_uv * width
        dy_shift = ca * shift_uv * height

        zoom = 1.16 + 0.03 * eased
        crop_w = float(sw) / zoom
        crop_h = float(sh) / zoom
        x0 = (sw - crop_w) * 0.5
        y0 = (sh - crop_h) * 0.5
        u_img = x0 + ((xx + dx_shift + 0.5) / float(width)) * crop_w
        v_img = y0 + ((yy + dy_shift + 0.5) / float(height)) * crop_h
        gx = np.clip((2.0 / sw) * u_img - 1.0, -0.999, 0.999)
        gy = np.clip((2.0 / sh) * v_img - 1.0, -0.999, 0.999)
        out = bilinear_sample_np(src_np, gx, gy)

        # Crisp white editorial hairlines fading cleanly to zero at final alignment
        seam_vis = (1.0 - eased) ** 0.7
        seam_w = (2.8 * sf) / float(width)
        line_alpha = np.zeros_like(u_rot)
        for c_pos in cuts:
            line_alpha = np.maximum(line_alpha, np.exp(-(((u_rot - c_pos) / max(1e-4, seam_w)) ** 2)))
        line_a3 = (line_alpha * 0.90 * seam_vis)[..., None]
        out = out * (1.0 - line_a3) + 248.0 * line_a3
        return Image.fromarray(np.clip(out, 0.0, 255.0).astype(np.uint8), mode="RGB")

    # Remaining 6 modes use exact 3D camera ray-plane projection
    cam, cards = _compute_scene_cards(kind, scene, t_norm, eased, duration)
    aspect = width / float(height)
    sx_full = (((np.arange(width, dtype=np.float32) + 0.5) / float(width) - 0.5) * aspect)[None, :]
    sy_full = ((np.arange(height, dtype=np.float32) + 0.5) / float(height) - 0.5)[:, None]

    if kind == "snapshot_freeze_hud":
        canvas = _sample_cropped_bg_np(np.asarray(scene["bw_bg_rgb"], dtype=np.float32), width, height, 1.03 + 0.04 * eased, 0.50, 0.50)
        pyr_np = {k: np.asarray(v, dtype=np.float32) for k, v in scene["card_pyr"].items()}
        for c in cards:
            _project_card_into_roi_cpu(
                canvas, pyr_np, c["center"], c["u"], c["v"], c["n"], c["hw"], c["hh"], cam, sx_full, sy_full, width, height, aspect,
                coc=c["coc"], brightness=c["brightness"], alpha_mul=c["alpha"],
            )
        if t_sec < 0.18:
            flash = ((1.0 - t_sec / 0.18) ** 2) * 180.0
            canvas = np.clip(canvas + flash, 0.0, 255.0)
        return Image.fromarray(np.clip(canvas, 0.0, 255.0).astype(np.uint8), mode="RGB")

    if kind == "photo_wall_swoop_3d":
        canvas = np.full((height, width, 3), 26.0, dtype=np.float32)
        pyr_np = {k: np.asarray(v, dtype=np.float32) for k, v in scene["wall_pyr"].items()}
        for c in cards:
            _project_card_into_roi_cpu(
                canvas, pyr_np, c["center"], c["u"], c["v"], c["n"], c["hw"], c["hh"], cam, sx_full, sy_full, width, height, aspect,
                coc=0.0, brightness=1.0, alpha_mul=1.0,
            )
        return Image.fromarray(np.clip(canvas, 0.0, 255.0).astype(np.uint8), mode="RGB")

    # 3D multi-card galleries: coverflow_stage_3d, carousel_ring_3d, helix_spiral_3d, depth_cloud_flythrough_3d
    canvas = np.asarray(scene["bg_rgb"], dtype=np.float32).copy()
    pyrs_np = [{k: np.asarray(v, dtype=np.float32) for k, v in p.items()} for p in scene["pyramids"]]
    for c in cards:
        _project_card_into_roi_cpu(
            canvas,
            pyrs_np[c["pyr_idx"]],
            c["center"],
            c["u"],
            c["v"],
            c["n"],
            c["hw"],
            c["hh"],
            cam,
            sx_full,
            sy_full,
            width,
            height,
            aspect,
            coc=c["coc"],
            brightness=c["brightness"],
            alpha_mul=c["alpha"],
            mirror_v=c["mirror"],
            fade_floor=c["fade_floor"],
        )
    return Image.fromarray(np.clip(canvas, 0.0, 255.0).astype(np.uint8), mode="RGB")


def upload_slideshow_3d_textures_gpu(
    scene: dict[str, Any],
    width: int,
    height: int,
    device: Any,
    pil_to_tensor_fn: Callable[[Image.Image, str], Any],
) -> dict[str, Any]:
    """Upload static scene assets for GPU rendering (`(1, C, H, W)` tensors)."""
    kind = scene["kind"]
    tex: dict[str, Any] = {}
    if kind == "snapshot_freeze_hud":
        tex["s3d_bw_bg"] = pil_to_tensor_fn(scene["bw_bg_rgb"], "RGB")
        tex["s3d_card_sharp"] = pil_to_tensor_fn(scene["card_pyr"]["sharp"], "RGBA")
    elif kind == "photo_wall_swoop_3d":
        tex["s3d_wall_sharp"] = pil_to_tensor_fn(scene["wall_pyr"]["sharp"], "RGBA")
    elif kind == "hexagon_mosaic_gallery":
        tex["s3d_paper_bg"] = pil_to_tensor_fn(scene["paper_bg_rgb"], "RGB")
        tex["s3d_layers"] = [pil_to_tensor_fn(im, "RGB") for im in scene["layer_imgs"]]
        tex["s3d_hex_fill"] = torch.from_numpy(np.ascontiguousarray(scene["hex_fill_mask"])).to(device=device, dtype=torch.float32).view(1, 1, height, width)
        tex["s3d_hex_bevel"] = torch.from_numpy(np.ascontiguousarray(scene["hex_bevel_occ"])).to(device=device, dtype=torch.float32).view(1, 1, height, width)
        tex["s3d_layer_idx"] = torch.from_numpy(np.ascontiguousarray(scene["layer_idx"])).to(device=device).view(1, 1, height, width)
        tex["s3d_delay_map"] = torch.from_numpy(np.ascontiguousarray(scene["delay_map"])).to(device=device, dtype=torch.float32).view(1, 1, height, width)
    elif kind == "concentric_iris_mask":
        tex["s3d_base_rgb"] = pil_to_tensor_fn(scene["base_rgb"], "RGB")
        tex["s3d_outer_soft"] = pil_to_tensor_fn(scene["outer_soft_rgb"], "RGB")
    elif kind == "diagonal_slice_parallax":
        tex["s3d_base_rgb"] = pil_to_tensor_fn(scene["base_rgb"], "RGB")
    else:
        tex["s3d_bg_rgb"] = pil_to_tensor_fn(scene["bg_rgb"], "RGB")
        tex["s3d_pyramids"] = [
            {lvl: pil_to_tensor_fn(im, "RGBA") for lvl, im in pyr.items()}
            for pyr in scene["pyramids"]
        ]
    return tex


def render_slideshow_3d_scene_gpu(
    scene: dict[str, Any],
    tex: dict[str, Any],
    width: int,
    height: int,
    t_norms: list[float],
    eased_list: list[float],
    duration: float,
    fps: int,
    device: Any,
    work_dtype: Any,
) -> Any:
    """Batch-render slideshow 3D / kinetic frames directly on CUDA/MPS -> `(B, 3, H, W)` in `work_dtype`."""
    kind = scene["kind"]
    sf = width / 1920.0
    batch_n = len(t_norms)
    out = torch.empty((batch_n, 3, height, width), device=device, dtype=work_dtype)
    aspect = width / float(height)

    sx_full = (((torch.arange(width, device=device, dtype=torch.float32) + 0.5) / float(width) - 0.5) * aspect).view(1, width)
    sy_full = ((torch.arange(height, device=device, dtype=torch.float32) + 0.5) / float(height) - 0.5).view(height, 1)

    for b, (t_norm, eased) in enumerate(zip(t_norms, eased_list)):
        t_sec = t_norm * max(0.1, float(duration))

        if kind == "hexagon_mosaic_gallery":
            canvas = tex["s3d_paper_bg"].float().clone()
            local_p = ((eased + 0.22 - tex["s3d_delay_map"]) / 0.42).clamp(0.0, 1.0)
            reveal = local_p * local_p * (3.0 - 2.0 * local_p)
            fill_rev = tex["s3d_hex_fill"] * reveal
            bevel_occ = tex["s3d_hex_bevel"]
            pan_cx = 0.515 - 0.030 * eased
            for l_i, l_tex in enumerate(tex["s3d_layers"]):
                m = fill_rev * (tex["s3d_layer_idx"] == l_i).to(dtype=torch.float32)
                if l_i == 4:
                    sampled = l_tex.float()
                else:
                    sampled = _sample_cropped_bg_gpu(l_tex, width, height, 1.04 - 0.02 * eased, pan_cx, 0.50, device) * bevel_occ
                canvas = canvas * (1.0 - m) + sampled * m
            out[b : b + 1] = canvas.clamp(0.0, 255.0).to(dtype=work_dtype)
            continue

        if kind == "concentric_iris_mask":
            src_t = tex["s3d_base_rgb"]
            soft_t = tex["s3d_outer_soft"]
            fx_u, fy_v = scene["focal_uv"]
            outer = _sample_cropped_bg_gpu(soft_t, width, height, 1.02 + 0.03 * eased, 0.50 + 0.015 * (fx_u - 0.5), 0.50 + 0.015 * (fy_v - 0.5), device)
            mid = _sample_cropped_bg_gpu(src_t, width, height, 1.055 + 0.025 * eased, fx_u, fy_v, device)
            inner = _sample_cropped_bg_gpu(src_t, width, height, 1.11 - 0.045 * eased, fx_u, fy_v, device)

            xx = torch.arange(width, device=device, dtype=torch.float32).view(1, width)
            yy = torch.arange(height, device=device, dtype=torch.float32).view(height, 1)
            dist = torch.sqrt((xx - fx_u * width) ** 2 + (yy - fy_v * height) ** 2).view(1, 1, height, width)

            r2 = height * (0.41 + 0.11 * eased)
            r1 = height * (0.24 + 0.09 * eased)
            stroke = max(1.3, 1.7 * sf)
            ivory = torch.tensor([246.0, 242.0, 232.0], device=device, dtype=torch.float32).view(1, 3, 1, 1)

            canvas = (outer * 0.86).clamp(0.0, 255.0)
            m2 = 1.0 - _smoothstep_torch(r2 - 1.5, r2 + 1.5, dist)
            canvas = canvas * (1.0 - m2) + mid * m2
            sh2 = torch.exp(-(((dist - (r2 + 2.0 * sf)) / (stroke * 1.4)) ** 2))
            canvas = canvas * (1.0 - 0.22 * sh2)
            ring2 = torch.exp(-(((dist - r2) / stroke) ** 2))
            canvas = canvas * (1.0 - 0.82 * ring2) + ivory * (0.82 * ring2)

            m1 = 1.0 - _smoothstep_torch(r1 - 1.5, r1 + 1.5, dist)
            canvas = canvas * (1.0 - m1) + inner * m1
            sh1 = torch.exp(-(((dist - (r1 + 2.0 * sf)) / (stroke * 1.4)) ** 2))
            canvas = canvas * (1.0 - 0.22 * sh1)
            ring1 = torch.exp(-(((dist - r1) / stroke) ** 2))
            canvas = canvas * (1.0 - 0.85 * ring1) + ivory * (0.85 * ring1)
            out[b : b + 1] = canvas.clamp(0.0, 255.0).to(dtype=work_dtype)
            continue

        if kind == "diagonal_slice_parallax":
            src_t = tex["s3d_base_rgb"]
            _, _, sh, sw = src_t.shape
            xx = torch.arange(width, device=device, dtype=torch.float32).view(1, width)
            yy = torch.arange(height, device=device, dtype=torch.float32).view(height, 1)
            nx = (xx + 0.5) / float(width) - 0.5
            ny = (yy + 0.5) / float(height) - 0.5
            ang = math.radians(-42.0)
            ca, sa = math.cos(ang), math.sin(ang)
            u_rot = nx * ca - ny * sa

            cuts = (-0.28, 0.00, 0.28)
            slide_rem = 1.0 - eased
            offsets_v = (-0.055 * slide_rem, 0.048 * slide_rem, -0.048 * slide_rem, 0.055 * slide_rem)
            shift_uv = torch.full_like(u_rot, offsets_v[0])
            shift_uv = torch.where(u_rot > cuts[0], torch.full_like(u_rot, offsets_v[1]), shift_uv)
            shift_uv = torch.where(u_rot > cuts[1], torch.full_like(u_rot, offsets_v[2]), shift_uv)
            shift_uv = torch.where(u_rot > cuts[2], torch.full_like(u_rot, offsets_v[3]), shift_uv)

            dx_shift = -sa * shift_uv * width
            dy_shift = ca * shift_uv * height
            zoom = 1.16 + 0.03 * eased
            crop_w = float(sw) / zoom
            crop_h = float(sh) / zoom
            x0 = (sw - crop_w) * 0.5
            y0 = (sh - crop_h) * 0.5
            u_img = x0 + ((xx + dx_shift + 0.5) / float(width)) * crop_w
            v_img = y0 + ((yy + dy_shift + 0.5) / float(height)) * crop_h
            gx = ((2.0 / sw) * u_img - 1.0).clamp(-0.999, 0.999)
            gy = ((2.0 / sh) * v_img - 1.0).clamp(-0.999, 0.999)
            grid = torch.stack((gx, gy), dim=-1).unsqueeze(0)
            canvas = F.grid_sample(src_t.float(), grid, mode="bilinear", padding_mode="zeros", align_corners=False)

            seam_vis = (1.0 - eased) ** 0.7
            seam_w = (2.8 * sf) / float(width)
            line_alpha = torch.zeros_like(u_rot)
            for c_pos in cuts:
                line_alpha = torch.maximum(line_alpha, torch.exp(-(((u_rot - c_pos) / max(1e-4, seam_w)) ** 2)))
            line_a3 = (line_alpha * 0.90 * seam_vis).view(1, 1, height, width)
            canvas = canvas * (1.0 - line_a3) + 248.0 * line_a3
            out[b : b + 1] = canvas.clamp(0.0, 255.0).to(dtype=work_dtype)
            continue

        cam, cards = _compute_scene_cards(kind, scene, t_norm, eased, duration)

        if kind == "snapshot_freeze_hud":
            canvas = _sample_cropped_bg_gpu(tex["s3d_bw_bg"], width, height, 1.03 + 0.04 * eased, 0.50, 0.50, device)
            pyr_t = {"sharp": tex["s3d_card_sharp"], "mid": tex["s3d_card_sharp"], "far": tex["s3d_card_sharp"]}
            for c in cards:
                _project_card_into_roi_gpu(
                    canvas, pyr_t, c["center"], c["u"], c["v"], c["n"], c["hw"], c["hh"], cam, sx_full, sy_full, width, height, aspect,
                    coc=c["coc"], brightness=c["brightness"], alpha_mul=c["alpha"],
                )
            if t_sec < 0.18:
                flash = ((1.0 - t_sec / 0.18) ** 2) * 180.0
                canvas = (canvas + flash).clamp(0.0, 255.0)
            out[b : b + 1] = canvas.clamp(0.0, 255.0).to(dtype=work_dtype)
            continue

        if kind == "photo_wall_swoop_3d":
            canvas = torch.full((1, 3, height, width), 26.0, device=device, dtype=torch.float32)
            pyr_t = {"sharp": tex["s3d_wall_sharp"], "mid": tex["s3d_wall_sharp"], "far": tex["s3d_wall_sharp"]}
            for c in cards:
                _project_card_into_roi_gpu(
                    canvas, pyr_t, c["center"], c["u"], c["v"], c["n"], c["hw"], c["hh"], cam, sx_full, sy_full, width, height, aspect,
                    coc=0.0, brightness=1.0, alpha_mul=1.0,
                )
            out[b : b + 1] = canvas.clamp(0.0, 255.0).to(dtype=work_dtype)
            continue

        canvas = tex["s3d_bg_rgb"].float().clone()
        pyrs_t = tex["s3d_pyramids"]
        for c in cards:
            _project_card_into_roi_gpu(
                canvas,
                pyrs_t[c["pyr_idx"]],
                c["center"],
                c["u"],
                c["v"],
                c["n"],
                c["hw"],
                c["hh"],
                cam,
                sx_full,
                sy_full,
                width,
                height,
                aspect,
                coc=c["coc"],
                brightness=c["brightness"],
                alpha_mul=c["alpha"],
                mirror_v=c["mirror"],
                fade_floor=c["fade_floor"],
            )
        out[b : b + 1] = canvas.clamp(0.0, 255.0).to(dtype=work_dtype)

    return out
