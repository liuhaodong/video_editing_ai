"""Pure-cinema & optical photo effects (exact CPU NumPy & CUDA/MPS PyTorch parity).

Implements 8 motion-picture optical photo effects with zero synthetic CGI furniture/props:
real photographs fill 85%–100% of the frame (or clean 2.39:1 / 1.85:1 theatrical framing):

  1. anamorphic_lens_breathe   — 2.39:1 Panavision 2x elliptical bokeh focus pull + subtle sapphire-amber streak
  2. cinema_shutter_whip       — 24fps 180-degree shutter horizontal motion-blur whip-pan settle into crisp dolly
  3. golden_projector_burn     — 35mm Kodak film-splice warm amber light-burn bloom + subtle highlight halation
  4. widescreen_diptych_story  — 2.39:1 CinemaScope asymmetric 60/40 split-screen pairing hero + detail/companion
  5. noir_chiaroscuro_sweep    — Sculptural diagonal skylight shaft sweeping smoothly onto subject (lifted film toe)
  6. cinema_iris_vignette_pull — 35mm optical aperture iris opening smoothly from subject focal point with counter-pull
  7. quad_cinema_contact_reel  — 2x2 widescreen dark cinema storyboard smoothly expanding hero panel to 100% full-bleed
  8. telephoto_rack_dolly      — 1.85:1 135mm telephoto prime dolly-in with creamy radial outer lens bokeh
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Callable, Optional

import numpy as np
from PIL import Image, ImageFilter, ImageOps

try:
    import torch
    import torch.nn.functional as F
except Exception:  # pragma: no cover
    torch = None  # type: ignore[assignment]
    F = None  # type: ignore[assignment]

from .physical_3d_scenes import _smoothstep_np, _smoothstep_torch, bilinear_sample_np
from .slideshow_3d_scenes import _sample_cropped_bg_gpu, _sample_cropped_bg_np


CINEMA_EFFECT_MODES: tuple[str, ...] = (
    "anamorphic_lens_breathe",
    "cinema_shutter_whip",
    "golden_projector_burn",
    "widescreen_diptych_story",
    "noir_chiaroscuro_sweep",
    "cinema_iris_vignette_pull",
    "quad_cinema_contact_reel",
    "telephoto_rack_dolly",
)

ALL_CINEMA_EFFECT_MODES: frozenset[str] = frozenset(CINEMA_EFFECT_MODES)


# ==============================================================================
# 1. SHARED ASPECT-SAFE FRAMING & OPTICAL TEXTURE HELPERS
# ==============================================================================


def _detect_pil_face_boxes_norm(img: Image.Image) -> list[tuple[float, float, float, float]]:
    """Lightweight normalized `(x0, y0, x1, y1)` face box detection directly on a PIL image."""
    try:
        import cv2
        from ..analyzer.semantic_intelligence import _detect_faces_and_skin_heads

        rgb = img.convert("RGB")
        sw, sh = rgb.size
        if sw < 32 or sh < 32:
            return []
        scale = min(1.0, 640.0 / float(max(sw, sh)))
        nw = max(32, int(round(sw * scale)))
        nh = max(32, int(round(sh * scale)))
        arr_rgb = np.asarray(rgb.resize((nw, nh), Image.Resampling.BILINEAR), dtype=np.uint8)
        bgr = cv2.cvtColor(arr_rgb, cv2.COLOR_RGB2BGR)
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        raw_boxes = _detect_faces_and_skin_heads(bgr, gray)
        return [
            (
                float(fx) / float(nw),
                float(fy) / float(nh),
                float(fx + fw) / float(nw),
                float(fy + fh) / float(nh),
            )
            for (fx, fy, fw, fh) in raw_boxes
        ]
    except Exception:
        return []


def _fit_focal_cover(
    img: Image.Image,
    target_w: int,
    target_h: int,
    focal_uv: tuple[float, float] = (0.5, 0.5),
    zoom_bias: float = 1.0,
    face_boxes: Optional[list[tuple[float, float, float, float]]] = None,
) -> Image.Image:
    """Cover-fit `img` into `(target_w, target_h)` biased safely toward `focal_uv` and protecting `face_boxes` headroom."""
    rgb = img.convert("RGB")
    sw, sh = max(1, rgb.width), max(1, rgb.height)
    scale = max(target_w / float(sw), target_h / float(sh)) * max(1.0, float(zoom_bias))
    rw = max(target_w, int(math.ceil(sw * scale)))
    rh = max(target_h, int(math.ceil(sh * scale)))
    resized = rgb.resize((rw, rh), Image.Resampling.LANCZOS)

    fx, fy = float(focal_uv[0]), float(focal_uv[1])
    if face_boxes:
        # Center on combined faces and enforce upper headroom above the highest detected face
        f_cx = sum(0.5 * (b[0] + b[2]) for b in face_boxes) / len(face_boxes)
        f_cy = sum(0.5 * (b[1] + b[3]) for b in face_boxes) / len(face_boxes)
        if abs(fx - 0.5) < 0.08 and abs(fy - 0.5) < 0.08:
            fx, fy = f_cx, max(0.24, f_cy)
    elif sh > sw and abs(fy - 0.5) < 0.04:
        fy = 0.36

    cx_px = fx * rw
    cy_px = fy * rh
    x0 = int(round(min(max(0.0, cx_px - target_w * 0.5), max(0.0, float(rw - target_w)))))
    y0 = int(round(min(max(0.0, cy_px - target_h * 0.5), max(0.0, float(rh - target_h)))))

    if face_boxes and rh > target_h:
        min_fy0 = min(float(b[1]) for b in face_boxes)
        max_fh = max(float(b[3] - b[1]) for b in face_boxes)
        # Never slice into top of head (leave >= 25% of face height above highest brow/crown)
        max_allowed_y0 = max(0, int(round((min_fy0 - 0.25 * max_fh) * rh)))
        y0 = min(y0, max(0, min(rh - target_h, max_allowed_y0)))
    if face_boxes and rw > target_w:
        min_fx0 = min(float(b[0]) for b in face_boxes) * rw
        max_fx1 = max(float(b[2]) for b in face_boxes) * rw
        if (max_fx1 - min_fx0) <= target_w * 0.92:
            x0 = max(x0, int(round(max(0.0, max_fx1 - target_w * 0.96))))
            x0 = min(x0, int(round(max(0.0, min_fx0 - target_w * 0.04))))
            x0 = max(0, min(rw - target_w, x0))

    return resized.crop((x0, y0, x0 + target_w, y0 + target_h))


def _extract_salient_detail_variant(
    raw_primary: Image.Image,
    target_w: int,
    target_h: int,
    focal_uv: tuple[float, float],
    variant_idx: int = 0,
) -> Image.Image:
    """Create distinct detail/architectural crops from a single photo when companions are unavailable."""
    fx, fy = focal_uv
    if variant_idx == 0:
        return _fit_focal_cover(raw_primary, target_w, target_h, focal_uv=(fx, max(0.25, fy - 0.04)), zoom_bias=1.52)
    if variant_idx == 1:
        return _fit_focal_cover(raw_primary, target_w, target_h, focal_uv=(0.28, 0.45), zoom_bias=1.22)
    if variant_idx == 2:
        return _fit_focal_cover(raw_primary, target_w, target_h, focal_uv=(0.72, 0.48), zoom_bias=1.25)
    return _fit_focal_cover(raw_primary, target_w, target_h, focal_uv=(0.50, 0.36), zoom_bias=1.35)


def _horizontal_motion_blur_img(img: Image.Image, radius_px: int) -> Image.Image:
    """Apply true 1D horizontal directional shutter blur using Gaussian-weighted multi-tap convolution."""
    r = max(2, int(radius_px))
    arr = np.asarray(img.convert("RGB"), dtype=np.float32)
    xs = np.arange(-r, r + 1, dtype=np.float32)
    sigma = max(1.0, r * 0.46)
    weights = np.exp(-0.5 * (xs / sigma) ** 2)
    weights /= np.sum(weights)

    padded = np.pad(arr, ((0, 0), (r, r), (0, 0)), mode="edge")
    acc = np.zeros_like(arr, dtype=np.float32)
    w_img = arr.shape[1]
    for i, w_val in enumerate(weights):
        acc += padded[:, i : i + w_img, :] * float(w_val)
    return Image.fromarray(np.clip(acc, 0.0, 255.0).astype(np.uint8), mode="RGB")


def _extract_highlight_halation_img(
    img: Image.Image,
    threshold: float = 0.72,
    blur_radius: float = 18.0,
    tint_rgb: tuple[float, float, float] = (1.18, 0.74, 0.44),
) -> Image.Image:
    """Extract smooth tinted highlight bloom plane (zero harsh thresholds, matched on CPU & GPU)."""
    w, h = img.size
    sw = max(64, w // 4)
    sh = max(36, h // 4)
    small = np.asarray(img.convert("RGB").resize((sw, sh), Image.Resampling.BILINEAR), dtype=np.float32) / 255.0
    luma = 0.299 * small[:, :, 0] + 0.587 * small[:, :, 1] + 0.114 * small[:, :, 2]
    mask = np.clip((luma - threshold) / max(0.05, 1.0 - threshold), 0.0, 1.0) ** 1.4
    hi = np.clip(small * mask[..., None] * 255.0, 0.0, 255.0).astype(np.uint8)
    blurred = Image.fromarray(hi, mode="RGB").filter(ImageFilter.GaussianBlur(radius=max(1.5, blur_radius * 0.25)))
    b_arr = np.asarray(blurred.resize((w, h), Image.Resampling.BICUBIC), dtype=np.float32)
    b_arr[:, :, 0] *= tint_rgb[0]
    b_arr[:, :, 1] *= tint_rgb[1]
    b_arr[:, :, 2] *= tint_rgb[2]
    return Image.fromarray(np.clip(b_arr, 0.0, 255.0).astype(np.uint8), mode="RGB")


def _build_anamorphic_flare_img(sharp_img: Image.Image, out_w: int, out_h: int, sf: float) -> Image.Image:
    """Build soft horizontal sapphire-amber Panavision highlight flare map at `(out_w, out_h)`."""
    sw = max(96, out_w // 6)
    sh = max(54, out_h // 6)
    small = np.asarray(
        _fit_focal_cover(sharp_img, sw, sh).resize((sw, sh), Image.Resampling.BILINEAR), dtype=np.float32
    ) / 255.0
    luma = 0.299 * small[:, :, 0] + 0.587 * small[:, :, 1] + 0.114 * small[:, :, 2]
    # Keep brightest specular spots (skyline/reflections/sunlight) as natural flare seeds
    hi = np.clip((luma - 0.72) / 0.28, 0.0, 1.0) ** 1.5
    hi_img = Image.fromarray(np.clip(np.repeat(hi[..., None], 3, axis=2) * 255.0, 0.0, 255.0).astype(np.uint8), mode="RGB")
    # Squeeze vertically so horizontal Gaussian blur smears into long horizontal streaks, then expand cleanly
    sq_h = max(8, sh // 6)
    streak_small = hi_img.resize((sw, sq_h), Image.Resampling.BILINEAR).filter(
        ImageFilter.GaussianBlur(radius=max(6.0, 24.0 * sf))
    )
    streak_full = np.asarray(streak_small.resize((out_w, out_h), Image.Resampling.BICUBIC), dtype=np.float32)

    # Blend sapphire core + subtle warm amber outer edge cleanly
    yy, xx = np.mgrid[0:out_h, 0:out_w].astype(np.float32)
    nx = (xx / max(1.0, float(out_w))) - 0.5
    ny = (yy / max(1.0, float(out_h))) - 0.5
    edge_warm = np.clip(np.abs(nx) * 1.4, 0.0, 1.0)[..., None]
    # Subtle subtle ambient center-band streak boost
    band = np.exp(-((ny / 0.34) ** 2))[..., None]
    sapphire = np.array([0.52, 0.78, 1.18], dtype=np.float32).reshape(1, 1, 3)
    amber = np.array([1.12, 0.84, 0.56], dtype=np.float32).reshape(1, 1, 3)
    tint = sapphire * (1.0 - 0.42 * edge_warm) + amber * (0.42 * edge_warm)
    out = streak_full * tint * (0.55 + 0.45 * band)
    return Image.fromarray(np.clip(out, 0.0, 255.0).astype(np.uint8), mode="RGB")


def _build_film_splice_burn_map(width: int, height: int) -> Image.Image:
    """Precompute organic Kodak 35mm warm amber/crimson edge light-burn map at `(width, height)`."""
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
    u = xx / max(1.0, float(width - 1))
    v = yy / max(1.0, float(height - 1))

    # Asymmetric multi-lobe organic light leak sweeping top-right & bottom-left sprocket corners
    g_tr = np.exp(-(((u - 0.88) / 0.34) ** 2 + ((v - 0.14) / 0.38) ** 2))
    g_tl = np.exp(-(((u - 0.10) / 0.24) ** 2 + ((v - 0.82) / 0.34) ** 2))
    g_center_kiss = 0.22 * np.exp(-(((u - 0.56) / 0.48) ** 2 + ((v - 0.44) / 0.44) ** 2))

    intensity = np.clip(g_tr * 0.92 + g_tl * 0.68 + g_center_kiss, 0.0, 1.0)
    # Amber core transitioning smoothly to warm crimson-rose in mid-falloff
    amber = np.array([255.0, 178.0, 68.0], dtype=np.float32).reshape(1, 1, 3)
    crimson = np.array([228.0, 74.0, 40.0], dtype=np.float32).reshape(1, 1, 3)
    w_amber = np.clip(intensity ** 1.4, 0.0, 1.0)[..., None]
    rgb = (crimson * (1.0 - w_amber) + amber * w_amber) * intensity[..., None]
    return Image.fromarray(np.clip(rgb, 0.0, 255.0).astype(np.uint8), mode="RGB")


def _sample_aniso_bg_np(
    src_rgb: np.ndarray, out_w: int, out_h: int, zx: float, zy: float, cx: float, cy: float
) -> np.ndarray:
    """Anisotropic crop+zoom sampler matching `_sample_aniso_bg_gpu` for anamorphic breathing."""
    sh, sw = src_rgb.shape[0], src_rgb.shape[1]
    crop_w = min(float(sw), float(sw) / max(1.0, zx))
    crop_h = min(float(sh), float(sh) / max(1.0, zy))
    x0 = min(max(0.0, cx * sw - crop_w * 0.5), sw - crop_w)
    y0 = min(max(0.0, cy * sh - crop_h * 0.5), sh - crop_h)
    ox = (np.arange(out_w, dtype=np.float32) + 0.5) / float(out_w)
    oy = (np.arange(out_h, dtype=np.float32) + 0.5) / float(out_h)
    u = x0 + ox[None, :] * crop_w
    v = y0 + oy[:, None] * crop_h
    gx = (2.0 / float(sw)) * u - 1.0
    gy = (2.0 / float(sh)) * v - 1.0
    return bilinear_sample_np(src_rgb, gx, gy)


def _sample_aniso_bg_gpu(
    src_t: Any, out_w: int, out_h: int, zx: float, zy: float, cx: float, cy: float, device: Any
) -> Any:
    """Exact GPU equivalent of `_sample_aniso_bg_np` returning `(1, 3, H, W)` float32."""
    _, _, sh, sw = src_t.shape
    crop_w = min(float(sw), float(sw) / max(1.0, zx))
    crop_h = min(float(sh), float(sh) / max(1.0, zy))
    x0 = min(max(0.0, cx * sw - crop_w * 0.5), sw - crop_w)
    y0 = min(max(0.0, cy * sh - crop_h * 0.5), sh - crop_h)
    ox = (torch.arange(out_w, device=device, dtype=torch.float32) + 0.5) / float(out_w)
    oy = (torch.arange(out_h, device=device, dtype=torch.float32) + 0.5) / float(out_h)
    gx = ((2.0 / float(sw)) * (x0 + ox * crop_w) - 1.0).view(1, 1, out_w).expand(1, out_h, out_w)
    gy = ((2.0 / float(sh)) * (y0 + oy * crop_h) - 1.0).view(1, out_h, 1).expand(1, out_h, out_w)
    grid = torch.stack((gx, gy), dim=-1)
    return F.grid_sample(src_t.float(), grid, mode="bilinear", padding_mode="zeros", align_corners=False)


# ==============================================================================
# 2. ASSET BUILDER
# ==============================================================================


def build_cinema_effect_assets(
    mode: str,
    raw_primary: Image.Image,
    kb: Any,
    width: int,
    height: int,
    focal_uv: tuple[float, float] = (0.5, 0.5),
    load_companions_fn: Optional[Callable[[], list[Image.Image]]] = None,
) -> dict[str, Any]:
    """Pre-build all optical/cinema plane assets shared identically by CPU and CUDA/MPS GPU."""
    sf = width / 1920.0
    fx_u = min(0.76, max(0.24, float(focal_uv[0])))
    fy_v = min(0.76, max(0.24, float(focal_uv[1])))
    if raw_primary.height > raw_primary.width and abs(fy_v - 0.5) < 0.04:
        fy_v = 0.38

    companions: list[Image.Image] = load_companions_fn() if load_companions_fn is not None else []
    primary_faces = _detect_pil_face_boxes_norm(raw_primary)
    if primary_faces:
        fx_u = min(0.76, max(0.24, sum(0.5 * (b[0] + b[2]) for b in primary_faces) / len(primary_faces)))
        min_fy0 = min(b[1] for b in primary_faces)
        fy_v = min(0.72, max(0.22, min_fy0 + 0.08))

    if mode == "anamorphic_lens_breathe":
        bw = int(round(width * 1.14))
        bh = int(round(height * 1.14))
        sharp = _fit_focal_cover(raw_primary, bw, bh, focal_uv=(fx_u, fy_v), face_boxes=primary_faces)
        # Build true 2x vertical-elliptical anamorphic bokeh plane
        sq_w = max(96, int(round(bw * 0.44)))
        anamo_small = sharp.resize((sq_w, bh), Image.Resampling.BILINEAR).filter(
            ImageFilter.GaussianBlur(radius=max(3.5, 11.5 * sf))
        )
        anamo_blur = anamo_small.resize((bw, bh), Image.Resampling.BICUBIC)
        flare_img = _build_anamorphic_flare_img(sharp, width, height, sf)
        bar_h = max(0, int(round((height - width / 2.39) * 0.5)))
        return {
            "kind": mode,
            "sharp_rgb": sharp,
            "anamo_rgb": anamo_blur,
            "flare_rgb": flare_img,
            "bar_h": bar_h,
            "focal_uv": (fx_u, fy_v),
        }

    if mode == "cinema_shutter_whip":
        bw = int(round(width * 1.26))
        bh = int(round(height * 1.26))
        sharp = _fit_focal_cover(raw_primary, bw, bh, focal_uv=(fx_u, fy_v), face_boxes=primary_faces)
        whip_heavy = _horizontal_motion_blur_img(sharp, radius_px=max(8, int(round(44.0 * sf))))
        whip_med = _horizontal_motion_blur_img(sharp, radius_px=max(4, int(round(18.0 * sf))))
        yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
        u = (xx / max(1.0, float(width - 1))) * 2.0 - 1.0
        v = (yy / max(1.0, float(height - 1))) * 2.0 - 1.0
        r2 = u * u * 0.85 + v * v
        vig = np.clip(1.0 - 0.16 * np.clip(r2 - 0.35, 0.0, 1.3), 0.80, 1.0).astype(np.float32)
        return {
            "kind": mode,
            "sharp_rgb": sharp,
            "whip_heavy_rgb": whip_heavy,
            "whip_med_rgb": whip_med,
            "vig_mask": vig,
            "focal_uv": (fx_u, fy_v),
        }

    if mode == "golden_projector_burn":
        bw = int(round(width * 1.12))
        bh = int(round(height * 1.12))
        sharp = _fit_focal_cover(raw_primary, bw, bh, focal_uv=(fx_u, fy_v), face_boxes=primary_faces)
        halation = _extract_highlight_halation_img(
            sharp, threshold=0.72, blur_radius=max(6.0, 20.0 * sf), tint_rgb=(1.18, 0.72, 0.42)
        )
        burn_map = _build_film_splice_burn_map(width, height)
        return {
            "kind": mode,
            "sharp_rgb": sharp,
            "halation_rgb": halation,
            "burn_map_rgb": burn_map,
            "focal_uv": (fx_u, fy_v),
        }

    if mode == "widescreen_diptych_story":
        comp_img = companions[0] if companions else None
        prim_port = raw_primary.height > raw_primary.width
        comp_port = (comp_img.height > comp_img.width) if comp_img is not None else False
        comp_faces = _detect_pil_face_boxes_norm(comp_img) if comp_img is not None else []

        if comp_img is not None and prim_port and comp_port:
            # Twin-Portrait Diptych: Full 16:9 height, balanced 50/50 vertical panels so heads/bodies are never decapitated
            bar_h = 0
            active_h = height
            split_ratio_start, split_ratio_delta = 0.495, 0.010
            lw = int(round(width * 0.515 * 1.10))
            rw = int(round(width * 0.515 * 1.10))
            lh = int(round(active_h * 1.10))
            rh = int(round(active_h * 1.10))
            left_rgb = _fit_focal_cover(raw_primary, lw, lh, focal_uv=(fx_u, fy_v), face_boxes=primary_faces)
            right_rgb = _fit_focal_cover(comp_img, rw, rh, focal_uv=(0.5, 0.36), face_boxes=comp_faces)
        elif comp_img is not None and prim_port and not comp_port:
            # Portrait primary + Landscape companion -> place landscape on wide 60% left, portrait on tall 40% right
            bar_h = max(0, int(round((height - width / 2.39) * 0.5)))
            active_h = max(64, height - 2 * bar_h)
            split_ratio_start, split_ratio_delta = 0.585, 0.020
            lw = int(round(width * 0.605 * 1.12))
            rw = int(round(width * 0.415 * 1.12))
            lh = int(round(active_h * 1.12))
            rh = int(round(active_h * 1.12))
            left_rgb = _fit_focal_cover(comp_img, lw, lh, focal_uv=(0.5, 0.38), face_boxes=comp_faces)
            right_rgb = _fit_focal_cover(raw_primary, rw, rh, focal_uv=(fx_u, fy_v), face_boxes=primary_faces)
        else:
            bar_h = max(0, int(round((height - width / 2.39) * 0.5)))
            active_h = max(64, height - 2 * bar_h)
            split_ratio_start, split_ratio_delta = 0.585, 0.020
            lw = int(round(width * 0.605 * 1.12))
            rw = int(round(width * 0.415 * 1.12))
            lh = int(round(active_h * 1.12))
            rh = int(round(active_h * 1.12))
            left_rgb = _fit_focal_cover(raw_primary, lw, lh, focal_uv=(fx_u, fy_v), face_boxes=primary_faces)
            if comp_img is not None:
                right_rgb = _fit_focal_cover(comp_img, rw, rh, focal_uv=(0.5, 0.36), face_boxes=comp_faces)
            else:
                right_rgb = _extract_salient_detail_variant(raw_primary, rw, rh, focal_uv=(fx_u, fy_v), variant_idx=0)
        return {
            "kind": mode,
            "left_rgb": left_rgb,
            "right_rgb": right_rgb,
            "bar_h": bar_h,
            "active_h": active_h,
            "split_ratio_start": split_ratio_start,
            "split_ratio_delta": split_ratio_delta,
            "focal_uv": (fx_u, fy_v),
        }

    if mode == "noir_chiaroscuro_sweep":
        bw = int(round(width * 1.12))
        bh = int(round(height * 1.12))
        sharp = _fit_focal_cover(raw_primary, bw, bh, focal_uv=(fx_u, fy_v), face_boxes=primary_faces)
        soft_bloom = _extract_highlight_halation_img(
            sharp, threshold=0.66, blur_radius=max(5.0, 18.0 * sf), tint_rgb=(1.08, 0.98, 0.86)
        )
        return {
            "kind": mode,
            "sharp_rgb": sharp,
            "bloom_rgb": soft_bloom,
            "focal_uv": (fx_u, fy_v),
        }

    if mode == "cinema_iris_vignette_pull":
        bw = int(round(width * 1.15))
        bh = int(round(height * 1.15))
        sharp = _fit_focal_cover(raw_primary, bw, bh, focal_uv=(fx_u, fy_v), face_boxes=primary_faces)
        # Soft optical lens-barrel surround lifted cleanly above pure black
        blur_raw = sharp.filter(ImageFilter.GaussianBlur(radius=max(6.0, 22.0 * sf)))
        b_arr = np.asarray(blur_raw, dtype=np.float32) * 0.34 + 14.0
        dark_bg = Image.fromarray(np.clip(b_arr, 14.0, 224.0).astype(np.uint8), mode="RGB")
        # Anchor iris toward balanced center + salient point so landscape subjects stay framed
        iris_u = min(0.62, max(0.38, 0.50 + 0.45 * (fx_u - 0.50)))
        iris_v = min(0.60, max(0.36, 0.50 + 0.45 * (fy_v - 0.50)))
        return {
            "kind": mode,
            "sharp_rgb": sharp,
            "dark_bg_rgb": dark_bg,
            "focal_uv": (iris_u, iris_v),
        }

    if mode == "quad_cinema_contact_reel":
        pw = int(round(width * 1.08))
        ph = int(round(height * 1.08))
        panel0 = _fit_focal_cover(raw_primary, pw, ph, focal_uv=(fx_u, fy_v), face_boxes=primary_faces)
        panels: list[Image.Image] = [panel0]
        comp_idx = 0
        for slot in range(1, 4):
            if comp_idx < len(companions):
                c_faces = _detect_pil_face_boxes_norm(companions[comp_idx])
                panels.append(_fit_focal_cover(companions[comp_idx], pw, ph, focal_uv=(0.5, 0.36), face_boxes=c_faces))
                comp_idx += 1
            else:
                panels.append(_extract_salient_detail_variant(raw_primary, pw, ph, focal_uv=(fx_u, fy_v), variant_idx=slot - 1))
        return {
            "kind": mode,
            "panels_rgb": panels,
            "focal_uv": (fx_u, fy_v),
        }

    # telephoto_rack_dolly (1.85:1 flat cinema framing + radial lens bokeh)
    bw = int(round(width * 1.16))
    bh = int(round(height * 1.16))
    sharp = _fit_focal_cover(raw_primary, bw, bh, focal_uv=(fx_u, fy_v), face_boxes=primary_faces)
    creamy_blur = sharp.filter(ImageFilter.GaussianBlur(radius=max(4.5, 16.0 * sf)))
    halation = _extract_highlight_halation_img(
        sharp, threshold=0.76, blur_radius=max(4.0, 14.0 * sf), tint_rgb=(1.12, 0.96, 0.78)
    )
    bar_h = max(0, int(round((height - width / 1.85) * 0.5)))
    return {
        "kind": "telephoto_rack_dolly",
        "sharp_rgb": sharp,
        "creamy_rgb": creamy_blur,
        "halation_rgb": halation,
        "bar_h": bar_h,
        "focal_uv": (min(0.66, max(0.34, fx_u)), min(0.64, max(0.30, fy_v))),
    }


# ==============================================================================
# 3. CPU NUMPY REFERENCE RENDERER
# ==============================================================================


def render_cinema_effect_cpu(
    assets: dict[str, Any],
    width: int,
    height: int,
    t_norm: float,
    eased: float,
    duration: float = 3.0,
    fps: int = 30,
) -> Image.Image:
    """Render one frame of any pure-cinema mode on CPU (float32 NumPy reference)."""
    kind = assets["kind"]
    sf = width / 1920.0
    t_c = min(1.0, max(0.0, float(t_norm)))

    if kind == "anamorphic_lens_breathe":
        fx_u, fy_v = assets["focal_uv"]
        sharp_np = np.asarray(assets["sharp_rgb"], dtype=np.float32)
        anamo_np = np.asarray(assets["anamo_rgb"], dtype=np.float32)
        flare_np = np.asarray(assets["flare_rgb"], dtype=np.float32)
        bar_h = int(assets["bar_h"])

        p_focus = min(1.0, t_c / 0.44)
        sm_focus = p_focus * p_focus * (3.0 - 2.0 * p_focus)
        blur_w = float((1.0 - sm_focus) ** 1.55)
        zx = 1.075 - 0.055 * eased
        zy = 1.055 - 0.045 * eased
        cx = 0.5 + (fx_u - 0.5) * 0.06 * eased
        cy = 0.5 + (fy_v - 0.5) * 0.06 * eased

        s_samp = _sample_aniso_bg_np(sharp_np, width, height, zx, zy, cx, cy)
        if blur_w > 1e-4:
            a_samp = _sample_aniso_bg_np(anamo_np, width, height, zx, zy, cx, cy)
            out = s_samp * (1.0 - blur_w) + a_samp * blur_w
        else:
            out = s_samp

        flare_w = 0.08 + 0.22 * math.sin(math.pi * min(1.0, t_c / 0.62))
        screen = 255.0 - ((255.0 - out) * (255.0 - flare_np)) / 255.0
        out = out * (1.0 - flare_w) + screen * flare_w

        if bar_h > 0:
            out[:bar_h, :, :] = 0.0
            out[height - bar_h :, :, :] = 0.0
            # Whisper-clean 1px silver-graphite cinema gate hairline
            if bar_h < height // 2 - 2:
                out[bar_h, :, :] = out[bar_h, :, :] * 0.68 + np.array([156.0, 154.0, 160.0], dtype=np.float32) * 0.32
                out[height - bar_h - 1, :, :] = out[height - bar_h - 1, :, :] * 0.68 + np.array([156.0, 154.0, 160.0], dtype=np.float32) * 0.32
        return Image.fromarray(np.clip(out, 0.0, 255.0).astype(np.uint8), mode="RGB")

    if kind == "cinema_shutter_whip":
        fx_u, fy_v = assets["focal_uv"]
        sharp_np = np.asarray(assets["sharp_rgb"], dtype=np.float32)
        heavy_np = np.asarray(assets["whip_heavy_rgb"], dtype=np.float32)
        med_np = np.asarray(assets["whip_med_rgb"], dtype=np.float32)
        vig = assets["vig_mask"][..., None]

        if t_c < 0.38:
            rem = 1.0 - t_c / 0.38
            vel = rem ** 1.75
            zoom = 1.18 + 0.02 * (1.0 - rem)
            cx = 0.50 - 0.068 * (rem ** 2.6) + (fx_u - 0.5) * 0.03 * (1.0 - rem)
        else:
            vel = 0.0
            p_hold = (t_c - 0.38) / 0.62
            e_hold = p_hold * p_hold * (3.0 - 2.0 * p_hold)
            zoom = 1.20 + 0.055 * e_hold
            cx = 0.50 + (fx_u - 0.5) * 0.04 * (0.5 + 0.5 * e_hold)
        cy = 0.50 + (fy_v - 0.5) * 0.04 * eased

        s_samp = _sample_cropped_bg_np(sharp_np, width, height, zoom, cx, cy)
        if vel <= 1e-4:
            out = s_samp
        elif vel < 0.45:
            w_m = vel / 0.45
            m_samp = _sample_cropped_bg_np(med_np, width, height, zoom, cx, cy)
            out = s_samp * (1.0 - w_m) + m_samp * w_m
        else:
            w_h = min(1.0, (vel - 0.45) / 0.55)
            m_samp = _sample_cropped_bg_np(med_np, width, height, zoom, cx, cy)
            h_samp = _sample_cropped_bg_np(heavy_np, width, height, zoom, cx, cy)
            out = m_samp * (1.0 - w_h) + h_samp * w_h

        out = out * vig
        return Image.fromarray(np.clip(out, 0.0, 255.0).astype(np.uint8), mode="RGB")

    if kind == "golden_projector_burn":
        fx_u, fy_v = assets["focal_uv"]
        sharp_np = np.asarray(assets["sharp_rgb"], dtype=np.float32)
        halo_np = np.asarray(assets["halation_rgb"], dtype=np.float32)
        burn_np = np.asarray(assets["burn_map_rgb"], dtype=np.float32)

        zoom = 1.02 + 0.055 * eased
        # Whisper-subtle 24fps film gate micro-weave (<= 0.0005 normalized)
        weave_x = 0.00045 * math.sin(t_c * math.pi * 6.0)
        weave_y = 0.00035 * math.cos(t_c * math.pi * 4.5)
        cx = 0.50 + (fx_u - 0.5) * 0.05 * eased + weave_x
        cy = 0.50 + (fy_v - 0.5) * 0.05 * eased + weave_y

        base = _sample_cropped_bg_np(sharp_np, width, height, zoom, cx, cy)
        halo = _sample_cropped_bg_np(halo_np, width, height, zoom, cx, cy)
        halo_screen = 255.0 - ((255.0 - base) * (255.0 - halo)) / 255.0
        out = base * 0.89 + halo_screen * 0.11

        # Film splice light-burn bloom opening right at clip start and settling cleanly by t=0.48
        if t_c < 0.48:
            burn_env = math.exp(-(((t_c - 0.08) / 0.145) ** 2))
            fade_tail = 1.0 - max(0.0, (t_c - 0.34) / 0.14)
            burn_w = min(1.0, burn_env * fade_tail * 0.96)
            exp_swell = 1.0 + 0.22 * math.exp(-t_c * 7.0)
            out = np.clip(out * exp_swell, 0.0, 255.0)
            burn_scaled = burn_np * burn_w
            out = 255.0 - ((255.0 - out) * (255.0 - burn_scaled)) / 255.0

        return Image.fromarray(np.clip(out, 0.0, 255.0).astype(np.uint8), mode="RGB")

    if kind == "widescreen_diptych_story":
        left_np = np.asarray(assets["left_rgb"], dtype=np.float32)
        right_np = np.asarray(assets["right_rgb"], dtype=np.float32)
        bar_h = int(assets["bar_h"])
        active_h = int(assets["active_h"])

        # Smooth architectural split line glide using assets ratio (60/40 classic or 50/50 twin-portrait)
        split_s = float(assets.get("split_ratio_start", 0.585))
        split_d = float(assets.get("split_ratio_delta", 0.020))
        split_x = width * (split_s + split_d * eased)
        gutter_half = max(2.0, 2.5 * sf)
        xs = np.arange(width, dtype=np.float32)
        oy = (np.arange(active_h, dtype=np.float32) + 0.5) / float(active_h)

        # Sample Left panel cleanly inside [0 .. split_x]
        l_sh, l_sw = left_np.shape[0], left_np.shape[1]
        l_zoom, l_cx, l_cy = 1.01 + 0.06 * eased, 0.485 + 0.03 * eased, 0.50
        l_cw, l_ch = min(float(l_sw), float(l_sw) / l_zoom), min(float(l_sh), float(l_sh) / l_zoom)
        lx0 = min(max(0.0, l_cx * l_sw - l_cw * 0.5), l_sw - l_cw)
        ly0 = min(max(0.0, l_cy * l_sh - l_ch * 0.5), l_sh - l_ch)
        ox_l = np.clip((xs + 0.5) / max(1.0, split_x), 0.0, 1.0)
        gx_l = np.broadcast_to(((2.0 / float(l_sw)) * (lx0 + ox_l * l_cw) - 1.0)[None, :], (active_h, width))
        gy_l = np.broadcast_to(((2.0 / float(l_sh)) * (ly0 + oy * l_ch) - 1.0)[:, None], (active_h, width))
        l_samp = bilinear_sample_np(left_np, gx_l, gy_l)

        # Sample Right panel cleanly inside [split_x .. width]
        r_sh, r_sw = right_np.shape[0], right_np.shape[1]
        r_zoom, r_cx, r_cy = 1.07 - 0.05 * eased, 0.515 - 0.03 * eased, 0.52 - 0.04 * eased
        r_cw, r_ch = min(float(r_sw), float(r_sw) / r_zoom), min(float(r_sh), float(r_sh) / r_zoom)
        rx0 = min(max(0.0, r_cx * r_sw - r_cw * 0.5), r_sw - r_cw)
        ry0 = min(max(0.0, r_cy * r_sh - r_ch * 0.5), r_sh - r_ch)
        ox_r = np.clip((xs - split_x + 0.5) / max(1.0, float(width) - split_x), 0.0, 1.0)
        gx_r = np.broadcast_to(((2.0 / float(r_sw)) * (rx0 + ox_r * r_cw) - 1.0)[None, :], (active_h, width))
        gy_r = np.broadcast_to(((2.0 / float(r_sh)) * (ry0 + oy * r_ch) - 1.0)[:, None], (active_h, width))
        r_samp = bilinear_sample_np(right_np, gx_r, gy_r)

        xx = xs[None, :, None]
        dist_split = np.abs(xx - split_x)
        gutter_mask = 1.0 - _smoothstep_np(gutter_half - 0.8, gutter_half + 0.8, dist_split)
        is_right = _smoothstep_np(split_x - 0.6, split_x + 0.6, xx)

        active = l_samp * (1.0 - is_right) + r_samp * is_right
        gutter_col = np.array([12.0, 13.0, 16.0], dtype=np.float32).reshape(1, 1, 3)
        active = active * (1.0 - gutter_mask) + gutter_col * gutter_mask

        # Crisp subtle warm-graphite 1px border flanking gutter
        hl = np.exp(-(((dist_split - (gutter_half + 0.8 * sf)) / max(0.6, 0.75 * sf)) ** 2))
        active = active * (1.0 - 0.35 * hl) + np.array([164.0, 162.0, 168.0], dtype=np.float32).reshape(1, 1, 3) * (0.35 * hl)

        out = np.zeros((height, width, 3), dtype=np.float32)
        out[bar_h : bar_h + active_h, :, :] = active
        if bar_h > 0 and bar_h < height // 2 - 2:
            line_col = np.array([140.0, 138.0, 145.0], dtype=np.float32)
            out[bar_h, :, :] = out[bar_h, :, :] * 0.72 + line_col * 0.28
            out[bar_h + active_h - 1, :, :] = out[bar_h + active_h - 1, :, :] * 0.72 + line_col * 0.28
        return Image.fromarray(np.clip(out, 0.0, 255.0).astype(np.uint8), mode="RGB")

    if kind == "noir_chiaroscuro_sweep":
        fx_u, fy_v = assets["focal_uv"]
        sharp_np = np.asarray(assets["sharp_rgb"], dtype=np.float32)
        bloom_np = np.asarray(assets["bloom_rgb"], dtype=np.float32)

        zoom = 1.015 + 0.055 * eased
        cx = 0.50 + (fx_u - 0.5) * 0.05 * eased
        cy = 0.50 + (fy_v - 0.5) * 0.05 * eased
        base = _sample_cropped_bg_np(sharp_np, width, height, zoom, cx, cy)
        bloom = _sample_cropped_bg_np(bloom_np, width, height, zoom, cx, cy)

        yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
        nx = (xx / max(1.0, float(width - 1))) - 0.5
        ny = (yy / max(1.0, float(height - 1))) - 0.5
        ca, sa = math.cos(math.radians(36.0)), math.sin(math.radians(36.0))
        s_coord = nx * ca + ny * sa
        s_focal = (fx_u - 0.5) * ca + (fy_v - 0.5) * sa

        p_sweep = min(1.0, t_c / 0.64)
        e_sweep = p_sweep * p_sweep * (3.0 - 2.0 * p_sweep)
        s_beam = (s_focal - 0.62) + 0.62 * e_sweep
        p_open = min(1.0, max(0.0, (t_c - 0.35) / 0.65))
        e_open = p_open * p_open * (3.0 - 2.0 * p_open)
        sigma = 0.24 + 0.38 * e_open
        beam = np.exp(-0.5 * ((s_coord - s_beam) / sigma) ** 2)[..., None]

        amb_floor = 0.36 + 0.54 * e_open
        light_gain = amb_floor + (1.06 - amb_floor) * beam
        # Subtle cool shadow vs warm skylight split
        cool_tint = np.array([0.92, 0.96, 1.04], dtype=np.float32).reshape(1, 1, 3)
        warm_tint = np.array([1.04, 1.00, 0.94], dtype=np.float32).reshape(1, 1, 3)
        tint = cool_tint * (1.0 - beam) + warm_tint * beam

        lit = base * light_gain * tint + bloom * (0.14 * beam)
        # Velvety film toe lift so perimeter shadows remain rich and never crushed to (0,0,0)
        toe = 9.0 * (1.0 - beam) * (1.0 - e_open * 0.75)
        out = lit + toe
        return Image.fromarray(np.clip(out, 0.0, 255.0).astype(np.uint8), mode="RGB")

    if kind == "cinema_iris_vignette_pull":
        fx_u, fy_v = assets["focal_uv"]
        sharp_np = np.asarray(assets["sharp_rgb"], dtype=np.float32)
        dark_np = np.asarray(assets["dark_bg_rgb"], dtype=np.float32)

        zoom = 1.12 - 0.095 * eased
        cx = 0.50 + (fx_u - 0.5) * 0.06 * (1.0 - eased)
        cy = 0.50 + (fy_v - 0.5) * 0.06 * (1.0 - eased)
        fg = _sample_cropped_bg_np(sharp_np, width, height, zoom, cx, cy)
        bg = _sample_cropped_bg_np(dark_np, width, height, zoom * 0.98, cx, cy)

        yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
        dx = (xx - fx_u * width) / max(1.0, float(width) * 0.54)
        dy = (yy - fy_v * height) / max(1.0, float(width) * 0.48)
        dist = np.sqrt(dx * dx + dy * dy)[..., None]

        p_iris = min(1.0, t_c / 0.72)
        e_iris = p_iris * p_iris * (3.0 - 2.0 * p_iris)
        r_open = 0.30 + 1.12 * e_iris
        feather = 0.20 + 0.14 * e_iris
        mask = 1.0 - _smoothstep_np(r_open - feather, r_open + feather, dist)

        # Whisper warm-ivory optical aperture ring glow during expansion
        rim = np.exp(-(((dist - r_open) / max(0.04, feather * 0.5)) ** 2)) * (1.0 - e_iris) * 14.0
        out = bg * (1.0 - mask) + fg * mask + rim
        return Image.fromarray(np.clip(out, 0.0, 255.0).astype(np.uint8), mode="RGB")

    if kind == "quad_cinema_contact_reel":
        panels_np = [np.asarray(im, dtype=np.float32) for im in assets["panels_rgb"]]
        sh, sw = panels_np[0].shape[0], panels_np[0].shape[1]

        # Camera over [0..2] x [0..2] 2x2 storyboard where Quadrant 0 (hero) is [0..1] x [0..1]
        if t_c <= 0.18:
            p0 = t_c / 0.18
            e0 = p0 * p0 * (3.0 - 2.0 * p0)
            view_s = 2.00 - 0.05 * e0
            vcx, vcy = 1.00 - 0.012 * e0, 1.00 - 0.012 * e0
            dim_other = 0.64 - 0.08 * e0
        elif t_c <= 0.72:
            p1 = (t_c - 0.18) / 0.54
            e1 = p1 * p1 * p1 * (p1 * (p1 * 6.0 - 15.0) + 10.0)
            view_s = 1.95 - 0.95 * e1
            vcx = 0.988 - 0.488 * e1
            vcy = 0.988 - 0.488 * e1
            dim_other = 0.56 - 0.24 * e1
        else:
            p2 = (t_c - 0.72) / 0.28
            e2 = p2 * p2 * (3.0 - 2.0 * p2)
            view_s = 1.00 - 0.05 * e2
            vcx, vcy = 0.50, 0.50
            dim_other = 0.32

        wx = (vcx - 0.5 * view_s) + ((np.arange(width, dtype=np.float32) + 0.5) / float(width)) * view_s
        wy = (vcy - 0.5 * view_s) + ((np.arange(height, dtype=np.float32) + 0.5) / float(height)) * view_s
        wx_2d = np.broadcast_to(wx[None, :], (height, width))
        wy_2d = np.broadcast_to(wy[:, None], (height, width))

        col_idx = (wx_2d >= 1.0).astype(np.int32)
        row_idx = (wy_2d >= 1.0).astype(np.int32)
        q_idx = row_idx * 2 + col_idx

        lu = wx_2d - col_idx.astype(np.float32)
        lv = wy_2d - row_idx.astype(np.float32)
        # Center-crop inner 1.08x texture smoothly with subtle internal parallax inside supporting cards
        gx = (2.0 / float(sw)) * ((0.04 + 0.92 * lu) * sw) - 1.0
        gy = (2.0 / float(sh)) * ((0.04 + 0.92 * lv) * sh) - 1.0

        out = np.zeros((height, width, 3), dtype=np.float32)
        for qi in range(4):
            m = (q_idx == qi)[..., None]
            if np.any(m):
                sampled = bilinear_sample_np(panels_np[qi], gx, gy)
                if qi > 0:
                    sampled = sampled * dim_other
                out = np.where(m, sampled, out)

        # Obsidian cinema gutters between quadrants [wx=1] & [wy=1] (fade gracefully once hero fills screen)
        if view_s > 1.005:
            gutter_w = 0.008 * view_s
            dx_g = np.abs(wx_2d - 1.0)
            dy_g = np.abs(wy_2d - 1.0)
            g_x = 1.0 - _smoothstep_np(gutter_w * 0.7, gutter_w * 1.15, dx_g)
            g_y = 1.0 - _smoothstep_np(gutter_w * 0.7, gutter_w * 1.15, dy_g)
            g_mask = np.maximum(g_x, g_y)[..., None]
            gutter_col = np.array([14.0, 15.0, 19.0], dtype=np.float32).reshape(1, 1, 3)
            out = out * (1.0 - g_mask) + gutter_col * g_mask

        return Image.fromarray(np.clip(out, 0.0, 255.0).astype(np.uint8), mode="RGB")

    # telephoto_rack_dolly
    fx_u, fy_v = assets["focal_uv"]
    sharp_np = np.asarray(assets["sharp_rgb"], dtype=np.float32)
    creamy_np = np.asarray(assets["creamy_rgb"], dtype=np.float32)
    halo_np = np.asarray(assets["halation_rgb"], dtype=np.float32)
    bar_h = int(assets["bar_h"])

    zoom = 1.01 + 0.115 * eased
    cx = 0.50 + (fx_u - 0.5) * 0.08 * eased
    cy = 0.50 + (fy_v - 0.5) * 0.08 * eased

    fg = _sample_cropped_bg_np(sharp_np, width, height, zoom, cx, cy)
    bg_soft = _sample_cropped_bg_np(creamy_np, width, height, zoom, cx, cy)
    halo = _sample_cropped_bg_np(halo_np, width, height, zoom, cx, cy)

    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
    dist = np.sqrt(((xx - fx_u * width) / float(width)) ** 2 + ((yy - fy_v * height) / float(width)) ** 2)[..., None]
    periph_blur = 0.56 * _smoothstep_np(0.20, 0.58, dist)
    rack_global = 0.52 * (1.0 - _smoothstep_np(0.0, 0.28, t_c))
    blur_w = np.clip(np.maximum(periph_blur, rack_global), 0.0, 0.72)
    out = fg * (1.0 - blur_w) + bg_soft * blur_w

    halo_screen = 255.0 - ((255.0 - out) * (255.0 - halo)) / 255.0
    out = out * 0.91 + halo_screen * 0.09

    # Whisper lens corner rolloff
    u = (xx / max(1.0, float(width - 1))) * 2.0 - 1.0
    v = (yy / max(1.0, float(height - 1))) * 2.0 - 1.0
    vig = np.clip(1.0 - 0.11 * np.clip(u * u * 0.8 + v * v - 0.55, 0.0, 1.2), 0.88, 1.0)[..., None]
    out = out * vig

    if bar_h > 0:
        out[:bar_h, :, :] = 0.0
        out[height - bar_h :, :, :] = 0.0
        if bar_h < height // 2 - 2:
            line_col = np.array([138.0, 136.0, 142.0], dtype=np.float32)
            out[bar_h, :, :] = out[bar_h, :, :] * 0.72 + line_col * 0.28
            out[height - bar_h - 1, :, :] = out[height - bar_h - 1, :, :] * 0.72 + line_col * 0.28
    return Image.fromarray(np.clip(out, 0.0, 255.0).astype(np.uint8), mode="RGB")


# ==============================================================================
# 4. CUDA / MPS GPU TEXTURE UPLOAD & BATCH RENDERER (FP32 MATH -> WORK_DTYPE)
# ==============================================================================


def upload_cinema_effect_textures_gpu(
    assets: dict[str, Any],
    width: int,
    height: int,
    device: Any,
    pil_to_tensor_fn: Callable[[Image.Image, str], Any],
) -> dict[str, Any]:
    """Upload precomputed cinema effect textures onto CUDA/MPS device."""
    kind = assets["kind"]
    tex: dict[str, Any] = {}
    if kind == "anamorphic_lens_breathe":
        tex["cin_sharp"] = pil_to_tensor_fn(assets["sharp_rgb"], "RGB")
        tex["cin_anamo"] = pil_to_tensor_fn(assets["anamo_rgb"], "RGB")
        tex["cin_flare"] = pil_to_tensor_fn(assets["flare_rgb"], "RGB")
    elif kind == "cinema_shutter_whip":
        tex["cin_sharp"] = pil_to_tensor_fn(assets["sharp_rgb"], "RGB")
        tex["cin_whip_heavy"] = pil_to_tensor_fn(assets["whip_heavy_rgb"], "RGB")
        tex["cin_whip_med"] = pil_to_tensor_fn(assets["whip_med_rgb"], "RGB")
        tex["cin_vig"] = torch.from_numpy(np.ascontiguousarray(assets["vig_mask"])).to(
            device=device, dtype=torch.float32
        ).view(1, 1, height, width)
    elif kind == "golden_projector_burn":
        tex["cin_sharp"] = pil_to_tensor_fn(assets["sharp_rgb"], "RGB")
        tex["cin_halo"] = pil_to_tensor_fn(assets["halation_rgb"], "RGB")
        tex["cin_burn"] = pil_to_tensor_fn(assets["burn_map_rgb"], "RGB")
    elif kind == "widescreen_diptych_story":
        tex["cin_left"] = pil_to_tensor_fn(assets["left_rgb"], "RGB")
        tex["cin_right"] = pil_to_tensor_fn(assets["right_rgb"], "RGB")
    elif kind == "noir_chiaroscuro_sweep":
        tex["cin_sharp"] = pil_to_tensor_fn(assets["sharp_rgb"], "RGB")
        tex["cin_bloom"] = pil_to_tensor_fn(assets["bloom_rgb"], "RGB")
    elif kind == "cinema_iris_vignette_pull":
        tex["cin_sharp"] = pil_to_tensor_fn(assets["sharp_rgb"], "RGB")
        tex["cin_dark_bg"] = pil_to_tensor_fn(assets["dark_bg_rgb"], "RGB")
    elif kind == "quad_cinema_contact_reel":
        tex["cin_panels"] = [pil_to_tensor_fn(im, "RGB") for im in assets["panels_rgb"]]
    else:
        tex["cin_sharp"] = pil_to_tensor_fn(assets["sharp_rgb"], "RGB")
        tex["cin_creamy"] = pil_to_tensor_fn(assets["creamy_rgb"], "RGB")
        tex["cin_halo"] = pil_to_tensor_fn(assets["halation_rgb"], "RGB")
    return tex


def render_cinema_effect_gpu(
    assets: dict[str, Any],
    tex: dict[str, Any],
    width: int,
    height: int,
    t_norms: list[float],
    eased_list: list[float],
    device: Any,
    work_dtype: Any,
    duration: float = 3.0,
    fps: int = 30,
) -> Any:
    """Batch-render cinema frames on CUDA/MPS -> `(B, 3, H, W)` in `work_dtype` matching CPU `< 2.0 MAE`."""
    kind = assets["kind"]
    sf = width / 1920.0
    batch_n = len(t_norms)
    out = torch.empty((batch_n, 3, height, width), device=device, dtype=work_dtype)

    yy = torch.arange(height, device=device, dtype=torch.float32).view(1, 1, height, 1)
    xx = torch.arange(width, device=device, dtype=torch.float32).view(1, 1, 1, width)

    for b, (t_norm, eased) in enumerate(zip(t_norms, eased_list)):
        t_c = min(1.0, max(0.0, float(t_norm)))

        if kind == "anamorphic_lens_breathe":
            fx_u, fy_v = assets["focal_uv"]
            bar_h = int(assets["bar_h"])
            p_focus = min(1.0, t_c / 0.44)
            sm_focus = p_focus * p_focus * (3.0 - 2.0 * p_focus)
            blur_w = float((1.0 - sm_focus) ** 1.55)
            zx = 1.075 - 0.055 * eased
            zy = 1.055 - 0.045 * eased
            cx = 0.5 + (fx_u - 0.5) * 0.06 * eased
            cy = 0.5 + (fy_v - 0.5) * 0.06 * eased

            s_samp = _sample_aniso_bg_gpu(tex["cin_sharp"], width, height, zx, zy, cx, cy, device)
            if blur_w > 1e-4:
                a_samp = _sample_aniso_bg_gpu(tex["cin_anamo"], width, height, zx, zy, cx, cy, device)
                canvas = s_samp * (1.0 - blur_w) + a_samp * blur_w
            else:
                canvas = s_samp

            flare_w = 0.08 + 0.22 * math.sin(math.pi * min(1.0, t_c / 0.62))
            flare_t = tex["cin_flare"].float()
            screen = 255.0 - ((255.0 - canvas) * (255.0 - flare_t)) / 255.0
            canvas = canvas * (1.0 - flare_w) + screen * flare_w

            if bar_h > 0:
                canvas[:, :, :bar_h, :] = 0.0
                canvas[:, :, height - bar_h :, :] = 0.0
                if bar_h < height // 2 - 2:
                    hl_col = torch.tensor([156.0, 154.0, 160.0], device=device, dtype=torch.float32).view(1, 3, 1)
                    canvas[:, :, bar_h, :] = canvas[:, :, bar_h, :] * 0.68 + hl_col * 0.32
                    canvas[:, :, height - bar_h - 1, :] = canvas[:, :, height - bar_h - 1, :] * 0.68 + hl_col * 0.32
            out[b : b + 1] = canvas.clamp(0.0, 255.0).to(dtype=work_dtype)
            continue

        if kind == "cinema_shutter_whip":
            fx_u, fy_v = assets["focal_uv"]
            if t_c < 0.38:
                rem = 1.0 - t_c / 0.38
                vel = rem ** 1.75
                zoom = 1.18 + 0.02 * (1.0 - rem)
                cx = 0.50 - 0.068 * (rem ** 2.6) + (fx_u - 0.5) * 0.03 * (1.0 - rem)
            else:
                vel = 0.0
                p_hold = (t_c - 0.38) / 0.62
                e_hold = p_hold * p_hold * (3.0 - 2.0 * p_hold)
                zoom = 1.20 + 0.055 * e_hold
                cx = 0.50 + (fx_u - 0.5) * 0.04 * (0.5 + 0.5 * e_hold)
            cy = 0.50 + (fy_v - 0.5) * 0.04 * eased

            s_samp = _sample_cropped_bg_gpu(tex["cin_sharp"], width, height, zoom, cx, cy, device)
            if vel <= 1e-4:
                canvas = s_samp
            elif vel < 0.45:
                w_m = vel / 0.45
                m_samp = _sample_cropped_bg_gpu(tex["cin_whip_med"], width, height, zoom, cx, cy, device)
                canvas = s_samp * (1.0 - w_m) + m_samp * w_m
            else:
                w_h = min(1.0, (vel - 0.45) / 0.55)
                m_samp = _sample_cropped_bg_gpu(tex["cin_whip_med"], width, height, zoom, cx, cy, device)
                h_samp = _sample_cropped_bg_gpu(tex["cin_whip_heavy"], width, height, zoom, cx, cy, device)
                canvas = m_samp * (1.0 - w_h) + h_samp * w_h
            canvas = canvas * tex["cin_vig"]
            out[b : b + 1] = canvas.clamp(0.0, 255.0).to(dtype=work_dtype)
            continue

        if kind == "golden_projector_burn":
            fx_u, fy_v = assets["focal_uv"]
            zoom = 1.02 + 0.055 * eased
            weave_x = 0.00045 * math.sin(t_c * math.pi * 6.0)
            weave_y = 0.00035 * math.cos(t_c * math.pi * 4.5)
            cx = 0.50 + (fx_u - 0.5) * 0.05 * eased + weave_x
            cy = 0.50 + (fy_v - 0.5) * 0.05 * eased + weave_y

            base = _sample_cropped_bg_gpu(tex["cin_sharp"], width, height, zoom, cx, cy, device)
            halo = _sample_cropped_bg_gpu(tex["cin_halo"], width, height, zoom, cx, cy, device)
            halo_screen = 255.0 - ((255.0 - base) * (255.0 - halo)) / 255.0
            canvas = base * 0.89 + halo_screen * 0.11

            if t_c < 0.48:
                burn_env = math.exp(-(((t_c - 0.08) / 0.145) ** 2))
                fade_tail = 1.0 - max(0.0, (t_c - 0.34) / 0.14)
                burn_w = min(1.0, burn_env * fade_tail * 0.96)
                exp_swell = 1.0 + 0.22 * math.exp(-t_c * 7.0)
                canvas = (canvas * exp_swell).clamp(0.0, 255.0)
                burn_scaled = tex["cin_burn"].float() * burn_w
                canvas = 255.0 - ((255.0 - canvas) * (255.0 - burn_scaled)) / 255.0
            out[b : b + 1] = canvas.clamp(0.0, 255.0).to(dtype=work_dtype)
            continue

        if kind == "widescreen_diptych_story":
            bar_h = int(assets["bar_h"])
            active_h = int(assets["active_h"])
            split_s = float(assets.get("split_ratio_start", 0.585))
            split_d = float(assets.get("split_ratio_delta", 0.020))
            split_x = width * (split_s + split_d * eased)
            gutter_half = max(2.0, 2.5 * sf)
            xs_row = xx.view(width)
            oy_col = (torch.arange(active_h, device=device, dtype=torch.float32) + 0.5) / float(active_h)

            # Left panel exact sub-panel grid_sample
            lt = tex["cin_left"]
            _, _, l_sh, l_sw = lt.shape
            l_zoom, l_cx, l_cy = 1.01 + 0.06 * eased, 0.485 + 0.03 * eased, 0.50
            l_cw, l_ch = min(float(l_sw), float(l_sw) / l_zoom), min(float(l_sh), float(l_sh) / l_zoom)
            lx0 = min(max(0.0, l_cx * l_sw - l_cw * 0.5), l_sw - l_cw)
            ly0 = min(max(0.0, l_cy * l_sh - l_ch * 0.5), l_sh - l_ch)
            ox_l = ((xs_row + 0.5) / max(1.0, split_x)).clamp(0.0, 1.0)
            gx_l = ((2.0 / float(l_sw)) * (lx0 + ox_l * l_cw) - 1.0).view(1, 1, width).expand(1, active_h, width)
            gy_l = ((2.0 / float(l_sh)) * (ly0 + oy_col * l_ch) - 1.0).view(1, active_h, 1).expand(1, active_h, width)
            l_samp = F.grid_sample(lt.float(), torch.stack((gx_l, gy_l), dim=-1), mode="bilinear", padding_mode="zeros", align_corners=False)

            # Right panel exact sub-panel grid_sample
            rt = tex["cin_right"]
            _, _, r_sh, r_sw = rt.shape
            r_zoom, r_cx, r_cy = 1.07 - 0.05 * eased, 0.515 - 0.03 * eased, 0.52 - 0.04 * eased
            r_cw, r_ch = min(float(r_sw), float(r_sw) / r_zoom), min(float(r_sh), float(r_sh) / r_zoom)
            rx0 = min(max(0.0, r_cx * r_sw - r_cw * 0.5), r_sw - r_cw)
            ry0 = min(max(0.0, r_cy * r_sh - r_ch * 0.5), r_sh - r_ch)
            ox_r = ((xs_row - split_x + 0.5) / max(1.0, float(width) - split_x)).clamp(0.0, 1.0)
            gx_r = ((2.0 / float(r_sw)) * (rx0 + ox_r * r_cw) - 1.0).view(1, 1, width).expand(1, active_h, width)
            gy_r = ((2.0 / float(r_sh)) * (ry0 + oy_col * r_ch) - 1.0).view(1, active_h, 1).expand(1, active_h, width)
            r_samp = F.grid_sample(rt.float(), torch.stack((gx_r, gy_r), dim=-1), mode="bilinear", padding_mode="zeros", align_corners=False)

            x_row = xx.view(1, 1, 1, width)
            dist_split = (x_row - split_x).abs()
            gutter_mask = 1.0 - _smoothstep_torch(gutter_half - 0.8, gutter_half + 0.8, dist_split)
            is_right = _smoothstep_torch(split_x - 0.6, split_x + 0.6, x_row)

            active = l_samp * (1.0 - is_right) + r_samp * is_right
            gutter_col = torch.tensor([12.0, 13.0, 16.0], device=device, dtype=torch.float32).view(1, 3, 1, 1)
            active = active * (1.0 - gutter_mask) + gutter_col * gutter_mask

            hl = torch.exp(-(((dist_split - (gutter_half + 0.8 * sf)) / max(0.6, 0.75 * sf)) ** 2))
            hl_col = torch.tensor([164.0, 162.0, 168.0], device=device, dtype=torch.float32).view(1, 3, 1, 1)
            active = active * (1.0 - 0.35 * hl) + hl_col * (0.35 * hl)

            canvas = torch.zeros((1, 3, height, width), device=device, dtype=torch.float32)
            canvas[:, :, bar_h : bar_h + active_h, :] = active
            if bar_h > 0 and bar_h < height // 2 - 2:
                line_col = torch.tensor([140.0, 138.0, 145.0], device=device, dtype=torch.float32).view(1, 3, 1)
                canvas[:, :, bar_h, :] = canvas[:, :, bar_h, :] * 0.72 + line_col * 0.28
                canvas[:, :, bar_h + active_h - 1, :] = canvas[:, :, bar_h + active_h - 1, :] * 0.72 + line_col * 0.28
            out[b : b + 1] = canvas.clamp(0.0, 255.0).to(dtype=work_dtype)
            continue

        if kind == "noir_chiaroscuro_sweep":
            fx_u, fy_v = assets["focal_uv"]
            zoom = 1.015 + 0.055 * eased
            cx = 0.50 + (fx_u - 0.5) * 0.05 * eased
            cy = 0.50 + (fy_v - 0.5) * 0.05 * eased
            base = _sample_cropped_bg_gpu(tex["cin_sharp"], width, height, zoom, cx, cy, device)
            bloom = _sample_cropped_bg_gpu(tex["cin_bloom"], width, height, zoom, cx, cy, device)

            nx = (xx / max(1.0, float(width - 1))) - 0.5
            ny = (yy / max(1.0, float(height - 1))) - 0.5
            ca, sa = math.cos(math.radians(36.0)), math.sin(math.radians(36.0))
            s_coord = nx * ca + ny * sa
            s_focal = (fx_u - 0.5) * ca + (fy_v - 0.5) * sa

            p_sweep = min(1.0, t_c / 0.64)
            e_sweep = p_sweep * p_sweep * (3.0 - 2.0 * p_sweep)
            s_beam = (s_focal - 0.62) + 0.62 * e_sweep
            p_open = min(1.0, max(0.0, (t_c - 0.35) / 0.65))
            e_open = p_open * p_open * (3.0 - 2.0 * p_open)
            sigma = 0.24 + 0.38 * e_open
            beam = torch.exp(-0.5 * ((s_coord - s_beam) / sigma) ** 2)

            amb_floor = 0.36 + 0.54 * e_open
            light_gain = amb_floor + (1.06 - amb_floor) * beam
            cool_tint = torch.tensor([0.92, 0.96, 1.04], device=device, dtype=torch.float32).view(1, 3, 1, 1)
            warm_tint = torch.tensor([1.04, 1.00, 0.94], device=device, dtype=torch.float32).view(1, 3, 1, 1)
            tint = cool_tint * (1.0 - beam) + warm_tint * beam

            toe = 9.0 * (1.0 - beam) * (1.0 - e_open * 0.75)
            canvas = base * light_gain * tint + bloom * (0.14 * beam) + toe
            out[b : b + 1] = canvas.clamp(0.0, 255.0).to(dtype=work_dtype)
            continue

        if kind == "cinema_iris_vignette_pull":
            fx_u, fy_v = assets["focal_uv"]
            zoom = 1.12 - 0.095 * eased
            cx = 0.50 + (fx_u - 0.5) * 0.06 * (1.0 - eased)
            cy = 0.50 + (fy_v - 0.5) * 0.06 * (1.0 - eased)
            fg = _sample_cropped_bg_gpu(tex["cin_sharp"], width, height, zoom, cx, cy, device)
            bg = _sample_cropped_bg_gpu(tex["cin_dark_bg"], width, height, zoom * 0.98, cx, cy, device)

            dx = (xx - fx_u * width) / max(1.0, float(width) * 0.54)
            dy = (yy - fy_v * height) / max(1.0, float(width) * 0.48)
            dist = torch.sqrt(dx * dx + dy * dy)

            p_iris = min(1.0, t_c / 0.72)
            e_iris = p_iris * p_iris * (3.0 - 2.0 * p_iris)
            r_open = 0.30 + 1.12 * e_iris
            feather = 0.20 + 0.14 * e_iris
            mask = 1.0 - _smoothstep_torch(r_open - feather, r_open + feather, dist)
            rim = torch.exp(-(((dist - r_open) / max(0.04, feather * 0.5)) ** 2)) * (1.0 - e_iris) * 14.0
            canvas = bg * (1.0 - mask) + fg * mask + rim
            out[b : b + 1] = canvas.clamp(0.0, 255.0).to(dtype=work_dtype)
            continue

        if kind == "quad_cinema_contact_reel":
            panels_t = tex["cin_panels"]
            _, _, sh, sw = panels_t[0].shape
            if t_c <= 0.18:
                p0 = t_c / 0.18
                e0 = p0 * p0 * (3.0 - 2.0 * p0)
                view_s = 2.00 - 0.05 * e0
                vcx, vcy = 1.00 - 0.012 * e0, 1.00 - 0.012 * e0
                dim_other = 0.64 - 0.08 * e0
            elif t_c <= 0.72:
                p1 = (t_c - 0.18) / 0.54
                e1 = p1 * p1 * p1 * (p1 * (p1 * 6.0 - 15.0) + 10.0)
                view_s = 1.95 - 0.95 * e1
                vcx = 0.988 - 0.488 * e1
                vcy = 0.988 - 0.488 * e1
                dim_other = 0.56 - 0.24 * e1
            else:
                p2 = (t_c - 0.72) / 0.28
                e2 = p2 * p2 * (3.0 - 2.0 * p2)
                view_s = 1.00 - 0.05 * e2
                vcx, vcy = 0.50, 0.50
                dim_other = 0.32

            wx = ((vcx - 0.5 * view_s) + ((xx + 0.5) / float(width)) * view_s).expand(1, 1, height, width)
            wy = ((vcy - 0.5 * view_s) + ((yy + 0.5) / float(height)) * view_s).expand(1, 1, height, width)
            col_idx = (wx >= 1.0).to(dtype=torch.int64)
            row_idx = (wy >= 1.0).to(dtype=torch.int64)
            q_idx = row_idx * 2 + col_idx

            lu = wx - col_idx.to(dtype=torch.float32)
            lv = wy - row_idx.to(dtype=torch.float32)
            gx = (2.0 / float(sw)) * ((0.04 + 0.92 * lu) * sw) - 1.0
            gy = (2.0 / float(sh)) * ((0.04 + 0.92 * lv) * sh) - 1.0
            grid = torch.stack((gx.squeeze(1), gy.squeeze(1)), dim=-1)

            canvas = torch.zeros((1, 3, height, width), device=device, dtype=torch.float32)
            for qi in range(4):
                m = q_idx == qi
                if bool(m.any()):
                    sampled = F.grid_sample(
                        panels_t[qi].float(), grid, mode="bilinear", padding_mode="zeros", align_corners=False
                    )
                    if qi > 0:
                        sampled = sampled * dim_other
                    canvas = torch.where(m, sampled, canvas)

            if view_s > 1.005:
                gutter_w = 0.008 * view_s
                g_x = 1.0 - _smoothstep_torch(gutter_w * 0.7, gutter_w * 1.15, (wx - 1.0).abs())
                g_y = 1.0 - _smoothstep_torch(gutter_w * 0.7, gutter_w * 1.15, (wy - 1.0).abs())
                g_mask = torch.maximum(g_x, g_y)
                gutter_col = torch.tensor([14.0, 15.0, 19.0], device=device, dtype=torch.float32).view(1, 3, 1, 1)
                canvas = canvas * (1.0 - g_mask) + gutter_col * g_mask

            out[b : b + 1] = canvas.clamp(0.0, 255.0).to(dtype=work_dtype)
            continue

        # telephoto_rack_dolly
        fx_u, fy_v = assets["focal_uv"]
        bar_h = int(assets["bar_h"])
        zoom = 1.01 + 0.115 * eased
        cx = 0.50 + (fx_u - 0.5) * 0.08 * eased
        cy = 0.50 + (fy_v - 0.5) * 0.08 * eased

        fg = _sample_cropped_bg_gpu(tex["cin_sharp"], width, height, zoom, cx, cy, device)
        bg_soft = _sample_cropped_bg_gpu(tex["cin_creamy"], width, height, zoom, cx, cy, device)
        halo = _sample_cropped_bg_gpu(tex["cin_halo"], width, height, zoom, cx, cy, device)

        dist = torch.sqrt(((xx - fx_u * width) / float(width)) ** 2 + ((yy - fy_v * height) / float(width)) ** 2)
        periph_blur = 0.56 * _smoothstep_torch(0.20, 0.58, dist)
        rack_global = 0.52 * (1.0 - _smoothstep_torch(0.0, 0.28, torch.full_like(dist, t_c)))
        blur_w = torch.maximum(periph_blur, rack_global).clamp(0.0, 0.72)
        canvas = fg * (1.0 - blur_w) + bg_soft * blur_w

        halo_screen = 255.0 - ((255.0 - canvas) * (255.0 - halo)) / 255.0
        canvas = canvas * 0.91 + halo_screen * 0.09

        u = (xx / max(1.0, float(width - 1))) * 2.0 - 1.0
        v = (yy / max(1.0, float(height - 1))) * 2.0 - 1.0
        vig = (1.0 - 0.11 * (u * u * 0.8 + v * v - 0.55).clamp(0.0, 1.2)).clamp(0.88, 1.0)
        canvas = canvas * vig

        if bar_h > 0:
            canvas[:, :, :bar_h, :] = 0.0
            canvas[:, :, height - bar_h :, :] = 0.0
            if bar_h < height // 2 - 2:
                line_col = torch.tensor([138.0, 136.0, 142.0], device=device, dtype=torch.float32).view(1, 3, 1)
                canvas[:, :, bar_h, :] = canvas[:, :, bar_h, :] * 0.72 + line_col * 0.28
                canvas[:, :, height - bar_h - 1, :] = canvas[:, :, height - bar_h - 1, :] * 0.72 + line_col * 0.28
        out[b : b + 1] = canvas.clamp(0.0, 255.0).to(dtype=work_dtype)

    return out
