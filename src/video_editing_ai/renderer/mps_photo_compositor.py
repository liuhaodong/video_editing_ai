"""Batched GPU (NVIDIA CUDA / Apple Metal MPS) 4K photo compositor & async pipe streamer."""

from __future__ import annotations

import contextlib
import math
import queue
import threading
from typing import IO, Any, Iterator, Literal, Optional

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

from ..hardware import select_torch_device


# Serialize Metal command buffer submissions across threads to avoid PyTorch 2.2 MPS driver races.
_MPS_LOCK = threading.RLock()
_CUDA_MEM_FRACTION_SET: set[int] = set()


def _ease_in_out_cubic(t: float) -> float:
    t_c = max(0.0, min(1.0, t))
    if t_c < 0.5:
        return 4.0 * t_c * t_c * t_c
    p = 2.0 * t_c - 2.0
    return 0.5 * p * p * p + 1.0


def _ease_in_out_quintic(t: float) -> float:
    """C2-continuous quintic smootherstep (zero velocity & zero acceleration at endpoints and midpoint)."""
    t_c = max(0.0, min(1.0, t))
    return t_c * t_c * t_c * (t_c * (t_c * 6.0 - 15.0) + 10.0)


def _ease_out_cubic(t: float) -> float:
    t_c = max(0.0, min(1.0, t))
    p = 1.0 - t_c
    return 1.0 - p * p * p


def _solve_perspective_coeffs(
    dst_pts: list[tuple[float, float]],
    src_pts: list[tuple[float, float]],
) -> tuple[float, ...]:
    rows: list[list[float]] = []
    rhs: list[float] = []
    for (x, y), (u, v) in zip(dst_pts, src_pts):
        rows.append([x, y, 1.0, 0.0, 0.0, 0.0, -u * x, -u * y])
        rhs.append(u)
        rows.append([0.0, 0.0, 0.0, x, y, 1.0, -v * x, -v * y])
        rhs.append(v)
    coeffs = np.linalg.solve(np.asarray(rows, dtype=np.float64), np.asarray(rhs, dtype=np.float64))
    return tuple(float(c) for c in coeffs)


def _apply_gpu_transition_fades(
    canvas: torch.Tensor,
    frame_indices: list[int],
    duration: float,
    fps: int,
    transition_in: Any = None,
    transition_out: Any = None,
) -> torch.Tensor:
    """Apply exact RGB fade-in / fade-out transitions on GPU before HLG/YUV conversion."""
    if transition_in is None and transition_out is None:
        return canvas

    def _fade_color(t_type: str) -> tuple[float, float, float]:
        if t_type == "dip_to_white":
            return (246.0, 242.0, 232.0)  # #F6F2E8
        if t_type in ("dissolve", "crossfade"):
            return (11.0, 14.0, 20.0)  # #0B0E14
        return (0.0, 0.0, 0.0)

    def _fade_dur(t_type: str, raw_d: float) -> float:
        if t_type == "dip_to_white":
            return min(duration * 0.35, raw_d)
        if t_type in ("dissolve", "crossfade"):
            return min(duration * 0.25, raw_d, 0.26)
        return min(duration * 0.40, raw_d)

    fps_f = max(1.0, float(fps))
    in_active = (
        transition_in is not None
        and getattr(transition_in, "type", "none") not in ("none", "cut")
        and float(getattr(transition_in, "duration", 0.0) or 0.0) > 0.0
    )
    out_active = (
        transition_out is not None
        and getattr(transition_out, "type", "none") not in ("none", "cut")
        and float(getattr(transition_out, "duration", 0.0) or 0.0) > 0.0
    )
    if not in_active and not out_active:
        return canvas

    if in_active:
        in_type = str(getattr(transition_in, "type", "fade"))
        fd_in = _fade_dur(in_type, float(getattr(transition_in, "duration", 0.0)))
        if fd_in > 1e-4:
            alphas = [min(1.0, max(0.0, (fi / fps_f) / fd_in)) for fi in frame_indices]
            if any(a < 0.9999 for a in alphas):
                c_in = torch.tensor(_fade_color(in_type), device=canvas.device, dtype=canvas.dtype).view(1, 3, 1, 1)
                a_t = torch.tensor(alphas, device=canvas.device, dtype=canvas.dtype).view(len(alphas), 1, 1, 1)
                canvas = canvas * a_t + c_in * (1.0 - a_t)

    if out_active:
        out_type = str(getattr(transition_out, "type", "fade"))
        fd_out = _fade_dur(out_type, float(getattr(transition_out, "duration", 0.0)))
        st_out = max(0.0, duration - fd_out)
        if fd_out > 1e-4:
            alphas = [
                1.0 if (fi / fps_f) <= st_out else min(1.0, max(0.0, 1.0 - ((fi / fps_f) - st_out) / fd_out))
                for fi in frame_indices
            ]
            if any(a < 0.9999 for a in alphas):
                c_out = torch.tensor(_fade_color(out_type), device=canvas.device, dtype=canvas.dtype).view(1, 3, 1, 1)
                a_t = torch.tensor(alphas, device=canvas.device, dtype=canvas.dtype).view(len(alphas), 1, 1, 1)
                canvas = canvas * a_t + c_out * (1.0 - a_t)

    return canvas


_GPU_HLG_CONST_CACHE: dict[tuple[str, int], tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}


def _get_hlg_gpu_constants(device: torch.device) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return cached (M709_2020_fp16, Y2020_w_fp16, srgb_lut_1024_fp16) tensors on `device`."""
    key = (device.type, int(device.index or 0))
    cached = _GPU_HLG_CONST_CACHE.get(key)
    if cached is not None:
        return cached
    m709 = torch.tensor(
        [
            [0.6274040, 0.3292820, 0.0433136],
            [0.0690970, 0.9195400, 0.0113612],
            [0.0163916, 0.0880132, 0.8955950],
        ],
        device=device,
        dtype=torch.float16,
    ).view(3, 3, 1, 1)
    y_w = torch.tensor([0.2627, 0.6780, 0.0593], device=device, dtype=torch.float16).view(1, 3, 1, 1)
    lin_ax = torch.linspace(0.0, 1.0, 1024, device=device, dtype=torch.float32)
    srgb_lut = torch.where(
        lin_ax <= 0.04045,
        lin_ax / 12.92,
        torch.pow((lin_ax + 0.055) / 1.055, 2.4),
    ).to(torch.float16)
    cached = (m709, y_w, srgb_lut)
    _GPU_HLG_CONST_CACHE[key] = cached
    return cached


_TORCH_UINT16 = getattr(torch, "uint16", torch.int16)
_TORCH_OOM_TYPES = tuple(
    t for t in (getattr(torch, "OutOfMemoryError", None), getattr(torch.cuda, "OutOfMemoryError", None), RuntimeError) if t is not None
)


def _rgb_to_hlg_p010le_gpu(canvas: torch.Tensor, npl_nits: float = 380.0) -> torch.Tensor:
    """
    Convert `(B, 3, H, W)` sRGB [0..255] tensor directly on GPU (CUDA or Apple/AMD Metal MPS) to
    packed 10-bit BT.2020 HLG `p010le` tensor `(B, H * 3 // 2, W)` (uint16 on CUDA, bit-identical
    little-endian int16 on MPS), matching FFmpeg `zscale` (`MAE ~1.16/255`).
    """
    scale = max(100.0, min(1000.0, float(npl_nits))) / 1000.0
    if canvas.device.type in ("cuda", "mps"):
        m709, y_w, srgb_lut = _get_hlg_gpu_constants(canvas.device)
        idx = (canvas.clamp(0.0, 255.0) * (1023.0 / 255.0)).to(torch.long)
        lin = srgb_lut[idx]
        del idx
        rgb_d = F.conv2d(lin, m709 * scale).clamp_(0.0, 1.0)
        del lin
        yd = (rgb_d * y_w).sum(dim=1, keepdim=True).clamp_(min=1e-4)
        inv_ootf = torch.pow(yd.float(), -1.0 / 6.0).to(torch.float16)
        del yd
        rgb_s = rgb_d.mul_(inv_ootf).clamp_(0.0, 1.0)
        del inv_ootf
        low = torch.sqrt((rgb_s * 3.0).clamp_(min=0.0))
        hi = 0.17883277 * torch.log((rgb_s * 12.0 - 0.28466892).clamp_(min=1e-4)) + 0.55991073
        rgb_h = torch.where(rgb_s <= (1.0 / 12.0), low, hi).clamp_(0.0, 1.0)
        del rgb_s, low, hi
        y = (rgb_h * y_w).sum(dim=1)
        # Use * 64 in int32 -> int16 instead of << 6 because PyTorch 2.2 MPS lacks aten::__lshift__.Scalar
        y10 = ((y * 876.0 + 64.0).round_().clamp_(64.0, 940.0).to(torch.int32) * 64).to(torch.int16)
        uv_in = torch.stack(
            (
                (rgb_h[:, 2] - y) * (896.0 / 1.8814) + 512.0,
                (rgb_h[:, 0] - y) * (896.0 / 1.4746) + 512.0,
            ),
            dim=1,
        )
        del rgb_h, y
        uv_sub = ((F.avg_pool2d(uv_in, kernel_size=2, stride=2).round_().clamp_(64.0, 960.0).to(torch.int32)) * 64).to(torch.int16)
        del uv_in
        b_sz, h, w = y10.shape
        uv_inter = uv_sub.permute(0, 2, 3, 1).reshape(b_sz, h // 2, w)
        packed = torch.cat((y10, uv_inter), dim=1).contiguous()
        if canvas.device.type == "cuda":
            return packed.view(_TORCH_UINT16).contiguous()
        # MPS returns int16 with bit-identical little-endian 16-bit raw bytes for FFmpeg p010le pipe
        return packed

    x = canvas.float().mul_(1.0 / 255.0).clamp_(0.0, 1.0)
    # 1. IEC 61966-2-1 sRGB EOTF -> scene/display linear [0..1]
    lin_709 = torch.where(x <= 0.04045, x / 12.92, torch.pow((x + 0.055) / 1.055, 2.4))

    # 2. BT.709 -> BT.2020 linear primaries (ITU-R BT.2087)
    r7, g7, b7 = lin_709[:, 0], lin_709[:, 1], lin_709[:, 2]
    rd = ((0.6274040 * r7 + 0.3292820 * g7 + 0.0433136 * b7) * scale).clamp_(0.0, 1.0)
    gd = ((0.0690970 * r7 + 0.9195400 * g7 + 0.0113612 * b7) * scale).clamp_(0.0, 1.0)
    bd = ((0.0163916 * r7 + 0.0880132 * g7 + 0.8955950 * b7) * scale).clamp_(0.0, 1.0)

    # 3. Inverse HLG OOTF (gamma = 1.2) -> scene-referred linear
    yd = (0.2627 * rd + 0.6780 * gd + 0.0593 * bd).clamp_(min=1e-7)
    inv_ootf = torch.pow(yd, (1.0 - 1.2) / 1.2)
    rs = (rd * inv_ootf).clamp_(0.0, 1.0)
    gs = (gd * inv_ootf).clamp_(0.0, 1.0)
    bs = (bd * inv_ootf).clamp_(0.0, 1.0)

    # 4. ARIB STD-B67 / BT.2100 HLG OETF
    a_hlg = 0.17883277
    b_hlg = 0.28466892
    c_hlg = 0.55991073
    thresh = 1.0 / 12.0

    rh = torch.where(rs <= thresh, torch.sqrt(3.0 * rs), a_hlg * torch.log((12.0 * rs - b_hlg).clamp_(min=1e-7)) + c_hlg).clamp_(0.0, 1.0)
    gh = torch.where(gs <= thresh, torch.sqrt(3.0 * gs), a_hlg * torch.log((12.0 * gs - b_hlg).clamp_(min=1e-7)) + c_hlg).clamp_(0.0, 1.0)
    bh = torch.where(bs <= thresh, torch.sqrt(3.0 * bs), a_hlg * torch.log((12.0 * bs - b_hlg).clamp_(min=1e-7)) + c_hlg).clamp_(0.0, 1.0)

    # 5. BT.2020 NCL limited (TV) range 10-bit -> P010LE (shifted left 6 bits into uint16)
    y = 0.2627 * rh + 0.6780 * gh + 0.0593 * bh
    cb = (bh - y) / 1.8814
    cr = (rh - y) / 1.4746

    y10 = (y * 876.0 + 64.0).round_().clamp_(64.0, 940.0).to(torch.int32) << 6
    uv_sub = F.avg_pool2d(torch.stack((cb, cr), dim=1), kernel_size=2, stride=2)
    cb10 = (uv_sub[:, 0] * 896.0 + 512.0).round_().clamp_(64.0, 960.0).to(torch.int32) << 6
    cr10 = (uv_sub[:, 1] * 896.0 + 512.0).round_().clamp_(64.0, 960.0).to(torch.int32) << 6

    b_sz, h, w = y10.shape
    uv_interleaved = torch.stack((cb10, cr10), dim=-1).reshape(b_sz, h // 2, w)
    return torch.cat((y10, uv_interleaved), dim=1).to(_TORCH_UINT16).contiguous()


def _rgb_to_bt709_yuv420p_gpu(canvas: torch.Tensor) -> torch.Tensor:
    """
    Convert `(B, 3, H, W)` sRGB [0..255] tensor directly on GPU to packed 8-bit BT.709 limited-range
    `yuv420p` raw bytes `(B, H * W * 3 // 2)` uint8 (50% lower PCIe & pipe bandwidth vs rgb24).
    """
    x = canvas.float().mul_(1.0 / 255.0).clamp_(0.0, 1.0)
    r, g, b = x[:, 0], x[:, 1], x[:, 2]
    y = 0.2126 * r + 0.7152 * g + 0.0722 * b
    cb = (b - y) / 1.8556
    cr = (r - y) / 1.5748

    y8 = (y * 219.0 + 16.0).round_().clamp_(16.0, 235.0).to(torch.uint8)
    uv_sub = F.avg_pool2d(torch.stack((cb, cr), dim=1), kernel_size=2, stride=2)
    u8 = (uv_sub[:, 0] * 224.0 + 128.0).round_().clamp_(16.0, 240.0).to(torch.uint8)
    v8 = (uv_sub[:, 1] * 224.0 + 128.0).round_().clamp_(16.0, 240.0).to(torch.uint8)

    b_sz = y8.shape[0]
    return torch.cat((y8.reshape(b_sz, -1), u8.reshape(b_sz, -1), v8.reshape(b_sz, -1)), dim=1).contiguous()


def _pil_to_tensor(
    img: Image.Image,
    device: torch.device,
    dtype: torch.dtype,
    mode: Optional[str] = None,
) -> torch.Tensor:
    """Upload a PIL Image ('RGB', 'RGBA', or 'L') to (1, C, H, W) tensor on target device in [0, 255]."""
    src = img if (mode is None or img.mode == mode) else img.convert(mode)
    arr = np.array(src, dtype=np.uint8, copy=True)
    if arr.ndim == 2:
        arr = arr[:, :, None]
    t = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).contiguous()
    return t.to(device=device, dtype=dtype).contiguous()


class MPSPhotoCompositor:
    """
    GPU-accelerated batched photo frame compositor targeting NVIDIA CUDA ('cuda') and
    Apple/AMD Metal ('mps') with identical CPU PyTorch fallback for parity tests and CI.
    """

    def __init__(self, ctx: dict[str, Any], device_override: Optional[str] = None) -> None:
        self.ctx = ctx
        dev_name = device_override or select_torch_device()
        self.device = torch.device(dev_name)
        self.work_dtype = torch.float16 if self.device.type in ("mps", "cuda") else torch.float32
        self.width = int(ctx["width"])
        self.height = int(ctx["height"])
        self.mode = str(ctx["mode"])
        self.scale_factor = float(ctx["scale_factor"])

        self._textures: dict[str, Any] = {}
        self._grid_1d_cache: dict[tuple[int, int], tuple[torch.Tensor, torch.Tensor]] = {}
        self._gauss_kernel_cache: dict[tuple[int, int], tuple[torch.Tensor, torch.Tensor]] = {}
        self._closed = False
        if self.device.type == "cuda":
            dev_idx = self.device.index if self.device.index is not None else 0
            with _MPS_LOCK:
                if dev_idx not in _CUDA_MEM_FRACTION_SET:
                    try:
                        # Allow generous GPU headroom on >=12GB cards while still bounding multi-worker allocations
                        props = torch.cuda.get_device_properties(dev_idx)
                        vram_gb = float(props.total_memory) / float(1024 ** 3)
                        frac = 0.82 if vram_gb >= 12.0 else 0.70
                        torch.cuda.set_per_process_memory_fraction(frac, dev_idx)
                    except Exception:
                        pass
                    _CUDA_MEM_FRACTION_SET.add(dev_idx)
        self._cuda_stream = torch.cuda.Stream(device=self.device) if self.device.type == "cuda" else None

        with self._accel_guard():
            self._upload_ctx_textures()
            if self._cuda_stream is not None:
                self._cuda_stream.synchronize()

    @contextlib.contextmanager
    def _accel_guard(self) -> Iterator[None]:
        """Serialize Metal command buffers on MPS; isolate per-compositor CUDA streams on NVIDIA."""
        if self.device.type == "mps":
            with _MPS_LOCK:
                yield
        elif self.device.type == "cuda" and self._cuda_stream is not None:
            with torch.cuda.stream(self._cuda_stream):
                yield
        else:
            yield

    def close(self) -> None:
        """Release GPU textures explicitly."""
        if self._closed:
            return
        self._closed = True
        with self._accel_guard():
            self._textures.clear()
            self._grid_1d_cache.clear()
            self._gauss_kernel_cache.clear()
            if self.device.type == "mps":
                try:
                    torch.mps.synchronize()
                    torch.mps.empty_cache()
                except Exception:
                    pass
            elif self.device.type == "cuda":
                try:
                    if self._cuda_stream is not None:
                        self._cuda_stream.synchronize()
                    torch.cuda.empty_cache()
                except Exception:
                    pass

    def _up(self, img: Image.Image, mode: Optional[str] = None) -> torch.Tensor:
        return _pil_to_tensor(img, device=self.device, dtype=self.work_dtype, mode=mode)

    def _upload_ctx_textures(self) -> None:
        from .cinema_effects import ALL_CINEMA_EFFECT_MODES, upload_cinema_effect_textures_gpu
        from .physical_3d_scenes import ALL_PHYSICAL_3D_MODES, upload_physical_3d_textures_gpu
        from .slideshow_3d_scenes import ALL_SLIDESHOW_3D_MODES, upload_slideshow_3d_textures_gpu

        ctx = self.ctx
        t = self._textures
        mode = self.mode

        if mode in ALL_PHYSICAL_3D_MODES:
            t.update(upload_physical_3d_textures_gpu(ctx["physical_3d"], self.width, self.height, self.device, _pil_to_tensor))
        elif mode in ALL_SLIDESHOW_3D_MODES:
            t.update(
                upload_slideshow_3d_textures_gpu(
                    ctx["slideshow_3d"],
                    self.width,
                    self.height,
                    self.device,
                    lambda img, m="RGB": self._up(img, m),
                )
            )
        elif mode in ALL_CINEMA_EFFECT_MODES:
            t.update(
                upload_cinema_effect_textures_gpu(
                    ctx["cinema_fx"],
                    self.width,
                    self.height,
                    self.device,
                    lambda img, m="RGB": self._up(img, m),
                )
            )
        else:
            if "bg_plane" in ctx and ctx["bg_plane"] is not None:
                if mode in (
                    "diptych_frame",
                    "triptych_cinematic",
                    "polaroid_scrapbook",
                    "parallax_gallery",
                    "glassmorphic_pedestal",
                    "medium_format_slide",
                    "floating_tilt_plate",
                ):
                    t["bg_plane"] = self._up(ctx["bg_plane"], "RGB")

        if mode in ALL_PHYSICAL_3D_MODES or mode in ALL_SLIDESHOW_3D_MODES or mode in ALL_CINEMA_EFFECT_MODES:
            pass
        elif mode == "diptych_frame":
            t["fg_card_1"] = self._up(ctx["fg_card_1"], "RGBA")
            t["fg_card_2"] = self._up(ctx["fg_card_2"], "RGBA")
        elif mode == "triptych_cinematic":
            t["triptych_panels"] = [self._up(p, "RGBA") for p in ctx["triptych_panels"]]
        elif mode == "polaroid_scrapbook":
            t["polaroid_1"] = self._up(ctx["polaroid_1"], "RGBA")
            t["polaroid_2"] = self._up(ctx["polaroid_2"], "RGBA") if ctx.get("polaroid_2") is not None else None
        elif mode in ("cinematic_depth_3d", "dolly_zoom_vertigo"):
            t["mpi_layers"] = [self._up(layer, "RGBA") for layer in ctx["mpi_layers"]]
        elif mode == "aperture_rack_focus":
            t["rf_sharp"] = self._up(ctx["rf_sharp"], "RGB")
            t["rf_bokeh"] = self._up(ctx["rf_bokeh"], "RGB")
            t["rf_depth_q"] = (
                torch.from_numpy(np.ascontiguousarray(ctx["rf_depth_q"], dtype=np.float32))
                .unsqueeze(0)
                .unsqueeze(0)
                .to(device=self.device, dtype=torch.float32)
            )
        elif mode == "archival_color_bloom":
            t["bloom_color"] = self._up(ctx["bloom_color"], "RGB")
            t["bloom_bw"] = self._up(ctx["bloom_bw"], "RGB")
            t["bloom_depth_q"] = (
                torch.from_numpy(np.ascontiguousarray(ctx["bloom_depth_q"], dtype=np.float32))
                .unsqueeze(0)
                .unsqueeze(0)
                .to(device=self.device, dtype=torch.float32)
            )
        elif mode == "curator_loupe":
            t["loupe_dimmed"] = self._up(ctx["loupe_dimmed"], "RGB")
            t["loupe_sharp"] = self._up(ctx["loupe_sharp"], "RGB")
            t["loupe_mask"] = self._up(ctx["loupe_mask"], "L") / 255.0
            t["loupe_bezel"] = self._up(ctx["loupe_bezel"], "RGBA")
        elif mode == "editorial_magazine":
            t["mag_left_over"] = self._up(ctx["mag_left_over"], "RGB")
            t["mag_right_col"] = self._up(ctx["mag_right_col"], "RGB")
        elif mode == "cinema_anamorphic":
            t["anamorphic_base"] = self._up(ctx["anamorphic_base"], "RGB")
        elif mode == "parallax_gallery":
            t["fg_card_1"] = self._up(ctx["fg_card_1"], "RGBA")
        elif mode == "contact_sheet_zoom":
            t["contact_sheet"] = self._up(ctx["contact_sheet"], "RGB")
        elif mode == "split_diopter_focus":
            t["sd_left_over"] = self._up(ctx["sd_left_over"], "RGB")
            t["sd_right_over"] = self._up(ctx["sd_right_over"], "RGB")
            t["sd_seam"] = self._up(ctx["sd_seam"], "RGBA")
        elif mode == "glassmorphic_pedestal":
            ga = ctx["glass_assets"]
            t["glass_dark_tint"] = self._up(ga["dark_tint"], "RGB")
            t["glass_fg_rgba"] = self._up(ga["fg_rgba"], "RGBA")
            t["glass_sheen"] = self._up(ga["sheen_img"], "RGBA")
            t["glass_mask"] = self._up(ga["mask_l"], "L") / 255.0
        elif mode == "medium_format_slide":
            t["mf_slide_card"] = self._up(ctx["mf_slide_card"], "RGBA")
        elif mode == "floating_tilt_plate":
            t["tilt_framed_rgba"] = self._up(ctx["tilt_framed_rgba"], "RGBA")
            sh_alpha = ctx["tilt_shadow_rgba"].getchannel("A")
            sh_orig_w, sh_orig_h = sh_alpha.size
            sh_q_w = max(16, sh_orig_w // 4)
            sh_q_h = max(16, sh_orig_h // 4)
            t["tilt_shadow_orig_size"] = (sh_orig_w, sh_orig_h)
            t["tilt_shadow_alpha_q"] = (
                self._up(sh_alpha.resize((sh_q_w, sh_q_h), Image.Resampling.BILINEAR), "L") / 255.0
            )
        elif mode == "criterion_atelier_split":
            at = ctx["atelier"]
            t["at_left"] = self._up(at["left_over"], "RGB")
            t["at_rtop"] = self._up(at["right_top_over"], "RGB")
            t["at_rbot"] = self._up(at["right_bot_over"], "RGB")
        elif mode == "passepartout_shadowbox":
            sb = ctx["shadowbox"]
            t["sb_board_rgb"] = self._up(sb["board_rgb"], "RGB")
            t["sb_photo_over"] = self._up(sb["photo_over"], "RGB")
            t["sb_recess_mask"] = self._up(sb["recess_mask"], "L") / 255.0
            t["sb_recess_dark"] = torch.tensor(
                [6.0, 8.0, 12.0], device=self.device, dtype=self.work_dtype
            ).view(1, 3, 1, 1)
        elif mode == "kinfolk_linen_folio":
            kf = ctx["kinfolk_folio"]
            t["folio_page_rgb"] = self._up(kf["page_rgb"], "RGB")
            t["folio_photo_over"] = self._up(kf["photo_over"], "RGB")
        elif mode == "panoramic_frieze_scroll":
            t["frieze_canvas_rgb"] = self._up(ctx["frieze"]["canvas_rgb"], "RGB")
        elif mode == "atelier_layered_duo":
            ld = ctx["layered_duo"]
            t["duo_bg_rgb"] = self._up(ld["bg_rgb"], "RGB")
            t["duo_anchor_rgba"] = self._up(ld["anchor_rgba"], "RGBA")
            t["duo_fg_rgba"] = self._up(ld["fg_rgba"], "RGBA")
        elif mode == "leica_frame_finder":
            lf = ctx["leica_finder"]
            t["leica_sharp_over"] = self._up(lf["sharp_over"], "RGB")
            t["leica_surround_mask"] = self._up(lf["surround_mask"], "L") / 255.0
            t["leica_dim_rgb"] = torch.tensor(
                [8.0, 10.0, 14.0], device=self.device, dtype=self.work_dtype
            ).view(1, 3, 1, 1)
            t["leica_reticle_rgba"] = self._up(lf["reticle_rgba"], "RGBA")
        elif mode == "swiss_monograph_grid":
            sg = ctx["swiss_grid"]
            t["sw_page_rgb"] = self._up(sg["page_rgb"], "RGB")
            t["sw_hero_over"] = self._up(sg["hero_over"], "RGB")
            t["sw_det_over"] = self._up(sg["det_over"], "RGB")
        elif mode == "editorial_bookspread":
            bs = ctx["bookspread"]
            t["bs_table_rgb"] = _pil_to_tensor(bs["table_rgb"], self.device, torch.float32, "RGB")
            t["bs_book_rgba"] = _pil_to_tensor(bs["book_rgba"], self.device, torch.float32, "RGBA")
            t["bs_shadow_l"] = _pil_to_tensor(bs["shadow_l"], self.device, torch.float32, "L")
            aspect = float(bs["aspect"])
            t["bs_sx"] = (
                (torch.arange(self.width, device=self.device, dtype=torch.float32) + 0.5) / float(self.width) - 0.5
            ).view(1, 1, self.width) * aspect
            t["bs_sy"] = (
                (torch.arange(self.height, device=self.device, dtype=torch.float32) + 0.5) / float(self.height) - 0.5
            ).view(1, self.height, 1)
            t["bs_spec_tint"] = torch.tensor([1.0, 0.96, 0.90], device=self.device, dtype=torch.float32).view(1, 3, 1, 1)
        elif mode == "gallery_wall_triptych":
            t["gw_wall_rgb"] = self._up(ctx["gallery_wall"]["wall_rgb"], "RGB")
        elif mode == "archival_lightbox_strip":
            t["lb_strip_rgb"] = self._up(ctx["lightbox_strip"]["strip_rgb"], "RGB")
        elif mode == "optical_tilt_shift":
            ts = ctx["tilt_shift"]
            t["ts_sharp_over"] = self._up(ts["sharp_over"], "RGB")
            t["ts_bokeh_over"] = self._up(ts["bokeh_over"], "RGB")
        elif mode == "darkroom_developer_reveal":
            dd = ctx["darkroom_dev"]
            t["dd_color_over"] = self._up(dd["color_over"], "RGB")
            t["dd_bw_over"] = self._up(dd["bw_over"], "RGB")
            t["dd_paper_rgb"] = torch.tensor(
                list(dd["paper_rgb"]), device=self.device, dtype=self.work_dtype
            ).view(1, 3, 1, 1)
        elif mode == "cinema_gate_reveal":
            cg = ctx["cinema_gate"]
            t["cg_photo_over"] = self._up(cg["photo_over"], "RGB")
            t["cg_txt_rgba"] = self._up(cg["txt_rgba"], "RGBA")
        elif mode == "prism_glass_refraction":
            pg = ctx["prism_glass"]
            t["pg_base_over"] = self._up(pg["base_over"], "RGB")
            t["pg_soft_over"] = self._up(pg["soft_over"], "RGB")
        elif mode == "venetian_sunbeam_pan":
            vn = ctx["venetian"]
            t["vn_base_over"] = self._up(vn["base_over"], "RGB")
            m = vn["motes"]
            t["vn_mx0"] = torch.from_numpy(m["mx0"]).to(device=self.device, dtype=torch.float32)
            t["vn_my0"] = torch.from_numpy(m["my0"]).to(device=self.device, dtype=torch.float32)
            t["vn_m_rad"] = torch.from_numpy(m["m_rad"]).to(device=self.device, dtype=torch.float32)
            t["vn_m_ph"] = torch.from_numpy(m["m_ph"]).to(device=self.device, dtype=torch.float32)
        elif mode == "vintage_postcard_deck":
            pd_c = ctx["postcard_deck"]
            t["pd_desk_rgb"] = self._up(pd_c["desk_rgb"], "RGB")
            t["pd_c1_rgba"] = self._up(pd_c["card1_rgba"], "RGBA")
            t["pd_c2_rgba"] = self._up(pd_c["card2_rgba"], "RGBA")
        elif mode == "viewfinder_shutter_snap":
            ss = ctx["shutter_snap"]
            t["ss_live_over"] = self._up(ss["live_over"], "RGB")
            t["ss_vf_rgba"] = self._up(ss["vf_rgba"], "RGBA")
            t["ss_mat_rgb"] = self._up(ss["mat_rgb"], "RGB")
        elif mode == "accordion_leporello_fold":
            lp = ctx["leporello"]
            t["lp_bg_rgb"] = self._up(lp["bg_rgb"], "RGB")
            t["lp_panels_rgba"] = [self._up(p, "RGBA") for p in lp["panels_rgba"]]
        elif mode == "film_strip_sprocket_glide":
            t["fs_strip_rgb"] = self._up(ctx["film_sprocket"]["strip_rgb"], "RGB")
        elif mode == "museum_acrylic_float":
            af = ctx["acrylic_float"]
            t["af_wall_rgb"] = self._up(af["wall_rgb"], "RGB")
            t["af_acrylic_rgba"] = self._up(af["acrylic_rgba"], "RGBA")
            t["af_shadow_rgba"] = self._up(af["shadow_rgba"], "RGBA")
        elif mode == "kinetic_triptych_reveal":
            t["kt_cols_over"] = [self._up(c, "RGB") for c in ctx["kinetic_triptych"]["cols_over"]]
        else:
            t["base_static_img"] = self._up(ctx["base_static_img"], "RGB")

        # Atmospheric finisher textures
        fx = ctx.get("fx_assets") or {"type": "none"}
        fx_type = fx.get("type", "none")
        t["fx_type"] = fx_type
        if fx_type == "golden_light_leak":
            t["fx_leak"] = self._up(fx["leak_img"], "RGB")
        elif fx_type == "museum_spotlight":
            t["fx_spot_dark"] = self._up(fx["dark_rgb"], "RGB")
            t["fx_spot_mask"] = self._up(fx["mask_l"], "L") / 255.0
        elif fx_type == "nostalgic_film_grain":
            t["fx_grains"] = [self._up(g, "RGB") for g in fx["grain_frames"]]
        elif fx_type == "anamorphic_streak":
            t["fx_streak"] = self._up(fx["streak_img"], "RGB")
        elif fx_type == "prism_chromatic_edge":
            t["fx_edge_mask"] = self._up(fx["edge_mask_l"], "L") / 255.0
        elif fx_type == "velvet_vignette_rembrandt":
            t["fx_key_rgb"] = self._up(fx["key_rgb"], "RGB")
            t["fx_key_mask"] = self._up(fx["key_mask"], "L") / 255.0
            t["fx_vig_rgb"] = self._up(fx["vig_rgb"], "RGB")
            t["fx_vig_mask"] = self._up(fx["vig_mask"], "L") / 255.0
        elif fx_type == "fine_art_rag_texture":
            t["fx_rag"] = self._up(fx["rag_img"], "RGB")
        elif fx_type == "caustic_water_shimmer":
            t["fx_shimmer_over"] = self._up(fx["shimmer_over"], "RGB")
        elif fx_type == "architectural_window_dapple":
            t["fx_dapple_sun_over"] = self._up(fx["sun_mask_over"], "L") / 255.0
            t["fx_dapple_shade_over"] = self._up(fx["shade_mask_over"], "L") / 255.0
            t["fx_dapple_warm"] = torch.tensor(
                [244.0, 232.0, 206.0], device=self.device, dtype=self.work_dtype
            ).view(1, 3, 1, 1)
            t["fx_dapple_shade"] = torch.tensor(
                [14.0, 16.0, 22.0], device=self.device, dtype=self.work_dtype
            ).view(1, 3, 1, 1)

        # Plane 3 Frosted documentary lower-third card
        if ctx.get("has_card") and ctx.get("card_fg") is not None:
            fg_rgba = self._up(ctx["card_fg"], "RGBA")
            fg_a = fg_rgba[:, 3:4] / 255.0
            t["card_fg_premul"] = fg_rgba[:, :3] * fg_a
            t["card_fg_inv_a"] = 1.0 - fg_a
            t["card_mask"] = self._up(ctx["card_mask"], "L") / 255.0
            t["card_tint"] = self._up(ctx["card_tint"], "RGB")

    def _get_1d_grid(self, out_h: int, out_w: int) -> tuple[torch.Tensor, torch.Tensor]:
        key = (out_h, out_w)
        cached = self._grid_1d_cache.get(key)
        if cached is None:
            u = (torch.arange(out_w, device=self.device, dtype=torch.float32) + 0.5) / float(out_w)
            v = (torch.arange(out_h, device=self.device, dtype=torch.float32) + 0.5) / float(out_h)
            cached = (u.view(1, 1, out_w), v.view(1, out_h, 1))
            self._grid_1d_cache[key] = cached
        return cached

    def _warp_extents_batch(
        self,
        src: torch.Tensor,
        out_size: tuple[int, int],
        boxes: list[tuple[float, float, float, float]],
    ) -> torch.Tensor:
        """
        Resample a single source tensor `(1, C, src_h, src_w)` for `B` normalized-pixel boxes
        `(x0, y0, x1, y1)` into `(B, C, out_h, out_w)` using clamped [-1, 1] grid_sample
        (`padding_mode='zeros'` because MPS does not support 'border').
        """
        out_w, out_h = out_size
        batch_n = len(boxes)
        if batch_n == 0:
            return torch.empty((0, int(src.shape[1]), out_h, out_w), device=self.device, dtype=self.work_dtype)

        # Micro-chunk large 4K multi-channel warps (e.g. 4-layer RGBA MPI) to bound peak float32 grid_sample VRAM
        ch = int(src.shape[1])
        pix_budget = 34_000_000 if ch <= 3 else 12_000_000
        if self.device.type == "cuda" and (batch_n * out_h * out_w > pix_budget) and batch_n > 1:
            sub_bs = 1 if (out_w >= 3840 and ch >= 4) else min(4, batch_n - 1)
            if sub_bs < batch_n:
                chunks: list[torch.Tensor] = []
                batched_src = int(src.shape[0]) == batch_n
                for start_i in range(0, batch_n, sub_bs):
                    sub_src = src[start_i : start_i + sub_bs] if batched_src else src
                    chunks.append(self._warp_extents_batch(sub_src, out_size, boxes[start_i : start_i + sub_bs]))
                return torch.cat(chunks, dim=0)

        _, _, src_h, src_w = src.shape
        u_1d, v_1d = self._get_1d_grid(out_h, out_w)

        x0 = torch.tensor([b[0] for b in boxes], device=self.device, dtype=torch.float32).view(batch_n, 1, 1)
        y0 = torch.tensor([b[1] for b in boxes], device=self.device, dtype=torch.float32).view(batch_n, 1, 1)
        x1 = torch.tensor([b[2] for b in boxes], device=self.device, dtype=torch.float32).view(batch_n, 1, 1)
        y1 = torch.tensor([b[3] for b in boxes], device=self.device, dtype=torch.float32).view(batch_n, 1, 1)

        ix = x0 + u_1d * (x1 - x0)
        iy = y0 + v_1d * (y1 - y0)
        gx = ((2.0 / max(1, src_w)) * ix - 1.0).clamp(-1.0, 1.0).expand(batch_n, out_h, out_w)
        gy = ((2.0 / max(1, src_h)) * iy - 1.0).clamp(-1.0, 1.0).expand(batch_n, out_h, out_w)
        grid = torch.stack((gx, gy), dim=-1)

        # PyTorch 2.2 MPS F.grid_sample misreads non-contiguous NHWC-strided inputs as NCHW; always enforce NCHW contiguous!
        src_contig = src.float().contiguous()
        src_f32 = src_contig if int(src_contig.shape[0]) == batch_n else src_contig.expand(batch_n, -1, -1, -1)
        warped = F.grid_sample(src_f32, grid, mode="bilinear", padding_mode="zeros", align_corners=False)
        out = warped.to(dtype=self.work_dtype).contiguous()
        del grid, src_contig, src_f32, warped
        return out

    def _crop_plane_batch(
        self,
        plane: torch.Tensor,
        out_size: tuple[int, int],
        zooms: list[float],
        cxs: list[float],
        cys: list[float],
    ) -> torch.Tensor:
        _, _, ph, pw = plane.shape
        boxes: list[tuple[float, float, float, float]] = []
        for z, cx, cy in zip(zooms, cxs, cys):
            cw = pw / max(1.0, z)
            ch = ph / max(1.0, z)
            bx0 = min(max(0.0, cx * pw - cw * 0.5), max(0.0, pw - cw))
            by0 = min(max(0.0, cy * ph - ch * 0.5), max(0.0, ph - ch))
            boxes.append((bx0, by0, bx0 + cw, by0 + ch))
        return self._warp_extents_batch(plane, out_size=out_size, boxes=boxes)

    def _paste_rgba_single(
        self,
        canvas_slice: torch.Tensor,
        src_rgba: torch.Tensor,
        px: float,
        py: float,
        dst_w: Optional[float] = None,
        dst_h: Optional[float] = None,
        alpha_mul: float = 1.0,
    ) -> None:
        """Alpha-composite an RGBA tensor `(1, 4, sh, sw)` onto `(1, 3, H, W)` at floating-point `(px, py)` with sub-pixel resampling."""
        if alpha_mul <= 1e-4:
            return
        _, _, ch, cw = canvas_slice.shape
        _, _, sh, sw = src_rgba.shape
        tw = float(sw) if dst_w is None else max(1.0, float(dst_w))
        th = float(sh) if dst_h is None else max(1.0, float(dst_h))

        ox0 = max(0, int(math.floor(px)))
        oy0 = max(0, int(math.floor(py)))
        ox1 = min(cw, int(math.ceil(px + tw)))
        oy1 = min(ch, int(math.ceil(py + th)))
        if ox1 <= ox0 or oy1 <= oy0:
            return

        sx0 = (ox0 - px) * (sw / tw)
        sy0 = (oy0 - py) * (sh / th)
        sx1 = (ox1 - px) * (sw / tw)
        sy1 = (oy1 - py) * (sh / th)

        is_int_aligned = (
            dst_w is None
            and dst_h is None
            and abs(px - round(px)) < 1e-3
            and abs(py - round(py)) < 1e-3
        )
        if is_int_aligned:
            ix0, iy0 = int(round(sx0)), int(round(sy0))
            sub = src_rgba[:, :, iy0 : iy0 + (oy1 - oy0), ix0 : ix0 + (ox1 - ox0)]
            if sub.shape[2] != (oy1 - oy0) or sub.shape[3] != (ox1 - ox0):
                sub = self._warp_extents_batch(src_rgba, (ox1 - ox0, oy1 - oy0), [(sx0, sy0, sx1, sy1)])
        else:
            sub = self._warp_extents_batch(src_rgba, (ox1 - ox0, oy1 - oy0), [(sx0, sy0, sx1, sy1)])

        a = (sub[:, 3:4] / 255.0) * float(alpha_mul)
        roi = canvas_slice[:, :, oy0:oy1, ox0:ox1]
        canvas_slice[:, :, oy0:oy1, ox0:ox1] = roi * (1.0 - a) + sub[:, :3] * a

    def _gaussian_blur_2d(self, tensor_bchw: torch.Tensor, sigma: float) -> torch.Tensor:
        """Separable 2D Gaussian blur on GPU with replicate edge clamping."""
        channels = int(tensor_bchw.shape[1])
        radius = max(2, int(round(sigma * 2.5)))
        ksize = radius * 2 + 1
        key = (channels, ksize * 100 + int(round(sigma * 10)))
        cached = self._gauss_kernel_cache.get(key)
        if cached is None:
            coords = torch.arange(-radius, radius + 1, device=self.device, dtype=torch.float32)
            g1d = torch.exp(-(coords * coords) / max(1e-6, 2.0 * sigma * sigma))
            g1d = (g1d / g1d.sum()).to(dtype=self.work_dtype)
            kx = g1d.view(1, 1, 1, ksize).expand(channels, 1, 1, ksize).contiguous()
            ky = g1d.view(1, 1, ksize, 1).expand(channels, 1, ksize, 1).contiguous()
            cached = (kx, ky)
            self._gauss_kernel_cache[key] = cached
        kx, ky = cached
        x = F.pad(tensor_bchw, (radius, radius, 0, 0), mode="replicate")
        x = F.conv2d(x, kx, groups=channels)
        x = F.pad(x, (0, 0, radius, radius), mode="replicate")
        x = F.conv2d(x, ky, groups=channels)
        return x

    def _warp_perspective_patch(
        self,
        src_rgba: torch.Tensor,
        out_w: int,
        out_h: int,
        coeffs: tuple[float, ...],
    ) -> torch.Tensor:
        """Projective homography resample `(1, 4, H, W)` -> `(1, 4, out_h, out_w)` with out-of-bounds zero mask."""
        _, _, src_h, src_w = src_rgba.shape
        ox = (torch.arange(out_w, device=self.device, dtype=torch.float32) + 0.5).view(1, out_w)
        oy = (torch.arange(out_h, device=self.device, dtype=torch.float32) + 0.5).view(out_h, 1)

        a, b, c, d, e, f, g, h = coeffs
        denom = g * ox + h * oy + 1.0
        denom = torch.where(denom.abs() < 1e-6, torch.full_like(denom, 1e-6), denom)
        u = (a * ox + b * oy + c) / denom
        v = (d * ox + e * oy + f) / denom

        in_bounds = ((u >= 0.0) & (u <= float(src_w)) & (v >= 0.0) & (v <= float(src_h))).to(torch.float32)
        gx = ((2.0 / max(1, src_w)) * u - 1.0).clamp(-1.0, 1.0)
        gy = ((2.0 / max(1, src_h)) * v - 1.0).clamp(-1.0, 1.0)
        grid = torch.stack((gx, gy), dim=-1).unsqueeze(0)

        warped = F.grid_sample(
            src_rgba.float(), grid, mode="bilinear", padding_mode="zeros", align_corners=False
        )
        warped = warped * in_bounds.unsqueeze(0).unsqueeze(0)
        return warped.to(dtype=self.work_dtype)

    def _warp_perspective_batch(
        self,
        src_t: torch.Tensor,
        out_w: int,
        out_h: int,
        coeffs_list: list[tuple[float, ...]],
    ) -> torch.Tensor:
        """Vectorized batched projective homography `(1, C, H, W)` -> `(B, C, out_h, out_w)`."""
        batch_n = len(coeffs_list)
        if batch_n == 0:
            return torch.empty((0, int(src_t.shape[1]), out_h, out_w), device=self.device, dtype=self.work_dtype)

        _, _, src_h, src_w = src_t.shape
        ox = (torch.arange(out_w, device=self.device, dtype=torch.float32) + 0.5).view(1, 1, out_w)
        oy = (torch.arange(out_h, device=self.device, dtype=torch.float32) + 0.5).view(1, out_h, 1)

        coeff_t = torch.tensor(coeffs_list, device=self.device, dtype=torch.float32)
        a = coeff_t[:, 0].view(batch_n, 1, 1)
        b = coeff_t[:, 1].view(batch_n, 1, 1)
        c = coeff_t[:, 2].view(batch_n, 1, 1)
        d = coeff_t[:, 3].view(batch_n, 1, 1)
        e = coeff_t[:, 4].view(batch_n, 1, 1)
        f = coeff_t[:, 5].view(batch_n, 1, 1)
        g = coeff_t[:, 6].view(batch_n, 1, 1)
        h = coeff_t[:, 7].view(batch_n, 1, 1)

        denom = g * ox + h * oy + 1.0
        denom = torch.where(denom.abs() < 1e-6, torch.full_like(denom, 1e-6), denom)
        u = (a * ox + b * oy + c) / denom
        v = (d * ox + e * oy + f) / denom

        in_bounds = ((u >= 0.0) & (u <= float(src_w)) & (v >= 0.0) & (v <= float(src_h))).to(dtype=self.work_dtype).unsqueeze(1)
        gx = ((2.0 / max(1, src_w)) * u - 1.0).clamp(-1.0, 1.0)
        gy = ((2.0 / max(1, src_h)) * v - 1.0).clamp(-1.0, 1.0)
        grid = torch.stack((gx, gy), dim=-1)

        warped = F.grid_sample(
            src_t.float().expand(batch_n, -1, -1, -1),
            grid,
            mode="bilinear",
            padding_mode="zeros",
            align_corners=False,
        )
        return warped.to(dtype=self.work_dtype) * in_bounds

    def _synthesize_base_modes(
        self,
        t_norms: list[float],
        duration: float = 3.0,
        fps: int = 30,
    ) -> torch.Tensor:
        """Render the primary visual layer for a batch of frame times `t_norms` -> `(B, 3, H, W)`."""
        ctx = self.ctx
        tex = self._textures
        mode = self.mode
        w, h = self.width, self.height
        sf = self.scale_factor
        batch_n = len(t_norms)
        eased_list = [_ease_in_out_quintic(t) for t in t_norms]

        s_zoom, e_zoom = float(ctx["s_zoom"]), float(ctx["e_zoom"])
        sx, sy, ex, ey = float(ctx["sx"]), float(ctx["sy"]), float(ctx["ex"]), float(ctx["ey"])
        card_cy_ratio = float(ctx["card_cy_ratio"])

        from .cinema_effects import ALL_CINEMA_EFFECT_MODES, render_cinema_effect_gpu
        from .physical_3d_scenes import ALL_PHYSICAL_3D_MODES, render_physical_3d_scene_gpu
        from .slideshow_3d_scenes import ALL_SLIDESHOW_3D_MODES, render_slideshow_3d_scene_gpu

        if mode in ALL_PHYSICAL_3D_MODES:
            return render_physical_3d_scene_gpu(
                ctx["physical_3d"], tex, w, h, t_norms, eased_list, self.device, self.work_dtype
            )

        if mode in ALL_SLIDESHOW_3D_MODES:
            return render_slideshow_3d_scene_gpu(
                ctx["slideshow_3d"], tex, w, h, t_norms, eased_list, duration, fps, self.device, self.work_dtype
            )

        if mode in ALL_CINEMA_EFFECT_MODES:
            return render_cinema_effect_gpu(
                ctx["cinema_fx"], tex, w, h, t_norms, eased_list, self.device, self.work_dtype, duration, fps
            )

        if mode == "diptych_frame":
            zooms = [1.10 - 0.04 * e for e in eased_list]
            cxs = [0.52 - 0.04 * e for e in eased_list]
            cys = [0.50] * batch_n
            canvas = self._crop_plane_batch(tex["bg_plane"], (w, h), zooms, cxs, cys)
            c1, c2 = tex["fg_card_1"], tex["fg_card_2"]
            left_cx, right_cx = w * 0.28, w * 0.72
            mid_cy = h * card_cy_ratio
            for b, eased in enumerate(eased_list):
                drift_px = (eased - 0.5) * 24.0 * sf
                self._paste_rgba_single(canvas[b : b + 1], c1, left_cx - float(c1.shape[3]) * 0.5, mid_cy - float(c1.shape[2]) * 0.5 - drift_px)
                self._paste_rgba_single(canvas[b : b + 1], c2, right_cx - float(c2.shape[3]) * 0.5, mid_cy - float(c2.shape[2]) * 0.5 + drift_px)
            return canvas

        if mode == "triptych_cinematic":
            zooms = [1.10 - 0.04 * e for e in eased_list]
            cxs = [0.50 - 0.03 * (e - 0.5) for e in eased_list]
            canvas = self._crop_plane_batch(tex["bg_plane"], (w, h), zooms, cxs, [0.50] * batch_n)
            panels: list[torch.Tensor] = tex["triptych_panels"]
            centers_x = [w * 0.20, w * 0.50, w * 0.80]
            mid_cy = h * card_cy_ratio
            drift_dirs = [-1.0, 0.85, -1.0]
            for b, (t_norm, eased) in enumerate(zip(t_norms, eased_list)):
                for p_i, p_card in enumerate(panels):
                    stagger_start = p_i * 0.06
                    enter_p = _ease_in_out_quintic((t_norm - stagger_start) / 0.28) if t_norm > stagger_start else 0.0
                    alpha_m = min(1.0, enter_p * 1.45)
                    if alpha_m <= 0.01:
                        continue
                    slide_in_y = (1.0 - enter_p) * 32.0 * sf
                    drift_y = (eased - 0.5) * 20.0 * sf * drift_dirs[p_i]
                    px = centers_x[p_i] - float(p_card.shape[3]) * 0.5
                    py = max(8.0, mid_cy - float(p_card.shape[2]) * 0.5 + drift_y + slide_in_y)
                    self._paste_rgba_single(canvas[b : b + 1], p_card, px, py, alpha_mul=alpha_m)
            return canvas

        if mode == "polaroid_scrapbook":
            zooms = [1.10 - 0.04 * e for e in eased_list]
            cxs = [0.50 + 0.03 * (e - 0.5) for e in eased_list]
            canvas = self._crop_plane_batch(tex["bg_plane"], (w, h), zooms, cxs, [0.50] * batch_n)
            p1, p2 = tex["polaroid_1"], tex["polaroid_2"]
            mid_cy = h * card_cy_ratio
            for b, (t_norm, eased) in enumerate(zip(t_norms, eased_list)):
                if p2 is not None:
                    drift = (eased - 0.5) * 18.0 * sf
                    x1 = w * 0.33 - float(p1.shape[3]) * 0.5
                    y1 = max(8.0, mid_cy - float(p1.shape[2]) * 0.5 - drift)
                    self._paste_rgba_single(canvas[b : b + 1], p1, x1, y1)
                    enter_2 = _ease_in_out_quintic((t_norm - 0.08) / 0.30) if t_norm > 0.08 else 0.0
                    alpha_2 = min(1.0, enter_2 * 1.45)
                    if alpha_2 > 0.01:
                        slide_x = (1.0 - enter_2) * 44.0 * sf
                        x2 = w * 0.67 - float(p2.shape[3]) * 0.5 + slide_x
                        y2 = max(8.0, mid_cy - float(p2.shape[2]) * 0.5 + drift)
                        self._paste_rgba_single(canvas[b : b + 1], p2, x2, y2, alpha_mul=alpha_2)
                else:
                    scale_p = 0.96 + 0.05 * eased
                    cw = max(1.0, float(p1.shape[3]) * scale_p)
                    ch = max(1.0, float(p1.shape[2]) * scale_p)
                    px = (w - cw) * 0.5 + (eased - 0.5) * 22.0 * sf
                    py = max(8.0, mid_cy - ch * 0.5)
                    self._paste_rgba_single(canvas[b : b + 1], p1, px, py, dst_w=cw, dst_h=ch)
            return canvas

        if mode == "cinematic_depth_3d":
            amp = float(ctx.get("parallax_amp", 1.0))
            mpi_layers: list[torch.Tensor] = tex["mpi_layers"]
            base_zooms = [1.032 + 0.028 * e for e in eased_list]
            arc_xs = [
                math.sin((e - 0.5) * math.pi) * 0.014 * amp + (ex - sx) * 0.12 * amp * (e - 0.5)
                for e in eased_list
            ]
            arc_ys = [
                -0.004 * amp * math.cos((e - 0.5) * math.pi) + (ey - sy) * 0.10 * amp * (e - 0.5)
                for e in eased_list
            ]
            layer_specs = ((-0.55, 0.994), (-0.18, 1.000), (0.18, 1.008), (0.55, 1.016))
            canvas = torch.empty((batch_n, 3, h, w), device=self.device, dtype=self.work_dtype)
            for li, (d_mult, z_mul) in enumerate(layer_specs):
                zooms_i = [bz * z_mul for bz in base_zooms]
                cxs_i = [0.5 + d_mult * ax for ax in arc_xs]
                cys_i = [0.5 + d_mult * ay for ay in arc_ys]
                cropped = self._crop_plane_batch(mpi_layers[li], (w, h), zooms_i, cxs_i, cys_i)
                if li == 0:
                    canvas = cropped[:, :3]
                else:
                    a = cropped[:, 3:4] / 255.0
                    canvas = canvas * (1.0 - a) + cropped[:, :3] * a
            return canvas

        if mode == "dolly_zoom_vertigo":
            amp = float(ctx.get("parallax_amp", 1.0))
            mpi_layers = tex["mpi_layers"]
            v_mixs = [e * (0.55 + 0.45 * amp) for e in eased_list]
            dx_vs = [(ex - sx) * 0.25 * e for e in eased_list]
            dy_vs = [(ey - sy) * 0.20 * e for e in eased_list]
            vertigo_specs = ((1.045, 0.030, -0.20), (1.035, 0.020, -0.06), (1.026, 0.011, 0.08), (1.018, -0.004, 0.20))
            canvas = torch.empty((batch_n, 3, h, w), device=self.device, dtype=self.work_dtype)
            for li, (z0, z_delta, d_shift) in enumerate(vertigo_specs):
                zooms_i = [z0 - z_delta * vm for vm in v_mixs]
                cxs_i = [0.5 + d_shift * dx for dx in dx_vs]
                cys_i = [0.5 + d_shift * dy for dy in dy_vs]
                cropped = self._crop_plane_batch(mpi_layers[li], (w, h), zooms_i, cxs_i, cys_i)
                if li == 0:
                    canvas = cropped[:, :3]
                else:
                    a = cropped[:, 3:4] / 255.0
                    canvas = canvas * (1.0 - a) + cropped[:, :3] * a
            return canvas

        if mode == "aperture_rack_focus":
            rf_sharp = tex["rf_sharp"]
            rf_bokeh = tex["rf_bokeh"]
            rf_depth_q = tex["rf_depth_q"]
            f_start = float(ctx["rf_focus_start"])
            f_end = float(ctx["rf_focus_end"])
            _, _, rh, rw = rf_sharp.shape
            _, _, qh, qw = rf_depth_q.shape

            zooms = [1.01 + 0.04 * e for e in eased_list]
            cxs = [0.5 + (ex - sx) * 0.25 * e for e in eased_list]
            cys = [0.5 + (ey - sy) * 0.25 * e for e in eased_list]
            sharp_c = self._crop_plane_batch(rf_sharp, (w, h), zooms, cxs, cys)
            bokeh_c = self._crop_plane_batch(rf_bokeh, (w, h), zooms, cxs, cys)

            masks_b: list[torch.Tensor] = []
            for t_norm, z, cx, cy in zip(t_norms, zooms, cxs, cys):
                focus_p = _ease_in_out_quintic(min(1.0, t_norm / 0.85))
                focus_d = f_start + (f_end - f_start) * focus_p
                dist = (rf_depth_q - focus_d).abs()
                lin = ((dist - 0.06) / 0.24).clamp(0.0, 1.0)
                blur_w_q = lin * lin * (3.0 - 2.0 * lin) * 0.85
                cw_r = rw / max(1.0, z)
                ch_r = rh / max(1.0, z)
                x0 = min(max(0.0, cx * rw - cw_r * 0.5), max(0.0, rw - cw_r))
                y0 = min(max(0.0, cy * rh - ch_r * 0.5), max(0.0, rh - ch_r))
                qx0 = min(max(0.0, (x0 / rw) * qw), qw - 1.0)
                qy0 = min(max(0.0, (y0 / rh) * qh), qh - 1.0)
                qx1 = min(float(qw), qx0 + (cw_r / rw) * qw)
                qy1 = min(float(qh), qy0 + (ch_r / rh) * qh)
                masks_b.append(self._warp_extents_batch(blur_w_q, (w, h), [(qx0, qy0, qx1, qy1)]))
            blur_mask = torch.cat(masks_b, dim=0)
            return sharp_c * (1.0 - blur_mask) + bokeh_c * blur_mask

        if mode == "archival_color_bloom":
            bloom_col = tex["bloom_color"]
            bloom_bw = tex["bloom_bw"]
            bloom_depth_q = tex["bloom_depth_q"]
            _, _, bh, bw_w = bloom_col.shape
            _, _, qh, qw = bloom_depth_q.shape

            zooms = [1.01 + 0.045 * e for e in eased_list]
            cxs = [0.5 + (ex - sx) * 0.30 * e for e in eased_list]
            cys = [0.5 + (ey - sy) * 0.30 * e for e in eased_list]
            bw_c = self._crop_plane_batch(bloom_bw, (w, h), zooms, cxs, cys)
            col_c = self._crop_plane_batch(bloom_col, (w, h), zooms, cxs, cys)

            masks_b = []
            for t_norm, z, cx, cy in zip(t_norms, zooms, cxs, cys):
                bloom_p = _ease_in_out_quintic(min(1.0, t_norm / 0.88))
                thresh = 1.06 - 1.26 * bloom_p
                soft_k = ((bloom_depth_q - thresh) / 0.32).clamp(0.0, 1.0)
                color_w_q = soft_k * soft_k * (3.0 - 2.0 * soft_k)
                cw_b = bw_w / max(1.0, z)
                ch_b = bh / max(1.0, z)
                x0 = min(max(0.0, cx * bw_w - cw_b * 0.5), max(0.0, bw_w - cw_b))
                y0 = min(max(0.0, cy * bh - ch_b * 0.5), max(0.0, bh - ch_b))
                qx0 = min(max(0.0, (x0 / bw_w) * qw), qw - 1.0)
                qy0 = min(max(0.0, (y0 / bh) * qh), qh - 1.0)
                qx1 = min(float(qw), qx0 + (cw_b / bw_w) * qw)
                qy1 = min(float(qh), qy0 + (ch_b / bh) * qh)
                masks_b.append(self._warp_extents_batch(color_w_q, (w, h), [(qx0, qy0, qx1, qy1)]))
            col_mask = torch.cat(masks_b, dim=0)
            return bw_c * (1.0 - col_mask) + col_c * col_mask

        if mode == "curator_loupe":
            canvas = tex["loupe_dimmed"].expand(batch_n, -1, -1, -1).clone()
            rad = int(ctx["loupe_radius"])
            diam = rad * 2
            mag = 1.65
            src_half = rad / mag
            loupe_mask = tex["loupe_mask"]
            bezel = tex["loupe_bezel"]
            bz_pad = (int(bezel.shape[3]) - diam) // 2

            boxes: list[tuple[float, float, float, float]] = []
            centers: list[tuple[int, int]] = []
            s_lx, s_ly = ctx["loupe_start_xy"]
            e_lx, e_ly = ctx["loupe_end_xy"]
            for eased in eased_list:
                lcx = max(0, min(w - 1, int(round(s_lx + (e_lx - s_lx) * eased))))
                lcy = max(
                    0,
                    min(h - 1, int(round(s_ly + (e_ly - s_ly) * eased - 4.0 * sf * math.sin(math.pi * eased)))),
                )
                sx0 = max(0.0, min(float(w) - 2.0 * src_half, lcx - src_half))
                sy0 = max(0.0, min(float(h) - 2.0 * src_half, lcy - src_half))
                boxes.append((sx0, sy0, sx0 + 2.0 * src_half, sy0 + 2.0 * src_half))
                centers.append((lcx, lcy))

            patches = self._warp_extents_batch(tex["loupe_sharp"], (diam, diam), boxes)
            for b, (lcx, lcy) in enumerate(centers):
                dst_x = lcx - rad
                dst_y = lcy - rad
                ox0, oy0 = max(0, dst_x), max(0, dst_y)
                ox1, oy1 = min(w, dst_x + diam), min(h, dst_y + diam)
                if ox1 > ox0 and oy1 > oy0:
                    sx_i0, sy_i0 = ox0 - dst_x, oy0 - dst_y
                    sx_i1, sy_i1 = sx_i0 + (ox1 - ox0), sy_i0 + (oy1 - oy0)
                    m = loupe_mask[:, :, sy_i0:sy_i1, sx_i0:sx_i1]
                    p = patches[b : b + 1, :, sy_i0:sy_i1, sx_i0:sx_i1]
                    roi = canvas[b : b + 1, :, oy0:oy1, ox0:ox1]
                    canvas[b : b + 1, :, oy0:oy1, ox0:ox1] = roi * (1.0 - m) + p * m
                self._paste_rgba_single(canvas[b : b + 1], bezel, dst_x - bz_pad, dst_y - bz_pad)
            return canvas

        if mode == "editorial_magazine":
            left_w = int(ctx["mag_left_w"])
            left_over = tex["mag_left_over"]
            zooms = [1.0 + 0.08 * e for e in eased_list]
            cxs = [sx + (ex - sx) * e for e in eased_list]
            cys = [sy + (ey - sy) * e for e in eased_list]
            left_crop = self._crop_plane_batch(left_over, (left_w, h), zooms, cxs, cys)
            right_rep = tex["mag_right_col"].expand(batch_n, -1, -1, -1)
            return torch.cat((left_crop, right_rep), dim=3)

        if mode == "cinema_anamorphic":
            zooms = [s_zoom + (e_zoom - s_zoom) * e for e in eased_list]
            cxs = [sx + (ex - sx) * e for e in eased_list]
            cys = [sy + (ey - sy) * e for e in eased_list]
            return self._crop_plane_batch(tex["anamorphic_base"], (w, h), zooms, cxs, cys)

        if mode == "parallax_gallery":
            zooms = [1.07 - 0.025 * e for e in eased_list]
            cxs = [0.5 - (ex - sx) * e * 0.22 for e in eased_list]
            cys = [0.5 - (ey - sy) * e * 0.22 for e in eased_list]
            canvas = self._crop_plane_batch(tex["bg_plane"], (w, h), zooms, cxs, cys)
            fg_card = tex["fg_card_1"]
            fh_orig, fw_orig = float(fg_card.shape[2]), float(fg_card.shape[3])
            for b, eased in enumerate(eased_list):
                fg_dx = (ex - sx) * eased
                fg_dy = (ey - sy) * eased
                fg_scale = 0.982 + 0.030 * eased
                cw = max(1.0, fw_orig * fg_scale)
                ch = max(1.0, fh_orig * fg_scale)
                px = (w - cw) * 0.5 + fg_dx * w * 0.06
                py = max(10.0, h * card_cy_ratio - ch * 0.5 + fg_dy * h * 0.045)
                self._paste_rgba_single(canvas[b : b + 1], fg_card, px, py, dst_w=cw, dst_h=ch)
            return canvas

        if mode == "contact_sheet_zoom":
            hcx, hcy = ctx["contact_hero_xy"]
            zooms, cxs, cys = [], [], []
            for t_norm, eased in zip(t_norms, eased_list):
                push_p = _ease_in_out_quintic(max(0.0, (t_norm - 0.05) / 0.95))
                zooms.append(1.00 + 0.03 * eased + 1.48 * push_p)
                cxs.append(0.50 + (hcx - 0.50) * push_p)
                cys.append(0.50 + (hcy - 0.50) * push_p)
            return self._crop_plane_batch(tex["contact_sheet"], (w, h), zooms, cxs, cys)

        if mode == "split_diopter_focus":
            left_w = int(ctx["sd_left_w"])
            right_w = w - left_w
            l_zooms = [1.09 - 0.08 * e for e in eased_list]
            l_cxs = [0.50 - 0.03 * (e - 0.5) for e in eased_list]
            left_crop = self._crop_plane_batch(tex["sd_left_over"], (left_w, h), l_zooms, l_cxs, [0.50] * batch_n)

            r_zooms = [1.00 + 0.11 * e for e in eased_list]
            r_cxs = [0.50 + (ex - sx) * e * 0.35 for e in eased_list]
            r_cys = [0.50 + (ey - sy) * e * 0.35 for e in eased_list]
            right_crop = self._crop_plane_batch(tex["sd_right_over"], (right_w, h), r_zooms, r_cxs, r_cys)

            canvas = torch.cat((left_crop, right_crop), dim=3)
            seam = tex["sd_seam"]
            seam_x = max(0, left_w - int(seam.shape[3]) // 2)
            for b in range(batch_n):
                self._paste_rgba_single(canvas[b : b + 1], seam, seam_x, 0)
            return canvas

        if mode == "glassmorphic_pedestal":
            ga = ctx["glass_assets"]
            vw, vh = int(ga["vitrine_w"]), int(ga["vitrine_h"])
            zooms = [1.10 - 0.04 * e for e in eased_list]
            cxs = [0.50 - (ex - sx) * e * 0.45 for e in eased_list]
            canvas = self._crop_plane_batch(tex["bg_plane"], (w, h), zooms, cxs, [0.50] * batch_n)
            sw_p, sh_p = max(16, vw // 4), max(16, vh // 4)
            sheen = tex["glass_sheen"]
            sheen_w = int(sheen.shape[3])
            sheen_y = (vh - int(sheen.shape[2])) // 2
            dark_tint = tex["glass_dark_tint"]
            fg_rgba = tex["glass_fg_rgba"]
            fg_a = fg_rgba[:, 3:4] / 255.0
            fg_rgb = fg_rgba[:, :3]
            mask = tex["glass_mask"]

            for b, eased in enumerate(eased_list):
                fg_dx = (ex - sx) * eased
                px = max(4, min(w - vw - 4, (w - vw) // 2 + int(round(fg_dx * w * 0.16))))
                py = max(4, min(h - vh - 4, int(h * card_cy_ratio) - vh // 2))
                patch = canvas[b : b + 1, :, py : py + vh, px : px + vw]
                small = F.interpolate(patch.float(), size=(sh_p, sw_p), mode="bilinear", align_corners=False)
                blurred_small = self._gaussian_blur_2d(small.to(dtype=self.work_dtype), sigma=6.0)
                blurred = F.interpolate(
                    blurred_small.float(), size=(vh, vw), mode="bilinear", align_corners=False
                ).to(dtype=self.work_dtype)
                vitrine = blurred * 0.58 + dark_tint * 0.42
                vitrine = vitrine * (1.0 - fg_a) + fg_rgb * fg_a
                sheen_x = int(round(-sheen_w * 0.4 + (vw + sheen_w * 0.8) * eased))
                self._paste_rgba_single(vitrine, sheen, sheen_x, sheen_y)
                canvas[b : b + 1, :, py : py + vh, px : px + vw] = patch * (1.0 - mask) + vitrine * mask
            return canvas

        if mode == "medium_format_slide":
            zooms = [1.10 - 0.04 * e for e in eased_list]
            cxs = [0.50 + (ex - sx) * e * 0.35 for e in eased_list]
            canvas = self._crop_plane_batch(tex["bg_plane"], (w, h), zooms, cxs, [0.50] * batch_n)
            slide_card = tex["mf_slide_card"]
            sh_orig, sw_orig = float(slide_card.shape[2]), float(slide_card.shape[3])
            for b, eased in enumerate(eased_list):
                scale_s = 0.96 + 0.05 * eased
                cw = max(1.0, sw_orig * scale_s)
                ch = max(1.0, sh_orig * scale_s)
                px = (w - cw) * 0.5 + (eased - 0.5) * 18.0 * sf
                py = max(8.0, h * card_cy_ratio - ch * 0.5)
                self._paste_rgba_single(canvas[b : b + 1], slide_card, px, py, dst_w=cw, dst_h=ch)
            return canvas

        if mode == "floating_tilt_plate":
            zooms = [1.10 - 0.04 * e for e in eased_list]
            cxs = [0.52 - 0.04 * e for e in eased_list]
            canvas = self._crop_plane_batch(tex["bg_plane"], (w, h), zooms, cxs, [0.50] * batch_n)
            framed_t = tex["tilt_framed_rgba"]
            shadow_q = tex["tilt_shadow_alpha_q"]
            fh, fw = int(framed_t.shape[2]), int(framed_t.shape[3])
            sw_sh, sh_sh = tex["tilt_shadow_orig_size"]
            sh_q_h, sh_q_w = int(shadow_q.shape[2]), int(shadow_q.shape[3])
            sh_ratio_w = sw_sh / max(1.0, float(fw))
            sh_ratio_h = sh_sh / max(1.0, float(fh))
            fg_src = [(0.0, 0.0), (float(fw), 0.0), (float(fw), float(fh)), (0.0, float(fh))]
            sh_src_q = [(0.0, 0.0), (float(sh_q_w), 0.0), (float(sh_q_w), float(sh_q_h)), (0.0, float(sh_q_h))]

            sh_geom: list[tuple[float, float, float, float, float, int, int, int, int]] = []
            fg_geom: list[tuple[float, float, float, float, float, int, int, int, int]] = []
            for eased in eased_list:
                yaw_norm = 0.095 * (1.0 - 0.85 * eased)
                s_out = 0.95 + 0.045 * eased
                half_w = fw * s_out * (1.0 - 0.14 * abs(yaw_norm)) * 0.5
                half_h_l = (fh * s_out * 0.5) * (1.0 + yaw_norm)
                half_h_r = (fh * s_out * 0.5) * (1.0 - yaw_norm)
                cx_out = w * (0.49 + 0.02 * eased)
                cy_out = h * card_cy_ratio - (1.0 - eased) * 6.0 * sf

                sh_off_x = 12.0 * sf + 14.0 * sf * (1.0 - eased)
                sh_off_y = 18.0 * sf
                sh_cx, sh_cy = cx_out + sh_off_x, cy_out + sh_off_y
                sh_hw = half_w * sh_ratio_w
                sh_hhl, sh_hhr = half_h_l * sh_ratio_h, half_h_r * sh_ratio_h
                sb0 = max(0, int(math.floor(sh_cx - sh_hw)) - 2)
                sb1 = min(w, int(math.ceil(sh_cx + sh_hw)) + 2)
                st0 = max(0, int(math.floor(sh_cy - max(sh_hhl, sh_hhr))) - 2)
                st1 = min(h, int(math.ceil(sh_cy + max(sh_hhl, sh_hhr))) + 2)
                sh_geom.append((sh_cx, sh_cy, sh_hw, sh_hhl, sh_hhr, sb0, sb1, st0, st1))

                bx0 = max(0, int(math.floor(cx_out - half_w)) - 2)
                bx1 = min(w, int(math.ceil(cx_out + half_w)) + 2)
                by0 = max(0, int(math.floor(cy_out - max(half_h_l, half_h_r))) - 2)
                by1 = min(h, int(math.ceil(cy_out + max(half_h_l, half_h_r))) + 2)
                fg_geom.append((cx_out, cy_out, half_w, half_h_l, half_h_r, bx0, bx1, by0, by1))

            valid_sh = [b_i for b_i, g in enumerate(sh_geom) if g[6] > g[5] + 4 and g[8] > g[7] + 4]
            if valid_sh:
                s_ux0 = min(sh_geom[b_i][5] for b_i in valid_sh)
                s_ux1 = max(sh_geom[b_i][6] for b_i in valid_sh)
                s_uy0 = min(sh_geom[b_i][7] for b_i in valid_sh)
                s_uy1 = max(sh_geom[b_i][8] for b_i in valid_sh)
                s_uw, s_uh = s_ux1 - s_ux0, s_uy1 - s_uy0
                if s_uw > 4 and s_uh > 4:
                    qs_w, qs_h = max(8, s_uw // 4), max(8, s_uh // 4)
                    sx_q, sy_q = qs_w / float(s_uw), qs_h / float(s_uh)
                    sh_coeffs_list: list[tuple[float, ...]] = []
                    for b_i in valid_sh:
                        sh_cx, sh_cy, sh_hw, sh_hhl, sh_hhr, _, _, _, _ = sh_geom[b_i]
                        sh_dst_q = [
                            ((sh_cx - sh_hw - s_ux0) * sx_q, (sh_cy - sh_hhl - s_uy0) * sy_q),
                            ((sh_cx + sh_hw - s_ux0) * sx_q, (sh_cy - sh_hhr - s_uy0) * sy_q),
                            ((sh_cx + sh_hw - s_ux0) * sx_q, (sh_cy + sh_hhr - s_uy0) * sy_q),
                            ((sh_cx - sh_hw - s_ux0) * sx_q, (sh_cy + sh_hhl - s_uy0) * sy_q),
                        ]
                        sh_coeffs_list.append(_solve_perspective_coeffs(sh_dst_q, sh_src_q))
                    sh_warped_q = self._warp_perspective_batch(shadow_q, qs_w, qs_h, sh_coeffs_list)
                    sh_alpha = F.interpolate(
                        sh_warped_q.float(), size=(s_uh, s_uw), mode="bilinear", align_corners=False
                    ).to(dtype=self.work_dtype)
                    if len(valid_sh) == batch_n:
                        canvas[:, :, s_uy0:s_uy1, s_ux0:s_ux1] = (
                            canvas[:, :, s_uy0:s_uy1, s_ux0:s_ux1] * (1.0 - sh_alpha)
                        )
                    else:
                        idx_t = torch.tensor(valid_sh, device=self.device, dtype=torch.long)
                        canvas[idx_t, :, s_uy0:s_uy1, s_ux0:s_ux1] = (
                            canvas[idx_t, :, s_uy0:s_uy1, s_ux0:s_ux1] * (1.0 - sh_alpha)
                        )

            valid_fg = [b_i for b_i, g in enumerate(fg_geom) if g[6] > g[5] + 4 and g[8] > g[7] + 4]
            if valid_fg:
                f_ux0 = min(fg_geom[b_i][5] for b_i in valid_fg)
                f_ux1 = max(fg_geom[b_i][6] for b_i in valid_fg)
                f_uy0 = min(fg_geom[b_i][7] for b_i in valid_fg)
                f_uy1 = max(fg_geom[b_i][8] for b_i in valid_fg)
                f_uw, f_uh = f_ux1 - f_ux0, f_uy1 - f_uy0
                if f_uw > 4 and f_uh > 4:
                    fg_coeffs_list: list[tuple[float, ...]] = []
                    for b_i in valid_fg:
                        cx_out, cy_out, half_w, half_h_l, half_h_r, _, _, _, _ = fg_geom[b_i]
                        fg_dst = [
                            (cx_out - half_w - f_ux0, cy_out - half_h_l - f_uy0),
                            (cx_out + half_w - f_ux0, cy_out - half_h_r - f_uy0),
                            (cx_out + half_w - f_ux0, cy_out + half_h_r - f_uy0),
                            (cx_out - half_w - f_ux0, cy_out + half_h_l - f_uy0),
                        ]
                        fg_coeffs_list.append(_solve_perspective_coeffs(fg_dst, fg_src))
                    fg_warped = self._warp_perspective_batch(framed_t, f_uw, f_uh, fg_coeffs_list)
                    a = fg_warped[:, 3:4] / 255.0
                    if len(valid_fg) == batch_n:
                        roi = canvas[:, :, f_uy0:f_uy1, f_ux0:f_ux1]
                        canvas[:, :, f_uy0:f_uy1, f_ux0:f_ux1] = roi * (1.0 - a) + fg_warped[:, :3] * a
                    else:
                        idx_t = torch.tensor(valid_fg, device=self.device, dtype=torch.long)
                        roi = canvas[idx_t, :, f_uy0:f_uy1, f_ux0:f_ux1]
                        canvas[idx_t, :, f_uy0:f_uy1, f_ux0:f_ux1] = roi * (1.0 - a) + fg_warped[:, :3] * a
            return canvas

        if mode == "criterion_atelier_split":
            at = ctx["atelier"]
            lw, rw = int(at["left_w"]), int(at["right_w"])
            th, bh = int(at["top_h"]), int(at["bot_h"])
            seam_px = int(at["seam_px"])
            canvas = torch.empty((batch_n, 3, h, w), device=self.device, dtype=self.work_dtype)
            canvas[:, 0] = 14.0
            canvas[:, 1] = 16.0
            canvas[:, 2] = 20.0
            l_crop = self._crop_plane_batch(
                tex["at_left"], (lw, h), [1.0 + 0.075 * e for e in eased_list], [0.49 + 0.02 * e for e in eased_list], [0.50] * batch_n
            )
            rt_crop = self._crop_plane_batch(
                tex["at_rtop"], (rw, th), [1.075 - 0.075 * e for e in eased_list], [0.52 - 0.03 * e for e in eased_list], [0.50] * batch_n
            )
            rb_crop = self._crop_plane_batch(
                tex["at_rbot"], (rw, bh), [1.0 + 0.09 * e for e in eased_list], [0.50] * batch_n, [0.50] * batch_n
            )
            canvas[:, :, :, :lw] = l_crop
            rx0 = lw + seam_px
            canvas[:, :, :th, rx0 : rx0 + rw] = rt_crop
            ry0 = th + seam_px
            canvas[:, :, ry0 : ry0 + bh, rx0 : rx0 + rw] = rb_crop
            hair = torch.tensor([122.0, 118.0, 110.0], device=self.device, dtype=self.work_dtype).view(1, 3, 1)
            vx = lw + seam_px // 2
            hy = th + seam_px // 2
            if 0 <= vx < w:
                canvas[:, :, :, vx] = hair
            if 0 <= hy < h:
                canvas[:, :, hy, lw + seam_px : w] = hair
            return canvas

        if mode == "passepartout_shadowbox":
            sb = ctx["shadowbox"]
            wx, wy, ww, wh = int(sb["wx"]), int(sb["wy"]), int(sb["ww"]), int(sb["wh"])
            z_ins = [1.00 + 0.055 * e for e in eased_list]
            cx_ins = [sx + (ex - sx) * e * 0.65 for e in eased_list]
            cy_ins = [sy + (ey - sy) * e * 0.65 for e in eased_list]
            win_crops = self._crop_plane_batch(tex["sb_photo_over"], (ww, wh), z_ins, cx_ins, cy_ins)
            rm = tex["sb_recess_mask"]
            win_crops = win_crops * (1.0 - rm) + tex["sb_recess_dark"] * rm

            z_outs = [1.00 + 0.020 * e for e in eased_list]
            cx_outs = [0.50 + (ex - sx) * 0.12 * (e - 0.5) for e in eased_list]
            cy_outs = [0.50 + (ey - sy) * 0.10 * (e - 0.5) for e in eased_list]
            board_batch = tex["sb_board_rgb"].expand(batch_n, -1, -1, -1).clone()
            board_batch[:, :, wy : wy + wh, wx : wx + ww] = win_crops
            return self._crop_plane_batch(board_batch, (w, h), z_outs, cx_outs, cy_outs)

        if mode == "kinfolk_linen_folio":
            kf = ctx["kinfolk_folio"]
            px, py, pw, ph = int(kf["px"]), int(kf["py"]), int(kf["pw"]), int(kf["ph"])
            z_ins = [1.00 + 0.060 * e for e in eased_list]
            cx_ins = [sx + (ex - sx) * e * 0.70 for e in eased_list]
            cy_ins = [sy + (ey - sy) * e * 0.70 for e in eased_list]
            win_crops = self._crop_plane_batch(tex["folio_photo_over"], (pw, ph), z_ins, cx_ins, cy_ins)
            canvas = tex["folio_page_rgb"].expand(batch_n, -1, -1, -1).clone()
            canvas[:, :, py : py + ph, px : px + pw] = win_crops
            return canvas

        if mode == "panoramic_frieze_scroll":
            fr = ctx["frieze"]
            kb_cfg = ctx.get("kb")
            preset_val = getattr(kb_cfg, "preset", "pan_left_to_right") if kb_cfg is not None else "pan_left_to_right"
            fw_f, fh_f = float(fr["fw"]), float(fr["fh"])
            outer_pad_f = float(fr.get("outer_pad", 0.0))
            boxes = []
            for eased in eased_list:
                pan_p = (1.0 - eased) if preset_val == "pan_right_to_left" else eased
                pan_z = 1.005 + 0.018 * math.sin(math.pi * eased)
                view_h = fh_f / pan_z
                view_w = view_h * (float(w) / max(1.0, float(h)))
                if view_w > fw_f:
                    view_w = fw_f
                    view_h = view_w * (float(h) / max(1.0, float(w)))
                max_x0 = max(0.0, fw_f - view_w)
                x_margin = min(max_x0 * 0.5, outer_pad_f * 0.25)
                bx0 = x_margin + (max_x0 - 2.0 * x_margin) * pan_p
                by0 = max(0.0, (fh_f - view_h) * 0.5)
                boxes.append((bx0, by0, bx0 + view_w, by0 + view_h))
            return self._warp_extents_batch(tex["frieze_canvas_rgb"], (w, h), boxes)

        if mode == "atelier_layered_duo":
            zooms = [1.03 - 0.02 * e for e in eased_list]
            canvas = self._crop_plane_batch(tex["duo_bg_rgb"], (w, h), zooms, [0.50] * batch_n, [0.50] * batch_n)
            anc = tex["duo_anchor_rgba"]
            fg_c = tex["duo_fg_rgba"]
            anc_h, anc_w = float(anc.shape[2]), float(anc.shape[3])
            fg_h, fg_w = float(fg_c.shape[2]), float(fg_c.shape[3])
            has_card_f = bool(ctx.get("has_card"))
            for b, eased in enumerate(eased_list):
                s1 = 0.990 + 0.020 * eased
                w1 = max(1.0, anc_w * s1)
                h1 = max(1.0, anc_h * s1)
                x1 = w * 0.39 - w1 * 0.5 + (0.5 - eased) * 18.0 * sf
                y1 = max(8.0, h * (0.42 if has_card_f else 0.46) - h1 * 0.5)
                self._paste_rgba_single(canvas[b : b + 1], anc, x1, y1, dst_w=w1, dst_h=h1)

                s2 = 0.975 + 0.038 * eased
                w2 = max(1.0, fg_w * s2)
                h2 = max(1.0, fg_h * s2)
                x2 = w * 0.68 - w2 * 0.5 + (eased - 0.5) * 32.0 * sf
                y2 = max(12.0, h * (0.53 if has_card_f else 0.58) - h2 * 0.5 + (0.5 - eased) * 12.0 * sf)
                self._paste_rgba_single(canvas[b : b + 1], fg_c, x2, y2, dst_w=w2, dst_h=h2)
            return canvas

        if mode == "leica_frame_finder":
            zooms = [1.00 + 0.050 * e for e in eased_list]
            cxs = [sx + (ex - sx) * e * 0.55 for e in eased_list]
            cys = [sy + (ey - sy) * e * 0.55 for e in eased_list]
            canvas = self._crop_plane_batch(tex["leica_sharp_over"], (w, h), zooms, cxs, cys)
            sm = tex["leica_surround_mask"]
            canvas = canvas * (1.0 - sm) + tex["leica_dim_rgb"] * sm
            reticle = tex["leica_reticle_rgba"]
            locked_idx: list[int] = []
            for b, t_norm in enumerate(t_norms):
                lock_p = _ease_in_out_quintic(min(1.0, t_norm / 0.38))
                if lock_p >= 0.999:
                    locked_idx.append(b)
                else:
                    ret_scale = 1.0 + 0.026 * (1.0 - lock_p)
                    rw = max(1.0, w * ret_scale)
                    rh = max(1.0, h * ret_scale)
                    self._paste_rgba_single(canvas[b : b + 1], reticle, (w - rw) * 0.5, (h - rh) * 0.5, dst_w=rw, dst_h=rh)
            if locked_idx:
                ret_a = reticle[:, 3:4] / 255.0
                ret_rgb = reticle[:, :3]
                if len(locked_idx) == batch_n:
                    canvas = canvas * (1.0 - ret_a) + ret_rgb * ret_a
                else:
                    idx_t = torch.tensor(locked_idx, device=self.device, dtype=torch.long)
                    canvas[idx_t] = canvas[idx_t] * (1.0 - ret_a) + ret_rgb * ret_a
            return canvas

        if mode == "swiss_monograph_grid":
            sg = ctx["swiss_grid"]
            hx, hy, hw, hh = int(sg["hx"]), int(sg["hy"]), int(sg["hw"]), int(sg["hh"])
            dx, dy, dw, dh = int(sg["dx"]), int(sg["dy"]), int(sg["dw"]), int(sg["dh"])
            canvas = tex["sw_page_rgb"].expand(batch_n, -1, -1, -1).clone()
            h_crops = self._crop_plane_batch(
                tex["sw_hero_over"], (hw, hh), [1.00 + 0.065 * e for e in eased_list], [0.49 + 0.02 * e for e in eased_list], [0.50] * batch_n
            )
            d_crops = self._crop_plane_batch(
                tex["sw_det_over"], (dw, dh), [1.00 + 0.105 * e for e in eased_list], [0.50] * batch_n, [0.50 - 0.015 * e for e in eased_list]
            )
            canvas[:, :, hy : hy + hh, hx : hx + hw] = h_crops
            canvas[:, :, dy : dy + dh, dx : dx + dw] = d_crops
            return canvas

        if mode == "editorial_bookspread":
            from .ken_burns import _editorial_bookspread_camera_params

            bs = ctx["bookspread"]
            half_bw_w = float(bs["half_bw_w"])
            half_bh_w = float(bs["half_bh_w"])
            table_half_x = float(bs["table_half_x"])
            table_half_y = float(bs["table_half_y"])
            page_u_max = float(bs["page_u_max"])
            board_u_edge = float(bs["board_u_edge"])
            page_v_min = float(bs["page_v_min"])
            page_v_max = float(bs["page_v_max"])
            board_v_min = float(bs["board_v_min"])
            board_v_max = float(bs["board_v_max"])

            sx_g = tex["bs_sx"]
            sy_g = tex["bs_sy"]
            table_src = tex["bs_table_rgb"]
            book_src = tex["bs_book_rgba"]
            shadow_src = tex["bs_shadow_l"]
            spec_tint = tex["bs_spec_tint"]
            inv_page_u = 1.0 / max(1e-4, page_u_max)
            inv_u_ramp = 1.0 / max(1e-4, board_u_edge - page_u_max)
            inv_vt_ramp = 1.0 / max(1e-4, page_v_min - board_v_min)
            inv_vb_ramp = 1.0 / max(1e-4, board_v_max - page_v_max)
            slope_scale = 0.046 / max(1e-4, page_u_max * half_bw_w)

            out = torch.empty((batch_n, 3, h, w), device=self.device, dtype=self.work_dtype)
            # Micro-chunk frame-by-frame to bound 4K float32 grid_sample VRAM cleanly
            for b, eased in enumerate(eased_list):
                cam = _editorial_bookspread_camera_params(eased)
                cx_p, cy_p, cz_p = float(cam["cam_pos"][0]), float(cam["cam_pos"][1]), float(cam["cam_pos"][2])
                rx, ry, rz = float(cam["right"][0]), float(cam["right"][1]), float(cam["right"][2])
                ux, uy, uz = float(cam["down"][0]), float(cam["down"][1]), float(cam["down"][2])
                fx, fy, fz = float(cam["fwd"][0]), float(cam["fwd"][1]), float(cam["fwd"][2])
                f_len = float(cam["f_len"])
                lx, ly, lz = float(cam["light"][0]), float(cam["light"][1]), float(cam["light"][2])
                sh_dx, sh_dy = float(cam["sh_dx"]), float(cam["sh_dy"])

                dx = f_len * fx + sx_g * rx + sy_g * ux
                dy = f_len * fy + sx_g * ry + sy_g * uy
                dz = f_len * fz + sx_g * rz + sy_g * uz
                inv_len = torch.rsqrt((dx * dx + dy * dy + dz * dz).clamp_(min=1e-10))
                dx = dx * inv_len
                dy = dy * inv_len
                dz = dz * inv_len
                dz_safe = dz.clamp(max=-1e-4)

                # 1. Intersect walnut tabletop Z = 0 + soft studio cast shadow
                t0 = -cz_p / dz_safe
                x0 = cx_p + t0 * dx
                y0 = cy_p + t0 * dy

                t_grid = torch.stack(((x0 / table_half_x).clamp(-1.0, 1.0), (y0 / table_half_y).clamp(-1.0, 1.0)), dim=-1)
                bg_rgb = F.grid_sample(table_src, t_grid, mode="bilinear", padding_mode="zeros", align_corners=False)

                s_grid = torch.stack(((x0 - sh_dx) / table_half_x, (y0 - sh_dy) / table_half_y), dim=-1)
                sh_val = F.grid_sample(shadow_src, s_grid, mode="bilinear", padding_mode="zeros", align_corners=False) / 255.0
                bg_rgb = bg_rgb * (1.0 - 0.80 * sh_val)

                # 2. 3-iteration exact parallax relief-mapping onto curved 3D open hardcover album
                xb, yb = x0, y0
                for _ in range(3):
                    ub = xb / half_bw_w
                    vb = yb / half_bh_w
                    abs_u = ub.abs()
                    s_c = (abs_u * inv_page_u).clamp(0.0, 1.0)
                    h_arch = (1.0 - torch.exp(-torch.pow(s_c / 0.145, 1.45))) * (1.0 - 0.22 * (s_c - 0.34) ** 2)
                    z_page = 0.012 + 0.046 * h_arch
                    u_ramp = 1.0 - ((abs_u - page_u_max) * inv_u_ramp).clamp(0.0, 1.0)
                    vt_ramp = 1.0 - ((page_v_min - vb) * inv_vt_ramp).clamp(0.0, 1.0)
                    vb_ramp = 1.0 - ((vb - page_v_max) * inv_vb_ramp).clamp(0.0, 1.0)
                    p_env = u_ramp * vt_ramp * vb_ramp
                    in_bd = ((abs_u <= 1.0) & (vb.abs() <= 1.0)).to(dtype=torch.float32)
                    zh = (0.008 + (z_page - 0.008) * p_env) * in_bd
                    tk = (zh - cz_p) / dz_safe
                    xb = cx_p + tk * dx
                    yb = cy_p + tk * dy

                ub = xb / half_bw_w
                vb = yb / half_bh_w
                abs_u = ub.abs()
                s_fin = (abs_u * inv_page_u).clamp(0.0, 1.0)
                u_ramp = 1.0 - ((abs_u - page_u_max) * inv_u_ramp).clamp(0.0, 1.0)
                vt_ramp = 1.0 - ((page_v_min - vb) * inv_vt_ramp).clamp(0.0, 1.0)
                vb_ramp = 1.0 - ((vb - page_v_max) * inv_vb_ramp).clamp(0.0, 1.0)
                page_env = u_ramp * vt_ramp * vb_ramp

                b_grid = torch.stack((ub, vb), dim=-1)
                bk_rgba = F.grid_sample(book_src, b_grid, mode="bilinear", padding_mode="zeros", align_corners=False)
                bk_rgb = bk_rgba[:, :3]
                bk_a = (bk_rgba[:, 3:4] / 255.0).clamp(0.0, 1.0)

                # 3. Physically-based 3D curved lighting across BOTH cotton-rag paper & printed photos
                eps = 0.006
                s_p = (s_fin + eps).clamp(0.0, 1.0)
                s_m = (s_fin - eps).clamp(0.0, 1.0)
                hp = (1.0 - torch.exp(-torch.pow(s_p / 0.145, 1.45))) * (1.0 - 0.22 * (s_p - 0.34) ** 2)
                hm = (1.0 - torch.exp(-torch.pow(s_m / 0.145, 1.45))) * (1.0 - 0.22 * (s_m - 0.34) ** 2)
                dh_ds = (hp - hm) / (s_p - s_m).clamp(min=1e-4)
                slope_x = torch.sign(ub) * slope_scale * dh_ds * page_env
                nx_s = -slope_x
                inv_n = torch.rsqrt(nx_s * nx_s + 1.0)
                nx_s = nx_s * inv_n
                nz_s = inv_n

                ndotl = (nx_s * lx + nz_s * lz).clamp(0.0, 1.0)
                diff = 0.79 + 0.27 * ndotl
                ao = 1.0 - 0.31 * torch.exp(-torch.pow(s_fin / 0.052, 1.45)) * page_env
                win_grad = 1.0 + 0.045 * (-ub * 0.65 - vb * 0.35)

                hx = lx - dx
                hy = ly - dy
                hz = lz - dz
                inv_h = torch.rsqrt((hx * hx + hy * hy + hz * hz).clamp_(min=1e-8))
                ndoth = ((nx_s * hx + nz_s * hz) * inv_h).clamp(0.0, 1.0)
                spec = torch.pow(ndoth, 16.0) * 14.0 * (0.30 + 0.70 * page_env) * ao

                shade = (diff * ao * win_grad).unsqueeze(1)
                lit_book = (bk_rgb * shade + spec.unsqueeze(1) * spec_tint).clamp(0.0, 255.0)
                comp_f = (bg_rgb * (1.0 - bk_a) + lit_book * bk_a).clamp(0.0, 255.0)
                out[b : b + 1] = comp_f.to(dtype=self.work_dtype)
            return out

        if mode == "gallery_wall_triptych":
            gw = ctx["gallery_wall"]
            ww_f, wh_f = float(gw["wall_w"]), float(gw["wall_h"])
            boxes = []
            for eased in eased_list:
                view_h = wh_f * (0.96 - 0.035 * math.sin(math.pi * eased))
                view_w = view_h * (float(w) / max(1.0, float(h)))
                if view_w > ww_f:
                    view_w = ww_f
                    view_h = view_w * (float(h) / max(1.0, float(w)))
                max_x0 = max(0.0, ww_f - view_w)
                bx0 = max_x0 * (0.18 + 0.64 * eased)
                by0 = max(0.0, (wh_f - view_h) * 0.50)
                boxes.append((bx0, by0, bx0 + view_w, by0 + view_h))
            return self._warp_extents_batch(tex["gw_wall_rgb"], (w, h), boxes)

        if mode == "archival_lightbox_strip":
            lb = ctx["lightbox_strip"]
            sw_f, sh_f = float(lb["sw"]), float(lb["sh"])
            boxes = []
            for eased in eased_list:
                view_h = sh_f * (0.96 - 0.13 * eased)
                view_w = view_h * (float(w) / max(1.0, float(h)))
                if view_w > sw_f:
                    view_w = sw_f
                    view_h = view_w * (float(h) / max(1.0, float(w)))
                max_x0 = max(0.0, sw_f - view_w)
                bx0 = max_x0 * (0.20 + 0.34 * eased)
                by0 = max(0.0, (sh_f - view_h) * 0.49)
                boxes.append((bx0, by0, bx0 + view_w, by0 + view_h))
            return self._warp_extents_batch(tex["lb_strip_rgb"], (w, h), boxes)

        if mode == "optical_tilt_shift":
            zooms = [1.01 + 0.075 * e for e in eased_list]
            cxs = [0.49 + 0.025 * e for e in eased_list]
            cys = [0.51 - 0.025 * e for e in eased_list]
            s_c = self._crop_plane_batch(tex["ts_sharp_over"], (w, h), zooms, cxs, cys)
            b_c = self._crop_plane_batch(tex["ts_bokeh_over"], (w, h), zooms, cxs, cys)
            qw, qh = max(48, w // 4), max(27, h // 4)
            ny_q = torch.linspace(0.0, 1.0, qh, device=self.device, dtype=torch.float32).view(1, 1, qh, 1)
            nx_q = torch.linspace(0.0, 1.0, qw, device=self.device, dtype=torch.float32).view(1, 1, 1, qw)
            tilt_coord = ny_q * 0.992 - (nx_q - 0.5) * 0.122
            e_t = torch.tensor(eased_list, device=self.device, dtype=torch.float32).view(batch_n, 1, 1, 1)
            focus_y = 0.70 - 0.38 * e_t
            dist = (tilt_coord - focus_y).abs()
            lin = ((dist - 0.165 * 0.45) / (0.165 * 1.45)).clamp(0.0, 1.0)
            blur_q = lin * lin * (3.0 - 2.0 * lin)
            blur_w = F.interpolate(blur_q, size=(h, w), mode="bilinear", align_corners=False).to(dtype=self.work_dtype)
            return s_c * (1.0 - blur_w) + b_c * blur_w

        if mode == "darkroom_developer_reveal":
            dd = ctx["darkroom_dev"]
            zooms = [1.01 + 0.065 * e for e in eased_list]
            col_c = self._crop_plane_batch(tex["dd_color_over"], (w, h), zooms, [0.50] * batch_n, [0.49] * batch_n)
            bw_c = self._crop_plane_batch(tex["dd_bw_over"], (w, h), zooms, [0.50] * batch_n, [0.49] * batch_n)
            dev_ps = torch.tensor(
                [_ease_in_out_quintic(min(1.0, tn / 0.34)) for tn in t_norms], device=self.device, dtype=torch.float32
            ).view(batch_n, 1, 1, 1)
            luma = (0.299 * bw_c[:, 0:1].float() + 0.587 * bw_c[:, 1:2].float() + 0.114 * bw_c[:, 2:3].float()) / 255.0
            ink_rev = (dev_ps * 1.45 - luma * 0.45).clamp(0.0, 1.0).to(dtype=self.work_dtype)
            stage1 = tex["dd_paper_rgb"] * (1.0 - ink_rev) + bw_c * ink_rev

            col_ps = torch.tensor(
                [_ease_in_out_quintic(max(0.0, min(1.0, (tn - 0.22) / 0.58))) for tn in t_norms],
                device=self.device,
                dtype=torch.float32,
            ).view(batch_n, 1, 1, 1)
            qw, qh = max(48, w // 4), max(27, h // 4)
            ny_q = torch.linspace(0.0, 1.0, qh, device=self.device, dtype=torch.float32).view(1, 1, qh, 1)
            nx_q = torch.linspace(0.0, 1.0, qw, device=self.device, dtype=torch.float32).view(1, 1, 1, qw)
            fx_c, fy_c = dd["focal_xy"]
            rad = torch.sqrt(((nx_q - fx_c) * 1.70) ** 2 + ((ny_q - fy_c) * 2.00) ** 2)
            wave_r = col_ps * 1.85 - 0.18
            cm_q = ((wave_r - rad) / 0.42).clamp(0.0, 1.0)
            cm_q = cm_q * cm_q * (3.0 - 2.0 * cm_q)
            cm_full = F.interpolate(cm_q, size=(h, w), mode="bilinear", align_corners=False).to(dtype=self.work_dtype)
            return stage1 * (1.0 - cm_full) + col_c * cm_full

        if mode == "cinema_gate_reveal":
            cg = ctx["cinema_gate"]
            bar_h_target = int(cg["bar_h_target"])
            canvas = self._crop_plane_batch(
                tex["cg_photo_over"], (w, h), [1.00 + 0.075 * e for e in eased_list], [0.49 + 0.02 * e for e in eased_list], [0.50] * batch_n
            )
            sw_h, sh_h = max(48, w // 6), max(27, h // 6)
            small = F.interpolate(canvas.float(), size=(sh_h, sw_h), mode="bilinear", align_corners=False)
            luma = 0.299 * small[:, 0:1] + 0.587 * small[:, 1:2] + 0.114 * small[:, 2:3]
            hi = ((luma - 205.0) / 50.0).clamp(0.0, 1.0).to(dtype=self.work_dtype)
            hi_blur = self._gaussian_blur_2d(hi, sigma=4.0).clamp(0.0, 1.0)
            hi_full = F.interpolate(hi_blur.float(), size=(h, w), mode="bilinear", align_corners=False).to(dtype=self.work_dtype)
            hal_col = torch.tensor([255.0, 138.0, 74.0], device=self.device, dtype=self.work_dtype).view(1, 3, 1, 1)
            canvas = (canvas + hi_full * hal_col * 0.18).clamp(0.0, 255.0)

            bar_col = torch.tensor([8.0, 9.0, 12.0], device=self.device, dtype=self.work_dtype).view(1, 3, 1, 1)
            txt_rgba = tex["cg_txt_rgba"]
            txt_rgb = txt_rgba[:, :3]
            txt_a = txt_rgba[:, 3:4] / 255.0
            for b, t_norm in enumerate(t_norms):
                curt_p = _ease_in_out_quintic(min(1.0, t_norm / 0.34))
                cur_bar = int(round(bar_h_target + (h * 0.16) * (1.0 - curt_p)))
                if cur_bar > 0:
                    canvas[b : b + 1, :, :cur_bar, :] = bar_col
                    canvas[b : b + 1, :, h - cur_bar :, :] = bar_col
                t_alpha = _ease_in_out_quintic(max(0.0, min(1.0, (t_norm - 0.16) / 0.26)))
                if t_alpha > 0.01:
                    eff_a = txt_a * float(t_alpha)
                    canvas[b : b + 1] = canvas[b : b + 1] * (1.0 - eff_a) + txt_rgb * eff_a
            return canvas

        if mode == "prism_glass_refraction":
            base_c = self._crop_plane_batch(
                tex["pg_base_over"], (w, h), [1.01 + 0.070 * e for e in eased_list], [0.49 + 0.02 * e for e in eased_list], [0.50] * batch_n
            )
            rr = self._crop_plane_batch(
                tex["pg_soft_over"], (w, h), [1.04 + 0.070 * e for e in eased_list], [0.43 + 0.02 * e for e in eased_list], [0.50] * batch_n
            )
            rb = self._crop_plane_batch(
                tex["pg_soft_over"], (w, h), [1.04 + 0.070 * e for e in eased_list], [0.45 + 0.02 * e for e in eased_list], [0.50] * batch_n
            )
            refr = torch.cat((rr[:, 0:1], (rr[:, 1:2] + rb[:, 1:2]) * 0.5, rb[:, 2:3]), dim=1)
            qw, qh = max(48, w // 4), max(27, h // 4)
            ny_q = torch.linspace(0.0, 1.0, qh, device=self.device, dtype=torch.float32).view(1, 1, qh, 1)
            nx_q = torch.linspace(0.0, 1.0, qw, device=self.device, dtype=torch.float32).view(1, 1, 1, qw)
            sin_e = torch.tensor([math.sin(math.pi * e) for e in eased_list], device=self.device, dtype=torch.float32).view(batch_n, 1, 1, 1)
            edge_line = (0.85 - 0.055 * sin_e) - (ny_q - 0.5) * 0.24
            fm_q = ((nx_q - edge_line) / 0.045).clamp(0.0, 1.0)
            fm_q = fm_q * fm_q * (3.0 - 2.0 * fm_q)
            bev_q = torch.exp(-(((nx_q - edge_line) / 0.012) ** 2))
            fm = F.interpolate(fm_q, size=(h, w), mode="bilinear", align_corners=False).to(dtype=self.work_dtype)
            bev = F.interpolate(bev_q, size=(h, w), mode="bilinear", align_corners=False).to(dtype=self.work_dtype)
            spec = torch.tensor([255.0, 232.0, 198.0], device=self.device, dtype=self.work_dtype).view(1, 3, 1, 1)
            out = base_c * (1.0 - fm * 0.50) + refr * (fm * 0.50) + bev * spec * 0.24
            return out.clamp(0.0, 255.0)

        if mode == "venetian_sunbeam_pan":
            base_c = self._crop_plane_batch(
                tex["vn_base_over"], (w, h), [1.00 + 0.070 * e for e in eased_list], [0.50] * batch_n, [0.52 - 0.03 * e for e in eased_list]
            )
            qw, qh = max(48, w // 4), max(27, h // 4)
            ny_q = torch.linspace(0.0, 1.0, qh, device=self.device, dtype=torch.float32).view(1, 1, qh, 1)
            nx_q = torch.linspace(0.0, 1.0, qw, device=self.device, dtype=torch.float32).view(1, 1, 1, qw)
            e_t = torch.tensor(eased_list, device=self.device, dtype=torch.float32).view(batch_n, 1, 1, 1)
            diag = nx_q * 0.72 + ny_q * 0.69 - 0.14 * e_t
            slats = torch.pow((0.5 + 0.5 * torch.sin(diag * 26.0)).clamp(0.0, 1.0), 2.4)
            win_env = torch.exp(-(((nx_q - 0.38) / 0.62) ** 2 + ((ny_q - 0.36) / 0.60) ** 2))
            beam_q = slats * win_env * 0.22
            shade_q = 1.0 - (1.0 - slats) * win_env * 0.12

            # Vectorized microscopic dust motes at 1/4 res across entire batch
            mx0 = tex["vn_mx0"].view(1, -1, 1, 1)
            my0 = tex["vn_my0"].view(1, -1, 1, 1)
            m_rad = tex["vn_m_rad"].view(1, -1, 1, 1)
            m_ph = tex["vn_m_ph"].view(1, -1, 1, 1)
            cx_m = mx0 + 0.022 * torch.sin(m_ph + e_t * 4.2)
            cy_m = torch.remainder(my0 - 0.075 * e_t, 1.0)
            twinkle = 0.65 + 0.35 * torch.sin(m_ph + e_t * 7.2)
            aspect_r = float(w) / max(1.0, float(h))
            motes_acc_list = []
            for b in range(batch_n):
                r2 = (((nx_q - cx_m[b : b + 1]) * aspect_r) ** 2) + ((ny_q - cy_m[b : b + 1]) ** 2)
                m_sum = (torch.exp(-r2 / (m_rad * m_rad)) * twinkle[b : b + 1]).sum(dim=1, keepdim=True)
                motes_acc_list.append(m_sum)
            motes_q = torch.cat(motes_acc_list, dim=0).clamp(0.0, 1.2) * slats * win_env * 0.40

            beam_f = F.interpolate(beam_q, size=(h, w), mode="bilinear", align_corners=False).to(dtype=self.work_dtype)
            shade_f = F.interpolate(shade_q, size=(h, w), mode="bilinear", align_corners=False).to(dtype=self.work_dtype)
            motes_f = F.interpolate(motes_q, size=(h, w), mode="bilinear", align_corners=False).to(dtype=self.work_dtype)
            warm_sun = torch.tensor([255.0, 224.0, 168.0], device=self.device, dtype=self.work_dtype).view(1, 3, 1, 1)
            out = base_c * shade_f
            light = warm_sun * beam_f
            out = out + light * (1.0 - out / 255.0) + motes_f * warm_sun
            return out.clamp(0.0, 255.0)

        if mode == "vintage_postcard_deck":
            canvas = self._crop_plane_batch(
                tex["pd_desk_rgb"], (w, h), [1.02 - 0.02 * e for e in eased_list], [0.50] * batch_n, [0.50] * batch_n
            )
            c1, c2 = tex["pd_c1_rgba"], tex["pd_c2_rgba"]
            c1_w, c1_h = float(c1.shape[3]), float(c1.shape[2])
            c2_w, c2_h = float(c2.shape[3]), float(c2.shape[2])
            for b, (t_norm, eased) in enumerate(zip(t_norms, eased_list)):
                slide = _ease_in_out_quintic(min(1.0, t_norm / 0.62))
                x1 = w * (0.34 - 0.05 * slide) - c1_w * 0.5
                y1 = h * (0.50 - 0.014 * eased) - c1_h * 0.5
                x2 = w * (0.64 + 0.06 * slide) - c2_w * 0.5
                y2 = h * (0.52 + 0.014 * eased) - c2_h * 0.5
                self._paste_rgba_single(canvas[b : b + 1], c1, x1, y1)
                self._paste_rgba_single(canvas[b : b + 1], c2, x2, y2)
            return canvas

        if mode == "viewfinder_shutter_snap":
            canvas = torch.empty((batch_n, 3, h, w), device=self.device, dtype=self.work_dtype)
            vf_rgba = tex["ss_vf_rgba"]
            vf_a = vf_rgba[:, 3:4] / 255.0
            vf_rgb = vf_rgba[:, :3]
            shutter_col = torch.tensor([10.0, 11.0, 14.0], device=self.device, dtype=self.work_dtype).view(1, 3, 1, 1)
            for b, t_norm in enumerate(t_norms):
                if t_norm < 0.34:
                    p = _ease_in_out_quintic(t_norm / 0.34)
                    c = self._crop_plane_batch(tex["ss_live_over"], (w, h), [1.07 - 0.04 * p], [0.52 - 0.02 * p], [0.48 + 0.02 * p])
                    canvas[b : b + 1] = c * (1.0 - vf_a) + vf_rgb * vf_a
                elif t_norm < 0.368:
                    canvas[b : b + 1] = shutter_col
                else:
                    p2 = _ease_in_out_quintic((t_norm - 0.368) / 0.632)
                    canvas[b : b + 1] = self._crop_plane_batch(tex["ss_mat_rgb"], (w, h), [1.038 - 0.034 * p2], [0.50], [0.50])
            return canvas

        if mode == "accordion_leporello_fold":
            lp = ctx["leporello"]
            pw, ph = float(lp["pw"]), float(lp["ph"])
            canvas = tex["lp_bg_rgb"].expand(batch_n, -1, -1, -1).clone()
            src_pts = [(0.0, 0.0), (pw, 0.0), (pw, ph), (0.0, ph)]
            panels_t: list[torch.Tensor] = tex["lp_panels_rgba"]
            for i in range(3):
                geom_i: list[tuple[float, float, float, float, float, float, int, int, int, int, float]] = []
                for eased in eased_list:
                    fold = (1.0 - eased) * 0.34 + 0.045
                    eff_w = pw * math.cos(fold)
                    persp_dy = ph * 0.055 * fold
                    total_w = eff_w * 3.0
                    x0 = (w - total_w) * 0.5
                    cy_l = h * 0.50
                    ys_top = [cy_l - ph * 0.5 + persp_dy, cy_l - ph * 0.5 - persp_dy, cy_l - ph * 0.5 + persp_dy, cy_l - ph * 0.5 - persp_dy]
                    ys_bot = [cy_l + ph * 0.5 - persp_dy, cy_l + ph * 0.5 + persp_dy, cy_l + ph * 0.5 - persp_dy, cy_l + ph * 0.5 + persp_dy]
                    shades = [1.0 - 0.14 * fold, 1.0 + 0.04 * fold, 1.0 - 0.12 * fold]
                    lx, rx = x0 + i * eff_w, x0 + (i + 1) * eff_w
                    bx0 = max(0, int(math.floor(lx)) - 2)
                    bx1 = min(w, int(math.ceil(rx)) + 2)
                    by0 = max(0, int(math.floor(min(ys_top[i], ys_top[i + 1]))) - 2)
                    by1 = min(h, int(math.ceil(max(ys_bot[i], ys_bot[i + 1]))) + 2)
                    geom_i.append((lx, rx, ys_top[i], ys_top[i + 1], ys_bot[i + 1], ys_bot[i], bx0, bx1, by0, by1, shades[i]))
                ux0 = min(g[6] for g in geom_i)
                ux1 = max(g[7] for g in geom_i)
                uy0 = min(g[8] for g in geom_i)
                uy1 = max(g[9] for g in geom_i)
                if ux1 > ux0 + 2 and uy1 > uy0 + 2:
                    coeffs_list = [
                        _solve_perspective_coeffs(
                            [(g[0] - ux0, g[2] - uy0), (g[1] - ux0, g[3] - uy0), (g[1] - ux0, g[4] - uy0), (g[0] - ux0, g[5] - uy0)],
                            src_pts,
                        )
                        for g in geom_i
                    ]
                    warped = self._warp_perspective_batch(panels_t[i], ux1 - ux0, uy1 - uy0, coeffs_list)
                    shade_t = torch.tensor([g[10] for g in geom_i], device=self.device, dtype=self.work_dtype).view(batch_n, 1, 1, 1)
                    w_rgb = (warped[:, :3] * shade_t).clamp(0.0, 255.0)
                    a = warped[:, 3:4] / 255.0
                    roi = canvas[:, :, uy0:uy1, ux0:ux1]
                    canvas[:, :, uy0:uy1, ux0:ux1] = roi * (1.0 - a) + w_rgb * a
            return canvas

        if mode == "film_strip_sprocket_glide":
            strip_h = float(ctx["film_sprocket"]["strip_h"])
            boxes = []
            for eased in eased_list:
                view_zoom = 1.00 + 0.055 * eased
                vh = float(h) / view_zoom
                vw = float(w) / view_zoom
                max_y0 = max(0.0, strip_h - vh)
                y0 = max_y0 * (0.20 + 0.32 * eased)
                x0 = (float(w) - vw) * 0.5
                boxes.append((x0, y0, x0 + vw, y0 + vh))
            return self._warp_extents_batch(tex["fs_strip_rgb"], (w, h), boxes)

        if mode == "museum_acrylic_float":
            af = ctx["acrylic_float"]
            px0, py0, pw, ph, sm = int(af["px0"]), int(af["py0"]), int(af["pw"]), int(af["ph"]), int(af["sm"])
            board_batch = tex["af_wall_rgb"].expand(batch_n, -1, -1, -1).clone()
            sh_t, acr_t = tex["af_shadow_rgba"], tex["af_acrylic_rgba"]
            acr_a = acr_t[:, 3:4] / 255.0
            acr_rgb = acr_t[:, :3]
            for b, eased in enumerate(eased_list):
                sh_dx = (26.0 - 52.0 * eased) * sf
                sh_dy = (20.0 + 5.0 * math.sin(math.pi * eased)) * sf
                self._paste_rgba_single(board_batch[b : b + 1], sh_t, float(px0 - sm) + sh_dx, float(py0 - sm) + sh_dy)
            roi = board_batch[:, :, py0 : py0 + ph, px0 : px0 + pw]
            board_batch[:, :, py0 : py0 + ph, px0 : px0 + pw] = roi * (1.0 - acr_a) + acr_rgb * acr_a

            qw_a, qh_a = max(24, pw // 4), max(24, ph // 4)
            ny_a = torch.linspace(0.0, 1.0, qh_a, device=self.device, dtype=torch.float32).view(1, 1, qh_a, 1)
            nx_a = torch.linspace(0.0, 1.0, qw_a, device=self.device, dtype=torch.float32).view(1, 1, 1, qw_a)
            e_t = torch.tensor(eased_list, device=self.device, dtype=torch.float32).view(batch_n, 1, 1, 1)
            diag = (nx_a - (-0.25 + 1.50 * e_t)) + (ny_a - 0.5) * 0.38
            sheen_q = torch.exp(-((diag / 0.085) ** 2)) * 36.0
            sheen_full = F.interpolate(sheen_q, size=(ph, pw), mode="bilinear", align_corners=False).to(dtype=self.work_dtype)
            board_batch[:, :, py0 : py0 + ph, px0 : px0 + pw] = (
                board_batch[:, :, py0 : py0 + ph, px0 : px0 + pw] + sheen_full
            ).clamp(0.0, 255.0)
            return self._crop_plane_batch(board_batch, (w, h), [1.00 + 0.028 * e for e in eased_list], [0.50] * batch_n, [0.50] * batch_n)

        if mode == "kinetic_triptych_reveal":
            kt = ctx["kinetic_triptych"]
            col_ws: list[int] = kt["col_ws"]
            xs: list[int] = kt["xs"]
            cols_t: list[torch.Tensor] = tex["kt_cols_over"]
            canvas = torch.empty((batch_n, 3, h, w), device=self.device, dtype=self.work_dtype)
            canvas[:, 0] = 16.0
            canvas[:, 1] = 18.0
            canvas[:, 2] = 22.0
            starts = [0.0, 0.10, 0.20]
            for i in range(3):
                zooms_i = (
                    [1.00 + 0.085 * e for e in eased_list]
                    if i == 0
                    else ([1.085 - 0.075 * e for e in eased_list] if i == 1 else [1.01 + 0.075 * e for e in eased_list])
                )
                patches = self._crop_plane_batch(cols_t[i], (col_ws[i], h), zooms_i, [0.50] * batch_n, [0.50] * batch_n)
                x_s = xs[i]
                cw = col_ws[i]
                for b, t_norm in enumerate(t_norms):
                    p = _ease_in_out_quintic(max(0.0, min(1.0, (t_norm - starts[i]) / 0.36)))
                    if p <= 0.005:
                        continue
                    vis_h = max(2, int(round(h * p)))
                    if i == 1:
                        canvas[b, :, :vis_h, x_s : x_s + cw] = patches[b, :, h - vis_h :, :]
                    else:
                        canvas[b, :, h - vis_h :, x_s : x_s + cw] = patches[b, :, :vis_h, :]
            return canvas

        # gallery_frame & full_bleed (and any default)
        zooms = [s_zoom + (e_zoom - s_zoom) * e for e in eased_list]
        cxs = [sx + (ex - sx) * e for e in eased_list]
        cys = [sy + (ey - sy) * e for e in eased_list]
        return self._crop_plane_batch(tex["base_static_img"], (w, h), zooms, cxs, cys)

    def _apply_overlay_fx_batch(
        self,
        canvas: torch.Tensor,
        t_norms: list[float],
        frame_indices: list[int],
    ) -> torch.Tensor:
        """Apply composable atmospheric finisher matching `_apply_overlay_fx`."""
        tex = self._textures
        fx_type = tex.get("fx_type", "none")
        if fx_type == "none":
            return canvas

        batch_n = len(t_norms)
        w, h = self.width, self.height

        e_fx_list = [_ease_in_out_quintic(t) for t in t_norms]

        if fx_type == "golden_light_leak":
            # Black-preserving optical screen blend matching CPU reference
            leak = tex["fx_leak"]
            screened = canvas + leak - (canvas * leak) / 255.0
            weights = torch.tensor(
                [0.22 + 0.14 * math.sin(math.pi * e) for e in e_fx_list], device=self.device, dtype=self.work_dtype
            ).view(batch_n, 1, 1, 1)
            return canvas * (1.0 - weights) + screened * weights

        if fx_type == "museum_spotlight":
            m = tex["fx_spot_mask"]
            return canvas * (1.0 - m) + tex["fx_spot_dark"] * m

        if fx_type == "champagne_bokeh":
            # Soft elliptical anamorphic optical bokeh disks with black-preserving screen blend
            sw, sh = max(64, w // 4), max(36, h // 4)
            orbs = (self.ctx.get("fx_assets") or {}).get("orbs") or []
            if not orbs:
                return canvas
            yy, xx = torch.meshgrid(
                torch.arange(sh, device=self.device, dtype=torch.float32),
                torch.arange(sw, device=self.device, dtype=torch.float32),
                indexing="ij",
            )
            acc_batch = torch.zeros((batch_n, 1, sh, sw), device=self.device, dtype=torch.float32)
            for b, e_fx in enumerate(e_fx_list):
                acc = torch.zeros((sh, sw), device=self.device, dtype=torch.float32)
                for ox, oy, rad, alpha, phase in orbs:
                    cx = ((ox + 0.028 * math.sin(phase + e_fx * 3.6)) % 1.0) * sw
                    cy = ((oy - 0.085 * e_fx) % 1.0) * sh
                    rx_s = max(3.0, float(rad) / 4.2)
                    ry_s = rx_s * 1.24
                    pulse = (alpha / 255.0) * (0.72 + 0.28 * math.sin(phase + e_fx * 5.2))
                    r2 = ((xx - cx) / rx_s) ** 2 + ((yy - cy) / ry_s) ** 2
                    disk = (1.0 - r2).clamp(0.0, 1.0)
                    acc = acc + (disk * disk) * pulse * 0.85
                acc_batch[b, 0] = acc.clamp(0.0, 1.0)
            tint = torch.tensor([255.0, 224.0, 150.0], device=self.device, dtype=self.work_dtype).view(1, 3, 1, 1)
            bokeh_small = (acc_batch.to(dtype=self.work_dtype) * tint).clamp(0.0, 255.0)
            bokeh_blur = self._gaussian_blur_2d(bokeh_small, sigma=2.0)
            bokeh_full = F.interpolate(bokeh_blur.float(), size=(h, w), mode="bilinear", align_corners=False).to(dtype=self.work_dtype)
            return canvas + bokeh_full - (canvas * bokeh_full) / 255.0

        if fx_type == "nostalgic_film_grain":
            grains: list[torch.Tensor] = tex["fx_grains"]
            g_batch = torch.cat([grains[idx % len(grains)] for idx in frame_indices], dim=0)
            return canvas * 0.935 + g_batch * 0.065

        if fx_type == "anamorphic_streak":
            sw, sh = max(48, w // 8), max(27, h // 8)
            small = F.interpolate(canvas.float(), size=(sh, sw), mode="bilinear", align_corners=False)
            luma = 0.299 * small[:, 0:1] + 0.587 * small[:, 1:2] + 0.114 * small[:, 2:3]
            hi = ((luma - 205.0) / 50.0).clamp(0.0, 1.0)
            streak_x = hi.clone()
            for shift in (2, 5, 9, 14, 20):
                if shift < sw:
                    left_s = F.pad(hi[:, :, :, shift:], (0, shift, 0, 0), mode="constant", value=0.0)
                    right_s = F.pad(hi[:, :, :, :-shift], (shift, 0, 0, 0), mode="constant", value=0.0)
                    streak_x = streak_x + 0.45 * (left_s + right_s)
            streak_x = (streak_x * 0.28).clamp(0.0, 1.0)
            tint = torch.tensor([135.0, 195.0, 255.0], device=self.device, dtype=torch.float32).view(1, 3, 1, 1)
            dyn_small = streak_x * tint
            dyn_full = F.interpolate(dyn_small, size=(h, w), mode="bilinear", align_corners=False).to(dtype=self.work_dtype)
            # PIL ImageChops.screen in [0, 255]: a + b - a*b/255
            s_ref = tex["fx_streak"]
            combined_flare = dyn_full + s_ref - (dyn_full * s_ref) / 255.0
            screened = canvas + combined_flare - (canvas * combined_flare) / 255.0
            weights = torch.tensor(
                [0.42 + 0.20 * math.sin(math.pi * t) for t in t_norms], device=self.device, dtype=self.work_dtype
            ).view(batch_n, 1, 1, 1)
            return canvas * (1.0 - weights) + screened * weights

        if fx_type == "prism_chromatic_edge":
            dxs = [max(2.0, min(w * 0.012, (4.0 + 1.5 * math.sin(math.pi * t)) * self.scale_factor)) for t in t_norms]
            dys = [dx * (h / max(1.0, float(w))) for dx in dxs]
            r_boxes = [(dx, dy, float(w) - dx, float(h) - dy) for dx, dy in zip(dxs, dys)]
            b_boxes = [(0.0, 0.0, float(w) - 0.5 * dx, float(h) - 0.5 * dy) for dx, dy in zip(dxs, dys)]
            r_list = [
                self._warp_extents_batch(canvas[b : b + 1, 0:1], (w, h), [r_boxes[b]])
                for b in range(batch_n)
            ]
            b_list = [
                self._warp_extents_batch(canvas[b : b + 1, 2:3], (w, h), [b_boxes[b]])
                for b in range(batch_n)
            ]
            ca_img = torch.cat((torch.cat(r_list, dim=0), canvas[:, 1:2], torch.cat(b_list, dim=0)), dim=1)
            m = tex["fx_edge_mask"]
            return ca_img * m + canvas * (1.0 - m)

        if fx_type == "velvet_vignette_rembrandt":
            km, krgb = tex["fx_key_mask"], tex["fx_key_rgb"]
            vm, vrgb = tex["fx_vig_mask"], tex["fx_vig_rgb"]
            canvas = canvas * (1.0 - km) + krgb * km
            canvas = canvas * (1.0 - vm) + vrgb * vm
            return canvas

        if fx_type == "fine_art_rag_texture":
            return canvas * 0.945 + tex["fx_rag"] * 0.055

        if fx_type == "halation_bloom_35mm":
            sw, sh = max(48, w // 6), max(27, h // 6)
            small = F.interpolate(canvas.float(), size=(sh, sw), mode="bilinear", align_corners=False)
            luma = 0.299 * small[:, 0:1] + 0.587 * small[:, 1:2] + 0.114 * small[:, 2:3]
            hi = ((luma - 206.0) / 49.0).clamp(0.0, 1.0).to(dtype=self.work_dtype)
            halo_s = self._gaussian_blur_2d(hi, sigma=4.0).clamp(0.0, 1.0)
            tint = torch.tensor([255.0, 124.0, 68.0], device=self.device, dtype=torch.float32).view(1, 3, 1, 1)
            halo_full = F.interpolate(halo_s.float() * tint, size=(h, w), mode="bilinear", align_corners=False).to(
                dtype=self.work_dtype
            )
            screened = canvas + halo_full - (canvas * halo_full) / 255.0
            weights = torch.tensor(
                [0.24 + 0.08 * math.sin(math.pi * t) for t in t_norms], device=self.device, dtype=self.work_dtype
            ).view(batch_n, 1, 1, 1)
            return canvas * (1.0 - weights) + screened * weights

        if fx_type == "caustic_water_shimmer":
            fx = self.ctx.get("fx_assets") or {}
            dw = float(fx.get("dw", w))
            boxes_a = [((dw - w) * e, 0.0, (dw - w) * e + float(w), float(h)) for e in e_fx_list]
            boxes_b = [((dw - w) * (1.0 - e), 0.0, (dw - w) * (1.0 - e) + float(w), float(h)) for e in e_fx_list]
            crop_a = self._warp_extents_batch(tex["fx_shimmer_over"], (w, h), boxes_a)
            crop_b = self._warp_extents_batch(tex["fx_shimmer_over"], (w, h), boxes_b)
            anim_shimmer = crop_a * 0.62 + crop_b * 0.38
            screened = canvas + anim_shimmer - (canvas * anim_shimmer) / 255.0
            weights = torch.tensor(
                [0.11 + 0.055 * math.sin(math.pi * e) for e in e_fx_list], device=self.device, dtype=self.work_dtype
            ).view(batch_n, 1, 1, 1)
            return canvas * (1.0 - weights) + screened * weights

        if fx_type == "architectural_window_dapple":
            fx = self.ctx.get("fx_assets") or {}
            dw = float(fx.get("dw", w))
            boxes = []
            for e_fx in e_fx_list:
                x0 = (dw - w) * (1.0 - e_fx)
                boxes.append((x0, 0.0, x0 + float(w), float(h)))
            sun_m = self._warp_extents_batch(tex["fx_dapple_sun_over"], (w, h), boxes)
            shade_m = self._warp_extents_batch(tex["fx_dapple_shade_over"], (w, h), boxes)
            canvas = canvas * (1.0 - sun_m) + tex["fx_dapple_warm"] * sun_m
            canvas = canvas * (1.0 - shade_m) + tex["fx_dapple_shade"] * shade_m
            return canvas

        return canvas

    def _composite_frosted_card_batch(
        self,
        canvas: torch.Tensor,
        frame_indices: list[int],
        duration: float,
        fps: int,
    ) -> torch.Tensor:
        ctx = self.ctx
        if not ctx.get("has_card") or "card_fg_premul" not in self._textures:
            return canvas

        tex = self._textures
        fg_premul = tex["card_fg_premul"]
        fg_inv_a = tex["card_fg_inv_a"]
        card_mask = tex["card_mask"]
        dark_tint = tex["card_tint"]
        _, _, ph, pw = fg_premul.shape
        card_x = int(ctx["card_x"])
        card_y = int(ctx["card_y"])
        small_w = max(16, pw // 4)
        small_h = max(16, ph // 4)

        active: list[tuple[int, int, int, float]] = []
        for b, f_idx in enumerate(frame_indices):
            t_sec = f_idx / max(1.0, float(fps))
            rem_sec = max(0.0, duration - t_sec)
            entry_prog = _ease_in_out_quintic((t_sec - 0.15) / 0.55) if t_sec > 0.15 else 0.0
            exit_prog = _ease_in_out_quintic(min(1.0, rem_sec / 0.45))
            alpha_mult = min(entry_prog, exit_prog)
            if alpha_mult <= 0.04:
                continue

            slide_y = int(round((1.0 - entry_prog) * 16.0 * self.scale_factor))
            dst_x = max(0, min(self.width - pw, card_x))
            dst_y = max(0, min(self.height - ph, card_y + slide_y))
            active.append((b, dst_x, dst_y, alpha_mult))

        idx = 0
        n_active = len(active)
        while idx < n_active:
            b_start, dst_x, dst_y, _ = active[idx]
            end_idx = idx + 1
            while (
                end_idx < n_active
                and active[end_idx][0] == active[end_idx - 1][0] + 1
                and active[end_idx][1] == dst_x
                and active[end_idx][2] == dst_y
            ):
                end_idx += 1
            b_end = active[end_idx - 1][0] + 1
            alphas = [active[j][3] for j in range(idx, end_idx)]
            k = b_end - b_start

            patches = canvas[b_start:b_end, :, dst_y : dst_y + ph, dst_x : dst_x + pw]
            small = F.interpolate(patches.float(), size=(small_h, small_w), mode="bilinear", align_corners=False)
            blurred_small = self._gaussian_blur_2d(small.to(dtype=self.work_dtype), sigma=5.0)
            blurred = F.interpolate(
                blurred_small.float(), size=(ph, pw), mode="bilinear", align_corners=False
            ).to(dtype=self.work_dtype)

            w_tint = max(0.0, min(1.0, float(ctx.get("card_tint_weight", 0.58))))
            frosted = blurred * (1.0 - w_tint) + dark_tint * w_tint
            frosted = frosted * fg_inv_a + fg_premul

            if all(am >= 0.98 for am in alphas):
                eff_mask: torch.Tensor = card_mask
            else:
                am_t = torch.tensor(
                    [1.0 if am >= 0.98 else am for am in alphas],
                    device=self.device,
                    dtype=self.work_dtype,
                ).view(k, 1, 1, 1)
                eff_mask = card_mask * am_t
            canvas[b_start:b_end, :, dst_y : dst_y + ph, dst_x : dst_x + pw] = (
                patches * (1.0 - eff_mask) + frosted * eff_mask
            )
            idx = end_idx

        return canvas

    def _render_batch_impl(
        self,
        frame_indices: list[int],
        total_frames: int,
        duration: float,
        fps: int,
        output_pix_fmt: Literal["rgb24", "p010le", "yuv420p"] = "rgb24",
        transition_in: Any = None,
        transition_out: Any = None,
        hlg_npl_nits: float = 380.0,
        pinned_dst: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        denom = max(1, total_frames - 1)
        t_norms = [f_idx / denom for f_idx in frame_indices]

        with self._accel_guard():
            with torch.no_grad():
                canvas = self._synthesize_base_modes(t_norms, duration=duration, fps=fps)
                canvas = self._apply_overlay_fx_batch(canvas, t_norms=t_norms, frame_indices=frame_indices)

                if self.mode == "cinema_anamorphic":
                    bar_h = int(self.ctx.get("anamorphic_bar_h") or 0)
                    if bar_h > 0:
                        bar_col = torch.tensor([4.0, 5.0, 8.0], device=self.device, dtype=self.work_dtype).view(1, 3, 1, 1)
                        canvas[:, :, :bar_h, :] = bar_col
                        canvas[:, :, self.height - bar_h :, :] = bar_col

                canvas = self._composite_frosted_card_batch(
                    canvas, frame_indices=frame_indices, duration=duration, fps=fps
                )
                if transition_in is not None or transition_out is not None:
                    canvas = _apply_gpu_transition_fades(
                        canvas,
                        frame_indices=frame_indices,
                        duration=duration,
                        fps=fps,
                        transition_in=transition_in,
                        transition_out=transition_out,
                    )

                if output_pix_fmt == "p010le":
                    gpu_out = _rgb_to_hlg_p010le_gpu(canvas, npl_nits=hlg_npl_nits)
                elif output_pix_fmt == "yuv420p":
                    gpu_out = _rgb_to_bt709_yuv420p_gpu(canvas)
                else:
                    gpu_out = canvas.clamp(0.0, 255.0).round().to(torch.uint8).permute(0, 2, 3, 1).contiguous()
                del canvas

                if pinned_dst is not None and self.device.type == "cuda" and tuple(pinned_dst.shape) == tuple(gpu_out.shape) and pinned_dst.dtype == gpu_out.dtype:
                    pinned_dst.copy_(gpu_out, non_blocking=True)
                    if self._cuda_stream is not None:
                        self._cuda_stream.synchronize()
                    return pinned_dst

                out_cpu = gpu_out.to("cpu", non_blocking=False)
                if self._cuda_stream is not None:
                    self._cuda_stream.synchronize()
                return out_cpu

    def render_batch_raw(
        self,
        frame_indices: list[int],
        total_frames: int,
        duration: float,
        fps: int,
        output_pix_fmt: Literal["rgb24", "p010le", "yuv420p"] = "rgb24",
        transition_in: Any = None,
        transition_out: Any = None,
        hlg_npl_nits: float = 380.0,
        pinned_dst: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Synthesize a batch of frames in `rgb24`, `p010le` (BT.2020 HLG), or `yuv420p` (BT.709 SDR)."""
        if not frame_indices:
            if output_pix_fmt == "p010le":
                return torch.empty((0, self.height * 3 // 2, self.width), dtype=_TORCH_UINT16)
            if output_pix_fmt == "yuv420p":
                return torch.empty((0, self.height * self.width * 3 // 2), dtype=torch.uint8)
            return torch.empty((0, self.height, self.width, 3), dtype=torch.uint8)

        try:
            return self._render_batch_impl(
                frame_indices=frame_indices,
                total_frames=total_frames,
                duration=duration,
                fps=fps,
                output_pix_fmt=output_pix_fmt,
                transition_in=transition_in,
                transition_out=transition_out,
                hlg_npl_nits=hlg_npl_nits,
                pinned_dst=pinned_dst,
            )
        except _TORCH_OOM_TYPES as exc:
            is_oom = (
                (getattr(torch, "OutOfMemoryError", None) is not None and isinstance(exc, torch.OutOfMemoryError))
                or (getattr(torch.cuda, "OutOfMemoryError", None) is not None and isinstance(exc, torch.cuda.OutOfMemoryError))
                or "out of memory" in str(exc).lower()
            )
            if self.device.type not in ("cuda", "mps") or not is_oom:
                raise
            try:
                if self.device.type == "cuda":
                    if self._cuda_stream is not None:
                        self._cuda_stream.synchronize()
                    torch.cuda.empty_cache()
                elif self.device.type == "mps":
                    torch.mps.synchronize()
                    torch.mps.empty_cache()
            except Exception:
                pass
            if len(frame_indices) <= 1:
                raise
            singles = [
                self._render_batch_impl(
                    frame_indices=[f_idx],
                    total_frames=total_frames,
                    duration=duration,
                    fps=fps,
                    output_pix_fmt=output_pix_fmt,
                    transition_in=transition_in,
                    transition_out=transition_out,
                    hlg_npl_nits=hlg_npl_nits,
                )
                for f_idx in frame_indices
            ]
            cat_out = torch.cat(singles, dim=0)
            if pinned_dst is not None and tuple(pinned_dst.shape) == tuple(cat_out.shape) and pinned_dst.dtype == cat_out.dtype:
                pinned_dst.copy_(cat_out)
                return pinned_dst
            return cat_out

    def render_batch_rgb(
        self,
        frame_indices: list[int],
        total_frames: int,
        duration: float,
        fps: int,
    ) -> torch.Tensor:
        """Synthesize a batch of frames and return contiguous CPU uint8 tensor `(B, H, W, 3)`."""
        if not frame_indices:
            return torch.empty((0, self.height, self.width, 3), dtype=torch.uint8)

        try:
            return self._render_batch_impl(
                frame_indices=frame_indices,
                total_frames=total_frames,
                duration=duration,
                fps=fps,
            )
        except _TORCH_OOM_TYPES as exc:
            is_oom = (
                (getattr(torch, "OutOfMemoryError", None) is not None and isinstance(exc, torch.OutOfMemoryError))
                or (getattr(torch.cuda, "OutOfMemoryError", None) is not None and isinstance(exc, torch.cuda.OutOfMemoryError))
                or "out of memory" in str(exc).lower()
            )
            if self.device.type not in ("cuda", "mps") or not is_oom:
                raise
            try:
                if self.device.type == "cuda":
                    if self._cuda_stream is not None:
                        self._cuda_stream.synchronize()
                    torch.cuda.empty_cache()
                elif self.device.type == "mps":
                    torch.mps.synchronize()
                    torch.mps.empty_cache()
            except Exception:
                pass
            if len(frame_indices) <= 1:
                raise
            singles = [
                self._render_batch_impl(
                    frame_indices=[f_idx],
                    total_frames=total_frames,
                    duration=duration,
                    fps=fps,
                )
                for f_idx in frame_indices
            ]
            return torch.cat(singles, dim=0)


def synthesize_batch_rgb_mps(
    compositor: MPSPhotoCompositor,
    frame_indices: list[int],
    total_frames: int,
    duration: float,
    fps: int,
) -> torch.Tensor:
    """Render specific frame indices using `MPSPhotoCompositor` -> CPU `uint8` `(B, H, W, 3)`."""
    return compositor.render_batch_rgb(
        frame_indices=frame_indices,
        total_frames=total_frames,
        duration=duration,
        fps=fps,
    )


def stream_photo_frames_to_pipe(
    ctx: dict[str, Any],
    total_frames: int,
    duration: float,
    fps: int,
    pipe_stdin: IO[bytes],
    batch_size: int = 8,
    device_override: Optional[str] = None,
    output_pix_fmt: Literal["rgb24", "p010le", "yuv420p"] = "rgb24",
    transition_in: Any = None,
    transition_out: Any = None,
    hlg_npl_nits: float = 380.0,
) -> None:
    """
    Synthesize photo clip frames in batches on GPU (CUDA/MPS) and stream contiguous rawvideo buffers
    (`rgb24`, GPU-native BT.2020 HLG `p010le`, or BT.709 `yuv420p`) into `pipe_stdin` through a
    bounded async queue (using pinned host staging buffers on CUDA) so GPU compute overlaps FFmpeg encoding.
    """
    comp = MPSPhotoCompositor(ctx=ctx, device_override=device_override)
    from ..hardware import get_mps_photo_batch_size

    mps_cap = get_mps_photo_batch_size(width=int(ctx.get("width", 0))) if comp.device.type == "mps" else 4
    eff_batch = (
        min(max(1, batch_size), mps_cap)
        if (comp.device.type != "cuda" and int(ctx.get("width", 0)) >= 3840)
        else max(1, batch_size)
    )
    q: queue.Queue[Optional[tuple[torch.Tensor, int, Optional[torch.Tensor]]]] = queue.Queue(maxsize=3)
    free_slots: queue.Queue[torch.Tensor] = queue.Queue(maxsize=3)
    use_pinned_pool = False
    if comp.device.type == "cuda" and total_frames > 0:
        try:
            w, h = comp.width, comp.height
            if output_pix_fmt == "p010le":
                slot_shape: tuple[int, ...] = (eff_batch, h * 3 // 2, w)
                slot_dtype = _TORCH_UINT16
            elif output_pix_fmt == "yuv420p":
                slot_shape = (eff_batch, h * w * 3 // 2)
                slot_dtype = torch.uint8
            else:
                slot_shape = (eff_batch, h, w, 3)
                slot_dtype = torch.uint8
            for _ in range(3):
                free_slots.put(torch.empty(slot_shape, dtype=slot_dtype, pin_memory=True))
            use_pinned_pool = True
        except Exception:
            use_pinned_pool = False

    stop_event = threading.Event()
    writer_error: list[BaseException] = []

    def _writer_loop() -> None:
        try:
            while True:
                item = q.get()
                if item is None:
                    return
                buf_tensor, n_frames, slot_owner = item
                try:
                    sub = buf_tensor[:n_frames]
                    arr_np = sub.numpy()
                    if not arr_np.flags["C_CONTIGUOUS"]:
                        arr_np = np.ascontiguousarray(arr_np)
                    mv = memoryview(arr_np)
                    pipe_stdin.write(mv)
                except (BrokenPipeError, OSError):
                    stop_event.set()
                    return
                finally:
                    del buf_tensor
                    if slot_owner is not None:
                        try:
                            free_slots.put_nowait(slot_owner)
                        except queue.Full:
                            pass
        except BaseException as exc:
            writer_error.append(exc)
            stop_event.set()

    writer = threading.Thread(target=_writer_loop, daemon=True)
    writer.start()

    try:
        for start_idx in range(0, total_frames, eff_batch):
            if stop_event.is_set():
                break
            batch_indices = list(range(start_idx, min(total_frames, start_idx + eff_batch)))
            n_cur = len(batch_indices)
            slot_owner: Optional[torch.Tensor] = None
            pinned_dst: Optional[torch.Tensor] = None
            if use_pinned_pool:
                while not stop_event.is_set():
                    try:
                        slot_owner = free_slots.get(timeout=0.2)
                        pinned_dst = slot_owner[:n_cur]
                        break
                    except queue.Empty:
                        continue
                if stop_event.is_set():
                    if slot_owner is not None:
                        try:
                            free_slots.put_nowait(slot_owner)
                        except queue.Full:
                            pass
                    break
            batch_out = comp.render_batch_raw(
                frame_indices=batch_indices,
                total_frames=total_frames,
                duration=duration,
                fps=fps,
                output_pix_fmt=output_pix_fmt,
                transition_in=transition_in,
                transition_out=transition_out,
                hlg_npl_nits=hlg_npl_nits,
                pinned_dst=pinned_dst,
            )
            pushed = False
            while not stop_event.is_set():
                try:
                    q.put((batch_out, n_cur, slot_owner), timeout=0.2)
                    pushed = True
                    break
                except queue.Full:
                    continue
            if not pushed and slot_owner is not None:
                try:
                    free_slots.put_nowait(slot_owner)
                except queue.Full:
                    pass
            del batch_out
    finally:
        for _ in range(10):
            if not writer.is_alive():
                break
            if stop_event.is_set():
                try:
                    while True:
                        q.get_nowait()
                except queue.Empty:
                    pass
            try:
                q.put(None, timeout=0.2)
                break
            except queue.Full:
                continue
        writer.join(timeout=5.0)
        comp.close()

    if writer_error:
        raise writer_error[0]
