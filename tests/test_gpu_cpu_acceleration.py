"""Tests for NVIDIA CUDA / NVDEC / NVENC acceleration, parallel SHA1-cached kinetic titles, and uniform HLG concat."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import subprocess

import numpy as np
from PIL import Image, ImageDraw
import pytest
import torch

from video_editing_ai import hardware
from video_editing_ai.models.schema import (
    EditTimeline,
    KenBurnsConfig,
    TimelineSettings,
    TitleOverlayItem,
    TransitionConfig,
    VisualTrackItem,
)
from video_editing_ai.renderer import ffmpeg_composer
from video_editing_ai.renderer.ken_burns import _prepare_photo_scene_context, _render_photo_frame_from_context
from video_editing_ai.renderer.kinetic_titles import compute_kinetic_roi
from video_editing_ai.renderer.mps_photo_compositor import MPSPhotoCompositor
from video_editing_ai.renderer.titles import render_title_frame


def _make_sample_photo(path: Path, width: int = 800, height: int = 600) -> Path:
    img = Image.new("RGB", (width, height), (34, 48, 72))
    draw = ImageDraw.Draw(img)
    for y in range(0, height, 4):
        c = int(40 + 180 * (y / max(1, height)))
        draw.line([(0, y), (width, y)], fill=(c, 85 + c // 4, 210 - c // 3), width=4)
    draw.rectangle([width // 5, height // 5, (width * 4) // 5, (height * 4) // 5], fill=(212, 188, 152))
    draw.ellipse([width // 3, height // 4, (width * 2) // 3, (height * 3) // 4], fill=(184, 68, 56))
    img.save(path, quality=94)
    return path


def test_hardware_policy_cuda_detection_and_render_worker_count(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify AI_EDITOR_ACCEL policies (auto/cuda/mps/cpu) and platform-aware render worker scaling."""
    try:
        monkeypatch.delenv("AI_EDITOR_MAX_WORKERS", raising=False)
        monkeypatch.setenv("AI_EDITOR_ACCEL", "cpu")
        hardware.reset_hardware_cache()
        cpu_prof = hardware.get_hardware_profile()
        assert cpu_prof.torch_device == "cpu"
        assert cpu_prof.has_cuda is False
        assert cpu_prof.has_mps is False
        assert cpu_prof.has_cuda_hwaccel is False
        assert cpu_prof.cuda_vram_gb == 0.0
        assert hardware.select_torch_device("cpu") == "cpu"

        if torch.cuda.is_available():
            monkeypatch.setenv("AI_EDITOR_ACCEL", "auto")
            hardware.reset_hardware_cache()
            auto_prof = hardware.get_hardware_profile()
            assert auto_prof.torch_device == "cuda"
            assert auto_prof.has_cuda is True
            assert auto_prof.has_mps is False
            assert auto_prof.cuda_vram_gb > 0.0
            assert auto_prof.discrete_gpu_name != ""
            assert hardware.select_torch_device("cuda") == "cuda"
            assert hardware.get_render_worker_count(auto_prof) >= 4
        else:
            assert hardware.select_torch_device("cuda") in ("cpu", "cuda")

        # Synthetic profile check for render worker scaling
        mac_prof = hardware.HardwareProfile(
            platform="darwin",
            arch="x86_64",
            cpu_count=16,
            accel_policy="auto",
            has_mps=True,
            torch_device="mps",
            has_amd_opencl=True,
            opencl_device_spec="Apple:GPU:1",
            has_videotoolbox_hwaccel=True,
            has_scale_vt=True,
            has_zscale=True,
            has_filter_units_bsf=True,
            best_hdr_encoder="hevc_videotoolbox",
            best_sdr_encoder="h264_videotoolbox",
            vt_supports_qscale_hdr=False,
            vt_supports_qscale_sdr=False,
            discrete_gpu_name="AMD Radeon Pro",
        )
        assert hardware.get_render_worker_count(mac_prof) == 4

        cuda_prof = hardware.HardwareProfile(
            platform="win32",
            arch="AMD64",
            cpu_count=32,
            accel_policy="auto",
            has_mps=False,
            torch_device="cuda",
            has_amd_opencl=False,
            opencl_device_spec="",
            has_videotoolbox_hwaccel=False,
            has_scale_vt=False,
            has_zscale=True,
            has_filter_units_bsf=True,
            best_hdr_encoder="hevc_nvenc",
            best_sdr_encoder="h264_nvenc",
            vt_supports_qscale_hdr=False,
            vt_supports_qscale_sdr=False,
            discrete_gpu_name="NVIDIA GeForce RTX 4080 SUPER",
            has_cuda=True,
            has_cuda_hwaccel=True,
            cuda_vram_gb=16.0,
        )
        assert hardware.get_render_worker_count(cuda_prof) == 8
    finally:
        monkeypatch.undo()
        hardware.reset_hardware_cache()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA GPU not available")
def test_cuda_photo_compositor_concurrent_fp16_parity(tmp_path: Path) -> None:
    """Verify multi-stream FP16 CUDA photo compositing across concurrent threads matches CPU within <6.0 MAE."""
    photo_path = _make_sample_photo(tmp_path / "cuda_parity.jpg")
    modes = ["floating_tilt_plate", "cinematic_depth_3d", "glassmorphic_pedestal"]

    def _run_mode(mode: str) -> tuple[str, float]:
        kb = KenBurnsConfig(
            mode=mode,  # type: ignore[arg-type]
            start_zoom=1.0,
            end_zoom=1.14,
            focal_x=0.52,
            focal_y=0.44,
            overlay_fx="none",
            caption_title="CUDA Parity Check",
            caption_subtitle="FP16 Multi-Stream",
            date_badge="2026-04-21",
        )
        ctx = _prepare_photo_scene_context(photo_path=photo_path, width=640, height=360, kb=kb)
        comp = MPSPhotoCompositor(ctx=ctx, device_override="cuda")
        try:
            assert comp.device.type == "cuda"
            assert comp.work_dtype == torch.float16
            frame_indices = [4, 18, 28]
            batch = comp.render_batch_rgb(frame_indices=frame_indices, total_frames=36, duration=1.5, fps=24)
            assert batch.shape == (len(frame_indices), 360, 640, 3)
            max_mae = 0.0
            for b_i, f_idx in enumerate(frame_indices):
                ref = _render_photo_frame_from_context(
                    ctx=ctx,
                    t_norm=f_idx / 35.0,
                    f_idx=f_idx,
                    duration=1.5,
                    fps=24,
                )
                mae = float(np.mean(np.abs(batch[b_i].numpy().astype(np.float32) - np.asarray(ref, dtype=np.float32))))
                max_mae = max(max_mae, mae)
            return mode, max_mae
        finally:
            comp.close()

    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(_run_mode, [*modes, "floating_tilt_plate"]))

    for mode, mae in results:
        assert mae < 6.0, f"CUDA FP16 parity MAE {mae:.2f} >= 6.0 for mode={mode}"


def test_render_title_frame_crop_roi_exact_equality() -> None:
    """Cropping before HDR NumPy clamp must be bit-for-bit identical to cropping afterwards."""
    item = TitleOverlayItem(
        id="roi_eq",
        style="editorial_caption",
        theme="apple_tv_glass",
        motion_preset="masked_rise",
        text="Gallery of Mirrors · 1678",
        subtitle="357 mirrors catching 17 gardens windows along a 73-meter vault",
        overline="ACT II · CURATORIAL NOTE",
        timeline_start=0.0,
        duration=3.0,
        backdrop_blur=True,
        hdr_safe=True,
    )
    w, h = 960, 540
    roi = compute_kinetic_roi(item, width=w, height=h)
    rx, ry, rw, rh = roi
    full_crop = render_title_frame(item, width=w, height=h, t_norm=0.45, hdr_safe=True).crop((rx, ry, rx + rw, ry + rh))
    direct_roi = render_title_frame(item, width=w, height=h, t_norm=0.45, hdr_safe=True, crop_roi=roi)
    assert direct_roi.size == (rw, rh)
    assert np.array_equal(np.asarray(full_crop), np.asarray(direct_roi))


def test_kinetic_title_parallel_sha1_cache_reuse(tmp_path: Path) -> None:
    """Second render_timeline reuses SHA1-cached kinetic .mov files with identical mtime."""
    vid = tmp_path / "src.mp4"
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "lavfi",
            "-i",
            "color=c=darkslategray:s=640x360:r=15:d=3.0",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:sample_rate=48000:duration=3.0",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            str(vid),
        ],
        check=True,
    )

    tl = EditTimeline(
        project_name="Title Cache Reuse",
        settings=TimelineSettings(width=640, height=360, fps=15, hdr=False),
        visual_track=[
            VisualTrackItem(
                id="v1",
                type="video",
                source=str(vid),
                source_in=0.0,
                source_out=2.6,
                duration=2.6,
                timeline_start=0.0,
                transition_in=TransitionConfig(type="none", duration=0.0),
                transition_out=TransitionConfig(type="none", duration=0.0),
            )
        ],
        title_track=[
            TitleOverlayItem(
                id="lt_1",
                style="lower_third",
                theme="apple_tv_glass",
                motion_preset="masked_rise",
                text="Courtyard Arrival",
                timeline_start=0.1,
                duration=1.0,
                backdrop_blur=True,
                hdr_safe=False,
            ),
            TitleOverlayItem(
                id="lt_2",
                style="exif_stamp",
                theme="a24_minimal",
                motion_preset="typewriter_telemetry",
                text="SONY A7C II · 24mm",
                timeline_start=1.3,
                duration=1.0,
                backdrop_blur=False,
                hdr_safe=False,
            ),
        ],
    )

    work_dir = tmp_path / "cache"
    out_1 = tmp_path / "out_1.mp4"
    out_2 = tmp_path / "out_2.mp4"
    ffmpeg_composer.render_timeline(tl, out_1, work_dir=work_dir)
    titles_dir = work_dir / "titles"
    movs_1 = sorted(titles_dir.glob("kin_title_*.mov"))
    assert len(movs_1) == 2
    mtimes_1 = [p.stat().st_mtime_ns for p in movs_1]

    ffmpeg_composer.render_timeline(tl, out_2, work_dir=work_dir)
    movs_2 = sorted(titles_dir.glob("kin_title_*.mov"))
    assert [p.stat().st_mtime_ns for p in movs_2] == mtimes_1


def test_hdr_uniform_tv_range_and_zero_displaymatrix_across_mixed_sources(tmp_path: Path) -> None:
    """
    Rotated source (-display_rotation 90 at source_in=0.0), full-range yuvj420p source, and photo plate
    must produce identical color_range='tv', zero DisplayMatrix side_data, and 100% uniform hvcC for -c copy.
    """
    rot_vid = tmp_path / "rot_portrait.mp4"
    pc_vid = tmp_path / "motion_fullrange.mp4"
    photo = _make_sample_photo(tmp_path / "plate.jpg", width=640, height=360)

    # Synthetic stream tagged with -90 Display Matrix rotation (simulating smartphone portrait MP4 at t=0.0)
    raw_rot = tmp_path / "raw_rot.mp4"
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "lavfi",
            "-i",
            "color=c=navy:s=640x360:r=24:d=1.2",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=520:sample_rate=48000:duration=1.2",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            str(raw_rot),
        ],
        check=True,
    )
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-display_rotation:v:0",
            "-90",
            "-i",
            str(raw_rot),
            "-c",
            "copy",
            str(rot_vid),
        ],
        check=True,
    )
    # Synthetic full-range (pc / yuvj420p) motion photo clip
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "lavfi",
            "-i",
            "color=c=olive:s=640x360:r=24:d=1.2,format=yuvj420p",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuvj420p",
            "-color_range",
            "pc",
            "-an",
            str(pc_vid),
        ],
        check=True,
    )

    work_dir = tmp_path / "hdr_mix_cache"
    out_mp4 = tmp_path / "hdr_mix_final.mp4"
    tl = EditTimeline(
        project_name="HDR Uniformity",
        settings=TimelineSettings(width=640, height=360, fps=24, hdr=True),
        visual_track=[
            VisualTrackItem(
                id="clip_rot",
                type="video",
                source=str(rot_vid),
                source_in=0.0,
                source_out=1.0,
                duration=1.0,
                timeline_start=0.0,
                transition_in=TransitionConfig(type="none", duration=0.0),
                transition_out=TransitionConfig(type="none", duration=0.0),
            ),
            VisualTrackItem(
                id="clip_pc",
                type="video",
                source=str(pc_vid),
                source_in=0.0,
                source_out=1.0,
                duration=1.0,
                timeline_start=1.0,
                transition_in=TransitionConfig(type="none", duration=0.0),
                transition_out=TransitionConfig(type="none", duration=0.0),
            ),
            VisualTrackItem(
                id="clip_photo",
                type="photo",
                source=str(photo),
                duration=1.0,
                timeline_start=2.0,
                ken_burns=KenBurnsConfig(mode="full_bleed", overlay_fx="none"),
                transition_in=TransitionConfig(type="none", duration=0.0),
                transition_out=TransitionConfig(type="none", duration=0.0),
            ),
        ],
    )

    ffmpeg_composer.render_timeline(tl, out_mp4, work_dir=work_dir)
    assert out_mp4.exists() and out_mp4.stat().st_size > 2048

    seg_paths = sorted((work_dir / "segments").glob("seg_*.mp4"))
    assert len(seg_paths) == 3

    extradata_sigs = []
    for sp in seg_paths:
        pr = subprocess.run(
            [
                "ffprobe",
                "-v",
                "error",
                "-select_streams",
                "v:0",
                "-show_streams",
                "-show_data",
                "-of",
                "json",
                str(sp),
            ],
            capture_output=True,
            text=True,
            check=True,
        )
        s = json.loads(pr.stdout)["streams"][0]
        assert s.get("width") == 640 and s.get("height") == 360
        assert s.get("color_range") == "tv", f"{sp.name} had color_range={s.get('color_range')}"
        assert not s.get("side_data_list"), f"{sp.name} retained side_data_list={s.get('side_data_list')}"
        extradata_sigs.append(s.get("extradata"))

    assert len(set(extradata_sigs)) == 1, "All mixed-source HDR segments must share identical hvcC extradata"


def test_nvenc_and_nvdec_guards_enforce_concurrency_bounds() -> None:
    """Verify global NVENC and CUDA NVDEC guards cap concurrent hardware sessions at 4 without blocking SW."""
    import threading
    import time

    def _measure_peak(guard_fn, arg_list: list[str], n_threads: int = 8) -> int:
        active = 0
        peak = 0
        lock = threading.Lock()
        barrier = threading.Barrier(n_threads)

        def _worker() -> None:
            nonlocal active, peak
            barrier.wait(timeout=2.0)
            with guard_fn(arg_list):
                with lock:
                    active += 1
                    peak = max(peak, active)
                time.sleep(0.05)
                with lock:
                    active -= 1

        threads = [threading.Thread(target=_worker) for _ in range(n_threads)]
        for th in threads:
            th.start()
        for th in threads:
            th.join(timeout=5.0)
        return peak

    assert _measure_peak(hardware.nvenc_encode_guard, ["-c:v", "hevc_nvenc"]) <= 4
    assert _measure_peak(hardware.nvenc_encode_guard, ["-c:v", "libx265"]) == 8
    assert _measure_peak(hardware.cuda_nvdec_guard, ["-hwaccel", "cuda"]) <= 4
    assert _measure_peak(hardware.cuda_nvdec_guard, []) == 8


def test_video_stabilize_filter_crops_mirrored_borders() -> None:
    """Verify video_stabilize crops even mirrored deshake margins and restores input dimensions."""
    from video_editing_ai.models.schema import EffectTrackItem

    fx = EffectTrackItem(
        id="fx_test_stab",
        effect_type="video_stabilize",
        target_clip_id="clip_001",
        timeline_start=0.0,
        duration=2.0,
        intensity=0.35,
        parameters={"rx": 15, "ry": 17},
    )
    flt = ffmpeg_composer.EFFECT_FILTER_BUILDERS["video_stabilize"](fx)
    assert "deshake=rx=14:ry=16:edge=mirror" in flt
    assert "crop=iw-28:ih-32:14:16" in flt
    assert "scale=iw+28:ih+32:flags=lanczos" in flt


def test_cuda_photo_compositor_new_depth_and_vfx_modes_parity(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify CPU/GPU FP16 parity (<6.0 MAE) for MPI depth parallax, rack focus, vertigo, color bloom, and finishers."""
    import numpy as np
    from PIL import Image, ImageDraw
    import torch

    if not torch.cuda.is_available():
        pytest.skip("CUDA not available for GPU parity test")

    monkeypatch.setenv("AI_EDITOR_OFFLINE_DEPTH", "1")
    p_src = tmp_path / "parity_vfx_src.jpg"
    img = Image.new("RGB", (640, 360), (24, 92, 168))
    d = ImageDraw.Draw(img)
    d.rectangle([0, 220, 640, 360], fill=(215, 185, 130))
    d.ellipse([240, 90, 400, 300], fill=(245, 220, 175), outline=(255, 255, 255), width=4)
    img.save(p_src, quality=95)

    from video_editing_ai.models.schema import KenBurnsConfig
    from video_editing_ai.renderer import ken_burns
    from video_editing_ai.renderer.mps_photo_compositor import MPSPhotoCompositor

    cases = [
        ("cinematic_depth_3d", "halation_bloom_35mm"),
        ("dolly_zoom_vertigo", "none"),
        ("aperture_rack_focus", "museum_spotlight"),
        ("archival_color_bloom", "caustic_water_shimmer"),
        ("parallax_gallery", "none"),
    ]
    for mode_name, fx_name in cases:
        kb = KenBurnsConfig(
            mode=mode_name,  # type: ignore[arg-type]
            overlay_fx=fx_name,  # type: ignore[arg-type]
            start_center=(0.48, 0.50),
            end_center=(0.53, 0.46),
            caption_title="Coastal Study",
            caption_subtitle="Optical Depth Pass",
        )
        ctx = ken_burns._prepare_photo_scene_context(p_src, width=480, height=270, kb=kb)
        comp = MPSPhotoCompositor(ctx=ctx, device_override="cuda")
        try:
            f_idxs = [0, 15, 30]
            total_f = 31
            gpu_batch = comp.render_batch_rgb(frame_indices=f_idxs, total_frames=total_f, duration=2.0, fps=15)
            assert gpu_batch.shape == (3, 270, 480, 3)

            for i, fi in enumerate(f_idxs):
                tn = fi / float(total_f - 1)
                cpu_img = ken_burns._render_photo_frame_from_context(ctx=ctx, t_norm=tn, f_idx=fi, duration=2.0, fps=15)
                mae = float(np.abs(np.asarray(cpu_img, dtype=np.float32) - gpu_batch[i].numpy().astype(np.float32)).mean())
                assert mae < 6.0, f"High CPU/GPU MAE ({mae:.2f}) for mode={mode_name}, fx={fx_name}, t={tn}"
        finally:
            comp.close()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA GPU not available")
def test_new_premium_photo_modes_cuda_fp16_parity(tmp_path: Path) -> None:
    """Verify new exhibition/optical photo modes + palettes + window dapple match CPU within <6.0 MAE on CUDA FP16."""
    from video_editing_ai.models.schema import KenBurnsConfig
    from video_editing_ai.renderer import ken_burns
    from video_editing_ai.renderer.mps_photo_compositor import MPSPhotoCompositor

    p_main = _make_sample_photo(tmp_path / "hero_suite.jpg", width=800, height=533)
    p_sec = _make_sample_photo(tmp_path / "sec_suite.jpg", width=640, height=480)
    p_tert = _make_sample_photo(tmp_path / "tert_suite.jpg", width=600, height=750)

    cases: list[tuple[str, str, str]] = [
        ("passepartout_shadowbox", "architectural_window_dapple", "warm_linen"),
        ("passepartout_shadowbox", "none", "gallery_white"),
        ("passepartout_shadowbox", "fine_art_rag_texture", "obsidian_slate"),
        ("kinfolk_linen_folio", "fine_art_rag_texture", "warm_linen"),
        ("kinfolk_linen_folio", "none", "obsidian_slate"),
        ("panoramic_frieze_scroll", "architectural_window_dapple", "gallery_white"),
        ("atelier_layered_duo", "golden_light_leak", "obsidian_slate"),
        ("leica_frame_finder", "nostalgic_film_grain", "auto"),
        ("curator_loupe", "museum_spotlight", "auto"),
        ("archival_color_bloom", "architectural_window_dapple", "auto"),
    ]
    for mode_name, fx_name, palette_name in cases:
        kb = KenBurnsConfig(
            mode=mode_name,  # type: ignore[arg-type]
            overlay_fx=fx_name,  # type: ignore[arg-type]
            surface_palette=palette_name,  # type: ignore[arg-type]
            secondary_source=str(p_sec),
            tertiary_source=str(p_tert),
            start_center=(0.48, 0.50),
            end_center=(0.54, 0.45),
            caption_title="Coastal Archival Study",
            caption_subtitle="Museum Cotton-Rag Exhibition Monograph",
            camera_badge="GALLERY EDITION",
        )
        ctx = ken_burns._prepare_photo_scene_context(p_main, width=640, height=360, kb=kb)
        comp = MPSPhotoCompositor(ctx=ctx, device_override="cuda")
        try:
            f_idxs = [0, 15, 30]
            total_f = 31
            gpu_batch = comp.render_batch_rgb(frame_indices=f_idxs, total_frames=total_f, duration=2.0, fps=15)
            assert gpu_batch.shape == (3, 360, 640, 3)

            for i, fi in enumerate(f_idxs):
                tn = fi / float(total_f - 1)
                cpu_img = ken_burns._render_photo_frame_from_context(ctx=ctx, t_norm=tn, f_idx=fi, duration=2.0, fps=15)
                mae = float(np.abs(np.asarray(cpu_img, dtype=np.float32) - gpu_batch[i].numpy().astype(np.float32)).mean())
                assert mae < 6.0, (
                    f"High CPU/GPU MAE ({mae:.2f}) for mode={mode_name}, fx={fx_name}, palette={palette_name}, t={tn}"
                )
        finally:
            comp.close()


def test_cuda_photo_budget_and_free_vram_guard() -> None:
    """Verify dynamic CUDA batch sizing & 4K serialization respect live free VRAM."""
    from video_editing_ai.renderer import ken_burns

    free_gb = hardware.get_cuda_free_vram_gb()
    assert isinstance(free_gb, float) and free_gb >= 0.0

    b_hi, sch_hi, ser_hi = ken_burns._cuda_photo_budget(3840, total_vram_gb=16.0, free_vram_gb=13.5)
    assert (b_hi, sch_hi, ser_hi) == (3, (3, 1), True)

    b_mid, sch_mid, ser_mid = ken_burns._cuda_photo_budget(3840, total_vram_gb=16.0, free_vram_gb=8.6)
    assert (b_mid, sch_mid, ser_mid) == (2, (2, 1), True)

    b_low, sch_low, ser_low = ken_burns._cuda_photo_budget(3840, total_vram_gb=16.0, free_vram_gb=5.2)
    assert (b_low, sch_low, ser_low) == (1, (1,), True)

    b_hd, sch_hd, ser_hd = ken_burns._cuda_photo_budget(1920, total_vram_gb=16.0, free_vram_gb=9.5)
    assert (b_hd, sch_hd, ser_hd) == (12, (12, 6, 2, 1), False)

    b_hd_low, sch_hd_low, ser_hd_low = ken_burns._cuda_photo_budget(1920, total_vram_gb=16.0, free_vram_gb=4.5)
    assert (b_hd_low, sch_hd_low, ser_hd_low) == (3, (3, 2, 1), True)


def test_render_batch_rgb_retries_single_frame_on_runtime_cuda_oom(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify RuntimeError('CUDA error: out of memory') triggers cache clear + single-frame fallback."""
    from video_editing_ai.renderer import mps_photo_compositor as mpc

    calls: list[list[int]] = []
    cache_clears = {"count": 0}

    class _FakeComp:
        device = torch.device("cuda", 0)
        _cuda_stream = None

        def _render_batch_impl(self, frame_indices: list[int], total_frames: int, duration: float, fps: int) -> torch.Tensor:
            calls.append(list(frame_indices))
            if len(frame_indices) > 1:
                raise RuntimeError("CUDA error: out of memory")
            return torch.zeros((1, 4, 4, 3), dtype=torch.uint8)

        render_batch_rgb = mpc.MPSPhotoCompositor.render_batch_rgb

    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: cache_clears.__setitem__("count", cache_clears["count"] + 1))

    out = _FakeComp().render_batch_rgb(frame_indices=[0, 1, 2], total_frames=3, duration=1.0, fps=3)
    assert out.shape == (3, 4, 4, 3)
    assert cache_clears["count"] == 1
    assert calls == [[0, 1, 2], [0], [1], [2]]


def test_fast_3dlut_color_grade_matches_reference() -> None:
    """Verify 33^3 Color3DLUT photo grading matches full NumPy apply_color_grade_to_pil_image (< 0.5 MAE)."""
    from video_editing_ai.models.schema import EffectTrackItem
    from video_editing_ai.renderer import ken_burns
    from video_editing_ai.renderer.color_grading import apply_color_grade_to_pil_image

    rng = np.random.default_rng(7)
    arr = rng.integers(0, 256, size=(420, 420, 3), dtype=np.uint8)
    img = Image.fromarray(arr, mode="RGB")
    fx = EffectTrackItem(
        id="fx_lut_test",
        target_clip_id="clip_test",
        effect_type="color_grade",
        timeline_start=0.0,
        duration=3.0,
        parameters={
            "exposure_ev": 0.08,
            "contrast": 1.05,
            "saturation": 1.06,
            "gamma": 0.99,
            "black_lift": 0.01,
            "lut_intensity": 0.45,
            "chapter_look": "pacific_coastal_chrome",
        },
    )
    ref = np.asarray(apply_color_grade_to_pil_image(img, fx), dtype=np.float32)
    fast = np.asarray(ken_burns._apply_color_grade_fast_pil(img, fx), dtype=np.float32)
    mae = float(np.mean(np.abs(ref - fast)))
    assert mae < 0.5, f"33^3 Color3DLUT MAE too high: {mae:.4f}"


def test_cuda_4k_non_mpi_unlock_and_gpu_pixel_encoders(tmp_path: Path) -> None:
    """Verify non-MPI 4K CUDA parallelism unlock, GPU HLG p010le / BT.709 yuv420p encoders, and static PNG 1-frame loop."""
    from video_editing_ai.renderer import ken_burns, mps_photo_compositor as mpc

    assert ken_burns._cuda_photo_budget(3840, 16.0, 13.5, mode="passepartout_shadowbox") == (6, (6, 3, 1), False)
    assert ken_burns._cuda_photo_budget(3840, 16.0, 8.6, mode="passepartout_shadowbox") == (3, (3, 1), True)
    assert ken_burns._cuda_photo_budget(3840, 16.0, 13.5, mode="cinematic_depth_3d") == (3, (3, 1), True)

    # Verify GPU HLG p010le & BT.709 yuv420p shapes & TV-range bounds
    canvas = torch.linspace(0.0, 255.0, 2 * 3 * 16 * 16, dtype=torch.float32).reshape(2, 3, 16, 16)
    p010 = mpc._rgb_to_hlg_p010le_gpu(canvas, npl_nits=380.0)
    expected_u16 = getattr(torch, "uint16", torch.int16)
    assert p010.shape == (2, 24, 16) and p010.dtype == expected_u16
    y_10 = p010[:, :16, :].cpu().numpy().view(np.uint16).astype(np.int32) >> 6
    assert int(y_10.min()) >= 64 and int(y_10.max()) <= 940

    yuv420 = mpc._rgb_to_bt709_yuv420p_gpu(canvas)
    assert yuv420.shape == (2, 16 * 16 * 3 // 2) and yuv420.dtype == torch.uint8
    assert int(yuv420.min()) >= 16 and int(yuv420.max()) <= 240

    # Verify static PNG HDR segment overlay uses 1-frame input + loop filter instead of -loop 1
    png_p = tmp_path / "ov.png"
    Image.new("RGBA", (64, 64), (255, 255, 255, 128)).save(png_p)
    extra_in, parts, _out = ken_burns.build_segment_overlay_filtergraph(
        base_label="[vbase]",
        hdr=True,
        next_input_idx=2,
        segment_titles=[{"kind": "static_png", "overlay_path": png_p, "local_st": 0.5, "local_dur": 3.0, "roi": (0, 0, 64, 64)}],
        fps=30,
    )
    assert "-loop" not in extra_in
    joined = ";".join(parts)
    assert "loop=loop=-1:size=1:start=0" in joined


def test_paired_photo_diptych_pre_scales_before_grading(tmp_path: Path) -> None:
    """Verify paired-photo diptychs downscale high-MP stills via _load_graded_photo_rgb before 3D LUT grading."""
    import inspect
    from video_editing_ai.models.schema import EffectTrackItem
    from video_editing_ai.renderer import ffmpeg_composer, ken_burns

    big_photo = tmp_path / "sony_highres.jpg"
    Image.new("RGB", (4000, 2666), (120, 140, 160)).save(big_photo, quality=85)
    fx = EffectTrackItem(
        id="fx_diptych_lut",
        target_clip_id="clip_vid",
        effect_type="color_grade",
        timeline_start=0.0,
        duration=4.0,
        parameters={
            "lut_intensity": 0.48,
            "chapter_look": "archival_kodak_2383",
        },
    )
    graded = ken_burns._load_graded_photo_rgb(big_photo, color_grade_fx=fx, max_dim=1728)
    assert max(graded.width, graded.height) <= 1728

    src = inspect.getsource(ffmpeg_composer._render_video_segment)
    assert "_load_graded_photo_rgb(" in src
    assert "apply_color_grade_to_pil_image(" not in src


def test_intelligent_curator_loupe_targeting_and_bezel_bounds() -> None:
    """Verify multi-cue _detect_photo_salient_point avoids flat/tan clutter and _build_curator_loupe_assets keeps bezel inside frame."""
    from video_editing_ai.models.schema import KenBurnsConfig
    from video_editing_ai.renderer import ken_burns

    # 1. Explicit curator hint takes priority
    blank = Image.new("RGB", (480, 320), (40, 40, 40))
    assert ken_burns._detect_photo_salient_point(blank, hint_uv=(0.31, 0.64), use_depth=False) == (0.31, 0.64)

    # 2. Synthetic scene: smooth tan wood corner + flat green background + detailed golden subject at (0.36, 0.42)
    scene = np.full((320, 480, 3), (65, 95, 55), dtype=np.uint8)
    # Add a large smooth tan wood patch in top-right (previously fooled skin-blob detector!)
    scene[10:150, 320:470] = (176, 138, 98)
    # Draw a rich 2D detailed golden medallion subject centered at (x=175, y=135) -> (u=0.365, v=0.422)
    yy, xx = np.mgrid[0:320, 0:480]
    dist = np.hypot(xx - 175, yy - 135)
    mask = dist < 44
    pattern = ((np.sin(xx * 0.55) * np.cos(yy * 0.55)) * 55.0).astype(np.float32)
    scene[mask, 0] = np.clip(215 + pattern[mask], 0, 255).astype(np.uint8)
    scene[mask, 1] = np.clip(175 + pattern[mask], 0, 255).astype(np.uint8)
    scene[mask, 2] = np.clip(60 + pattern[mask] * 0.4, 0, 255).astype(np.uint8)
    u, v = ken_burns._detect_photo_salient_point(Image.fromarray(scene, mode="RGB"), use_depth=False)
    assert abs(u - 0.365) < 0.12 and abs(v - 0.422) < 0.12, f"Expected near (0.365, 0.422), got ({u:.3f}, {v:.3f})"

    # 3. Portrait photo bezel safety: lens radius proportionally bounded and stays inside canvas/frame
    portrait = Image.new("RGB", (800, 1200), (140, 145, 150))
    _dim, _sharp, _mask, _bezel, rad_px, s_xy, e_xy = ken_burns._build_curator_loupe_assets(
        raw_primary=portrait,
        width=1920,
        height=1080,
        has_card=True,
        scale_factor=1.0,
        focal_uv=(0.55, 0.10),  # Extreme top edge focal point
    )
    assert rad_px <= int(round(1080 * 0.20))
    assert s_xy[1] - rad_px >= 0.0 and e_xy[1] - rad_px >= 0.0
    assert s_xy[0] - rad_px >= 0.0 and e_xy[0] + rad_px <= 1920.0

    # 4. Optional loupe_focus_point schema field round-trips cleanly
    kb_cfg = KenBurnsConfig(mode="curator_loupe", loupe_focus_point=(0.54, 0.46))
    assert kb_cfg.loupe_focus_point == (0.54, 0.46)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA GPU not available")
def test_15_new_photo_modes_and_finishers_cuda_fp16_parity(tmp_path: Path) -> None:
    """Verify all 15 new GPU photo modes + 3 upgraded finishers match CPU reference (<6.0 MAE) on CUDA FP16."""
    p1 = _make_sample_photo(tmp_path / "new15_p1.jpg", width=640, height=480)
    p2 = _make_sample_photo(tmp_path / "new15_p2.jpg", width=480, height=640)
    p3 = _make_sample_photo(tmp_path / "new15_p3.jpg", width=640, height=480)

    cases: list[tuple[str, str, str, str]] = [
        ("swiss_monograph_grid", "none", "warm_linen", "Mount Rigi Kulm · 瑞吉山"),
        ("editorial_bookspread", "fine_art_rag_texture", "warm_linen", "ETH Zurich · Main Hall"),
        ("gallery_wall_triptych", "none", "obsidian_slate", "Swiss National Museum"),
        ("archival_lightbox_strip", "nostalgic_film_grain", "obsidian_slate", "Lake Lucerne 120 Strip"),
        ("optical_tilt_shift", "none", "auto", "Alpine Valley Tilt-Shift"),
        ("darkroom_developer_reveal", "none", "auto", "Limmat River Silver Print"),
        ("cinema_gate_reveal", "none", "auto", "Lucerne · Vierwaldstättersee"),
        ("prism_glass_refraction", "none", "auto", "Vitznau Prism Refraction"),
        ("venetian_sunbeam_pan", "none", "auto", "Golden Hour Sunbeams"),
        ("vintage_postcard_deck", "none", "warm_linen", "Zürich · Zeughauskeller"),
        ("viewfinder_shutter_snap", "none", "warm_linen", "Captured Moment"),
        ("accordion_leporello_fold", "none", "obsidian_slate", "Leporello Triptych"),
        ("film_strip_sprocket_glide", "none", "obsidian_slate", "Kodak Vision3 500T"),
        ("museum_acrylic_float", "none", "gallery_white", "Diasec Acrylic Float"),
        ("kinetic_triptych_reveal", "none", "auto", "Kinetic Editorial Columns"),
        # Verify the 4 upgraded + 6 brand-new photorealistic 3D physical modes
        ("passepartout_shadowbox", "none", "warm_linen", "Mitered Oak Shadowbox"),
        ("polaroid_scrapbook", "none", "warm_linen", "SX-70 Instant Print"),
        ("museum_easel_studio", "none", "warm_linen", "Sunlit Oak Studio Frame"),
        ("analog_projector_slide", "none", "obsidian_slate", "35mm Leica Slide Projection"),
        ("linen_portfolio_box", "none", "warm_linen", "Belgian Linen Clamshell Box"),
        ("film_contact_loupe_3d", "none", "obsidian_slate", "5000K Lightbox & Brass Loupe"),
        ("sunlit_glass_vitrine", "none", "warm_linen", "Beveled Glass Display Vitrine"),
        ("darkroom_tray_ripples", "none", "obsidian_slate", "Glazed Darkroom Tray Ripples"),
        # Verify the 3 upgraded finishers on existing modes
        ("parallax_gallery", "golden_light_leak", "auto", "Screen-Blend Light Leak"),
        ("gallery_frame", "champagne_bokeh", "auto", "Soft Elliptical Bokeh"),
        ("full_bleed", "caustic_water_shimmer", "auto", "Animated Dual Caustics"),
    ]

    frame_indices = [2, 12, 22, 33]  # Covers viewfinder, shutter, mid-animation, and end settle
    total_frames = 36
    for mode_name, fx_name, pal_name, title_txt in cases:
        kb = KenBurnsConfig(
            mode=mode_name,  # type: ignore[arg-type]
            overlay_fx=fx_name,  # type: ignore[arg-type]
            surface_palette=pal_name,  # type: ignore[arg-type]
            secondary_source=str(p2),
            tertiary_source=str(p3),
            caption_title=title_txt,
            caption_subtitle="GPU CUDA FP16 Parity Verification",
        )
        ctx = _prepare_photo_scene_context(photo_path=p1, width=640, height=360, kb=kb)
        comp = MPSPhotoCompositor(ctx=ctx, device_override="cuda")
        try:
            assert comp.device.type == "cuda"
            assert comp.work_dtype == torch.float16
            batch = comp.render_batch_rgb(frame_indices=frame_indices, total_frames=total_frames, duration=2.0, fps=18)
            for b_i, f_idx in enumerate(frame_indices):
                ref = _render_photo_frame_from_context(
                    ctx=ctx, t_norm=f_idx / float(total_frames - 1), f_idx=f_idx, duration=2.0, fps=18
                )
                mae = float(np.mean(np.abs(batch[b_i].numpy().astype(np.float32) - np.asarray(ref, dtype=np.float32))))
                assert mae < 6.0, f"CUDA FP16 parity MAE {mae:.2f} >= 6.0 for mode={mode_name} fx={fx_name} f={f_idx}"
        finally:
            comp.close()


def test_smooth_c2_motion_zero_start_jerk_for_new_and_existing_modes(tmp_path: Path) -> None:
    """Verify C2 quintic easing & smooth start motion (zero clamp freeze / start jerk) on #04 and existing modes."""
    from video_editing_ai.renderer.ken_burns import _ease_in_out_quintic

    # 1. C2 quintic smoothness invariants: zero start/end velocity & acceleration
    assert _ease_in_out_quintic(0.0) == 0.0
    assert _ease_in_out_quintic(1.0) == 1.0
    assert _ease_in_out_quintic(0.5) == pytest.approx(0.5, abs=1e-6)
    assert _ease_in_out_quintic(0.02) < 1e-4
    assert 1.0 - _ease_in_out_quintic(0.98) < 1e-4

    # 2. Verify #04 archival_lightbox_strip, contact_sheet_zoom, and vintage_postcard_deck accelerate smoothly
    p1 = _make_sample_photo(tmp_path / "smooth_p1.jpg", width=640, height=480)
    p2 = _make_sample_photo(tmp_path / "smooth_p2.jpg", width=640, height=480)
    p3 = _make_sample_photo(tmp_path / "smooth_p3.jpg", width=640, height=480)

    for mode_name in ("archival_lightbox_strip", "gallery_wall_triptych", "contact_sheet_zoom", "vintage_postcard_deck"):
        kb = KenBurnsConfig(
            mode=mode_name,  # type: ignore[arg-type]
            secondary_source=str(p2),
            tertiary_source=str(p3),
            caption_title="Smooth Motion Check",
        )
        ctx = _prepare_photo_scene_context(photo_path=p1, width=480, height=270, kb=kb)
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        comp = MPSPhotoCompositor(ctx=ctx, device_override=dev)
        try:
            n_f = 30
            batch = comp.render_batch_rgb(frame_indices=list(range(n_f)), total_frames=n_f, duration=2.0, fps=15)
            arr = batch.numpy().astype(np.float32)
            # Frame-to-frame mean absolute pixel velocity curve
            diffs = [float(np.mean(np.abs(arr[i + 1] - arr[i]))) for i in range(n_f - 1)]
            # First frame delta must be gentle (accelerated smoothly from rest, zero sudden launch!)
            assert diffs[0] < max(diffs) * 0.45 + 0.5, f"Abrupt start velocity in {mode_name}: d0={diffs[0]:.3f}, max={max(diffs):.3f}"
            # Mid-clip motion must actually move (not frozen)
            assert max(diffs) > 0.25, f"Motion appeared frozen in {mode_name}: max_diff={max(diffs):.3f}"
            # Final frame delta must decelerate gently back toward rest
            assert diffs[-1] < max(diffs) * 0.45 + 0.5, f"Abrupt end stop in {mode_name}: d_end={diffs[-1]:.3f}, max={max(diffs):.3f}"
        finally:
            comp.close()


def test_slideshow_3d_modes_cuda_fp16_parity_and_smooth_motion(tmp_path: Path) -> None:
    """Verify all 9 new playlist & snapshot freeze-frame modes: multi-companion, single-photo fallback, CUDA FP16 parity (<6.0 MAE), and smooth C2 motion."""
    from video_editing_ai.renderer.slideshow_3d_scenes import SLIDESHOW_3D_CORE_MODES

    photos = [
        _make_sample_photo(tmp_path / f"s3d_p{i}.jpg", width=640 if i % 2 == 0 else 480, height=480 if i % 2 == 0 else 640)
        for i in range(7)
    ]
    p1 = photos[0]
    companions = [str(p) for p in photos[1:]]

    frame_indices = [1, 10, 22, 33]
    total_frames = 36

    for idx, mode_name in enumerate(SLIDESHOW_3D_CORE_MODES):
        # Alternate between full 6-companion list and single-photo fallback
        comp_list = companions if idx % 2 == 0 else []
        kb = KenBurnsConfig(
            mode=mode_name,  # type: ignore[arg-type]
            overlay_fx="none",
            secondary_source=comp_list[0] if comp_list else None,
            tertiary_source=comp_list[1] if len(comp_list) > 1 else None,
            companion_sources=comp_list[2:] if len(comp_list) > 2 else [],
            caption_title="Oakland Family Day",
            caption_subtitle="3D Slideshow Verification",
        )
        ctx = _prepare_photo_scene_context(photo_path=p1, width=640, height=360, kb=kb)
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        comp = MPSPhotoCompositor(ctx=ctx, device_override=dev)
        try:
            if torch.cuda.is_available():
                assert comp.device.type == "cuda"
                assert comp.work_dtype == torch.float16
            batch = comp.render_batch_rgb(frame_indices=frame_indices, total_frames=total_frames, duration=2.4, fps=15)
            assert batch.shape == (len(frame_indices), 360, 640, 3)
            for b_i, f_idx in enumerate(frame_indices):
                ref = _render_photo_frame_from_context(
                    ctx=ctx, t_norm=f_idx / float(total_frames - 1), f_idx=f_idx, duration=2.4, fps=15
                )
                mae = float(np.mean(np.abs(batch[b_i].numpy().astype(np.float32) - np.asarray(ref, dtype=np.float32))))
                assert mae < 6.0, f"GPU/CPU parity MAE {mae:.2f} >= 6.0 for mode={mode_name} f={f_idx}"
        finally:
            comp.close()

    # Check schema serialization for companion_sources & freeze_snapshot_at
    vt = VisualTrackItem(
        id="v_freeze_check",
        type="video",
        source=str(p1),
        timeline_start=0.0,
        duration=4.0,
        freeze_snapshot_at=1.5,
        freeze_snapshot_duration=1.8,
        ken_burns=KenBurnsConfig(mode="coverflow_stage_3d", companion_sources=companions),
    )
    rt = VisualTrackItem.model_validate_json(vt.model_dump_json())
    assert rt.freeze_snapshot_at == pytest.approx(1.5)
    assert rt.ken_burns is not None and len(rt.ken_burns.companion_sources) == 6


def test_cinema_effects_8_modes_cuda_fp16_parity_and_smooth_motion(tmp_path: Path) -> None:
    """Verify all 8 pure-cinema photo modes: companion + single-photo fallback, CUDA FP16 parity (<6.0 MAE), and active motion."""
    from video_editing_ai.renderer.cinema_effects import CINEMA_EFFECT_MODES
    from video_editing_ai.models.schema import RETIRED_PHOTO_MODES

    for retired_m in ("museum_easel_studio", "linen_portfolio_box", "sunlit_glass_vitrine", "darkroom_tray_ripples"):
        assert retired_m in RETIRED_PHOTO_MODES

    photos = [
        _make_sample_photo(tmp_path / f"cin_p{i}.jpg", width=640 if i % 2 == 0 else 480, height=480 if i % 2 == 0 else 640)
        for i in range(4)
    ]
    p1 = photos[0]
    companions = [str(p) for p in photos[1:]]
    frame_indices = [1, 10, 22, 33]
    total_frames = 36

    for mode_name in CINEMA_EFFECT_MODES:
        for use_comp in ((True, False) if mode_name in ("widescreen_diptych_story", "quad_cinema_contact_reel") else (True,)):
            comp_list = companions if use_comp else []
            kb = KenBurnsConfig(
                mode=mode_name,  # type: ignore[arg-type]
                overlay_fx="none",
                secondary_source=comp_list[0] if comp_list else None,
                tertiary_source=comp_list[1] if len(comp_list) > 1 else None,
                companion_sources=comp_list[2:] if len(comp_list) > 2 else [],
                caption_title="Pure Cinema Study",
                caption_subtitle="Anamorphic & Optical Series",
            )
            ctx = _prepare_photo_scene_context(photo_path=p1, width=640, height=360, kb=kb)
            dev = "cuda" if torch.cuda.is_available() else "cpu"
            comp = MPSPhotoCompositor(ctx=ctx, device_override=dev)
            try:
                if torch.cuda.is_available():
                    assert comp.device.type == "cuda"
                    assert comp.work_dtype == torch.float16
                batch = comp.render_batch_rgb(frame_indices=frame_indices, total_frames=total_frames, duration=2.4, fps=15)
                assert batch.shape == (len(frame_indices), 360, 640, 3)
                for b_i, f_idx in enumerate(frame_indices):
                    ref = _render_photo_frame_from_context(
                        ctx=ctx, t_norm=f_idx / float(total_frames - 1), f_idx=f_idx, duration=2.4, fps=15
                    )
                    mae = float(np.mean(np.abs(batch[b_i].numpy().astype(np.float32) - np.asarray(ref, dtype=np.float32))))
                    assert mae < 6.0, f"GPU/CPU parity MAE {mae:.2f} >= 6.0 for mode={mode_name} comp={use_comp} f={f_idx}"
                # Ensure visible dynamic motion across clip (never static)
                delta = float(np.mean(np.abs(batch[-1].numpy().astype(np.float32) - batch[0].numpy().astype(np.float32))))
                assert delta > 1.5, f"Cinema effect {mode_name} appeared static (delta={delta:.2f})"
                # Ensure mid-height edges are never crushed to pure (0, 0, 0)
                mid_y = 180
                assert tuple(int(v) for v in batch[0, mid_y, 0]) != (0, 0, 0)
                assert tuple(int(v) for v in batch[0, mid_y, -1]) != (0, 0, 0)
            finally:
                comp.close()






