"""Regression tests for borderless vertical video, rotation safety, action/concert curation, and CJK glyph validation."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from video_editing_ai.agents.base import PipelineBlackboard
from video_editing_ai.agents.intake_agent import generate_intake_questions
from video_editing_ai.agents.photo_curator_agent import PhotoCuratorAgent
from video_editing_ai.agents.story_producer_agent import StoryProducerAgent
from video_editing_ai.analyzer.media_probe import probe_video_file
from video_editing_ai.analyzer.video_moment_analyzer import extract_candidate_video_moments
from video_editing_ai.models.schema import (
    DEFAULT_IMMERSIVE_PHOTO_MODES,
    CreativeBrief,
    CulledSubClip,
    MediaIndex,
    VideoAsset,
)
from video_editing_ai.renderer import titles
from video_editing_ai.renderer.ffmpeg_composer import compute_portrait_video_geometry
from video_editing_ai.renderer.mps_video_grader import _compose_portrait_darkroom_gpu


def test_probe_video_file_reports_rotation(tmp_path: Path) -> None:
    dummy = tmp_path / "rotated.mov"
    dummy.write_bytes(b"00")
    fake_probe = {
        "format": {"duration": "5.0", "tags": {}},
        "streams": [
            {
                "codec_type": "video",
                "width": 2160,
                "height": 3840,
                "r_frame_rate": "60/1",
                "codec_name": "hevc",
                "color_primaries": "bt2020",
                "color_transfer": "arib-std-b67",
                "color_space": "bt2020nc",
                "pix_fmt": "yuv420p10le",
                "side_data_list": [{"side_data_type": "Display Matrix", "rotation": -90}],
                "tags": {},
            }
        ],
    }

    class _Proc:
        returncode = 0
        stdout = json.dumps(fake_probe)

    with patch("video_editing_ai.analyzer.media_probe.subprocess.run", return_value=_Proc()):
        meta = probe_video_file(dummy)

    assert meta["width"] == 3840
    assert meta["height"] == 2160
    assert meta["rotation"] == -90


def test_portrait_geometry_is_borderless_full_height() -> None:
    geom = compute_portrait_video_geometry(
        width=3840,
        height=2160,
        src_w=2160,
        src_h=3840,
        has_portrait_editorial_side=False,
        has_paired_photo=False,
        has_doc_card=False,
        has_bottom_seg_title=False,
    )
    assert geom["fg_h"] == 2160
    assert geom["y0"] == 0
    assert geom["inner_px"] == 0
    assert geom["outer_px"] == 0

    fg = torch.full((1, 3, 720, 404), 0.25, dtype=torch.float32)
    comp = _compose_portrait_darkroom_gpu(
        fg,
        width=1280,
        height=720,
        x0=(1280 - 404) // 2,
        y0=0,
        inner_px=0,
        outer_px=0,
    )
    assert comp.shape == (1, 3, 720, 1280)
    # Confirm top-center is filled with foreground color (not an ivory #F4EFE6 picture border)
    center_top = comp[0, :, 2, 640].numpy()
    assert np.allclose(center_top, [0.25, 0.25, 0.25], atol=1e-2)


def test_action_energy_extracts_multiple_show_highlights_and_keeps_concert_speed() -> None:
    vid = VideoAsset(
        id="v_show",
        path="/tmp/show.mp4",
        filename="A7C2_SHOW.MP4",
        duration=90.0,
        width=3840,
        height=2160,
        fps=30.0,
        has_diegetic_music=True,
    )
    n_steps = 360  # 0.25s step over 90s
    telemetry = {
        "step_sec": 0.25,
        "n_steps": n_steps,
        "clean_usable_in": 0.0,
        "clean_usable_out": 90.0,
        "camera_movement": "static",
        "stability_curve": [0.85] * n_steps,
        "flow_speed_4k_curve": [130.0] * n_steps,
        "prosody_curve": [0.55] * n_steps,
        "action_energy_curve": [0.90 if (80 <= i <= 96 or 240 <= i <= 256 or 320 <= i <= 336) else 0.25 for i in range(n_steps)],
        "salience_curve": [0.92 if (80 <= i <= 96 or 240 <= i <= 256 or 320 <= i <= 336) else 0.65 for i in range(n_steps)],
    }
    moments = extract_candidate_video_moments(vid, telemetry, max_broll_sec=4.5)
    assert len(moments) >= 3
    assert all(m["recommended_speed"] == 1.0 for m in moments)
    assert any(m["action_energy_score"] >= 0.7 for m in moments)


def test_immersive_fullscreen_photo_defaults_codified(tmp_path: Path) -> None:
    brief = CreativeBrief(project_title="Test", raw_user_prompt="Test", duration_bucket="medium", target_duration_sec=120)
    assert brief.photo_mode == "anamorphic_lens_breathe"
    assert brief.enabled_photo_modes[0] == "anamorphic_lens_breathe"
    assert "passepartout_shadowbox" not in DEFAULT_IMMERSIVE_PHOTO_MODES

    questions = generate_intake_questions(tmp_path, "Family travel film")
    q_map = {q.id: q for q in questions}
    assert q_map["photo_mode"].default_answer == "anamorphic_lens_breathe"
    assert q_map["photo_effects_suite"].recommended_options == list(DEFAULT_IMMERSIVE_PHOTO_MODES)

    subclips = [
        CulledSubClip(
            subclip_id=f"ph_{i}",
            source_asset_id=f"a_{i}",
            source_path=f"/tmp/ph_{i}.jpg",
            filename=f"IMG_{i}.jpg",
            media_type="photo",
            normalized_timestamp=f"2026-12-08T10:0{i}:00Z",
            in_tc=0.0,
            out_tc=4.5,
            duration=4.5,
            orientation="landscape",
            emotion_score=8.5,
            aesthetic_score=8.8,
        )
        for i in range(4)
    ]
    bb = PipelineBlackboard(project_dir=tmp_path / "proj", media_dir=tmp_path)
    bb.creative_brief = brief
    bb.media_index = MediaIndex(source_directory=str(tmp_path), created_at="2026-12-08T00:00:00Z", subclips=subclips)
    PhotoCuratorAgent().run(bb)
    assert bb.photo_curation is not None
    for item in bb.photo_curation.items:
        if item.is_selected:
            assert item.recommended_photo_mode in DEFAULT_IMMERSIVE_PHOTO_MODES


def test_story_producer_preserves_every_distinct_calendar_day(tmp_path: Path) -> None:
    brief = CreativeBrief(project_title="Trip", raw_user_prompt="Trip", duration_bucket="medium", target_duration_sec=90)
    subclips = [
        CulledSubClip(
            subclip_id=f"v_d{day}",
            source_asset_id=f"av_{day}",
            source_path=f"/tmp/d{day}.mov",
            filename=f"D{day}.MOV",
            media_type="video",
            normalized_timestamp=f"2026-12-{day:02d}T15:00:00Z",
            in_tc=0.0,
            out_tc=4.0,
            duration=4.0,
            emotion_score=8.6,
            aesthetic_score=8.4,
        )
        for day in (6, 8, 10, 12, 13)
    ]
    bb = PipelineBlackboard(project_dir=tmp_path / "proj2", media_dir=tmp_path)
    bb.creative_brief = brief
    bb.media_index = MediaIndex(source_directory=str(tmp_path), created_at="2026-12-06T00:00:00Z", subclips=subclips)
    StoryProducerAgent().run(bb)
    assert bb.paper_edit is not None
    used_ids = {sid for ch in bb.paper_edit.chapters for sid in ch.selected_subclip_ids}
    if bb.paper_edit.cold_open_subclip_id:
        used_ids.add(bb.paper_edit.cold_open_subclip_id)
    assert "v_d13" in used_ids


def test_font_has_glyphs_rejects_notdef_tofu() -> None:
    font = titles._load_font_tier(44, tier="serif", bold=True, text="完 · 冬日记忆永存 東京・軽井沢")
    chars = [ch for ch in "完冬日记忆永存東京軽井沢"]
    assert titles._font_has_glyphs(font, chars) is True


def test_fit_focal_cover_protects_face_headroom() -> None:
    from PIL import Image
    from video_editing_ai.renderer.cinema_effects import _fit_focal_cover

    # Tall portrait image (1000x1500) with a bright blue face square high up at y in [0.15, 0.30]
    src = Image.new("RGB", (1000, 1500), (20, 20, 20))
    for y in range(225, 450):
        for x in range(400, 600):
            src.putpixel((x, y), (40, 160, 240))
    # Crop into wide 16:9 box (1280x720) with focal centered mid-torso (0.5, 0.65)
    cropped = _fit_focal_cover(
        src,
        1280,
        720,
        focal_uv=(0.5, 0.65),
        zoom_bias=1.0,
        face_boxes=[(0.40, 0.15, 0.60, 0.30)],
    )
    arr = np.asarray(cropped)
    # The upper portion of the blue face box must still be visible inside the cropped result (not sliced off!)
    blue_pixels = int(np.sum((arr[:, :, 2] > 200) & (arr[:, :, 0] < 80)))
    assert blue_pixels > 5000


def test_widescreen_diptych_twin_portrait_and_orientation_swap() -> None:
    from PIL import Image
    from video_editing_ai.models.schema import KenBurnsConfig
    from video_editing_ai.renderer.cinema_effects import build_cinema_effect_assets

    p1 = Image.new("RGB", (600, 900), (200, 100, 80))
    p2 = Image.new("RGB", (600, 900), (80, 120, 200))
    kb = KenBurnsConfig(mode="widescreen_diptych_story")
    assets_twin = build_cinema_effect_assets(
        mode="widescreen_diptych_story",
        raw_primary=p1,
        kb=kb,
        width=1280,
        height=720,
        load_companions_fn=lambda: [p2],
    )
    assert assets_twin["bar_h"] == 0
    assert assets_twin["active_h"] == 720
    assert abs(assets_twin["split_ratio_start"] - 0.495) < 0.02

    # Portrait primary + landscape companion should auto-place landscape on wider left panel
    land_comp = Image.new("RGB", (1200, 800), (30, 210, 90))
    assets_swap = build_cinema_effect_assets(
        mode="widescreen_diptych_story",
        raw_primary=p1,
        kb=kb,
        width=1280,
        height=720,
        load_companions_fn=lambda: [land_comp],
    )
    assert np.mean(np.asarray(assets_swap["left_rgb"])[:, :, 1]) > 180
    assert np.mean(np.asarray(assets_swap["right_rgb"])[:, :, 0]) > 180


def test_photo_curator_portrait_modes_and_zero_tech_colophon(tmp_path: Path) -> None:
    from video_editing_ai.agents.plugins.motion_graphics_agent import MotionGraphicsAgent
    from video_editing_ai.models.schema import (
        ChapterPlan,
        CreativeBrief,
        CulledSubClip,
        EditTimeline,
        MediaIndex,
        PaperEdit,
        TimelineSettings,
        VisualTrackItem,
    )

    brief = CreativeBrief(project_title="Tokyo Family", raw_user_prompt="Trip", duration_bucket="medium", target_duration_sec=120)
    subclips = [
        CulledSubClip(
            subclip_id=f"port_{i}",
            source_asset_id=f"pa_{i}",
            source_path=f"/tmp/port_{i}.jpg",
            filename=f"PORT_{i}.jpg",
            media_type="photo",
            normalized_timestamp=f"2026-12-08T11:0{i}:00Z",
            in_tc=0.0,
            out_tc=4.5,
            duration=4.5,
            orientation="portrait",
            emotion_score=8.6,
            aesthetic_score=8.7,
        )
        for i in range(4)
    ]
    bb = PipelineBlackboard(project_dir=tmp_path / "proj_port", media_dir=tmp_path)
    bb.creative_brief = brief
    bb.media_index = MediaIndex(source_directory=str(tmp_path), created_at="2026-12-08T00:00:00Z", subclips=subclips)
    PhotoCuratorAgent().run(bb)
    assert bb.photo_curation is not None
    portrait_unsafe = {
        "telephoto_rack_dolly",
        "anamorphic_lens_breathe",
        "cinema_gate_reveal",
        "full_bleed",
        "optical_tilt_shift",
        "cinema_iris_vignette_pull",
        "noir_chiaroscuro_sweep",
        "golden_projector_burn",
        "cinema_shutter_whip",
    }
    for item in bb.photo_curation.items:
        if item.is_selected:
            assert item.recommended_photo_mode not in portrait_unsafe
            assert "a7c" not in (item.camera_badge or "").lower()

    # Verify closing colophon emits zero technical camera/codec strings
    bb.paper_edit = PaperEdit(
        project_title="Tokyo Family",
        story_arc_summary="Family winter journey",
        chapters=[
            ChapterPlan(chapter_id="c1", title="Ch1", narrative_goal="g1", selected_subclip_ids=["port_0"]),
            ChapterPlan(chapter_id="c2", title="Ch2", narrative_goal="g2", selected_subclip_ids=["port_1"]),
        ],
    )
    bb.timeline = EditTimeline(
        project_name="Tokyo Family",
        user_prompt="Trip",
        settings=TimelineSettings(width=3840, height=2160, fps=30, hdr=True),
        visual_track=[
            VisualTrackItem(id="c1", type="photo", source="/tmp/port_0.jpg", timeline_start=0.0, duration=5.0),
            VisualTrackItem(id="c2", type="photo", source="/tmp/port_1.jpg", timeline_start=5.0, duration=5.0),
        ],
    )
    MotionGraphicsAgent().run(bb)
    closing = next(t for t in bb.timeline.title_track if t.id == "title_closing")
    joined = " | ".join(closing.colophon_lines).upper()
    assert "OPTICS" not in joined
    assert "BT.2020" not in joined
    assert "HLG" not in joined
    assert "A7C" not in joined


def test_clean_editorial_vertical_geometry_and_zero_placeholder_kicker() -> None:
    geom = compute_portrait_video_geometry(
        width=3840,
        height=2160,
        src_w=1080,
        src_h=1920,
        has_portrait_editorial_side=True,
        has_paired_photo=False,
        has_doc_card=True,
        has_bottom_seg_title=False,
    )
    assert geom["fg_h"] == 2160
    assert geom["y0"] == 0
    assert abs(geom["x_center"] - int(round(3840 * 0.30))) <= 2

    src_text = Path("src/video_editing_ai/renderer/ffmpeg_composer.py").read_text(encoding="utf-8")
    assert "SUMMER BREAK" not in src_text
    assert "has_portrait_editorial_side = False" in src_text


def test_portrait_video_crisp_edge_true_color_bokeh_gpu() -> None:
    # Construct a vertical frame with a vivid orange left side and deep green right side
    fg = torch.zeros((1, 3, 720, 404), dtype=torch.float32)
    fg[:, 0, :, :202] = 0.90
    fg[:, 1, :, :202] = 0.45
    fg[:, 2, :, :202] = 0.12
    fg[:, 0, :, 202:] = 0.10
    fg[:, 1, :, 202:] = 0.65
    fg[:, 2, :, 202:] = 0.25

    x0 = (1280 - 404) // 2
    comp = _compose_portrait_darkroom_gpu(
        fg,
        width=1280,
        height=720,
        x0=x0,
        y0=0,
        inner_px=0,
        outer_px=0,
    )
    assert comp.shape == (1, 3, 720, 1280)

    # Crisp 90-degree vertical edge: boundary pixels match exact foreground color without cosine feathering
    left_edge_px = comp[0, :, 360, x0].numpy()
    right_edge_px = comp[0, :, 360, x0 + 403].numpy()
    assert np.allclose(left_edge_px, [0.90, 0.45, 0.12], atol=1e-4)
    assert np.allclose(right_edge_px, [0.10, 0.65, 0.25], atol=1e-4)

    # True-color recognizable bokeh wings: left wing stays vivid warm orange, right wing stays vivid green
    left_wing = comp[0, :, 360, 140].numpy()
    right_wing = comp[0, :, 360, 1140].numpy()
    assert left_wing[0] > 0.70 and left_wing[0] > left_wing[2] * 3.0
    assert right_wing[1] > 0.45 and right_wing[1] > right_wing[0] * 2.0
