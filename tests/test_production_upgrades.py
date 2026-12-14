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
