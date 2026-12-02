"""Unit and integration tests for the AI Photo & Video Editing Tool and Modular Multi-Agent Architecture."""

from __future__ import annotations

from pathlib import Path
import subprocess
from typing import Any

from fastapi.testclient import TestClient
from PIL import Image, ImageDraw
import pytest

from video_editing_ai.agents import (
    AgentRegistry,
    BaseEditingAgent,
    PipelineBlackboard,
    register_agent,
    run_multi_agent_pipeline,
)
from video_editing_ai.analyzer.ag_annotator import analyze_media_directory
from video_editing_ai.exporters.nle_export import export_all_nle_formats
from video_editing_ai.models.schema import EffectTrackItem, TitleOverlayItem
from video_editing_ai.planner.story_director import generate_edit_plan
from video_editing_ai.renderer.ffmpeg_composer import render_timeline
from video_editing_ai.renderer.ken_burns import build_gallery_frame_image, render_photo_clip
from video_editing_ai.renderer.titles import render_title_png
from video_editing_ai.web.app import create_app


@pytest.fixture()
def sample_media_dir(tmp_path: Path) -> Path:
    """Create a synthetic media folder with 1 test video, 2 test photos, and 1 BGM audio file."""
    media = tmp_path / "raw_media"
    media.mkdir(parents=True, exist_ok=True)

    # Generate a 3-second test video with audio tone using FFmpeg
    vid_path = media / "VID_001.mp4"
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
            "testsrc2=size=640x360:rate=30",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:sample_rate=48000",
            "-t",
            "3.0",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            str(vid_path),
        ],
        check=True,
    )

    # Create 1 portrait photo and 1 landscape photo
    p1 = Image.new("RGB", (600, 900), (40, 120, 200))
    d1 = ImageDraw.Draw(p1)
    d1.rectangle([150, 250, 450, 650], fill=(255, 210, 60))
    p1.save(media / "IMG_002.jpg", "JPEG")

    p2 = Image.new("RGB", (960, 540), (180, 70, 90))
    d2 = ImageDraw.Draw(p2)
    d2.ellipse([300, 120, 660, 420], fill=(255, 240, 200))
    p2.save(media / "IMG_003.jpg", "JPEG")

    # Create a 6-second background audio file
    bgm_path = media / "bgm.wav"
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
            "sine=frequency=220:sample_rate=48000",
            "-t",
            "6.0",
            str(bgm_path),
        ],
        check=True,
    )
    return media


def test_gallery_frame_and_photo_render(tmp_path: Path, sample_media_dir: Path) -> None:
    photo = sample_media_dir / "IMG_002.jpg"
    framed = build_gallery_frame_image(photo, width=640, height=360)
    assert framed.size == (640, 360)

    out_clip = tmp_path / "photo_clip.mp4"
    render_photo_clip(photo, out_clip, duration=1.5, width=640, height=360, fps=24)
    assert out_clip.exists() and out_clip.stat().st_size > 1000


def test_title_png_rendering(tmp_path: Path) -> None:
    for style in ("opening_card", "act_banner", "lower_third", "dialogue_badge", "closing_card"):
        item = TitleOverlayItem(
            id=f"t_{style}",
            style=style,  # type: ignore[arg-type]
            text="Gilroy Gardens 万圣节奇妙之旅",
            subtitle="THE GREAT BIG BOO • HIGHLIGHTS",
            timeline_start=0.0,
            duration=3.0,
        )
        out = render_title_png(item, tmp_path / f"{style}.png", width=640, height=360)
        assert out.exists() and out.stat().st_size > 500


def test_end_to_end_pipeline_and_web_api(tmp_path: Path, sample_media_dir: Path) -> None:
    proj_dir = tmp_path / "project"
    catalog = analyze_media_directory(
        media_dir=sample_media_dir,
        project_dir=proj_dir,
        whisper_model="base",
        use_antigravity=False,
    )
    assert len(catalog.videos) == 1
    assert len(catalog.photos) == 2
    assert (proj_dir / "annotations.yaml").exists()

    timeline, tl_path, sb_path = generate_edit_plan(
        catalog=catalog,
        user_prompt="Test adventure story",
        project_dir=proj_dir,
        width=640,
        height=360,
        fps=24,
        use_antigravity=False,
    )
    assert tl_path.exists()
    assert sb_path.exists()
    assert len(timeline.visual_track) == 3

    nle = export_all_nle_formats(timeline, proj_dir)
    assert nle["fcpxml"].exists()
    assert nle["edl"].exists()
    assert nle["otio"].exists()

    out_mp4 = proj_dir / "final_story.mp4"
    outputs = render_timeline(timeline, out_mp4)
    assert outputs["video"].exists() and outputs["video"].stat().st_size > 2000
    assert outputs["srt"].exists()
    assert outputs["ass"].exists()

    # Verify FastAPI Web Studio endpoints
    app = create_app(default_project_dir=proj_dir)
    client = TestClient(app)
    res = client.get("/api/state")
    assert res.status_code == 200
    body = res.json()
    assert body["has_annotations"] is True
    assert body["has_timeline"] is True
    assert body["has_rendered_video"] is True


def test_modular_agent_registry_and_custom_plugin(tmp_path: Path, sample_media_dir: Path) -> None:
    """Verify that future sub-agent roles can be dynamically registered and plugged into Stage 40."""
    role_ids = [cls.role_id for cls in AgentRegistry.list_all()]
    for expected in (
        "client_intake",
        "music_supervisor",
        "culler",
        "photo_curator",
        "audio_vibe",
        "story_producer",
        "dialogue_editor",
        "montage_editor",
        "vfx_designer",
        "showrunner",
        "production_director",
    ):
        assert expected in role_ids

    @register_agent
    class CustomColoristPluginAgent(BaseEditingAgent):
        role_id = "custom_colorist"
        display_name = "4b. Custom HDR Colorist (Test Plugin)"
        stage_order = 40
        description = "Test pluggable color grading agent."
        enabled_by_default = False
        requires_artifacts = ["paper_edit.json"]
        produces_artifacts = ["color_lut_manifest.json"]

        def run(self, blackboard: PipelineBlackboard) -> dict[str, Any]:
            if blackboard.timeline and blackboard.timeline.visual_track:
                first_clip = blackboard.timeline.visual_track[0]
                blackboard.timeline.effects_track.append(
                    EffectTrackItem(
                        id="fx_custom_color_01",
                        effect_type="warm_glow",
                        target_clip_id=first_clip.id,
                        timeline_start=first_clip.timeline_start,
                        duration=first_clip.duration,
                        intensity=0.5,
                        parameters={"saturation": 1.10, "brightness": 0.01},
                        created_by_agent=self.role_id,
                    )
                )
            p = blackboard.set_custom_artifact("color_lut_manifest.json", {"lut": "Rec2020_Warm_Golden"})
            blackboard.send_message(self.role_id, "showrunner", "Applied custom HDR look", {"path": str(p)})
            return {"color_manifest": str(p)}

    try:
        proj_dir = tmp_path / "plugin_test_proj"
        bb = run_multi_agent_pipeline(
            media_dir=sample_media_dir,
            project_dir=proj_dir,
            user_prompt="Warm family adventure with custom color grading",
            enabled_optional_roles=["vfx_designer", "custom_colorist"],
            width=640,
            height=360,
            fps=24,
            hdr=False,
            use_antigravity=False,
            whisper_model="base",
            render_video=False,
        )
        executed_ids = [a["role_id"] for a in bb.executed_agents]
        assert "vfx_designer" in executed_ids
        assert "custom_colorist" in executed_ids
        assert (proj_dir / "vfx_manifest.json").exists()
        assert (proj_dir / "color_lut_manifest.json").exists()
        assert bb.timeline is not None
        assert any(fx.created_by_agent == "custom_colorist" for fx in bb.timeline.effects_track)
    finally:
        AgentRegistry.unregister("custom_colorist")


def test_six_agent_coordinated_vlog_pipeline(tmp_path: Path, sample_media_dir: Path) -> None:
    """Verify full Stage 0 -> Stage 50 multi-agent coordination, JSON contracts, and Web API endpoints."""
    proj_dir = tmp_path / "multi_agent_proj"
    bb = run_multi_agent_pipeline(
        media_dir=sample_media_dir,
        project_dir=proj_dir,
        user_prompt="Create a heartwarming family vlog with rides and portraits",
        extra_audio_paths=[sample_media_dir / "bgm.wav"],
        interview_answers={
            "narrative_style": "family_keepsake_4act",
            "dialogue_preference": "keep_full_sentences_with_broll_cutaways",
            "photo_mode": "gallery_frame",
            "target_duration_sec": "60",
            "must_include_topics": "rides, portraits",
        },
        enabled_optional_roles=["vfx_designer"],
        width=640,
        height=360,
        fps=24,
        hdr=False,
        use_antigravity=False,
        whisper_model="base",
        render_video=True,
    )

    for contract_name in (
        "creative_brief.json",
        "bgm_selection.json",
        "media_index.json",
        "photo_curation.json",
        "beat_grid.json",
        "paper_edit.json",
        "vfx_manifest.json",
        "pacing_audit.json",
        "director_review.json",
        "blackboard.json",
        "timeline.yaml",
        "storyboard.md",
        "final_story.mp4",
    ):
        assert (proj_dir / contract_name).exists(), f"Missing {contract_name}"

    assert bb.creative_brief is not None
    assert bb.bgm_selection is not None
    assert bb.media_index is not None
    assert bb.photo_curation is not None
    assert bb.beat_grid is not None
    assert bb.paper_edit is not None
    assert bb.pacing_audit is not None
    assert bb.director_review is not None
    assert bb.director_review.approved_for_master_render is True
    assert bb.director_review.overall_quality_score >= 9.0
    assert bb.timeline is not None
    assert len(bb.messages) >= 5

    # Test Web Studio multi-agent endpoints
    app = create_app(default_project_dir=proj_dir)
    client = TestClient(app)

    r_agents = client.get("/api/agents")
    assert r_agents.status_code == 200
    assert len(r_agents.json()["agents"]) >= 8

    r_q = client.get("/api/intake-questions", params={"media_dir": str(sample_media_dir)})
    assert r_q.status_code == 200
    q_body = r_q.json()
    assert len(q_body["questions"]) >= 5
    assert q_body["library"]["video_count"] == 1
    assert q_body["library"]["photo_count"] == 2

    r_libs = client.get("/api/fs/libraries")
    assert r_libs.status_code == 200
    assert "libraries" in r_libs.json()

    r_insp = client.get("/api/fs/inspect", params={"media_dir": str(sample_media_dir)})
    assert r_insp.status_code == 200
    assert r_insp.json()["video_count"] == 1

    r_browse = client.get("/api/fs/browse", params={"path": str(sample_media_dir.parent)})
    assert r_browse.status_code == 200
    assert any(sub["name"] == "raw_media" for sub in r_browse.json()["subdirectories"])

    # Verify live interactive intake refinement endpoint (POST /api/intake/refine) and >2m duration support
    r_refine = client.post(
        "/api/intake/refine",
        json={
            "media_dir": str(sample_media_dir),
            "user_message": "Make it a 3 minutes extended documentary with classical piano music and 2.5D parallax",
            "interview_answers": {},
            "chat_history": [],
        },
    )
    assert r_refine.status_code == 200
    ref_body = r_refine.json()
    assert "agent_reply" in ref_body
    assert "director_note" in ref_body
    assert ref_body["draft_brief"]["target_duration_sec"] == 180.0
    assert ref_body["updated_answers"]["bgm_mood"] == "classical_chamber"
    assert len(ref_body["suggested_chips"]) >= 3

    # Verify live job start + status tracking endpoint with agent_activities & director_thoughts
    job_proj = tmp_path / "async_job_proj"
    r_job = client.post(
        "/api/jobs/start?wait=true",
        json={
            "media_dir": str(sample_media_dir),
            "project_dir": str(job_proj),
            "user_prompt": "Quick family highlight reel",
            "interview_answers": {
                "narrative_style": "family_keepsake_4act",
                "photo_mode": "parallax_gallery",
                "target_duration_sec": "155",
            },
            "enabled_optional_roles": ["vfx_designer"],
            "width": 640,
            "height": 360,
            "fps": 24,
            "hdr": False,
            "use_antigravity": False,
            "render_video": False,
        },
    )
    assert r_job.status_code == 200
    job_data = r_job.json()
    assert job_data["status"] == "completed"
    assert job_data["progress_pct"] == 100
    assert len(job_data["stages"]) >= 10
    assert len(job_data["activity_log"]) >= 5
    assert len(job_data["agent_activities"]) >= 10
    assert len(job_data["director_thoughts"]) >= 8
    assert any(th["observation"] and th["thinking"] for th in job_data["director_thoughts"])

    r_job_status = client.get("/api/jobs/status")
    assert r_job_status.status_code == 200
    assert r_job_status.json()["status"] == "completed"

    r_state = client.get("/api/state", params={"project_dir": str(proj_dir)})
    assert r_state.status_code == 200
    st = r_state.json()
    assert st["agent_contracts"]["creative_brief"] is not None
    assert st["agent_contracts"]["pacing_audit"] is not None
    assert st["agent_contracts"]["director_review"] is not None
    assert st["agent_contracts"]["vfx_manifest"] is not None
    assert st["project_summary"]["has_rendered_video"] is True

    # Verify dedicated newly-rendered video download endpoint
    r_dl = client.get("/api/projects/download-video", params={"project_dir": str(proj_dir)})
    assert r_dl.status_code == 200
    assert "attachment" in r_dl.headers.get("content-disposition", "").lower()
    assert "no-store" in r_dl.headers.get("cache-control", "").lower()
    assert len(r_dl.content) > 1000

    # Verify project management endpoints (list, create, load, reset)
    r_projs = client.get("/api/projects")
    assert r_projs.status_code == 200
    assert "projects" in r_projs.json()

    custom_proj_dir = tmp_path / "custom_trip_project"
    r_create = client.post(
        "/api/projects/create",
        json={
            "project_name": "Custom Trip",
            "media_dir": str(sample_media_dir),
            "project_dir": str(custom_proj_dir),
        },
    )
    assert r_create.status_code == 200
    assert (custom_proj_dir / "project_meta.json").exists()

    r_load = client.post("/api/projects/load", json={"project_dir": str(proj_dir)})
    assert r_load.status_code == 200
    assert r_load.json()["project"]["has_rendered_video"] is True

    assert (job_proj / "timeline.yaml").exists()
    r_reset = client.post("/api/projects/reset", json={"project_dir": str(job_proj)})
    assert r_reset.status_code == 200
    assert r_reset.json()["removed_files_count"] >= 5
    assert not (job_proj / "timeline.yaml").exists()
    assert (job_proj / "project_meta.json").exists()


def test_antigravity_skill_cli_and_global_sync(tmp_path: Path, sample_media_dir: Path) -> None:
    """Verify the Antigravity Skill package (SKILL.md, references, scripts/ai_video_studio_skill.py, and global sync)."""
    import json
    import sys
    from video_editing_ai.cli import sync_skill_to_global
    from video_editing_ai.models.schema import EditTimeline

    installed_skill = sync_skill_to_global(dest_root=tmp_path / "global_skills")
    assert (installed_skill / "SKILL.md").exists()
    script_path = installed_skill / "scripts" / "ai_video_studio_skill.py"
    assert script_path.exists()
    assert len(list((installed_skill / "references").glob("*.md"))) >= 11

    skill_proj = tmp_path / "skill_cli_proj"

    # 1. inspect-library
    res_insp = subprocess.run(
        [
            sys.executable,
            str(script_path),
            "inspect-library",
            "--media-dir",
            str(sample_media_dir),
            "--project-dir",
            str(skill_proj),
            "--prompt",
            "Family museum trip",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "Director Recommends:" in res_insp.stdout
    assert (skill_proj / "library_inspection.json").exists()

    # 2. intake-refine
    subprocess.run(
        [
            sys.executable,
            str(script_path),
            "intake-refine",
            "--media-dir",
            str(sample_media_dir),
            "--project-dir",
            str(skill_proj),
            "--prompt",
            "Cinematic 3 minute museum keepsake with classical piano",
            "--duration",
            "180",
            "--photo-mode",
            "parallax_gallery",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert (skill_proj / "creative_brief.json").exists()
    assert (skill_proj / "intake_consultation.json").exists()

    # 3. Modular run-stage (Part 1: Stages 00..15)
    subprocess.run(
        [
            sys.executable,
            str(script_path),
            "run-stage",
            "--stage",
            "client_intake,music_supervisor,culler,audio_vibe,photo_curator",
            "--project-dir",
            str(skill_proj),
            "--media-dir",
            str(sample_media_dir),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert (skill_proj / "bgm_selection.json").exists()
    assert (skill_proj / "photo_curation.json").exists()
    assert (skill_proj / "contact_sheets" / "contact_sheets_manifest.json").exists()

    # 3b. render-contact-sheets & apply-vision-curation (Feedback 1: Mechanical Sheets -> AI Curation -> Mechanical Persistence)
    subprocess.run(
        [
            sys.executable,
            str(script_path),
            "render-contact-sheets",
            "--project-dir",
            str(skill_proj),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    cs_manifest = json.loads((skill_proj / "contact_sheets" / "contact_sheets_manifest.json").read_text(encoding="utf-8"))
    assert len(cs_manifest["photo_contact_sheets"]) >= 1
    assert Path(cs_manifest["photo_contact_sheets"][0]["sheet_path"]).exists()

    # 4. Modular run-stage (Part 2: Stages 20..60)
    subprocess.run(
        [
            sys.executable,
            str(script_path),
            "run-stage",
            "--stage",
            "story_producer,dialogue_editor,montage_editor,vfx_designer,showrunner,production_director",
            "--project-dir",
            str(skill_proj),
            "--media-dir",
            str(sample_media_dir),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert (skill_proj / "timeline.yaml").exists()
    assert (skill_proj / "director_review.json").exists()
    assert (skill_proj / "candidate_story_digest.json").exists()

    # Verify Feedback 2: Cold-Open Teaser Hook (clip_000_hook at 0.0s before title_opening)
    tl_before = EditTimeline.from_yaml(skill_proj / "timeline.yaml")
    assert tl_before.visual_track[0].clip_id == "clip_000_hook"
    assert tl_before.visual_track[0].timeline_start == 0.0
    assert tl_before.visual_track[0].act == "Cold Open Teaser"

    # Apply AI Agent vision curation override & verify persistence into photo_curation.json & timeline.yaml
    first_photo_name = cs_manifest["photo_contact_sheets"][0]["items"][0]["filename"]
    subprocess.run(
        [
            sys.executable,
            str(script_path),
            "apply-vision-curation",
            "--project-dir",
            str(skill_proj),
            "--overrides-json",
            json.dumps(
                [
                    {
                        "filename": first_photo_name,
                        "selected": True,
                        "hero_pick": True,
                        "caption_title": "Winged Victory of Samothrace",
                        "caption_subtitle": "Daru Staircase · Denon Wing, Louvre",
                    }
                ]
            ),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert (skill_proj / "vision_curation_applied.json").exists()

    # Apply AI Agent Story Plan override (Feedback 2: apply-story-plan)
    subprocess.run(
        [
            sys.executable,
            str(script_path),
            "apply-story-plan",
            "--project-dir",
            str(skill_proj),
            "--overrides-json",
            json.dumps(
                {
                    "cold_open_hook_caption": "Inside the Louvre · A Family Day in Paris",
                    "cold_open_rationale": "AI Agent selected opening kinetic walk toward the Pyramid.",
                }
            ),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    pe_doc = json.loads((skill_proj / "paper_edit.json").read_text(encoding="utf-8"))
    assert pe_doc["cold_open_hook_caption"] == "Inside the Louvre · A Family Day in Paris"

    # 4b. Surgical Timeline Edit (Feedback 3: edit-cut with ripple shifting)
    old_dur = tl_before.total_duration
    subprocess.run(
        [
            sys.executable,
            str(script_path),
            "edit-cut",
            "--project-dir",
            str(skill_proj),
            "--ops-json",
            json.dumps(
                [
                    {
                        "action": "update-plaque",
                        "clip_id": "clip_000_hook",
                        "caption_title": "Cold Open · Louvre Courtyard",
                        "caption_subtitle": "Paris · 4K HDR Master",
                    },
                    {
                        "action": "trim",
                        "clip_id": "clip_000_hook",
                        "delta_sec": -0.5,
                    },
                ]
            ),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    tl_after = EditTimeline.from_yaml(skill_proj / "timeline.yaml")
    assert tl_after.visual_track[0].caption_title == "Cold Open · Louvre Courtyard"
    assert round(tl_after.total_duration, 2) == round(old_dur - 0.5, 2)

    # 4c. Fast Segment Preview Renderer (Feedback 3: render-segment)
    seg_mp4 = skill_proj / "segments" / "preview_0_4s.mp4"
    subprocess.run(
        [
            sys.executable,
            str(script_path),
            "render-segment",
            "--project-dir",
            str(skill_proj),
            "--start",
            "0",
            "--end",
            "4",
            "--fast-preview",
            "--output-mp4",
            str(seg_mp4),
            "--extract-frames",
            "1,2",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert seg_mp4.exists() and seg_mp4.stat().st_size > 1000

    # 5. project reset
    subprocess.run(
        [
            sys.executable,
            str(script_path),
            "project",
            "--action",
            "reset",
            "--project-dir",
            str(skill_proj),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert not (skill_proj / "timeline.yaml").exists()
    assert (skill_proj / "project_meta.json").exists()


def test_cross_platform_macbook_pro_2019_hardware_encoding_and_filters(monkeypatch) -> None:
    """Verify 2019 MacBook Pro (Intel + AMD Radeon Pro + Apple T2 VideoToolbox / Boot Camp AMF) support."""
    from video_editing_ai.renderer import ken_burns

    # 1. Simulate 2019 MacBook Pro on macOS (hevc_videotoolbox)
    monkeypatch.setattr(ken_burns, "detect_best_video_encoder", lambda hdr=True: "hevc_videotoolbox" if hdr else "h264_videotoolbox")
    vt_hdr_args = ken_burns.get_video_encoder_args(hdr=True)
    assert "hevc_videotoolbox" in vt_hdr_args
    assert "main10" in vt_hdr_args
    assert "p010le" in vt_hdr_args

    vt_sdr_args = ken_burns.get_video_encoder_args(hdr=False)
    assert "h264_videotoolbox" in vt_sdr_args

    # 2. Simulate 2019 MacBook Pro on Windows Boot Camp (AMD Radeon Pro 5500M -> hevc_amf)
    monkeypatch.setattr(ken_burns, "detect_best_video_encoder", lambda hdr=True: "hevc_amf" if hdr else "h264_amf")
    amf_hdr_args = ken_burns.get_video_encoder_args(hdr=True)
    assert "hevc_amf" in amf_hdr_args
    assert "p010le" in amf_hdr_args

    # 3. Simulate macOS FFmpeg build without libzimg (zscale unavailable)
    monkeypatch.setattr(ken_burns, "has_ffmpeg_filter", lambda name: False)
    hdr_filters_no_zscale = ken_burns.build_hdr_color_filters("709")
    assert all("zscale" not in f for f in hdr_filters_no_zscale)
    assert "format=p010le" in hdr_filters_no_zscale
    assert any("arib-std-b67" in f for f in hdr_filters_no_zscale)

    # 4. Simulate FFmpeg build with zscale available
    monkeypatch.setattr(ken_burns, "has_ffmpeg_filter", lambda name: True)
    hdr_filters_with_zscale = ken_burns.build_hdr_color_filters("709")
    assert any("zscale" in f for f in hdr_filters_with_zscale)


def test_premium_photo_effects_modes_and_finishers(tmp_path: Path) -> None:
    """Verify all 19 Premium Photo Presentation Modes + 10 Atmospheric Finishers and 4x5 showcase sheet generator."""
    import numpy as np
    from PIL import Image, ImageDraw
    from video_editing_ai.models.schema import (
        VALID_PHOTO_MODES,
        VALID_PHOTO_OVERLAY_FX,
        KenBurnsConfig,
    )
    from video_editing_ai.renderer.ken_burns import (
        _prepare_photo_scene_context,
        _render_photo_frame_from_context,
        render_photo_clip,
        render_photo_effects_showcase_sheet,
    )

    p1 = tmp_path / "photo_1.jpg"
    p2 = tmp_path / "photo_2.jpg"
    p3 = tmp_path / "photo_3.jpg"
    p_vert = tmp_path / "photo_vert.jpg"
    for idx, p in enumerate((p1, p2, p3), start=1):
        img = Image.new("RGB", (640, 480), (40 * idx, 80, 140))
        d = ImageDraw.Draw(img)
        d.rectangle([120, 90, 520, 390], fill=(235, 195, 95), outline=(255, 255, 255), width=6)
        img.save(p, quality=90)
    # Also test tall vertical portrait source to verify zero edge black bars across aspect ratios
    v_img = Image.new("RGB", (300, 480), (70, 110, 145))
    ImageDraw.Draw(v_img).rectangle([55, 80, 245, 400], fill=(225, 185, 110), outline=(255, 255, 255), width=5)
    v_img.save(p_vert, quality=90)

    # All active + disabled-fallback modes paired across all 11 finishers (+ 'none')
    modes_and_finishers = [
        ("passepartout_shadowbox", "architectural_window_dapple"),
        ("kinfolk_linen_folio", "fine_art_rag_texture"),
        ("panoramic_frieze_scroll", "none"),
        ("atelier_layered_duo", "golden_light_leak"),
        ("leica_frame_finder", "nostalgic_film_grain"),
        ("cinematic_depth_3d", "halation_bloom_35mm"),
        ("aperture_rack_focus", "museum_spotlight"),
        ("dolly_zoom_vertigo", "anamorphic_streak"),
        ("archival_color_bloom", "caustic_water_shimmer"),
        ("contact_sheet_zoom", "nostalgic_film_grain"),
        ("split_diopter_focus", "anamorphic_streak"),
        ("glassmorphic_pedestal", "prism_chromatic_edge"),
        ("medium_format_slide", "golden_light_leak"),
        ("floating_tilt_plate", "velvet_vignette_rembrandt"),
        ("criterion_atelier_split", "fine_art_rag_texture"),
        ("triptych_cinematic", "fine_art_rag_texture"),
        ("polaroid_scrapbook", "nostalgic_film_grain"),
        ("curator_loupe", "velvet_vignette_rembrandt"),
        ("editorial_magazine", "museum_spotlight"),
        ("cinema_anamorphic", "champagne_bokeh"),
        ("diptych_frame", "none"),
        ("parallax_gallery", "golden_light_leak"),
        ("gallery_frame", "prism_chromatic_edge"),
        ("full_bleed", "caustic_water_shimmer"),
        ("links_white_matte", "none"),
        ("swiss_monograph_grid", "none"),
        ("editorial_bookspread", "fine_art_rag_texture"),
        ("gallery_wall_triptych", "none"),
        ("archival_lightbox_strip", "nostalgic_film_grain"),
        ("optical_tilt_shift", "none"),
        ("darkroom_developer_reveal", "none"),
        ("cinema_gate_reveal", "none"),
        ("prism_glass_refraction", "none"),
        ("venetian_sunbeam_pan", "none"),
        ("vintage_postcard_deck", "none"),
        ("viewfinder_shutter_snap", "none"),
        ("accordion_leporello_fold", "none"),
        ("film_strip_sprocket_glide", "none"),
        ("museum_acrylic_float", "none"),
        ("kinetic_triptych_reveal", "none"),
        ("museum_easel_studio", "none"),
        ("analog_projector_slide", "none"),
        ("linen_portfolio_box", "none"),
        ("film_contact_loupe_3d", "none"),
        ("sunlit_glass_vitrine", "none"),
        ("darkroom_tray_ripples", "none"),
        ("snapshot_freeze_hud", "none"),
        ("coverflow_stage_3d", "none"),
        ("carousel_ring_3d", "none"),
        ("helix_spiral_3d", "none"),
        ("depth_cloud_flythrough_3d", "none"),
        ("photo_wall_swoop_3d", "none"),
        ("hexagon_mosaic_gallery", "none"),
        ("concentric_iris_mask", "none"),
        ("diagonal_slice_parallax", "none"),
        ("anamorphic_lens_breathe", "none"),
        ("cinema_shutter_whip", "none"),
        ("golden_projector_burn", "none"),
        ("widescreen_diptych_story", "none"),
        ("noir_chiaroscuro_sweep", "none"),
        ("cinema_iris_vignette_pull", "none"),
        ("quad_cinema_contact_reel", "none"),
        ("telephoto_rack_dolly", "none"),
    ]
    assert {m for m, _ in modes_and_finishers} == set(VALID_PHOTO_MODES)
    covered_fx = {fx for _, fx in modes_and_finishers}
    assert covered_fx == set(VALID_PHOTO_OVERLAY_FX)

    for idx_case, (mode_name, fx_name) in enumerate(modes_and_finishers):
        primary = p_vert if idx_case % 2 == 1 else p1
        kb = KenBurnsConfig(
            mode=mode_name,  # type: ignore[arg-type]
            overlay_fx=fx_name,  # type: ignore[arg-type]
            secondary_source=str(p2),
            tertiary_source=str(p3),
            caption_title=f"Title for {mode_name}",
            caption_subtitle=f"Subtitle with {fx_name} finisher",
            camera_badge="GALLERY 4K HDR",
        )
        ctx = _prepare_photo_scene_context(primary, width=480, height=270, kb=kb)
        for t_check in (0.0, 0.5, 1.0):
            frame = _render_photo_frame_from_context(ctx, t_norm=t_check, f_idx=15, duration=2.0, fps=24)
            assert frame.size == (480, 270)
            # Ensure no out-of-bounds pure black bar on left or right edges at any point in the animation
            assert frame.getpixel((0, 135)) != (0, 0, 0), f"Left edge black bar in {mode_name} at t={t_check}"
            assert frame.getpixel((479, 135)) != (0, 0, 0), f"Right edge black bar in {mode_name} at t={t_check}"

    # Render an actual MP4 clip with a new 3D projective mode + new optical finisher
    out_mp4 = tmp_path / "tilt_anamorphic_clip.mp4"
    render_photo_clip(
        photo_path=p_vert,
        output_mp4=out_mp4,
        duration=1.0,
        width=480,
        height=270,
        fps=12,
        hdr=False,
        ken_burns=KenBurnsConfig(
            mode="floating_tilt_plate",
            overlay_fx="anamorphic_streak",
            caption_title="Architectural Relief Plate",
            caption_subtitle="Projective 3D Orbit · Specular Streak",
        ),
    )
    assert out_mp4.exists() and out_mp4.stat().st_size > 1000

    # Render the 4x6 (24-tile) showcase sheet
    showcase_jpg = tmp_path / "showcase_24modes.jpg"
    render_photo_effects_showcase_sheet(
        photo_path=p1,
        output_jpg=showcase_jpg,
        secondary_path=p2,
        tertiary_path=p3,
        tile_width=320,
        tile_height=180,
    )
    assert showcase_jpg.exists() and showcase_jpg.stat().st_size > 8000

    # Regression 1: curator_loupe targets an off-center high-salience object rather than flat background
    p_sal = tmp_path / "salient_upper_left.jpg"
    sal_img = Image.new("RGB", (600, 800), (140, 140, 140))
    sal_d = ImageDraw.Draw(sal_img)
    sal_d.rectangle([70, 110, 210, 260], fill=(235, 72, 48), outline=(255, 255, 255), width=6)
    sal_d.ellipse([95, 135, 185, 235], fill=(40, 210, 225), outline=(20, 20, 20), width=4)
    sal_img.save(p_sal, quality=95)
    ctx_loupe = _prepare_photo_scene_context(
        p_sal,
        width=640,
        height=360,
        kb=KenBurnsConfig(mode="curator_loupe", overlay_fx="none"),
    )
    lx_mid = 0.5 * (ctx_loupe["loupe_start_xy"][0] + ctx_loupe["loupe_end_xy"][0])
    ly_mid = 0.5 * (ctx_loupe["loupe_start_xy"][1] + ctx_loupe["loupe_end_xy"][1])
    assert lx_mid < 320 and ly_mid < 180, f"Loupe missed upper-left salient region: ({lx_mid:.1f}, {ly_mid:.1f})"

    # Regression 2: panoramic_frieze_scroll preserves exact 1:1 square aspect ratio without horizontal squish
    p_sq = tmp_path / "square_marker.jpg"
    sq_img = Image.new("RGB", (600, 600), (60, 80, 110))
    ImageDraw.Draw(sq_img).rectangle([120, 120, 480, 480], fill=(220, 40, 40))
    sq_img.save(p_sq, quality=95)
    ctx_frieze = _prepare_photo_scene_context(
        p1,
        width=640,
        height=360,
        kb=KenBurnsConfig(mode="panoramic_frieze_scroll", secondary_source=str(p_sq), tertiary_source=str(p3), caption_title=""),
    )
    fr_mid = np.asarray(_render_photo_frame_from_context(ctx_frieze, t_norm=0.5, f_idx=15, duration=3.0, fps=30))
    red_mask = (fr_mid[:, :, 0] > 180) & (fr_mid[:, :, 1] < 80) & (fr_mid[:, :, 2] < 80)
    ys, xs = np.where(red_mask)
    assert ys.size > 0
    box_ar = (int(xs.max()) - int(xs.min()) + 1) / float(int(ys.max()) - int(ys.min()) + 1)
    assert 0.90 <= box_ar <= 1.12, f"Panoramic frieze distorted square print aspect ratio: {box_ar:.3f}"

    # Regression 3: links_white_matte contextual exhibition canvas uses calm limestone (never stark 255 corners)
    ctx_limestone = _prepare_photo_scene_context(
        p1,
        width=640,
        height=360,
        kb=KenBurnsConfig(mode="links_white_matte", overlay_fx="none"),
    )
    fr_limestone = np.asarray(_render_photo_frame_from_context(ctx_limestone, t_norm=0.5, f_idx=15, duration=3.0, fps=30))
    corner_mean = float(fr_limestone[8, 8].mean())
    assert 180.0 <= corner_mean <= 220.0, f"links_white_matte corner too bright/dark: {corner_mean:.1f}"


def test_ai_creative_intelligence_and_interactive_multi_choice_intake(
    tmp_path: Path, sample_media_dir: Path
) -> None:
    """Verify interactive multi-select intake, ask_question payload, video/timeline AI overrides, and Director screening sheet."""
    from video_editing_ai.agents import (
        apply_timeline_intelligence_overrides,
        apply_video_curation_overrides,
        build_ask_question_tool_payload,
        generate_intake_questions,
        refine_intake_interactively,
        render_director_screening_sheet,
        render_video_culling_contact_sheets,
        run_multi_agent_pipeline,
    )
    from video_editing_ai.models.schema import EditTimeline, MediaIndex

    # 1. Interactive Intake Questions + Multi-Select + Recommendations + ask_question payload
    questions = generate_intake_questions(sample_media_dir, "Paris Louvre museum & family trip")
    assert len(questions) == 8
    q_by_id = {q.id: q for q in questions}
    assert q_by_id["photo_effects_suite"].is_multi_select is True
    assert q_by_id["photo_overlay_finishers"].is_multi_select is True
    assert q_by_id["must_include_topics"].is_multi_select is True
    assert len(q_by_id["photo_effects_suite"].recommended_options) >= 3
    assert q_by_id["target_duration_sec"].recommendation_rationale != ""

    ask_payload = build_ask_question_tool_payload(questions, max_questions=4)
    assert len(ask_payload) == 4
    assert any(item["is_multi_select"] for item in ask_payload)
    assert all(any(opt.startswith("(Recommended)") for opt in item["options"]) for item in ask_payload)

    # 2. Interactive Refinement with Multi-Select Photo Effects & Finishers
    ref = refine_intake_interactively(
        media_dir=sample_media_dir,
        user_message="Apply all Director recommendations with parallax gallery and curator loupe",
        interview_answers={
            "photo_effects_suite": "parallax_gallery, floating_tilt_plate, curator_loupe, polaroid_scrapbook",
            "photo_overlay_finishers": "golden_light_leak, museum_spotlight",
        },
    )
    draft = ref["draft_brief"]
    assert "parallax_gallery" in draft["enabled_photo_modes"]
    assert "floating_tilt_plate" in draft["enabled_photo_modes"]
    assert "curator_loupe" in draft["enabled_photo_modes"]
    assert "golden_light_leak" in draft["enabled_overlay_fx"]
    assert "recommended_duration_sec" in draft["director_recommendations"]
    assert len(ref["ask_question_payload"]) == 4

    # 3. Run multi-agent pipeline and verify AI Video Culling Sheet, Timeline Intelligence & Director Screening Sheet
    proj_dir = tmp_path / "ai_intel_proj"
    bb = run_multi_agent_pipeline(
        media_dir=sample_media_dir,
        project_dir=proj_dir,
        user_prompt="Paris family adventure with rich captions and transitions",
        interview_answers={
            "photo_effects_suite": "parallax_gallery, curator_loupe, polaroid_scrapbook, editorial_magazine",
            "photo_overlay_finishers": "golden_light_leak, museum_spotlight",
        },
        width=640,
        height=360,
        fps=24,
        hdr=False,
        use_antigravity=False,
        whisper_model="base",
        render_video=False,
    )
    assert bb.timeline is not None
    assert bb.director_review is not None
    assert bb.director_review.screening_sheet_path is not None
    assert Path(bb.director_review.screening_sheet_path).exists()

    # Verify video culling contact sheet & AI video curation override helper
    vcs = render_video_culling_contact_sheets(proj_dir)
    assert vcs["video_clips_count"] >= 1
    assert len(vcs["contact_sheets"]) >= 1
    assert Path(vcs["contact_sheets"][0]).exists()

    mi = MediaIndex.from_json_file(proj_dir / "media_index.json")
    first_vid = next(s for s in mi.subclips if s.media_type == "video")
    vc_res = apply_video_curation_overrides(
        proj_dir,
        {
            "videos": {
                first_vid.subclip_id: {
                    "recommended_transition": "dissolve",
                    "annotation_title": "AI Curated Opening Vista",
                    "annotation_subtitle": "AI 精选开篇实景镜头",
                }
            }
        },
    )
    assert vc_res["updated_video_clips"] == 1

    # Verify AI timeline intelligence override helper (transitions, hold duration, Track V3 lower-third captions)
    first_clip_id = bb.timeline.visual_track[0].id
    ti_res = apply_timeline_intelligence_overrides(
        proj_dir,
        {
            "clips": {
                first_clip_id: {
                    "transition_in": "dissolve",
                    "transition_out": "crossfade",
                    "duration": 4.2,
                }
            },
            "lower_thirds": [
                {
                    "id": "title_lt_custom_01",
                    "clip_id": first_clip_id,
                    "text": "Pont Alexandre III & Eiffel View",
                    "subtitle": "亚历山大三世桥与埃菲尔铁塔远眺",
                    "duration": 3.0,
                }
            ],
        },
    )
    assert ti_res["updated_items"] >= 2
    tl_updated = EditTimeline.from_yaml(proj_dir / "timeline.yaml")
    assert any(t.id == "title_lt_custom_01" and t.style == "lower_third" for t in tl_updated.title_track)

    screening_jpg = render_director_screening_sheet(proj_dir)
    assert screening_jpg.exists() and screening_jpg.stat().st_size > 5000


def test_zero_project_specific_hardcodings_and_pure_ai_delegation(tmp_path: Path, sample_media_dir: Path) -> None:
    """
    Verify that no project-specific lookup tables (e.g. LOUVRE_CURATED_MASTERPIECES), location branches
    (is_louvre, is_halloween, louvre_paris, halloween_park), or hardcoded clip filenames exist in src/,
    and that PhotoCuratorAgent delegates creative subject annotation to AI decisions (ai_decisions/photo_curator.json).
    """
    import json
    import re
    from video_editing_ai.agents import photo_curator_agent, run_multi_agent_pipeline
    from video_editing_ai.models.schema import PhotoCurationReport

    assert not hasattr(photo_curator_agent, "LOUVRE_CURATED_MASTERPIECES")

    repo_root = Path(__file__).resolve().parent.parent
    checked_files = (
        list((repo_root / "src").rglob("*.py"))
        + list((repo_root / "src").rglob("*.html"))
        + list((repo_root / ".agent").rglob("*.py"))
        + list((repo_root / ".agent").rglob("*.md"))
    )
    forbidden_pattern = re.compile(
        r"(LOUVRE_CURATED_MASTERPIECES|\bis_louvre\b|\bis_halloween\b|\blouvre_paris\b|\bhalloween_park\b"
        r"|_DSC4025|PXL_20260419|ILCE-7CM2|is_dedicated_camera|louvre_day_trip_project|2026-10-31|hihao)",
        re.IGNORECASE,
    )
    violations: list[str] = []
    for p in checked_files:
        text = p.read_text(encoding="utf-8", errors="ignore")
        for m in forbidden_pattern.finditer(text):
            violations.append(f"{p.relative_to(repo_root)}: {m.group(0)}")
    assert violations == [], f"Found project-specific hardcodings: {violations}"

    cjk_pattern = re.compile(r"[\u4e00-\u9fff]+")
    cjk_violations: list[str] = []
    allowed_multilingual_parsers = {"intake_agent.py", "transcriber.py"}
    for p in (repo_root / "src").rglob("*.py"):
        if p.name in allowed_multilingual_parsers:
            continue
        text = p.read_text(encoding="utf-8", errors="ignore")
        for m in cjk_pattern.finditer(text):
            cjk_violations.append(f"{p.relative_to(repo_root)}: {m.group(0)}")
    assert cjk_violations == [], f"Found hardcoded CJK fallback strings in src/: {cjk_violations}"

    # Verify AI delegation via ai_decisions/photo_curator.json
    proj_dir = tmp_path / "pure_ai_proj"
    ai_dir = proj_dir / "ai_decisions"
    ai_dir.mkdir(parents=True, exist_ok=True)
    (ai_dir / "photo_curator.json").write_text(
        json.dumps(
            {
                "curatorial_statement": "AI Vision analyzed contact sheets and identified botanical & architectural subjects.",
                "items": [
                    {
                        "tile_id": "#01",
                        "is_selected": True,
                        "annotation_title": "AI-Analyzed Botanical Conservatory Dome",
                        "annotation_subtitle": "AI 视觉识别 · 植物园玻璃穹顶与光影",
                        "subject_category": "landmark_architecture",
                        "recommended_photo_mode": "curator_loupe",
                        "overlay_fx": "museum_spotlight",
                        "curation_rationale": "AI identified intricate iron lattice work suited for 1.65x optical loupe.",
                    }
                ],
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    bb = run_multi_agent_pipeline(
        media_dir=sample_media_dir,
        project_dir=proj_dir,
        user_prompt="Botanical conservatory documentary",
        width=640,
        height=360,
        fps=24,
        hdr=False,
        use_antigravity=False,
        whisper_model="base",
        render_video=False,
    )
    pc = PhotoCurationReport.from_json_file(proj_dir / "photo_curation.json")
    assert "AI Vision analyzed contact sheets" in pc.curatorial_statement
    assert any(it.annotation_title == "AI-Analyzed Botanical Conservatory Dome" for it in pc.items)
    assert any(it.recommended_photo_mode == "curator_loupe" for it in pc.items)

    # Verify all 5 new big-budget post-production departments executed and wrote their contracts
    from video_editing_ai.models.schema import (
        CinematographyReport,
        ColorGradeReport,
        MotionGraphicsReport,
        NarrationScriptReport,
        SoundDesignReport,
        TitleOverlayItem,
    )
    from video_editing_ai.renderer.titles import render_title_png

    executed_roles = {a["role_id"] for a in bb.executed_agents}
    for required_role in (
        "dit_ingest",
        "cast_tracker",
        "narrator_voiceover",
        "camera_operator",
        "lead_editor",
        "title_designer",
        "hdr_colorist",
        "sound_mixer",
        "visual_qc",
        "nle_exporter",
    ):
        assert required_role in executed_roles, f"Missing post-production agent {required_role}"

    # Verify backward-compatible legacy role_id aliases still resolve cleanly
    assert AgentRegistry.get("motion_graphics") is AgentRegistry.get("title_designer")
    assert AgentRegistry.get("colorist") is AgentRegistry.get("hdr_colorist")
    assert AgentRegistry.get("sound_designer") is AgentRegistry.get("sound_mixer")

    nar_report = NarrationScriptReport.from_json_file(proj_dir / "narration_script.json")
    assert nar_report.total_cues >= 1
    assert nar_report.delivery_mode == "visual_editorial_cards"
    assert nar_report.cues[0].audio_path == ""
    assert bb.timeline is not None
    assert all(a.role != "voiceover" for a in bb.timeline.audio_tracks)

    cam_report = CinematographyReport.from_json_file(proj_dir / "cinematography_report.json")
    assert len(cam_report.operations) >= 1

    mg_report = MotionGraphicsReport.from_json_file(proj_dir / "motion_graphics_plan.json")
    assert mg_report.graphics_injected >= 1

    col_report = ColorGradeReport.from_json_file(proj_dir / "color_grade_plan.json")
    assert col_report.shots_matched_count >= 1
    assert col_report.primary_film_stock_look in (
        "archival_kodak_2383",
        "museum_chiaroscuro",
        "golden_hour_warmth",
        "twilight_teal_amber",
        "neutral_reference",
    )

    sd_report = SoundDesignReport.from_json_file(proj_dir / "sound_design_plan.json")
    assert sd_report.j_l_cut_crossfade_sec >= 0.33

    # Verify route_map_card rendering via render_title_png
    route_png = tmp_path / "route_map_test.png"
    render_title_png(
        TitleOverlayItem(
            id="mg_route_01",
            style="route_map_card",
            text="Chapter 2: Botanical Glasshouse",
            subtitle="Journey Waypoint 2 of 4 · Conservatory Wing",
            timeline_start=12.0,
            duration=3.2,
            map_waypoints=[
                {"label": "Entrance", "completed": True, "active": False},
                {"label": "Glasshouse", "completed": True, "active": True},
                {"label": "Terrace", "completed": False, "active": False},
            ],
        ),
        route_png,
        width=960,
        height=540,
    )
    assert route_png.exists() and route_png.stat().st_size > 2000





