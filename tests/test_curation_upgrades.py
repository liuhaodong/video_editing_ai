"""Tests for story-first and quality-first photo/video curation upgrades."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess

import numpy as np
from PIL import Image, ImageDraw

from video_editing_ai.agents.base import PipelineBlackboard
from video_editing_ai.agents.culler_agent import CullerAgent
from video_editing_ai.agents.dit_ingest_agent import DITIngestAgent
from video_editing_ai.agents.photo_curator_agent import (
    PhotoCuratorAgent,
    _cluster_bursts_anti_chaining,
    _is_dedicated_camera,
    apply_vision_curation_overrides,
    render_curation_contact_sheets,
    render_event_curation_boards,
    render_loupe_inspection_sheets,
)
from video_editing_ai.analyzer.live_photo_filter import (
    is_live_photo_video,
    is_superseded_apple_original,
)
from video_editing_ai.analyzer.neural_vision import (
    NeuralVisionCurator,
    compute_quality_and_archetype_from_embeddings,
)
from video_editing_ai.models.schema import (
    CreativeBrief,
    CulledSubClip,
    CuratedPhotoItem,
    EditTimeline,
    MediaIndex,
    TimelineSettings,
)


def _save_patterned_jpg(path: Path, seed_col: tuple[int, int, int], size: tuple[int, int] = (480, 320)) -> None:
    im = Image.new("RGB", size, seed_col)
    dr = ImageDraw.Draw(im)
    for y in range(0, size[1], 12):
        dr.line([(0, y), (size[0], y)], fill=((seed_col[0] + y) % 255, seed_col[1], (seed_col[2] + 40) % 255), width=4)
    dr.rectangle([size[0] // 4, size[1] // 4, (size[0] * 3) // 4, (size[1] * 3) // 4], outline=(245, 225, 175), width=6)
    im.save(path, quality=92)


def test_ingest_hygiene_live_photo_edited_original_gps_and_utc_sort(tmp_path: Path) -> None:
    media_dir = tmp_path / "media"
    proj_dir = tmp_path / "proj"
    media_dir.mkdir(parents=True, exist_ok=True)
    proj_dir.mkdir(parents=True, exist_ok=True)

    # 1. Edited IMG_E1566.jpg supersedes unedited IMG_1566.jpg; IMG_1566.MOV is still detected as Live Photo companion
    p_orig = media_dir / "IMG_1566.jpg"
    p_edit = media_dir / "IMG_E1566.jpg"
    p_live = media_dir / "IMG_1566.MOV"
    _save_patterned_jpg(p_orig, (80, 90, 110))
    _save_patterned_jpg(p_edit, (95, 125, 155))
    subprocess.run(
        [
            "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
            "-f", "lavfi", "-i", "color=c=blue:s=320x180:r=15:d=1.8",
            "-c:v", "libx264", "-pix_fmt", "yuv420p", str(p_live),
        ],
        check=True,
    )

    sibs = ["IMG_1566.jpg", "IMG_E1566.jpg", "IMG_1566.MOV"]
    assert is_superseded_apple_original(p_orig, sibs) is True
    assert is_superseded_apple_original(p_edit, sibs) is False
    assert is_live_photo_video(p_live, ["IMG_E1566.HEIC"], duration_sec=1.8) is True

    # 2. Mixed-TZ iPhone (with GPS +09:00) and Sony A7C II (without GPS, -08:00, within 60s UTC)
    p_iphone = media_dir / "IMG_E2001.jpg"
    ex_ip = Image.Exif()
    ex_ip[271] = "Apple"
    ex_ip[272] = "iPhone 15 Pro"
    ex_ip[36867] = "2026:12:08 15:00:00"
    ex_ip[36881] = "+09:00"  # 06:00:00Z
    # GPS IFD (0x8825) for Kyoto Kinkaku-ji (35.0394 N, 135.7292 E)
    from PIL.TiffImagePlugin import IFDRational

    ex_ip.get_ifd(0x8825).update(
        {
            1: "N",
            2: (IFDRational(35, 1), IFDRational(2, 1), IFDRational(2184, 100)),
            3: "E",
            4: (IFDRational(135, 1), IFDRational(43, 1), IFDRational(4512, 100)),
        }
    )
    Image.new("RGB", (480, 320), (40, 110, 170)).save(p_iphone, exif=ex_ip, quality=90)

    p_sony = media_dir / "_DSC5001.jpg"
    ex_so = Image.Exif()
    ex_so[271] = "SONY"
    ex_so[272] = "ILCE-7CM2"
    ex_so[36867] = "2026:12:07 22:01:00"
    ex_so[36881] = "-08:00"  # 06:01:00Z (1 min after p_iphone!)
    Image.new("RGB", (480, 320), (160, 120, 75)).save(p_sony, exif=ex_so, quality=90)

    p_earlier = media_dir / "_DSC5000.jpg"
    ex_ea = Image.Exif()
    ex_ea[271] = "SONY"
    ex_ea[272] = "ILCE-7CM2"
    ex_ea[36867] = "2026:12:07 19:30:00"
    ex_ea[36881] = "-08:00"  # 03:30:00Z
    Image.new("RGB", (480, 320), (110, 150, 90)).save(p_earlier, exif=ex_ea, quality=90)

    bb = PipelineBlackboard(media_dir=media_dir, project_dir=proj_dir, use_antigravity=False, skip_whisper=True)
    DITIngestAgent().run(bb)
    assert bb.dit_manifest is not None
    names = {e.filename for e in bb.dit_manifest.entries}
    assert "IMG_1566.jpg" not in names
    assert "IMG_1566.MOV" not in names
    assert "IMG_E1566.jpg" in names

    by_name = {e.filename: e for e in bb.dit_manifest.entries}
    # Sony shot taken 60s after iPhone should inherit Kyoto GPS
    assert by_name["_DSC5001.jpg"].gps_lat is not None
    assert abs(float(by_name["_DSC5001.jpg"].gps_lat) - float(by_name["IMG_E2001.jpg"].gps_lat)) < 1e-4

    # CullerAgent must sort photos strictly by UTC normalized_timestamp (-08:00 vs +09:00)
    CullerAgent().run(bb)
    assert bb.media_index is not None
    ph_order = [s.filename for s in bb.media_index.subclips if s.media_type == "photo"]
    assert ph_order.index("_DSC5000.jpg") < ph_order.index("IMG_E2001.jpg") < ph_order.index("_DSC5001.jpg")


def test_neural_vision_math_and_offline_fallback(tmp_path: Path, monkeypatch) -> None:
    # Deterministic pure NumPy quality + clutter + story relevance scoring
    pos_e = np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float32)
    neg_e = np.array([[0.0, 1.0, 0.0, 0.0]], dtype=np.float32)
    arch_e = np.array(
        [
            [0.95, 0.0, 0.05, 0.0],   # iconic_landmark
            [0.0, 0.95, 0.0, 0.05],   # utility_clutter
        ],
        dtype=np.float32,
    )
    arch_names = ["iconic_landmark", "utility_clutter"]
    prompt_e = np.array([[0.0, 0.0, 1.0, 0.0]], dtype=np.float32)

    img_hero = np.array([0.8, 0.0, 0.6, 0.0], dtype=np.float32)
    img_clutter = np.array([0.0, 0.98, 0.0, 0.2], dtype=np.float32)
    res = compute_quality_and_archetype_from_embeddings(
        img_embs=np.stack([img_hero, img_clutter], axis=0),
        pos_embs=pos_e,
        neg_embs=neg_e,
        arch_embs=arch_e,
        arch_names=arch_names,
        prompt_embs=prompt_e,
    )
    assert res[0]["neural_aesthetic_score"] > res[1]["neural_aesthetic_score"]
    assert res[0]["visual_archetype"] == "iconic_landmark"
    assert res[0]["story_relevance_score"] > 1.5
    assert res[1]["visual_archetype"] == "utility_clutter"
    assert res[1]["clutter_margin"] > 0.5

    # Offline safety check: vision mode off / missing local model returns {}
    monkeypatch.setenv("AI_EDITOR_VISION_MODE", "off")
    curator = NeuralVisionCurator()
    assert curator.analyze_image_batch([tmp_path / "missing.jpg"]) == {}


def test_anti_chaining_bursts_joint_mmr_boards_loupe_and_overrides(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("AI_EDITOR_VISION_MODE", "off")
    assert _is_dedicated_camera("SONY ILCE-7CM2", "_DSC5001.jpg") is True
    assert _is_dedicated_camera("Apple iPhone 15 Pro", "IMG_1234.HEIC") is False

    # Synthetic anti-chaining unit check: A~B and B~C, but A and C dissimilar -> C must NOT join [A, B]
    items = [
        CuratedPhotoItem(subclip_id="p1", filename="p1.jpg", source_path="/tmp/p1.jpg", perceptual_hash="0000000000000000"),
        CuratedPhotoItem(subclip_id="p2", filename="p2.jpg", source_path="/tmp/p2.jpg", perceptual_hash="000000000000000f"),
        CuratedPhotoItem(subclip_id="p3", filename="p3.jpg", source_path="/tmp/p3.jpg", perceptual_hash="00000000000ffff0"),
    ]
    # Note Hamming(p1, p2)=4 <= 10; Hamming(p2, p3)=16 (only matches if diff sig), wait let's construct exact Hamming 8+8=16:
    items[0].perceptual_hash = "00000000000000ff"  # 8 bits
    items[1].perceptual_hash = "000000000000ffff"  # +8 bits -> dist(0,1)=8 <=10
    items[2].perceptual_hash = "0000000000ffff00"  # dist(1,2)=8 <=10, dist(0,2)=16 > 10!
    sig_zero = np.zeros(128, dtype=np.float32)
    sig_zero[0] = 1.0
    sig_orth = np.zeros(128, dtype=np.float32)
    sig_orth[1] = 1.0
    perc_map = {
        "p1": {"lab_mean": (128.0, 128.0, 128.0), "visual_signature": sig_zero, "center_signature": sig_zero, "inner_signature": sig_zero},
        "p2": {"lab_mean": (128.0, 128.0, 128.0), "visual_signature": sig_zero, "center_signature": sig_zero, "inner_signature": sig_zero},
        "p3": {"lab_mean": (128.0, 128.0, 128.0), "visual_signature": sig_orth, "center_signature": sig_orth, "inner_signature": sig_orth},
    }
    clusters = _cluster_bursts_anti_chaining(
        items,
        perception_by_id=perc_map,
        neural_by_id={},
        ts_by_idx=[1000.0, 1005.0, 1010.0],
        cam_by_idx=["sony", "sony", "sony"],
    )
    assert clusters == [[0, 1], [2]], f"Anti-chaining failed: got {clusters}"

    # End-to-end PhotoCuratorAgent -> event boards -> loupe sheets -> burst swap override
    media_dir = tmp_path / "trip_media"
    proj_dir = tmp_path / "trip_proj"
    media_dir.mkdir(parents=True, exist_ok=True)
    proj_dir.mkdir(parents=True, exist_ok=True)

    # Create 2 burst photos + 1 Event-2 photo (1h later) + portrait photo with synthetic face
    burst_a = media_dir / "_DSC1001.jpg"
    burst_b = media_dir / "_DSC1002.jpg"
    ev2_p = media_dir / "IMG_3001.jpg"
    _save_patterned_jpg(burst_a, (35, 95, 160), size=(640, 420))
    _save_patterned_jpg(burst_b, (37, 97, 162), size=(640, 420))
    _save_patterned_jpg(ev2_p, (180, 110, 50), size=(420, 640))

    # Also build 22 micro video subclips in media_index to verify video pagination (>20 no longer clipped!)
    sample_vid = media_dir / "clip_01.mp4"
    subprocess.run(
        [
            "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
            "-f", "lavfi", "-i", "color=c=navy:s=320x180:r=15:d=2.0",
            "-c:v", "libx264", "-pix_fmt", "yuv420p", str(sample_vid),
        ],
        check=True,
    )

    subclips: list[CulledSubClip] = []
    for vi in range(1, 23):
        subclips.append(
            CulledSubClip(
                subclip_id=f"vid_broll_{vi:02d}",
                source_asset_id="v1",
                source_path=str(sample_vid),
                filename="clip_01.mp4",
                media_type="video",
                normalized_timestamp=f"2026-12-08T01:{vi:02d}:00Z",
                in_tc=0.0,
                out_tc=1.5,
                duration=1.5,
                roll_type="b_roll",
                shot_scale="wide" if vi == 1 else "medium",
            )
        )
    subclips.extend(
        [
            CulledSubClip(
                subclip_id="ph_001",
                source_asset_id="p1",
                source_path=str(burst_a),
                filename=burst_a.name,
                media_type="photo",
                normalized_timestamp="2026-12-08T01:05:00Z",
                orientation="landscape",
                duration=3.2,
                roll_type="still",
            ),
            CulledSubClip(
                subclip_id="ph_002",
                source_asset_id="p2",
                source_path=str(burst_b),
                filename=burst_b.name,
                media_type="photo",
                normalized_timestamp="2026-12-08T01:05:05Z",
                orientation="landscape",
                duration=3.2,
                roll_type="still",
            ),
            CulledSubClip(
                subclip_id="ph_003",
                source_asset_id="p3",
                source_path=str(ev2_p),
                filename=ev2_p.name,
                media_type="photo",
                normalized_timestamp="2026-12-08T03:30:00Z",  # > 25m -> distinct event_02!
                orientation="portrait",
                duration=3.2,
                roll_type="still",
                focal_point=(0.5, 0.35),
            ),
        ]
    )

    mi = MediaIndex(
        source_directory=str(media_dir),
        created_at="2026-12-08T00:00:00Z",
        total_raw_videos=22,
        total_raw_photos=3,
        kept_selects_count=len(subclips),
        discarded_count=0,
        subclips=subclips,
    )
    mi.to_json_file(proj_dir / "media_index.json")

    bb = PipelineBlackboard(media_dir=media_dir, project_dir=proj_dir, use_antigravity=False)
    bb.media_index = mi
    bb.creative_brief = CreativeBrief(
        project_title="Kyoto Walk",
        raw_user_prompt="Temple gardens and street portraits",
        narrative_style="family_keepsake_4act",
        photo_mode="parallax_gallery",
        target_duration_sec=90.0,
    )

    PhotoCuratorAgent().run(bb)
    assert bb.photo_curation is not None
    by_id = {it.subclip_id: it for it in bb.photo_curation.items}
    assert by_id["ph_001"].is_dedicated_camera is True
    assert by_id["ph_003"].event_cluster_id != by_id["ph_001"].event_cluster_id
    # Burst hero (either ph_001 or ph_002) should record the other in burst_alternatives
    burst_hero = by_id["ph_001"] if by_id["ph_001"].is_selected else by_id["ph_002"]
    assert len(burst_hero.burst_alternatives) == 1
    alt_sid = burst_hero.burst_alternatives[0]
    assert by_id[alt_sid].is_selected is False

    # Check paginated video filmstrips (>20 clips -> >=4 pages with 6/page)
    cs_manifest = render_curation_contact_sheets(proj_dir, max_items=0)
    assert len(cs_manifest["video_tiles"]) == 22
    assert len(cs_manifest["video_sheets"]) == 4

    # Check event boards & loupe inspection sheets
    ev_manifest = render_event_curation_boards(proj_dir)
    assert ev_manifest["events_count"] >= 2
    assert all(Path(b["board_path"]).is_file() for b in ev_manifest["boards"])

    loupe_manifest = render_loupe_inspection_sheets(proj_dir, include_burst_alternatives=True)
    assert len(loupe_manifest["loupe_sheets"]) >= 1
    assert any(t["subclip_id"] == alt_sid and t["role"].startswith("ALT") for t in loupe_manifest["photo_tiles"])

    # Apply Loupe swap override using #L tile_id + replaces
    EditTimeline(
        project_name="Kyoto Walk",
        settings=TimelineSettings(width=640, height=360, fps=24, hdr=False),
    ).to_yaml(proj_dir / "timeline.yaml")
    alt_tile_id = next(t["tile_id"] for t in loupe_manifest["photo_tiles"] if t["subclip_id"] == alt_sid)
    apply_vision_curation_overrides(
        proj_dir,
        overrides=[
            {
                "tile_id": alt_tile_id,
                "selected": True,
                "replaces": burst_hero.subclip_id,
                "story_role": "hero_emotion",
                "caption_title": "Crisp Expression Swap",
            }
        ],
    )
    updated_pc = json.loads((proj_dir / "photo_curation.json").read_text(encoding="utf-8"))
    upd_map = {it["subclip_id"]: it for it in updated_pc["items"]}
    assert upd_map[alt_sid]["is_selected"] is True
    assert upd_map[alt_sid]["story_role"] == "hero_emotion"
    assert upd_map[burst_hero.subclip_id]["is_selected"] is False
