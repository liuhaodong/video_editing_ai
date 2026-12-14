"""Stage 15: Aesthetic Photo Curator & Subject Annotator Sub-Agent (photo_curator)."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
import json
import math
from pathlib import Path
import subprocess
from typing import Any, Literal, Optional

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps

from ..analyzer.media_probe import _extract_exif_camera_info, _get_cjk_font
from ..analyzer.neural_vision import NeuralVisionCurator
from ..analyzer.semantic_intelligence import (
    analyze_human_and_aesthetic_perception,
    cie_lab_harmony_score,
    compute_zoom_tolerant_visual_similarity,
    hamming_distance_hex as _hamming_distance_hex,
)
from ..hardware import get_io_worker_count
from ..models.schema import (
    VALID_PHOTO_MODES,
    VALID_PHOTO_OVERLAY_FX,
    VALID_PHOTO_SURFACE_PALETTES,
    CulledSubClip,
    CuratedPhotoItem,
    EditTimeline,
    MediaIndex,
    PhotoAsset,
    PhotoCurationReport,
)
from .base import BaseEditingAgent, PipelineBlackboard, register_agent


def _compute_dhash_hex(img_arr_gray: np.ndarray) -> str:
    """Compute 64-bit horizontal gradient difference hash (dHash) from a grayscale array."""
    try:
        pil_g = Image.fromarray(img_arr_gray.astype(np.uint8)).resize((9, 8), Image.Resampling.BILINEAR)
        small = np.asarray(pil_g, dtype=np.float32)
        diff = small[:, 1:] > small[:, :-1]
        bits = diff.flatten()
        val = 0
        for b in bits:
            val = (val << 1) | int(bool(b))
        return f"{val:016x}"
    except Exception:
        return "0000000000000000"


def _hamming_distance_hex(h1: str, h2: str) -> int:
    try:
        return (int(h1, 16) ^ int(h2, 16)).bit_count()
    except Exception:
        return 64


def _evaluate_photo_taste_metrics(img_path: str | Path, filename: str) -> dict[str, Any]:
    """Compute 5-factor aesthetic & editorial taste metrics on a photo preview."""
    try:
        with Image.open(img_path) as im:
            rgb = im.convert("RGB")
            rgb.thumbnail((256, 256), Image.Resampling.BILINEAR)
            arr = np.asarray(rgb, dtype=np.float32)
    except Exception:
        return {
            "dhash": "0000000000000000",
            "saliency_score": 7.5,
            "composition_score": 7.5,
            "portrait_warmth_score": 7.0,
            "art_architecture_score": 7.5,
            "overall_taste_score": 7.5,
            "inferred_category": "landmark_architecture",
        }

    h, w, _ = arr.shape
    r, g, b = arr[:, :, 0], arr[:, :, 1], arr[:, :, 2]
    luma = 0.299 * r + 0.587 * g + 0.114 * b
    dhash = _compute_dhash_hex(luma)

    # Gradient energy map
    gy, gx = np.gradient(luma)
    energy = np.hypot(gx, gy)

    # 1. Subject Saliency: compare central/rule-of-thirds box [0.18..0.82] vs bottom ground strip [0.82..1.0]
    y0, y1 = int(h * 0.16), int(h * 0.80)
    x0, x1 = int(w * 0.16), int(w * 0.84)
    center_energy = float(np.mean(energy[y0:y1, x0:x1])) + 1e-5
    outer_energy = float(np.mean(energy)) + 1e-5
    bottom_strip_energy = float(np.mean(energy[int(h * 0.80) :, :])) + 1e-5

    focus_ratio = center_energy / outer_energy
    ground_penalty = max(0.0, (bottom_strip_energy / center_energy) - 1.08) * 1.8
    saliency_score = round(min(9.9, max(4.5, 7.4 + (focus_ratio - 0.95) * 3.8 - ground_penalty)), 2)

    # 2. Composition & Dynamic Range (well-balanced contrast without blown sky or flat gray wall)
    luma_std = float(np.std(luma))
    luma_mean = float(np.mean(luma))
    exposure_balance = 1.0 - min(1.0, abs(luma_mean - 122.0) / 110.0)
    composition_score = round(
        min(9.9, max(5.0, 6.8 + min(1.8, luma_std / 34.0) + exposure_balance * 1.1 - ground_penalty * 0.5)),
        2,
    )

    # 3. Portrait & Skin-Tone Warmth Detection (YCbCr skin cluster + warm palette)
    cb = 128.0 - 0.168736 * r - 0.331264 * g + 0.5 * b
    cr = 128.0 + 0.5 * r - 0.418688 * g - 0.081312 * b
    center_cb = cb[y0:y1, x0:x1]
    center_cr = cr[y0:y1, x0:x1]
    skin_mask = (center_cr >= 136.0) & (center_cr <= 172.0) & (center_cb >= 82.0) & (center_cb <= 124.0)
    skin_frac = float(np.mean(skin_mask))
    warm_diff = float(np.mean(r - b))
    portrait_warmth_score = round(
        min(9.9, max(5.5, 6.8 + min(2.2, skin_frac * 9.5) + min(0.9, max(0.0, warm_diff) / 28.0))),
        2,
    )

    # 4. Art, Gilded Frame, Marble Sculpture & Landmark Architecture Score
    sat = np.max(arr, axis=2) - np.min(arr, axis=2)
    color_richness = float(np.mean(sat[y0:y1, x0:x1]))
    # Gilded frame signature: warm golden border around the inner canvas
    border_warmth = float(np.mean((r - b)[int(h * 0.08) : int(h * 0.22), :]))
    art_arch_score = round(
        min(
            9.9,
            max(
                5.5,
                7.0
                + min(1.4, color_richness / 42.0)
                + min(0.9, max(0.0, border_warmth) / 30.0)
                + min(0.6, (focus_ratio - 0.9) * 2.0),
            ),
        ),
        2,
    )

    # Infer visual archetype when not in explicit masterpiece table
    sky_blue = float(np.mean((b - r)[: int(h * 0.35), :]))
    if skin_frac > 0.16 and h > w:
        inferred_cat = "family_portrait"
    elif border_warmth > 18.0 and color_richness > 26.0:
        inferred_cat = "masterpiece_painting"
    elif sky_blue > 14.0 or w > h * 1.2:
        inferred_cat = "landmark_architecture"
    else:
        inferred_cat = "sculpture"

    overall = round(
        min(
            9.95,
            0.34 * saliency_score
            + 0.28 * composition_score
            + 0.22 * art_arch_score
            + 0.16 * portrait_warmth_score,
        ),
        2,
    )

    return {
        "dhash": dhash,
        "saliency_score": saliency_score,
        "composition_score": composition_score,
        "portrait_warmth_score": portrait_warmth_score,
        "art_architecture_score": art_arch_score,
        "overall_taste_score": overall,
        "inferred_category": inferred_cat,
    }


def _build_camera_badge(
    filename: str,
    camera_make_model: Optional[str] = None,
    project_badge_tag: str = "",
) -> str:
    """Return an empty badge by default so captions remain clean and free of technical camera/EXIF metadata."""
    return ""


def _generate_semantic_annotation(
    filename: str,
    inferred_category: str,
    orientation: str,
    story_pct: int,
    project_label: str = "Featured Story",
) -> tuple[str, str, str]:
    """Return baseline mechanical (annotation_title, annotation_subtitle, curation_rationale) prior to AI Vision curation."""
    if inferred_category == "masterpiece_painting":
        return (
            "Fine Art & Cultural Detail",
            f"{project_label} · Curated Visual Study",
            "Selected for high color richness, central framing, and detailed visual texture.",
        )
    if inferred_category == "sculpture":
        return (
            "Sculptural & Architectural Study",
            f"{project_label} · Form & Light",
            "Selected for strong central subject saliency and balanced lighting.",
        )
    if inferred_category == "family_portrait":
        return (
            "Candid Keepsake Portrait",
            f"{project_label} · Personal Moment",
            "Selected for warm skin-tone balance and personal storytelling value.",
        )
    if inferred_category == "culinary_detail":
        return (
            "Local Culinary Detail",
            f"{project_label} · Flavor & Craft",
            "Selected as an intimate culinary close-up anchoring local atmosphere.",
        )
    if inferred_category == "twilight_atmosphere":
        return (
            "Evening Glow & Atmosphere",
            f"{project_label} · Twilight Study",
            "Selected for evocative evening contrast and ambient color balance.",
        )
    if story_pct < 25:
        return (
            "Opening Horizon & Establishing Vista",
            f"{project_label} · Opening Chapter",
            "Selected as a wide establishing composition in the opening chapter.",
        )
    if story_pct > 75:
        return (
            "Twilight Atmosphere & Closing Finale",
            f"{project_label} · Closing Chapter",
            "Selected for warm tonal balance in the closing chapter.",
        )
    return (
        "Architectural & Scenic Perspective",
        f"{project_label} · Selected Frame",
        "Selected for balanced structural symmetry and subject focus.",
    )


def _parse_ts_seconds(iso_str: str) -> Optional[float]:
    if not iso_str:
        return None
    try:
        dt = datetime.fromisoformat(iso_str.replace("Z", "+00:00"))
        if dt.year <= 1971:
            return None
        return float(dt.timestamp())
    except Exception:
        return None


def _register_heif_once() -> None:
    try:
        import pillow_heif

        pillow_heif.register_heif_opener()
    except Exception:
        pass


def render_portrait_face_audit_sheet(
    project_dir: str | Path,
    cols: int = 6,
    crop_size: int = 320,
) -> dict[str, Any]:
    """
    Generate zoomed `crop_size x crop_size` portrait face-crop audit sheet(s) across EVERY photo
    currently placed in `timeline.yaml` (fallback: selected items in `photo_curation.json`) so closed eyes,
    half-blinks, or decapitated crops are caught immediately via `read_file`.
    """
    _register_heif_once()
    proj = Path(project_dir).resolve()
    tl_path = proj / "timeline.yaml"
    pc_path = proj / "photo_curation.json"
    cs_dir = proj / "contact_sheets"
    cs_dir.mkdir(parents=True, exist_ok=True)

    photo_entries: list[dict[str, Any]] = []
    if tl_path.is_file():
        tl = EditTimeline.from_yaml(tl_path)
        for clip in tl.visual_track:
            if clip.type != "photo":
                continue
            photo_entries.append(
                {
                    "clip_id": clip.id,
                    "t_sec": float(clip.timeline_start),
                    "source_path": clip.source,
                    "mode": clip.ken_burns.mode if clip.ken_burns else "",
                }
            )
            if clip.ken_burns and clip.ken_burns.secondary_source:
                photo_entries.append(
                    {
                        "clip_id": f"{clip.id}_R",
                        "t_sec": float(clip.timeline_start),
                        "source_path": clip.ken_burns.secondary_source,
                        "mode": clip.ken_burns.mode,
                    }
                )
    elif pc_path.is_file():
        rep = PhotoCurationReport.from_json_file(pc_path)
        for idx, it in enumerate(rep.items):
            if it.is_selected:
                photo_entries.append(
                    {
                        "clip_id": it.subclip_id,
                        "t_sec": float(idx * 4.5),
                        "source_path": it.source_path,
                        "mode": it.recommended_photo_mode,
                    }
                )

    font_hdr = _get_cjk_font(14)
    font_sub = _get_cjk_font(12)
    crops_meta: list[dict[str, Any]] = []

    def _analyze_one(entry: dict[str, Any]) -> tuple[Image.Image, dict[str, Any]]:
        src = Path(entry["source_path"])
        mm = int(entry["t_sec"] // 60)
        ss = int(entry["t_sec"] % 60)
        ts_lbl = f"{mm}:{ss:02d}"
        if not src.is_file():
            blank = Image.new("RGB", (crop_size, crop_size), (28, 32, 42))
            return blank, {**entry, "ts_lbl": ts_lbl, "eye_open_score": 1.0, "has_face": False, "flag": "missing"}
        perc = analyze_human_and_aesthetic_perception(src, src.name)
        faces = list(perc.get("face_boxes") or [])
        eye_score = float(perc.get("eye_open_score", 1.0))
        with Image.open(src) as im:
            rgb = ImageOps.exif_transpose(im).convert("RGB")
            rw, rh = rgb.size
            if faces:
                # Zoom onto the face most at risk (primary or union if <=2 close faces; else largest face)
                fx0, fy0, fx1, fy1 = faces[0]
                fw = max(0.05, fx1 - fx0)
                fh = max(0.05, fy1 - fy0)
                pad_x = fw * 0.48
                pad_y = fh * 0.48
                cx0 = max(0, int(round((fx0 - pad_x) * rw)))
                cy0 = max(0, int(round((fy0 - pad_y * 0.9) * rh)))
                cx1 = min(rw, int(round((fx1 + pad_x) * rw)))
                cy1 = min(rh, int(round((fy1 + pad_y * 1.1) * rh)))
                side = max(64, max(cx1 - cx0, cy1 - cy0))
                mid_x = (cx0 + cx1) // 2
                mid_y = (cy0 + cy1) // 2
                sx0 = max(0, min(rw - side, mid_x - side // 2))
                sy0 = max(0, min(rh - side, mid_y - side // 2))
                sx1 = min(rw, sx0 + side)
                sy1 = min(rh, sy0 + side)
                patch = rgb.crop((sx0, sy0, sx1, sy1)).resize((crop_size, crop_size), Image.Resampling.LANCZOS)
                has_face = True
            else:
                # Center-upper square crop for frames without detected faces
                side = min(rw, rh)
                sx0 = (rw - side) // 2
                sy0 = 0 if rh > rw else (rh - side) // 2
                patch = rgb.crop((sx0, sy0, sx0 + side, sy0 + side)).resize((crop_size, crop_size), Image.Resampling.LANCZOS)
                has_face = False
        flag = "LOW_EYE" if (has_face and eye_score < 0.56) else ("FACE" if has_face else "NO_FACE")
        return patch, {
            **entry,
            "filename": src.name,
            "ts_lbl": ts_lbl,
            "eye_open_score": round(eye_score, 3),
            "has_face": has_face,
            "face_count": len(faces),
            "flag": flag,
        }

    with ThreadPoolExecutor(max_workers=min(6, max(1, len(photo_entries)))) as pool:
        audited = list(pool.map(_analyze_one, photo_entries))

    # Order face photos first (lowest eye score at top), then non-face frames
    audited.sort(key=lambda pair: (0 if pair[1]["has_face"] else 1, pair[1]["eye_open_score"], pair[1]["t_sec"]))

    cell_w = crop_size + 16
    cell_h = crop_size + 58
    pad = 12
    total_n = len(audited)
    rows = max(1, (total_n + cols - 1) // cols)
    canvas_w = cols * cell_w + (cols + 1) * pad
    canvas_h = rows * cell_h + (rows + 1) * pad + 48
    canvas = Image.new("RGB", (canvas_w, canvas_h), (12, 16, 24))
    draw = ImageDraw.Draw(canvas)
    draw.text(
        (pad, 14),
        f"PORTRAIT FACE-CROP AUDIT ({total_n} Plates — Sorted Worst Eye-Open First | Red <0.56, Green >=0.56, Slate=NoFace)",
        fill=(248, 220, 128),
        font=font_hdr,
    )

    for idx, (patch, meta) in enumerate(audited):
        r = idx // cols
        c = idx % cols
        x0 = pad + c * (cell_w + pad)
        y0 = 48 + pad + r * (cell_h + pad)
        if meta["flag"] == "LOW_EYE":
            bcol = (239, 68, 68)
        elif meta["has_face"]:
            bcol = (16, 185, 129)
        else:
            bcol = (100, 116, 139)
        draw.rectangle([x0, y0, x0 + cell_w, y0 + cell_h], fill=(22, 28, 40), outline=bcol, width=2)
        eye_txt = f"eye={meta['eye_open_score']:.2f}" if meta["has_face"] else "no-face"
        draw.text((x0 + 8, y0 + 5), f"{meta['clip_id']} @{meta['ts_lbl']} • {eye_txt}", fill=bcol, font=font_hdr)
        canvas.paste(patch, (x0 + 8, y0 + 28))
        draw.text((x0 + 8, y0 + cell_h - 24), f"{meta.get('filename', '')[:26]} ({meta.get('mode', '')[:12]})", fill=(215, 222, 234), font=font_sub)
        crops_meta.append(meta)

    out_path = cs_dir / "portrait_faces_sheet.jpg"
    canvas.save(out_path, quality=90)
    return {
        "sheet_path": str(out_path),
        "total_audited": total_n,
        "low_eye_count": sum(1 for m in crops_meta if m["flag"] == "LOW_EYE"),
        "faces_detected": sum(1 for m in crops_meta if m["has_face"]),
        "items": crops_meta,
    }


_DEDICATED_CAMERA_BRANDS = (
    "sony",
    "ilce",
    "leica",
    "fujifilm",
    "canon",
    "eos",
    "nikon",
    "hasselblad",
    "panasonic",
    "lumix",
    "olympus",
    "om system",
    "ricoh",
)

_BURST_DUP_PREFIXES = (
    "burst_duplicate",
    "closed_eyes_in_burst",
    "motion_blur_inferior",
    "near_duplicate",
)


def _is_dedicated_camera(camera_make_model: Optional[str], filename: str) -> bool:
    cam_low = (camera_make_model or "").lower()
    name_low = Path(filename or "").name.lower()
    if any(b in cam_low for b in _DEDICATED_CAMERA_BRANDS):
        return True
    return name_low.startswith(("_dsc", "dsc_", "dscf", "l100"))


def _haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    r_earth = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp * 0.5) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl * 0.5) ** 2
    return 2.0 * r_earth * math.asin(min(1.0, math.sqrt(a)))


def _segment_media_event_clusters(subclips: list[CulledSubClip]) -> dict[str, str]:
    """Group all chronologically sorted photos & active videos into event clusters (dt > 25m or GPS > 0.45km)."""
    relevant = [sc for sc in subclips if sc.media_type == "photo" or not sc.is_discarded]
    if not relevant:
        return {}
    ordered = sorted(
        relevant,
        key=lambda s: (s.normalized_timestamp or "9999-12-31T23:59:59Z", s.filename, s.subclip_id),
    )
    event_map: dict[str, str] = {}
    ev_num = 1
    prev_sc: Optional[CulledSubClip] = None
    prev_ts: Optional[float] = None
    for sc in ordered:
        cur_ts = _parse_ts_seconds(sc.normalized_timestamp)
        if prev_sc is not None:
            time_break = bool(cur_ts is not None and prev_ts is not None and abs(cur_ts - prev_ts) > 1500.0)
            gps_break = bool(
                sc.gps_lat is not None
                and sc.gps_lon is not None
                and prev_sc.gps_lat is not None
                and prev_sc.gps_lon is not None
                and _haversine_km(float(prev_sc.gps_lat), float(prev_sc.gps_lon), float(sc.gps_lat), float(sc.gps_lon)) > 0.45
            )
            if time_break or gps_break:
                ev_num += 1
        event_map[sc.subclip_id] = f"event_{ev_num:02d}"
        prev_sc = sc
        prev_ts = cur_ts
    return event_map


def _cluster_bursts_anti_chaining(
    curated_items: list[CuratedPhotoItem],
    perception_by_id: dict[str, dict[str, Any]],
    neural_by_id: dict[str, dict[str, Any]],
    ts_by_idx: list[Optional[float]],
    cam_by_idx: list[str],
) -> list[list[int]]:
    """
    Anti-chaining complete-linkage burst clustering.
    A candidate joins an existing burst cluster ONLY if it passes time & visual similarity
    against representative members without transitive chaining across unrelated scenes.
    """
    n_items = len(curated_items)
    if n_items == 0:
        return []

    def _pair_is_burst(a: int, b: int) -> bool:
        t_a, t_b = ts_by_idx[a], ts_by_idx[b]
        if t_a is not None and t_b is not None:
            max_gap = 180.0 if (cam_by_idx[a] and cam_by_idx[a] == cam_by_idx[b]) else 90.0
            if abs(t_a - t_b) > max_gap:
                return False
        elif abs(a - b) > 4:
            return False

        it_a, it_b = curated_items[a], curated_items[b]
        p_a, p_b = perception_by_id[it_a.subclip_id], perception_by_id[it_b.subclip_id]
        lab_h = cie_lab_harmony_score(p_a["lab_mean"], p_b["lab_mean"])
        h_dist = _hamming_distance_hex(it_a.perceptual_hash, it_b.perceptual_hash)
        if h_dist <= 3 and lab_h >= 0.72:
            return True
        if h_dist <= 10 and lab_h >= 0.50:
            return True

        n_a = neural_by_id.get(it_a.subclip_id)
        n_b = neural_by_id.get(it_b.subclip_id)
        if n_a is not None and n_b is not None:
            emb_a = n_a.get("embedding")
            emb_b = n_b.get("embedding")
            if emb_a is not None and emb_b is not None and float(np.dot(emb_a, emb_b)) >= 0.91 and lab_h >= 0.55:
                return True

        z_sim = compute_zoom_tolerant_visual_similarity(
            p_a["visual_signature"],
            p_a["center_signature"],
            p_a["inner_signature"],
            p_b["visual_signature"],
            p_b["center_signature"],
            p_b["inner_signature"],
        )
        return z_sim >= 0.945 and lab_h >= 0.55

    clusters: list[list[int]] = []
    for idx in range(n_items):
        matched_cluster: Optional[list[int]] = None
        t_cur = ts_by_idx[idx]
        # Walk recent clusters backwards for O(1) amortized temporal locality
        for c_pos in range(len(clusters) - 1, -1, -1):
            members = clusters[c_pos]
            t_last = ts_by_idx[members[-1]]
            if t_cur is not None and t_last is not None and (t_cur - t_last) > 360.0:
                continue
            check_members = (
                members
                if len(members) <= 6
                else [members[0], members[len(members) // 2], members[-2], members[-1]]
            )
            if all(_pair_is_burst(m, idx) for m in check_members):
                matched_cluster = members
                break
        if matched_cluster is not None:
            matched_cluster.append(idx)
        else:
            clusters.append([idx])
    return clusters


@register_agent
class PhotoCuratorAgent(BaseEditingAgent):
    """Stage 15: Aesthetic Photo Curator & Subject Annotator (photo_curator)."""

    role_id = "photo_curator"
    display_name = "1c. Aesthetic Photo Curator & Annotator"
    stage_order = 15
    description = (
        "Evaluates photos with human portrait perception (open-eye blink rejection, smile boost, subject-vs-bokeh sharpness), "
        "non-adjacent zoom-tolerant graph burst clustering, Submodular MMR diversity optimization, and CIE-Lab chromatic diptych pairing."
    )
    enabled_by_default = True
    requires_artifacts = ["creative_brief.json", "media_index.json"]
    produces_artifacts = ["photo_curation.json"]
    skill_reference_file = "09_photo_curator_agent.md"

    def run(self, blackboard: PipelineBlackboard) -> dict[str, Any]:
        media_index = blackboard.media_index
        catalog = blackboard.catalog
        brief = blackboard.creative_brief
        if media_index is None:
            raise RuntimeError("PhotoCuratorAgent requires blackboard.media_index from CullerAgent.")

        project_label = (
            (brief.project_title if brief and brief.project_title else blackboard.media_dir.name)
            .replace("_", " ")
            .strip()
        )
        project_badge_tag = project_label.upper()[:22] if project_label else "4K HDR ARCHIVE"

        # Map filename -> preview_path and EXIF camera_make_model for fast image analysis
        preview_by_name: dict[str, str] = {}
        camera_by_name: dict[str, Optional[str]] = {}
        if catalog is not None:
            for p in catalog.photos:
                preview_by_name[p.filename] = p.preview_path or p.path
                camera_by_name[p.filename] = getattr(p, "camera_make_model", None)
        if blackboard.dit_manifest is not None:
            for de in blackboard.dit_manifest.entries:
                if de.camera_make_model and not camera_by_name.get(de.filename):
                    camera_by_name[de.filename] = de.camera_make_model

        photo_subclips = [s for s in media_index.subclips if s.media_type == "photo"]
        active_video_subclips = [s for s in media_index.subclips if s.media_type == "video" and not s.is_discarded]
        total_photos = len(photo_subclips)

        # Joint chronological GPS/time event clustering across videos + photos
        event_map = _segment_media_event_clusters(media_index.subclips)
        vid_events_with_wide = {
            event_map.get(vs.subclip_id, "event_01")
            for vs in active_video_subclips
            if vs.shot_scale == "wide" and vs.orientation == "landscape"
        }

        # Scale number of curated photos dynamically from brief.target_duration_sec
        video_dur_sum = sum(s.duration for s in active_video_subclips)
        target_dur = brief.target_duration_sec if brief else 110.0
        if video_dur_sum >= 25.0:
            rem_photo_sec = min(max(18.0, target_dur - video_dur_sum), max(24.0, target_dur * 0.35))
        else:
            rem_photo_sec = max(24.0, target_dur - video_dur_sum)
        dynamic_select_count = max(14, min(60, int(round(rem_photo_sec / 3.1))))
        target_select_count = min(total_photos, dynamic_select_count if total_photos >= 15 else total_photos)
        min_taste_floor = 7.8
        for msg in blackboard.get_messages_for(self.role_id):
            if msg.message_type == "director_directive":
                if "min_taste_score" in msg.payload:
                    min_taste_floor = float(msg.payload["min_taste_score"])

        blackboard.emit_activity(
            self.role_id,
            f"Evaluating {total_photos} photos across {len(set(event_map.values())) or 1} events (perception + neural vision + anti-chaining burst MMR)",
            detail=f"Target duration {target_dur:.0f}s (video spine {video_dur_sum:.1f}s) -> curating top {target_select_count} gallery plates (floor >= {min_taste_floor})",
        )

        curated_items: list[CuratedPhotoItem] = []
        subclip_by_id: dict[str, CulledSubClip] = {s.subclip_id: s for s in photo_subclips}
        perception_by_id: dict[str, dict[str, Any]] = {}
        neural_by_id: dict[str, dict[str, Any]] = {}
        ts_by_idx: list[Optional[float]] = []
        cam_by_idx: list[str] = []

        # Step 1a: Parallel perceptual human/portrait & multi-scale visual signature pass
        eval_inputs = [
            (preview_by_name.get(sc.filename, sc.source_path), sc.filename)
            for sc in photo_subclips
        ]
        if len(eval_inputs) > 2:
            workers = max(1, min(get_io_worker_count(8), len(eval_inputs)))
            with ThreadPoolExecutor(max_workers=workers) as pool:
                perc_results = list(
                    pool.map(lambda pair: analyze_human_and_aesthetic_perception(pair[0], pair[1]), eval_inputs)
                )
        else:
            perc_results = [analyze_human_and_aesthetic_perception(p, fn) for p, fn in eval_inputs]

        # Step 1b: Batched local CLIP/SigLIP neural vision scoring (strictly offline-safe by default)
        vid_keyframe_by_asset: dict[str, str] = {}
        if catalog is not None:
            for va in catalog.videos:
                kfs = [sc.keyframe_path for sc in va.scenes if sc.keyframe_path and Path(sc.keyframe_path).is_file()]
                if kfs:
                    vid_keyframe_by_asset[va.id] = kfs[len(kfs) // 2]

        all_vision_paths: list[str] = [p for p, _ in eval_inputs]
        for vs in active_video_subclips:
            kf = vid_keyframe_by_asset.get(vs.source_asset_id)
            if kf:
                all_vision_paths.append(kf)

        story_prompts: list[str] = []
        if brief is not None:
            if brief.raw_user_prompt and brief.raw_user_prompt.strip():
                story_prompts.append(brief.raw_user_prompt.strip())
            story_prompts.extend([t.strip() for t in brief.must_include_topics if t and t.strip()])
        if blackboard.user_prompt and blackboard.user_prompt.strip():
            story_prompts.append(blackboard.user_prompt.strip())
        story_prompts = list(dict.fromkeys(story_prompts))

        neural_by_path = NeuralVisionCurator.instance().analyze_image_batch(
            image_paths=all_vision_paths,
            cache_dir=blackboard.project_dir / "cache",
            story_prompts=story_prompts,
        )

        # Gather video reference signatures per event cluster for cross-modal video<->photo overlap scoring
        video_refs_by_event: dict[str, list[tuple[Optional[float], Optional[np.ndarray], Optional[np.ndarray]]]] = {}
        for vs in active_video_subclips:
            kf = vid_keyframe_by_asset.get(vs.source_asset_id)
            if not kf:
                continue
            v_ev = event_map.get(vs.subclip_id, "event_01")
            v_ts = _parse_ts_seconds(vs.normalized_timestamp)
            v_neural = neural_by_path.get(str(Path(kf).resolve())) if neural_by_path else None
            v_emb = v_neural.get("embedding") if v_neural else None
            v_sig = analyze_human_and_aesthetic_perception(kf, vs.filename)["visual_signature"]
            video_refs_by_event.setdefault(v_ev, []).append((v_ts, v_emb, v_sig))

        for idx, sc in enumerate(photo_subclips):
            img_path = eval_inputs[idx][0]
            metrics = perc_results[idx]
            perception_by_id[sc.subclip_id] = metrics
            p_ts = _parse_ts_seconds(sc.normalized_timestamp)
            ts_by_idx.append(p_ts)
            cur_hash = str(metrics["dhash"])

            n_metrics: Optional[dict[str, Any]] = None
            if neural_by_path and img_path:
                try:
                    n_metrics = neural_by_path.get(str(Path(img_path).resolve()))
                except Exception:
                    n_metrics = None
            if n_metrics is not None:
                neural_by_id[sc.subclip_id] = n_metrics

            story_pct = int(round((idx / max(1, total_photos - 1)) * 100))
            inferred_cat = str(metrics["inferred_category"])
            if n_metrics is not None and not metrics.get("face_boxes"):
                if float(n_metrics.get("archetype_confidence", 0.0)) >= 0.012:
                    inferred_cat = str(n_metrics.get("mapped_category") or inferred_cat)

            cam_model = camera_by_name.get(sc.filename)
            if not cam_model and Path(sc.source_path).exists():
                try:
                    with Image.open(sc.source_path) as raw_im:
                        cam_model, _ = _extract_exif_camera_info(raw_im, Path(sc.source_path))
                except Exception:
                    cam_model = None
            cam_norm = (cam_model or "unknown").strip().lower()
            cam_by_idx.append(cam_norm)
            is_ded_cam = _is_dedicated_camera(cam_model, sc.filename)
            badge = _build_camera_badge(sc.filename, cam_model, project_badge_tag)

            title, subtitle, rationale = _generate_semantic_annotation(
                sc.filename,
                inferred_cat,
                sc.orientation,
                story_pct,
                project_label,
            )

            percep_taste = float(metrics["overall_taste_score"])
            neural_taste = float(n_metrics["neural_aesthetic_score"]) if n_metrics is not None else None
            story_rel = float(n_metrics["story_relevance_score"]) if n_metrics is not None else 0.0
            eye_val = float(metrics["eye_open_score"])
            has_faces = bool(metrics.get("face_boxes"))
            # Strictly demote closed-eye / blinking portraits so sharp open-eyed burst siblings always win
            blink_pen = min(3.2, (0.60 - eye_val) * 5.5) if (has_faces and eye_val < 0.56) else 0.0
            blur_pen = 1.1 if metrics.get("blur_type") == "motion_or_defocus_blur" else 0.0
            if neural_taste is not None:
                base_taste = round(0.55 * neural_taste + 0.45 * percep_taste - blink_pen - blur_pen, 2)
            else:
                # Note: percep_taste already applies blur_adjust inside semantic_intelligence.py
                base_taste = round(percep_taste - blink_pen, 2)

            is_fav = bool(getattr(sc, "is_favorite", False))
            cam_bonus = 0.25 if is_ded_cam else 0.0
            boosted_taste = round(float(np.clip(base_taste + cam_bonus + (1.25 if is_fav else 0.0), 1.0, 9.99)), 2)

            ev_id = event_map.get(sc.subclip_id, "event_01")
            vid_ov = 0.0
            ev_vid_refs = video_refs_by_event.get(ev_id, [])
            if ev_vid_refs:
                p_emb = n_metrics.get("embedding") if n_metrics is not None else None
                p_sig = metrics["visual_signature"]
                for v_ts, v_emb, v_sig in ev_vid_refs:
                    if p_ts is not None and v_ts is not None and abs(p_ts - v_ts) > 900.0:
                        continue
                    if p_emb is not None and v_emb is not None:
                        sim_v = float(np.dot(p_emb, v_emb))
                    elif v_sig is not None:
                        sim_v = float(np.dot(p_sig, v_sig))
                    else:
                        sim_v = 0.0
                    if sim_v > vid_ov:
                        vid_ov = sim_v

            curated_items.append(
                CuratedPhotoItem(
                    subclip_id=sc.subclip_id,
                    filename=sc.filename,
                    source_path=sc.source_path,
                    orientation=sc.orientation,
                    perceptual_hash=cur_hash,
                    cluster_id=idx + 1,
                    saliency_score=float(metrics["saliency_score"]),
                    composition_score=float(metrics["composition_score"]),
                    portrait_warmth_score=float(metrics["portrait_warmth_score"]),
                    art_architecture_score=float(metrics["art_architecture_score"]),
                    overall_taste_score=boosted_taste,
                    is_favorite=is_fav,
                    is_selected=False,
                    subject_category=inferred_cat,
                    annotation_title=title,
                    annotation_subtitle=subtitle,
                    camera_badge=badge,
                    recommended_photo_mode="parallax_gallery",
                    eye_open_score=float(metrics["eye_open_score"]),
                    smile_score=float(metrics["smile_score"]),
                    blur_type=metrics["blur_type"],
                    event_cluster_id=ev_id,
                    neural_aesthetic_score=neural_taste,
                    story_relevance_score=story_rel,
                    video_overlap_similarity=round(max(0.0, min(1.0, vid_ov)), 4),
                    is_dedicated_camera=is_ded_cam,
                    curation_rationale=rationale,
                )
            )

        # Step 1c: Anti-Chaining Complete-Linkage Burst & Zoom-Variant Clustering
        burst_clusters = _cluster_bursts_anti_chaining(
            curated_items=curated_items,
            perception_by_id=perception_by_id,
            neural_by_id=neural_by_id,
            ts_by_idx=ts_by_idx,
            cam_by_idx=cam_by_idx,
        )
        for cid, member_indices in enumerate(burst_clusters, start=1):
            for idx_m in member_indices:
                curated_items[idx_m].cluster_id = cid
        cluster_id = len(burst_clusters)

        # Step 2: Deduplicate burst clusters (pick human-aware Hero Frame + preserve runner-up alternatives)
        members_by_cluster: dict[int, list[CuratedPhotoItem]] = {}
        for item in curated_items:
            members_by_cluster.setdefault(item.cluster_id, []).append(item)

        deduped_pool: list[CuratedPhotoItem] = []
        for cid, member_indices in members_by_cluster.items():
            members_sorted = sorted(
                members_by_cluster[cid],
                key=lambda it: (
                    1 if (it.is_favorite and it.eye_open_score >= 0.48) else 0,
                    1 if it.eye_open_score >= 0.56 else 0,
                    it.overall_taste_score
                    + it.story_relevance_score * 0.45
                    + subclip_by_id[it.subclip_id].brief_match_boost * 0.45,
                    it.eye_open_score,
                    it.smile_score,
                    it.is_dedicated_camera,
                ),
                reverse=True,
            )
            hero = members_sorted[0]
            hero.burst_alternatives = [dup.subclip_id for dup in members_sorted[1:4]]
            deduped_pool.append(hero)
            for dup in members_sorted[1:]:
                if dup.eye_open_score < 0.56 and hero.eye_open_score >= 0.56:
                    dup.rejection_reason = f"closed_eyes_in_burst_inferior_to_{hero.filename}"
                elif dup.blur_type == "motion_or_defocus_blur" and hero.blur_type != "motion_or_defocus_blur":
                    dup.rejection_reason = f"motion_blur_inferior_to_{hero.filename}"
                elif _hamming_distance_hex(dup.perceptual_hash, hero.perceptual_hash) > 10:
                    dup.rejection_reason = f"near_duplicate_zoom_variant_of_{hero.filename}"
                else:
                    dup.rejection_reason = f"burst_duplicate_of_{hero.filename}"

        # Step 3: Event-Clustered Joint Video+Photo Submodular MMR Portfolio Selection
        chosen_ids: set[str] = set()
        index_pos_by_id = {it.subclip_id: i for i, it in enumerate(curated_items)}

        eligible_pool = [
            it for it in deduped_pool if it.is_favorite or it.overall_taste_score >= min_taste_floor
        ]
        if len(eligible_pool) < target_select_count:
            eligible_pool = list(deduped_pool)

        selected_vecs: list[tuple[Optional[np.ndarray], np.ndarray]] = []
        cat_counts: dict[str, int] = {}
        scale_counts: dict[str, int] = {}
        ev_counts: dict[str, int] = {}
        portrait_by_ev: dict[str, int] = {}
        landscape_total = 0

        def _photo_vec(cand: CuratedPhotoItem) -> tuple[Optional[np.ndarray], np.ndarray]:
            nm = neural_by_id.get(cand.subclip_id)
            emb = nm.get("embedding") if nm is not None else None
            vis = perception_by_id[cand.subclip_id]["visual_signature"]
            return emb, vis

        def _mmr_gain(cand: CuratedPhotoItem, prefer_establishing: bool = False) -> float:
            sc_cand = subclip_by_id[cand.subclip_id]
            ev_c = cand.event_cluster_id or "event_01"
            cand_emb, cand_vis = _photo_vec(cand)
            q_norm = min(1.15, (cand.overall_taste_score + sc_cand.brief_match_boost * 0.45) / 10.0)
            rel_norm = min(1.0, cand.story_relevance_score / 2.5)

            if selected_vecs:
                max_sim = 0.0
                for s_emb, s_vis in selected_vecs:
                    if cand_emb is not None and s_emb is not None:
                        sim_val = float(np.dot(cand_emb, s_emb))
                    else:
                        sim_val = float(np.dot(cand_vis, s_vis))
                    if sim_val > max_sim:
                        max_sim = sim_val
            else:
                max_sim = 0.0

            video_pen = max(0.0, (cand.video_overlap_similarity - 0.80) / 0.20)
            cat_nov = 1.0 / (1.0 + cat_counts.get(cand.subject_category, 0))
            ev_nov = 1.0 / (1.0 + ev_counts.get(ev_c, 0))
            scale_nov = 1.0 / (1.0 + scale_counts.get(sc_cand.shot_scale, 0))

            orient_bonus = 0.0
            n_sel = len(chosen_ids)
            p_in_ev = portrait_by_ev.get(ev_c, 0)
            if cand.orientation == "portrait":
                if p_in_ev % 2 == 1:
                    orient_bonus = 0.09  # Complete vertical diptych pair within the same event
            elif cand.orientation == "landscape":
                if prefer_establishing:
                    orient_bonus = 0.14
                elif n_sel == 0 or (landscape_total / float(max(1, n_sel))) < 0.45:
                    orient_bonus = 0.07

            return (
                0.44 * q_norm
                + 0.14 * rel_norm
                - 0.28 * max(0.0, max_sim)
                - 0.16 * video_pen
                + 0.08 * cat_nov
                + 0.08 * ev_nov
                + 0.06 * scale_nov
                + orient_bonus
                + (0.35 if cand.is_favorite else 0.0)
            )

        def _record_mmr_pick(pick: CuratedPhotoItem, gain: float) -> None:
            nonlocal landscape_total
            chosen_ids.add(pick.subclip_id)
            pick.mmr_diversity_score = round(float(gain), 4)
            selected_vecs.append(_photo_vec(pick))
            cat_counts[pick.subject_category] = cat_counts.get(pick.subject_category, 0) + 1
            sc_b = subclip_by_id[pick.subclip_id]
            scale_counts[sc_b.shot_scale] = scale_counts.get(sc_b.shot_scale, 0) + 1
            ev_k = pick.event_cluster_id or "event_01"
            ev_counts[ev_k] = ev_counts.get(ev_k, 0) + 1
            if pick.orientation == "portrait":
                portrait_by_ev[ev_k] = portrait_by_ev.get(ev_k, 0) + 1
            elif pick.orientation == "landscape":
                landscape_total += 1

        # Pass 1: Lock Favorites up to budget
        fav_cands = sorted(
            [it for it in eligible_pool if it.is_favorite],
            key=lambda it: (-it.overall_taste_score, index_pos_by_id.get(it.subclip_id, 0)),
        )
        for fav_it in fav_cands[:target_select_count]:
            _record_mmr_pick(fav_it, _mmr_gain(fav_it))

        # Pass 2: Guarantee at least 1 strong photo per event cluster (preferring landscape establishing shots when event lacks wide video)
        by_event: dict[str, list[CuratedPhotoItem]] = {}
        for cand in eligible_pool:
            by_event.setdefault(cand.event_cluster_id or "event_01", []).append(cand)
        for ev_k in sorted(by_event):
            if len(chosen_ids) >= target_select_count:
                break
            if ev_counts.get(ev_k, 0) > 0:
                continue
            avail = [c for c in by_event[ev_k] if c.subclip_id not in chosen_ids]
            if not avail:
                continue
            needs_establishing = ev_k not in vid_events_with_wide
            best_ev = max(avail, key=lambda c: _mmr_gain(c, prefer_establishing=needs_establishing))
            _record_mmr_pick(best_ev, _mmr_gain(best_ev, prefer_establishing=needs_establishing))

        # Pass 3: Global Event-Aware Submodular MMR fill
        while len(chosen_ids) < target_select_count and len(chosen_ids) < len(eligible_pool):
            best_cand: Optional[CuratedPhotoItem] = None
            best_gain = -1e9
            for cand in eligible_pool:
                if cand.subclip_id in chosen_ids:
                    continue
                gain = _mmr_gain(cand)
                if gain > best_gain:
                    best_gain = gain
                    best_cand = cand
            if best_cand is None:
                break
            _record_mmr_pick(best_cand, best_gain)

        # Assign film-grammar story roles across each event cluster
        sel_by_ev: dict[str, list[CuratedPhotoItem]] = {}
        for it in curated_items:
            if it.subclip_id in chosen_ids:
                sel_by_ev.setdefault(it.event_cluster_id or "event_01", []).append(it)
        for ev_k, ev_sel in sel_by_ev.items():
            for pos_e, it in enumerate(ev_sel):
                if pos_e == 0 and (it.orientation == "landscape" or it.subject_category == "landmark_architecture"):
                    it.story_role = "establishing"
                elif it.subject_category == "family_portrait" or it.smile_score >= 0.45:
                    it.story_role = "hero_emotion"
                elif pos_e == len(ev_sel) - 1 and (it.subject_category == "twilight_atmosphere" or len(ev_sel) >= 3):
                    it.story_role = "closer"
                elif it.subject_category in ("culinary_detail", "masterpiece_painting", "sculpture"):
                    it.story_role = "detail"
                else:
                    it.story_role = "narrative_beat"

        # Step 4: CIE-Lab Chromatic & Thematic Diptych Pairing for complementary vertical ('portrait') selects
        selected_items = [it for it in curated_items if it.subclip_id in chosen_ids]
        portrait_selects = [it for it in selected_items if it.orientation == "portrait"]
        absorbed_partner_ids: set[str] = set()
        if len(portrait_selects) >= 2:
            best_pair: Optional[tuple[CuratedPhotoItem, CuratedPhotoItem]] = None
            best_pair_score = -1.0
            best_lab_h = 0.0
            for i_p in range(len(portrait_selects)):
                for j_p in range(i_p + 1, len(portrait_selects)):
                    cand_a, cand_b = portrait_selects[i_p], portrait_selects[j_p]
                    perc_a = perception_by_id[cand_a.subclip_id]
                    perc_b = perception_by_id[cand_b.subclip_id]
                    lab_h = cie_lab_harmony_score(perc_a["lab_mean"], perc_b["lab_mean"])
                    vis_sim = float(np.dot(perc_a["visual_signature"], perc_b["visual_signature"]))
                    cat_match = 1.0 if cand_a.subject_category == cand_b.subject_category else 0.45
                    pos_a = index_pos_by_id.get(cand_a.subclip_id, 0)
                    pos_b = index_pos_by_id.get(cand_b.subclip_id, 0)
                    prox = max(0.0, 1.0 - abs(pos_a - pos_b) / max(1, total_photos))
                    q_avg = (cand_a.overall_taste_score + cand_b.overall_taste_score) / 20.0
                    clone_pen = 0.35 if vis_sim > 0.90 else 0.0
                    p_score = 0.52 * lab_h + 0.22 * cat_match + 0.14 * q_avg + 0.12 * prox - clone_pen
                    if p_score > best_pair_score:
                        best_pair_score = p_score
                        best_lab_h = lab_h
                        best_pair = (cand_a, cand_b)

            if best_pair is not None and best_lab_h >= 0.45:
                p1, p2 = best_pair
                p1.recommended_photo_mode = "diptych_frame"
                p1.story_role = "diptych_pair"
                p1.overlay_fx = "golden_light_leak"
                p1.paired_with_subclip_id = p2.subclip_id
                t1_short = p1.annotation_title.split("-")[0].strip()
                t2_short = p2.annotation_title.split("-")[0].strip()
                if t1_short != t2_short:
                    p1.annotation_title = f"Curated Diptych: {t1_short} & {t2_short}"
                    s1_short = p1.annotation_subtitle.split("·")[0].strip()
                    s2_short = p2.annotation_subtitle.split("·")[0].strip()
                    p1.annotation_subtitle = f"{s1_short} · {s2_short}"
                absorbed_partner_ids.add(p2.subclip_id)

        # Assign objective perceptual & geometric photo modes, palettes, and atmospheric finishers
        # before passing all plates to the multimodal AI curator for full artistic overrides.
        active_selects = [it for it in selected_items if it.subclip_id not in absorbed_partner_ids]
        default_fx_map: dict[str, str] = {
            "anamorphic_lens_breathe": "none",
            "cinema_shutter_whip": "none",
            "golden_projector_burn": "none",
            "widescreen_diptych_story": "none",
            "noir_chiaroscuro_sweep": "none",
            "cinema_iris_vignette_pull": "none",
            "quad_cinema_contact_reel": "none",
            "telephoto_rack_dolly": "none",
            "swiss_monograph_grid": "none",
            "editorial_bookspread": "none",
            "museum_easel_studio": "none",
            "analog_projector_slide": "none",
            "linen_portfolio_box": "none",
            "film_contact_loupe_3d": "none",
            "sunlit_glass_vitrine": "none",
            "darkroom_tray_ripples": "none",
            "snapshot_freeze_hud": "none",
            "coverflow_stage_3d": "none",
            "carousel_ring_3d": "none",
            "helix_spiral_3d": "none",
            "depth_cloud_flythrough_3d": "none",
            "photo_wall_swoop_3d": "none",
            "hexagon_mosaic_gallery": "none",
            "concentric_iris_mask": "none",
            "diagonal_slice_parallax": "none",
            "gallery_wall_triptych": "none",
            "archival_lightbox_strip": "nostalgic_film_grain",
            "optical_tilt_shift": "none",
            "darkroom_developer_reveal": "nostalgic_film_grain",
            "cinema_gate_reveal": "none",
            "prism_glass_refraction": "none",
            "venetian_sunbeam_pan": "none",
            "vintage_postcard_deck": "none",
            "viewfinder_shutter_snap": "none",
            "accordion_leporello_fold": "fine_art_rag_texture",
            "film_strip_sprocket_glide": "nostalgic_film_grain",
            "museum_acrylic_float": "none",
            "kinetic_triptych_reveal": "none",
            "passepartout_shadowbox": "none",
            "kinfolk_linen_folio": "fine_art_rag_texture",
            "panoramic_frieze_scroll": "none",
            "atelier_layered_duo": "golden_light_leak",
            "leica_frame_finder": "nostalgic_film_grain",
            "archival_color_bloom": "nostalgic_film_grain",
            "parallax_gallery": "museum_spotlight",
            "editorial_magazine": "fine_art_rag_texture",
            "curator_loupe": "velvet_vignette_rembrandt",
            "polaroid_scrapbook": "none",
            "triptych_cinematic": "fine_art_rag_texture",
            "cinema_anamorphic": "anamorphic_streak",
            "contact_sheet_zoom": "nostalgic_film_grain",
            "split_diopter_focus": "anamorphic_streak",
            "glassmorphic_pedestal": "prism_chromatic_edge",
            "medium_format_slide": "golden_light_leak",
            "floating_tilt_plate": "velvet_vignette_rembrandt",
            "criterion_atelier_split": "fine_art_rag_texture",
            "gallery_frame": "museum_spotlight",
            "full_bleed": "golden_light_leak",
        }
        from ..models.schema import (
            DEFAULT_IMMERSIVE_PHOTO_MODES,
            DISABLED_PHOTO_MODE_FALLBACKS,
            DISABLED_PHOTO_MODES,
            RETIRED_PHOTO_MODE_UPGRADES,
            RETIRED_PHOTO_MODES,
        )

        disabled_set = set(DISABLED_PHOTO_MODES)
        retired_set = set(RETIRED_PHOTO_MODES)
        allow_links_matte = bool(brief and getattr(brief, "title_theme", None) == "links_minimal")
        raw_enabled = brief.enabled_photo_modes if brief and brief.enabled_photo_modes else []
        client_modes: list[str] = []
        for m in raw_enabled:
            if m == "diptych_frame":
                continue
            m_clean = DISABLED_PHOTO_MODE_FALLBACKS.get(m, m)
            if m_clean in retired_set and not (allow_links_matte and m_clean == "links_white_matte"):
                m_clean = RETIRED_PHOTO_MODE_UPGRADES.get(m_clean, m_clean)
            if m_clean not in disabled_set and m_clean not in client_modes:
                client_modes.append(m_clean)

        if not client_modes:
            client_modes = list(DEFAULT_IMMERSIVE_PHOTO_MODES)
        client_overlays = set(brief.enabled_overlay_fx if brief and brief.enabled_overlay_fx else default_fx_map.values())
        allow_overlays = not ("none" in client_overlays and len(client_overlays) == 1)
        non_none_overlays = [fx for fx in client_overlays if fx != "none"]

        def _pick_surface_palette_perceptual(sel_it: CuratedPhotoItem) -> str:
            if brief and getattr(brief, "title_theme", None) == "links_minimal":
                return "gallery_white"
            perc = perception_by_id.get(sel_it.subclip_id) or {}
            lab_mean = perc.get("lab_mean") or (128.0, 128.0, 128.0)
            l_val = float(lab_mean[0])
            b_val = float(lab_mean[2])
            if l_val < 95.0:
                return "obsidian_slate"
            if b_val >= 134.0 or sel_it.portrait_warmth_score >= 8.5:
                return "warm_linen"
            return "gallery_white"

        def _pick_overlay_for_mode(m_code: str, idx_hint: int, l_val: float, b_val: float) -> str:
            if not allow_overlays:
                return "none"
            pref_fx = default_fx_map.get(m_code, "none")
            # Respect tonal contrast: avoid warm highlight halation on high-key bright scenes or extra vignettes on dark glass
            if l_val >= 145.0 and b_val >= 135.0 and "architectural_window_dapple" in client_overlays and m_code in (
                "passepartout_shadowbox",
                "kinfolk_linen_folio",
                "parallax_gallery",
            ):
                return "architectural_window_dapple"
            if pref_fx in client_overlays or pref_fx == "none":
                return pref_fx
            if non_none_overlays:
                return non_none_overlays[idx_hint % len(non_none_overlays)]
            return "none"

        prev_assigned_mode = ""
        mode_usage: dict[str, int] = {}
        for idx_sel, sel_it in enumerate(active_selects):
            sel_sc = subclip_by_id[sel_it.subclip_id]
            sel_perc = perception_by_id.get(sel_it.subclip_id) or {}
            lab_mean = sel_perc.get("lab_mean") or (128.0, 128.0, 128.0)
            l_val = float(lab_mean[0])
            b_val = float(lab_mean[2])
            sel_it.surface_palette = _pick_surface_palette_perceptual(sel_it)  # type: ignore[assignment]

            if sel_it.recommended_photo_mode == "diptych_frame":
                if not allow_overlays:
                    sel_it.overlay_fx = "none"
                prev_assigned_mode = "diptych_frame"
                mode_usage["diptych_frame"] = mode_usage.get("diptych_frame", 0) + 1
                continue

            # Objective structural/geometric affinity only (zero hardcoded subject keyword traps)
            is_scenic_wide = (
                sel_sc.orientation == "landscape"
                and sel_sc.shot_scale != "closeup"
                and (sel_it.subject_category in ("landscape_vista", "architecture", "nature_wildlife", "scenic_detail", "establishing", "landscape", "vista") or sel_it.portrait_warmth_score < 8.5)
            )
            if sel_sc.orientation == "portrait":
                # Portrait stills must use multi-panel diptych/triptych or full-height portrait-safe modes,
                # NEVER solo wide landscape cover-crop modes that slice heads/subjects off-frame.
                has_partner = bool(sel_it.paired_with_subclip_id or len(active_selects) >= 2)
                structural_prefs = [
                    *(["widescreen_diptych_story"] if has_partner else []),
                    "diptych_frame",
                    "editorial_bookspread",
                    "triptych_cinematic",
                    "atelier_layered_duo",
                    "kinfolk_linen_folio",
                    "museum_acrylic_float",
                    "floating_tilt_plate",
                    "medium_format_slide",
                    "polaroid_scrapbook",
                    "parallax_gallery",
                ]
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
                    "venetian_sunbeam_pan",
                    "prism_glass_refraction",
                }
                if not has_partner:
                    portrait_unsafe.add("widescreen_diptych_story")
            elif len(active_selects) >= 3 and idx_sel % 3 == 0:
                structural_prefs = [
                    "widescreen_diptych_story",
                    "anamorphic_lens_breathe",
                    "cinema_gate_reveal",
                    "telephoto_rack_dolly",
                    "optical_tilt_shift",
                    "golden_projector_burn",
                    "full_bleed",
                    "venetian_sunbeam_pan",
                    "prism_glass_refraction",
                    "quad_cinema_contact_reel",
                    "kinetic_triptych_reveal",
                    "film_strip_sprocket_glide",
                    "coverflow_stage_3d",
                    "carousel_ring_3d",
                    "helix_spiral_3d",
                    "depth_cloud_flythrough_3d",
                    "photo_wall_swoop_3d",
                    *(["hexagon_mosaic_gallery"] if is_scenic_wide else []),
                    "gallery_wall_triptych",
                    "archival_lightbox_strip",
                    "accordion_leporello_fold",
                    "panoramic_frieze_scroll",
                    "atelier_layered_duo",
                    "criterion_atelier_split",
                    "contact_sheet_zoom",
                    "triptych_cinematic",
                    "passepartout_shadowbox",
                    "kinfolk_linen_folio",
                ]
            else:
                structural_prefs = [
                    "anamorphic_lens_breathe",
                    "cinema_gate_reveal",
                    "telephoto_rack_dolly",
                    "golden_projector_burn",
                    "optical_tilt_shift",
                    "cinema_iris_vignette_pull",
                    "noir_chiaroscuro_sweep",
                    "cinema_shutter_whip",
                    "venetian_sunbeam_pan",
                    "prism_glass_refraction",
                    "widescreen_diptych_story",
                    "full_bleed",
                    "split_diopter_focus",
                    "quad_cinema_contact_reel",
                    "swiss_monograph_grid",
                    "analog_projector_slide",
                    "film_contact_loupe_3d",
                    "snapshot_freeze_hud",
                    "concentric_iris_mask",
                    "diagonal_slice_parallax",
                    "coverflow_stage_3d",
                    "carousel_ring_3d",
                    "depth_cloud_flythrough_3d",
                    "photo_wall_swoop_3d",
                    "darkroom_developer_reveal",
                    "prism_glass_refraction",
                    "venetian_sunbeam_pan",
                    "passepartout_shadowbox",
                    "leica_frame_finder",
                    "kinfolk_linen_folio",
                    "atelier_layered_duo",
                    "panoramic_frieze_scroll",
                    "museum_acrylic_float",
                    "glassmorphic_pedestal",
                    "curator_loupe",
                    "parallax_gallery",
                ]

            # Filter by client-enabled modes and balance choreographic variety across chapters
            if sel_sc.orientation == "portrait":
                valid_prefs = [m for m in structural_prefs if (m in client_modes or m in ("diptych_frame", "parallax_gallery"))]
                if not valid_prefs:
                    valid_prefs = ["diptych_frame", "parallax_gallery"]
                safe_pool = [m for m in valid_prefs if m not in portrait_unsafe]
                if safe_pool:
                    valid_prefs = safe_pool
                candidates = [m for m in valid_prefs if m != prev_assigned_mode] or valid_prefs
            else:
                valid_prefs = [m for m in structural_prefs if m in client_modes]
                if not valid_prefs:
                    valid_prefs = list(client_modes)

                candidates = [m for m in valid_prefs if m != prev_assigned_mode]
                if not candidates:
                    alt_modes = [m for m in client_modes if m != prev_assigned_mode]
                    candidates = alt_modes if alt_modes else valid_prefs

            rank_map = {m: r for r, m in enumerate(valid_prefs)}
            chosen_mode = min(candidates, key=lambda m: (mode_usage.get(m, 0), rank_map.get(m, 999)))
            mode_usage[chosen_mode] = mode_usage.get(chosen_mode, 0) + 1

            chosen_fx = _pick_overlay_for_mode(chosen_mode, idx_sel, l_val, b_val)
            sel_it.recommended_photo_mode = chosen_mode  # type: ignore[assignment]
            sel_it.overlay_fx = chosen_fx  # type: ignore[assignment]
            prev_assigned_mode = chosen_mode

        multi_card_gallery_modes = {
            "quad_cinema_contact_reel",
            "coverflow_stage_3d",
            "carousel_ring_3d",
            "helix_spiral_3d",
            "depth_cloud_flythrough_3d",
            "photo_wall_swoop_3d",
            "hexagon_mosaic_gallery",
        }
        multi_panel_modes = {
            "widescreen_diptych_story",
            "editorial_bookspread",
            "gallery_wall_triptych",
            "archival_lightbox_strip",
            "vintage_postcard_deck",
            "accordion_leporello_fold",
            "film_strip_sprocket_glide",
            "kinetic_triptych_reveal",
            "triptych_cinematic",
            "contact_sheet_zoom",
            "criterion_atelier_split",
            "polaroid_scrapbook",
            "panoramic_frieze_scroll",
            "atelier_layered_duo",
            *multi_card_gallery_modes,
        }

        def _find_companion_sources(anchor_item: Any, primary_src: str, max_companions: int = 2) -> list[str]:
            """Pick chromatically & thematically harmonious companion photo paths without cloning identical burst frames."""
            anchor_perc = perception_by_id.get(anchor_item.subclip_id)
            anchor_sc = subclip_by_id.get(anchor_item.subclip_id)

            def _comp_score(cand: CuratedPhotoItem) -> float:
                cand_perc = perception_by_id.get(cand.subclip_id)
                cand_sc = subclip_by_id.get(cand.subclip_id)
                if anchor_perc is None or cand_perc is None:
                    return cand.overall_taste_score / 10.0
                lab_h = cie_lab_harmony_score(anchor_perc["lab_mean"], cand_perc["lab_mean"])
                vis_sim = float(np.dot(anchor_perc["visual_signature"], cand_perc["visual_signature"]))
                cat_b = 0.22 if cand.subject_category == anchor_item.subject_category else 0.08
                scale_comp = (
                    0.18
                    if (anchor_sc and cand_sc and anchor_sc.shot_scale != cand_sc.shot_scale)
                    else 0.06
                )
                dup_pen = 0.45 if vis_sim > 0.92 else 0.0
                return 0.48 * lab_h + cat_b + scale_comp + 0.12 * (cand.overall_taste_score / 10.0) - dup_pen

            pool = sorted(curated_items, key=_comp_score, reverse=True)
            found: list[str] = []
            for cand in pool:
                cand_sc = subclip_by_id.get(cand.subclip_id)
                if cand_sc is None:
                    continue
                if cand_sc.source_path == primary_src or cand_sc.source_path in found:
                    continue
                found.append(cand_sc.source_path)
                if len(found) >= max_companions:
                    break
            return found

        # Step 5: Sync curated selections, scores, modes, semantic transitions, and bilingual annotations back to media_index.subclips
        for item in curated_items:
            sc = subclip_by_id[item.subclip_id]
            sc.aesthetic_score = item.overall_taste_score
            sc.emotion_score = round(min(10.0, max(item.overall_taste_score, item.portrait_warmth_score)), 2)
            sc.annotation_title = item.annotation_title
            sc.annotation_subtitle = item.annotation_subtitle
            sc.camera_badge = item.camera_badge
            sc.subject_category = item.subject_category
            sc.recommended_photo_mode = item.recommended_photo_mode
            sc.overlay_fx = item.overlay_fx
            sc.surface_palette = item.surface_palette
            sc.recommended_transition = (
                "dissolve"
                if item.recommended_photo_mode
                in (
                    "curator_loupe",
                    "cinema_anamorphic",
                    "triptych_cinematic",
                    "diptych_frame",
                    "contact_sheet_zoom",
                    "split_diopter_focus",
                    "criterion_atelier_split",
                    "floating_tilt_plate",
                    "passepartout_shadowbox",
                    "kinfolk_linen_folio",
                    "panoramic_frieze_scroll",
                    "atelier_layered_duo",
                    "leica_frame_finder",
                    "swiss_monograph_grid",
                    "editorial_bookspread",
                    "gallery_wall_triptych",
                    "archival_lightbox_strip",
                    "optical_tilt_shift",
                    "darkroom_developer_reveal",
                    "cinema_gate_reveal",
                    "prism_glass_refraction",
                    "venetian_sunbeam_pan",
                    "vintage_postcard_deck",
                    "viewfinder_shutter_snap",
                    "accordion_leporello_fold",
                    "film_strip_sprocket_glide",
                    "museum_acrylic_float",
                    "kinetic_triptych_reveal",
                    "museum_easel_studio",
                    "analog_projector_slide",
                    "linen_portfolio_box",
                    "film_contact_loupe_3d",
                    "sunlit_glass_vitrine",
                    "darkroom_tray_ripples",
                    "snapshot_freeze_hud",
                    "coverflow_stage_3d",
                    "carousel_ring_3d",
                    "helix_spiral_3d",
                    "depth_cloud_flythrough_3d",
                    "photo_wall_swoop_3d",
                    "hexagon_mosaic_gallery",
                    "concentric_iris_mask",
                    "diagonal_slice_parallax",
                    "anamorphic_lens_breathe",
                    "cinema_shutter_whip",
                    "golden_projector_burn",
                    "widescreen_diptych_story",
                    "noir_chiaroscuro_sweep",
                    "cinema_iris_vignette_pull",
                    "quad_cinema_contact_reel",
                    "telephoto_rack_dolly",
                )
                else "crossfade"
            )
            sc.ai_rationale = (
                f"Semantic Mode='{item.recommended_photo_mode}' + Surface='{item.surface_palette}' + Finisher='{item.overlay_fx}' — {item.curation_rationale}"
            )
            sc.summary = f"{item.annotation_title} ({item.annotation_subtitle}) — {item.curation_rationale}"

            if item.subclip_id in chosen_ids and item.subclip_id not in absorbed_partner_ids:
                item.is_selected = True
                item.rejection_reason = None
                sc.is_discarded = False
                sc.discard_reason = None
                if item.paired_with_subclip_id and item.paired_with_subclip_id in subclip_by_id:
                    partner_sc = subclip_by_id[item.paired_with_subclip_id]
                    sc.secondary_source_path = partner_sc.source_path
                if item.tertiary_subclip_id and item.tertiary_subclip_id in subclip_by_id:
                    tert_sc = subclip_by_id[item.tertiary_subclip_id]
                    sc.tertiary_source_path = tert_sc.source_path
                is_multi_card = item.recommended_photo_mode in multi_card_gallery_modes
                if item.recommended_photo_mode in multi_panel_modes and (
                    not sc.secondary_source_path
                    or not sc.tertiary_source_path
                    or (is_multi_card and len(sc.companion_source_paths) < 6)
                ):
                    companions = _find_companion_sources(
                        item, sc.source_path, max_companions=8 if is_multi_card else 2
                    )
                    if not sc.secondary_source_path and len(companions) >= 1:
                        sc.secondary_source_path = companions[0]
                    if not sc.tertiary_source_path and len(companions) >= 2:
                        sc.tertiary_source_path = companions[1]
                    if is_multi_card and companions:
                        extra = [
                            p
                            for p in companions
                            if p not in (sc.source_path, sc.secondary_source_path, sc.tertiary_source_path)
                        ]
                        sc.companion_source_paths = extra[:8]
            elif item.subclip_id in absorbed_partner_ids:
                item.is_selected = True
                item.rejection_reason = None
                sc.is_discarded = True
                sc.discard_reason = "paired_as_secondary_panel_in_diptych_frame"
            else:
                item.is_selected = False
                if not item.rejection_reason:
                    item.rejection_reason = "lower_aesthetic_taste_or_saliency_in_chapter"
                sc.is_discarded = True
                sc.discard_reason = item.rejection_reason

        media_index.kept_selects_count = sum(1 for s in media_index.subclips if not s.is_discarded)
        media_index.discarded_count = sum(1 for s in media_index.subclips if s.is_discarded)
        media_index.to_json_file(blackboard.project_dir / "media_index.json")

        avg_taste = (
            round(sum(it.overall_taste_score for it in selected_items) / len(selected_items), 2)
            if selected_items
            else 9.0
        )

        report = PhotoCurationReport(
            project_title=brief.project_title if brief else "Family_Travel_Story",
            total_evaluated=len(curated_items),
            burst_clusters_found=cluster_id,
            selected_count=len(selected_items),
            rejected_count=len(curated_items) - len(selected_items),
            average_taste_score_selected=avg_taste,
            curatorial_statement=(
                f"Curated {len(selected_items)} high-taste photographs (avg taste score {avg_taste}/10) across "
                f"{cluster_id} perceptual burst clusters, prioritizing iconic masterpieces, architectural symmetry, "
                "and candid family portraits while rejecting low-saliency floor/bench shots."
            ),
            items=curated_items,
        )

        out_path = blackboard.project_dir / "photo_curation.json"
        report.to_json_file(out_path)
        blackboard.photo_curation = report

        # Mechanically generate visual contact sheets so Antigravity / AI Agent can inspect & override
        cs_info = render_curation_contact_sheets(blackboard.project_dir)

        # Invoke Multimodal AI Creative Intelligence (or load cached ai_decisions/photo_curator.json)
        ai_photo_resp = self.ask_ai_creative_json(
            blackboard=blackboard,
            prompt=(
                f"CreativeBrief: {brief.model_dump_json() if brief else blackboard.user_prompt}\n"
                f"Enabled Photo Modes: {client_modes}\n"
                f"Enabled Finishers: {sorted(client_overlays)}\n"
                f"Surface Palettes: {list(VALID_PHOTO_SURFACE_PALETTES)}\n"
                f"Curated Photo Selects ({len(selected_items)}): "
                f"{json.dumps([{'subclip_id': it.subclip_id, 'filename': it.filename, 'title': it.annotation_title, 'subtitle': it.annotation_subtitle, 'mode': it.recommended_photo_mode, 'surface_palette': it.surface_palette, 'fx': it.overlay_fx} for it in selected_items], ensure_ascii=False)}\n"
                "Inspect the numbered photo contact sheets. Choose the best recommended_photo_mode, surface_palette "
                "(warm_linen, gallery_white, obsidian_slate, or auto), overlay_fx, titles/subtitles, and diptych/duo/frieze pairings "
                "based on each scene's composition and chapter mood. Return JSON compatible with apply_vision_curation_overrides."
            ),
            image_paths=cs_info.get("photo_sheets", []),
            decision_key="photo_curator",
            timeout_sec=40.0,
        )
        if isinstance(ai_photo_resp, dict) and (
            ai_photo_resp.get("items")
            or ai_photo_resp.get("overrides")
            or ai_photo_resp.get("select_ids")
            or ai_photo_resp.get("annotations")
        ):
            try:
                apply_vision_curation_overrides(
                    blackboard.project_dir,
                    ai_photo_resp,
                    curatorial_statement=ai_photo_resp.get("curatorial_statement"),
                )
                blackboard.photo_curation = PhotoCurationReport.from_json_file(out_path)
                blackboard.media_index = MediaIndex.from_json_file(blackboard.project_dir / "media_index.json")
                report = blackboard.photo_curation
                selected_items = [it for it in report.items if it.is_selected]
                avg_taste = report.average_taste_score_selected
                cs_info = render_curation_contact_sheets(blackboard.project_dir)
            except Exception:
                pass

        sample_titles = ", ".join(it.annotation_title.split("—")[0].strip() for it in selected_items[:4])
        blackboard.emit_activity(
            self.role_id,
            f"Curated {len(selected_items)} high-taste photos (avg {avg_taste}/10 across {cluster_id} burst clusters) + rendered {len(cs_info.get('photo_sheets', []))} contact sheets",
            detail=f"Featured plates: {sample_titles}...",
        )

        blackboard.send_message(
            sender_role=self.role_id,
            recipient_role="story_producer",
            message_type="handoff",
            subject=f"Curated {len(selected_items)} high-taste photos (avg {avg_taste}/10) with bilingual annotations",
            payload={
                "selected_photos": len(selected_items),
                "average_taste_score": avg_taste,
                "annotated_count": len(selected_items),
                "contact_sheets": cs_info.get("photo_sheets", []),
            },
        )

        return {
            "photo_curation_path": str(out_path),
            "selected_photos": len(selected_items),
            "average_taste_score": avg_taste,
            "contact_sheets": cs_info.get("photo_sheets", []),
        }


def _is_burst_duplicate_reason(reason: Optional[str]) -> bool:
    if not reason:
        return False
    low = reason.lower()
    if low == "near_duplicate_burst_frame":
        return True
    return any(low.startswith(pfx) for pfx in _BURST_DUP_PREFIXES)


def _extract_video_filmstrip_frames(
    vsc: CulledSubClip,
    tmp_dir: Path,
    tag_prefix: str,
    count: int = 3,
    thumb_size: tuple[int, int] = (200, 130),
) -> list[Image.Image]:
    """Extract evenly spaced RGB frames from `[vsc.in_tc, vsc.out_tc]` for timeline contact sheets."""
    dur = max(0.3, float(vsc.out_tc) - float(vsc.in_tc))
    fracs = [0.5] if count <= 1 else [0.15 + (0.70 * k / (count - 1)) for k in range(count)]
    times = [round(max(0.0, float(vsc.in_tc) + dur * f), 2) for f in fracs]

    def _grab_one(k_t: tuple[int, float]) -> Optional[Image.Image]:
        k, tc = k_t
        tmp_jpg = tmp_dir / f"_tmp_{tag_prefix}_{vsc.subclip_id}_{k}.jpg"
        try:
            subprocess.run(
                [
                    "ffmpeg",
                    "-y",
                    "-ss",
                    str(tc),
                    "-i",
                    vsc.source_path,
                    "-frames:v",
                    "1",
                    "-q:v",
                    "3",
                    str(tmp_jpg),
                ],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=8,
                check=False,
            )
            if tmp_jpg.is_file():
                with Image.open(tmp_jpg) as vim:
                    rgb = ImageOps.exif_transpose(vim).convert("RGB")
                    rgb.thumbnail(thumb_size, Image.Resampling.BILINEAR)
                    return rgb.copy()
        except Exception:
            return None
        finally:
            try:
                tmp_jpg.unlink(missing_ok=True)
            except Exception:
                pass
        return None

    frames: list[Image.Image] = []
    if len(times) > 1 and Path(vsc.source_path).is_file():
        with ThreadPoolExecutor(max_workers=min(3, len(times))) as pool:
            for im in pool.map(_grab_one, enumerate(times)):
                if im is not None:
                    frames.append(im)
    elif times and Path(vsc.source_path).is_file():
        im = _grab_one((0, times[0]))
        if im is not None:
            frames.append(im)
    return frames


def _render_photo_tile_image(
    source_path: str | Path,
    box_w: int,
    box_h: int,
    resample: Any = Image.Resampling.BILINEAR,
) -> Optional[Image.Image]:
    try:
        with Image.open(source_path) as im:
            rgb = ImageOps.exif_transpose(im).convert("RGB")
            rgb.thumbnail((box_w, box_h), resample)
            return rgb.copy()
    except Exception:
        return None


def _register_heif_once() -> None:
    try:
        import pillow_heif

        pillow_heif.register_heif_opener()
    except Exception:
        pass


def render_portrait_face_audit_sheet(
    project_dir: str | Path,
    cols: int = 6,
    crop_size: int = 320,
) -> dict[str, Any]:
    """
    Generate zoomed `crop_size x crop_size` portrait face-crop audit sheet(s) across EVERY photo
    currently placed in `timeline.yaml` (fallback: selected items in `photo_curation.json`) so closed eyes,
    half-blinks, or decapitated crops are caught immediately via `read_file`.
    """
    _register_heif_once()
    proj = Path(project_dir).resolve()
    tl_path = proj / "timeline.yaml"
    pc_path = proj / "photo_curation.json"
    cs_dir = proj / "contact_sheets"
    cs_dir.mkdir(parents=True, exist_ok=True)

    photo_entries: list[dict[str, Any]] = []
    if tl_path.is_file():
        tl = EditTimeline.from_yaml(tl_path)
        for clip in tl.visual_track:
            if clip.type != "photo":
                continue
            photo_entries.append(
                {
                    "clip_id": clip.id,
                    "t_sec": float(clip.timeline_start),
                    "source_path": clip.source,
                    "mode": clip.ken_burns.mode if clip.ken_burns else "",
                }
            )
            if clip.ken_burns and clip.ken_burns.secondary_source:
                photo_entries.append(
                    {
                        "clip_id": f"{clip.id}_R",
                        "t_sec": float(clip.timeline_start),
                        "source_path": clip.ken_burns.secondary_source,
                        "mode": clip.ken_burns.mode,
                    }
                )
    elif pc_path.is_file():
        rep = PhotoCurationReport.from_json_file(pc_path)
        for idx, it in enumerate(rep.items):
            if it.is_selected:
                photo_entries.append(
                    {
                        "clip_id": it.subclip_id,
                        "t_sec": float(idx * 4.5),
                        "source_path": it.source_path,
                        "mode": it.recommended_photo_mode,
                    }
                )

    font_hdr = _get_cjk_font(14)
    font_sub = _get_cjk_font(12)
    crops_meta: list[dict[str, Any]] = []

    def _analyze_one(entry: dict[str, Any]) -> tuple[Image.Image, dict[str, Any]]:
        src = Path(entry["source_path"])
        mm = int(entry["t_sec"] // 60)
        ss = int(entry["t_sec"] % 60)
        ts_lbl = f"{mm}:{ss:02d}"
        if not src.is_file():
            blank = Image.new("RGB", (crop_size, crop_size), (28, 32, 42))
            return blank, {**entry, "ts_lbl": ts_lbl, "eye_open_score": 1.0, "has_face": False, "flag": "missing"}
        perc = analyze_human_and_aesthetic_perception(src, src.name)
        faces = list(perc.get("face_boxes") or [])
        eye_score = float(perc.get("eye_open_score", 1.0))
        with Image.open(src) as im:
            rgb = ImageOps.exif_transpose(im).convert("RGB")
            rw, rh = rgb.size
            if faces:
                # Zoom onto the face most at risk (primary or union if <=2 close faces; else largest face)
                fx0, fy0, fx1, fy1 = faces[0]
                fw = max(0.05, fx1 - fx0)
                fh = max(0.05, fy1 - fy0)
                pad_x = fw * 0.48
                pad_y = fh * 0.48
                cx0 = max(0, int(round((fx0 - pad_x) * rw)))
                cy0 = max(0, int(round((fy0 - pad_y * 0.9) * rh)))
                cx1 = min(rw, int(round((fx1 + pad_x) * rw)))
                cy1 = min(rh, int(round((fy1 + pad_y * 1.1) * rh)))
                side = max(64, max(cx1 - cx0, cy1 - cy0))
                mid_x = (cx0 + cx1) // 2
                mid_y = (cy0 + cy1) // 2
                sx0 = max(0, min(rw - side, mid_x - side // 2))
                sy0 = max(0, min(rh - side, mid_y - side // 2))
                sx1 = min(rw, sx0 + side)
                sy1 = min(rh, sy0 + side)
                patch = rgb.crop((sx0, sy0, sx1, sy1)).resize((crop_size, crop_size), Image.Resampling.LANCZOS)
                has_face = True
            else:
                # Center-upper square crop for frames without detected faces
                side = min(rw, rh)
                sx0 = (rw - side) // 2
                sy0 = 0 if rh > rw else (rh - side) // 2
                patch = rgb.crop((sx0, sy0, sx0 + side, sy0 + side)).resize((crop_size, crop_size), Image.Resampling.LANCZOS)
                has_face = False
        flag = "LOW_EYE" if (has_face and eye_score < 0.56) else ("FACE" if has_face else "NO_FACE")
        return patch, {
            **entry,
            "filename": src.name,
            "ts_lbl": ts_lbl,
            "eye_open_score": round(eye_score, 3),
            "has_face": has_face,
            "face_count": len(faces),
            "flag": flag,
        }

    with ThreadPoolExecutor(max_workers=min(6, max(1, len(photo_entries)))) as pool:
        audited = list(pool.map(_analyze_one, photo_entries))

    # Order face photos first (lowest eye score at top), then non-face frames
    audited.sort(key=lambda pair: (0 if pair[1]["has_face"] else 1, pair[1]["eye_open_score"], pair[1]["t_sec"]))

    cell_w = crop_size + 16
    cell_h = crop_size + 58
    pad = 12
    total_n = len(audited)
    rows = max(1, (total_n + cols - 1) // cols)
    canvas_w = cols * cell_w + (cols + 1) * pad
    canvas_h = rows * cell_h + (rows + 1) * pad + 48
    canvas = Image.new("RGB", (canvas_w, canvas_h), (12, 16, 24))
    draw = ImageDraw.Draw(canvas)
    draw.text(
        (pad, 14),
        f"PORTRAIT FACE-CROP AUDIT ({total_n} Plates — Sorted Worst Eye-Open First | Red <0.56, Green >=0.56, Slate=NoFace)",
        fill=(248, 220, 128),
        font=font_hdr,
    )

    for idx, (patch, meta) in enumerate(audited):
        r = idx // cols
        c = idx % cols
        x0 = pad + c * (cell_w + pad)
        y0 = 48 + pad + r * (cell_h + pad)
        if meta["flag"] == "LOW_EYE":
            bcol = (239, 68, 68)
        elif meta["has_face"]:
            bcol = (16, 185, 129)
        else:
            bcol = (100, 116, 139)
        draw.rectangle([x0, y0, x0 + cell_w, y0 + cell_h], fill=(22, 28, 40), outline=bcol, width=2)
        eye_txt = f"eye={meta['eye_open_score']:.2f}" if meta["has_face"] else "no-face"
        draw.text((x0 + 8, y0 + 5), f"{meta['clip_id']} @{meta['ts_lbl']} • {eye_txt}", fill=bcol, font=font_hdr)
        canvas.paste(patch, (x0 + 8, y0 + 28))
        draw.text((x0 + 8, y0 + cell_h - 24), f"{meta.get('filename', '')[:26]} ({meta.get('mode', '')[:12]})", fill=(215, 222, 234), font=font_sub)
        crops_meta.append(meta)

    out_path = cs_dir / "portrait_faces_sheet.jpg"
    canvas.save(out_path, quality=90)
    return {
        "sheet_path": str(out_path),
        "total_audited": total_n,
        "low_eye_count": sum(1 for m in crops_meta if m["flag"] == "LOW_EYE"),
        "faces_detected": sum(1 for m in crops_meta if m["has_face"]),
        "items": crops_meta,
    }


def render_curation_contact_sheets(
    project_dir: str | Path,
    cols: int = 5,
    rows: int = 4,
    max_items: int = 120,
    group_by_event: bool = True,
) -> dict[str, Any]:
    """
    Mechanically render numbered 5x4 contact sheets for photos and paginated multi-frame video filmstrips
    so the AI Agent can visually inspect them via `read_file`. Pass ``max_items <= 0`` for all unique moments.
    """
    proj = Path(project_dir).resolve()
    pc_path = proj / "photo_curation.json"
    mi_path = proj / "media_index.json"
    cs_dir = proj / "contact_sheets"
    cs_dir.mkdir(parents=True, exist_ok=True)

    font_hdr = _get_cjk_font(14)
    font_sub = _get_cjk_font(12)

    photo_sheets: list[str] = []
    manifest_tiles: list[dict[str, Any]] = []

    if pc_path.exists():
        report = PhotoCurationReport.from_json_file(pc_path)
        selected = [it for it in report.items if it.is_selected]
        candidates = [
            it
            for it in report.items
            if not it.is_selected and not _is_burst_duplicate_reason(it.rejection_reason)
        ]
        if group_by_event:
            candidates.sort(key=lambda x: (x.event_cluster_id or "", -x.overall_taste_score, x.filename))
        else:
            candidates.sort(key=lambda x: x.overall_taste_score, reverse=True)

        combined = selected + candidates
        ordered_items = combined if max_items <= 0 else combined[:max_items]
        per_sheet = max(1, cols * rows)
        cell_w, cell_h = 360, 260
        pad = 12

        for sheet_idx in range(0, len(ordered_items), per_sheet):
            batch = ordered_items[sheet_idx : sheet_idx + per_sheet]
            sheet_num = (sheet_idx // per_sheet) + 1
            canvas_w = cols * cell_w + (cols + 1) * pad
            canvas_h = rows * cell_h + (rows + 1) * pad + 44
            canvas = Image.new("RGB", (canvas_w, canvas_h), (13, 17, 26))
            draw = ImageDraw.Draw(canvas)
            draw.text(
                (pad, 10),
                f"AI PHOTO CURATION CONTACT SHEET #{sheet_num:02d} — {report.project_title} (Gold=Fav, Green=Selected, Amber=Candidate)",
                fill=(255, 215, 64),
                font=font_hdr,
            )

            sheet_path = cs_dir / f"contact_sheet_{sheet_num:02d}.jpg"
            for local_i, item in enumerate(batch):
                global_num = sheet_idx + local_i + 1
                tile_code = f"#{global_num:02d}"
                r = local_i // cols
                c = local_i % cols
                x0 = pad + c * (cell_w + pad)
                y0 = 44 + pad + r * (cell_h + pad)

                border_col = (
                    (250, 204, 21)
                    if (item.is_selected and item.is_favorite)
                    else ((16, 185, 129) if item.is_selected else (245, 158, 11))
                )
                draw.rectangle([x0, y0, x0 + cell_w, y0 + cell_h], fill=(22, 29, 43), outline=border_col, width=2)
                draw.rectangle([x0, y0, x0 + cell_w, y0 + 26], fill=(15, 21, 33))

                fav_pfx = "★FAV " if item.is_favorite else ""
                status_tag = f"{fav_pfx}★ SEL {item.overall_taste_score:.1f}" if item.is_selected else f"{fav_pfx}CAND {item.overall_taste_score:.1f}"
                header_text = f"[{tile_code}] {item.filename[:18]} • {status_tag}"
                draw.text((x0 + 6, y0 + 4), header_text, fill=border_col, font=font_hdr)

                img_box_w = cell_w - 12
                img_box_h = cell_h - 62
                thumb_im = _render_photo_tile_image(item.source_path, img_box_w, img_box_h, Image.Resampling.BILINEAR)
                if thumb_im is not None:
                    ix = x0 + 6 + (img_box_w - thumb_im.width) // 2
                    iy = y0 + 30 + (img_box_h - thumb_im.height) // 2
                    canvas.paste(thumb_im, (ix, iy))
                else:
                    draw.text((x0 + 16, y0 + 90), "[Preview Unavailable]", fill=(148, 163, 184), font=font_hdr)

                meta_bits: list[str] = []
                if item.event_cluster_id:
                    meta_bits.append(item.event_cluster_id.replace("event_", "E"))
                if item.story_role:
                    meta_bits.append(item.story_role)
                if item.burst_alternatives:
                    meta_bits.append(f"+{len(item.burst_alternatives)}alt")
                if item.video_overlap_similarity >= 0.84:
                    meta_bits.append(f"VID~{item.video_overlap_similarity:.2f}")
                prefix_meta = f"[{'|'.join(meta_bits)}] " if meta_bits else ""
                caption_str = f"{prefix_meta}{item.annotation_title or item.subject_category}"[:46]
                draw.rectangle([x0, y0 + cell_h - 28, x0 + cell_w, y0 + cell_h], fill=(15, 21, 33))
                draw.text((x0 + 6, y0 + cell_h - 24), caption_str, fill=(226, 232, 240), font=font_sub)

                manifest_tiles.append(
                    {
                        "tile_id": tile_code,
                        "tile_number": global_num,
                        "sheet_path": str(sheet_path),
                        "subclip_id": item.subclip_id,
                        "filename": item.filename,
                        "source_path": item.source_path,
                        "orientation": item.orientation,
                        "is_favorite": item.is_favorite,
                        "is_selected": item.is_selected,
                        "overall_taste_score": item.overall_taste_score,
                        "event_cluster_id": item.event_cluster_id,
                        "story_role": item.story_role,
                        "burst_alternatives": list(item.burst_alternatives),
                        "video_overlap_similarity": item.video_overlap_similarity,
                        "annotation_title": item.annotation_title,
                        "annotation_subtitle": item.annotation_subtitle,
                        "camera_badge": item.camera_badge,
                        "recommended_photo_mode": item.recommended_photo_mode,
                        "paired_with_subclip_id": item.paired_with_subclip_id,
                    }
                )

            canvas.save(sheet_path, quality=88)
            photo_sheets.append(str(sheet_path))

    # Paginated multi-frame Video Subclips Keyframe Contact Sheets (no [:20] cutoff!)
    video_sheet_path: Optional[str] = None
    video_sheets: list[str] = []
    video_tiles: list[dict[str, Any]] = []
    if mi_path.exists():
        mi = MediaIndex.from_json_file(mi_path)
        vid_subclips = [s for s in mi.subclips if s.media_type == "video" and not s.is_discarded]
        if vid_subclips:
            v_per_page = 6
            v_cols = 2
            cell_w, cell_h, pad = 920, 310, 16
            for v_page_start in range(0, len(vid_subclips), v_per_page):
                v_batch = vid_subclips[v_page_start : v_page_start + v_per_page]
                v_page_num = (v_page_start // v_per_page) + 1
                v_rows = max(1, (len(v_batch) + v_cols - 1) // v_cols)
                canvas_w = v_cols * cell_w + (v_cols + 1) * pad
                canvas_h = v_rows * cell_h + (v_rows + 1) * pad + 48
                v_canvas = Image.new("RGB", (canvas_w, canvas_h), (13, 17, 26))
                v_draw = ImageDraw.Draw(v_canvas)
                v_draw.text(
                    (pad, 12),
                    f"VIDEO SUBCLIPS FILMSTRIP SHEET #{v_page_num:02d} — {len(v_batch)} Clips (3-Frame Timeline Preview)",
                    fill=(0, 229, 255),
                    font=font_hdr,
                )

                with ThreadPoolExecutor(max_workers=min(4, max(1, len(v_batch)))) as vpool:
                    strips = list(
                        vpool.map(
                            lambda vsc_item: _extract_video_filmstrip_frames(
                                vsc_item, cs_dir, f"vs{v_page_num}", count=3, thumb_size=(290, 195)
                            ),
                            v_batch,
                        )
                    )

                for local_i, (vsc, frames) in enumerate(zip(v_batch, strips)):
                    g_idx = v_page_start + local_i
                    v_code = f"#V{g_idx + 1:02d}"
                    r = local_i // v_cols
                    c = local_i % v_cols
                    x0 = pad + c * (cell_w + pad)
                    y0 = 48 + pad + r * (cell_h + pad)
                    v_draw.rectangle([x0, y0, x0 + cell_w, y0 + cell_h], fill=(22, 29, 43), outline=(0, 229, 255), width=2)
                    v_draw.rectangle([x0, y0, x0 + cell_w, y0 + 28], fill=(15, 21, 33))
                    v_draw.text(
                        (x0 + 8, y0 + 6),
                        f"[{v_code}] {vsc.subclip_id} ({vsc.roll_type.upper()} • {vsc.in_tc:.1f}-{vsc.out_tc:.1f}s • stab={vsc.stability_score:.2f} • {vsc.camera_movement}) {vsc.filename[:18]}",
                        fill=(0, 229, 255),
                        font=font_hdr,
                    )
                    for f_i, frm in enumerate(frames[:3]):
                        fx = x0 + 10 + f_i * 300
                        fy = y0 + 38
                        v_canvas.paste(frm, (fx, fy))

                    quote_or_sum = (vsc.spoken_text or vsc.summary or "")[:105]
                    v_draw.rectangle([x0, y0 + cell_h - 30, x0 + cell_w, y0 + cell_h], fill=(15, 21, 33))
                    v_draw.text((x0 + 8, y0 + cell_h - 24), quote_or_sum, fill=(226, 232, 240), font=font_sub)
                    video_tiles.append(
                        {
                            "tile_id": v_code,
                            "subclip_id": vsc.subclip_id,
                            "filename": vsc.filename,
                            "roll_type": vsc.roll_type,
                            "in_tc": vsc.in_tc,
                            "out_tc": vsc.out_tc,
                            "duration": vsc.duration,
                            "spoken_text": vsc.spoken_text,
                            "summary": vsc.summary,
                            "emotion_score": vsc.emotion_score,
                        }
                    )
                v_name = "video_subclips_sheet.jpg" if v_page_num == 1 else f"video_subclips_sheet_{v_page_num:02d}.jpg"
                v_sheet = cs_dir / v_name
                v_canvas.save(v_sheet, quality=88)
                video_sheets.append(str(v_sheet))
            if video_sheets:
                video_sheet_path = video_sheets[0]

    manifest_path = cs_dir / "contact_sheets_manifest.json"
    photo_contact_sheets = [
        {
            "sheet_index": idx + 1,
            "sheet_path": sp,
            "items": [t for t in manifest_tiles if t.get("sheet_path") == sp],
        }
        for idx, sp in enumerate(photo_sheets)
    ]
    manifest_doc = {
        "project_dir": str(proj),
        "photo_sheets": photo_sheets,
        "photo_contact_sheets": photo_contact_sheets,
        "video_sheet": video_sheet_path,
        "video_subclips_sheet": video_sheet_path,
        "video_sheets": video_sheets,
        "photo_tiles": manifest_tiles,
        "video_tiles": video_tiles,
    }
    manifest_path.write_text(json.dumps(manifest_doc, indent=2, ensure_ascii=False), encoding="utf-8")
    return manifest_doc


def render_event_curation_boards(
    project_dir: str | Path,
    max_photos_per_event: int = 16,
) -> dict[str, Any]:
    """
    Render one joint Event Curation Board per chronological GPS/time event combining 3-frame video
    filmstrips (when the event has video clips) alongside all deduplicated photo candidates in that event.
    Designed for parallel per-chapter AI vision subagent triage.
    """
    proj = Path(project_dir).resolve()
    pc_path = proj / "photo_curation.json"
    mi_path = proj / "media_index.json"
    if not pc_path.exists():
        raise FileNotFoundError(f"photo_curation.json not found in {proj}")

    report = PhotoCurationReport.from_json_file(pc_path)
    mi = MediaIndex.from_json_file(mi_path) if mi_path.exists() else None
    sc_by_id = {s.subclip_id: s for s in mi.subclips} if mi else {}
    event_map = _segment_media_event_clusters(mi.subclips) if mi else {}

    photos_by_event: dict[str, list[CuratedPhotoItem]] = {}
    for it in report.items:
        if not it.is_selected and _is_burst_duplicate_reason(it.rejection_reason):
            continue
        ev_k = it.event_cluster_id or event_map.get(it.subclip_id, "event_01")
        photos_by_event.setdefault(ev_k, []).append(it)

    videos_by_event: dict[str, list[CulledSubClip]] = {}
    if mi is not None:
        for vs in mi.subclips:
            if vs.media_type == "video" and not vs.is_discarded:
                ev_k = event_map.get(vs.subclip_id, "event_01")
                videos_by_event.setdefault(ev_k, []).append(vs)

    all_events = sorted(set(photos_by_event.keys()) | set(videos_by_event.keys()))
    boards_dir = proj / "contact_sheets" / "event_boards"
    boards_dir.mkdir(parents=True, exist_ok=True)

    font_hdr = _get_cjk_font(16)
    font_meta = _get_cjk_font(13)
    font_sub = _get_cjk_font(12)

    board_entries: list[dict[str, Any]] = []
    all_photo_tiles: list[dict[str, Any]] = []
    global_e_num = 0

    for ev_id in all_events:
        ev_photos = sorted(
            photos_by_event.get(ev_id, []),
            key=lambda it: (it.is_selected, it.is_favorite, it.overall_taste_score),
            reverse=True,
        )[: max(1, max_photos_per_event)]
        ev_videos = videos_by_event.get(ev_id, [])[:4]

        timestamps = [
            sc_by_id[s_id].normalized_timestamp
            for s_id in ([p.subclip_id for p in ev_photos] + [v.subclip_id for v in ev_videos])
            if s_id in sc_by_id and sc_by_id[s_id].normalized_timestamp
        ]
        ts_range = f"{min(timestamps)} -> {max(timestamps)}" if timestamps else "Undated Event"

        p_cols = 4
        p_rows = max(1, (len(ev_photos) + p_cols - 1) // p_cols) if ev_photos else 0
        cell_w, cell_h, pad = 440, 290, 14
        header_h = 54
        vid_strip_h = 190 * ((len(ev_videos) + 1) // 2) if ev_videos else 0
        canvas_w = p_cols * cell_w + (p_cols + 1) * pad
        canvas_h = max(360, header_h + vid_strip_h + p_rows * (cell_h + pad) + pad * 2)

        canvas = Image.new("RGB", (canvas_w, canvas_h), (12, 16, 25))
        draw = ImageDraw.Draw(canvas)
        draw.rectangle([0, 0, canvas_w, header_h], fill=(20, 28, 44))
        draw.text(
            (pad, 14),
            f"EVENT BOARD [{ev_id.upper()}] • {len(ev_videos)} Videos, {len(ev_photos)} Unique Photos • {ts_range}",
            fill=(255, 215, 64),
            font=font_hdr,
        )

        cur_y = header_h + pad
        ev_video_tiles: list[dict[str, Any]] = []
        if ev_videos:
            with ThreadPoolExecutor(max_workers=min(4, len(ev_videos))) as vpool:
                v_strips = list(
                    vpool.map(
                        lambda vs: _extract_video_filmstrip_frames(vs, boards_dir, ev_id, count=3, thumb_size=(265, 130)),
                        ev_videos,
                    )
                )
            v_box_w = (canvas_w - 3 * pad) // 2
            for vi, (vs, frms) in enumerate(zip(ev_videos, v_strips)):
                vr, vc = vi // 2, vi % 2
                vx0 = pad + vc * (v_box_w + pad)
                vy0 = cur_y + vr * 184
                draw.rectangle([vx0, vy0, vx0 + v_box_w, vy0 + 174], fill=(18, 26, 40), outline=(0, 229, 255), width=2)
                draw.text(
                    (vx0 + 8, vy0 + 4),
                    f"[{ev_id.upper()}_V{vi + 1}] {vs.subclip_id} ({vs.duration:.1f}s • {vs.roll_type.upper()} • stab={vs.stability_score:.2f}) {vs.filename[:22]}",
                    fill=(0, 229, 255),
                    font=font_meta,
                )
                for fi, fim in enumerate(frms[:3]):
                    canvas.paste(fim, (vx0 + 10 + fi * 280, vy0 + 26))
                if vs.spoken_text:
                    draw.text((vx0 + 10, vy0 + 156), f'"{vs.spoken_text[:72]}"', fill=(134, 239, 172), font=font_sub)
                ev_video_tiles.append({"subclip_id": vs.subclip_id, "filename": vs.filename, "duration": vs.duration})
            cur_y += ((len(ev_videos) + 1) // 2) * 184 + 6

        ev_photo_tiles: list[dict[str, Any]] = []
        for idx_p, item in enumerate(ev_photos):
            global_e_num += 1
            e_code = f"#E{global_e_num:02d}"
            pr, pc_i = idx_p // p_cols, idx_p % p_cols
            x0 = pad + pc_i * (cell_w + pad)
            y0 = cur_y + pr * (cell_h + pad)
            b_col = (
                (250, 204, 21)
                if (item.is_selected and item.is_favorite)
                else ((16, 185, 129) if item.is_selected else (245, 158, 11))
            )
            draw.rectangle([x0, y0, x0 + cell_w, y0 + cell_h], fill=(22, 29, 43), outline=b_col, width=2)
            draw.rectangle([x0, y0, x0 + cell_w, y0 + 26], fill=(15, 21, 33))
            tag = "★SEL" if item.is_selected else "CAND"
            alts_s = f" +{len(item.burst_alternatives)}alt" if item.burst_alternatives else ""
            cam_s = " ★CAM" if item.is_dedicated_camera else ""
            draw.text(
                (x0 + 6, y0 + 4),
                f"[{e_code}] {item.filename[:18]} • {tag} {item.overall_taste_score:.1f}{cam_s}{alts_s}",
                fill=b_col,
                font=font_meta,
            )
            thumb_im = _render_photo_tile_image(item.source_path, cell_w - 12, cell_h - 60, Image.Resampling.BILINEAR)
            if thumb_im is not None:
                ix = x0 + 6 + (cell_w - 12 - thumb_im.width) // 2
                iy = y0 + 30 + (cell_h - 60 - thumb_im.height) // 2
                canvas.paste(thumb_im, (ix, iy))
            ov_warn = f" [VID~{item.video_overlap_similarity:.2f}]" if item.video_overlap_similarity >= 0.84 else ""
            foot_str = f"[{item.orientation[0].upper()} | {item.story_role or item.subject_category}]{ov_warn} {item.annotation_title}"[:58]
            draw.rectangle([x0, y0 + cell_h - 28, x0 + cell_w, y0 + cell_h], fill=(15, 21, 33))
            draw.text((x0 + 6, y0 + cell_h - 23), foot_str, fill=(226, 232, 240), font=font_sub)

            t_doc = {
                "tile_id": e_code,
                "event_cluster_id": ev_id,
                "subclip_id": item.subclip_id,
                "filename": item.filename,
                "source_path": item.source_path,
                "is_selected": item.is_selected,
                "overall_taste_score": item.overall_taste_score,
                "burst_alternatives": list(item.burst_alternatives),
            }
            ev_photo_tiles.append(t_doc)
            all_photo_tiles.append(t_doc)

        board_path = boards_dir / f"{ev_id}_board.jpg"
        canvas.save(board_path, quality=88)
        board_entries.append(
            {
                "event_cluster_id": ev_id,
                "board_path": str(board_path),
                "time_range": ts_range,
                "video_count": len(ev_video_tiles),
                "photo_count": len(ev_photo_tiles),
                "videos": ev_video_tiles,
                "photos": ev_photo_tiles,
            }
        )

    manifest = {
        "project_dir": str(proj),
        "events_count": len(board_entries),
        "boards": board_entries,
        "photo_tiles": all_photo_tiles,
    }
    manifest_path = boards_dir / "event_boards_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    return manifest


def render_loupe_inspection_sheets(
    project_dir: str | Path,
    targets: Optional[list[str]] = None,
    include_burst_alternatives: bool = True,
    max_finalists: int = 48,
) -> dict[str, Any]:
    """
    Render high-resolution 2x2 Loupe Inspection Sheets (`928x632` per tile + `220x220` portrait face crop inset
    and burst runner-up alternatives) so the AI curator can verify tack-sharp focus, open eyes, and genuine smiles.
    """
    proj = Path(project_dir).resolve()
    pc_path = proj / "photo_curation.json"
    mi_path = proj / "media_index.json"
    if not pc_path.exists():
        raise FileNotFoundError(f"photo_curation.json not found in {proj}")

    report = PhotoCurationReport.from_json_file(pc_path)
    mi = MediaIndex.from_json_file(mi_path) if mi_path.exists() else None
    sc_by_id = {s.subclip_id: s for s in mi.subclips} if mi else {}
    by_sid = {it.subclip_id: it for it in report.items}
    by_name = {it.filename.lower(): it for it in report.items}

    # Resolve targets or auto-select current finalists
    finalists: list[CuratedPhotoItem] = []
    seen_sids: set[str] = set()
    if targets:
        manifest_tiles_lookup: dict[str, str] = {}
        for m_p in (
            proj / "contact_sheets" / "contact_sheets_manifest.json",
            proj / "contact_sheets" / "event_boards" / "event_boards_manifest.json",
        ):
            if m_p.is_file():
                try:
                    doc = json.loads(m_p.read_text(encoding="utf-8"))
                    for t in doc.get("photo_tiles", []):
                        manifest_tiles_lookup[str(t.get("tile_id", "")).upper()] = t["subclip_id"]
                except Exception:
                    pass
        for raw_t in targets:
            key = raw_t.strip()
            resolved = manifest_tiles_lookup.get(key.upper(), key)
            it = by_sid.get(resolved) or by_name.get(key.lower())
            if it is not None and it.subclip_id not in seen_sids:
                finalists.append(it)
                seen_sids.add(it.subclip_id)
    else:
        for it in report.items:
            if it.is_selected and it.subclip_id not in seen_sids:
                finalists.append(it)
                seen_sids.add(it.subclip_id)
                if len(finalists) >= max(1, max_finalists):
                    break

    # Expand finalist queue with burst runner-ups side-by-side when requested
    loupe_entries: list[tuple[CuratedPhotoItem, str, Optional[str]]] = []
    added_in_loupe: set[str] = set()
    for hero in finalists:
        if hero.subclip_id not in added_in_loupe:
            loupe_entries.append((hero, "HERO", None))
            added_in_loupe.add(hero.subclip_id)
        if include_burst_alternatives and hero.burst_alternatives:
            for alt_idx, alt_sid in enumerate(hero.burst_alternatives[:2], start=1):
                alt_it = by_sid.get(alt_sid)
                if alt_it is not None and alt_it.subclip_id not in added_in_loupe:
                    loupe_entries.append((alt_it, f"ALT{alt_idx}", hero.subclip_id))
                    added_in_loupe.add(alt_it.subclip_id)

    loupe_dir = proj / "contact_sheets" / "loupe_sheets"
    loupe_dir.mkdir(parents=True, exist_ok=True)
    font_hdr = _get_cjk_font(16)
    font_sub = _get_cjk_font(13)

    cols, rows = 2, 2
    per_sheet = cols * rows
    tile_w, tile_h, pad = 928, 632, 20
    header_h = 52
    sheet_paths: list[str] = []
    loupe_tiles: list[dict[str, Any]] = []

    for s_start in range(0, len(loupe_entries), per_sheet):
        batch = loupe_entries[s_start : s_start + per_sheet]
        s_num = (s_start // per_sheet) + 1
        canvas_w = cols * tile_w + (cols + 1) * pad
        canvas_h = header_h + rows * tile_h + (rows + 1) * pad
        canvas = Image.new("RGB", (canvas_w, canvas_h), (10, 14, 22))
        draw = ImageDraw.Draw(canvas)
        draw.rectangle([0, 0, canvas_w, header_h], fill=(18, 25, 40))
        draw.text(
            (pad, 14),
            f"HIGH-RES 2x2 LOUPE INSPECTION SHEET #{s_num:02d} — {report.project_title} (Eye/Focus Check & Burst Hero Swaps)",
            fill=(255, 215, 64),
            font=font_hdr,
        )

        for local_i, (item, role_tag, hero_ref) in enumerate(batch):
            l_num = s_start + local_i + 1
            l_code = f"#L{l_num:02d}"
            r, c = local_i // cols, local_i % cols
            x0 = pad + c * (tile_w + pad)
            y0 = header_h + pad + r * (tile_h + pad)
            b_col = (16, 185, 129) if item.is_selected else (56, 189, 248)
            draw.rectangle([x0, y0, x0 + tile_w, y0 + tile_h], fill=(18, 24, 36), outline=b_col, width=2)
            draw.rectangle([x0, y0, x0 + tile_w, y0 + 32], fill=(14, 20, 32))
            ref_txt = f" (alt for {hero_ref})" if hero_ref else ""
            draw.text(
                (x0 + 8, y0 + 6),
                f"[{l_code}] [{role_tag}]{ref_txt} {item.filename} • taste={item.overall_taste_score:.1f} • eye={item.eye_open_score:.2f} • smile={item.smile_score:.2f}",
                fill=b_col,
                font=font_hdr,
            )

            img_box_w = tile_w - 16
            img_box_h = tile_h - 72
            try:
                with Image.open(item.source_path) as im:
                    full_rgb = ImageOps.exif_transpose(im).convert("RGB")
                    disp = full_rgb.copy()
                    disp.thumbnail((img_box_w, img_box_h), Image.Resampling.LANCZOS)
                    ix = x0 + 8 + (img_box_w - disp.width) // 2
                    iy = y0 + 36 + (img_box_h - disp.height) // 2
                    canvas.paste(disp, (ix, iy))

                    # Overlay 220x220 zoomed portrait/subject loupe inset when portrait or focal point available
                    sc_item = sc_by_id.get(item.subclip_id)
                    if item.subject_category == "family_portrait" or item.orientation == "portrait" or item.smile_score > 0.25:
                        fx, fy = sc_item.focal_point if sc_item else (0.5, 0.38)
                        fw, fh = full_rgb.size
                        crop_r = max(120, int(min(fw, fh) * 0.22))
                        cx_px = int(round(fx * fw))
                        cy_px = int(round(fy * fh))
                        c_x0 = max(0, min(fw - crop_r * 2, cx_px - crop_r))
                        c_y0 = max(0, min(fh - crop_r * 2, cy_px - crop_r))
                        c_x1 = min(fw, c_x0 + crop_r * 2)
                        c_y1 = min(fh, c_y0 + crop_r * 2)
                        if c_x1 > c_x0 + 16 and c_y1 > c_y0 + 16:
                            inset = full_rgb.crop((c_x0, c_y0, c_x1, c_y1)).resize((220, 220), Image.Resampling.LANCZOS)
                            in_x = x0 + tile_w - 232
                            in_y = y0 + tile_h - 262
                            draw.rectangle([in_x - 3, in_y - 3, in_x + 223, in_y + 223], outline=(255, 215, 64), width=3)
                            canvas.paste(inset, (in_x, in_y))
                            draw.rectangle([in_x, in_y, in_x + 108, in_y + 20], fill=(10, 14, 22))
                            draw.text((in_x + 5, in_y + 3), "FACE LOUPE 1:1", fill=(255, 215, 64), font=font_sub)
            except Exception:
                draw.text((x0 + 24, y0 + 120), "[Image Unavailable]", fill=(148, 163, 184), font=font_hdr)

            draw.rectangle([x0, y0 + tile_h - 32, x0 + tile_w, y0 + tile_h], fill=(14, 20, 32))
            draw.text(
                (x0 + 8, y0 + tile_h - 26),
                f"blur={item.blur_type} | cat={item.subject_category} | {item.annotation_title}"[:95],
                fill=(226, 232, 240),
                font=font_sub,
            )

            loupe_tiles.append(
                {
                    "tile_id": l_code,
                    "role": role_tag,
                    "hero_subclip_id": hero_ref or item.subclip_id,
                    "subclip_id": item.subclip_id,
                    "filename": item.filename,
                    "source_path": item.source_path,
                    "is_selected": item.is_selected,
                    "overall_taste_score": item.overall_taste_score,
                    "eye_open_score": item.eye_open_score,
                    "smile_score": item.smile_score,
                }
            )

        out_jpg = loupe_dir / f"loupe_sheet_{s_num:02d}.jpg"
        canvas.save(out_jpg, quality=92)
        sheet_paths.append(str(out_jpg))

    manifest = {
        "project_dir": str(proj),
        "loupe_sheets": sheet_paths,
        "photo_tiles": loupe_tiles,
    }
    (loupe_dir / "loupe_manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    return manifest


def apply_vision_curation_overrides(
    project_dir: str | Path,
    overrides: list[dict[str, Any]] | dict[str, Any],
    curatorial_statement: Optional[str] = None,
) -> dict[str, Any]:
    """Mechanically persist the AI Agent's visual curation & annotation decisions into photo_curation.json, media_index.json, and timeline.yaml."""
    proj = Path(project_dir).resolve()
    pc_path = proj / "photo_curation.json"
    mi_path = proj / "media_index.json"
    tl_path = proj / "timeline.yaml"
    manifest_paths = (
        proj / "contact_sheets" / "contact_sheets_manifest.json",
        proj / "contact_sheets" / "event_boards" / "event_boards_manifest.json",
        proj / "contact_sheets" / "loupe_sheets" / "loupe_manifest.json",
    )

    if not pc_path.exists():
        raise FileNotFoundError(f"photo_curation.json not found in {proj}")

    if isinstance(overrides, dict):
        if not curatorial_statement and overrides.get("curatorial_statement"):
            curatorial_statement = str(overrides["curatorial_statement"])
        override_list = list(
            overrides.get("overrides")
            or overrides.get("items")
            or overrides.get("annotations")
            or []
        )
    else:
        override_list = list(overrides)

    report = PhotoCurationReport.from_json_file(pc_path)
    tile_to_subclip: dict[str, str] = {}
    for m_path in manifest_paths:
        if m_path.exists():
            try:
                m_doc = json.loads(m_path.read_text(encoding="utf-8"))
                for t in m_doc.get("photo_tiles", []):
                    t_id = str(t.get("tile_id", "")).upper()
                    if t_id and t.get("subclip_id"):
                        tile_to_subclip[t_id] = t["subclip_id"]
                    if "tile_number" in t:
                        tile_to_subclip[f"#{int(t['tile_number']):02d}"] = t["subclip_id"]
                        tile_to_subclip[str(t["tile_number"])] = t["subclip_id"]
            except Exception:
                pass

    item_by_subclip = {it.subclip_id: it for it in report.items}
    item_by_filename = {it.filename.lower(): it for it in report.items}

    explicit_selected_count = sum(
        1 for ov in override_list if isinstance(ov, dict) and (ov.get("is_selected") or ov.get("selected"))
    )
    exclusive_slate = (
        (isinstance(overrides, dict) and bool(overrides.get("exclusive_selection")))
        or explicit_selected_count >= 10
    )
    if exclusive_slate:
        for it in report.items:
            if it.is_selected:
                it.is_selected = False
                it.rejection_reason = "not_in_ai_curated_slate"

    applied_count = 0
    for ov in override_list:
        key_raw = str(
            ov.get("subclip_id")
            or ov.get("tile_id")
            or ov.get("id_or_filename")
            or ov.get("filename")
            or ""
        ).strip()
        if not key_raw:
            continue

        resolved_sid = tile_to_subclip.get(key_raw.upper(), key_raw)
        target_item = item_by_subclip.get(resolved_sid) or item_by_filename.get(key_raw.lower())
        if target_item is None:
            continue

        replaces_raw = str(ov.get("replaces") or "").strip()
        if replaces_raw:
            rep_sid = tile_to_subclip.get(replaces_raw.upper(), replaces_raw)
            rep_item = item_by_subclip.get(rep_sid) or item_by_filename.get(replaces_raw.lower())
            if rep_item is not None and rep_item.subclip_id != target_item.subclip_id:
                rep_item.is_selected = False
                rep_item.rejection_reason = f"swapped_in_loupe_for_{target_item.filename}"
                if not target_item.burst_alternatives:
                    target_item.burst_alternatives = [
                        s for s in [rep_item.subclip_id, *rep_item.burst_alternatives] if s != target_item.subclip_id
                    ][:3]

        sel_val = ov.get("is_selected") if "is_selected" in ov else ov.get("selected")
        if sel_val is not None:
            target_item.is_selected = bool(sel_val)
            if target_item.is_selected:
                target_item.rejection_reason = None
            elif ov.get("rejection_reason") or ov.get("vision_note"):
                target_item.rejection_reason = str(ov.get("rejection_reason") or ov.get("vision_note"))

        new_title = ov.get("annotation_title") or ov.get("caption_title")
        if new_title:
            target_item.annotation_title = str(new_title)
        new_sub = ov.get("annotation_subtitle") or ov.get("caption_subtitle")
        if new_sub:
            target_item.annotation_subtitle = str(new_sub)
        if "camera_badge" in ov and ov["camera_badge"] is not None:
            target_item.camera_badge = str(ov["camera_badge"])
        if ov.get("subject_category"):
            target_item.subject_category = str(ov["subject_category"])
        if ov.get("story_role"):
            target_item.story_role = str(ov["story_role"])
        if ov.get("event_cluster_id"):
            target_item.event_cluster_id = str(ov["event_cluster_id"])
        if ov.get("overall_taste_score") is not None:
            target_item.overall_taste_score = float(ov["overall_taste_score"])
        new_mode = ov.get("recommended_photo_mode") or ov.get("photo_mode") or ov.get("mode")
        if new_mode in VALID_PHOTO_MODES:
            target_item.recommended_photo_mode = new_mode
        new_fx = ov.get("overlay_fx")
        if new_fx in VALID_PHOTO_OVERLAY_FX:
            target_item.overlay_fx = new_fx
        new_palette = ov.get("surface_palette")
        if new_palette in VALID_PHOTO_SURFACE_PALETTES:
            target_item.surface_palette = new_palette  # type: ignore[assignment]
        if "paired_with_subclip_id" in ov:
            target_item.paired_with_subclip_id = ov["paired_with_subclip_id"]
        if "tertiary_subclip_id" in ov:
            target_item.tertiary_subclip_id = ov["tertiary_subclip_id"]
        if ov.get("curation_rationale") or ov.get("vision_note") or ov.get("curatorial_note"):
            target_item.curation_rationale = str(
                ov.get("curation_rationale") or ov.get("vision_note") or ov.get("curatorial_note")
            )

        applied_count += 1

    selected_items = [it for it in report.items if it.is_selected]
    report.selected_count = len(selected_items)
    report.rejected_count = len(report.items) - len(selected_items)
    if selected_items:
        report.average_taste_score_selected = round(
            sum(it.overall_taste_score for it in selected_items) / len(selected_items), 2
        )
    if curatorial_statement:
        report.curatorial_statement = curatorial_statement
    report.to_json_file(pc_path)

    # Sync changes into media_index.json
    if mi_path.exists():
        mi = MediaIndex.from_json_file(mi_path)
        sc_by_id = {s.subclip_id: s for s in mi.subclips}
        absorbed_partners: set[str] = set()
        for it in selected_items:
            if it.paired_with_subclip_id and it.recommended_photo_mode in (
                "diptych_frame",
                "polaroid_scrapbook",
                "triptych_cinematic",
                "panoramic_frieze_scroll",
                "atelier_layered_duo",
            ):
                absorbed_partners.add(it.paired_with_subclip_id)
            if it.tertiary_subclip_id and it.recommended_photo_mode in ("triptych_cinematic", "panoramic_frieze_scroll"):
                absorbed_partners.add(it.tertiary_subclip_id)
        for it in report.items:
            sc = sc_by_id.get(it.subclip_id)
            if sc is None:
                continue
            sc.annotation_title = it.annotation_title
            sc.annotation_subtitle = it.annotation_subtitle
            sc.camera_badge = it.camera_badge
            sc.subject_category = it.subject_category
            sc.recommended_photo_mode = it.recommended_photo_mode
            sc.overlay_fx = it.overlay_fx
            sc.surface_palette = it.surface_palette
            sc.aesthetic_score = it.overall_taste_score
            sc.summary = f"{it.annotation_title} ({it.annotation_subtitle}) — {it.curation_rationale}"
            if it.is_selected and it.subclip_id not in absorbed_partners:
                sc.is_discarded = False
                sc.discard_reason = None
                if it.paired_with_subclip_id and it.paired_with_subclip_id in sc_by_id:
                    sc.secondary_source_path = sc_by_id[it.paired_with_subclip_id].source_path
                if it.tertiary_subclip_id and it.tertiary_subclip_id in sc_by_id:
                    sc.tertiary_source_path = sc_by_id[it.tertiary_subclip_id].source_path
            elif it.subclip_id in absorbed_partners:
                sc.is_discarded = True
                sc.discard_reason = "paired_as_secondary_or_tertiary_panel"
            else:
                sc.is_discarded = True
                sc.discard_reason = it.rejection_reason or "rejected_by_ai_vision_curator"
        mi.kept_selects_count = sum(1 for s in mi.subclips if not s.is_discarded)
        mi.discarded_count = sum(1 for s in mi.subclips if s.is_discarded)
        mi.to_json_file(mi_path)

    # Sync updated plaques & photo effects into timeline.yaml if already generated
    updated_timeline_cuts = 0
    if tl_path.exists():
        tl = EditTimeline.from_yaml(tl_path)
        by_src = {str(Path(it.source_path).resolve()).lower(): it for it in report.items}
        by_fname = {it.filename.lower(): it for it in report.items}
        for track in (tl.visual_track, tl.broll_track):
            for clip in track:
                if clip.type == "photo" and clip.ken_burns is not None:
                    src_key = str(Path(clip.source).resolve()).lower() if Path(clip.source).exists() else ""
                    fname_key = Path(clip.source).name.lower()
                    matched = by_src.get(src_key) or by_fname.get(fname_key)
                    if matched is not None:
                        clip.ken_burns.caption_title = matched.annotation_title
                        clip.ken_burns.caption_subtitle = matched.annotation_subtitle
                        clip.ken_burns.camera_badge = matched.camera_badge
                        clip.ken_burns.mode = matched.recommended_photo_mode
                        clip.ken_burns.overlay_fx = matched.overlay_fx
                        clip.ken_burns.surface_palette = matched.surface_palette
                        clip.narrative_note = f"[STILL · {matched.annotation_title}] {matched.annotation_subtitle}"
                        updated_timeline_cuts += 1
        tl.to_yaml(tl_path)

    return {
        "applied_overrides": applied_count,
        "selected_count": report.selected_count,
        "selected_photos": report.selected_count,
        "rejected_photos": report.rejected_count,
        "updated_timeline_cuts": updated_timeline_cuts,
        "average_taste_score_selected": report.average_taste_score_selected,
        "photo_curation_path": str(pc_path),
    }
