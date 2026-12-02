"""Stage 0: Client Intake & Creative Brief Producer Agent (client_intake)."""

from __future__ import annotations

from pathlib import Path
import re
from typing import Any, Literal, Optional

from ..analyzer.media_probe import (
    AUDIO_EXTENSIONS,
    PHOTO_EXTENSIONS,
    VIDEO_EXTENSIONS,
    _extract_exif_camera_info,
    iter_media_files_recursive,
)
from ..models.schema import (
    VALID_FILM_STOCK_LOOKS,
    VALID_PHOTO_MODES,
    VALID_PHOTO_OVERLAY_FX,
    VALID_SUBTITLE_STYLES,
    VALID_TITLE_THEMES,
    CreativeBrief,
    InterviewQuestion,
)
from .base import BaseEditingAgent, PipelineBlackboard, register_agent

VALID_OVERLAY_FX = VALID_PHOTO_OVERLAY_FX


def _extract_option_code(raw_val: str) -> str:
    """Extract the canonical option token, stripping any leading '(Recommended)' prefix."""
    s = (raw_val or "").strip()
    s = re.sub(r"^\(Recommended\)\s*", "", s, flags=re.IGNORECASE).strip()
    if not s:
        return ""
    return s.split(" ")[0].split("—")[0].strip().rstrip(",;:")


def _extract_multi_codes(
    raw_val: str | list[str],
    valid_set: tuple[str, ...] | set[str],
    default_list: Optional[list[str]] = None,
) -> list[str]:
    """Parse comma/pipe/newline-separated or list multi-select answers into validated option codes."""
    if isinstance(raw_val, list):
        parts = [str(x) for x in raw_val]
    else:
        parts = re.split(r"[,;|\n]+", str(raw_val or ""))
    out: list[str] = []
    for p in parts:
        code = _extract_option_code(p)
        if code in valid_set and code not in out:
            out.append(code)
        else:
            # Also check if any valid token appears as a substring of the option label
            for v in valid_set:
                if re.search(rf"\b{re.escape(v)}\b", p) and v not in out:
                    out.append(v)
    if not out and default_list:
        return [c for c in default_list if c in valid_set]
    return out


def inspect_media_library(
    media_dir: str | Path,
    workspace_root: Optional[str | Path] = None,
) -> dict[str, Any]:
    """Recursively inspect a media directory and return counts, camera badges, suggested project path, and default prompt."""
    m_dir = Path(media_dir)
    v_count = 0
    p_count = 0
    a_count = 0
    total_bytes = 0
    cameras: set[str] = set()
    sample_files: list[str] = []

    if m_dir.exists() and m_dir.is_dir():
        for f in iter_media_files_recursive(m_dir):
            ext = f.suffix.lower()
            fname = f.name
            try:
                total_bytes += f.stat().st_size
            except Exception:
                pass
            if len(sample_files) < 6:
                sample_files.append(fname)

            if ext in VIDEO_EXTENSIONS:
                v_count += 1
            elif ext in PHOTO_EXTENSIONS:
                p_count += 1
                if len(cameras) < 4 and p_count <= 16:
                    try:
                        from PIL import Image

                        with Image.open(f) as im:
                            cam_badge, _ = _extract_exif_camera_info(im, f)
                            if cam_badge:
                                cameras.add(cam_badge)
                    except Exception:
                        pass
            elif ext in AUDIO_EXTENSIONS:
                a_count += 1

    ws_root = Path(workspace_root).resolve() if workspace_root else Path.cwd().resolve()
    raw_folder_name = m_dir.name or "featured_story"
    slug = re.sub(r"[^a-zA-Z0-9_-]", "_", raw_folder_name).strip("_").lower() or "featured_story"
    clean_title = re.sub(r"[_-]+", " ", raw_folder_name).strip().title() or "Featured Story"
    theme = "documentary_highlight"
    display_title = f"{clean_title} Highlight Film"
    suggested_proj = str(ws_root / f"{slug}_project")
    default_prompt = (
        f"Create a cinematic, heartwarming 4-act highlight documentary from '{raw_folder_name}'. "
        "Balance candid spoken moments with beat-synced B-roll, curated high-taste photos with bilingual "
        "annotations and 2.5D parallax motion, and a mood-matched soundtrack in 4K 10-bit HLG HDR."
    )

    base_info: dict[str, Any] = {
        "media_dir": str(m_dir.resolve()) if m_dir.exists() else str(m_dir),
        "exists": m_dir.exists() and m_dir.is_dir(),
        "display_title": display_title,
        "theme": theme,
        "video_count": v_count,
        "photo_count": p_count,
        "audio_count": a_count,
        "total_size_mb": round(total_bytes / (1024 * 1024), 1),
        "detected_cameras": sorted(cameras) if cameras else ["Multi-Cam / Phone & Mirrorless"],
        "sample_files": sample_files,
        "suggested_project_dir": suggested_proj,
        "default_prompt": default_prompt,
    }
    dur_rec = compute_director_duration_recommendation(base_info, default_prompt)
    base_info.update(dur_rec)
    return base_info


def _format_mmss(seconds: int | float) -> str:
    sec = max(1, int(round(float(seconds))))
    mins, rem = divmod(sec, 60)
    if mins > 0 and rem > 0:
        return f"{mins}m {rem:02d}s"
    if mins > 0:
        return f"{mins}m 00s"
    return f"{rem}s"


def compute_director_duration_recommendation(
    lib_info: dict[str, Any],
    user_prompt: str = "",
) -> dict[str, Any]:
    """Executive Director's algorithmic runtime recommendation based on library volume and narrative density."""
    v_count = int(lib_info.get("video_count", 0))
    p_count = int(lib_info.get("photo_count", 0))
    theme = str(lib_info.get("theme", "family_travel"))

    # Estimate usable A-roll/B-roll video spine duration (~11s per raw video clip on average)
    est_video_sec = min(v_count * 11.5, 210.0)
    # Estimate distinct photo burst clusters (~1 distinct scene per 8-10 burst shots in large albums, or 1 per 3 in small)
    if p_count > 120:
        distinct_photo_clusters = max(18, min(55, int(round(p_count / 9.5))))
    elif p_count > 35:
        distinct_photo_clusters = max(12, int(round(p_count / 3.2)))
    else:
        distinct_photo_clusters = max(6, p_count)

    # Curated hero plates for the Director's Cut (~75% of distinct clusters, at ~4.2s per 2.5D parallax plate)
    recommended_plates = max(10, min(48, int(round(distinct_photo_clusters * 0.75))))
    raw_rec_sec = est_video_sec + (recommended_plates * 4.1)
    # Round to nearest 5s, minimum 75s, up to 420s (7 mins) naturally
    rec_sec = int(round(max(75.0, min(420.0, raw_rec_sec)) / 5.0) * 5)

    # Check if user explicitly asked for a specific duration in user_prompt
    prompt_low = (user_prompt or "").lower()
    explicit_sec: Optional[int] = None
    m_min = re.search(r"(\d+(?:\.\d+)?)\s*(?:min|mins|minute|minutes|分钟)", prompt_low)
    m_sec = re.search(r"\b(\d{2,3})\s*(?:sec|secs|seconds|s|秒)\b", prompt_low)
    if m_min:
        explicit_sec = int(round(float(m_min.group(1)) * 60))
    elif m_sec:
        explicit_sec = int(m_sec.group(1))
    elif any(k in prompt_low for k in ["longer", "extended", "long cut", "full documentary", "更长"]):
        explicit_sec = int(round((rec_sec * 1.45) / 5.0) * 5)

    if explicit_sec and 30 <= explicit_sec <= 600:
        rec_sec = explicit_sec
        recommended_plates = max(8, min(60, int(round(max(20.0, rec_sec - est_video_sec) / 3.5))))

    ext_sec = int(round(max(rec_sec + 45, rec_sec * 1.4) / 5.0) * 5)
    fast_sec = 75

    rec_mmss = _format_mmss(rec_sec)
    ext_mmss = _format_mmss(ext_sec)

    rationale = (
        f"Director's Assessment: Based on {v_count} videos (~{int(est_video_sec)}s usable motion spine) and "
        f"{p_count} photos (~{distinct_photo_clusters} distinct scene clusters), I recommend {rec_sec}s ({rec_mmss}) "
        f"so all spoken dialogue and ~{recommended_plates} hero photo plates breathe naturally at a 4.0–6.0s reading cadence "
        f"(or choose {ext_sec}s / {ext_mmss} for an Extended Documentary Cut)."
    )

    return {
        "director_recommended_duration_sec": rec_sec,
        "director_recommended_mmss": rec_mmss,
        "extended_duration_sec": ext_sec,
        "extended_mmss": ext_mmss,
        "fast_duration_sec": fast_sec,
        "recommended_photo_plates": recommended_plates,
        "distinct_photo_clusters": distinct_photo_clusters,
        "director_duration_rationale": rationale,
    }


def generate_intake_questions(
    media_dir: str | Path,
    initial_prompt: str = "",
) -> list[InterviewQuestion]:
    """
    Pre-scan the raw media folder (recursively) and generate interactive client discovery questions
    with explicit Director/Producer recommendations, rationales, and multi-choice (multi-select) support.
    """
    info = inspect_media_library(media_dir)
    v_count = info["video_count"]
    p_count = info["photo_count"]
    cams = ", ".join(info.get("detected_cameras") or ["Multi-Cam"])
    prompt_to_use = initial_prompt.strip() or info["default_prompt"]

    media_note = f"({v_count} videos, {p_count} photos • {cams})" if (v_count or p_count) else ""
    must_options = [
        "Chronological Opening & Arrival Establishing Shots (Recommended — Chapter I Visual Anchor)",
        "Spoken Camera Dialogue, Laughter & Candid Reactions (Recommended — Emotional Narrative Spine)",
        "Signature Architecture, Landmarks & Scenic Panoramas (Recommended — Chapter II & III Highlights)",
        "Fine Art, Sculptural Details, Menus & Cultural Close-Ups (Recommended — Curatorial Depth)",
        "Candid Portraits & Keepsake Group Frames (Recommended — Personal Heart)",
        "Culinary Moments, Dining & Golden-Hour Finale (Recommended — Warm Chapter IV Closing)",
    ]
    rec_must = must_options[:5]
    must_rationale = (
        f"Balanced multi-chapter selection across your {v_count} videos and {p_count} photos to build a complete "
        "4-act opening-to-finale narrative arc."
    )

    rec_sec = info["director_recommended_duration_sec"]
    rec_mmss = info["director_recommended_mmss"]
    ext_sec = info["extended_duration_sec"]
    ext_mmss = info["extended_mmss"]
    plates = info["recommended_photo_plates"]

    return [
        InterviewQuestion(
            id="target_duration_sec",
            question=f"1. Target Video Duration & Reading Pacing (🎬 Director Recommends {rec_sec}s / {rec_mmss})",
            options=[
                f"{rec_sec} (Recommended) — 🎬 Director's Cut (~{rec_mmss}): {v_count} videos + ~{plates} photo plates at comfortable 6s caption reading pace",
                f"{ext_sec} — Extended Documentary Cut (~{ext_mmss}): Deep gallery & story immersion with 45+ annotated scenes",
                "180 — Mid-Length 3-Minute Story (~3m 00s): Balanced 4-chapter highlight film",
                "120 — Standard 2-Minute Cut (~2m 00s): Brisk 4-act keepsake",
                "75 — Fast Social Highlight Reel (~1m 15s): Punchy beat-synced montage",
            ],
            default_answer=str(rec_sec),
            is_multi_select=False,
            recommended_options=[str(rec_sec)],
            recommendation_rationale=info["director_duration_rationale"],
        ),
        InterviewQuestion(
            id="narrative_style",
            question=f"2. Story Arc & Chapter Structure {media_note}",
            options=[
                "family_keepsake_4act (Recommended) — 4-Act Documentary Story with 3.5s Cold-Open Teaser Hook, Chapter Banners & Frosted Lower-Third Cards",
                "day_in_the_life_vlog — Chronological Morning-to-Night Travelogue (Breakfast -> Landmarks -> Dinner Finale)",
                "dialogue_story — Narrative A-Roll Driven with Track V2 B-Roll Cutaways & J/L Audio Cuts",
                "upbeat_montage — Fast-Paced Beat-Driven Musical Highlight Montage",
            ],
            default_answer="family_keepsake_4act",
            is_multi_select=False,
            recommended_options=["family_keepsake_4act"],
            recommendation_rationale=(
                "A 4-act structure with a Cold-Open Teaser Hook immediately grabs viewer attention in the first 3.5 seconds "
                "and separates distinct locations with clean chapter banners."
            ),
        ),
        InterviewQuestion(
            id="photo_effects_suite",
            question="3. Premium Photo Presentation Effects Suite (Multi-Select — Pick all styles to choreograph across chapters)",
            options=[
                "anamorphic_lens_breathe (Recommended) — 2.39:1 Widescreen Panavision 2x Elliptical Bokeh Focus Pull + Sapphire-Amber Flare Streak",
                "cinema_shutter_whip (Recommended) — 24fps Film Camera Horizontal 180-Degree Shutter Whip-Pan Deceleration into Tack-Sharp Clarity",
                "golden_projector_burn (Recommended) — 35mm Kodak Film-Splice Warm Amber Edge Light-Burn Bloom + Subtle Highlight Halation",
                "widescreen_diptych_story (Recommended) — 2.39:1 CinemaScope Asymmetric 60/40 Split-Screen Pairing Hero + Harmonious Detail/Companion",
                "noir_chiaroscuro_sweep (Recommended) — Sculptural Diagonal Skylight Shaft Sweeping onto Subject with Velvety Film Tonal Roll-Off",
                "cinema_iris_vignette_pull (Recommended) — 35mm Optical Aperture Iris Opening Smoothly Around Focal Subject with Counter-Pull",
                "quad_cinema_contact_reel (Recommended) — Sleek 2x2 Widescreen Dark Cinema Storyboard Seamlessly Expanding Hero Panel to Full-Bleed",
                "telephoto_rack_dolly (Recommended) — 1.85:1 135mm Telephoto Prime Dolly-In with Creamy Radial Outer Lens Bokeh",
                "cinema_gate_reveal (Recommended) — 35mm Panavision 2.39:1 Velvet Gate Curtain + Native Lower-Letterbox Typography",
                "kinetic_triptych_reveal (Recommended) — Energetic 3-Beat Counter-Directional Vertical Editorial Column Reveal",
                "film_strip_sprocket_glide (Recommended) — Vertical 35mm Kodak Vision3 Cinema Film Strip Gliding Through a Projector Gate",
                "optical_tilt_shift (Recommended) — Zero-Artifact 4x5 Large-Format Scheimpflug Optical Plane-of-Focus Sweep",
                "split_diopter_focus (Recommended) — A24 Split-Diopter 54/46 Wide Context + 2.2x Optical Macro Detail",
                "snapshot_freeze_hud (Recommended) — White Camera Flash Pop into Blurred B&W Backdrop + Tilted Color Snapshot with Live Viewfinder HUD",
                "swiss_monograph_grid (Recommended) — Taschen / Mack Books 64/36 Swiss Architectural Spread + Live Synchronized Macro Detail Inset",
                "editorial_bookspread (Recommended) — Photorealistic 3D Linen-Bound Hardcover Coffee-Table Album on Oiled Walnut Desk",
                "analog_projector_slide (Recommended) — 35mm Leica Slide Optically Projected onto Warm Textured Plaster Wall with Focus Lock & Dust Motes",
                "film_contact_loupe_3d (Recommended) — 3D Angled 5000K Backlit Darkroom Lightbox with 120 Film Strip & Gliding Convex Brass Optical Loupe",
                "coverflow_stage_3d (Recommended) — Iconic 3D Cover Flow Gallery on Dark Reflective Obsidian Stage with Flanking Angled Wings",
                "carousel_ring_3d (Recommended) — 3D Circular Orbital Gallery Ring with Smooth Rear Depth Dimming & Optical DOF",
                "helix_spiral_3d (Recommended) — 3D Helical Spiral Photo Tower with Vertical Camera Climb & Creamy Bokeh Depth",
                "depth_cloud_flythrough_3d (Recommended) — 3D Z-Depth Floating Rounded Card Cloud with Smooth Optical Rack-Focus Flythrough",
                "photo_wall_swoop_3d (Recommended) — 4x3 White-Bordered Gallery Photo Wall on Oiled Walnut Planks with 3D Camera Swoop",
                "hexagon_mosaic_gallery (Recommended) — Matte Warm Cotton-Paper Hexagonal Honeycomb Mosaic with Sequential Photo Reveal",
                "concentric_iris_mask (Recommended) — Expanding Concentric Circular Iris Rings with Crisp Hairline Dividers & Differential Scale",
                "diagonal_slice_parallax (Recommended) — 42-Degree Diagonal Multi-Panel Editorial Slice Parallax Sliding Cleanly into Alignment",
                "gallery_wall_triptych (Recommended) — Tate Modern Museum Hanging-Wall Trio with 3 Directional Overhead Track-Light Cones",
                "archival_lightbox_strip (Recommended) — Backlit 120 Medium-Format Positive Film Strip on 5000K Obsidian Darkroom Light Table",
                "darkroom_developer_reveal (Recommended) — Silver-Gelatin Darkroom Emergence Transitioning into Radial Living Color Bloom",
                "prism_glass_refraction (Recommended) — Handheld Crystal Prism Subtle Outer-Edge Optical Refraction Bevel (Center 80% Sharp)",
                "venetian_sunbeam_pan (Recommended) — Golden-Hour Diagonal Slatted Architectural Sunbeams + Floating Sunlit Dust Motes",
                "vintage_postcard_deck (Recommended) — Tactile European Linen Travel Postcards Gliding Apart with Margin Postmark",
                "accordion_leporello_fold (Recommended) — 3-Panel 3D Japanese/Swiss Concertina Leporello Folding Photo Book Unfold",
                "museum_acrylic_float (Recommended) — Frameless Diasec Gallery Acrylic Float Mount with Brass Standoffs & Moving Cast Shadow",
                "passepartout_shadowbox (Recommended) — Museum Cotton-Rag Shadow-Box with 45-Degree Mat Bevel & Recessed Inner Motion",
                "kinfolk_linen_folio (Recommended) — Kinfolk / Mack Books Asymmetric 58/42 Linen Monograph Spread & Serif Folio",
                "panoramic_frieze_scroll (Recommended) — Continuous Horizontal Gallery Frieze Glide Across Matted Exhibition Prints",
                "atelier_layered_duo (Recommended) — Asymmetric Orthogonal Layered Prints with Soft Ambient-Occlusion Parallax",
                "leica_frame_finder (Recommended) — Illuminated Rangefinder Brightline Corner Framelines & M11 Exposure Readout",
                "parallax_gallery (Recommended) — Calmed 2.5D Museum Float Double Archival Matte Frame",
                "floating_tilt_plate (Recommended) — True 3D Perspective Homography Double-Matted Museum Plate with Soft Shadow",
                "glassmorphic_pedestal (Recommended) — Frosted Crystal Museum Acrylic Vitrine Card with Live Backdrop Blur",
                "contact_sheet_zoom (Recommended) — Magnum 3x2 Darkroom Contact Sheet Proof -> Eased Push-In onto Hero Frame",
                "medium_format_slide (Recommended) — Hasselblad 120 Transparency Slide Mount with V-Notches & Archival Rebate Stamp",
                "criterion_atelier_split (Recommended) — Criterion / Kinfolk 3-Viewport Asymmetric Bento Exhibition Grid",
                "triptych_cinematic (Recommended) — 3-Panel Staggered Storyboard Triptych (Culinary Courses & Architectural Sequences)",
                "polaroid_scrapbook (Recommended) — Tilted Vintage Instant-Film Polaroid Stack (Candid Selfies, Café & Keepsakes)",
                "curator_loupe (Recommended) — 1.65x Optical Magnifying Glass Spotlight (Architectural Carvings, Menus & Artworks)",
                "diptych_frame (Recommended) — Side-by-Side Vertical Portrait Diptych Split-Screen",
                "full_bleed — Full-Screen 16:9 Crop with Classic Ken Burns Pan/Zoom",
            ],
            default_answer=(
                "anamorphic_lens_breathe,cinema_shutter_whip,golden_projector_burn,widescreen_diptych_story,"
                "noir_chiaroscuro_sweep,cinema_iris_vignette_pull,quad_cinema_contact_reel,telephoto_rack_dolly,"
                "cinema_gate_reveal,kinetic_triptych_reveal,film_strip_sprocket_glide,optical_tilt_shift,"
                "split_diopter_focus,snapshot_freeze_hud,swiss_monograph_grid,editorial_bookspread,"
                "analog_projector_slide,film_contact_loupe_3d,coverflow_stage_3d,carousel_ring_3d,"
                "helix_spiral_3d,depth_cloud_flythrough_3d,photo_wall_swoop_3d,hexagon_mosaic_gallery,"
                "concentric_iris_mask,diagonal_slice_parallax,gallery_wall_triptych,archival_lightbox_strip,"
                "darkroom_developer_reveal,prism_glass_refraction,venetian_sunbeam_pan,vintage_postcard_deck,"
                "accordion_leporello_fold,museum_acrylic_float,passepartout_shadowbox,kinfolk_linen_folio,"
                "panoramic_frieze_scroll,atelier_layered_duo,leica_frame_finder,parallax_gallery,"
                "floating_tilt_plate,glassmorphic_pedestal,contact_sheet_zoom,medium_format_slide,"
                "criterion_atelier_split,triptych_cinematic,polaroid_scrapbook,curator_loupe,diptych_frame"
            ),
            is_multi_select=True,
            recommended_options=[
                "anamorphic_lens_breathe",
                "cinema_shutter_whip",
                "golden_projector_burn",
                "widescreen_diptych_story",
                "noir_chiaroscuro_sweep",
                "cinema_iris_vignette_pull",
                "quad_cinema_contact_reel",
                "telephoto_rack_dolly",
                "cinema_gate_reveal",
                "kinetic_triptych_reveal",
                "film_strip_sprocket_glide",
                "optical_tilt_shift",
                "split_diopter_focus",
                "snapshot_freeze_hud",
                "swiss_monograph_grid",
                "editorial_bookspread",
                "analog_projector_slide",
                "film_contact_loupe_3d",
                "coverflow_stage_3d",
                "carousel_ring_3d",
                "helix_spiral_3d",
                "depth_cloud_flythrough_3d",
                "photo_wall_swoop_3d",
                "hexagon_mosaic_gallery",
                "concentric_iris_mask",
                "diagonal_slice_parallax",
                "gallery_wall_triptych",
                "archival_lightbox_strip",
                "darkroom_developer_reveal",
                "prism_glass_refraction",
                "venetian_sunbeam_pan",
                "vintage_postcard_deck",
                "accordion_leporello_fold",
                "museum_acrylic_float",
                "passepartout_shadowbox",
                "kinfolk_linen_folio",
                "panoramic_frieze_scroll",
                "atelier_layered_duo",
                "leica_frame_finder",
                "parallax_gallery",
                "floating_tilt_plate",
                "glassmorphic_pedestal",
                "contact_sheet_zoom",
                "medium_format_slide",
                "criterion_atelier_split",
                "triptych_cinematic",
                "polaroid_scrapbook",
                "curator_loupe",
                "diptych_frame",
            ],
            recommendation_rationale=(
                "Combining these exhibition and optical craft modes lets the Photo Curator & VFX Designer match every photograph's geometry "
                "(45-degree beveled museum shadow-boxes, Kinfolk linen monographs, continuous gallery friezes, layered orthogonal duos, "
                "rangefinder brightlines, and clean optical plates) with zero synthetic neural-depth cutout artifacts."
            ),
        ),
        InterviewQuestion(
            id="photo_overlay_finishers",
            question="4. Composable Atmospheric Light & Film Finishers (Multi-Select — Subtle optical polish over photo plates)",
            options=[
                "architectural_window_dapple (Recommended) — Soft Architectural Window-Light & Foliage Gobo Drift Across the Print",
                "golden_light_leak (Recommended) — Warm Amber Optical Sun-Ray Corner Wash (Morning & Golden Hour Shots)",
                "museum_spotlight (Recommended) — Radial Gallery Track-Light Spotlight on Subject Focal Point (Interiors & Artworks)",
                "champagne_bokeh (Recommended) — Softly Drifting Golden Bokeh Orbs (River Cruises, Evening & Bistro Finale)",
                "nostalgic_film_grain (Recommended) — Subtle 35mm Kodak Portra Organic Luminance Grain (Polaroid & Street Keepsakes)",
                "anamorphic_streak (Recommended) — Horizontal Panavision Sapphire-Champagne Specular Streak Across Highlights",
                "prism_chromatic_edge (Recommended) — Subtle Optical Glass Chromatic Dispersion at Outer Periphery (Center Crisp)",
                "velvet_vignette_rembrandt (Recommended) — Directional Chiaroscuro Upper-Left Warm Key Light + Deep Gallery Falloff",
                "fine_art_rag_texture (Recommended) — Cold-Press Cotton-Rag Archival Fine-Art Paper Micro-Relief Finish",
                "halation_bloom_35mm (Recommended) — Authentic Kodak Vision3 / Cinestill Warm Crimson-Amber Highlight Halation Glow",
                "caustic_water_shimmer (Recommended) — Subtle Caribbean / Lakeside Caustic Specular Sun-Ripple Shimmer",
                "none — Clean Unfiltered Digital Master Only",
            ],
            default_answer=(
                "architectural_window_dapple,golden_light_leak,museum_spotlight,champagne_bokeh,"
                "nostalgic_film_grain,anamorphic_streak,prism_chromatic_edge,velvet_vignette_rembrandt,"
                "fine_art_rag_texture,halation_bloom_35mm,caustic_water_shimmer"
            ),
            is_multi_select=True,
            recommended_options=[
                "architectural_window_dapple",
                "golden_light_leak",
                "museum_spotlight",
                "champagne_bokeh",
                "nostalgic_film_grain",
                "anamorphic_streak",
                "prism_chromatic_edge",
                "velvet_vignette_rembrandt",
                "fine_art_rag_texture",
                "halation_bloom_35mm",
                "caustic_water_shimmer",
            ],
            recommendation_rationale=(
                "Blending subtle optical finishers (architectural window dapple, 35mm Vision3 highlight halation, caustic water sun-ripples, "
                "Panavision sapphire streaks, chiaroscuro Rembrandt key lighting, cotton-rag museum paper relief, warm sun leaks, and champagne bokeh) "
                "gives every still frame authentic physical and theatrical depth."
            ),
        ),
        InterviewQuestion(
            id="photo_mode",
            question="5. Primary Anchor Photo Mode (Default fallback when a single mode is used)",
            options=[
                "passepartout_shadowbox (Recommended) — Museum Cotton-Rag Shadow-Box with 45-Degree Mat Bevel & Recessed Inner Motion",
                "kinfolk_linen_folio — Kinfolk / Mack Books Asymmetric 58/42 Linen Monograph Spread",
                "panoramic_frieze_scroll — Continuous Horizontal Gallery Frieze Scroll",
                "atelier_layered_duo — Asymmetric Orthogonal Layered Prints with 2D Parallax",
                "leica_frame_finder — Rangefinder Brightline Corner Framelines",
                "parallax_gallery — Calmed 2.5D Museum Float Matte Frame + Frosted Documentary Card",
                "floating_tilt_plate — True 3D Perspective Homography Orbit Plate",
                "glassmorphic_pedestal — VisionOS Frosted Acrylic Vitrine Card",
                "archival_color_bloom — Silver-Gelatin B&W -> Living Color Bloom",
                "split_diopter_focus — A24 Split-Diopter 54/46 Wide Context + 2.2x Macro Detail",
                "contact_sheet_zoom — Magnum 3x2 Darkroom Contact Sheet Proof Push-In",
                "medium_format_slide — Hasselblad 120 Transparency Slide Mount",
                "criterion_atelier_split — Criterion 3-Viewport Asymmetric Bento Grid",
                "editorial_magazine — Asymmetric 62/38 Luxury Magazine Monograph Spread",
                "polaroid_scrapbook — Vintage Instant-Film Polaroid Scrapbook",
                "cinema_anamorphic — 2.39:1 CinemaScope Widescreen Letterbox",
                "gallery_frame — Classic Floating Gallery Frame",
                "full_bleed — Full-Screen 16:9 Ken Burns",
            ],
            default_answer="parallax_gallery",
            is_multi_select=False,
            recommended_options=["parallax_gallery"],
            recommendation_rationale=(
                "Uses calm 2.5D Museum Parallax as the primary anchor while rotating through your multi-selected effects suite."
            ),
        ),
        InterviewQuestion(
            id="bgm_mood",
            question="6. Royalty-Free Soundtrack & Loudness Mastering (Stage 05 Dedicated BGM Agent)",
            options=[
                "auto_match (Recommended) — Multi-Movement Royalty-Free Suite (Classical Chamber / Acoustic Waltz / Warm Lounge) Mastered to 100% Video Length at -14 LUFS",
                "classical_chamber — Elegant Classical Piano, Harp & Strings Chamber Score",
                "warm_acoustic — Heartwarming Acoustic Guitar & Piano Keepsake Score",
            ],
            default_answer="auto_match",
            is_multi_select=False,
            recommended_options=["auto_match"],
            recommendation_rationale=(
                "For videos over 2.5 minutes, a single track cuts off early or feels monotonous. "
                "The Dedicated BGM Agent chains and crossfades multiple royalty-free movements covering 100% of the runtime at broadcast -14.0 LUFS."
            ),
        ),
        InterviewQuestion(
            id="dialogue_preference",
            question="7. Spoken Camera Dialogue, Captions & Audio Mix",
            options=[
                "keep_full_sentences_with_broll_cutaways (Recommended) — Frosted-Glass Educational Captions + Keep Spoken Sentences + -20dB Nat-Sound",
                "highlights_only — Keep Only Short Candid Quotes + Vibrant Full-Volume BGM",
                "music_mostly — Solo/Silent Travel Mode: Full-Volume -14 LUFS Soundtrack + Educational Frosted Lower-Third Cards (Zero False Ducking)",
            ],
            default_answer="keep_full_sentences_with_broll_cutaways",
            is_multi_select=False,
            recommended_options=["keep_full_sentences_with_broll_cutaways"],
            recommendation_rationale=(
                "Automatically keeps real spoken dialogue with -14dB BGM ducking while ensuring silent educational captions never dip the music volume."
            ),
        ),
        InterviewQuestion(
            id="must_include_topics",
            question="8. Must-Include Chapters & Highlights (Multi-Select — Choose all story beats to feature)",
            options=must_options,
            default_answer=" | ".join(rec_must) if rec_must else prompt_to_use,
            is_multi_select=True,
            recommended_options=rec_must,
            recommendation_rationale=must_rationale,
        ),
    ]


def build_ask_question_tool_payload(questions: list[InterviewQuestion], max_questions: int = 4) -> list[dict[str, Any]]:
    """
    Format top discovery questions into the exact schema required by Antigravity's native `ask_question` tool:
    - `question`: string (with concise Director recommendation context)
    - `options`: list of unnumbered strings with recommended option(s) first, prefixed with '(Recommended) '
    - `is_multi_select`: bool
    """
    priority_ids = ["target_duration_sec", "photo_effects_suite", "bgm_mood", "must_include_topics"]
    by_id = {q.id: q for q in questions}
    ordered = [by_id[qid] for qid in priority_ids if qid in by_id] + [
        q for q in questions if q.id not in priority_ids
    ]

    payload: list[dict[str, Any]] = []
    for q in ordered[:max_questions]:
        clean_q = re.sub(r"^\d+\.\s*", "", q.question).strip()
        if q.recommendation_rationale:
            short_rat = re.split(r"\.(?:\s+|$)", q.recommendation_rationale)[0].strip() + "."
            clean_q = f"{clean_q} — {short_rat}"

        formatted_opts: list[str] = []
        rec_set = set(q.recommended_options or [])
        for opt in q.options:
            code = _extract_option_code(opt)
            is_rec = ("(Recommended" in opt) or (code in rec_set) or (opt in rec_set)
            # Strip inline '(Recommended)' so we can place '(Recommended) ' cleanly at the very front
            stripped = re.sub(r"\s*\(Recommended[^)]*\)", "", opt).strip()
            if is_rec:
                formatted_opts.append(f"(Recommended) {stripped}")
            else:
                formatted_opts.append(stripped)

        payload.append(
            {
                "id": q.id,
                "question": clean_q,
                "options": formatted_opts,
                "is_multi_select": bool(q.is_multi_select),
            }
        )
    return payload


def _resolve_photo_suite_answers(
    q_by_id: dict[str, InterviewQuestion],
    answers: dict[str, str],
) -> tuple[list[str], list[str], list[str], list[str]]:
    """Resolve enabled photo modes, finishers, and Director recommendation defaults."""
    default_fx_suite = (
        q_by_id["photo_effects_suite"].recommended_options
        if "photo_effects_suite" in q_by_id
        else [
            "anamorphic_lens_breathe",
            "cinema_shutter_whip",
            "golden_projector_burn",
            "widescreen_diptych_story",
            "noir_chiaroscuro_sweep",
            "cinema_iris_vignette_pull",
            "quad_cinema_contact_reel",
            "telephoto_rack_dolly",
            "cinema_gate_reveal",
            "kinetic_triptych_reveal",
            "film_strip_sprocket_glide",
            "optical_tilt_shift",
            "split_diopter_focus",
            "snapshot_freeze_hud",
            "swiss_monograph_grid",
            "editorial_bookspread",
            "analog_projector_slide",
            "film_contact_loupe_3d",
            "coverflow_stage_3d",
            "carousel_ring_3d",
            "helix_spiral_3d",
            "depth_cloud_flythrough_3d",
            "photo_wall_swoop_3d",
            "hexagon_mosaic_gallery",
            "concentric_iris_mask",
            "diagonal_slice_parallax",
            "gallery_wall_triptych",
            "archival_lightbox_strip",
            "darkroom_developer_reveal",
            "prism_glass_refraction",
            "venetian_sunbeam_pan",
            "vintage_postcard_deck",
            "accordion_leporello_fold",
            "museum_acrylic_float",
            "passepartout_shadowbox",
            "kinfolk_linen_folio",
            "panoramic_frieze_scroll",
            "atelier_layered_duo",
            "leica_frame_finder",
            "parallax_gallery",
            "floating_tilt_plate",
            "glassmorphic_pedestal",
            "contact_sheet_zoom",
            "medium_format_slide",
            "criterion_atelier_split",
            "diptych_frame",
            "triptych_cinematic",
            "polaroid_scrapbook",
            "curator_loupe",
        ]
    )
    from ..models.schema import DISABLED_PHOTO_MODE_FALLBACKS, RETIRED_PHOTO_MODE_UPGRADES

    raw_modes = _extract_multi_codes(
        answers.get("photo_effects_suite", ""),
        VALID_PHOTO_MODES,
        default_fx_suite,
    )
    enabled_modes: list[str] = []
    for m_c in raw_modes:
        mapped = DISABLED_PHOTO_MODE_FALLBACKS.get(m_c, m_c)
        mapped = RETIRED_PHOTO_MODE_UPGRADES.get(mapped, mapped)
        if mapped not in enabled_modes:
            enabled_modes.append(mapped)
    default_finishers = (
        q_by_id["photo_overlay_finishers"].recommended_options
        if "photo_overlay_finishers" in q_by_id
        else [
            "architectural_window_dapple",
            "golden_light_leak",
            "champagne_bokeh",
            "museum_spotlight",
            "nostalgic_film_grain",
            "anamorphic_streak",
            "prism_chromatic_edge",
            "velvet_vignette_rembrandt",
            "fine_art_rag_texture",
            "halation_bloom_35mm",
            "caustic_water_shimmer",
        ]
    )
    enabled_overlays = _extract_multi_codes(
        answers.get("photo_overlay_finishers", ""),
        VALID_OVERLAY_FX,
        default_finishers,
    )
    return enabled_modes, enabled_overlays, default_fx_suite, default_finishers


def _detect_narration_delivery_mode(
    prompt: str = "",
    interview_answers: Optional[dict[str, Any]] = None,
) -> Literal["visual_editorial_cards", "spoken_voiceover", "none"]:
    """
    Default to luxury visual editorial cards ('visual_editorial_cards') instead of unsolicited
    offline/robotic OS TTS, enabling 'spoken_voiceover' only when explicitly requested.
    """
    answers = interview_answers or {}
    explicit_ans = str(answers.get("narration_delivery_mode") or "").strip().lower()
    if explicit_ans in ("visual_editorial_cards", "spoken_voiceover", "none"):
        return explicit_ans  # type: ignore[return-value]

    low = (prompt or "").lower()
    if any(k in low for k in ("no captions", "no titles", "no on-screen text", "without titles")):
        return "none"

    negated = any(
        k in low
        for k in (
            "no voice",
            "no voiceover",
            "no narration",
            "without voice",
            "no robotic",
            "instead of voice",
            "text instead",
            "titles instead",
            "captions instead",
        )
    )
    requested = any(
        k in low
        for k in (
            "voiceover",
            "voice-over",
            "voice over",
            "spoken narration",
            "voice narration",
            "tts",
            "narrated audio",
            "配音",
            "旁白",
        )
    )
    if requested and not negated:
        return "spoken_voiceover"
    return "visual_editorial_cards"


def _recommend_title_theme(
    info: dict[str, Any],
    narrative_style: str,
    story_arc_mode: str,
    user_prompt: str = "",
) -> tuple[str, str]:
    """Recommend one of the 6 Cinema Title Themes from library balance, arc mode, and prompt tone."""
    prompt_low = (user_prompt or "").lower()
    if any(k in prompt_low for k in ("criterion", "atelier", "museum", "gallery", "fine art", "exhibition")):
        return (
            "criterion_atelier",
            "Matched Criterion Atelier (tall editorial Didone serif + muted brass rules) to museum/exhibition tone.",
        )
    if any(k in prompt_low for k in ("a24", "minimalist", "indie", "stencil", "knockout", "monolith")):
        return (
            "a24_minimal",
            "Matched A24 Minimal (tracked Didone + monospace telemetry + knockout stencil opening) to indie cinema tone.",
        )
    if any(k in prompt_low for k in ("35mm", "archival", "kodak", "analog", "vintage", "retro", "film grain")):
        return (
            "archival_35mm",
            "Matched Archival 35mm (warm sepia amber + typewriter datecodes) to analog keepsake tone.",
        )
    if any(k in prompt_low for k in ("kinfolk", "magazine", "vogue", "editorial spread", "print")):
        return (
            "kinfolk_magazine",
            "Matched Kinfolk Magazine (warm ivory paper plates + classic serif numerals) to print-editorial tone.",
        )
    if any(k in prompt_low for k in ("travelogue", "roadtrip", "expedition", "adventure", "high_energy_reel")):
        return (
            "kinetic_travelogue",
            "Matched Kinetic Travelogue (crisp architectural neo-grotesk + kinetic GPS telemetry ribbons) to travel tone.",
        )
    if any(k in prompt_low for k in ("apple", "visionos", "frosted glass", "glassmorphism", "modern clean")):
        return (
            "apple_tv_glass",
            "Matched Apple TV Glass (clean geometric hierarchy + live Gaussian frosted-glass pills) to modern polish.",
        )

    if story_arc_mode == "thematic_essay":
        return (
            "criterion_atelier",
            "Thematic Essay arc pairs naturally with Criterion Atelier curatorial serif typography and chapter plates.",
        )
    if story_arc_mode == "hero_journey":
        return (
            "a24_minimal",
            "Hero's Journey arc pairs naturally with A24 Minimal knockout opening typography and understated cards.",
        )
    if story_arc_mode == "high_energy_reel" or narrative_style == "upbeat_montage":
        return (
            "kinetic_travelogue",
            "Upbeat montage pacing pairs naturally with Kinetic Travelogue bold neo-grotesk & GPS ribbon graphics.",
        )

    p_count = int(info.get("photo_count", 0) or 0)
    v_count = int(info.get("video_count", 0) or 0)
    if p_count >= max(12, v_count * 3):
        return (
            "kinfolk_magazine",
            "Photo-forward stills collection suits Kinfolk Magazine editorial plates and serif Roman chapter numerals.",
        )
    return (
        "apple_tv_glass",
        "Balanced video + photo documentary suits Apple TV Glass with live frosted-glass refraction and knockout opening.",
    )


def _recommend_color_look(
    info: dict[str, Any],
    narrative_style: str = "family_keepsake_4act",
    story_arc_mode: str = "chronological_cinema",
    user_prompt: str = "",
) -> tuple[str, str]:
    """Recommend one of the curated Stage 42 DI film-stock looks from subject mood, camera mix, and arc."""
    prompt_low = (user_prompt or "").lower()
    if any(k in prompt_low for k in ("fuji", "eterna", "pastel")):
        return "fuji_eterna_soft", "Selected Fuji Eterna 250D for velvety shadows and flattering pastel skin tones."
    if any(k in prompt_low for k in ("coastal", "ocean", "beach", "ektachrome", "marine", "whale")):
        return "pacific_coastal_chrome", "Selected Ektachrome 100D for vibrant ocean blues and crisp coastal daylight."
    if any(k in prompt_low for k in ("museum", "gallery", "exhibition", "fine art", "chiaroscuro")):
        return "museum_chiaroscuro", "Selected Gallery Chiaroscuro for sculpted exhibition lighting and neutral indoor highlights."
    if any(k in prompt_low for k in ("sunset", "golden hour", "desert", "warm glow")):
        return "golden_hour_warmth", "Selected Vision3 Golden Hour for warm amber highlight bloom across late-day scenery."
    if any(k in prompt_low for k in ("twilight", "dusk", "night", "neon", "teal")):
        return "twilight_teal_amber", "Selected Dusk Teal & Amber for atmospheric night shadows with protected skin hues."
    if any(k in prompt_low for k in ("a24", "matte", "indie")):
        return "a24_indie_matte", "Selected Indie A24 Matte for lifted shadow toes and restrained editorial palettes."
    if any(k in prompt_low for k in ("neutral documentary", "arri", "ungraded", "clinical")):
        return "arri_natural_cinema", "Selected ARRI Natural Reveal for true-to-life 10-bit editorial dynamic range."

    p_count = int(info.get("photo_count", 0) or 0)
    if story_arc_mode == "thematic_essay":
        return "museum_chiaroscuro", "Thematic essay pacing pairs naturally with Gallery Chiaroscuro depth and neutral whites."
    if narrative_style == "family_keepsake_4act" or p_count >= 15:
        return (
            "archival_kodak_2383",
            "Family travel documentary mixes varied indoor/outdoor lighting; Kodak 2383 Print gives cohesive warmth and rich shadows while preserving natural skin.",
        )
    return "arri_natural_cinema", "Clean documentary footage benefits from ARRI Natural Reveal balanced roll-off."


def _resolve_title_typography_answers(
    info: dict[str, Any],
    narrative_style: str,
    story_arc_mode: str,
    answers: dict[str, str],
    user_prompt: str = "",
) -> tuple[str, bool, str, str, str, list[str]]:
    """Resolve validated title_theme, burn_in_subtitles, subtitle_style, plus recommendation metadata."""
    rec_theme, rec_rationale = _recommend_title_theme(info, narrative_style, story_arc_mode, user_prompt)
    prompt_low = (user_prompt or "").lower()
    notes: list[str] = []

    raw_theme = _extract_option_code(str(answers.get("title_theme", "")))
    if raw_theme in VALID_TITLE_THEMES:
        title_theme = raw_theme
    else:
        title_theme = rec_theme
        if any(
            k in prompt_low
            for k in ("criterion", "a24", "35mm", "archival", "kinfolk", "travelogue", "apple", "frosted glass")
        ):
            notes.append(f"Title Theme -> {title_theme}")

    raw_burn = str(answers.get("burn_in_subtitles", "")).strip().lower()
    if raw_burn in {"true", "1", "yes", "on", "burn", "hardcode"}:
        burn_in = True
    elif raw_burn in {"false", "0", "no", "off", "sidecar"}:
        burn_in = False
    elif any(
        k in prompt_low
        for k in ("burn in subtitle", "burn-in subtitle", "burned-in subtitle", "hardcode subtitle", "burn subtitles")
    ):
        burn_in = True
        notes.append("Subtitles -> Burn-In + SRT/ASS Sidecars Enabled")
    else:
        burn_in = False

    raw_sub_style = _extract_option_code(str(answers.get("subtitle_style", "")))
    if raw_sub_style in VALID_SUBTITLE_STYLES:
        subtitle_style = raw_sub_style
    elif any(k in prompt_low for k in ("kinetic_word_highlight", "word highlight", "karaoke", "active word")):
        subtitle_style = "kinetic_word_highlight"
        notes.append("Subtitle Preset -> Kinetic Word Highlight")
    elif any(k in prompt_low for k in ("minimal_glass", "minimal glass", "frosted subtitle")):
        subtitle_style = "minimal_glass"
        notes.append("Subtitle Preset -> Minimal Glass")
    elif any(k in prompt_low for k in ("cinema_editorial", "editorial subtitle", "classic subtitle")):
        subtitle_style = "cinema_editorial"
        notes.append("Subtitle Preset -> Cinema Editorial")
    elif title_theme == "apple_tv_glass":
        subtitle_style = "minimal_glass"
    elif title_theme in ("kinetic_travelogue", "a24_minimal"):
        subtitle_style = "kinetic_word_highlight"
    else:
        subtitle_style = "cinema_editorial"

    return title_theme, burn_in, subtitle_style, rec_theme, rec_rationale, notes


def _resolve_travel_map_answers(raw_msg: str, answers: dict[str, Any]) -> tuple[str, str]:
    """Resolve CreativeBrief.travel_map_mode and travel_map_style from client prompt & intake answers."""
    from ..models.schema import VALID_TRAVEL_MAP_MODES, VALID_TRAVEL_MAP_STYLES

    raw_mode = str(answers.get("travel_map_mode") or "").strip().lower()
    raw_style = str(answers.get("travel_map_style") or "").strip().lower()
    msg_low = (raw_msg or "").lower()

    if raw_mode in VALID_TRAVEL_MAP_MODES:
        tm_mode = raw_mode
    elif any(k in msg_low for k in ("no travel map", "no map", "disable map", "skip map", "without travel map")):
        tm_mode = "off"
    elif any(k in msg_low for k in ("hybrid map", "flyover and pip", "flyover + pip")):
        tm_mode = "hybrid"
    elif any(k in msg_low for k in ("pip map", "picture-in-picture map", "picture in picture map", "corner map")):
        tm_mode = "picture_in_picture"
    elif any(k in msg_low for k in ("flyover", "route map", "travel map", "expedition map", "journey map", "animated map")):
        tm_mode = "flyover_interlude"
    else:
        tm_mode = "auto"

    if raw_style in VALID_TRAVEL_MAP_STYLES:
        tm_style = raw_style
    elif any(k in msg_low for k in ("parchment", "archival map", "vintage map", "expedition atlas")):
        tm_style = "archival_expedition_parchment"
    elif any(k in msg_low for k in ("aerial relief", "topographic relief", "relief map", "terrain map")):
        tm_style = "aerial_relief_hybrid"
    elif any(k in msg_low for k in ("kinfolk map", "minimal monograph map", "minimalist map")):
        tm_style = "kinfolk_minimal_monograph"
    elif any(k in msg_low for k in ("vox", "midnight atlas", "midnight map")):
        tm_style = "midnight_vox_atlas"
    else:
        tm_style = "auto"

    return tm_mode, tm_style


def refine_intake_interactively(
    media_dir: str | Path,
    user_message: str = "",
    interview_answers: Optional[dict[str, str]] = None,
    chat_history: Optional[list[dict[str, str]]] = None,
) -> dict[str, Any]:
    """Run Client Intake Agent + Executive Director consultation live as the user types or chats in Step 2."""
    info = inspect_media_library(media_dir)
    answers = dict(interview_answers or {})
    raw_msg = (user_message or "").strip() or info["default_prompt"]
    msg_low = raw_msg.lower()

    dur_rec = compute_director_duration_recommendation(info, raw_msg)
    rec_sec = dur_rec["director_recommended_duration_sec"]
    ext_sec = dur_rec["extended_duration_sec"]
    questions = generate_intake_questions(media_dir, raw_msg)
    q_by_id = {q.id: q for q in questions}

    # Detect interactive refinements from user's natural language input
    refinements_applied: list[str] = []

    if any(
        k in msg_low
        for k in [
            "apply all director recommendations",
            "accept all recommendations",
            "use all director recommendations",
        ]
    ):
        for q in questions:
            if q.is_multi_select and q.recommended_options:
                answers[q.id] = ", ".join(q.recommended_options)
            elif q.recommended_options:
                answers[q.id] = q.recommended_options[0]
            else:
                answers[q.id] = _extract_option_code(q.default_answer)
        refinements_applied.append("Applied All Director & Producer Recommendations Across All 8 Questions")

    # 1. Duration & Pacing refinement
    m_min = re.search(r"(\d+(?:\.\d+)?)\s*(?:min|mins|minute|minutes|分钟)", msg_low)
    m_sec = re.search(r"\b(\d{2,3})\s*(?:sec|secs|seconds|s|秒)\b", msg_low)
    if m_min:
        new_dur = max(30, min(600, int(round(float(m_min.group(1)) * 60))))
        answers["target_duration_sec"] = str(new_dur)
        refinements_applied.append(f"Target Duration -> {new_dur}s ({_format_mmss(new_dur)})")
    elif m_sec:
        new_dur = max(30, min(600, int(m_sec.group(1))))
        answers["target_duration_sec"] = str(new_dur)
        refinements_applied.append(f"Target Duration -> {new_dur}s ({_format_mmss(new_dur)})")
    elif any(k in msg_low for k in ["director's recommendation", "director recommendation", "director cut", "director's cut"]):
        answers["target_duration_sec"] = str(rec_sec)
        refinements_applied.append(f"Target Duration -> Director's Recommendation ({rec_sec}s / {_format_mmss(rec_sec)})")
    elif any(k in msg_low for k in ["extended", "longer", "long documentary", "more photos", "3 min", "4 min", "更长"]):
        answers["target_duration_sec"] = str(ext_sec)
        refinements_applied.append(f"Target Duration -> Extended Documentary ({ext_sec}s / {_format_mmss(ext_sec)})")
    elif any(k in msg_low for k in ["short", "fast reel", "punchy", "social reel", "quick"]):
        answers["target_duration_sec"] = "75"
        refinements_applied.append("Target Duration -> Fast Highlight Reel (75s / 1m 15s)")
    elif not answers.get("target_duration_sec"):
        answers["target_duration_sec"] = str(rec_sec)

    # 2. Narrative style & Story Arc Mode refinement
    if "vlog" in msg_low or "chronological" in msg_low:
        answers["narrative_style"] = "day_in_the_life_vlog"
        refinements_applied.append("Story Arc -> Chronological Day-in-the-Life Vlog")
    elif "montage" in msg_low or "fast-paced" in msg_low:
        answers["narrative_style"] = "upbeat_montage"
        refinements_applied.append("Story Arc -> Beat-Driven Highlight Montage")
    elif "dialogue_story" in msg_low or "interview" in msg_low:
        answers["narrative_style"] = "dialogue_story"
        refinements_applied.append("Story Arc -> Dialogue-Driven A-Roll + B-Roll Cutaways")
    elif not answers.get("narrative_style"):
        answers["narrative_style"] = "family_keepsake_4act"

    if any(k in msg_low for k in ["thematic_essay", "thematic essay", "by theme", "thematic"]):
        answers["story_arc_mode"] = "thematic_essay"
        refinements_applied.append("Storyline Mode -> Thematic Essay (Semantic Concept Acts)")
    elif any(k in msg_low for k in ["hero_journey", "hero's journey", "hero journey", "dramatic arc"]):
        answers["story_arc_mode"] = "hero_journey"
        refinements_applied.append("Storyline Mode -> Hero's Journey (5-Stage Dramaturgical Arc)")
    elif any(k in msg_low for k in ["high_energy_reel", "high energy reel", "fast reel", "social reel"]):
        answers["story_arc_mode"] = "high_energy_reel"
        refinements_applied.append("Storyline Mode -> High-Energy Beat-Drop Reel")
    elif not answers.get("story_arc_mode"):
        answers["story_arc_mode"] = (
            "high_energy_reel"
            if answers.get("narrative_style") == "upbeat_montage"
            else "chronological_cinema"
        )

    # 3. Primary Photo mode & Multi-Select Photo Effects Suite refinement
    if "passepartout" in msg_low or "shadowbox" in msg_low or "shadow box" in msg_low:
        answers["photo_mode"] = "passepartout_shadowbox"
        refinements_applied.append("Primary Photo Mode -> Museum Cotton-Rag Shadow-Box")
    elif "kinfolk" in msg_low or "linen folio" in msg_low or "monograph" in msg_low:
        answers["photo_mode"] = "kinfolk_linen_folio"
        refinements_applied.append("Primary Photo Mode -> Kinfolk / Mack Books Linen Folio Spread")
    elif "frieze" in msg_low or "panoramic_frieze" in msg_low:
        answers["photo_mode"] = "panoramic_frieze_scroll"
        refinements_applied.append("Primary Photo Mode -> Continuous Gallery Frieze Scroll")
    elif "layered_duo" in msg_low or "atelier_layered" in msg_low or "layered duo" in msg_low:
        answers["photo_mode"] = "atelier_layered_duo"
        refinements_applied.append("Primary Photo Mode -> Asymmetric Orthogonal Layered Prints")
    elif "leica" in msg_low or "frame_finder" in msg_low or "rangefinder" in msg_low:
        answers["photo_mode"] = "leica_frame_finder"
        refinements_applied.append("Primary Photo Mode -> Leica Brightline Frame-Finder")
    elif "full_bleed" in msg_low or "full screen" in msg_low or "full-bleed" in msg_low:
        answers["photo_mode"] = "full_bleed"
        refinements_applied.append("Primary Photo Mode -> Full-Bleed 16:9 Ken Burns")
    elif "split_diopter" in msg_low or "split diopter" in msg_low or "diopter" in msg_low:
        answers["photo_mode"] = "split_diopter_focus"
        refinements_applied.append("Primary Photo Mode -> A24 Split-Diopter Macro + Context Split")
    elif "contact_sheet" in msg_low or "contact sheet" in msg_low:
        answers["photo_mode"] = "contact_sheet_zoom"
        refinements_applied.append("Primary Photo Mode -> Magnum 3x2 Darkroom Contact Sheet Push-In")
    elif "glassmorphic" in msg_low or "acrylic" in msg_low or "vitrine" in msg_low:
        answers["photo_mode"] = "glassmorphic_pedestal"
        refinements_applied.append("Primary Photo Mode -> VisionOS Frosted Glassmorphic Vitrine")
    elif "medium_format" in msg_low or "medium format" in msg_low or "hasselblad" in msg_low or "120 slide" in msg_low:
        answers["photo_mode"] = "medium_format_slide"
        refinements_applied.append("Primary Photo Mode -> Hasselblad 120 Medium-Format Transparency Slide")
    elif "floating_tilt" in msg_low or "3d tilt" in msg_low or "perspective orbit" in msg_low:
        answers["photo_mode"] = "floating_tilt_plate"
        refinements_applied.append("Primary Photo Mode -> 3D Projective Perspective Orbit Plate")
    elif "criterion" in msg_low or "atelier" in msg_low or "bento" in msg_low:
        answers["photo_mode"] = "criterion_atelier_split"
        refinements_applied.append("Primary Photo Mode -> Criterion 3-Viewport Bento Exhibition Grid")
    elif "3d depth" in msg_low or "cinematic_depth_3d" in msg_low:
        answers["photo_mode"] = "floating_tilt_plate"
        refinements_applied.append("Primary Photo Mode -> 3D Projective Perspective Orbit Plate")
    elif "editorial_magazine" in msg_low or "editorial magazine" in msg_low:
        answers["photo_mode"] = "editorial_magazine"
        refinements_applied.append("Primary Photo Mode -> Vogue/Kinfolk Editorial Spread")
    elif "polaroid" in msg_low or "scrapbook" in msg_low:
        answers["photo_mode"] = "polaroid_scrapbook"
        refinements_applied.append("Primary Photo Mode -> Vintage Polaroid Instant Print")
    elif "curator_loupe" in msg_low or "loupe" in msg_low:
        answers["photo_mode"] = "curator_loupe"
        refinements_applied.append("Primary Photo Mode -> Curator Magnifying Loupe")
    elif "parallax" in msg_low or "diptych" in msg_low or "museum" in msg_low or "plaque" in msg_low:
        answers["photo_mode"] = "parallax_gallery"
        refinements_applied.append("Primary Photo Mode -> 2.5D Parallax + Museum Matte + Diptych Split-Screen")
    elif not answers.get("photo_mode"):
        answers["photo_mode"] = _extract_option_code(q_by_id["photo_mode"].default_answer) if "photo_mode" in q_by_id else "parallax_gallery"

    enabled_modes, enabled_overlays, default_fx_suite, default_finishers = _resolve_photo_suite_answers(q_by_id, answers)
    answers["photo_effects_suite"] = ", ".join(enabled_modes)
    answers["photo_overlay_finishers"] = ", ".join(enabled_overlays)

    # 4. BGM mood refinement
    if any(k in msg_low for k in ["classical", "satie", "piano", "impressionist", "chamber", "orchestral"]):
        answers["bgm_mood"] = "classical_chamber"
        refinements_applied.append("Soundtrack -> Classical Chamber Piano & Strings")
    elif any(k in msg_low for k in ["acoustic", "guitar", "warm", "folk"]):
        answers["bgm_mood"] = "warm_acoustic"
        refinements_applied.append("Soundtrack -> Heartwarming Acoustic Guitar & Piano")
    elif not answers.get("bgm_mood"):
        answers["bgm_mood"] = "auto_match"

    # 5. Dialogue preference
    if "music only" in msg_low or "no dialogue" in msg_low or "mute speech" in msg_low:
        answers["dialogue_preference"] = "music_mostly"
        refinements_applied.append("Dialogue Mix -> Music-Focused (-20dB Ambient Nat-Sound)")
    elif not answers.get("dialogue_preference"):
        answers["dialogue_preference"] = "keep_full_sentences_with_broll_cutaways"

    # 6. Synthesize updated must_include_topics & draft CreativeBrief
    try:
        chosen_dur = float(_extract_option_code(str(answers.get("target_duration_sec", rec_sec))))
    except ValueError:
        chosen_dur = float(rec_sec)
    chosen_dur = max(30.0, min(600.0, chosen_dur))

    raw_must = answers.get("must_include_topics") or raw_msg
    cleaned_must_raw = re.sub(r"\(Recommended[^)]*\)", "", raw_must)
    must_topics = [
        p.strip()
        for p in re.split(r"[,;|•\n]+|\band\b|\bplus\b|\bwith\b", cleaned_must_raw)
        if len(p.strip()) > 3
    ][:10]
    if not must_topics:
        must_topics = ["Iconic Landmarks", "Family Portraits", "Candid Spoken Moments", "Cinematic B-Roll"]

    # Estimate how many curated photos will be included at chosen_dur
    est_video_sec = min(info["video_count"] * 11.5, 180.0)
    est_photo_plates = min(
        max(8, info["photo_count"]),
        max(10, min(60, int(round(max(18.0, chosen_dur - est_video_sec) / 3.3)))),
    )

    primary_photo_mode = _extract_option_code(str(answers["photo_mode"]))
    if primary_photo_mode not in VALID_PHOTO_MODES:
        primary_photo_mode = "parallax_gallery"

    story_arc_mode = _extract_option_code(str(answers.get("story_arc_mode", "chronological_cinema")))
    if story_arc_mode not in {
        "chronological_cinema",
        "hero_journey",
        "thematic_essay",
        "high_energy_reel",
    }:
        story_arc_mode = "chronological_cinema"

    narrative_style_code = _extract_option_code(str(answers["narrative_style"]))
    title_theme, burn_in_subtitles, subtitle_style, rec_theme, theme_rationale, typo_notes = (
        _resolve_title_typography_answers(info, narrative_style_code, story_arc_mode, answers, raw_msg)
    )
    rec_color_look, color_look_rationale = _recommend_color_look(info, narrative_style_code, story_arc_mode, raw_msg)
    raw_color_choice = _extract_option_code(str(answers.get("color_grade_look", "")))
    chosen_color_look = raw_color_choice if raw_color_choice in VALID_FILM_STOCK_LOOKS else rec_color_look
    refinements_applied.extend(typo_notes)
    answers["title_theme"] = title_theme
    answers["burn_in_subtitles"] = "true" if burn_in_subtitles else "false"
    answers["subtitle_style"] = subtitle_style

    director_recommendations_summary = {
        "recommended_duration_sec": rec_sec,
        "recommended_duration_mmss": dur_rec["director_recommended_mmss"],
        "duration_rationale": dur_rec["director_duration_rationale"],
        "recommended_photo_modes": default_fx_suite,
        "recommended_overlay_fx": default_finishers,
        "recommended_title_theme": rec_theme,
        "title_theme_rationale": theme_rationale,
        "recommended_subtitle_style": subtitle_style,
        "recommended_color_look": rec_color_look,
        "color_look_rationale": color_look_rationale,
        "question_recommendations": {
            q.id: {
                "is_multi_select": q.is_multi_select,
                "recommended_options": q.recommended_options,
                "rationale": q.recommendation_rationale,
            }
            for q in questions
        },
    }

    tm_mode, tm_style = _resolve_travel_map_answers(raw_msg, answers)
    project_title = info["display_title"].replace(" ", "_")
    draft_brief = CreativeBrief(
        project_title=project_title,
        raw_user_prompt=raw_msg,
        narrative_style=narrative_style_code,  # type: ignore[arg-type]
        story_arc_mode=story_arc_mode,  # type: ignore[arg-type]
        tone="warm_joyful",
        target_duration_sec=chosen_dur,
        must_include_topics=must_topics,
        avoid_topics=["blurry pocket shots", "duplicate photo bursts", "long static dead air"],
        dialogue_preference=_extract_option_code(str(answers["dialogue_preference"])),  # type: ignore[arg-type]
        bilingual_overlay_captions=True,
        photo_mode=primary_photo_mode,  # type: ignore[arg-type]
        enabled_photo_modes=enabled_modes,  # type: ignore[arg-type]
        enabled_overlay_fx=enabled_overlays,  # type: ignore[arg-type]
        title_theme=title_theme,  # type: ignore[arg-type]
        travel_map_mode=tm_mode,  # type: ignore[arg-type]
        travel_map_style=tm_style,  # type: ignore[arg-type]
        color_grade_look=chosen_color_look,  # type: ignore[arg-type]
        burn_in_subtitles=burn_in_subtitles,
        subtitle_style=subtitle_style,  # type: ignore[arg-type]
        max_broll_duration_sec=3.5 if chosen_dur <= 75 else 4.5,
        max_consecutive_same_subject=3,
        nat_sound_db=-20.0,
        music_duck_db=-14.0,
        narration_delivery_mode=_detect_narration_delivery_mode(raw_msg, answers),
        director_recommendations=director_recommendations_summary,
    )

    chosen_mmss = _format_mmss(chosen_dur)
    changes_badge = (
        f"Applied refinements: {' • '.join(refinements_applied)}. "
        if refinements_applied
        else "Analyzed your story vision against the media library. "
    )

    agent_reply = (
        f"📋 **Client Intake Producer (`client_intake`)**: {changes_badge}"
        f"I've structured **`{draft_brief.project_title}`** as a `{draft_brief.narrative_style}` cut targeting "
        f"**{int(chosen_dur)}s ({chosen_mmss})**. I locked in **{len(must_topics)} must-have story beats** "
        f"({', '.join(must_topics[:4])}{'...' if len(must_topics) > 4 else ''}), enabled **{len(enabled_modes)} photo effects** "
        f"(`{', '.join(enabled_modes[:4])}{'...' if len(enabled_modes) > 4 else ''}`) with **{len(enabled_overlays)} atmospheric finishers**, "
        f"and budgeted **~{est_photo_plates} curated high-taste photo plates** plus **{info['video_count']} video clips**."
    )

    director_note = (
        f"🎬 **Executive Director (`production_director`)**: {dur_rec['director_duration_rationale']} "
        f"At your current target of **{int(chosen_dur)}s ({chosen_mmss})**, I will instruct `photo_curator` to select "
        f"**~{est_photo_plates} top-scoring images** (filtering out burst duplicates from {info['photo_count']} raw photos), "
        f"rotate across your **{len(enabled_modes)} active photo treatments** (`{', '.join(enabled_modes[:4])}`), and direct `music_supervisor` to lay down a "
        f"`{_extract_option_code(str(answers.get('bgm_mood', 'auto_match')))}` score with -14dB dialogue ducking."
    )

    suggested_chips = [
        "✨ Apply All Director Recommendations",
        f"🎬 Use Director's Recommended Length ({rec_sec}s / {dur_rec['director_recommended_mmss']})",
        f"📽️ Make it an Extended Documentary Cut ({ext_sec}s / {dur_rec['extended_mmss']})",
        "🗣️ Keep all candid spoken dialogue with B-roll cutaways",
        "🖼️ Enable Split-Diopter + Contact Sheet Zoom + Glassmorphic Vitrine + 3D Tilt + Medium Format",
    ]

    return {
        "agent_reply": agent_reply,
        "director_note": director_note,
        "refinements_applied": refinements_applied,
        "updated_answers": answers,
        "draft_brief": draft_brief.model_dump(mode="json"),
        "estimated_photo_plates": est_photo_plates,
        "duration_recommendation": dur_rec,
        "suggested_chips": suggested_chips,
        "ask_question_payload": build_ask_question_tool_payload(questions),
    }


@register_agent
class ClientIntakeAgent(BaseEditingAgent):
    """Agent 0: Interviews the client (or synthesizes prompt + answers) into creative_brief.json."""

    role_id = "client_intake"
    display_name = "0. Client Intake & Brief Producer"
    stage_order = 0
    description = "Interviews the client on story arc, tone, must-haves, and pacing to produce creative_brief.json."
    enabled_by_default = True
    requires_artifacts = []
    produces_artifacts = ["creative_brief.json"]
    skill_reference_file = "00_client_intake_agent.md"

    def run(self, blackboard: PipelineBlackboard) -> dict[str, Any]:
        lib_info = inspect_media_library(blackboard.media_dir)
        rec_default_dur = str(lib_info["director_recommended_duration_sec"])
        blackboard.emit_activity(
            self.role_id,
            f"Scanning library ({lib_info['video_count']} videos, {lib_info['photo_count']} photos) & consulting Director duration target",
            detail=lib_info["director_duration_rationale"],
        )
        questions = generate_intake_questions(blackboard.media_dir, blackboard.user_prompt)
        q_by_id = {q.id: q for q in questions}
        answers = blackboard.interview_answers

        def _clean_choice(key: str, default: str) -> str:
            raw = answers.get(key, default).strip()
            return _extract_option_code(raw) if raw else default

        narrative_style = _clean_choice("narrative_style", "family_keepsake_4act")
        if narrative_style not in {
            "family_keepsake_4act",
            "day_in_the_life_vlog",
            "upbeat_montage",
            "dialogue_story",
        }:
            narrative_style = "family_keepsake_4act"

        prompt_low = (blackboard.user_prompt or "").lower()
        default_arc_mode = "chronological_cinema"
        if any(k in prompt_low for k in ["thematic_essay", "thematic essay", "by theme"]):
            default_arc_mode = "thematic_essay"
        elif any(k in prompt_low for k in ["hero_journey", "hero's journey", "hero journey"]):
            default_arc_mode = "hero_journey"
        elif any(k in prompt_low for k in ["high_energy_reel", "high energy reel"]) or narrative_style == "upbeat_montage":
            default_arc_mode = "high_energy_reel"

        story_arc_mode = _clean_choice("story_arc_mode", default_arc_mode)
        if story_arc_mode not in {
            "chronological_cinema",
            "hero_journey",
            "thematic_essay",
            "high_energy_reel",
        }:
            story_arc_mode = default_arc_mode

        dialogue_pref = _clean_choice("dialogue_preference", "keep_full_sentences_with_broll_cutaways")
        if dialogue_pref not in {
            "keep_full_sentences_with_broll_cutaways",
            "highlights_only",
            "music_mostly",
        }:
            dialogue_pref = "keep_full_sentences_with_broll_cutaways"

        default_primary_mode = _extract_option_code(q_by_id["photo_mode"].default_answer) if "photo_mode" in q_by_id else "parallax_gallery"
        photo_mode = _clean_choice("photo_mode", default_primary_mode)
        if photo_mode not in VALID_PHOTO_MODES:
            photo_mode = "parallax_gallery"

        enabled_modes, enabled_overlays, default_fx_suite, default_finishers = _resolve_photo_suite_answers(q_by_id, answers)

        try:
            target_dur = float(_clean_choice("target_duration_sec", rec_default_dur))
        except ValueError:
            target_dur = float(rec_default_dur)
        target_dur = max(30.0, min(600.0, target_dur))

        # Extract must-include topics from user_prompt and multi-select answers
        raw_must = answers.get("must_include_topics") or blackboard.user_prompt
        must_topics: list[str] = []
        if raw_must:
            cleaned_must = re.sub(r"\(Recommended[^)]*\)", "", raw_must)
            parts = [p.strip() for p in re.split(r"[,;|•\n]+|\band\b", cleaned_must) if len(p.strip()) > 2]
            must_topics = parts[:10]
        if not must_topics:
            must_topics = [
                "opening establishing shots",
                "spoken dialogue & candid reactions",
                "signature landmarks & details",
                "closing finale",
            ]

        # Derive project title mechanically from user_prompt or media folder slug (and refine via AI Agent below)
        folder_slug = re.sub(r"[^a-zA-Z0-9\u4e00-\u9fff_-]", "_", blackboard.media_dir.name or "Featured_Story").strip("_")
        project_title = folder_slug or "Featured_Story"
        if blackboard.user_prompt.strip():
            words = re.sub(r"[^a-zA-Z0-9\u4e00-\u9fff\s_-]", "", blackboard.user_prompt).split()
            if words:
                project_title = "_".join(words[:5])

        qa_records = [
            {
                "id": q.id,
                "question": q.question,
                "answer": answers.get(q.id, q.default_answer),
                "is_multi_select": q.is_multi_select,
                "recommended_options": q.recommended_options,
                "recommendation_rationale": q.recommendation_rationale,
            }
            for q in questions
        ]

        title_theme, burn_in_subtitles, subtitle_style, rec_theme, theme_rationale, _ = (
            _resolve_title_typography_answers(
                lib_info,
                narrative_style,
                story_arc_mode,
                answers,
                blackboard.user_prompt,
            )
        )

        director_recommendations_summary = {
            "recommended_duration_sec": lib_info["director_recommended_duration_sec"],
            "recommended_duration_mmss": lib_info["director_recommended_mmss"],
            "duration_rationale": lib_info["director_duration_rationale"],
            "recommended_photo_modes": default_fx_suite,
            "recommended_overlay_fx": default_finishers,
            "recommended_title_theme": rec_theme,
            "title_theme_rationale": theme_rationale,
            "recommended_subtitle_style": subtitle_style,
            "question_recommendations": {
                q.id: {
                    "is_multi_select": q.is_multi_select,
                    "recommended_options": q.recommended_options,
                    "rationale": q.recommendation_rationale,
                }
                for q in questions
            },
        }

        tm_mode, tm_style = _resolve_travel_map_answers(blackboard.user_prompt, answers)
        brief = CreativeBrief(
            project_title=project_title,
            raw_user_prompt=blackboard.user_prompt,
            narrative_style=narrative_style,  # type: ignore[arg-type]
            story_arc_mode=story_arc_mode,  # type: ignore[arg-type]
            tone="warm_joyful",
            target_duration_sec=target_dur,
            must_include_topics=must_topics,
            avoid_topics=["blurry pocket shots", "duplicate photo bursts", "long static dead air"],
            dialogue_preference=dialogue_pref,  # type: ignore[arg-type]
            bilingual_overlay_captions=True,
            photo_mode=photo_mode,  # type: ignore[arg-type]
            enabled_photo_modes=enabled_modes,  # type: ignore[arg-type]
            enabled_overlay_fx=enabled_overlays,  # type: ignore[arg-type]
            title_theme=title_theme,  # type: ignore[arg-type]
            travel_map_mode=tm_mode,  # type: ignore[arg-type]
            travel_map_style=tm_style,  # type: ignore[arg-type]
            burn_in_subtitles=burn_in_subtitles,
            subtitle_style=subtitle_style,  # type: ignore[arg-type]
            max_broll_duration_sec=3.5 if target_dur <= 65 else 4.5,
            max_consecutive_same_subject=3,
            nat_sound_db=-20.0,
            music_duck_db=-14.0,
            enabled_optional_agents=(
                [a.strip() for a in answers.get("enabled_optional_agents", "").split(",") if a.strip()]
            ),
            narration_delivery_mode=_detect_narration_delivery_mode(blackboard.user_prompt, answers),
            interview_qa=qa_records,
            director_recommendations=director_recommendations_summary,
        )

        # Optional Antigravity SDK refinement
        if blackboard.use_antigravity and blackboard.user_prompt:
            ag_resp = self.ask_antigravity_json(
                f"User prompt: {blackboard.user_prompt}\n"
                f"Interview Q&A: {qa_records}\n"
                f"Current CreativeBrief JSON: {brief.model_dump_json()}\n"
                "Refine project_title, tone, and must_include_topics if helpful, returning the full CreativeBrief JSON.",
                timeout_sec=30.0,
            )
            if isinstance(ag_resp, dict):
                try:
                    brief = CreativeBrief.model_validate({**brief.model_dump(), **ag_resp})
                except Exception:
                    pass

        brief_path = blackboard.project_dir / "creative_brief.json"
        brief.to_json_file(brief_path)
        blackboard.creative_brief = brief
        blackboard.emit_activity(
            self.role_id,
            f"Locked CreativeBrief '{brief.project_title}' (target: {int(brief.target_duration_sec)}s / {_format_mmss(brief.target_duration_sec)}, {len(brief.enabled_photo_modes)} photo modes)",
            detail=f"Must-include topics: {', '.join(brief.must_include_topics[:6])} | Photo modes: {', '.join(brief.enabled_photo_modes[:5])}",
        )

        # Coordinate with all downstream agents on the Blackboard Message Bus
        blackboard.send_message(
            sender_role=self.role_id,
            recipient_role="culler",
            message_type="directive",
            subject="Boost client must-have topics & preserve spoken dialogue windows",
            payload={
                "must_include_topics": brief.must_include_topics,
                "dialogue_preference": brief.dialogue_preference,
            },
        )
        blackboard.send_message(
            sender_role=self.role_id,
            recipient_role="photo_curator",
            message_type="directive",
            subject="Apply client-selected multi-choice photo effects & atmospheric finishers",
            payload={
                "photo_mode": brief.photo_mode,
                "enabled_photo_modes": brief.enabled_photo_modes,
                "enabled_overlay_fx": brief.enabled_overlay_fx,
            },
        )
        blackboard.send_message(
            sender_role=self.role_id,
            recipient_role="story_producer",
            message_type="directive",
            subject="Structure chapters according to client narrative style and target duration",
            payload={
                "narrative_style": brief.narrative_style,
                "story_arc_mode": brief.story_arc_mode,
                "target_duration_sec": brief.target_duration_sec,
                "photo_mode": brief.photo_mode,
            },
        )
        blackboard.send_message(
            sender_role=self.role_id,
            recipient_role="showrunner",
            message_type="directive",
            subject="Enforce client pacing caps and verify must-have coverage",
            payload={
                "max_broll_duration_sec": brief.max_broll_duration_sec,
                "max_consecutive_same_subject": brief.max_consecutive_same_subject,
                "must_include_topics": brief.must_include_topics,
            },
        )

        return {
            "creative_brief_path": str(brief_path),
            "project_title": brief.project_title,
            "must_include_topics": brief.must_include_topics,
        }
