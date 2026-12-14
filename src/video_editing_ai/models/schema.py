"""Pydantic schemas for MediaCatalog, EditTimeline, and the Modular Multi-Agent JSON Contracts."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Literal, Optional
import yaml
from pydantic import BaseModel, Field, model_validator

PhotoModeType = Literal[
    "gallery_frame",
    "parallax_gallery",
    "diptych_frame",
    "full_bleed",
    "cinematic_depth_3d",
    "aperture_rack_focus",
    "dolly_zoom_vertigo",
    "archival_color_bloom",
    "triptych_cinematic",
    "polaroid_scrapbook",
    "curator_loupe",
    "editorial_magazine",
    "cinema_anamorphic",
    "contact_sheet_zoom",
    "split_diopter_focus",
    "glassmorphic_pedestal",
    "medium_format_slide",
    "floating_tilt_plate",
    "criterion_atelier_split",
    "links_white_matte",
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
]

PhotoOverlayFxType = Literal[
    "none",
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
    "architectural_window_dapple",
]

PhotoSurfacePaletteType = Literal["auto", "warm_linen", "gallery_white", "obsidian_slate"]

VALID_PHOTO_SURFACE_PALETTES: tuple[str, ...] = (
    "auto",
    "warm_linen",
    "gallery_white",
    "obsidian_slate",
)

DEFAULT_IMMERSIVE_PHOTO_MODES: tuple[str, ...] = (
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
    "diptych_frame",
    "full_bleed",
)


VALID_PHOTO_MODES: tuple[str, ...] = (
    "gallery_frame",
    "parallax_gallery",
    "diptych_frame",
    "full_bleed",
    "cinematic_depth_3d",
    "aperture_rack_focus",
    "dolly_zoom_vertigo",
    "archival_color_bloom",
    "triptych_cinematic",
    "polaroid_scrapbook",
    "curator_loupe",
    "editorial_magazine",
    "cinema_anamorphic",
    "contact_sheet_zoom",
    "split_diopter_focus",
    "glassmorphic_pedestal",
    "medium_format_slide",
    "floating_tilt_plate",
    "criterion_atelier_split",
    "links_white_matte",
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

# Depth-warp photo modes disabled due to unnatural neural-depth cutout/bokeh artifacts
DISABLED_PHOTO_MODES: tuple[str, ...] = (
    "cinematic_depth_3d",
    "aperture_rack_focus",
    "dolly_zoom_vertigo",
)
DISABLED_PHOTO_MODE_FALLBACKS: dict[str, str] = {
    "cinematic_depth_3d": "parallax_gallery",
    "aperture_rack_focus": "optical_tilt_shift",
    "dolly_zoom_vertigo": "cinema_gate_reveal",
}

# C-tier / redundant / synthetic-prop 3D photo modes retired from default AI curation (kept in VALID_PHOTO_MODES for legacy compatibility)
RETIRED_PHOTO_MODES: tuple[str, ...] = (
    "gallery_frame",
    "links_white_matte",
    "editorial_magazine",
    "viewfinder_shutter_snap",
    "archival_color_bloom",
    "cinema_anamorphic",
    "museum_easel_studio",
    "linen_portfolio_box",
    "sunlit_glass_vitrine",
    "darkroom_tray_ripples",
)
RETIRED_PHOTO_MODE_UPGRADES: dict[str, str] = {
    "gallery_frame": "passepartout_shadowbox",
    "links_white_matte": "kinfolk_linen_folio",
    "editorial_magazine": "swiss_monograph_grid",
    "viewfinder_shutter_snap": "snapshot_freeze_hud",
    "archival_color_bloom": "darkroom_developer_reveal",
    "cinema_anamorphic": "anamorphic_lens_breathe",
    "museum_easel_studio": "passepartout_shadowbox",
    "linen_portfolio_box": "editorial_bookspread",
    "sunlit_glass_vitrine": "museum_acrylic_float",
    "darkroom_tray_ripples": "darkroom_developer_reveal",
}

FilmStockLookType = Literal[
    "archival_kodak_2383",
    "fuji_eterna_soft",
    "arri_natural_cinema",
    "pacific_coastal_chrome",
    "golden_hour_warmth",
    "museum_chiaroscuro",
    "twilight_teal_amber",
    "a24_indie_matte",
    "links_nordic_clean",
    "neutral_reference",
]

VALID_FILM_STOCK_LOOKS: tuple[str, ...] = (
    "archival_kodak_2383",
    "fuji_eterna_soft",
    "arri_natural_cinema",
    "pacific_coastal_chrome",
    "golden_hour_warmth",
    "museum_chiaroscuro",
    "twilight_teal_amber",
    "a24_indie_matte",
    "links_nordic_clean",
    "neutral_reference",
)

VALID_PHOTO_OVERLAY_FX: tuple[str, ...] = (
    "none",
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
    "architectural_window_dapple",
)

TitleThemeType = Literal[
    "criterion_atelier",
    "a24_minimal",
    "apple_tv_glass",
    "kinfolk_magazine",
    "archival_35mm",
    "kinetic_travelogue",
    "links_minimal",
]

VALID_TITLE_THEMES: tuple[str, ...] = (
    "criterion_atelier",
    "a24_minimal",
    "apple_tv_glass",
    "kinfolk_magazine",
    "archival_35mm",
    "kinetic_travelogue",
    "links_minimal",
)

TitleStyleType = Literal[
    "opening_card",
    "hero_opening_card",
    "act_banner",
    "lower_third",
    "editorial_caption",
    "dialogue_badge",
    "closing_card",
    "route_map_card",
    "travel_map_pip_card",
    "exif_stamp",
    "knockout_stencil_opening",
    "magazine_chapter_plate",
    "curved_gps_ribbon",
    "credits_colophon_card",
]

VALID_TITLE_STYLES: tuple[str, ...] = (
    "opening_card",
    "hero_opening_card",
    "act_banner",
    "lower_third",
    "editorial_caption",
    "dialogue_badge",
    "closing_card",
    "route_map_card",
    "travel_map_pip_card",
    "exif_stamp",
    "knockout_stencil_opening",
    "magazine_chapter_plate",
    "curved_gps_ribbon",
    "credits_colophon_card",
)

TravelMapStyleType = Literal[
    "auto",
    "midnight_vox_atlas",
    "archival_expedition_parchment",
    "aerial_relief_hybrid",
    "kinfolk_minimal_monograph",
    "google_road_navigator",
    "satellite_hybrid_4k",
]

VALID_TRAVEL_MAP_STYLES: tuple[str, ...] = (
    "auto",
    "midnight_vox_atlas",
    "archival_expedition_parchment",
    "aerial_relief_hybrid",
    "kinfolk_minimal_monograph",
    "google_road_navigator",
    "satellite_hybrid_4k",
)

TravelMapModeType = Literal[
    "auto",
    "flyover_interlude",
    "picture_in_picture",
    "hybrid",
    "off",
]

VALID_TRAVEL_MAP_MODES: tuple[str, ...] = (
    "auto",
    "flyover_interlude",
    "picture_in_picture",
    "hybrid",
    "off",
)

TransportModeType = Literal[
    "auto",
    "flight",
    "train",
    "drive",
    "boat",
    "walk",
]

VALID_TRANSPORT_MODES: tuple[str, ...] = (
    "auto",
    "flight",
    "train",
    "drive",
    "boat",
    "walk",
)

TitleMotionPresetType = Literal[
    "masked_rise",
    "tracking_expand",
    "typewriter_telemetry",
    "stencil_reveal",
    "bezier_route_draw",
    "static",
]

SubtitleStyleType = Literal[
    "cinema_editorial",
    "minimal_glass",
    "kinetic_word_highlight",
]

VALID_SUBTITLE_STYLES: tuple[str, ...] = (
    "cinema_editorial",
    "minimal_glass",
    "kinetic_word_highlight",
)



# ============================================================================
# Step 1: Media Analysis & Annotation Schemas (annotations.yaml)
# ============================================================================


class DialogueSegment(BaseModel):
    """Timestamped spoken dialogue or song lyrics extracted from a video clip."""

    start_time: float = Field(..., description="Start timestamp in seconds within the source video")
    end_time: float = Field(..., description="End timestamp in seconds within the source video")
    speaker: str = Field(default="Speaker", description="Speaker label or role")
    text: str = Field(..., description="Transcribed spoken text or lyrics")
    translation: Optional[str] = Field(default=None, description="Optional English/bilingual translation")
    confidence: float = Field(default=0.9, description="ASR confidence score (0.0 to 1.0)")


class SceneSegment(BaseModel):
    """Timestamped visual scene/shot within a video clip."""

    scene_id: str = Field(..., description="Unique scene identifier within the video")
    start_time: float = Field(..., description="Scene start time in seconds")
    end_time: float = Field(..., description="Scene end time in seconds")
    summary: str = Field(..., description="What is happening visually in this scene")
    visual_tags: list[str] = Field(default_factory=list, description="Visual objects, actions, landmarks")
    camera_motion: str = Field(default="static", description="static, pan, tilt, tracking, handheld")
    emotion: str = Field(default="neutral", description="joyful, excited, calm, nostalgic, energetic, etc.")
    quality_score: float = Field(default=8.0, description="Visual quality & storytelling value (1-10)")
    keyframe_path: Optional[str] = Field(default=None, description="Path to extracted representative JPEG frame")


class VideoAsset(BaseModel):
    """Technical metadata and semantic annotations for a single video file."""

    id: str = Field(..., description="Unique asset ID (e.g., vid_IMG_0219)")
    path: str = Field(..., description="Path to the source video file")
    filename: str = Field(..., description="Base filename")
    duration: float = Field(..., description="Total duration in seconds")
    width: int = Field(default=1920)
    height: int = Field(default=1080)
    fps: float = Field(default=30.0)
    codec: str = Field(default="h264")
    color_primaries: str = Field(default="bt709")
    color_transfer: str = Field(default="bt709", description="e.g., arib-std-b67 (HLG), smpte2084 (PQ), bt709")
    color_space: str = Field(default="bt709")
    pix_fmt: str = Field(default="yuv420p")
    has_audio: bool = Field(default=True)
    integrated_lufs: float = Field(default=-24.0)
    snr_db: float = Field(default=22.0)
    has_diegetic_music: bool = Field(default=False)
    file_hash: str = Field(default="")
    creation_time: Optional[str] = Field(default=None)
    gps_lat: Optional[float] = Field(default=None, description="Decimal latitude extracted from metadata")
    gps_lon: Optional[float] = Field(default=None, description="Decimal longitude extracted from metadata")
    gps_alt: Optional[float] = Field(default=None, description="Optional GPS altitude in meters above sea level")
    color_stats: dict[str, float] = Field(
        default_factory=dict,
        description="Mechanically measured RGB means, luminance percentiles (p05, p50, p95), and estimated Kelvin",
    )
    is_favorite: bool = Field(
        default=False,
        description="True if starred/favorited in Google Photos, Takeout, or EXIF Rating >= 4",
    )
    overall_summary: str = Field(default="", description="High-level summary of the clip and its story value")
    scenes: list[SceneSegment] = Field(default_factory=list)
    dialogues: list[DialogueSegment] = Field(default_factory=list)


class PhotoAsset(BaseModel):
    """Technical metadata and semantic annotations for a single photo file (.HEIC, .JPG, .PNG)."""

    id: str = Field(..., description="Unique asset ID (e.g., img_IMG_0222)")
    path: str = Field(..., description="Path to the original photo file")
    preview_path: Optional[str] = Field(default=None, description="Path to converted RGB JPEG preview")
    filename: str = Field(..., description="Base filename")
    width: int = Field(default=1920)
    height: int = Field(default=1080)
    orientation: Literal["landscape", "portrait", "square"] = Field(default="landscape")
    creation_time: Optional[str] = Field(default=None, description="EXIF timestamp if available")
    camera_make_model: Optional[str] = Field(
        default=None, description="Mechanically extracted EXIF camera make and model (e.g. 'SONY A7C II')"
    )
    exif_summary: Optional[str] = Field(
        default=None, description="Mechanically extracted EXIF exposure summary (focal length, aperture, ISO)"
    )
    gps_lat: Optional[float] = Field(default=None, description="Decimal latitude extracted from EXIF GPSInfo")
    gps_lon: Optional[float] = Field(default=None, description="Decimal longitude extracted from EXIF GPSInfo")
    gps_alt: Optional[float] = Field(default=None, description="Optional GPS altitude in meters above sea level")
    color_stats: dict[str, float] = Field(
        default_factory=dict,
        description="Mechanically measured RGB means, luminance percentiles (p05, p50, p95), and estimated Kelvin",
    )
    caption: str = Field(default="", description="Detailed description of what is in the photo")
    subjects: list[str] = Field(default_factory=list, description="Main people, objects, or landmarks")
    mood: str = Field(default="warm", description="Emotional tone of the photo")
    focal_point: tuple[float, float] = Field(
        default=(0.5, 0.5),
        description="Normalized (x, y) center of interest in [0.0, 1.0] for Ken Burns focus",
    )
    recommended_effect: str = Field(
        default="gallery_ken_burns",
        description="Recommended photo treatment (e.g., gallery_ken_burns, zoom_in, pan_right, zoom_out)",
    )
    quality_score: float = Field(default=8.0, description="Composition & story quality score (1-10)")
    is_favorite: bool = Field(
        default=False,
        description="True if starred/favorited in Google Photos, Takeout, or EXIF Rating >= 4",
    )


class AudioAsset(BaseModel):
    """Background music or standalone voiceover audio asset."""

    id: str
    path: str
    filename: str
    duration: float
    role: Literal["music", "voiceover", "sfx"] = "music"
    description: str = ""


class MediaCatalog(BaseModel):
    """Complete Step 1 output containing all analyzed videos, photos, and audio files."""

    source_directory: str
    created_at: str
    contact_sheet_paths: list[str] = Field(default_factory=list)
    videos: list[VideoAsset] = Field(default_factory=list)
    photos: list[PhotoAsset] = Field(default_factory=list)
    audio_files: list[AudioAsset] = Field(default_factory=list)

    def to_yaml(self, path: str | Path) -> None:
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as f:
            yaml.safe_dump(
                self.model_dump(mode="json"),
                f,
                allow_unicode=True,
                sort_keys=False,
                width=110,
            )

    @classmethod
    def from_yaml(cls, path: str | Path) -> "MediaCatalog":
        with open(path, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f)
        return cls.model_validate(data)


# ============================================================================
# Modular Multi-Agent JSON Contracts
# ============================================================================


class InterviewQuestion(BaseModel):
    """A discovery question generated by Agent 0 (ClientIntakeAgent) for the client."""

    id: str
    question: str
    options: list[str] = Field(default_factory=list)
    default_answer: str = ""
    is_multi_select: bool = Field(
        default=False,
        description="Whether the client can select multiple options simultaneously (checkboxes / multi-choice)",
    )
    recommended_options: list[str] = Field(
        default_factory=list,
        description="Option code(s) recommended by the Intake Agent & Executive Director",
    )
    recommendation_rationale: str = Field(
        default="",
        description="Why the Intake Agent & Executive Director recommend these option(s) for this media library",
    )


class CreativeBrief(BaseModel):
    """Agent 0 Output (creative_brief.json): North-Star client requirements guiding all downstream agents."""

    project_title: str = Field(default="Family_Travel_Vlog")
    raw_user_prompt: str = Field(default="")
    narrative_style: Literal[
        "family_keepsake_4act",
        "day_in_the_life_vlog",
        "upbeat_montage",
        "dialogue_story",
    ] = Field(default="family_keepsake_4act")
    story_arc_mode: Literal[
        "chronological_cinema",
        "hero_journey",
        "thematic_essay",
        "high_energy_reel",
    ] = Field(
        default="chronological_cinema",
        description=(
            "Dramaturgical story structuring mode: 'chronological_cinema' (real-world macro order + Five-Shot intra-chapter grammar), "
            "'hero_journey' (arrival -> discovery -> wonder climax -> warm return), "
            "'thematic_essay' (semantic/visual motif chapters), or 'high_energy_reel' (prosody/chorus peak reel)"
        ),
    )
    tone: Literal["warm_joyful", "energetic_fun", "cinematic_nostalgic", "playful_comedy"] = Field(
        default="warm_joyful"
    )
    target_duration_sec: float = Field(default=110.0, gt=5.0)
    must_include_topics: list[str] = Field(default_factory=list)
    avoid_topics: list[str] = Field(default_factory=lambda: ["blurry pocket shots", "duplicate photo bursts"])
    dialogue_preference: Literal[
        "keep_full_sentences_with_broll_cutaways",
        "highlights_only",
        "music_mostly",
    ] = Field(default="keep_full_sentences_with_broll_cutaways")
    bilingual_overlay_captions: bool = Field(default=True)
    photo_mode: PhotoModeType = Field(
        default="anamorphic_lens_breathe"
    )
    enabled_photo_modes: list[PhotoModeType] = Field(
        default_factory=lambda: [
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
            "diptych_frame",
            "full_bleed",
        ],
        description="Multi-selected photo presentation modes choreographed across chapters (full-screen immersive default)",
    )
    enabled_overlay_fx: list[PhotoOverlayFxType] = Field(
        default_factory=lambda: [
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
        description="Multi-selected atmospheric photo finishers",
    )
    director_recommendations: dict[str, Any] = Field(
        default_factory=dict,
        description="Structured Intake Agent & Executive Director recommendations and rationales",
    )
    max_broll_duration_sec: float = Field(default=4.5, ge=1.5, le=12.0)
    max_consecutive_same_subject: int = Field(default=3, ge=1, le=10)
    nat_sound_db: float = Field(default=-20.0, description="Ambient B-roll natural sound level in dB (-18 to -24)")
    music_duck_db: float = Field(default=-14.0, description="Music attenuation in dB during A-roll dialogue")
    enabled_optional_agents: list[str] = Field(
        default_factory=list,
        description="Optional plugin agent role_ids enabled by the user (e.g., ['vfx_designer', 'color_grader'])",
    )
    enable_color_grading: bool = Field(
        default=False,
        description=(
            "Opt-in flag: DI color grading and film-stock LUTs are disabled by default to preserve "
            "authentic original camera colors; enable only when explicitly requested by the user."
        ),
    )
    cold_open_hook: bool = Field(
        default=True,
        description="Start film with a 3-4s Cold-Open Teaser Hook before the Main Opening Title Card",
    )
    narration_delivery_mode: Literal["visual_editorial_cards", "spoken_voiceover", "none"] = Field(
        default="visual_editorial_cards",
        description=(
            "Default 'visual_editorial_cards' renders documentary story turns as luxury on-screen "
            "editorial typography instead of offline robotic OS TTS; 'spoken_voiceover' synthesizes "
            "spoken audio only when explicitly requested."
        ),
    )
    title_theme: TitleThemeType = Field(
        default="apple_tv_glass",
        description="Art-directed cinema typography & motion theme applied across Track V3 titles",
    )
    burn_in_subtitles: bool = Field(
        default=False,
        description="When True, burns styled ASS subtitles directly into the rendered MP4",
    )
    subtitle_style: SubtitleStyleType = Field(
        default="cinema_editorial",
        description="Subtitle rendering style preset ('cinema_editorial', 'minimal_glass', 'kinetic_word_highlight')",
    )
    travel_map_mode: TravelMapModeType = Field(
        default="auto",
        description=(
            "2.5D Travel Map choreography mode: 'auto' (injects flyover when >=2 geographic stops exist), "
            "'flyover_interlude', 'picture_in_picture', 'hybrid', or 'off'"
        ),
    )
    travel_map_style: TravelMapStyleType = Field(
        default="auto",
        description=(
            "Cinema cartography style: 'auto', 'midnight_vox_atlas', "
            "'archival_expedition_parchment', 'aerial_relief_hybrid', or 'kinfolk_minimal_monograph'"
        ),
    )
    color_grade_look: FilmStockLookType = Field(
        default="archival_kodak_2383",
        description="AI/Director-recommended DI film-stock look spine (Stage 42)",
    )
    interview_qa: list[dict[str, Any]] = Field(default_factory=list)

    def to_json_file(self, path: str | Path) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(self.model_dump(mode="json"), indent=2, ensure_ascii=False), encoding="utf-8")

    @classmethod
    def from_json_file(cls, path: str | Path) -> "CreativeBrief":
        return cls.model_validate(json.loads(Path(path).read_text(encoding="utf-8")))


class WordTimestamp(BaseModel):
    """Word-level or phrase-level timestamp within a video clip."""

    word: str
    start: float
    end: float
    confidence: float = 0.9


class CulledSubClip(BaseModel):
    """A culled sub-clip or photo select in media_index.json produced by Agent 1 (CullerAgent)."""

    subclip_id: str
    source_asset_id: str
    source_path: str
    filename: str
    media_type: Literal["video", "photo"]
    normalized_timestamp: str = Field(..., description="ISO-8601 timestamp normalized across cameras")
    in_tc: float = Field(default=0.0, ge=0.0)
    out_tc: float = Field(default=3.0, gt=0.0)
    golden_in: Optional[float] = Field(
        default=None, description="Recommended 2.0-4.5s golden-window in-point (defaults to in_tc)"
    )
    golden_out: Optional[float] = Field(
        default=None, description="Recommended 2.0-4.5s golden-window out-point (defaults to out_tc)"
    )
    usable_in: Optional[float] = Field(
        default=None, description="Earliest uncorrupted stable trim handle (usable_in <= golden_in)"
    )
    usable_out: Optional[float] = Field(
        default=None, description="Latest uncorrupted stable trim handle (golden_out <= usable_out)"
    )
    duration: float = Field(default=3.0, gt=0.0)
    color_primaries: str = Field(default="bt709")
    color_trc: str = Field(default="bt709")
    color_space: str = Field(default="bt709")
    pix_fmt: str = Field(default="yuv420p")
    integrated_lufs: float = Field(default=-24.0, description="Measured integrated loudness (LUFS)")
    snr_db: float = Field(default=22.0, description="Estimated speech/signal-to-noise ratio in dB")
    has_diegetic_music: bool = Field(
        default=False, description="True if live music, singing, or stage performance is present in clip audio"
    )
    roll_type: Literal["a_roll", "b_roll", "still"] = Field(default="b_roll")
    shot_scale: Literal["wide", "medium", "closeup"] = Field(default="medium")
    camera_movement: Literal["static", "pan_left", "pan_right", "tilt_up", "walk_forward"] = Field(default="static")
    orientation: Literal["landscape", "portrait", "square"] = Field(default="landscape")
    focal_point: tuple[float, float] = Field(default=(0.5, 0.5))
    people_present: list[str] = Field(default_factory=list)
    summary: str = Field(default="")
    spoken_text: str = Field(default="")
    translation: Optional[str] = Field(default=None)
    emotion_score: float = Field(default=8.0, ge=1.0, le=10.0)
    action_peak_tc: float = Field(default=1.5, ge=0.0)
    aesthetic_score: float = Field(default=8.0, ge=1.0, le=10.0)
    is_favorite: bool = Field(
        default=False,
        description="True if starred/favorited in Google Photos, Takeout, or EXIF Rating >= 4",
    )
    brief_match_boost: float = Field(default=0.0, description="Score boost from matching CreativeBrief must-haves")
    annotation_title: Optional[str] = Field(default=None, description="Curated subject/artwork/landmark title")
    annotation_subtitle: Optional[str] = Field(default=None, description="Bilingual curatorial subtitle")
    camera_badge: Optional[str] = Field(default=None, description="Camera & location EXIF badge")
    subject_category: Optional[str] = Field(default=None, description="Curatorial subject category")
    recommended_photo_mode: PhotoModeType = Field(
        default="parallax_gallery",
        description="Curated photo presentation mode (passepartout_shadowbox, kinfolk_linen_folio, panoramic_frieze_scroll, atelier_layered_duo, leica_frame_finder, parallax_gallery, triptych_cinematic, polaroid_scrapbook, curator_loupe, editorial_magazine, cinema_anamorphic, diptych_frame, etc.)",
    )
    overlay_fx: PhotoOverlayFxType = Field(
        default="none",
        description="Optional composable atmospheric finisher (architectural_window_dapple, golden_light_leak, champagne_bokeh, museum_spotlight, nostalgic_film_grain, etc.)",
    )
    surface_palette: PhotoSurfacePaletteType = Field(
        default="auto",
        description="Exhibition surface palette: auto, warm_linen, gallery_white, or obsidian_slate",
    )
    secondary_source_path: Optional[str] = Field(
        default=None, description="Optional paired second photo path for diptych_frame / polaroid_scrapbook / triptych_cinematic layout"
    )
    tertiary_source_path: Optional[str] = Field(
        default=None, description="Optional third photo path for 3-panel triptych_cinematic layout"
    )
    companion_source_paths: list[str] = Field(
        default_factory=list,
        description="Optional additional companion photo paths (up to 8) for multi-card 3D gallery modes",
    )
    recommended_transition: Literal["none", "cut", "crossfade", "dissolve", "fade_black", "dip_to_white"] = Field(
        default="crossfade",
        description="AI-recommended transition style based on narrative and visual continuity",
    )
    recommended_speed: float = Field(
        default=1.0,
        ge=0.25,
        le=2.0,
        description="Playback speed multiplier (e.g. 0.65-0.75 slow-motion damping for brisk camera pans)",
    )
    ai_rationale: str = Field(
        default="",
        description="AI Agent creative rationale for selecting/trimming/styling this clip or photo",
    )
    is_discarded: bool = Field(default=False)
    discard_reason: Optional[str] = Field(default=None)
    stability_score: float = Field(
        default=0.85, ge=0.0, le=1.0, description="Optical-flow camera stability & motion smoothness score (0..1)"
    )
    expression_score: float = Field(
        default=0.5, ge=0.0, le=1.0, description="Human portrait/smile/candid expression salience score (0..1)"
    )
    eye_open_score: float = Field(
        default=1.0, ge=0.0, le=1.0, description="Open-eye vs. blink confidence for detected faces (0..1)"
    )
    prosody_excitement_score: float = Field(
        default=0.3, ge=0.0, le=1.0, description="Acoustic laughter, cheer, or vocal excitement peak score (0..1)"
    )
    is_filler_utterance: bool = Field(
        default=False, description="True if spoken audio is camera-operator logistical filler ('is it recording', etc.)"
    )
    gps_lat: Optional[float] = Field(default=None, description="Optional GPS latitude in decimal degrees")
    gps_lon: Optional[float] = Field(default=None, description="Optional GPS longitude in decimal degrees")
    gps_alt: Optional[float] = Field(default=None, description="Optional GPS altitude in meters above sea level")
    words: list[WordTimestamp] = Field(default_factory=list)

    @model_validator(mode="after")
    def _sync_elastic_handles(self) -> "CulledSubClip":
        if self.golden_in is None:
            self.golden_in = round(max(0.0, float(self.in_tc)), 3)
        if self.golden_out is None:
            self.golden_out = round(max(self.golden_in + 0.1, float(self.out_tc)), 3)
        if self.golden_out <= self.golden_in:
            self.golden_out = round(self.golden_in + max(0.5, float(self.duration)), 3)
        if self.usable_in is None:
            self.usable_in = round(max(0.0, min(self.golden_in, float(self.in_tc))), 3)
        else:
            self.usable_in = round(max(0.0, min(float(self.usable_in), self.golden_in)), 3)
        if self.usable_out is None:
            default_tail = self.golden_out + (2.0 if self.media_type == "photo" else 0.0)
            self.usable_out = round(max(self.golden_out, float(self.out_tc), default_tail), 3)
        else:
            self.usable_out = round(max(float(self.usable_out), self.golden_out), 3)
        return self


class BGMCandidate(BaseModel):
    """A candidate royalty-free / Creative Commons BGM track evaluated by MusicSupervisorAgent."""

    track_id: str
    title: str
    composer_or_artist: str
    genre_mood: str
    license_info: str = "CC0 / Public Domain / Royalty-Free"
    source_url: str = ""
    local_path: str = ""
    tempo_bpm_estimate: float = 96.0
    mood_match_score: float = Field(default=9.0, ge=0.0, le=10.0)
    notes: str = ""


class BGMSelectionReport(BaseModel):
    """Stage 05 Output (bgm_selection.json): Music Supervisor's BGM evaluation & download report."""

    project_title: str
    target_mood_profile: str
    selected_track_path: str
    track_title: str
    composer_or_artist: str
    license_info: str = "CC0 / Public Domain"
    source_url: str = ""
    mood_match_score: float = Field(default=9.5, ge=0.0, le=10.0)
    recommended_bgm_volume: float = Field(default=0.62, ge=0.05, le=1.5)
    recommended_speech_duck_db: float = Field(default=-9.5, ge=-30.0, le=0.0)
    selection_rationale: str = ""
    rejected_user_bgm_reason: Optional[str] = None
    candidates: list[BGMCandidate] = Field(default_factory=list)

    def to_json_file(self, path: str | Path) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(self.model_dump(mode="json"), indent=2, ensure_ascii=False), encoding="utf-8")

    @classmethod
    def from_json_file(cls, path: str | Path) -> "BGMSelectionReport":
        return cls.model_validate(json.loads(Path(path).read_text(encoding="utf-8")))


class CuratedPhotoItem(BaseModel):
    """A single photo evaluated and annotated by Stage 15 PhotoCuratorAgent."""

    subclip_id: str
    filename: str
    source_path: str
    orientation: Literal["landscape", "portrait", "square"] = "landscape"
    perceptual_hash: str = ""
    cluster_id: int = 0
    saliency_score: float = Field(default=8.0, ge=1.0, le=10.0)
    composition_score: float = Field(default=8.0, ge=1.0, le=10.0)
    portrait_warmth_score: float = Field(default=7.5, ge=1.0, le=10.0)
    art_architecture_score: float = Field(default=8.0, ge=1.0, le=10.0)
    overall_taste_score: float = Field(default=8.2, ge=1.0, le=10.0)
    is_favorite: bool = Field(
        default=False,
        description="True if starred/favorited in Google Photos, Takeout, or EXIF Rating >= 4",
    )
    is_selected: bool = False
    rejection_reason: Optional[str] = None
    subject_category: str = "landmark_architecture"
    annotation_title: str = ""
    annotation_subtitle: str = ""
    camera_badge: str = ""
    recommended_photo_mode: PhotoModeType = "anamorphic_lens_breathe"
    overlay_fx: PhotoOverlayFxType = "none"
    surface_palette: PhotoSurfacePaletteType = "auto"
    paired_with_subclip_id: Optional[str] = None
    tertiary_subclip_id: Optional[str] = None
    eye_open_score: float = Field(default=1.0, ge=0.0, le=1.0)
    smile_score: float = Field(default=0.0, ge=0.0, le=1.0)
    blur_type: Literal["crisp_all", "intentional_bokeh", "motion_or_defocus_blur"] = "crisp_all"
    mmr_diversity_score: float = Field(default=0.0, description="Submodular MMR portfolio novelty & relevance gain")
    event_cluster_id: str = Field(default="", description="Chronological GPS/time event cluster ID shared with videos")
    story_role: str = Field(default="", description="Editorial film-grammar role (establishing, hero_emotion, detail, closer, diptych_pair)")
    neural_aesthetic_score: Optional[float] = Field(default=None, description="Local CLIP/SigLIP aesthetic quality score [2.5, 9.9]")
    story_relevance_score: float = Field(default=0.0, ge=0.0, le=5.0, description="Prompt/topic semantic relevance boost")
    video_overlap_similarity: float = Field(default=0.0, ge=0.0, le=1.0, description="Max similarity with an active video keyframe in the same event")
    burst_alternatives: list[str] = Field(default_factory=list, description="Runner-up subclip IDs from the same burst cluster for Loupe inspection")
    is_dedicated_camera: bool = Field(default=False, description="True for dedicated mirrorless/DSLR cameras (e.g. Sony A7C II)")
    curation_rationale: str = ""


class PhotoCurationReport(BaseModel):
    """Stage 15 Output (photo_curation.json): Aesthetic Photo Curator's taste ranking & annotations."""

    project_title: str
    total_evaluated: int = 0
    burst_clusters_found: int = 0
    selected_count: int = 0
    rejected_count: int = 0
    average_taste_score_selected: float = 9.0
    curatorial_statement: str = ""
    items: list[CuratedPhotoItem] = Field(default_factory=list)

    def to_json_file(self, path: str | Path) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(self.model_dump(mode="json"), indent=2, ensure_ascii=False), encoding="utf-8")

    @classmethod
    def from_json_file(cls, path: str | Path) -> "PhotoCurationReport":
        return cls.model_validate(json.loads(Path(path).read_text(encoding="utf-8")))


class MediaIndex(BaseModel):
    """Agent 1 Output (media_index.json): Normalized, culled, and vision/audio-tagged sub-clips."""

    source_directory: str
    created_at: str
    total_raw_videos: int = 0
    total_raw_photos: int = 0
    kept_selects_count: int = 0
    discarded_count: int = 0
    camera_clock_offsets_sec: dict[str, float] = Field(default_factory=dict)
    subclips: list[CulledSubClip] = Field(default_factory=list)

    def to_json_file(self, path: str | Path) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(self.model_dump(mode="json"), indent=2, ensure_ascii=False), encoding="utf-8")

    @classmethod
    def from_json_file(cls, path: str | Path) -> "MediaIndex":
        return cls.model_validate(json.loads(Path(path).read_text(encoding="utf-8")))


class EnergySection(BaseModel):
    """Musical energy section within a background music track."""

    start: float
    end: float
    label: Literal["intro", "verse", "chorus_drop", "outro"] = "verse"
    rms_energy: float = 0.5


class BeatGrid(BaseModel):
    """Agent 4 Output (beat_grid.json): Beat, downbeat, and energy map for music synchronization."""

    source_audio: str
    duration: float
    tempo_bpm: float = 120.0
    beats: list[float] = Field(default_factory=list)
    downbeats: list[float] = Field(default_factory=list)
    energy_sections: list[EnergySection] = Field(default_factory=list)

    def snap_duration_to_beat(self, target_dur: float, min_dur: float = 1.8, max_dur: float = 4.5) -> float:
        """Snap a clip duration to the closest musical beat interval within [min_dur, max_dur]."""
        beat_period = 60.0 / max(40.0, min(220.0, self.tempo_bpm))
        best_beats = max(1, int(round(target_dur / beat_period)))
        snapped = round(best_beats * beat_period, 2)
        while snapped < min_dur:
            snapped = round(snapped + beat_period, 2)
        while snapped > max_dur and snapped - beat_period >= min_dur:
            snapped = round(snapped - beat_period, 2)
        return snapped

    def to_json_file(self, path: str | Path) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(self.model_dump(mode="json"), indent=2, ensure_ascii=False), encoding="utf-8")

    @classmethod
    def from_json_file(cls, path: str | Path) -> "BeatGrid":
        return cls.model_validate(json.loads(Path(path).read_text(encoding="utf-8")))


class ChapterPlan(BaseModel):
    """A vignette chapter inside paper_edit.json produced by Agent 2 (StoryProducerAgent)."""

    chapter_id: str
    title: str
    subtitle: str = ""
    location_tag: str = "Park"
    time_of_day: Literal["morning", "afternoon", "twilight", "night"] = "afternoon"
    editing_mode: Literal["dialogue_with_broll", "music_montage", "hybrid"] = "dialogue_with_broll"
    photo_integration_mode: Literal["beat_burst", "ken_burns_pause"] = "ken_burns_pause"
    selected_subclip_ids: list[str] = Field(default_factory=list)
    candid_reaction_ids: list[str] = Field(
        default_factory=list,
        description="Short candid spoken reactions (1.5-4.0s) punching through a hybrid montage chapter",
    )
    broll_anchor_map: dict[str, list[str]] = Field(
        default_factory=dict,
        description="Maps V1 A-roll subclip_id -> list of V2 B-roll/photo cutaway subclip_ids",
    )
    story_stage: Literal[
        "hook_arrival",
        "rising_discovery",
        "midpoint_wonder",
        "intimate_connection",
        "climax_highlight",
        "warm_resolution",
    ] = Field(default="rising_discovery", description="Dramaturgical stage within the overall narrative arc")
    target_energy: float = Field(
        default=0.6, ge=0.0, le=1.0, description="Target musical/emotional pacing energy (0..1) for this chapter"
    )
    shot_grammar_sequence: list[str] = Field(
        default_factory=list,
        description="Assigned Five-Shot cinematic grammar role per subclip (e.g., 'establishing_wide', 'aroll_anchor', 'detail_weave', 'resolving_button')",
    )
    waypoint_lat: Optional[float] = Field(default=None, description="Resolved chapter GPS latitude centroid or gazetteer stop")
    waypoint_lon: Optional[float] = Field(default=None, description="Resolved chapter GPS longitude centroid or gazetteer stop")
    waypoint_alt: Optional[float] = Field(default=None, description="Resolved chapter elevation in meters")
    transport_mode: TransportModeType = Field(default="auto", description="Inferred or selected transit mode entering this chapter")
    narrative_goal: str = ""


class ColdOpenHookSlot(BaseModel):
    """Optional 00:00-00:06 peak emotional/visual teaser slot at the front of paper_edit.json."""

    enabled: bool = True
    subclip_id: Optional[str] = None
    in_tc: float = 0.0
    out_tc: float = 3.8
    target_window_sec: tuple[float, float] = (0.0, 6.0)
    caption: str = ""
    rationale: str = ""


class PaperEdit(BaseModel):
    """Agent 2 Output (paper_edit.json): Chapter vignettes and A-roll/B-roll mode switching plan."""

    project_title: str
    story_arc_summary: str
    story_arc_mode: Literal[
        "chronological_cinema",
        "hero_journey",
        "thematic_essay",
        "high_energy_reel",
    ] = Field(default="chronological_cinema")
    cold_open_hook: Optional[ColdOpenHookSlot] = Field(
        default=None,
        description="Optional structured 00:00-00:06 peak emotional/visual teaser hook slot",
    )
    cold_open_subclip_id: Optional[str] = Field(
        default=None,
        description="Optional subclip_id selected for the 0.0s-3.8s Cold-Open Teaser Hook before the Title Card",
    )
    cold_open_in_tc: Optional[float] = Field(default=None, description="Optional override in_tc for the Cold-Open Hook")
    cold_open_out_tc: Optional[float] = Field(default=None, description="Optional override out_tc for the Cold-Open Hook")
    cold_open_hook_caption: str = Field(
        default="",
        description="Teaser hook caption or quote displayed during the Cold-Open Hook",
    )
    cold_open_rationale: str = Field(
        default="",
        description="Story Producer / AI Agent rationale for choosing this Cold-Open Hook",
    )
    chapters: list[ChapterPlan] = Field(default_factory=list)

    def to_json_file(self, path: str | Path) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(self.model_dump(mode="json"), indent=2, ensure_ascii=False), encoding="utf-8")

    @classmethod
    def from_json_file(cls, path: str | Path) -> "PaperEdit":
        return cls.model_validate(json.loads(Path(path).read_text(encoding="utf-8")))


class AgentCoordinationMessage(BaseModel):
    """A message or revision request exchanged on the PipelineBlackboard Message Bus."""

    timestamp: str
    sender_role: str
    recipient_role: str
    message_type: Literal[
        "directive",
        "handoff",
        "revision_request",
        "revision_completed",
        "audit_note",
        "director_directive",
        "director_signoff",
    ] = "handoff"
    subject: str
    payload: dict[str, Any] = Field(default_factory=dict)


class DirectorStageReview(BaseModel):
    """A stage-gate review and corrective directive issued by the Movie Production Director Agent."""

    stage_order: int
    reviewed_agent_role: str
    status: Literal["approved", "directed_improvement", "polished_by_director"] = "approved"
    quality_score: float = Field(default=9.0, ge=0.0, le=10.0)
    critique: str
    directive_sent: Optional[str] = None
    directive_payload: dict[str, Any] = Field(default_factory=dict)


class DirectorReviewReport(BaseModel):
    """Agent 6 Output (director_review.json): Executive Movie Production Director's quality audit & sign-off."""

    director_vision_statement: str
    overall_quality_score: float = Field(default=9.2, ge=0.0, le=10.0)
    quality_grade: str = Field(default="A")
    approved_for_master_render: bool = True
    interventions_count: int = 0
    rubric_scores: dict[str, float] = Field(default_factory=dict)
    stage_reviews: list[DirectorStageReview] = Field(default_factory=list)
    final_director_notes: list[str] = Field(default_factory=list)
    screening_sheet_path: Optional[str] = Field(
        default=None,
        description="Path to the rendered Timeline Visual Screening Contact Sheet inspected by the Director",
    )

    def to_json_file(self, path: str | Path) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(self.model_dump(mode="json"), indent=2, ensure_ascii=False), encoding="utf-8")

    @classmethod
    def from_json_file(cls, path: str | Path) -> "DirectorReviewReport":
        return cls.model_validate(json.loads(Path(path).read_text(encoding="utf-8")))


class RevisionDirective(BaseModel):
    """Structured chapter-scoped revision directive emitted by Stage 50/60 back to Stage 20/30/35 editors."""

    directive_id: str
    source_role_id: str = Field(default="showrunner")
    target_role_id: str = Field(..., description="Target upstream editor role_id (e.g. montage_editor, dialogue_editor)")
    chapter_id: Optional[str] = Field(default=None, description="Scoped chapter_id to re-cut without disturbing other chapters")
    reason: str
    constraints: dict[str, Any] = Field(default_factory=dict)
    revision_round: int = Field(default=1, ge=1, le=5)
    resolved: bool = Field(default=False)


class PacingAuditEntry(BaseModel):
    """A single pacing or brief-compliance check recorded by Stage 50 (ShowrunnerAgent)."""

    rule_name: str
    action_taken: Literal[
        "dropped_duplicate",
        "trimmed_long_broll",
        "injected_chapter_title",
        "verified_must_have",
        "requested_revision",
        "flagged_long_broll",
        "flagged_consecutive_stills",
        "flagged_timeline_gap_or_overlap",
        "emitted_revision_directive",
    ]
    target_clip_id: str
    details: str


class PacingAuditReport(BaseModel):
    """Agent 5 Output (pacing_audit.json): Deterministic compliance & pacing validator report."""

    passed_brief_compliance: bool = True
    revision_rounds_executed: int = 0
    average_shot_length_before: float = 0.0
    average_shot_length_after: float = 0.0
    total_cuts_before: int = 0
    total_cuts_after: int = 0
    consecutive_stills_violations: int = 0
    long_broll_violations: int = 0
    gap_or_overlap_violations: int = 0
    revision_directives_emitted: list[RevisionDirective] = Field(default_factory=list)
    entries: list[PacingAuditEntry] = Field(default_factory=list)
    coordination_log: list[AgentCoordinationMessage] = Field(default_factory=list)

    def to_json_file(self, path: str | Path) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(self.model_dump(mode="json"), indent=2, ensure_ascii=False), encoding="utf-8")

    @classmethod
    def from_json_file(cls, path: str | Path) -> "PacingAuditReport":
        return cls.model_validate(json.loads(Path(path).read_text(encoding="utf-8")))


# ============================================================================
# Step 2 & Step 3: Edit Timeline Schemas (timeline.yaml)
# ============================================================================


class TimelineSettings(BaseModel):
    """Global output video canvas and encoding settings."""

    width: int = Field(default=3840, description="Output video width in pixels (default 3840 for 4K UHD)")
    height: int = Field(default=2160, description="Output video height in pixels (default 2160 for 4K UHD)")
    fps: int = Field(default=30, description="Output frame rate")
    hdr: bool = Field(
        default=True,
        description="Render in 10-bit HLG HDR (HEVC Main 10, Rec.2020 / arib-std-b67, yuv420p10le)",
    )
    background_color: str = Field(default="#000000")


class KenBurnsConfig(BaseModel):
    """Configuration for photo animation, multi-plane framing, and atmospheric finishers."""

    mode: PhotoModeType = Field(
        default="parallax_gallery",
        description=(
            "Curated photo presentation mode: "
            "'passepartout_shadowbox' (cotton-rag museum mat with 45-degree bevel & recessed inner window crop), "
            "'kinfolk_linen_folio' (58/42 archival linen monograph spread with hairline rules & serif plate notes), "
            "'panoramic_frieze_scroll' (horizontal gallery wall panning across paired exhibition prints), "
            "'atelier_layered_duo' (two 0-degree orthogonal matted prints with differential 2D parallax), "
            "'leica_frame_finder' (rangefinder brightline framelines locking onto the subject), "
            "'parallax_gallery' (2.5D multi-plane counter-panning matte), "
            "'archival_color_bloom' (selenium B&W -> optical focal living color bloom), "
            "'triptych_cinematic' (3-panel staggered storyboard reveal), "
            "'polaroid_scrapbook' (tilted vintage instant-film print stack), "
            "'curator_loupe' (1.65x optical magnifying spotlight), "
            "'editorial_magazine' (62/38 luxury monograph spread), "
            "'cinema_anamorphic' (2.39:1 widescreen letterbox + halation), "
            "'contact_sheet_zoom' (3x2 darkroom contact sheet -> hero push-in), "
            "'split_diopter_focus' (54/46 wide context + 2.2x optical macro split), "
            "'glassmorphic_pedestal' (frosted acrylic vitrine with live backdrop blur), "
            "'medium_format_slide' (120 transparency mount with notches & rebate stamp), "
            "'floating_tilt_plate' (3D projective homography perspective orbit), "
            "'criterion_atelier_split' (3-viewport asymmetric architectural bento grid), "
            "'diptych_frame' (side-by-side paired portrait split), "
            "'gallery_frame' (classic floating gallery frame), "
            "'full_bleed' (full-screen 16:9 Ken Burns), "
            "'links_white_matte' (pure gallery-white exhibition matte), "
            "'swiss_monograph_grid' (64/36 Taschen architectural spread + live macro detail inset), "
            "'editorial_bookspread' (open hardcover coffee-table spread with 3D concave spine lighting), "
            "'gallery_wall_triptych' (museum hanging wall trio with 3 directional overhead track-light cones), "
            "'archival_lightbox_strip' (backlit 120 medium-format positive film strip on 5000K darkroom light table), "
            "'optical_tilt_shift' (zero-artifact 4x5 Scheimpflug optical plane-of-focus sweep), "
            "'darkroom_developer_reveal' (two-stage silver-gelatin darkroom emergence -> warm radial color bloom), "
            "'cinema_gate_reveal' (35mm 2.39:1 matte-box curtain opening + integrated lower-letterbox typography), "
            "'prism_glass_refraction' (handheld crystal prism outer-edge optical refraction bevel), "
            "'venetian_sunbeam_pan' (diagonal slatted architectural sunbeams + floating sunlit dust motes), "
            "'vintage_postcard_deck' (tactile European linen travel postcards sliding apart with margin postmark), "
            "'viewfinder_shutter_snap' (live optical viewfinder lock -> 85ms dark shutter blink -> gallery matte print), "
            "'accordion_leporello_fold' (3-panel 3D Japanese/Swiss concertina accordion photo book unfolding), "
            "'film_strip_sprocket_glide' (vertical 35mm cinema film strip with rounded sprockets rolling through gate), "
            "'museum_acrylic_float' (3D beveled Diasec acrylic float mount with brass standoffs over Venetian plaster), "
            "'kinetic_triptych_reveal' (staggered 3-beat counter-directional vertical editorial column reveal), "
            "'museum_easel_studio' (3D mitered oak & brass gallery frame leaning 10° on sunlit oak console with drifting window foliage shadows), "
            "'analog_projector_slide' (35mm Leica slide optically projected onto warm textured plaster wall with focus lock & sunlit dust motes), "
            "'linen_portfolio_box' (open Belgian linen museum clamshell archival box on walnut desk with stacked rag prints & silk ribbon), "
            "'film_contact_loupe_3d' (3D angled 5000K backlit darkroom lightbox with 120 film strip & gliding convex brass optical loupe), "
            "'sunlit_glass_vitrine' (recessed matted print under crystal-clear beveled architectural glass display top with live 3D parallax skylight reflection), "
            "'darkroom_tray_ripples' (fiber-base archival print submerged in glazed ceramic darkroom tray with refractive liquid ripples), "
            "'snapshot_freeze_hud' (white camera flash -> blurred B&W backdrop + CCW-tilted white-bordered color snapshot with inner camera viewfinder HUD), "
            "'coverflow_stage_3d' (iTunes-style 3D Cover Flow card stage over dark reflective obsidian floor), "
            "'carousel_ring_3d' (3D circular orbital gallery ring with depth dimming & optical DOF), "
            "'helix_spiral_3d' (3D helical spiral gallery with vertical camera climb & rack focus), "
            "'depth_cloud_flythrough_3d' (3D Z-depth floating rounded card cloud with optical rack-focus flythrough), "
            "'photo_wall_swoop_3d' (4x3 white-bordered gallery photo wall on dark oiled walnut planks with 3D camera swoop), "
            "'hexagon_mosaic_gallery' (matte warm cotton-paper hexagonal honeycomb mosaic with sequential photo reveal), "
            "'concentric_iris_mask' (expanding concentric circular iris rings with hairline white dividers & differential scale), "
            "'diagonal_slice_parallax' (42-degree diagonal multi-panel slice parallax sliding cleanly into alignment), "
            "'anamorphic_lens_breathe' (2.39:1 widescreen Panavision 2x elliptical bokeh focus pull + subtle sapphire-amber streak), "
            "'cinema_shutter_whip' (24fps horizontal 180-degree shutter motion-blur whip-pan deceleration into tack-sharp dolly), "
            "'golden_projector_burn' (35mm Kodak splice amber light-burn bloom + subtle highlight halation settling to native clarity), "
            "'widescreen_diptych_story' (2.39:1 CinemaScope 60/40 asymmetric split-screen pairing hero shot & harmonious detail/companion), "
            "'noir_chiaroscuro_sweep' (Roger Deakins sculptural diagonal skylight shaft sweeping onto subject with lifted film toe), "
            "'cinema_iris_vignette_pull' (35mm optical aperture iris expanding smoothly from subject focal point with counter-pull), "
            "'quad_cinema_contact_reel' (2x2 widescreen dark cinema storyboard smoothly expanding hero panel to 100% full-bleed), or "
            "'telephoto_rack_dolly' (1.85:1 135mm telephoto prime dolly-in with creamy radial outer lens bokeh & whisper halation)."
        ),
    )
    overlay_fx: PhotoOverlayFxType = Field(
        default="none",
        description=(
            "Composable atmospheric finisher: 'none', 'architectural_window_dapple', 'golden_light_leak', "
            "'champagne_bokeh', 'museum_spotlight', 'nostalgic_film_grain', 'anamorphic_streak', "
            "'prism_chromatic_edge', 'velvet_vignette_rembrandt', 'fine_art_rag_texture', "
            "'halation_bloom_35mm', or 'caustic_water_shimmer'"
        ),
    )
    surface_palette: PhotoSurfacePaletteType = Field(
        default="auto",
        description="Exhibition surface palette: auto, warm_linen, gallery_white, or obsidian_slate",
    )
    preset: Literal[
        "zoom_in",
        "zoom_out",
        "pan_left_to_right",
        "pan_right_to_left",
        "tilt_up",
        "floating_gallery",
        "static",
        "custom",
    ] = Field(default="floating_gallery")
    start_zoom: float = Field(default=1.0, ge=0.5, le=2.5)
    end_zoom: float = Field(default=1.08, ge=0.5, le=2.5)
    start_center: tuple[float, float] = Field(default=(0.5, 0.5))
    end_center: tuple[float, float] = Field(default=(0.5, 0.48))
    loupe_focus_point: Optional[tuple[float, float]] = Field(
        default=None,
        description=(
            "Optional explicit normalized (u, v) in [0..1] focal detail target for curator_loupe / "
            "split_diopter_focus; when omitted, multi-cue 3D depth + saliency subject localization runs automatically."
        ),
    )
    border_px: int = Field(default=16, description="White gallery frame border width in pixels (at 1080p scale)")
    secondary_source: Optional[str] = Field(
        default=None,
        description="Optional second photo file path for diptych_frame / polaroid_scrapbook / triptych_cinematic / contact_sheet_zoom / criterion_atelier_split",
    )
    tertiary_source: Optional[str] = Field(
        default=None,
        description="Optional third photo file path for 3-panel triptych_cinematic / contact_sheet_zoom / criterion_atelier_split layouts",
    )
    companion_sources: list[str] = Field(
        default_factory=list,
        description="Optional additional companion photo paths (up to 8) for multi-card 3D gallery/wall/mosaic modes",
    )
    caption_title: Optional[str] = Field(
        default=None, description="Curated subject/artwork/landmark title displayed on the museum plaque"
    )
    caption_subtitle: Optional[str] = Field(
        default=None, description="Bilingual curatorial subtitle displayed on the museum plaque"
    )
    camera_badge: Optional[str] = Field(
        default=None, description="Camera & project EXIF badge (e.g. 'SONY A7C II · 4K HDR')"
    )


class TransitionConfig(BaseModel):
    """Visual transition into or out of a clip."""

    type: Literal["none", "cut", "crossfade", "dissolve", "fade_black", "dip_to_white"] = Field(default="fade_black")
    duration: float = Field(default=0.35, ge=0.0, le=3.0)


class VisualTrackItem(BaseModel):
    """A single video subclip or animated photo on Track V1 (storyline) or Track V2 (B-roll cutaway)."""

    id: str = Field(..., description="Unique clip ID on the timeline (e.g., clip_001 or broll_001)")
    type: Literal["video", "photo"] = Field(...)
    source: str = Field(..., description="Path to the source video or photo file")
    track_lane: int = Field(default=1, description="1 = Track V1 primary storyline, 2 = Track V2 B-roll cutaway")
    roll_type: Literal["a_roll", "b_roll", "still"] = Field(default="b_roll")
    shot_scale: Literal["wide", "medium", "closeup"] = Field(default="medium")
    act: Optional[str] = Field(default=None, description="Act or chapter section name")
    timeline_start: float = Field(..., ge=0.0, description="Start position on the master timeline (seconds)")
    duration: float = Field(..., gt=0.1, description="Duration on the master timeline (seconds)")
    source_in: float = Field(default=0.0, ge=0.0, description="In-point within source media (seconds)")
    source_out: Optional[float] = Field(default=None, description="Out-point within source media (seconds)")
    speed: float = Field(default=1.0, gt=0.1, le=4.0)
    volume: float = Field(
        default=1.0,
        ge=0.0,
        le=4.0,
        description="Clip audio volume (up to 4.0 [+12dB] for normalized A-roll speech, ~0.10 [-20dB] for B-roll Nat-Sound, 0.0 for photos)",
    )
    j_l_cut_audio_offset: float = Field(
        default=0.0,
        description="Audio lead/lag in seconds (negative = J-cut audio starts early; positive = L-cut audio trails)",
    )
    audio_crossfade_sec: float = Field(
        default=0.33,
        ge=0.0,
        le=2.0,
        description="10-frame (0.33s) audio crossfade to prevent ambient sound clicks/pops",
    )
    paired_visual_source: Optional[str] = Field(
        default=None,
        description="Optional paired vertical photo/video path for rendering a 9:16 portrait video as a Live Video+Photo Diptych",
    )
    freeze_snapshot_at: Optional[float] = Field(
        default=None,
        ge=0.0,
        description="Optional local timestamp (seconds from clip start) to trigger a snapshot_freeze_hud freeze-frame beat mid-video",
    )
    freeze_snapshot_duration: float = Field(
        default=1.8,
        ge=0.6,
        le=4.0,
        description="Duration in seconds of the mid-video snapshot_freeze_hud freeze-frame beat",
    )
    ken_burns: Optional[KenBurnsConfig] = Field(default=None, description="Ken Burns / Gallery Frame settings for photos")
    transition_in: TransitionConfig = Field(default_factory=TransitionConfig)
    transition_out: TransitionConfig = Field(default_factory=TransitionConfig)
    narrative_note: str = Field(default="", description="Editorial rationale for why this shot is placed here")

    @property
    def clip_id(self) -> str:
        return self.id

    @property
    def caption_title(self) -> Optional[str]:
        return self.ken_burns.caption_title if self.ken_burns else None

    @property
    def caption_subtitle(self) -> Optional[str]:
        return self.ken_burns.caption_subtitle if self.ken_burns else None


class EffectTrackItem(BaseModel):
    """Extensible Stage-40 VFX / Color / Motion effect item on EditTimeline."""

    id: str
    effect_type: str = Field(
        ...,
        description="Pluggable effect identifier (e.g., 'warm_glow', 'vignette_focus', 'contrast_pop', 'color_grade', 'video_stabilize')",
    )
    target_clip_id: Optional[str] = Field(default=None, description="Optional clip ID this effect attaches to")
    timeline_start: float = Field(..., ge=0.0)
    duration: float = Field(..., gt=0.1)
    intensity: float = Field(default=0.5, ge=0.0, le=1.0)
    parameters: dict[str, Any] = Field(default_factory=dict)
    created_by_agent: str = Field(default="vfx_designer")


class TitleOverlayItem(BaseModel):
    """A graphical title card, chapter banner, route map, or lower-third callout (Track V3)."""

    id: str
    style: TitleStyleType = Field(default="lower_third")
    theme: TitleThemeType = Field(
        default="apple_tv_glass",
        description="Curated cinema title design theme driving typography, palette, and framing",
    )
    motion_preset: TitleMotionPresetType = Field(
        default="masked_rise",
        description="Internal kinetic animation preset ('masked_rise', 'tracking_expand', 'typewriter_telemetry', 'stencil_reveal', 'bezier_route_draw', 'static')",
    )
    eyebrow: Optional[str] = Field(
        default=None,
        description="Optional tracked uppercase kicker or gallery/chapter label above the headline",
    )
    text: str = Field(..., description="Primary title or callout headline")
    subtitle: Optional[str] = Field(default=None, description="Secondary line or English/bilingual subtitle")
    overline: str = Field(default="", description="Optional tracked small-caps kicker/overline above headline")
    chapter_numeral: str = Field(
        default="", description="Optional watermark Roman/Arabic numeral (e.g., 'I', 'II', '01') for chapter plates"
    )
    colophon_lines: list[str] = Field(
        default_factory=list,
        description="Structured archival/credits lines for credits_colophon_card",
    )
    timeline_start: float = Field(..., ge=0.0)
    duration: float = Field(default=3.5, gt=0.2)
    fade_in: float = Field(default=0.35, ge=0.0)
    fade_out: float = Field(default=0.35, ge=0.0)
    accent_color: str = Field(default="#E8E4DC", description="Hex color for subtle pearl/alabaster highlight")
    letter_spacing_px: float = Field(
        default=0.0,
        ge=-4.0,
        le=48.0,
        description="Optional optical tracking override in 1080p pixels",
    )
    backdrop_blur: bool = Field(
        default=False,
        description="When True, blurs and refracts live underlying video behind rounded glass cards",
    )
    backdrop_blur_sigma: float = Field(
        default=18.0,
        ge=2.0,
        le=64.0,
        description="Gaussian blur sigma for live frosted-glass backdrop cards",
    )
    hdr_safe: bool = Field(
        default=False,
        description="When True, clamps RGBA peak white & drop-shadow alpha to HLG diffuse white (~203 nits)",
    )
    map_waypoints: list[dict[str, Any]] = Field(
        default_factory=list,
        description="Optional route waypoints [{'label': '...', 'active': True, 'lat': ..., 'lon': ...}] for route_map_card / curved_gps_ribbon",
    )

    @model_validator(mode="after")
    def _sync_eyebrow_and_overline(self) -> "TitleOverlayItem":
        if self.eyebrow and not self.overline:
            self.overline = self.eyebrow
        elif self.overline and self.eyebrow is None:
            self.eyebrow = self.overline
        return self


# ============================================================================
# Big-Budget Post-Production Department Contracts (Stages 25, 32, 38, 42, 45)
# ============================================================================


class NarrationCue(BaseModel):
    """A single documentary narration cue produced by Stage 25 NarratorVoiceoverAgent."""

    cue_id: str
    chapter_id: str
    target_timeline_sec: float = Field(default=0.0, ge=0.0)
    duration_sec: float = Field(default=3.2, gt=0.5)
    headline: str = ""
    spoken_text: str
    subtitle_translation: Optional[str] = None
    voice_persona: str = "warm_documentary_narrator"
    audio_path: str = ""
    rationale: str = ""


class NarrationScriptReport(BaseModel):
    """Stage 25 Output (narration_script.json): Documentary script & editorial/voiceover report."""

    project_title: str
    delivery_mode: Literal["visual_editorial_cards", "spoken_voiceover", "none"] = "visual_editorial_cards"
    voice_persona: str = "warm_documentary_narrator"
    synthesis_engine: str = "visual_editorial_typography"
    total_cues: int = 0
    cues: list[NarrationCue] = Field(default_factory=list)

    def to_json_file(self, path: str | Path) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(self.model_dump(mode="json"), indent=2, ensure_ascii=False), encoding="utf-8")

    @classmethod
    def from_json_file(cls, path: str | Path) -> "NarrationScriptReport":
        return cls.model_validate(json.loads(Path(path).read_text(encoding="utf-8")))


class ClipCameraOperation(BaseModel):
    """A per-clip stabilization, smart-reframe, or vertical video diptych pairing operation (Stage 32)."""

    clip_id: str
    operation_type: Literal["video_diptych_pair", "optical_stabilize", "subtle_push_in", "keep_native"] = "keep_native"
    paired_visual_source: Optional[str] = None
    stabilize_strength: float = Field(default=0.35, ge=0.0, le=1.0)
    rationale: str = ""


class CinematographyReport(BaseModel):
    """Stage 32 Output (cinematography_report.json): Camera Operator stabilization & video diptych report."""

    project_title: str
    portrait_video_diptychs_created: int = 0
    stabilized_clips_count: int = 0
    operations: list[ClipCameraOperation] = Field(default_factory=list)

    def to_json_file(self, path: str | Path) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(self.model_dump(mode="json"), indent=2, ensure_ascii=False), encoding="utf-8")

    @classmethod
    def from_json_file(cls, path: str | Path) -> "CinematographyReport":
        return cls.model_validate(json.loads(Path(path).read_text(encoding="utf-8")))


class MotionGraphicItem(BaseModel):
    """A single route map or chapter progression graphic card planned by Stage 38 MotionGraphicsAgent."""

    graphic_id: str
    chapter_id: str
    title: str
    subtitle: str = ""
    timeline_start: float = Field(default=0.0, ge=0.0)
    duration: float = Field(default=3.2, gt=0.5)
    waypoints: list[dict[str, Any]] = Field(default_factory=list)
    rationale: str = ""


class MotionGraphicsReport(BaseModel):
    """Stage 38 Output (motion_graphics_plan.json): GPS route map & chapter progression graphics plan."""

    project_title: str
    gps_Tagged_assets_found: int = 0
    graphics_injected: int = 0
    items: list[MotionGraphicItem] = Field(default_factory=list)

    def to_json_file(self, path: str | Path) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(self.model_dump(mode="json"), indent=2, ensure_ascii=False), encoding="utf-8")

    @classmethod
    def from_json_file(cls, path: str | Path) -> "MotionGraphicsReport":
        return cls.model_validate(json.loads(Path(path).read_text(encoding="utf-8")))


class ClipColorGrade(BaseModel):
    """Per-clip 3-way Lift/Gamma/Gain primary balance and 3D LUT film-stock look parameters (Stage 42)."""

    clip_id: str
    media_type: str = "video"
    grading_regime: str = "creative_film_print"
    bypass: bool = False
    chapter_look: FilmStockLookType = "archival_kodak_2383"
    measured_kelvin: float = 5500.0
    measured_tint: float = 0.0
    p05_luma: float = 0.05
    p50_luma: float = 0.45
    p95_luma: float = 0.90
    skin_pixel_ratio: float = 0.0
    wb_red_shift: float = 0.0
    wb_green_shift: float = 0.0
    wb_blue_shift: float = 0.0
    lift_rgb: tuple[float, float, float] = (0.0, 0.0, 0.0)
    gamma_rgb: tuple[float, float, float] = (0.0, 0.0, 0.0)
    gain_rgb: tuple[float, float, float] = (0.0, 0.0, 0.0)
    exposure_ev: float = 0.0
    black_lift: float = 0.0
    white_point: float = Field(default=1.0, ge=0.50, le=1.0)
    contrast: float = 1.04
    saturation: float = 1.04
    vibrance: float = 0.0
    gamma: float = 1.00
    skin_protection: float = 0.65
    lut_intensity: float = 0.80
    lut_cube_path: str = ""
    rationale: str = ""


class ColorGradeRecommendation(BaseModel):
    """AI/Photometric DI Color Grading recommendation packet produced for interactive selection or Stage 42."""

    project_title: str
    recommended_primary_look: FilmStockLookType = "archival_kodak_2383"
    runner_up_look: FilmStockLookType = "fuji_eterna_soft"
    recommended_strategy: Literal["chapter_adaptive", "uniform_stock", "natural_neutral"] = "chapter_adaptive"
    recommended_lut_intensity: float = 0.80
    recommended_chapter_looks: dict[str, str] = Field(default_factory=dict)
    stock_rankings: list[dict[str, Any]] = Field(default_factory=list)
    photometry_digest: dict[str, Any] = Field(default_factory=dict)
    recommendation_source: Literal["ai_vision", "ai_override_packet", "photometric_ranker"] = "photometric_ranker"
    ai_rationale: str = ""
    lookbook_sheet_path: str = ""
    ask_question_tool_payload: list[dict[str, Any]] = Field(default_factory=list)

    def to_json_file(self, path: str | Path) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(self.model_dump(mode="json"), indent=2, ensure_ascii=False), encoding="utf-8")

    @classmethod
    def from_json_file(cls, path: str | Path) -> "ColorGradeRecommendation":
        return cls.model_validate(json.loads(Path(path).read_text(encoding="utf-8")))


class ColorGradeReport(BaseModel):
    """Stage 42 Output (color_grade_plan.json): Senior DI Colorist camera matching & look report."""

    project_title: str
    primary_film_stock_look: str = "archival_kodak_2383"
    grading_strategy: str = "chapter_adaptive"
    shots_matched_count: int = 0
    bypassed_natural_count: int = 0
    chapter_looks: dict[str, str] = Field(default_factory=dict)
    generated_luts: dict[str, str] = Field(default_factory=dict)
    scopes_sheet_path: str = ""
    lookbook_sheet_path: str = ""
    kelvin_spread_before: float = 0.0
    kelvin_spread_after: float = 0.0
    recommendation_source: str = "photometric_ranker"
    ai_rationale: str = ""
    colorist_notes: str = ""
    clip_grades: list[ClipColorGrade] = Field(default_factory=list)

    def to_json_file(self, path: str | Path) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(self.model_dump(mode="json"), indent=2, ensure_ascii=False), encoding="utf-8")

    @classmethod
    def from_json_file(cls, path: str | Path) -> "ColorGradeReport":
        return cls.model_validate(json.loads(Path(path).read_text(encoding="utf-8")))


class SoundDesignCue(BaseModel):
    """A spatial acoustic ambience bed or transition foley cue synthesized by Stage 45 SoundDesignerAgent."""

    cue_id: str
    cue_type: Literal[
        "gallery_hall_air",
        "outdoor_breeze_water",
        "cafe_porcelain_murmur",
        "warm_room_tone",
        "velvet_whoosh",
        "polaroid_shutter",
        "camera_shutter_click",
        "optical_loupe_chime",
        "cartography_flyover_whoosh",
    ] = "warm_room_tone"
    timeline_start: float = Field(default=0.0, ge=0.0)
    duration: float = Field(default=4.0, gt=0.2)
    volume: float = Field(default=0.08, ge=0.0, le=1.0)
    audio_path: str = ""
    rationale: str = ""


class SoundDesignReport(BaseModel):
    """Stage 45 Output (sound_design_plan.json): Supervising Sound Designer ambience & foley mix plan."""

    project_title: str
    target_loudness_lufs: float = -14.0
    j_l_cut_crossfade_sec: float = 0.40
    ambient_beds_count: int = 0
    foley_accents_count: int = 0
    cues: list[SoundDesignCue] = Field(default_factory=list)

    def to_json_file(self, path: str | Path) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(self.model_dump(mode="json"), indent=2, ensure_ascii=False), encoding="utf-8")

    @classmethod
    def from_json_file(cls, path: str | Path) -> "SoundDesignReport":
        return cls.model_validate(json.loads(Path(path).read_text(encoding="utf-8")))


class AudioTrackItem(BaseModel):
    """Background music, voiceover, or sound effect track item (Track A3+)."""

    id: str
    role: Literal["music", "voiceover", "sfx"] = Field(default="music")
    source: str = Field(..., description="Path to audio file (.mp3, .wav, .m4a)")
    timeline_start: float = Field(default=0.0, ge=0.0)
    duration: Optional[float] = Field(default=None, description="Duration on timeline; defaults to full timeline length")
    source_in: float = Field(default=0.0, ge=0.0)
    volume: float = Field(default=0.28, ge=0.0, le=2.0, description="Base volume multiplier (e.g. 0.25 ≈ -12 dB)")
    duck_under_dialogue: bool = Field(
        default=True,
        description="Automatically lower volume during spoken dialogue or singing in video clips",
    )
    duck_volume: float = Field(default=0.07, ge=0.0, le=1.0, description="Volume multiplier when ducked (-14 dB)")
    duck_ramp_sec: float = Field(default=1.0, ge=0.1, le=3.0, description="Smooth volume ramp duration in seconds")
    fade_in: float = Field(default=1.0, ge=0.0)
    fade_out: float = Field(default=2.5, ge=0.0)


class SubtitleItem(BaseModel):
    """A single timed caption on the subtitle track."""

    id: str = Field(default="sub")
    start: float = Field(..., ge=0.0, description="Start time on the master timeline (seconds)")
    end: float = Field(..., gt=0.0, description="End time on the master timeline (seconds)")
    speaker: Optional[str] = Field(default=None)
    text: str = Field(..., description="Primary subtitle text")
    secondary_text: Optional[str] = Field(default=None, description="Optional bilingual/secondary subtitle line")
    words: list[WordTimestamp] = Field(
        default_factory=list,
        description="Optional word-level timing (timeline seconds) for kinetic_word_highlight ASS tags",
    )


class SubtitleConfig(BaseModel):
    """Subtitle track settings and timed items."""

    enabled: bool = Field(default=True)
    burn_in: bool = Field(default=False, description="Whether to burn subtitles into the rendered video")
    style_preset: SubtitleStyleType = Field(default="cinema_editorial")
    theme: TitleThemeType = Field(default="apple_tv_glass")
    font_name: str = Field(default="Microsoft YaHei")
    font_size: int = Field(default=42)
    items: list[SubtitleItem] = Field(default_factory=list)


class TimelineMarker(BaseModel):
    """Act or chapter marker on the master timeline (exported to DaVinci Resolve / FCPXML)."""

    time_sec: float = Field(..., ge=0.0)
    name: str
    color: str = Field(default="Blue")
    note: str = Field(default="")


class EditTimeline(BaseModel):
    """Complete multi-track editing timeline (timeline.yaml) compiled by the multi-agent pipeline."""

    project_name: str = Field(default="AI_Edited_Story")
    user_prompt: str = Field(default="")
    story_arc_summary: str = Field(default="")
    settings: TimelineSettings = Field(default_factory=TimelineSettings)
    markers: list[TimelineMarker] = Field(default_factory=list)
    visual_track: list[VisualTrackItem] = Field(default_factory=list, description="Track V1 primary storyline")
    broll_track: list[VisualTrackItem] = Field(
        default_factory=list,
        description="Track V2 B-Roll & photo cutaways laid over V1 A-Roll speech",
    )
    title_track: list[TitleOverlayItem] = Field(default_factory=list, description="Track V3 graphic titles & badges")
    effects_track: list[EffectTrackItem] = Field(
        default_factory=list,
        description="Extensible VFX / Color / Motion effects track populated by Stage-40 plugin agents",
    )
    audio_tracks: list[AudioTrackItem] = Field(default_factory=list, description="Track A3 music & SFX beds")
    subtitles: SubtitleConfig = Field(default_factory=SubtitleConfig)

    @property
    def total_duration(self) -> float:
        if not self.visual_track:
            return 0.0
        return max(item.timeline_start + item.duration for item in self.visual_track)

    def recalculate_sequential_starts(self) -> None:
        """Ensure Track V1 visual_track timeline_start values form a clean sequential timeline."""
        cursor = 0.0
        for item in self.visual_track:
            item.timeline_start = round(cursor, 3)
            if item.type == "video" and item.source_out is None:
                item.source_out = round(item.source_in + item.duration, 3)
            cursor += item.duration

    def to_yaml(self, path: str | Path) -> None:
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as f:
            yaml.safe_dump(
                self.model_dump(mode="json"),
                f,
                allow_unicode=True,
                sort_keys=False,
                width=110,
            )

    @classmethod
    def from_yaml(cls, path: str | Path) -> "EditTimeline":
        with open(path, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f)
        return cls.model_validate(data)


# ============================================================================
# Upgraded Pipeline Contracts (DIT Ingest, Cast, Color, Mix, Graphics, Visual QC)
# ============================================================================


class DITIngestEntry(BaseModel):
    """Technical media probe & clock-drift normalized record cached by Stage 05 DITIngestAgent."""

    asset_id: str
    source_path: str
    filename: str
    media_type: Literal["video", "photo", "audio"]
    file_size_bytes: int = 0
    mtime_ns: int = 0
    file_hash: str = ""
    cache_hit: bool = False
    creation_time_raw: Optional[str] = None
    normalized_timestamp: str = ""
    camera_id: str = "primary_cam"
    clock_offset_sec: float = 0.0
    duration: float = 0.0
    width: int = 1920
    height: int = 1080
    fps: float = 30.0
    codec: str = "h264"
    color_primaries: str = "bt709"
    color_trc: str = "bt709"
    color_space: str = "bt709"
    pix_fmt: str = "yuv420p"
    is_hdr: bool = False
    is_log: bool = False
    has_audio: bool = False
    integrated_lufs: float = -24.0
    snr_db: float = 22.0
    has_diegetic_music: bool = False
    gps_lat: Optional[float] = None
    gps_lon: Optional[float] = None
    gps_alt: Optional[float] = None
    camera_make_model: Optional[str] = None
    exif_summary: Optional[str] = None
    preview_path: Optional[str] = None
    focal_point: tuple[float, float] = (0.5, 0.5)
    color_stats: dict[str, float] = Field(default_factory=dict)
    is_favorite: bool = Field(
        default=False,
        description="True if starred/favorited in Google Photos, Takeout, or EXIF Rating >= 4",
    )


class DITIngestManifest(BaseModel):
    """Stage 05 Output (dit_manifest.json): Deterministic media probing & clock-drift normalization manifest."""

    source_directory: str
    created_at: str
    cache_hits_count: int = 0
    cache_misses_count: int = 0
    camera_clock_offsets_sec: dict[str, float] = Field(default_factory=dict)
    entries: list[DITIngestEntry] = Field(default_factory=list)

    @property
    def cache_hits(self) -> int:
        return self.cache_hits_count

    @property
    def cache_misses(self) -> int:
        return self.cache_misses_count

    def to_json_file(self, path: str | Path) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(self.model_dump(mode="json"), indent=2, ensure_ascii=False), encoding="utf-8")

    @classmethod
    def from_json_file(cls, path: str | Path) -> "DITIngestManifest":
        return cls.model_validate(json.loads(Path(path).read_text(encoding="utf-8")))


class UtteranceLanguageTag(BaseModel):
    """Per-utterance spoken language classification and speaker assignment."""

    subclip_id: str
    start_sec: float = 0.0
    end_sec: float = 1.0
    language: Literal["zh", "en", "mixed", "other"] = "en"
    speaker_id: str = "cast_01"
    text: str = ""


class SubclipSubjectDetection(BaseModel):
    """Normalized subject/face bounding box [x1, y1, x2, y2] in [0, 1] for face-safe reframing."""

    subclip_id: str
    media_type: Literal["video", "photo"] = "photo"
    bbox: tuple[float, float, float, float] = (0.28, 0.14, 0.72, 0.72)
    face_center: tuple[float, float] = (0.50, 0.34)
    cast_ids: list[str] = Field(default_factory=list)
    detector: str = "haar_or_saliency"


class CastSubjectEntry(BaseModel):
    """Recurring speaker or on-camera family/cast member tracked across media_index.json."""

    cast_id: str
    label: str
    appearance_subclip_ids: list[str] = Field(default_factory=list)
    primary_languages: list[str] = Field(default_factory=list)
    utterance_count: int = 0
    representative_bbox: tuple[float, float, float, float] = (0.28, 0.14, 0.72, 0.72)


class CastManifest(BaseModel):
    """Stage 15 Output (cast_manifest.json): Recurring speakers/faces, utterance languages, and face bounding boxes."""

    project_title: str
    recurring_cast_count: int = 0
    languages_detected: list[str] = Field(default_factory=list)
    cast_members: list[CastSubjectEntry] = Field(default_factory=list)
    utterances: list[UtteranceLanguageTag] = Field(default_factory=list)
    subclip_detections: dict[str, SubclipSubjectDetection] = Field(default_factory=dict)

    @property
    def recurring_subjects(self) -> list[CastSubjectEntry]:
        return self.cast_members

    @property
    def utterance_languages(self) -> list[UtteranceLanguageTag]:
        return self.utterances

    def to_json_file(self, path: str | Path) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(self.model_dump(mode="json"), indent=2, ensure_ascii=False), encoding="utf-8")

    @classmethod
    def from_json_file(cls, path: str | Path) -> "CastManifest":
        return cls.model_validate(json.loads(Path(path).read_text(encoding="utf-8")))


class ClipColorTransform(BaseModel):
    """Per-clip color-space classification & 10-bit HLG diffuse-white transform specification."""

    clip_id: str
    source_path: str
    media_type: Literal["video", "photo"] = "video"
    input_classification: Literal[
        "bt2020_hlg_10bit",
        "bt2020_pq_10bit",
        "camera_log",
        "sdr_bt709_8bit",
        "srgb_still",
    ] = "sdr_bt709_8bit"
    transform_mode: str = "zscale_sdr_to_hlg_380nits"
    color_primaries: str = "bt709"
    color_trc: str = "bt709"
    color_space: str = "bt709"
    pix_fmt: str = "yuv420p"
    target_trc: str = "arib-std-b67"
    target_diffuse_white_nits: float = 380.0
    hdr_diffuse_white_nits: float = 380.0
    hdr_signal_ceiling: float = 0.98
    chapter_look: str = "archival_kodak_2383"
    wb_red_shift: float = 0.0
    wb_green_shift: float = 0.0
    wb_blue_shift: float = 0.0
    contrast: float = 1.04
    saturation: float = 1.04
    gamma: float = 1.00
    ffmpeg_filters: list[str] = Field(default_factory=list)
    ffmpeg_hdr_filters: list[str] = Field(default_factory=list)
    rationale: str = ""

    @model_validator(mode="after")
    def _sync_color_fields(self) -> "ClipColorTransform":
        if self.ffmpeg_filters and not self.ffmpeg_hdr_filters:
            self.ffmpeg_hdr_filters = list(self.ffmpeg_filters)
        elif self.ffmpeg_hdr_filters and not self.ffmpeg_filters:
            self.ffmpeg_filters = list(self.ffmpeg_hdr_filters)
        return self

    @property
    def input_color_class(self) -> str:
        return self.input_classification


class ColorTransformManifest(BaseModel):
    """Stage 40 Output (color_transform_manifest.json): Per-clip SDR/Log/HLG color pipeline manifest."""

    project_title: str
    hdr_delivery: bool = True
    target_transfer: str = "arib-std-b67"
    target_primaries: str = "bt2020"
    diffuse_white_nits: float = 380.0
    primary_film_stock_look: str = "archival_kodak_2383"
    zscale_available: bool = True
    shots_classified_count: int = 0
    clips: list[ClipColorTransform] = Field(default_factory=list)
    transforms: list[ClipColorTransform] = Field(default_factory=list)

    @model_validator(mode="after")
    def _sync_transform_lists(self) -> "ColorTransformManifest":
        if self.clips and not self.transforms:
            self.transforms = list(self.clips)
        elif self.transforms and not self.clips:
            self.clips = list(self.transforms)
        if self.shots_classified_count == 0 and self.clips:
            self.shots_classified_count = len(self.clips)
        return self

    def to_json_file(self, path: str | Path) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(self.model_dump(mode="json"), indent=2, ensure_ascii=False), encoding="utf-8")

    @classmethod
    def from_json_file(cls, path: str | Path) -> "ColorTransformManifest":
        return cls.model_validate(json.loads(Path(path).read_text(encoding="utf-8")))


class ClipAudioMixEntry(BaseModel):
    """Per-clip dialogue loudness normalization & crossfade specification."""

    clip_id: str
    roll_type: Literal["a_roll", "b_roll", "still"] = "b_roll"
    role_type: str = "b_roll"
    measured_lufs: float = -24.0
    target_lufs: float = -14.0
    applied_gain_db: float = 0.0
    linear_volume: float = 1.0
    has_diegetic_music: bool = False
    crossfade_sec: float = 0.33
    rationale: str = ""


class DuckingEnvelopeSegment(BaseModel):
    """Frame-accurate BGM attenuation segment generated by Stage 40 SoundDesignerMixerAgent."""

    start_sec: float = 0.0
    end_sec: float = 1.0
    mode: Literal["speech_duck", "nat_sound_bed", "diegetic_music_mute", "full_bgm"] = "full_bgm"
    bgm_attenuation_db: float = 0.0
    bgm_linear_gain: float = 1.0
    trigger_clip_id: Optional[str] = None
    reason: str = ""


class AudioMixManifest(BaseModel):
    """Stage 40 Output (audio_mix_manifest.json): Post-assembly dialogue LUFS, BGM ducking, and diegetic muting."""

    project_title: str
    target_dialogue_lufs: float = -14.0
    dialogue_target_lufs: float = -14.0
    nat_sound_bed_db: float = -20.0
    bgm_speech_duck_db: float = -14.0
    speech_duck_db: float = -14.0
    bgm_diegetic_duck_db: float = -30.0
    diegetic_music_duck_db: float = -30.0
    default_crossfade_sec: float = 0.33
    diegetic_music_clips_muted: int = 0
    clip_mix: list[ClipAudioMixEntry] = Field(default_factory=list)
    ducking_envelope: list[DuckingEnvelopeSegment] = Field(default_factory=list)
    bgm_ducking_segments: list[DuckingEnvelopeSegment] = Field(default_factory=list)
    ambient_beds_count: int = 0
    foley_accents_count: int = 0

    @model_validator(mode="after")
    def _sync_ducking_lists(self) -> "AudioMixManifest":
        if self.ducking_envelope and not self.bgm_ducking_segments:
            self.bgm_ducking_segments = list(self.ducking_envelope)
        elif self.bgm_ducking_segments and not self.ducking_envelope:
            self.ducking_envelope = list(self.bgm_ducking_segments)
        return self

    def to_json_file(self, path: str | Path) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(self.model_dump(mode="json"), indent=2, ensure_ascii=False), encoding="utf-8")

    @classmethod
    def from_json_file(cls, path: str | Path) -> "AudioMixManifest":
        return cls.model_validate(json.loads(Path(path).read_text(encoding="utf-8")))


class GraphicsOverlaySpec(BaseModel):
    """Consolidated Track V3 graphic overlay entry in graphics_manifest.json."""

    overlay_id: str
    style: TitleStyleType = "lower_third"
    theme: TitleThemeType = "apple_tv_glass"
    motion_preset: TitleMotionPresetType = "masked_rise"
    backdrop_blur: bool = False
    overlay_kind: str = "lower_third"
    text: str
    subtitle: str = ""
    timeline_start: float = 0.0
    duration: float = 3.2
    hdr_safe_clamped: bool = True
    peak_rgb_limit: int = 192
    peak_rgb_clamped: tuple[int, int, int] = (192, 192, 192)
    shadow_alpha_cap: int = 152
    bbox_norm: tuple[float, float, float, float] | list[float] = (0.10, 0.72, 0.90, 0.88)
    rationale: str = ""


class GraphicsManifest(BaseModel):
    """Stage 40 Output (graphics_manifest.json): Consolidated Track V3 overlays & bilingual subtitle typography."""

    project_title: str
    title_theme: TitleThemeType = "apple_tv_glass"
    hdr_safe_mode: bool = True
    hdr_safe_clamping: bool = True
    hdr_peak_code_value_8bit: int = 192
    primary_font_family: str = "PingFang SC"
    secondary_font_family: str = "Avenir Next"
    monospace_font_family: str = "Consolas"
    subtitle_count: int = 0
    bilingual_subtitles_count: int = 0
    overlays_count: int = 0
    overlays: list[GraphicsOverlaySpec] = Field(default_factory=list)

    @model_validator(mode="after")
    def _sync_graphics_counts(self) -> "GraphicsManifest":
        self.hdr_safe_clamping = self.hdr_safe_mode
        if self.overlays_count == 0 and self.overlays:
            self.overlays_count = len(self.overlays)
        if self.bilingual_subtitles_count == 0 and self.subtitle_count > 0:
            self.bilingual_subtitles_count = self.subtitle_count
        return self

    def to_json_file(self, path: str | Path) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(self.model_dump(mode="json"), indent=2, ensure_ascii=False), encoding="utf-8")

    @classmethod
    def from_json_file(cls, path: str | Path) -> "GraphicsManifest":
        return cls.model_validate(json.loads(Path(path).read_text(encoding="utf-8")))


class VisualQCIssue(BaseModel):
    """A visual or cut-boundary defect detected by Stage 55 ProxyWatchdownQCAgent."""

    issue_id: str = ""
    issue_type: Literal["black_flash", "frozen_frame", "overlay_overlap", "clipped_luminance", "audio_spike"] = (
        "overlay_overlap"
    )
    category: Optional[str] = None
    severity: Literal["info", "warning", "error", "critical"] = "warning"
    timeline_sec: float = 0.0
    timestamp_sec: float = 0.0
    chapter_id: Optional[str] = None
    clip_id: Optional[str] = None
    measured_value: float = 0.0
    details: str = ""
    description: str = ""
    auto_remediated: bool = False

    @model_validator(mode="after")
    def _sync_issue_fields(self) -> "VisualQCIssue":
        if not self.category:
            self.category = self.issue_type
        if self.timeline_sec > 0.0 and self.timestamp_sec == 0.0:
            self.timestamp_sec = self.timeline_sec
        if self.details and not self.description:
            self.description = self.details
        elif self.description and not self.details:
            self.details = self.description
        return self


class VisualQCReport(BaseModel):
    """Stage 55 Output (visual_qc_report.json): Proxy boundary & overlay QC watchdown report."""

    project_title: str
    passed_qc: bool = True
    passed: bool = True
    proxy_frames_sampled: int = 0
    sampled_cut_boundaries: int = 0
    sampled_overlay_frames: int = 0
    black_flashes_detected: int = 0
    black_flash_count: int = 0
    frozen_frames_detected: int = 0
    frozen_frame_count: int = 0
    overlay_overlaps_detected: int = 0
    overlay_overlap_count: int = 0
    clipped_luminance_blocks_detected: int = 0
    clipped_luminance_count: int = 0
    audio_cut_spikes_detected: int = 0
    audio_spike_count: int = 0
    issues: list[VisualQCIssue] = Field(default_factory=list)

    @model_validator(mode="after")
    def _sync_qc_counts(self) -> "VisualQCReport":
        self.passed = self.passed_qc
        self.black_flash_count = max(self.black_flash_count, self.black_flashes_detected)
        self.frozen_frame_count = max(self.frozen_frame_count, self.frozen_frames_detected)
        self.overlay_overlap_count = max(self.overlay_overlap_count, self.overlay_overlaps_detected)
        self.clipped_luminance_count = max(self.clipped_luminance_count, self.clipped_luminance_blocks_detected)
        self.audio_spike_count = max(self.audio_spike_count, self.audio_cut_spikes_detected)
        return self

    def to_json_file(self, path: str | Path) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(self.model_dump(mode="json"), indent=2, ensure_ascii=False), encoding="utf-8")

    @classmethod
    def from_json_file(cls, path: str | Path) -> "VisualQCReport":
        return cls.model_validate(json.loads(Path(path).read_text(encoding="utf-8")))


class MapWaypointSpec(BaseModel):
    """Geographic waypoint stop resolved from chapter EXIF GPS, offline gazetteer, or user brief."""

    waypoint_id: str
    chapter_id: str = ""
    label: str
    subtitle: str = ""
    lat: float
    lon: float
    alt_m: float = 0.0
    source: Literal["exif_gps", "gazetteer", "synthetic"] = "exif_gps"
    hero_thumbnail_path: Optional[str] = None
    via_points: list[tuple[float, float]] = Field(
        default_factory=list,
        description="Optional intermediate (lat, lon) corridor points leading into this stop for authentic rail/scenic routing.",
    )


class TravelMapSegmentSpec(BaseModel):
    """A single animated 2.5D cartography leg rendered to Track V2 (.mp4) or Track V3 PiP card."""

    segment_id: str
    leg_index: int = 0
    origin: MapWaypointSpec
    destination: MapWaypointSpec
    transport_mode: TransportModeType = "drive"
    distance_km: float = 0.0
    bearing_deg: float = 0.0
    style: str = "midnight_vox_atlas"
    placement: Literal["v2_flyover", "v3_pip"] = "v2_flyover"
    timeline_start: float = Field(default=0.0, ge=0.0)
    duration: float = Field(default=3.2, gt=0.2)
    rendered_clip_path: str = ""
    overlay_id: str = ""


class TravelMapManifest(BaseModel):
    """Stage 40 Output (travel_map_manifest.json): Resolved geographic waypoints & 2.5D cartography segments."""

    project_title: str
    enabled: bool = False
    travel_map_mode: TravelMapModeType = "auto"
    resolved_style: str = "midnight_vox_atlas"
    total_distance_km: float = 0.0
    waypoints: list[MapWaypointSpec] = Field(default_factory=list)
    segments: list[TravelMapSegmentSpec] = Field(default_factory=list)

    def to_json_file(self, path: str | Path) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(self.model_dump(mode="json"), indent=2, ensure_ascii=False), encoding="utf-8")

    @classmethod
    def from_json_file(cls, path: str | Path) -> "TravelMapManifest":
        return cls.model_validate(json.loads(Path(path).read_text(encoding="utf-8")))


class CloudMediaCandidateItem(BaseModel):
    """Scanned cloud or Google Takeout media candidate tracked across Two-Pass Smart Curation."""

    cloud_item_id: str
    source_provider: Literal["google_photos_browser", "google_photos_picker", "google_takeout"] = "google_photos_browser"
    filename: str
    mime_type: str = "image/jpeg"
    media_type: Literal["photo", "video"] = "photo"
    creation_time: str = ""
    width: int = 0
    height: int = 0
    fps: float = 0.0
    video_processing_status: str = "READY"
    camera_make_model: Optional[str] = None
    exif_summary: Optional[str] = None
    gps_lat: Optional[float] = None
    gps_lon: Optional[float] = None
    gps_alt: Optional[float] = None
    proxy_thumbnail_path: Optional[str] = None
    downloaded_path: Optional[str] = None
    taste_score: float = 7.5
    is_favorite: bool = Field(
        default=False,
        description="True if starred/favorited in Google Photos, Takeout, or EXIF Rating >= 4",
    )
    dhash: str = ""
    burst_group_id: Optional[str] = None
    burst_cluster_size: int = 1
    event_cluster_id: Optional[str] = None
    orientation: Literal["landscape", "portrait", "square", "unknown"] = "unknown"
    subject_category: str = ""
    mmr_score: float = 0.0
    duration_sec: float = 0.0
    selected_for_download: bool = True
    skip_reason: Optional[str] = None
    cache_hit: bool = False


class GooglePhotosSyncManifest(BaseModel):
    """Cloud ingestion & Two-Pass Smart Curation contract (google_photos_manifest.json)."""

    source_mode: Literal["google_photos_browser", "google_photos_picker", "google_takeout"] = "google_photos_browser"
    session_id: Optional[str] = None
    date_from: Optional[str] = None
    date_to: Optional[str] = None
    timezone_name: str = "UTC"
    download_policy: Literal["smart_two_pass", "download_all"] = "smart_two_pass"
    download_stage: Literal["planned_only", "completed"] = "completed"
    total_scanned_in_session: int = 0
    in_date_range_count: int = 0
    selected_photos_count: int = 0
    selected_videos_count: int = 0
    skipped_count: int = 0
    cache_hits_count: int = 0
    event_clusters_count: int = 0
    staged_media_dir: str = ""
    scan_contact_sheet_path: Optional[str] = None
    scan_contact_sheet_paths: list[str] = Field(default_factory=list)
    items: list[CloudMediaCandidateItem] = Field(default_factory=list)

    def to_json_file(self, path: str | Path) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(self.model_dump(mode="json"), indent=2, ensure_ascii=False), encoding="utf-8")

    @classmethod
    def from_json_file(cls, path: str | Path) -> "GooglePhotosSyncManifest":
        return cls.model_validate(json.loads(Path(path).read_text(encoding="utf-8")))


# ============================================================================
# YouTube Direct Publishing Contracts (Two-Step Confirmed Publish Flow)
# ============================================================================


YouTubePrivacyType = Literal["private", "unlisted", "public"]
YouTubeAuthModeType = Literal["auto", "browser", "oauth"]
VALID_YOUTUBE_PRIVACY: tuple[str, ...] = ("private", "unlisted", "public")


class YouTubeChapterEntry(BaseModel):
    """A single YouTube timestamp chapter entry formatted from timeline markers."""

    timestamp_sec: float = Field(ge=0.0)
    timecode: str
    title: str


class YouTubePublishDraft(BaseModel):
    """Prepared YouTube upload draft (youtube_publish_draft.json) awaiting user confirmation."""

    project_dir: str
    video_path: str
    video_size_bytes: int = Field(ge=0)
    video_mtime_ns: int = Field(ge=0)
    duration_sec: float = Field(default=0.0, ge=0.0)
    width: int = 0
    height: int = 0
    fps: float = 0.0
    is_hdr: bool = False
    title: str
    description: str
    tags: list[str] = Field(default_factory=list)
    category_id: str = "22"
    privacy_status: YouTubePrivacyType = "unlisted"
    self_declared_made_for_kids: bool = False
    default_language: str = "en"
    chapters: list[YouTubeChapterEntry] = Field(default_factory=list)
    thumbnail_path: Optional[str] = None
    captions_srt_path: Optional[str] = None
    upload_captions: bool = True
    auth_mode_requested: YouTubeAuthModeType = "auto"
    auth_mode_resolved: Literal["browser", "oauth"] = "browser"
    status: Literal["awaiting_confirmation", "published", "cancelled"] = "awaiting_confirmation"
    confirmation_token: str
    created_at: str
    warnings: list[str] = Field(default_factory=list)
    ask_question_tool_payload: dict[str, Any] = Field(default_factory=dict)

    def to_json_file(self, path: str | Path) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(self.model_dump(mode="json"), indent=2, ensure_ascii=False), encoding="utf-8")

    @classmethod
    def from_json_file(cls, path: str | Path) -> "YouTubePublishDraft":
        return cls.model_validate(json.loads(Path(path).read_text(encoding="utf-8")))


class YouTubePublishReceipt(BaseModel):
    """Completed YouTube publish receipt (youtube_publish_receipt.json)."""

    video_id: str
    watch_url: str
    studio_url: str
    auth_mode_used: Literal["oauth", "antigravity_browser", "browser_assisted"]
    title: str
    privacy_status: YouTubePrivacyType
    effective_privacy_status: str
    self_declared_made_for_kids: bool = False
    thumbnail_uploaded: bool = False
    captions_uploaded: bool = False
    video_size_bytes: int = 0
    confirmation_token: str
    published_at: str
    notes: list[str] = Field(default_factory=list)

    def to_json_file(self, path: str | Path) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(self.model_dump(mode="json"), indent=2, ensure_ascii=False), encoding="utf-8")

    @classmethod
    def from_json_file(cls, path: str | Path) -> "YouTubePublishReceipt":
        return cls.model_validate(json.loads(Path(path).read_text(encoding="utf-8")))

