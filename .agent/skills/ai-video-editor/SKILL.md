---
name: ai-video-editor
description: >-
  End-to-end 22-agent AI photo and video editing skill for Antigravity covering family travel, museum trips, vlogs, and unscripted highlights. Use whenever the user asks in Antigravity to inspect, curate, edit, revise, or render a folder of clips/photos, run interactive client intake and get the Director's length recommendation (30s-600s), scout/download royalty-free BGM, curate and annotate photos with aesthetic taste and smoked-glass museum plaques, apply 2.5D parallax and diptych photo effects, write editorial on-screen chapter titles (or voiceover narration when explicitly requested), pair vertical 9:16 videos into Live Video+Photo Diptychs, render GPS route progression maps, apply 10-bit DI camera color matching, synthesize spatial soundscapes, supervise editing quality with the Executive Movie Production Director, manage editing projects (create/load/reset), or render 4K 10-bit HLG HDR MP4 videos and NLE timelines (.fcpxml, .edl, .otio).
---

# AI Photo & Video Story Studio Skill (`ai-video-editor`)

## Overview

This skill makes **Google Antigravity** the primary creative director for a **22-Agent AI Film & Vlog Post-Production Studio** that transforms raw folders of multi-camera videos (`.MP4`, `.MOV`) and photos (`.JPG`, `.HEIC`, `.PNG`) into a **4K 10-bit HLG HDR Master Video (`final_story.mp4`)** plus professional NLE timelines (`timeline.fcpxml`, `timeline.edl`, `timeline.otio`).

> **Core Architectural Rule**:
> - **Anything mechanical** (contact-sheet grid rendering, FFmpeg segment slicing, ripple timecode shifting, LUFS audio ducking, RGB histogram & Kelvin white-balance measurement, EXIF GPS extraction, JSON/YAML contract serialization, MPS/OpenCL/VideoToolbox 4K encoding) is executed **programmatically** via [`scripts/ai_video_studio_skill.py`](scripts/ai_video_studio_skill.py).
> - **Anything requiring creativity, visual intelligence, or storytelling taste** (inspecting contact sheets to identify artworks/landmarks/expressions, choosing the Cold-Open Teaser Hook, pairing diptychs, writing luxury Criterion/museum editorial on-screen typography by default—or narration scripts only if requested—selecting chapter film-stock color looks, scoring spatial soundscapes, and interpreting user revision notes) is **performed by the Antigravity Agent** via `read_file`, `ask_question`, and parallel `invoke_subagent` calls.

All programmatic steps write structured JSON/YAML contracts to disk in `<project_dir>` via the skill's standalone helper CLI:
- **In-Repo Invocation (macOS / Linux)**: `.venv/bin/python .agent/skills/ai-video-editor/scripts/ai_video_studio_skill.py <subcommand>`
- **From Any Folder (Global Sync)**: `~/.gemini/config/skills/ai-video-editor/scripts/ai_video_studio_skill.py <subcommand>` (or via `.venv/bin/python`; auto-locates the project's `.venv` via `.workspace_root`)
- **Windows PowerShell**: `.venv\Scripts\python.exe .agent\skills\ai-video-editor\scripts\ai_video_studio_skill.py <subcommand>`
- **One-Command Environment Setup & Verification**: Run `./scripts/setup.sh` (macOS/Linux) or `.\scripts\setup.ps1` (Windows) to install `ffmpeg`, `libheif`, all Python/GPU packages, `google-antigravity`, and sync this skill globally; verify anytime with `.venv/bin/python -m video_editing_ai.cli doctor`.

---

## 1. Progressive Disclosure: 22 Sub-Agent Role Playbooks (`references/`)

Read only the specific reference file(s) needed for your current step or when spawning native Antigravity subagents via `define_subagent` / `invoke_subagent` (auto-synchronized from `AgentRegistry` via `python -m video_editing_ai.cli docs-sync`):

<!-- AGENT_REGISTRY_TABLE_START -->
| Stage | Role ID | Sub-Agent Class | Default | Contracts (`Requires -> Produces`) | Reference Playbook & Summary |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Stage 00** | `client_intake` | `ClientIntakeAgent` | `True` | *(root)* -> `creative_brief.json` | [references/00_client_intake_agent.md](references/00_client_intake_agent.md) — Interviews the client on story arc, tone, must-haves, and pacing to produce creative_brief.json. |
| **Stage 05** | `dit_ingest` | `DITIngestAgent` | `True` | `creative_brief.json` -> `dit_manifest.json` | [references/01a_dit_ingest_agent.md](references/01a_dit_ingest_agent.md) — Deterministic Digital Imaging Technician (DIT) ingest specialist that performs recursive media discovery, caches technical FFprobe/EXIF metadata by file hash + mtime, normalizes multi-camera DateTimeOriginal clock drift, and probes HDR/SDR color spaces and audio LUFS/SNR. |
| **Stage 05** | `music_supervisor` | `MusicSupervisorAgent` | `True` | `creative_brief.json` -> `bgm_selection.json` | [references/08_music_supervisor_agent.md](references/08_music_supervisor_agent.md) — Analyzes destination, story tone, and creative brief with AI to discover diverse royalty-free music tracks from live catalogs, curate a multi-track chapter suite, set mix levels, and master bgm_selection.json. |
| **Stage 10** | `culler` | `CullerAgent` | `True` | `creative_brief.json`, `dit_manifest.json` -> `media_index.json`, `annotations.yaml` | [references/01_culler_agent.md](references/01_culler_agent.md) — Consumes cached DIT ingest metadata, runs Whisper ASR, optical-flow camera stability & prosody peak analysis, filters operator filler chatter, splits multi-moment videos into golden windows with elastic usable_in/usable_out handles, and scores selects in media_index.json. |
| **Stage 10** | `audio_vibe` | `AudioVibeAgent` | `True` | `creative_brief.json`, `bgm_selection.json` -> `beat_grid.json` | [references/04_audio_vibe_agent.md](references/04_audio_vibe_agent.md) — Analyzes selected background music strictly for BPM, beat/downbeat grid, and musical energy sections (intro, verse, chorus_drop, outro) into beat_grid.json (delegating audio mixing to Stage 40 sound_mixer). |
| **Stage 15** | `photo_curator` | `PhotoCuratorAgent` | `True` | `creative_brief.json`, `media_index.json` -> `photo_curation.json` | [references/09_photo_curator_agent.md](references/09_photo_curator_agent.md) — Evaluates photos with human portrait perception (open-eye blink rejection, smile boost, subject-vs-bokeh sharpness), non-adjacent zoom-tolerant graph burst clustering, Submodular MMR diversity optimization, and CIE-Lab chromatic diptych pairing. |
| **Stage 15** | `cast_tracker` | `CastContinuityAgent` | `True` | `media_index.json` -> `cast_manifest.json` | [references/15_cast_tracker_agent.md](references/15_cast_tracker_agent.md) — Groups recurring family/cast speakers and faces across clips, tags spoken language per utterance (Mandarin vs. English from faster-whisper segments), and records normalized subject/face bounding boxes (x1, y1, x2, y2) in cast_manifest.json for face-safe Ken Burns framing. |
| **Stage 20** | `story_producer` | `StoryProducerAgent` | `True` | `creative_brief.json`, `media_index.json` -> `paper_edit.json` | [references/02_story_producer_agent.md](references/02_story_producer_agent.md) — Clusters culled selects into 2-8 chapters via spatio-temporal, GPS, and neural semantic boundaries, supports chronological_cinema, hero_journey, thematic_essay, and high_energy_reel story modes, pairs Track V2 cutaways via semantic similarity, sequences chapters with Five-Shot film grammar, and curates a non-duplicating 00:00-00:06 cold_open_hook in paper_edit.json. |
| **Stage 25** | `narrator_voiceover` | `NarratorVoiceoverAgent` | `True` | `creative_brief.json`, `paper_edit.json` -> `narration_script.json` | [references/10_narrator_voiceover_agent.md](references/10_narrator_voiceover_agent.md) — Big-budget documentary scriptwriter that writes brief, evocative narrative cues at chapter openings and finales (never colliding with live camera speech), delivered as luxury on-screen editorial typography by default or synthesized voiceover audio when explicitly requested. |
| **Stage 30** | `dialogue_editor` | `DialogueEditorAgent` | `True` | `paper_edit.json`, `media_index.json` -> `dialogue_selects.json` | [references/03_picture_editors.md](references/03_picture_editors.md) — Trims A-roll clips on word timestamps within usable_in/usable_out handles, sets -0.35s J-cut audio lead-ins, populates bilingual subtitles, and places Track V2 B-roll cutaways over spoken takes. |
| **Stage 30** | `montage_editor` | `MontageEditorAgent` | `True` | `paper_edit.json`, `beat_grid.json`, `media_index.json` -> `timeline.yaml` | [references/03_picture_editors.md](references/03_picture_editors.md) — Snaps B-roll and photo durations to beat_grid.json beats/downbeats, biases Ken Burns framing toward CastContinuityAgent subject bboxes, supports hybrid candid-reaction chapters, and executes chapter-scoped beat-preserving revisions. |
| **Stage 32** | `camera_operator` | `CameraOperatorAgent` | `True` | `media_index.json`, `paper_edit.json`, `timeline.yaml` -> `cinematography_report.json` | [references/11_camera_operator_agent.md](references/11_camera_operator_agent.md) — Big-budget camera operator and reframing specialist that pairs vertical 9:16 video clips with complementary vertical photos into Live Video+Photo Diptychs and applies optical stabilization to handheld walking B-roll. |
| **Stage 35** | `lead_editor` | `LeadAssemblyEditorAgent` | `True` | `paper_edit.json`, `media_index.json`, `beat_grid.json`, `timeline.yaml` -> `assembly_report.json`, `timeline.yaml` | [references/16_lead_editor_agent.md](references/16_lead_editor_agent.md) — Stitches chapter timelines into one continuous EditTimeline, inserts 0.35-0.75s J/L-cut audio bridges across chapter transitions, keeps Track A3 BGM continuous across chapters, and clamps V1/V2 trims within usable_in/usable_out handles. |
| **Stage 40** | `title_designer` *(alias: `motion_graphics`)* | `MotionGraphicsTitleAgent` | `True` | `creative_brief.json`, `paper_edit.json`, `timeline.yaml` -> `graphics_manifest.json`, `motion_graphics_plan.json` | [references/12_motion_graphics_agent.md](references/12_motion_graphics_agent.md) — Art-directs and consolidates Track V3 overlays across 6 Cinema Title Themes and 12 kinetic qtrle/card archetypes (knockout stencil opening, magazine chapter plates, curved GPS ribbons, travel map PiP telemetry cards, editorial wall-notes, credits colophon, frosted glass lower-thirds & quote badges with live backdrop blur), renders Cinema 2.5D Travel Map flyover cutaways onto Track V2 when multi-stop journeys exist, configures bilingual/word-highlighted subtitles, and clamps RGBA peak white to ~203-nit HDR diffuse white. |
| **Stage 40** | `vfx_designer` | `VFXAgent` | `True` | `paper_edit.json`, `beat_grid.json`, `timeline.yaml` -> `vfx_manifest.json` | [references/06_vfx_agent.md](references/06_vfx_agent.md) — AI-guided Stage-40 specialist that adds warm golden glow, subtle portrait vignettes, and beat-drop contrast pops to timeline.effects_track and writes vfx_manifest.json. |
| **Stage 40** | `hdr_colorist` *(alias: `colorist`)* | `HDRColoristAgent` | `True` | `media_index.json`, `paper_edit.json`, `timeline.yaml` -> `color_transform_manifest.json`, `color_grade_plan.json` | [references/13_colorist_agent.md](references/13_colorist_agent.md) — Inspects per-clip color tags (10-bit BT.2020 HLG vs. Camera Log vs. 8-bit BT.709/sRGB stills) from media_index.json, maps SDR clips & stills to ~203-nit HLG diffuse white (~75% HLG signal), and writes color_transform_manifest.json. |
| **Stage 40** | `sound_mixer` *(alias: `sound_designer`)* | `SoundDesignerMixerAgent` | `True` | `media_index.json`, `paper_edit.json`, `beat_grid.json`, `timeline.yaml` -> `audio_mix_manifest.json`, `sound_design_plan.json` | [references/14_sound_designer_agent.md](references/14_sound_designer_agent.md) — Post-assembly re-recording mixer that normalizes dialogue clips toward -14 LUFS, generates frame-accurate BGM ducking (-14 dB under speech, -20 dB Nat-Sound under pure B-roll, and <=-28 dB deep muting during has_diegetic_music clips), applies 0.33s audio crossfades, and synthesizes spatial foley/ambience stems. |
| **Stage 42** | `color_grader` *(alias: `di_colorist`)* | `CinemaColorGradingAgent` | `False` | `timeline.yaml` -> `color_grade_plan.json` | [references/19_color_grading_agent.md](references/19_color_grading_agent.md) — Measures multi-frame Planckian colorimetry across videos and still photos, solves 3-way Lift/Gamma/Gain camera matching, synthesizes 33x33x33 .cube 3D LUTs, and emits lookbook and RGB Parade scopes sheets while keeping synthetic graphics color-bypassed. |
| **Stage 50** | `showrunner` | `ShowrunnerAgent` | `True` | `creative_brief.json`, `paper_edit.json`, `timeline.yaml` -> `pacing_audit.json`, `timeline.yaml`, `storyboard.md` | [references/05_showrunner_agent.md](references/05_showrunner_agent.md) — Deterministic compliance and pacing validator that verifies creative_brief.json must-haves, flags >3 consecutive static stills, flags pure B-roll >4.5s, checks timeline gaps/overlaps, and emits chapter-scoped RevisionDirectives without mutating montage cuts off the beat grid. |
| **Stage 55** | `visual_qc` | `ProxyWatchdownQCAgent` | `True` | `pacing_audit.json`, `timeline.yaml` -> `visual_qc_report.json` | [references/17_visual_qc_agent.md](references/17_visual_qc_agent.md) — Runs between Stage 50 (showrunner) and Stage 60 (production_director), sampling low-resolution boundary frames around cuts and Track V3 overlays to detect black flashes, frozen tail frames, subtitle/lower-third bounding-box overlaps, clipped luminance blocks, and uncrossfaded audio cut spikes. |
| **Stage 60** | `production_director` | `ProductionDirectorAgent` | `True` | `creative_brief.json`, `paper_edit.json`, `pacing_audit.json`, `visual_qc_report.json`, `timeline.yaml` -> `director_review.json`, `timeline.yaml`, `storyboard.md` | [references/07_production_director_agent.md](references/07_production_director_agent.md) — Sole creative sign-off gatekeeper evaluating pacing_audit.json and visual_qc_report.json against the 6-dimension cinematic rubric, issuing beat-preserving chapter-scoped RevisionDirectives when needed, and writing director_review.json. |
| **Stage 65** | `nle_exporter` | `NLEExportAgent` | `True` | `timeline.yaml` -> `timeline.fcpxml` | [references/18_nle_exporter_agent.md](references/18_nle_exporter_agent.md) — Emits a frame-accurate timeline.fcpxml (FCPXML 1.11 for DaVinci Resolve & Final Cut Pro) mapping Track V1 spine, V2 connected B-roll cutaways, V3 title lanes, A1-A3 audio lanes, and chapter markers alongside EDL, OTIO, SRT, and ASS sidecars. |
<!-- AGENT_REGISTRY_TABLE_END -->

Additional rendering & contract schema specification: [references/10_contracts_and_rendering.md](references/10_contracts_and_rendering.md)

---

## 2. Six-Phase End-to-End Editing Workflow

When the user asks you to edit a video from a media folder, follow these 6 phases:

### Phase 1: Project Setup, Zero-Setup Fast Google Photos Picking & Media Inspection (`sync-google-photos`, `apply-cloud-picks`, `inspect-library`, `project`)
When the user points you to **Google Photos** with a date range (`YYYY-MM-DD` to `YYYY-MM-DD`) or Album URL instead of a local directory, use the **Zero-Setup Fast Browser Picking** workflow by default (zero Google Cloud `client_secret.json` setup required, and browser downloads retain **100% original EXIF GPS & QuickTime locations** for 2.5D Travel Maps):
1. **Generate Zero-Setup Deep-Links & Batch Playbook**:
   ```bash
   .venv/bin/python .agent/skills/ai-video-editor/scripts/ai_video_studio_skill.py sync-google-photos --search-url-only --date-from 2026-07-01 --date-to 2026-07-07
   ```
   Returns `search_url`, `favorites_search_url`, `videos_search_url`, `max_items_per_zip` (`450`), and exact batch instructions.
2. **Proven Two-Step Google Photos Curation & Small-Batch Download Routine (Default Browser Workflow)**:
   - Launch `invoke_subagent(TypeName="browser", Model="flash", ...)` on `https://photos.google.com` (or `search_url` / `--album-url`). If redirected to Google Sign-In (`accounts.google.com`), pause and ask the user to log in inside the browser pane, then call `send_message` on the same subagent `conversationId` to resume.
   - **Step 1 — Browse Overview Previews First to Understand Timeline & Pick Good Media**:
     - Work cleanly in ONE tab on the **main library timeline (`photos.google.com`)** + sidebar **Favorites** tab (keep `Include: Shared with me` unchecked when partner-shared photos are already saved in the main library; keep **Photo Stacks** ON). This avoids Google Photos search RPC (`EzkLib`) gRPC `[8] RESOURCE_EXHAUSTED` rate-limits and Person+Date search returning 0 results.
     - Scroll/scrub through the preview grid across the target date range (jumping briskly across months/chapters with the right-hand timeline scrubber) to **understand the chronological timeline, trips, and events first**, then **pick only the good, story-worthy photos & videos** (skipping burst duplicates, blurry frames, screenshots, and whiteboard/utility clutter BEFORE downloading).
   - **Step 2 — Download Curated Picks One-by-One or in Small Batches (`5–15` items)**:
     - Download your picked highlights **in small curated batches (`5–15` items per `Shift+D` / `⋮ -> Download` ZIP)** or **one-by-one** so you never trigger Google Photos' oversized-ZIP `accounts.google.com` download-redirect error.
     - Visit the sidebar **Favorites** tab for the target date range, download starred highlights as a dedicated small ZIP, and pass those filenames via `--favorites` for guaranteed selection immunity.
3. **Parallel Ingest, Dedup & Pass-1.5 AI Vision Rescue Gate (`sync-google-photos` → `apply-cloud-picks`)**:
   - Ingest all curated browser-downloaded ZIPs in parallel (retaining 100% original EXIF timestamps & GPS, suppressing Live Photo `.MOV` micro-clips & exact duplicates, and performing cross-camera GPS inheritance). For pre-curated small-batch downloads (~60–150 standout items), pass `--download-all` so every hand-picked highlight is staged into `<project_dir>/cloud_media/` for full contact-sheet & 22-agent review; for bulk uncurated dumps, pass `--plan-only` to run Event-Clustered Submodular MMR (`1.6×` recall headroom) + `5×4` scan sheets (`cloud_scan_sheet_*.jpg`) first:
     ```bash
     .venv/bin/python .agent/skills/ai-video-editor/scripts/ai_video_studio_skill.py sync-google-photos --project-dir "<project_dir>" --from-downloads "<zip_or_dir_of_zips>" --date-from 2026-06-01 --date-to 2026-08-31 --favorites "<starred_filenames>" --download-all
     ```
   - Inspect the paginated `5×4` scan sheets (`<project_dir>/contact_sheets/cloud_scan_sheet_01.jpg`, `02.jpg`, ...) via `read_file` to rescue any standout `RUNNER-UP` shots or drop unwanted frames, then finalize `<project_dir>/cloud_media/` staging (or Pass-2 Picker/Takeout extraction):
     ```bash
     .venv/bin/python .agent/skills/ai-video-editor/scripts/ai_video_studio_skill.py apply-cloud-picks --project-dir "<project_dir>" --overrides-json "{\"select\":[\"#07\"],\"skip\":[\"#12\"]}"
     ```
4. **CLI System Browser Watcher / Optional OAuth Picker / Lazy Takeout ZIP**:
   - Running `sync-google-photos --project-dir "<project_dir>" --date-from ... --date-to ...` (without `--from-downloads`) opens `photos.google.com/search/...` in the user's browser and watches `~/Downloads` until `Photos*.zip` finishes (or uses the pooled HTTP/2 Picker API if optional OAuth credentials were configured, or `--takeout <zip_or_dir>` with Lazy Two-Pass ZIP extraction that never extracts skipped videos).
   - You can also pass `--google-photos --date-from ... --date-to ...` (or `--from-downloads` / `--google-takeout`) directly to `inspect-library` or `run-pipeline`.

Scan the raw (or cloud-staged) media folder to detect video/photo counts, EXIF camera models, and the **Executive Director's Recommended Video Length (`30s–600s`)**:
```bash
.venv/bin/python .agent/skills/ai-video-editor/scripts/ai_video_studio_skill.py inspect-library --media-dir "<media_dir>" --project-dir "<project_dir>" --prompt "<user_prompt>"
```
- Read `<project_dir>/library_inspection.json` to inspect `director_duration_recommendation` (`director_recommended_duration_sec`, `recommended_photo_plates`, `director_duration_rationale`).
- To create, load, list, or reset a project workspace:
  ```bash
  .venv/bin/python .agent/skills/ai-video-editor/scripts/ai_video_studio_skill.py project --action create --name "Featured Story" --media-dir "<media_dir>" --project-dir "<project_dir>"
  ```

### Phase 2: Interactive Multi-Choice Client Intake & Director Recommendations (`ask_question` & `intake-refine`)
Read `ask_question_tool_payload` from `<project_dir>/library_inspection.json` and call Antigravity's native `ask_question` tool to present interactive single-choice and **multi-select (`is_multi_select: true`)** questions with `(Recommended)` prefixed on the Director's context-aware recommendations (covering Target Duration `30s–600s`, Multi-Select 10-Mode Photo Effects Suite, Soundtrack Direction, and Multi-Select Must-Include Chapters). Then run `intake-refine` to lock `creative_brief.json`:
```bash
.venv/bin/python .agent/skills/ai-video-editor/scripts/ai_video_studio_skill.py intake-refine --media-dir "<media_dir>" --project-dir "<project_dir>" --prompt "<user_prompt>" --duration 155 --photo-mode anamorphic_lens_breathe --photo-modes "anamorphic_lens_breathe,cinema_gate_reveal,telephoto_rack_dolly,golden_projector_burn,optical_tilt_shift,cinema_iris_vignette_pull,noir_chiaroscuro_sweep,cinema_shutter_whip,venetian_sunbeam_pan,prism_glass_refraction,widescreen_diptych_story,diptych_frame,full_bleed" --overlay-fxs "architectural_window_dapple,golden_light_leak,museum_spotlight,champagne_bokeh,nostalgic_film_grain,anamorphic_streak,prism_chromatic_edge,velvet_vignette_rembrandt,fine_art_rag_texture" --bgm-mood auto_match
```

### Phase 3: Run the 22-Agent Pipeline & Delegate Creative Curation in Antigravity
- **Parallel Antigravity Subagent Delegation (`invoke_subagent`)**: For large multi-chapter shoots, Antigravity can launch specialist `research` / `self` subagents in parallel seeded with the matching `.agent/skills/ai-video-editor/references/*.md` playbooks (`PhotoCurator`, `StoryProducer`, `ProductionDirector`), while running deterministic scripts via `.venv/bin/python .agent/skills/ai-video-editor/scripts/ai_video_studio_skill.py`.
- **Option A — Full 22-Agent Pipeline + Contact Sheet Generation (`run-pipeline`)**:
  ```bash
  .venv/bin/python .agent/skills/ai-video-editor/scripts/ai_video_studio_skill.py run-pipeline --media-dir "<media_dir>" --project-dir "<project_dir>" --prompt "<user_prompt>" --duration 155 --photo-mode parallax_gallery --render
  ```
  (Pass `--no-render --fast-prep`—or `--skip-whisper` / `--skip-auto-bgm`—when preparing contracts first for interactive Antigravity curation & BGM scouting.)
- **Option B — 3-Stage Joint Story + Quality Visual Curation (`render-event-boards` → Parallel Chapter Review → `render-loupe-sheets` → `apply-vision-curation`)**:
  1. **Mechanical Step (`render-contact-sheets` / `render-event-boards`)**: Pre-ranked via local CLIP/SigLIP neural vision + dual-camera GPS inheritance + anti-chaining bursts + Event-Clustered Joint Video+Photo MMR (`video_overlap_similarity` penalty), then render paginated `5x4` sheets (pass `--max-items 0` for 100% of unique moments) AND joint per-event boards (`event_01_board.jpg`, ... showing 3-frame video filmstrips alongside every unique photo in that event):
     ```bash
     .venv/bin/python .agent/skills/ai-video-editor/scripts/ai_video_studio_skill.py render-contact-sheets --project-dir "<project_dir>" --max-items 0 --with-event-boards
     .venv/bin/python .agent/skills/ai-video-editor/scripts/ai_video_studio_skill.py render-event-boards --project-dir "<project_dir>"
     ```
  2. **AI Agent Parallel Chapter Triage**: Call `read_file` (or spawn parallel `invoke_subagent` chapter reviewers) on `contact_sheets/event_boards/event_*_board.jpg` + `video_subclips_sheet*.jpg`. Pick complementary story roles per chapter (`establishing`, `hero_emotion`, `detail`, `diptych_pair`, `closer`) that don't duplicate existing video clips.
  3. **High-Res 2x2 Loupe Finalist & Burst Verification (`render-loupe-sheets`)**: Render crisp `928x632` `2x2` loupe sheets (`loupe_sheet_01.jpg`, ...) with `220x220` 1:1 portrait face crops and side-by-side burst alternatives (`[HERO]` vs `[ALT 1]`/`[ALT 2]`) to verify eye sharpness and swap to stronger frames via `"replaces"`:
     ```bash
     .venv/bin/python .agent/skills/ai-video-editor/scripts/ai_video_studio_skill.py render-loupe-sheets --project-dir "<project_dir>"
     ```
  4. **Mechanical Persistence Step (`apply-vision-curation` & `apply-video-curation`)**: Write your final slate (`#E*`, `#L*`, or `#01` tile IDs, `"replaces"` swaps, `"story_role"`, captions, and presentation modes) into `photo_curation.json`, `media_index.json`, and `timeline.yaml`:
     ```bash
     .venv/bin/python .agent/skills/ai-video-editor/scripts/ai_video_studio_skill.py apply-vision-curation --project-dir "<project_dir>" --overrides-json "[{\"tile_id\":\"#L01\",\"selected\":true,\"story_role\":\"hero_emotion\",\"replaces\":\"ph_still_004\",\"recommended_photo_mode\":\"curator_loupe\",\"overlay_fx\":\"museum_spotlight\",\"caption_title\":\"Curated Architectural Detail\",\"caption_subtitle\":\"Gallery Exhibition Study\"}]"
     .venv/bin/python .agent/skills/ai-video-editor/scripts/ai_video_studio_skill.py apply-video-curation --project-dir "<project_dir>" --overrides-json "{\"videos\":{\"vid_broll_01\":{\"in_tc\":1.0,\"out_tc\":7.5,\"recommended_transition\":\"dissolve\",\"annotation_title\":\"Opening Establishing Vista\",\"annotation_subtitle\":\"Panoramic Tracking Shot\"}}}"
     ```
- **Option C — AI-Directed Cold-Open Teaser Hook (`0.0s–3.8s`) & Story Architecture (`apply-story-plan`)**:
  1. Read `<project_dir>/candidate_story_digest.json` and `<project_dir>/contact_sheets/video_subclips_sheet.jpg` to choose the most emotionally magnetic 3.0s–3.8s **Cold-Open Teaser Hook (`clip_000_hook`)** before the Main Title Card (`title_opening`).
  2. Apply your creative story plan overrides and optionally reassemble `timeline.yaml`:
     ```bash
     .venv/bin/python .agent/skills/ai-video-editor/scripts/ai_video_studio_skill.py apply-story-plan --project-dir "<project_dir>" --overrides-json "{\"cold_open_subclip_id\":\"vid_broll_01\",\"cold_open_hook_caption\":\"Opening Teaser Hook\"}" --reassemble-timeline
     ```
- **Option D — Dedicated Royalty-Free BGM Scouting & Full-Length Mastering Agent (`scout-bgm` & `apply-bgm-plan`)**:
  1. **Mechanical Step**: Search and download royalty-free candidate tracks from online catalogs (Pixabay Music / Incompetech 1,443-track CC-BY API / Public Domain) and measure each candidate's exact `duration_sec`, `mean_volume_db`, and `tempo_bpm`:
     ```bash
     .venv/bin/python .agent/skills/ai-video-editor/scripts/ai_video_studio_skill.py scout-bgm --project-dir "<project_dir>" --keywords "cinematic,chamber,waltz,piano,documentary" --mood-profile classical_chamber_documentary
     ```
  2. **AI Agent Creative Step**: Read `<project_dir>/bgm_candidates.json` (or delegate to a dedicated BGM subagent via `invoke_subagent`) to pick the best single track or **Multi-Chapter BGM Suite** matching the emotional progression of the chapters.
  3. **Mechanical Mastering Step**: Chain/crossfade the selected tracks and master to **100% of `timeline.total_duration`** with broadcast **EBU R128 (`-14.0 LUFS`)** loudness normalization so the music never ends early and sits at a warm, vibrant volume:
     ```bash
     .venv/bin/python .agent/skills/ai-video-editor/scripts/ai_video_studio_skill.py apply-bgm-plan --project-dir "<project_dir>" --tracks "valse_gymnopedie.mp3,evening_debussy_chamber.mp3" --target-lufs -14.0 --bgm-volume 0.90
     ```
- **Documentary Reading-Paced Scene Durations, 16 Premium Photo Modes, 2.5D Travel Maps & Unified Frosted-Glass Captions**:
  - For annotated educational/travel scenes, give viewers comfortable reading time (`160–180 WPM` + visual appreciation): **`5.5s–6.8s`** per photo plate and **`6.5s–9.0s`** per video clip.
  - Attach `caption_title`, `caption_subtitle`, and `camera_badge` directly to `item.ken_burns` on both `photo` and `video` clips so the renderer composites a single unified **Smoked-Glass Museum Plaque** (avoiding redundant overlapping Track V3 subtitle boxes).
  - Preview all **Travel Map Cartography Styles** (`satellite_hybrid_4k`, `google_road_navigator`, `aerial_relief_hybrid`, `midnight_vox_atlas`, `archival_expedition_parchment`, `kinfolk_minimal_monograph`) with `preview-travel-maps --project-dir "<project_dir>"` or render/splice individual per-stop Google Earth dynamic-zoom legs (`dynamic_zoom=True`, `bank_deg=0.0`, OSRM `foot`/`driving` routing):
    - **Flights vs. Dense Cities (`midnight_vox_atlas` / `satellite_hybrid_4k`)**: Great-Circle Polar arc with 3D globe cruise (`z=3.6`) for long-haul flights and Kelvin-wake ferries (`boat`, softened non-CLAHE `satellite_hybrid_4k`). For **dense Asian/urban cities** (e.g., Tokyo) where raw satellite rooftops look like noisy monochrome static, prefer **`midnight_vox_atlas`** (`World_Dark_Gray_Base` + `World_Dark_Gray_Reference` labels up to `z_tile<=16`), rendered at **`2560x1440`–`3840x2160`** with a sleek 4x-supersampled **glowing beacon dot** (`_draw_glow_beacon_dot`) for `train`/`walk` markers instead of chunky rectangular sprites, and **quintic smootherstep** camera glide over calm **`5.8s–6.5s`** durations (`10%` origin dwell -> `76%` glide -> `14%` settle).
    - **Exact Gate Coordinates & 2-Stop Focus**: Snap landmark waypoints to public street gates/entrances (never interior park centers that trigger distant OSRM road loops) and focus `[origin, dest]` cleanly per leg so landmarks stay framed without high-speed whip pans.
    - **Paced Per-Stop Interleaving (`--placement v1_interlude --leg-index k`)**: Never rush all stops back-to-back before showing the footage; render individual legs from the full multi-stop `waypoints` JSON (`render-travel-map --waypoints-json stops.json --leg-index k --duration 6.0 --with-audio`) and cut each leg right before that stop's photos & videos (`edit-cut --action insert-travel-map --placement v1_interlude --clip-id <stop_opener_id>`), leaving V1 `caption_title=""` and avoiding `mg_route_*` / lower-third overlaps.
  - **Editorial Opening Title & CJK Bookends (`hero_opening_card`)**: Avoid `knockout_stencil_opening` over dim/cluttered indoor murals or signs; use **`hero_opening_card`** (radial dark scrim, champagne diamond rule, feathered shadow halo, `Yu Mincho` CJK serif) over a clean architectural/skyline frame (`dsc` dusk/corridor/vista). Use crisp `"02"`/`"03"`/`"04"` Latin badge numerals on `magazine_chapter_plate`, and end `credits_colophon_card` on a serene twilight landscape (never cluttered signs/menus).
  - **HDR Exposure Calibration (`diffuse_white_nits = 203.0` ITU-R BT.2408)**: Keep SDR-to-HLG `npl=203` for normal sRGB camera photos (`DSC*`, `PXL*`, `IMG*`) so highlights, skin tones, and skies remain rich and balanced (never push `diffuse_white_nits` to `880` nits on normal photography, which overexposes sRGB by >+2 stops).
  - **Immersive Full-Screen Presentation & Studio Defaults**:
    - **Photos (`DEFAULT_IMMERSIVE_PHOTO_MODES`)**: Default to **full-screen 16:9 cinematic optical photo effects** (`anamorphic_lens_breathe`, `cinema_gate_reveal`, `telephoto_rack_dolly`, `golden_projector_burn`, `optical_tilt_shift`, `cinema_iris_vignette_pull`, `noir_chiaroscuro_sweep`, `cinema_shutter_whip`, `venetian_sunbeam_pan`, `prism_glass_refraction`, `widescreen_diptych_story`, `diptych_frame`, `full_bleed`) so images fill the 4K canvas. Bordered museum mattes (`passepartout_shadowbox`, `kinfolk_linen_folio`, `museum_acrylic_float`, `polaroid_scrapbook`) remain available opt-in.
    - **Vertical Videos (`9:16`)**: Composite standalone portrait videos **borderless at 100% frame height (`fg_h == height`)** with soft horizontal edge feathering over the ambient darkroom bokeh wings (no thick cream/charcoal rectangular picture-frame pads), and keep `can_zero_copy_vt` disabled whenever `rotation % 360 != 0` so rotated HLG mobile clips decode upright without stretching.
    - **Action-Peak & Event-Coverage Curation**: Prefer localized foreground action bursts (splashes, jumps, stage performances) + live diegetic music/concert clips without slow-motion audio distortion (`speed: 1.0` on live family/concert sound), split multi-act performance clips into up to 4 temporal windows, and enforce per-day / per-event highlight coverage so distinct trip days (e.g., concerts or shows) are never dropped.
    - **Multi-Round Director ↔ Critical Reviewer Loop & Native Typography**: Validate all text overlays against FreeType `.notdef` tofu bitmaps (`_font_has_glyphs`), wrap trans-Pacific flight routes across the antimeridian (`dateline_wrap`), and iterate storyboard/cuts with a Critical Film Reviewer until unanimous approval before 4K HDR render.
  - Curate a diverse choreography of the **37 Active GPU-Accelerated Photo Presentation Modes (`mode`)** (all running on CUDA/MPS FP16 with smooth `C²` quintic easing & sub-pixel motion, paired with adaptive `surface_palette`: `auto`, `warm_linen`, `gallery_white`, `obsidian_slate`) and **11 Composable Atmospheric Finishers (`overlay_fx`)** across chapters (preview all modes side-by-side in a 5×8 showcase sheet via `preview-photo-effects --project-dir "<project_dir>"`), with zero neural depth-mask cutout artifacts:
    - **15 New Premium & Creative Modes**: `swiss_monograph_grid` (64/36 Taschen architectural spread + live macro detail inset), `editorial_bookspread` (open hardcover coffee-table spread with 3D concave spine lighting), `gallery_wall_triptych` (museum hanging wall trio with 3 directional overhead track-light cones), `archival_lightbox_strip` (backlit 120 medium-format positive film strip on 5000K obsidian darkroom light table), `optical_tilt_shift` (zero-artifact 4×5 Scheimpflug optical plane-of-focus sweep), `darkroom_developer_reveal` (two-stage silver-gelatin darkroom emergence -> warm radial color bloom), `cinema_gate_reveal` (35mm 2.39:1 matte-box curtain opening + integrated lower-letterbox typography), `prism_glass_refraction` (handheld crystal prism outer-edge optical refraction bevel, center 80% tack-sharp), `venetian_sunbeam_pan` (diagonal slatted golden-hour sunbeams + sunlit floating dust motes), `vintage_postcard_deck` (tactile European linen travel postcards sliding apart with margin postmark), `viewfinder_shutter_snap` (live optical camera viewfinder lock -> 85ms dark shutter blink -> gallery matte print), `accordion_leporello_fold` (3-panel 3D Japanese/Swiss concertina accordion photo book unfolding), `film_strip_sprocket_glide` (vertical 35mm Kodak Vision3 cinema film strip rolling through a projector gate), `museum_acrylic_float` (frameless Diasec acrylic float mount with brass standoffs & swinging cast shadow), `kinetic_triptych_reveal` (staggered 3-beat counter-directional vertical editorial column reveal).
    - **22 Classic Modes (Preserved Intact & Smoothed with `C²` Quintic Sub-Pixel Motion)**: `passepartout_shadowbox` (cotton-rag/obsidian museum mat with 45-degree bevel & recessed inner window crop), `kinfolk_linen_folio` (asymmetric `58/42` monograph spread with hairline rules & serif folio notes), `panoramic_frieze_scroll` (continuous horizontal gallery glide across paired matted prints), `atelier_layered_duo` (two 0-degree orthogonal matted prints with differential 2D parallax), `leica_frame_finder` (rangefinder brightline corners gently locking onto the subject), `archival_color_bloom` (selenium B&W -> depth-free optical focal living color bloom), `parallax_gallery` (dual-plane museum float), `floating_tilt_plate` (3D perspective projective orbit), `glassmorphic_pedestal` (frosted acrylic vitrine + live backdrop refraction), `contact_sheet_zoom` (`3x2` darkroom contact sheet -> hero push-in), `split_diopter_focus` (`54/46` wide + `2.2x` optical macro split), `medium_format_slide` (`6x6` 120 film transparency mount + notches), `criterion_atelier_split` (3-viewport asymmetric bento grid), `triptych_cinematic` (3-panel staggered storyboard), `polaroid_scrapbook` (tilted vintage instant-film print stack), `curator_loupe` (`1.65x` optical magnifying spotlight), `editorial_magazine` (asymmetric `62/38` luxury monograph spread), `cinema_anamorphic` (`2.39:1` widescreen + 35mm highlight halation), `diptych_frame`, `gallery_frame`, `full_bleed`, `links_white_matte`.
    - **Finishers (`overlay_fx`)**: `architectural_window_dapple`, `golden_light_leak` (black-preserving screen blend), `champagne_bokeh` (soft elliptical anamorphic bokeh), `museum_spotlight`, `nostalgic_film_grain`, `anamorphic_streak`, `prism_chromatic_edge`, `velvet_vignette_rembrandt`, `fine_art_rag_texture`, `halation_bloom_35mm`, `caustic_water_shimmer` (dual phase-drifting animated water caustics), `none`.

### Phase 4: Surgical Timeline Revisions (`edit-cut`) & Fast 2-Second Segment Previews (`render-segment`)
When the user asks for targeted edits (e.g., *"trim the second clip by 1.5s"*, *"drop clip_005"*, *"change the plaque on clip_003"*, *"lower BGM volume under speech"*), **never re-run the entire 22-agent pipeline**:
1. **AI Agent Creative Step**: Read `<project_dir>/timeline.yaml` and translate the user's natural-language feedback into surgical operation(s) (`update-plaque`, `trim`, `drop`, `swap`, `move`, `set-cold-open`, `audio-mix`).
2. **Mechanical Ripple Edit (`edit-cut`)**: Execute the surgical edit with automatic downstream ripple-shifting across V1, V2, V3 titles, VFX, markers, and subtitles:
   ```bash
   .venv/bin/python .agent/skills/ai-video-editor/scripts/ai_video_studio_skill.py edit-cut --project-dir "<project_dir>" --action trim --clip-id clip_001 --delta-sec -1.0
   ```
3. **Mechanical Fast Segment Render (`render-segment`)**: Render only the affected `[start_sec, end_sec]` window in ~2 seconds (`720p` fast preview or `--full-quality` 4K HLG HDR) and inspect frames via `read_file`:
   ```bash
   .venv/bin/python .agent/skills/ai-video-editor/scripts/ai_video_studio_skill.py render-segment --project-dir "<project_dir>" --start 0 --end 10 --fast-preview --extract-frames "1,5,8"
   ```

### Phase 5: Executive Movie Production Director Visual Screening (`render-screening-sheet` & `director-audit`), Optional DI Color Grading & Full 4K HDR Render (`render-video`)
1. Render the **4x3 Multimodal Director Screening Sheet** (`<project_dir>/cache/curation/director_screening_sheet.jpg`) and inspect via `read_file` to verify shot-to-shot consistency across V1/V2, neutral white gallery mattes, museum plaques, lower-thirds, and transitions:
   ```bash
   .venv/bin/python .agent/skills/ai-video-editor/scripts/ai_video_studio_skill.py render-screening-sheet --project-dir "<project_dir>"
   ```
   - **Color Grading Is Opt-In (Off by Default)**: Preserve authentic original camera colors by default. Only run `recommend-color-grade`, `preview-color-grades`, `render-color-scopes`, `apply-color-grade`, or `run-pipeline --enable-color-grading` when the user explicitly requests color grading or a specific film look:
   ```bash
   .venv/bin/python .agent/skills/ai-video-editor/scripts/ai_video_studio_skill.py recommend-color-grade --project-dir "<project_dir>"
   .venv/bin/python .agent/skills/ai-video-editor/scripts/ai_video_studio_skill.py render-color-scopes --project-dir "<project_dir>"
   ```
2. Apply any final transition, duration, or Track V3 lower-third refinements via `apply-timeline-intelligence`, verify `director_review.json` (`overall_quality_score >= 9.0`), and render the full 4K 10-bit HLG HDR master:
```bash
.venv/bin/python .agent/skills/ai-video-editor/scripts/ai_video_studio_skill.py render-video --project-dir "<project_dir>" --extract-frames "2,6,16,30,52"
```

### Phase 6: Interactive 5-Tab Web Studio (`serve`)
To let the user interactively manage projects, co-refine intake, watch real-time Agent Doing + Director Thinking streams, or download/publish the newly rendered `.mp4` in their browser:
```bash
.venv/bin/python -m video_editing_ai.cli serve --project-dir "<project_dir>" --host 0.0.0.0 --port 8000
```

### Phase 7: Confirmation-Gated Direct YouTube Publishing (`publish-youtube`)
Whenever the user asks to upload or publish a rendered video to YouTube, follow this strict **two-step confirmed publish workflow** (NEVER upload without explicit user confirmation):
1. **Mechanical Preparation Step (Zero Network Upload)**: Generate `<project_dir>/youtube_publish_draft.json`, custom `1280x720` `< 2 MB` `youtube_thumbnail.jpg`, auto-detected `00:00` YouTube Chapters, and a SHA-256 `confirmation_token`:
   ```bash
   .venv/bin/python .agent/skills/ai-video-editor/scripts/ai_video_studio_skill.py publish-youtube --project-dir "<project_dir>" --prepare
   ```
2. **AI Visual Audit & Mandatory User Confirmation Gate (`ask_question`)**:
   - Inspect `<project_dir>/youtube_thumbnail.jpg` via `read_file` and read `<project_dir>/youtube_publish_draft.json`.
   - Present the exact **Title**, **Description & `00:00` Chapters**, **Visibility** (`unlisted` default | `private` | `public`), **Audience (`self_declared_made_for_kids`: `False` default)**, **Video Resolution / HDR / File Size**, and **Resolved Auth Mode** (`oauth` or zero-setup `browser`) to the user via `ask_question` (`ask_question_tool_payload`).
3. **Confirmed Publish Step (Only After Explicit User Approval)**:
   - If `auth_mode_resolved == "oauth"`:
     ```bash
     .venv/bin/python .agent/skills/ai-video-editor/scripts/ai_video_studio_skill.py publish-youtube --project-dir "<project_dir>" --confirmed --confirm-token "<sha256_token>"
     ```
   - If `auth_mode_resolved == "browser"` (Zero-Setup Studio Browser Upload): copy `<project_dir>/final_story.mp4` and `<project_dir>/youtube_thumbnail.jpg` into `<Artifact Directory>/browser_sandbox/uploads/`, invoke `invoke_subagent(TypeName="browser", Model="flash")` on `https://studio.youtube.com` (pausing cleanly if Google Sign-In is required, then resuming via `send_message` to upload, set Title, Description with chapters, Thumbnail, Made-for-Kids, Tags, and Privacy, click Save/Publish, and capture the `https://youtu.be/...` link), then record the receipt:
     ```bash
     .venv/bin/python .agent/skills/ai-video-editor/scripts/ai_video_studio_skill.py publish-youtube --project-dir "<project_dir>" --record-browser-receipt "<youtube_url>" --confirmed --confirm-token "<sha256_token>"
     ```

---

## 3. Common Mistakes to Avoid

1. **Do not hardcode a 2-minute (`120s`) duration cap**: Always check `director_duration_recommendation` in `library_inspection.json` (`30s–600s`) and let photo plate count scale dynamically with duration.
2. **Never crop vertical or 4:3 photos to 16:9 (`full_bleed`) unless explicitly requested**: Default to `photo_mode: "parallax_gallery"` (with automatic `diptych_frame` pairing for vertical portraits) so heads and artwork are never cropped off.
3. **Never use unverified audio tracks blindly**: Always run `music_supervisor` (Stage 05) so inappropriate user audio tracks are audited and replaced with a fitting CC0 / Public Domain score.
4. **Never extract or use Live Photo / Motion Photo video streams**: Embedded MicroVideo streams inside Google/Samsung `*.MP.jpg` / `MVIMG_*.jpg` files and short companion Apple Live Photo `.MOV` clips are low-resolution, unstabilized pre-shutter ring buffers that look blurry at 4K. Always treat `*.MP.jpg` / Live Photos strictly as high-resolution still photos and never place extracted `mp_*.mp4` or Live Photo companion videos on the timeline.
5. **Avoid dizzying fast-panning clips & master HLG at 380-nit highlight-safe calibration**: `video_moment_analyzer` penalizes high-velocity pans (`> 75–120 px/s` @ 4K) and applies `0.65–0.75` slow-motion damping (`recommended_speed`) to brisk B-roll sweeps, while `HDRColoristAgent`, `build_rgba_hdr_overlay_filter`, and `ffmpeg_composer` map SDR stills at highlight-safe `380 nits` (`zscale npl=380`, `npl=420` for RGBA overlays), restrict `white_point` headroom expansion strictly to 10-bit HLG/Log videos, apply explicit `bt2020` TV->PC `rgb48le` roundtrips with specular-only `>895` knee on native 10-bit HLG video, and offer `apply-links-style` (`--photo-motion dynamic` default + `links_nordic_clean` + `links_minimal` + ambient solo piano score) alongside `render-color-comparison`.
6. **Give travel maps unhurried reading time (`5.2s+`) and show both FROM & TO photos**: Route animations use departure-hold + arrival-dwell pacing, crisp real topographic/street tiles, corridor annotations, and linked Polaroid photo callouts at both origin and destination so viewers clearly see where each leg starts and finishes.
