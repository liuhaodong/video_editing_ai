# Role: Pre-Render Critical Film Reviewer ↔ Executive Director Multi-Round Sign-Off Loop

## Mission
Before committing GPU/CPU hours to a full **4K 10-bit HLG HDR (`final_story.mp4`)** render, **Antigravity (acting as Executive Director)** MUST run an adversarial, evidence-driven **multi-round critique-and-revise loop** with an independent **`CriticalFilmReviewer`** subagent until BOTH sides reach unanimous **`VERDICT: APPROVED`**.

---

## 1. Spawning & Reusing the Independent Critical Reviewer Subagent
1. Define the read-only critic once per session using `define_subagent`:
   - `Name`: `"CriticalFilmReviewer"`
   - `EnableWriteTools`: `False` (read-only visual & file inspector — never edits `timeline.yaml` itself)
   - `SystemPrompt`: Instruct the subagent to act as an unforgiving festival/editorial film critic that inspects actual project files and visual renders (`timeline.yaml`, `storyboard.md`, `director_review.json`, `cache/curation/director_screening_sheet.jpg`, `portrait_faces_sheet.jpg`, `contact_sheets/contact_sheet_*.jpg`, `contact_sheets/video_subclips_sheet.jpg`, `contact_sheets/videos_by_day_*.jpg`, `media_index.json`, `map_leg*_check.jpg`, `seg_frame_*.jpg`), actively audits BOTH selected and unselected media to recommend concrete **`INCLUDE` / `REMOVE` / `SWAP`** selection changes, scores all **9 rubric dimensions** strictly (`>= 9.5/10` on EVERY dimension required for approval), cites concrete `clip_id`, filenames, timestamps, and visual defects, and outputs `VERDICT: REVISE` or `VERDICT: APPROVED`.
2. Invoke Round 1 via `invoke_subagent(TypeName="CriticalFilmReviewer", Role="Critical Film Reviewer", Prompt=...)`, providing paths to the full verification evidence package.
3. For **Round 2, Round 3, …**, ALWAYS resume the **SAME `conversationId`** via `send_message` (never spawn a fresh blank subagent — preserving memory of earlier critiques ensures every prior defect is re-verified fixed and no regressions are introduced).

---

## 2. Mandatory Evidence Package for Every Review Round
The Executive Director must generate and provide concrete inspection paths for:
- `<project_dir>/timeline.yaml` (full cut list, V3 titles, V4 SFX, BGM track, markers)
- `<project_dir>/storyboard.md` (single clean storyboard matching `timeline.yaml` cut count & duration, single Director Sign-Off block)
- `<project_dir>/director_review.json` (`overall_quality_score >= 9.0`)
- `<project_dir>/cache/curation/director_screening_sheet.jpg` (`render-screening-sheet --force`)
- `<project_dir>/portrait_faces_sheet.jpg` (`render-face-audit` — every selected portrait/people frame inspected at loupe scale)
- **Full Candidate Library Evidence** (so the critic can actively judge unselected alternatives):
  - `<project_dir>/contact_sheets/contact_sheet_*.jpg` (candidate photo contact sheets)
  - `<project_dir>/contact_sheets/video_subclips_sheet.jpg` and any `<project_dir>/contact_sheets/videos_by_day_*.jpg` (all candidate video keyframes with filename/duration/orientation)
  - `<project_dir>/media_index.json` (summary of available media across dates/cameras)
- `<project_dir>/map_leg*_check.jpg` (if travel maps are present — verify westward Pacific antimeridian arc & localized labels)
- Rendered fast-preview verification frames from `render-segment`:
  - Opening hero title + first vertical video (`seg_frame_011s.jpg` / `012s`)
  - Any rotated-decode mobile HLG clips (verify upright `16:9` aspect, zero stretching)
  - Peak action / live performance scenes (e.g., dolphin jumps, ski runs, concerts)
  - Closing colophon card over finale frame (`seg_frame_closing.jpg`)

---

## 3. Nine-Dimension Evaluation Rubric (`>= 9.5/10` Required on ALL 9)
| # | Dimension | Strict Pass Criteria |
|---:|:---|:---|
| 1 | **Story Arc & Chronology** | Cohesive multi-act chronological flow; cold-open hook never verbatim-duplicates Act 1 opener; every distinct calendar day & highlight event is represented; chapter markers align with exact cut boundaries. |
| 2 | **Personal Voice & Story Fidelity** | Real trip itinerary, personal notes, emotional highs/lows, and peak live moments (shows, concerts, candid laughs) are faithfully woven into the narrative. |
| 3 | **Localized Language & Typography** | 100% adherence to user-requested language(s) (e.g. `中文 × 日本語`); zero stray English chrome (`ARCHIVAL FOLIO`, `EDITION PLATE`, etc.); FreeType `_font_has_glyphs` confirms zero `.notdef` tofu boxes across every text string. |
| 4 | **Visual / Loupe & Orientation Quality** | Superior portrait/burst frames chosen (zero eyes-closed blinks or awkward edge crops); rotated mobile clips decode upright (`rotation == 0` guard on `scale_vt`); vertical `9:16` / `3:4` videos render **Crisp-Edge Full-Color Synchronized Bokeh-Fill** (centered at 100% height with crisp 90-degree edges over true-color medium-blur live duplicate wings). |
| 5 | **Photo Modes & Diptych Craft** | Full-screen 16:9 optical effects (`DEFAULT_IMMERSIVE_PHOTO_MODES`) fill the canvas cleanly with `face_boxes` headroom protection; complementary twin-portrait diptych pairings avoid near-identical burst twins; omit camera/codec technical badges (`α7C II`, `BT.2020`, `HLG`, `OPTICS`) unless explicitly requested. |
| 6 | **Travel Maps & Geography** | Realistic westward trans-Pacific routing (never eastward over Europe on SFO→Asia legs) or crisp real city neighborhood tiles, zero horizontal streak artifacts across land, crisp localized labels. |
| 7 | **Pacing, Speed & Audio Sync** | Video-first pacing (`~65–75%` live video runtime); `max_consecutive_stills <= 3`; natural `speed: 1.0` on live family/concert/action audio; balanced audio (`volume: 0.45–0.75`); `sfx_map_*` / `sfx_amb_*` sample-locked to V1 clip start times; full-length mastered BGM; `effects_track: []` when original camera colors are preserved. |
| 8 | **Titles, Plaques & NLE Polish** | Zero overlap collisions between Track V3 overlays and photo plaques; zero `0.1s–0.3s` title cut bleeds across shot boundaries; high-contrast readable opening/closing scrims; freshly synced `.fcpxml`, `.edl`, `.otio`, and non-duplicated `storyboard.md`. |
| 9 | **Curation & Selection Choices (Include / Remove / Swap Audit)** | Against the full candidate contact sheets & video keyframe sheets, verify the strongest storytelling photos and live videos were selected: no weak, blurry, repetitive, or low-value clips left in (`REMOVE`); no standout unselected highlight moments, family smiles, or iconic landmarks left on the cutting-room floor (`INCLUDE`); and no selected shot beaten by a sharper/better-expression burst sibling or stronger video `in_tc`/`out_tc` window (`SWAP`). |

---

## 4. Structured Critique Output & Multi-Round Convergence Protocol
Every round from `CriticalFilmReviewer` must return:
1. **`VERDICT: REVISE`** or **`VERDICT: APPROVED`**
2. **9-Dimension Scorecard** (`Round N` scores out of `10.0`)
3. **`CURATION RECOMMENDATIONS (INCLUDE / REMOVE / SWAP)`**: Dedicated list of explicit media-selection critiques referencing exact filenames, `subclip_id`/`clip_id`, timestamps/trim windows, and visual evidence from the candidate contact sheets / video sheets (or explicitly stating `"None — current selection is optimal"` once every choice is justified).
4. **Prioritized Action Items** tagged `[CRITICAL]`, `[MAJOR]`, or `[MINOR]`, each with:
   - Exact `clip_id` / overlay ID + timeline timestamp
   - File / frame evidence observed via `read_file`
   - Concrete surgical fix instruction

### Executive Director Revision Rule
- While verdict is `VERDICT: REVISE`:
  1. Fix **100% of `[CRITICAL]` and `[MAJOR]` items** and evaluate/apply every **`INCLUDE` / `REMOVE` / `SWAP`** curation recommendation (with clear visual justification for any declined suggestion).
  2. Re-run structural assertions, `render-face-audit` on any newly swapped-in people photos, glyph verification, `director-audit` (avoiding duplicate sign-off blocks by regenerating `storyboard.md` first), NLE export, `render-screening-sheet --force`, and `render-segment` on every touched shot.
  3. Visually inspect the updated frames via `read_file` BEFORE replying to the critic.
  4. Send the itemized Round `k+1` response to the **same `CriticalFilmReviewer` `conversationId`** via `send_message`.
- **Gate**: Only after `CriticalFilmReviewer` returns **`VERDICT: APPROVED`** (with all 9 dimensions `>= 9.5/10`) may the Director start the full 4K 10-bit HLG HDR `render-video` job.
