# Design decisions

Assessor for 8x8 online children's class recordings: classifies a class as **Poor / Average / Good / Excellent** and explains the rating with timestamped, quoted evidence and a setup check.

## 1. Labels

- **Weak samples map to Poor.**
- **Quality-issue is not a label.** It is a **Setup warning** shown beside the label (reviewers treat it as a setup problem, not a teaching problem). **Setup is advisory** (§5): it sets criterion 6 and shows warnings but never changes the label tier, because frame checks were too noisy on the samples.
- **The LLM never chooses the label.** It scores criteria with quoted evidence; code computes the label.
- If no teaching criterion can be scored (e.g. transcription rate limited), the label comes from setup only, is **capped at Average**, and confidence is **Low**.

## 2. Signals

**Used**
- **Transcript** (.vtt if supplied, otherwise Groq Whisper): greeting and personal conversation in the first 5–8 min; new joiners invited to introduce themselves; children asked questions by name; humour, laughter, celebration; recap and homework in the last 8 min; whether the class opens straight into revision; mentions of audio/video problems ("can't hear", "video not clear", "network issue").
- **Audio quality:** Whisper log-probability per 10-minute chunk.
- **Video** (local only, 30 keyframes): webcam tile black or frozen, brightness, face present, 8x8 branded background.

**Treated as misleading**
Routine praise ("good move", "excellent") as a sign of energy; absolute pitch or loudness; talk time and word count; number of faces (gallery view counts children); the word "homework" mid-class; transcript sentiment; resolution or bitrate; class length; static shared screens (not "frozen"); poor Malayalam transcription (lowers confidence, not the score).

## 3. Rubric

Criteria 1–5 are scored by the LLM from the transcript; criterion 6 is computed locally. Full anchors are in `core/rubric.py`.

| # | Criterion | Key anchors | Weight |
|---|---|---|---|
| 1 | Rapport & introduction | 1 straight into content · 2 bare "hello <name>" · 3 brief check-in, **or new joiners not asked to introduce themselves (cap)** · 4–5 personal conversation beyond greetings **and** new joiners introduce themselves | 25% |
| 2 | Individual questions | 3 names in turn during a drill · 5 **only** if most present students are questioned repeatedly **and** answers are followed up | 20% |
| 3 | Energy & pleasant interaction | **Routine praise is not energy.** 3 polite but flat · 4–5 sustained enthusiasm, humour, laughter, celebration, varied tone | 20% |
| 4 | Teaching | 3 a single video/puzzle sequence · 5 **only** with explicit checks for understanding **plus** varied activities | 10% |
| 5 | Conclusion & homework | 1 abrupt end · 3 recap or homework · 5 recap, homework, goodbye | 15% |
| 6 | Camera, background & lighting | Local metrics (§5) | 0 (display only) |

- Rapport, energy and homework carry the most weight because they separated the tiers in the reviewers' feedback; individual questioning appears even in Average and Weak classes.
- **A 5 needs at least two verified positive quotes; otherwise it is capped at 4** (enforced in code).
- The prompt says the samples were chess classes and that any subject is judged by the same rubric. Nothing else is subject-specific.

**Missing evidence:** a criterion with no matched quote is **N/A, never 1**. Weights are renormalised over scored criteria. Two or more teaching criteria N/A → confidence Low; one → Medium. A score within 0.1 of a label boundary lowers confidence one level.

**Label thresholds:** fitted by `calibrate.py` as midpoints between tier means of the weighted score (defaults 4.2 / 3.5 / 2.7). Weights are re-searched on cached scores only if exact match is below 8/10, and adopted only if leave-one-out accuracy improves. Saved in `config/calibration.json`.

## 4. Judge

- Main judge `gemini-3.5-flash` (OpenAI-compatible endpoint, `temperature=0`, `reasoning_effort="low"`, `max_tokens=4000`, JSON schema). On 503/5xx/timeout: 2 retries after 10 s and 30 s, all within a **90 s budget**; then `gemini-3.5-flash-lite`, then Groq `openai/gpt-oss-120b` (shortened transcript), each one attempt of at most 45 s. A 429 falls back immediately.
- Cut-offs are calibrated per model; the app loads the file for the model that scored the class (lite file + a note if none exists). Only main-model results are cached; calibration never caches failed or fallback results.
- If no teaching criterion is scored, the app shows **"Teaching not assessed — try again"** instead of a label, and caches nothing.
- Lite-model calibration gave 3/10 exact: individual questions and teaching saturated at 4–5, energy stuck at 3–4. Anchors were tightened (table above) and the main model switched to the full flash model.
- **Privacy:** summary, rationale, explanations and recommendations refer to "the tutor" and "a student". Names may appear only inside verbatim quotes. Enforced twice: in the prompt, and by replacing transcript speaker names in all non-quote text.
- **Quote verification:** NFC normalisation, case-folding, punctuation and zero-width characters removed; character-trigram coverage over windows of up to three lines; thresholds 0.80 (Latin script) and **0.60 (Malayalam)**; short quotes must be within 120 s of the claimed time. Timestamps are corrected to the matched line; unmatched quotes are dropped and listed under Details.

## 5. Setup check

**Layout (from the sample videos):** Zoom-style screen share; the active speaker's webcam is a small tile in the **top-right corner** (`TILE_BOX = (0.85, 0.0, 1.0, 0.17)`). The tutor's tile shows the 8x8 "Eight Times Eight" branded background; children's tiles don't.

1. Each keyframe is decoded at native resolution into memory. The tile is cropped at native resolution; the full frame is downscaled to 640 px as a fallback.
2. **Tile mode** if at least 20% of frames show a face or the 8x8 background in the tile. Otherwise **full-frame mode**. If the full frame is also unclear → setup **not assessed**, no penalty.
3. **Background:** hue/saturation histogram of the tile's outer ring compared to a reference built from tutor tiles in the Excellent/Good samples (`scripts/build_bg_reference.py`; numbers only). Share of frames matching ≈ "tutor on camera with branded background".
4. **Camera off** = tile black only. "Frozen" (identical distinct keyframes) flagged good classes because still tutors look frozen, so it is an info note only. A face is supporting evidence only (it may be a child).

**Finding from the reference table:** camera-off/frozen flagged good/B435 67%, excellent/B491 30%, average/B516 53% as severe; background share separated B392 (43%) from Excellent/Good (80–100%) but weak/B482 ("kept background") scored 23%; face 0% correctly flagged B441. **Decision: setup is advisory** (criterion 6 at 10% + warnings, no tier change).

| Rule | Result |
|---|---|
| Black tile ≥ 25% of frames, or audio unintelligible in ≥ 40% of chunks | Severe warning (score 1) |
| Black tile 10–25% | Moderate |
| 8x8 background in < 50% of frames | Moderate (**never severe on its own**) |
| Background visible but no face in > 60% of those frames | Moderate (tutor out of frame) |
| Dim in > 50% of frames | Moderate (reviewers call lighting a setup tip, so never severe) |
| Audio/video problems mentioned ≥ 3 times in the transcript | Moderate |

Warnings never change the label tier. Setup score: severe 1, one moderate 3, two or more moderate 2, ok 5 (4 if background seen in less than half the frames). All thresholds are in `core/rubric.py` and checked against the samples with the reference script.

## 6. Transcription

- .vtt supplied → no ASR, no audio leaves the server.
- No .vtt → 16 kHz mono chunks of 10 min, extracted **in parallel** (one ffmpeg per chunk, input seeking), sent to **Groq `whisper-large-v3-turbo`** in parallel with **no language set** (auto-detect per chunk = the unit for English/Malayalam code-switching). No translate mode.
- **Format: mp3 32 kbps by default.** Measured on 2 cores: Opus/.ogg encoding took 11 s per 10-minute chunk (67 s per hour) against 2.9 s for mp3; with parallel chunks a 1-hour class extracts in ~8 s. `ASR_FORMAT = "ogg"` remains available; if Groq rejects .ogg, the chunk is re-encoded to mp3 and retried.
- Hallucinations dropped: high no-speech + low log-probability, compression ratio > 2.4, "thank you for watching"-type lines, three identical lines in a row.
- **Groq rate limited** → "Transcription rate limited, try again later or upload a .vtt", then a setup-only result at Low confidence. Results caused by rate limits are not cached.

## 7. Privacy

| Data | Where it goes |
|---|---|
| Video file | Temporary folder on the app server; deleted after processing. Never sent anywhere. |
| Keyframes and tile crops | In memory only, reduced to numbers. **Never sent anywhere, never stored.** |
| Audio | Sent to **Groq only when no .vtt is supplied**. Never stored. |
| Transcript text | Sent to **Gemini** (Groq LLM only if Gemini is rate limited). Never stored. |
| Results | Server cache: label, scores, metrics and short evidence quotes only. Key = sha256(video) + sha256(vtt) + pipeline version; 24 h expiry; **Clear cache** button. |

The app is password-protected and shows this table in a privacy panel; the README has the same section.

## 8. Time budget (1-hour class, after upload)

| Stage | Measured / expected |
|---|---|
| Write to disk + sha256 | a few seconds for 350 MB |
| ffprobe | < 1 s |
| Audio: 6 mp3 chunks in parallel | ~8 s measured (2 cores) |
| 30 keyframes + tile analysis, in parallel with audio | ~1.5 s measured |
| Groq Whisper, 6 chunks in parallel (skipped with .vtt) | 10–20 s expected |
| Gemini judge (low reasoning effort) | 15–30 s expected |
| Score + render | < 1 s |
| **Total** | **~40–60 s; ~30 s with .vtt** |

## 9. Architecture

```
app.py                       UI and pipeline orchestration; privacy panel; clear-cache button
core/ingest.py               upload/link to temp folder, sha256 while writing, private-address guard
core/cache.py                server-side JSON cache, allow-listed keys only, 24 h expiry
core/media.py                ffprobe, parallel audio chunks, keyframes via seek into memory
core/asr.py                  Groq Whisper, per-chunk language, hallucination filter, chunk quality
core/transcript.py           .vtt parsing, timestamps, stats, transcript shortening
core/judge.py                prompt, Gemini/Groq calls, JSON, quote verification, name scrubbing
core/setup_check.py          tile crop, face/brightness/black/frozen, background match, setup rules
core/scoring.py              weighted score, label, setup adjustment, confidence
core/rubric.py               criteria, anchors, weights and every tunable threshold
prompts/judge.md, judge_schema.json
scripts/build_bg_reference.py  builds assets/bg_reference.json and prints setup metrics per sample
calibrate.py                 label calibration on cached scores (module e)
```

## 10. Build order

a. ✅ .vtt parse + judge + scoring + results page
b. ✅ Ingest, hash, cache
c. ✅ Audio extraction + Groq Whisper
d. ✅ Keyframes, tile crop, background reference, setup rules
e. ✅ `calibrate.py`: calibration on cached scores (thresholds only, no extra API calls); then the two demo classes **once** as a held-out check, with no tuning afterwards

**After calibration only:** mask children's names (Child_1, Child_2…) before the Gemini call; re-run low-confidence chunks with `whisper-large-v3`.

## 11. Failure modes

1. Slow upload or memory limit → written to disk in 8 MB blocks, link input, cache check before processing.
2. No .vtt and Groq fails or is rate limited → clear message, setup-only result at Low confidence, no invented evidence, not cached.
3. Whisper hallucinations → filtered (§6).
4. Malayalam or mixed speech transcribed badly → per-chunk detection, confidence flag, lower quote-match threshold.
5. Gemini quota exhausted → Groq LLM with a shortened transcript; UI shows which model ran.
6. Fabricated or generic evidence → quote verification; no evidence → N/A; a 5 needs two verified quotes.
7. Unfamiliar layout → tile → full-frame → "not assessed" fallback, no penalty; a child in the active-speaker tile → faces are supporting evidence only; children speaking with camera off show as black tiles and can inflate camera-off share.
8. Odd input (short, long, missing track, corrupt) → ffprobe first, frame times scaled to duration, sparse keyframes de-duplicated by timestamp, clear errors.
