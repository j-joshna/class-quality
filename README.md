# 8x8 Class Quality Assessor

Streamlit app that rates a recorded online children's class as **Poor / Average / Good / Excellent** and explains the rating with timestamped quotes from the class and a camera/background/lighting check.

Design decisions, rubric and failure modes: see [DECISIONS.md](DECISIONS.md).

## How it works

1. **Ingest:** the recording (upload or Google Drive/direct link) is streamed to a private temp folder and hashed. If the same file was assessed in the last 24 h, the cached result is shown.
2. **Transcript:** the optional `.vtt` is used if supplied. Otherwise audio is extracted in 10-minute chunks and transcribed by Groq Whisper (`whisper-large-v3-turbo`), with the language auto-detected per chunk (English, Malayalam, mixed).
3. **Teaching:** the transcript is scored by Gemini (`gemini-3.5-flash`; on 503 it retries within ~90 s, then falls back to `gemini-3.5-flash-lite`, then Groq `gpt-oss-120b`) on five rubric criteria built from 8x8 reviewers' feedback. Every score must cite a quote that is then **verified against the transcript**; unverified criteria become N/A.
4. **Setup:** 30 keyframes are decoded by seeking (the full video is never decoded). The webcam tile (top-right in screen-share layouts) is checked locally for camera off/frozen, lighting, a visible face and the branded 8x8 background.
5. **Label:** computed in code from the weighted criterion scores with calibrated cut-offs. Setup problems are shown as warnings (advisory).

## Run locally

```bash
pip install -r requirements.txt          # needs ffmpeg on PATH (packages.txt on Streamlit Cloud)
python scripts/build_bg_reference.py --samples samples --ref-tiers excellent good
python calibrate.py                     # optional: refit cut-offs on the labelled samples
streamlit run app.py
```

Secrets go in `.streamlit/secrets.toml` (never committed):

```toml
GEMINI_API_KEY = "..."
GROQ_API_KEY = "..."
APP_PASSWORD = "..."
GEMINI_MODEL = "gemini-3.5-flash"            # main judge
GEMINI_LITE_MODEL = "gemini-3.5-flash-lite"  # fallback 1
GROQ_LLM_MODEL = "openai/gpt-oss-120b"       # fallback 2
```

## Privacy: what goes where

| Data | Where it goes |
|---|---|
| Video file | Temporary folder on the app server; deleted as soon as the analysis finishes. Never sent to any external service. |
| Keyframes / webcam crops | Decoded into memory on the server, reduced to numbers (brightness, histogram, face yes/no), then discarded. **Never sent anywhere, never saved.** |
| Audio | Sent to **Groq** for transcription **only when no `.vtt` is uploaded**. Not stored. |
| Transcript text | Sent to **Google Gemini** for scoring (to **Groq** only if Gemini is rate limited). Not stored. |
| Results | Cached on the app server for 24 h, keyed by file hash: label, scores, metrics and short evidence quotes. A **Clear cache** button deletes them. |
| Background reference (`assets/bg_reference.json`) | Colour-histogram numbers derived from sample webcam tiles; no images. |

Summaries, rationales and recommendations refer to "the tutor" and "a student"; names can appear only inside verbatim quotes. The app is password-protected. Sample recordings are not in this repository.

## Labels and calibration

- Reviewer tiers map to labels as: Excellent → Excellent, Good → Good, Average → Average, **Weak → Poor, Quality-issue → Poor**.
- Teaching criteria are scored by the LLM with verified quotes; the label is computed in code from the weighted scores using cut-offs fitted on the 10 labelled samples. Cut-offs are calibrated **per model** (`config/calibration_<model>.json`); the app uses the file for the model that actually scored the class, and says so when a fallback model was used.
- A first calibration with `gemini-3.5-flash-lite` reached only 3/10 exact (8/10 within one tier): individual questions and teaching scored 4–5 for almost every class. The anchors for those criteria, energy and homework were tightened and the main model is `gemini-3.5-flash`.
- **Setup checks are advisory.** On the samples, frame-based checks were too noisy to penalise safely (a still tutor looked "frozen"; one Weak class with the background scored low on background match). They are shown as criterion 6 and as warnings for reference only: **weight 0, not part of the label**. Only a black webcam tile counts as "camera off".

<!-- CALIBRATION:START -->
### Calibration results (gemini-3.5-flash-lite)

Weak and Quality-issue samples are labelled **Poor**. Teaching scores from each sample's .vtt; setup from the video is shown for reference only (weight 0, not in the label).

| Tier | Sample | Rap | Ind | Ene | Tea | Con | Set | Weighted | Predicted | Expected | Correct |
|---|---|---|---|---|---|---|---|---|---|---|---|
| excellent | B472 | 4 | 4 | 4 | 4 | 4 | 2 | 4.00 | Excellent | Excellent | yes |
| excellent | B491 | 4 | 4 | 4 | 5 | 3 | 1 | 3.94 | Excellent | Excellent | yes |
| good | B435 | 1 | 4 | – | 3 | 1 | 1 | 2.14 | Poor | Good | no |
| good | B552 | 3 | 4 | 4 | 4 | 5 | 5 | 3.89 | Excellent | Good | within 1 |
| average | B435 | 1 | 3 | 2 | 3 | 1 | 2 | 1.89 | Poor | Average | within 1 |
| average | B516 | 3 | 4 | 3 | 4 | 5 | 1 | 3.67 | Excellent | Average | no |
| weak | B482 | 3 | 4 | 3 | 3 | 1 | 3 | 2.89 | Average | Poor | within 1 |
| weak | B558 | 1 | 4 | 3 | 3 | 1 | 2 | 2.33 | Poor | Poor | yes |
| quality | B392 | 1 | 4 | 3 | 3 | 1 | 2 | 2.33 | Poor | Poor | yes |
| quality | B441 | 1 | 4 | 3 | 3 | 1 | 2 | 2.33 | Poor | Poor | yes |

**Exact match 5/10 · within one tier 8/10 · leave-one-out exact 5/10.** Re-weighting improved in-sample fit (5→6/10) but not leave-one-out (nested 5→4/10); kept default weights to avoid overfitting.

Cut-offs: Average ≥ 2.624, Good ≥ 2.896, Excellent ≥ 3.494. Weights: Rap 28%, Ind 22%, Ene 22%, Tea 11%, Con 17%, Set 0%.

With two samples per tier these numbers are indicative only.
<!-- CALIBRATION:END -->

## Limitations

- Free-tier quotas: Gemini allows only a few requests per day; Groq limits audio-seconds per hour.
- The setup check assumes a Zoom-style layout with the webcam tile top-right; other layouts fall back to the full frame or "not assessed".
- The active-speaker tile sometimes shows a child, so face checks are supporting evidence only.
- Malayalam transcription by Whisper is weaker than English; confidence is lowered when chunks are low quality.
