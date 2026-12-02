# 8x8 Class Quality Assessor

Streamlit app that rates a recorded online children's class as **Poor / Average / Good / Excellent** and explains the rating with timestamped quotes from the class and a camera/background/lighting check.

Design decisions, rubric and failure modes: see [DECISIONS.md](DECISIONS.md).

## How it works

1. **Ingest:** the recording (upload or Google Drive/direct link) is streamed to a private temp folder and hashed. If the same file was assessed in the last 24 h, the cached result is shown.
2. **Transcript:** the optional `.vtt` is used if supplied. Otherwise audio is extracted in 10-minute chunks and transcribed by Groq Whisper (`whisper-large-v3-turbo`), with the language auto-detected per chunk (English, Malayalam, mixed).
3. **Teaching:** the transcript is scored by Gemini on five rubric criteria built from 8x8 reviewers' feedback. Every score must cite a quote that is then **verified against the transcript**; unverified criteria become N/A.
4. **Setup:** 30 keyframes are decoded by seeking (the full video is never decoded). The webcam tile (top-right in screen-share layouts) is checked locally for camera off/frozen, lighting, a visible face and the branded 8x8 background.
5. **Label:** computed in code from the weighted criterion scores, then adjusted by at most one tier for setup problems.

## Run locally

```bash
pip install -r requirements.txt          # needs ffmpeg on PATH (packages.txt on Streamlit Cloud)
python scripts/build_bg_reference.py --samples samples --ref-tiers Excellent Good
streamlit run app.py
```

Secrets go in `.streamlit/secrets.toml` (never committed):

```toml
GEMINI_API_KEY = "..."
GROQ_API_KEY = "..."
APP_PASSWORD = "..."
# optional: GEMINI_MODEL = "gemini-2.5-flash"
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

## Limitations

- Free-tier quotas: Gemini allows only a few requests per day; Groq limits audio-seconds per hour.
- The setup check assumes a Zoom-style layout with the webcam tile top-right; other layouts fall back to the full frame or "not assessed".
- The active-speaker tile sometimes shows a child, so face checks are supporting evidence only.
- Malayalam transcription by Whisper is weaker than English; confidence is lowered when chunks are low quality.
