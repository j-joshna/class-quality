"""Rubric, weights, label thresholds and tunable constants.

Every number that calibration may change lives in this file.
Bump PIPELINE_VERSION whenever the prompt, rubric or scoring changes:
it is part of the cache key, so old results are not reused.
"""
from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path

PIPELINE_VERSION = "0.4.0"

LABELS = ["Poor", "Average", "Good", "Excellent"]  # ordered worst -> best

# Weighted mean (1-5) -> label. Starting values; tune with calibrate.py.
THRESHOLDS = {"Excellent": 4.2, "Good": 3.5, "Average": 2.7}


@dataclass(frozen=True)
class Criterion:
    id: str
    name: str
    reviewer_wording: tuple[str, ...]
    measures: str
    evidence: str
    anchors: dict  # {1: str, 3: str, 5: str}; 2 and 4 sit between anchors
    weight: float
    source: str  # "llm" (scored from transcript) or "local" (scored from frames)
    missing: str


CRITERIA: tuple[Criterion, ...] = (
    Criterion(
        id="rapport_intro",
        name="Rapport & introduction",
        reviewer_wording=("good rapport building", "good intro and introduction",
                          "should give a time for the new joiners for self-introduction",
                          "directly go to revision without a proper rapport building"),
        measures="Warmth and a proper introduction before content starts; new joiners invited to introduce themselves.",
        evidence="Transcript, first 5-8 minutes.",
        anchors={1: "Goes straight into revision or content with no greeting or rapport.",
                 2: "Only a bare greeting (e.g. 'hello <name>', 'good morning') before content.",
                 3: "Greets and checks in briefly (e.g. 'how are you?') but no personal conversation; "
                    "OR new joiners arrive and are not asked to introduce themselves (caps the score at 3).",
                 4: "Personal conversation beyond greetings (asks about the child's day, interests, last week) "
                    "AND new joiners, if any, are invited to introduce themselves.",
                 5: "As 4, sustained: warm personal conversation with most children and every new joiner "
                    "introduces themselves before teaching starts."},
        weight=0.25,
        source="llm",
        missing="Opening of the class not in the recording/transcript -> N/A.",
    ),
    Criterion(
        id="individual_questions",
        name="Individual questions",
        reviewer_wording=("asked questions by calling individually", "consider everyone in the class",
                          "one-to-one consideration", "individually considering each and every one"),
        measures="How many children are addressed by name with a question, and how often, across the class.",
        evidence="Named, child-directed questions throughout the transcript.",
        anchors={1: "Questions only to the whole group; children not addressed individually.",
                 2: "One or two children are named and asked a question.",
                 3: "Children are named in turn during a drill or exercise ('your turn, X'), without real "
                    "follow-up; OR only some of the children present are asked.",
                 4: "Most children present are asked questions by name, with some follow-up on their answers.",
                 5: "ONLY if the tutor names and questions MOST present students repeatedly across the class "
                    "AND follows up on their answers (asks why, builds on what they said). Taking turns in a "
                    "drill alone is 3-4, never 5."},
        weight=0.20,
        source="llm",
        missing="Names unrecognisable -> score from child-directed question turns; confidence lowered.",
    ),
    Criterion(
        id="energy_interaction",
        name="Energy & pleasant interaction",
        reviewer_wording=("need more energetic communication", "need more pleasant interaction",
                          "need a better happy interaction with the kids", "need a good happier communication"),
        measures="Warmth, praise, humour, encouragement and lively pace in the tutor's interaction with children.",
        evidence="Praise, encouragement, laughter and responsiveness in the transcript.",
        anchors={1: "Flat, cold or only corrective; no warmth or encouragement.",
                 2: "Mostly flat; occasional routine praise.",
                 3: "Polite but flat. Routine praise ('good move', 'excellent', 'very good') does NOT count as "
                    "energy on its own.",
                 4: "Clear enthusiasm for a good part of the class: humour, laughter, celebrating children's "
                    "successes, varied and expressive tone.",
                 5: "Laughter, celebration of children's successes and an enthusiastic tone THROUGHOUT the "
                    "class, not just in moments. Use the full 1-5 range."},
        weight=0.20,
        source="llm",
        missing="Only audio metrics available -> maximum 3.",
    ),
    Criterion(
        id="teaching",
        name="Teaching",
        reviewer_wording=("puzzles solving time", "can play topic related videos", "revision of previous class"),
        measures="Clarity of explanation, checks for understanding, use of activities, puzzles or visuals.",
        evidence="Transcript, middle of the class.",
        anchors={1: "Reads or lectures; never checks understanding.",
                 2: "Explains, but mostly one-way; rare checks.",
                 3: "Explains clearly; a single video, puzzle sequence or drill carries the class. "
                    "Running one activity type is 3, not higher.",
                 4: "Varied activities OR explicit checks for understanding, not both.",
                 5: "ONLY with explicit checks for understanding (asks children to explain or apply, corrects "
                    "misconceptions) PLUS varied activities (e.g. explanation, puzzle, game, video)."},
        weight=0.10,
        source="llm",
        missing="Too little transcript to judge -> N/A.",
    ),
    Criterion(
        id="conclusion_homework",
        name="Conclusion & homework",
        reviewer_wording=("need a better intro and conclusion", "given HWs", "should give HWs", "share HWs"),
        measures="A recap at the end, clear homework, and a proper goodbye.",
        evidence="Transcript, last 8 minutes: read them carefully. Homework mentioned or shared anywhere near "
                 "the end counts (e.g. 'practice these', 'I'll send the worksheet', 'do page 5').",
        anchors={1: "Class ends abruptly; no recap and no homework anywhere near the end.",
                 3: "Either a recap or homework, not both.",
                 5: "Recap, clear homework, and a warm goodbye."},
        weight=0.15,
        source="llm",
        missing="Recording ends before the class ends -> N/A, flagged.",
    ),
    Criterion(
        id="setup",
        name="Camera, background & lighting",
        reviewer_wording=("kept 8*8 background", "no background", "can't see his face",
                          "tutor's camera was turned off", "can sit in space where have light",
                          "informed about the quality issues"),
        measures="Tutor's face visible, 8x8 background present, adequate lighting, sharp image.",
        evidence="Local analysis of sampled keyframes (never sent to any external service).",
        anchors={1: "Camera off or frozen for over 25% of the class, or audio unintelligible in over 40%.",
                 3: "One problem: no 8x8 background, face not visible, dim, camera sometimes off, "
                    "or repeated quality complaints.",
                 5: "Tutor on camera with the 8x8 background, well lit, no quality complaints."},
        weight=0.0,
        source="local",
        missing="No video track or frames could not be analysed -> N/A, no penalty.",
    ),
)

CRITERIA_BY_ID = {c.id: c for c in CRITERIA}
LLM_CRITERIA = tuple(c for c in CRITERIA if c.source == "llm")
LLM_CRITERIA_IDS = tuple(c.id for c in LLM_CRITERIA)

FIVE_NEEDS_QUOTES = 2  # a 5 needs at least this many verified positive quotes; otherwise capped at 4

# --- Quote matching (judge.py) ---------------------------------------------
QUOTE_MATCH_LATIN = 0.80      # share of quote character-trigrams found in transcript
QUOTE_MATCH_MALAYALAM = 0.60  # lower: model may alter Malayalam word forms slightly
MALAYALAM_QUOTE_RATIO = 0.30  # quote counts as Malayalam above this share of Malayalam letters
SHORT_QUOTE_CHARS = 12        # shorter quotes match anywhere, so require them near the claimed time
SHORT_QUOTE_WINDOW_S = 120

# --- Frames and setup rules (core/setup_check.py) ---------------------------
N_KEYFRAMES = 30
FULL_FRAME_WIDTH = 640          # full-frame fallback is analysed at this width
# Webcam tile in Zoom-style screen shares: (x0, y0, x1, y1) as fractions of the frame.
TILE_BOX = (0.85, 0.0, 1.0, 0.17)
TILE_MODE_MIN_SHARE = 0.20      # tile mode if >= this share of frames show a face or the 8x8 background in the tile
BG_REFERENCE_PATH = "assets/bg_reference.json"  # histogram numbers only, built by scripts/build_bg_reference.py
BG_SIMILARITY_DEFAULT = 0.70    # used if the reference file has no threshold

BLACK_MEAN_MAX = 25             # region mean grey level below this = camera off / black tile
DARK_MEAN_MAX = 60              # below this (but not black) = dim lighting
FROZEN_DIFF_MAX = 0.5           # mean abs diff of 32x32 thumbnails between distinct keyframes
BLUR_LAPLACIAN_MIN = None       # disabled until calibrated (reported only)

CAMERA_OFF_MODERATE = 0.10      # share of frames with a BLACK tile (camera off) -> moderate
CAMERA_OFF_SEVERE = 0.25        # -> severe (label drops one tier)
ASR_BAD_SEVERE = 0.40           # share of audio chunks unintelligible -> severe
BG_SHARE_MIN = 0.50             # samples: B392 'no background' 43% vs Excellent/Good 80-100% (B482 23% is a known false warning)
FACE_MISSING_WITH_BG = 0.60     # background visible but no face in more than this share -> moderate
DARK_SHARE_MODERATE = 0.50      # dim in more than this share -> moderate (never severe: reviewers call it a setup tip)
QUALITY_COMPLAINTS_MIN = 3      # "can't hear you", "video not clear"... mentioned this often -> moderate

SETUP_ADJUSTS_LABEL = False     # setup checks were noisy on the samples: advisory only (criterion 6 + warnings)
SETUP_ONLY_LABEL_CAP = "Average"  # if no teaching criterion could be scored, the label can't go above this

# --- ASR (core/asr.py) --------------------------------------------------------
ASR_MODEL = "whisper-large-v3-turbo"
ASR_CHUNK_S = 600
ASR_FORMAT = "mp3"              # measured: mp3 32k encodes ~4x faster than Opus/.ogg (11 s vs 2.9 s per 10 min).
                                # Set "ogg" for Opus; Groq-rejects -> automatic mp3 retry.
ASR_MP3_BITRATE = "32k"
ASR_LOW_LOGPROB = -1.0          # segment avg_logprob below this = low confidence
ASR_NO_SPEECH_DROP = 0.6        # drop segment if no_speech_prob above this AND logprob low
ASR_COMPRESSION_DROP = 2.4      # drop repetitive hallucinations

# --- Cache --------------------------------------------------------------------
CACHE_TTL_S = 24 * 3600
MAX_DOWNLOAD_BYTES = 600 * 1024 * 1024

# --- Transcript budget sent to the LLM --------------------------------------
GEMINI_MAX_TRANSCRIPT_CHARS = 250_000  # ~1h class is ~60k chars; above this we compact
GROQ_MAX_TRANSCRIPT_CHARS = 14_000     # Groq free-tier tokens/minute are small (input + max_tokens)
COMPACT_HEAD_S = 480                   # always keep first 8 min
COMPACT_TAIL_S = 480                   # always keep last 8 min


def rubric_for_prompt() -> str:
    """Render the LLM-scored criteria as plain text for the judge prompt."""
    lines = []
    for c in LLM_CRITERIA:
        lines.append(f"### {c.id} — {c.name}")
        lines.append(f"Measures: {c.measures}")
        lines.append(f"Look at: {c.evidence}")
        lines.append("Reviewer wording: " + "; ".join(f'"{w}"' for w in c.reviewer_wording))
        for k in sorted(c.anchors):
            lines.append(f"  {k} = {c.anchors[k]}")
        lines.append(f"If evidence is missing: {c.missing}")
        lines.append("")
    return "\n".join(lines).strip()


# --- Judge models and time budget (core/judge.py) ---------------------------------
DEFAULT_GEMINI_MODEL = "gemini-3.5-flash"
DEFAULT_LITE_MODEL = "gemini-3.5-flash-lite"
DEFAULT_GROQ_LLM_MODEL = "openai/gpt-oss-120b"
PRIMARY_BUDGET_S = 90         # main model: all attempts + backoff within this, then fall back
RETRY_BACKOFF_S = (10, 30)    # waits before retry 1 and 2 (503 / 5xx / timeout only)
FALLBACK_TIMEOUT_S = 45       # each fallback model gets one attempt of at most this long
MIN_ATTEMPT_S = 15            # don't start an attempt with less time than this left
GROQ_MAX_TOKENS = 2500        # Groq free tier counts max_tokens against tokens/minute

# --- Calibrated weights and cut-offs (written by calibrate.py, one file per model) -----
CALIBRATION_DIR = "config"
WEIGHTS = {c.id: c.weight for c in CRITERIA}   # defaults; setup is display-only (weight 0)


def model_slug(model: str) -> str:
    return re.sub(r"[^A-Za-z0-9.\-]+", "_", model or "unknown")


def calibration_path(model: str) -> Path:
    return Path(__file__).resolve().parent.parent / CALIBRATION_DIR / f"calibration_{model_slug(model)}.json"


def calibration_for(model: str | None, lite_model: str = DEFAULT_LITE_MODEL) -> dict:
    """Cut-offs and weights for the model that actually scored the class.
    Falls back to the lite model's file (with a note), then to defaults."""
    note = ""
    p = calibration_path(model) if model else None
    if not p or not p.exists():
        p = calibration_path(lite_model)
        note = (f"No calibration for {model}; using {lite_model} cut-offs." if p.exists()
                else "No calibration file found; using default cut-offs.")
        if not p.exists():
            p = None
    data = json.loads(p.read_text(encoding="utf-8")) if p else {}
    thresholds = {**THRESHOLDS, **{k: float(v) for k, v in data.get("thresholds", {}).items() if k in THRESHOLDS}}
    weights = {**WEIGHTS, **{k: float(v) for k, v in data.get("weights", {}).items() if k in WEIGHTS}}
    weights["setup"] = 0.0  # always display-only: frame checks were too noisy to score
    return {"thresholds": thresholds, "weights": weights, "file": p.name if p else None,
            "note": note, "calibrated": bool(data), "model": model}


def weight(cid: str) -> float:
    return WEIGHTS[cid]


def config_hash() -> str:
    """Changes whenever any calibration file changes, so cached results are not reused."""
    h = hashlib.sha256(json.dumps({"t": THRESHOLDS, "w": WEIGHTS}, sort_keys=True).encode())
    d = Path(__file__).resolve().parent.parent / CALIBRATION_DIR
    for f in sorted(d.glob("calibration_*.json")) if d.exists() else []:
        h.update(f.name.encode() + f.read_bytes())
    return h.hexdigest()[:10]
