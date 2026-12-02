"""Camera / background / lighting checks from sampled keyframes.

Runs entirely on the server. Frames and crops exist only in memory while one frame
is analysed; only numbers are kept. Nothing visual is stored or sent anywhere.

Layout assumption (from the sample recordings): Zoom-style screen share, with the
active speaker's webcam as a small tile in the top-right corner (rubric.TILE_BOX).
The tutor's tile shows the branded 8x8 background; children's tiles don't.
If no tile is found, the full frame is analysed instead; if that is unclear too,
setup is "not assessed" with no penalty.
"""
from __future__ import annotations

import json
import re
import threading
from pathlib import Path

import numpy as np

from core import rubric
from core.transcript import Segment, fmt_ts

ROOT = Path(__file__).resolve().parent.parent
HIST_BINS = (18, 16)  # hue, saturation

_local = threading.local()  # one detector per thread: CascadeClassifier is not thread-safe


def _faces():
    """Haar face detector for this thread, or None if it can't be loaded (face checks skipped)."""
    if not hasattr(_local, "det"):
        try:
            import cv2
            c = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
            _local.det = None if c.empty() else c
        except Exception:
            _local.det = None
    return _local.det


# --- per-region features ---------------------------------------------------------
def ring_hist(img: np.ndarray) -> np.ndarray:
    """Hue/saturation histogram of the region's outer ring (top band + side bands),
    where the background is visible around the person."""
    import cv2
    h, w = img.shape[:2]
    mask = np.zeros((h, w), np.uint8)
    mask[: max(1, int(h * 0.22)), :] = 255
    mask[:, : max(1, int(w * 0.22))] = 255
    mask[:, w - max(1, int(w * 0.22)):] = 255
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1], mask, list(HIST_BINS), [0, 180, 0, 256]).flatten().astype(np.float32)
    s = hist.sum()
    return hist / s if s > 0 else hist


def region_features(img: np.ndarray) -> dict:
    import cv2
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape
    min_face = max(20, int(min(h, w) * 0.12))
    det = _faces()
    face = None
    if det is not None:
        face = len(det.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(min_face, min_face))) > 0
    return {
        "mean": float(gray.mean()),
        "blur": float(cv2.Laplacian(gray, cv2.CV_64F).var()),
        "face": face,  # None = detector unavailable
        "hist": ring_hist(img),
        "thumb": cv2.resize(gray, (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32),
    }


def crop_tile(img: np.ndarray, box=rubric.TILE_BOX) -> np.ndarray:
    h, w = img.shape[:2]
    x0, y0, x1, y1 = box
    return img[int(y0 * h): max(int(y0 * h) + 1, int(y1 * h)), int(x0 * w): max(int(x0 * w) + 1, int(x1 * w))]


def analyse_frame(t: float, actual: float | None, img: np.ndarray) -> dict:
    """Tile at native resolution + full frame at FULL_FRAME_WIDTH. The image is not kept."""
    import cv2
    h, w = img.shape[:2]
    full = cv2.resize(img, (rubric.FULL_FRAME_WIDTH, max(1, int(h * rubric.FULL_FRAME_WIDTH / w))),
                      interpolation=cv2.INTER_AREA) if w > rubric.FULL_FRAME_WIDTH else img
    return {"t": t, "pts": actual, "tile": region_features(crop_tile(img)), "full": region_features(full)}


# --- background reference -----------------------------------------------------------
def load_reference(path: Path | None = None) -> dict | None:
    p = path or (ROOT / rubric.BG_REFERENCE_PATH)
    if not p.exists():
        return None
    data = json.loads(p.read_text(encoding="utf-8"))
    protos = np.asarray(data.get("prototypes", []), dtype=np.float32)
    if protos.size == 0:
        return None
    return {"prototypes": protos, "threshold": float(data.get("threshold", rubric.BG_SIMILARITY_DEFAULT))}


def similarity(hist: np.ndarray, protos: np.ndarray) -> float:
    """Max Pearson correlation between a histogram and the reference prototypes."""
    h = hist - hist.mean()
    p = protos - protos.mean(axis=1, keepdims=True)
    denom = np.linalg.norm(p, axis=1) * (np.linalg.norm(h) or 1.0)
    denom[denom == 0] = 1.0
    return float(np.max(p @ h / denom))


def attach_bg(frames: list[dict], ref: dict | None) -> None:
    for f in frames:
        for region in ("tile", "full"):
            r = f[region]
            r["bg_sim"] = similarity(r["hist"], ref["prototypes"]) if ref else None
            r["bg"] = bool(ref and r["bg_sim"] >= ref["threshold"])


# --- quality complaints in the transcript -------------------------------------------
_COMPLAINTS = re.compile(
    r"(can'?t|cannot|can not|not able to|unable to) (hear|see)|"
    r"not (audible|clear|visible)|"
    r"(voice|audio|sound|video|screen|you) (is |are )?(breaking|lagging|cutting|frozen|stuck|not clear)|"
    r"(network|internet|connection) (issue|problem|is slow|is weak|is bad)|"
    r"no (audio|sound|video)\b", re.IGNORECASE)


def quality_complaints(segments: list[Segment]) -> list[dict]:
    """Timestamps of lines where someone mentions an audio/video problem. Text is not kept."""
    out = []
    for s in segments:
        m = _COMPLAINTS.search(s.text)
        if m:
            out.append({"t": round(s.start, 1), "phrase": m.group(0).lower()})
    return out


# --- aggregation ---------------------------------------------------------------------
def _share(flags: list[bool]) -> float:
    return round(sum(flags) / len(flags), 3) if flags else 0.0


def _times(frames: list[dict], flags: list[bool], k: int = 6) -> list[str]:
    return [fmt_ts(f["t"]) for f, x in zip(frames, flags) if x][:k]


def assess_setup(frames: list[dict], ref: dict | None, asr_summary: dict | None = None,
                 complaints: list[dict] | None = None, has_video: bool = True) -> dict:
    """Combine frame metrics, ASR quality and transcript complaints into a setup result:
    {status: ok|moderate|severe|not_assessed, score: 1-5|None, issues: [...], metrics: {...}}"""
    issues: list[dict] = []
    metrics: dict = {"n_frames": len(frames)}
    frames_ok = False

    if has_video and len(frames) >= 5:
        frames = sorted(frames, key=lambda f: f["t"])
        attach_bg(frames, ref)
        tile_cam = [bool(f["tile"]["face"]) or f["tile"]["bg"] for f in frames]
        mode = "tile" if _share(tile_cam) >= rubric.TILE_MODE_MIN_SHARE else "full"
        regions = [f[mode] for f in frames]
        full_signal = [bool(r["face"]) or r["bg"] for r in regions]
        black = [r["mean"] < rubric.BLACK_MEAN_MAX for r in regions]
        if mode == "full" and _share(full_signal) < 0.2 and _share(black) < 0.5:
            metrics.update(mode="unclear")
        else:
            frames_ok = True
            # Frozen: consecutive *distinct* keyframes with near-identical pixels (tile mode only;
            # shared screens are legitimately static).
            frozen = [False] * len(frames)
            if mode == "tile":
                for i in range(1, len(frames)):
                    a, b = frames[i - 1], frames[i]
                    same_kf = a["pts"] is not None and b["pts"] is not None and abs(a["pts"] - b["pts"]) < 0.01
                    if same_kf or black[i] or black[i - 1]:
                        continue
                    if float(np.abs(a["tile"]["thumb"] - b["tile"]["thumb"]).mean()) < rubric.FROZEN_DIFF_MAX:
                        frozen[i] = True
            cam_off = black  # only black/blank tiles count; "frozen" was unreliable (still tutors)
            dark = [(not b) and r["mean"] < rubric.DARK_MEAN_MAX for b, r in zip(black, regions)]
            face_ok = all(r["face"] is not None for r in regions)
            faces = [bool(r["face"]) for r in regions]
            bg = [r["bg"] for r in regions] if ref else None
            bg_no_face = [r["bg"] and not r["face"] for r in regions] if (ref and face_ok) else None
            n_bg = sum(bg) if bg else 0
            metrics.update(
                mode=mode,
                camera_off_share=_share(cam_off), black_share=_share(black), frozen_share=_share(frozen),
                dark_share=_share(dark),
                bg_share=_share(bg) if bg is not None else None,
                face_share=_share(faces) if face_ok else None,
                face_missing_with_bg=round(sum(bg_no_face) / n_bg, 3) if (n_bg and bg_no_face) else None,
                median_bg_similarity=round(float(np.median([r["bg_sim"] for r in regions])), 3) if ref else None,
                mean_brightness=round(float(np.mean([r["mean"] for r in regions])), 1),
                median_blur=round(float(np.median([r["blur"] for r in regions])), 1),
            )
            if metrics["camera_off_share"] >= rubric.CAMERA_OFF_SEVERE:
                issues.append({"severity": "severe", "text": f"Webcam tile black (camera off) in "
                               f"{metrics['camera_off_share']:.0%} of sampled frames.", "times": _times(frames, cam_off)})
            elif metrics["camera_off_share"] >= rubric.CAMERA_OFF_MODERATE:
                issues.append({"severity": "moderate", "text": f"Webcam tile black (camera off) in "
                               f"{metrics['camera_off_share']:.0%} of sampled frames.", "times": _times(frames, cam_off)})
            if metrics["frozen_share"] > 0:
                issues.append({"severity": "info", "text": f"Webcam image unchanged between keyframes in "
                               f"{metrics['frozen_share']:.0%} of frames (may be a still tutor; not penalised).",
                               "times": _times(frames, frozen)})
            if ref is None:
                metrics["bg_note"] = "No 8x8 background reference file; background not checked."
            else:
                if metrics["bg_share"] < rubric.BG_SHARE_MIN:
                    issues.append({"severity": "moderate", "text": f"8x8 background seen in only "
                                   f"{metrics['bg_share']:.0%} of sampled frames.", "times": []})
                if n_bg >= 3 and (metrics["face_missing_with_bg"] or 0) > rubric.FACE_MISSING_WITH_BG:
                    issues.append({"severity": "moderate", "text": "8x8 background visible but no face detected in "
                                   f"{metrics['face_missing_with_bg']:.0%} of those frames (tutor may be out of frame).",
                                   "times": _times(frames, bg_no_face)})
            if metrics["dark_share"] > rubric.DARK_SHARE_MODERATE:
                issues.append({"severity": "moderate", "text": f"Dim lighting in {metrics['dark_share']:.0%} of "
                               "sampled frames.", "times": _times(frames, dark)})
            if rubric.BLUR_LAPLACIAN_MIN is not None and metrics["median_blur"] < rubric.BLUR_LAPLACIAN_MIN:
                issues.append({"severity": "moderate", "text": "Webcam image is blurry.", "times": []})
    elif has_video:
        metrics["mode"] = "too_few_frames"

    if asr_summary and asr_summary.get("unintelligible_share") is not None:
        share = asr_summary["unintelligible_share"]
        metrics["asr_unintelligible_share"] = share
        if share >= rubric.ASR_BAD_SEVERE:
            bad = [fmt_ts(c["offset"]) for c in asr_summary.get("chunks", []) if c.get("unintelligible")]
            issues.append({"severity": "severe", "text": f"Audio unintelligible in {share:.0%} of 10-minute chunks.",
                           "times": bad})
    if complaints:
        metrics["quality_complaints"] = len(complaints)
        if len(complaints) >= rubric.QUALITY_COMPLAINTS_MIN:
            eg = ", ".join(sorted({c["phrase"] for c in complaints})[:3])
            issues.append({"severity": "moderate", "text": f"Audio/video problems mentioned {len(complaints)} times "
                           f"in the class (e.g. \"{eg}\").", "times": [fmt_ts(c["t"]) for c in complaints[:6]]})

    sev = {i["severity"] for i in issues}
    if "severe" in sev:
        status, score = "severe", 1.0
    elif "moderate" in sev:
        n_mod = sum(i["severity"] == "moderate" for i in issues)
        status, score = "moderate", 3.0 if n_mod == 1 else 2.0
    elif frames_ok:
        status = "ok"
        bg_share = metrics.get("bg_share")
        score = 5.0 if bg_share is None or bg_share >= 0.5 else 4.0
    else:
        status, score = "not_assessed", None

    notes = {"tile": "Analysed the webcam tile in the top-right corner.",
             "full": "No webcam tile found; analysed the full frame.",
             "unclear": "Layout unclear (no tile or face found); camera checks not assessed, no penalty.",
             "too_few_frames": "Too few frames could be decoded; camera checks not assessed."}
    note = notes.get(metrics.get("mode"), "No video track; camera checks not assessed." if not has_video else "")
    return {"status": status, "score": score, "issues": issues, "metrics": metrics, "note": note}
