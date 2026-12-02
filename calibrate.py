"""Calibrate label cut-offs (and, if needed, criterion weights) on the labelled samples.

    python calibrate.py                          # main model (GEMINI_MODEL): 1 call per sample, cached
    python calibrate.py --demos samples/demo     # then the demos ONCE with that model's saved config
    python calibrate.py --model gemini-3.5-flash-lite   # optional: calibrate another model separately

- Teaching scores come from each sample's .vtt, scored by ONE model with retries but no
  fallback, so every score comes from the same model. Failed calls are never cached.
- Scores are cached per model in calibration/judge_scores_<model>.json (scores only, no quotes),
  keyed by transcript hash + prompt version, so old scores from other prompts/models are ignored.
- Writes config/calibration_<model>.json (the app loads the file matching the model it used).
  Setup is display-only (weight 0). README table is written for the main model only.
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from core import rubric  # noqa: E402
from core.ingest import cleanup, new_workdir, sha256_file  # noqa: E402
from core.judge import PROMPT_PATH, SCHEMA_PATH, JudgeError, RateLimited, get_secret, run_judge  # noqa: E402
from core.media import MediaError, extract_audio_chunks, map_keyframes, probe  # noqa: E402
from core.setup_check import analyse_frame, assess_setup, load_reference, quality_complaints  # noqa: E402
from core.transcript import parse_vtt  # noqa: E402

TIER_TO_LABEL = {"excellent": "Excellent", "good": "Good", "average": "Average", "weak": "Poor", "quality": "Poor"}
TIER_ORDER = ["excellent", "good", "average", "weak", "quality"]
CACHE_PATH = None   # set in main() per model
CONFIG_PATH = None
MODEL = None
README = ROOT / "README.md"
CRIT = [c.id for c in rubric.CRITERIA]
SHORT = {"rapport_intro": "Rap", "individual_questions": "Ind", "energy_interaction": "Ene",
         "teaching": "Tea", "conclusion_homework": "Con", "setup": "Set"}
DEFAULT_W = {c.id: c.weight for c in rubric.CRITERIA}
VIDEO_EXTS = {".mp4", ".mkv", ".mov", ".webm", ".m4v"}
L = rubric.LABELS  # Poor, Average, Good, Excellent


def judge_version() -> str:
    blob = PROMPT_PATH.read_text(encoding="utf-8") + SCHEMA_PATH.read_text(encoding="utf-8") + rubric.rubric_for_prompt()
    return hashlib.sha256(blob.encode()).hexdigest()[:10]


def sample_id(path: Path, tier: str, i: int) -> str:
    m = re.search(r"B\d{3,4}", path.stem)
    return m.group(0) if m else f"{tier}-{i + 1}"


def load_cache() -> dict:
    return json.loads(CACHE_PATH.read_text(encoding="utf-8")) if CACHE_PATH.exists() else {}


def save_cache(c: dict) -> None:
    CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
    CACHE_PATH.write_text(json.dumps(c, indent=1), encoding="utf-8")


# --- per-sample assessment ----------------------------------------------------------
def assess(video: Path | None, vtt: Path | None, cache: dict, ref) -> dict:
    """Returns {"scores": {criterion: score|None}, "setup": status, "model": str}."""
    t0 = time.time()
    segments = parse_vtt(vtt.read_bytes()) if vtt else None
    src_sha = hashlib.sha256(vtt.read_bytes()).hexdigest() if vtt else sha256_file(video)
    key = f"{src_sha}|{judge_version()}|{MODEL}"
    info = probe(video) if video else None

    if key not in cache:
        if segments is None:  # demo without .vtt: Groq Whisper
            from core.asr import transcribe
            wd = new_workdir()
            try:
                segments, _ = transcribe(extract_audio_chunks(video, wd / "audio", info["duration_s"]))
            finally:
                cleanup(wd)
        provider = "groq" if ("/" in MODEL or MODEL.startswith(("llama", "openai"))) else "gemini"
        judged = run_judge(segments, chain=[{"tier": "primary", "provider": provider, "model": MODEL}])
        if judged.get("model_id") != MODEL:  # never cache a result from another model
            raise JudgeError(f"Scored by {judged.get('model_id')}, expected {MODEL}; not cached.")
        cache[key] = {"scores": {cid: c["score"] for cid, c in judged["criteria"].items()},
                      "model": judged["model_id"], "judge_s": round(time.time() - t0, 1),
                      "attempts": judged.get("attempts", [])}
        save_cache(cache)

    entry = cache[key]
    setup = {"status": "not_assessed", "score": None}
    if info and info["has_video"]:
        frames = map_keyframes(video, info["duration_s"], analyse_frame)
        setup = assess_setup(frames, ref, None, quality_complaints(segments or []), True)
    scores = dict(entry["scores"])
    scores["setup"] = setup["score"] if setup["status"] != "not_assessed" else None
    return {"scores": scores, "setup": setup["status"], "setup_issues": len(setup.get("issues", [])),
            "model": entry["model"]}


# --- scoring maths (same rules as core/scoring.py) ----------------------------------
def wscore(scores: dict, w: dict) -> float | None:
    present = {k: v for k, v in scores.items() if v is not None and w.get(k, 0) > 0}
    tw = sum(w[k] for k in present)
    return sum(present[k] * w[k] for k in present) / tw if tw else None


def to_label(x: float | None, cuts: dict) -> str | None:
    if x is None:
        return None
    if x >= cuts["Excellent"]:
        return "Excellent"
    if x >= cuts["Good"]:
        return "Good"
    if x >= cuts["Average"]:
        return "Average"
    return "Poor"


def fit_cuts(rows: list[dict], w: dict) -> dict:
    """Cut-offs at midpoints between the mean weighted scores of adjacent labels."""
    means = {}
    for lab in L:
        xs = [wscore(r["scores"], w) for r in rows if r["true"] == lab]
        xs = [x for x in xs if x is not None]
        if xs:
            means[lab] = sum(xs) / len(xs)
    cuts = {"Excellent": 4.2, "Good": 3.5, "Average": 2.7}  # used only where a tier has no samples
    for lo, hi in (("Poor", "Average"), ("Average", "Good"), ("Good", "Excellent")):
        if lo in means and hi in means:
            cuts[hi] = (means[lo] + means[hi]) / 2
    a, g, e = sorted([cuts["Average"], cuts["Good"], cuts["Excellent"]])  # keep them ordered
    return {"Average": round(a, 3), "Good": round(g, 3), "Excellent": round(e, 3)}


def evaluate(rows: list[dict], w: dict, cuts: dict) -> tuple[int, int]:
    exact = within = 0
    for r in rows:
        p = to_label(wscore(r["scores"], w), cuts)
        if p is None:
            continue
        d = abs(L.index(p) - L.index(r["true"]))
        exact += d == 0
        within += d <= 1
    return exact, within


def loo_exact(rows: list[dict], w: dict) -> int:
    """Leave-one-out: fit cut-offs without sample i, then predict sample i."""
    hits = 0
    for i, r in enumerate(rows):
        cuts = fit_cuts(rows[:i] + rows[i + 1:], w)
        p = to_label(wscore(r["scores"], w), cuts)
        hits += p == r["true"]
    return hits


def norm(w: dict) -> dict:
    w = {**w, "setup": 0}
    s = sum(w.values())
    return {k: round(v / s, 3) for k, v in w.items()}


def _grid() -> list[dict]:
    out = []
    teach = [c for c in CRIT if c != "setup"]
    for combo in itertools.product([0, 1, 2, 3], repeat=len(teach)):
        if sum(combo) == 0:
            continue
        out.append(norm({**dict(zip(teach, combo)), "setup": 0}))  # setup is display-only
    return out


def search_weights(rows: list[dict], use_loo: bool = True) -> tuple[dict, dict]:
    """Pick weights by (leave-one-out exact, exact, within-one, closeness to the feedback-based prior)."""
    prior = norm(DEFAULT_W)
    best, best_key = None, None
    for w in _grid():
        cuts = fit_cuts(rows, w)
        ex, wi = evaluate(rows, w, cuts)
        loo = loo_exact(rows, w) if use_loo else 0
        dist = sum(abs(w[k] - prior[k]) for k in CRIT)
        k = (loo, ex, wi, -dist)
        if best_key is None or k > best_key:
            best_key, best = k, (w, cuts)
    return best


def nested_loo_search(rows: list[dict]) -> int:
    """Honest estimate for the re-weighting procedure: for each sample, search weights
    and cut-offs WITHOUT it, then predict it."""
    hits = 0
    for i, r in enumerate(rows):
        rest = rows[:i] + rows[i + 1:]
        w, cuts = search_weights(rest, use_loo=False)
        hits += to_label(wscore(r["scores"], w), cuts) == r["true"]
    return hits


# --- reporting ----------------------------------------------------------------------
def table(rows: list[dict], w: dict, cuts: dict, with_truth: bool = True) -> str:
    head = ["Tier", "Sample"] + [SHORT[c] for c in CRIT] + ["Weighted", "Predicted"]
    if with_truth:
        head += ["Expected", "Correct"]
    out = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for r in rows:
        x = wscore(r["scores"], w)
        p = to_label(x, cuts)
        cells = [r["tier"], r["id"]] + ["–" if r["scores"].get(c) is None else f"{r['scores'][c]:g}" for c in CRIT]
        cells += ["–" if x is None else f"{x:.2f}", p or "–"]
        if with_truth:
            cells += [r["true"], "yes" if p == r["true"] else ("within 1" if p and abs(L.index(p) - L.index(r["true"])) == 1 else "no")]
        out.append("| " + " | ".join(cells) + " |")
    return "\n".join(out)


def write_readme(section: str) -> None:
    start, end = "<!-- CALIBRATION:START -->", "<!-- CALIBRATION:END -->"
    text = README.read_text(encoding="utf-8")
    if start in text and end in text:
        text = text[: text.index(start) + len(start)] + "\n" + section + "\n" + text[text.index(end):]
    else:
        text += f"\n{start}\n{section}\n{end}\n"
    README.write_text(text, encoding="utf-8")


def collect(samples: Path) -> list[tuple[str, int, Path | None, Path | None]]:
    items = []
    for tier in TIER_ORDER:
        d = next((p for p in samples.iterdir() if p.is_dir() and p.name.lower() == tier), None)
        if d is None:
            print(f"! no folder for tier '{tier}' under {samples}")
            continue
        videos = sorted(p for p in d.iterdir() if p.suffix.lower() in VIDEO_EXTS)
        vtts = sorted(d.glob("*.vtt"))
        for i, v in enumerate(videos):
            vtt = v.with_suffix(".vtt") if v.with_suffix(".vtt").exists() else (vtts[i] if i < len(vtts) else None)
            items.append((tier, i, v, vtt))
    return items


def run_samples(args) -> None:
    cache, ref = load_cache(), load_reference()
    rows = []
    for tier, i, video, vtt in collect(Path(args.samples)):
        sid = sample_id(video, tier, i)
        if vtt is None:
            print(f"! {tier}/{sid}: no .vtt, skipped (calibration uses transcripts)")
            continue
        try:
            print(f"  {tier:9s} {sid:8s} …", end="", flush=True)
            r = assess(video, vtt, cache, ref)
            print(f" {r['model']}  setup={r['setup']}")
        except RateLimited as e:
            print(f"\n! {MODEL} rate limited ({e}). Scores so far are cached; rerun later to continue.")
            break
        except (JudgeError, MediaError, ValueError) as e:
            print(f"\n! {tier}/{sid}: {e}")
            continue
        rows.append({"tier": tier, "id": sid, "true": TIER_TO_LABEL[tier], **r})
    if len(rows) < 4:
        sys.exit("Too few scored samples to calibrate.")

    w0 = norm(DEFAULT_W)
    c0 = fit_cuts(rows, w0)
    ex0, wi0 = evaluate(rows, w0, c0)
    loo0 = loo_exact(rows, w0)
    n = len(rows)
    print(f"\nDefault weights {w0}\nFitted cut-offs {c0}")
    print(f"Exact {ex0}/{n} · within one tier {wi0}/{n} · leave-one-out exact {loo0}/{n}\n")
    print(table(rows, w0, c0))

    chosen_w, chosen_c, note = w0, c0, "Default (feedback-based) weights; cut-offs fitted."
    if ex0 < 8:
        print("\nExact match below 8/10: searching weights on cached scores (no API calls)…")
        w1, c1 = search_weights(rows)
        ex1, wi1 = evaluate(rows, w1, c1)
        loo1 = nested_loo_search(rows)
        print(f"Re-weighted {w1}\nCut-offs {c1}")
        print(f"Exact {ex1}/{n} · within one tier {wi1}/{n} · nested leave-one-out exact {loo1}/{n}")
        print("⚠ Only 2 samples per tier: in-sample accuracy overstates real accuracy. "
              "Leave-one-out is the more honest number.")
        if loo1 > loo0:
            chosen_w, chosen_c = w1, c1
            note = (f"Re-weighted: nested leave-one-out exact improved {loo0}/{n} → {loo1}/{n} "
                    f"(default weights in-sample {ex0}/{n}, re-weighted {ex1}/{n}).")
            print("\n" + table(rows, w1, c1))
        else:
            note = (f"Re-weighting improved in-sample fit ({ex0}→{ex1}/{n}) but not leave-one-out "
                    f"(nested {loo0}→{loo1}/{n}); kept default weights to avoid overfitting.")
        print("\n" + note)

    exf, wif = evaluate(rows, chosen_w, chosen_c)
    loof = loo_exact(rows, chosen_w) if chosen_w is w0 else loo1
    CONFIG_PATH.parent.mkdir(parents=True, exist_ok=True)
    CONFIG_PATH.write_text(json.dumps({
        "thresholds": chosen_c, "weights": chosen_w, "n_samples": n, "exact": exf, "within_one": wif,
        "loo_exact": loof, "note": note, "judge_version": judge_version(),
        "fitted_at": time.strftime("%Y-%m-%d %H:%M")}, indent=2), encoding="utf-8")
    print(f"\nSaved {CONFIG_PATH.relative_to(ROOT)}: cut-offs {chosen_c}")
    if MODEL != get_secret("GEMINI_MODEL", rubric.DEFAULT_GEMINI_MODEL):
        print("(Not the main model: README left unchanged.)")
        return

    section = (f"### Calibration results ({MODEL})\n\nWeak and Quality-issue samples are labelled **Poor**. "
               f"Teaching scores from each sample's .vtt; setup from the video is shown for reference only "
               f"(weight 0, not in the label).\n\n"
               f"{table(rows, chosen_w, chosen_c)}\n\n"
               f"**Exact match {exf}/{n} · within one tier {wif}/{n} · leave-one-out exact {loof}/{n}.** {note}\n\n"
               f"Cut-offs: Average ≥ {chosen_c['Average']}, Good ≥ {chosen_c['Good']}, Excellent ≥ {chosen_c['Excellent']}. "
               f"Weights: " + ", ".join(f"{SHORT[k]} {v:.0%}" for k, v in chosen_w.items()) + ".\n\n"
               f"With two samples per tier these numbers are indicative only.")
    write_readme(section)
    print("Wrote the results table into README.md")


def run_demos(args) -> None:
    if not CONFIG_PATH.exists():
        sys.exit(f"Run calibration for {MODEL} first ({CONFIG_PATH.name} not found).")
    cache, ref = load_cache(), load_reference()
    calib = rubric.calibration_for(MODEL)
    w, cuts = calib["weights"], calib["thresholds"]
    demo_dir = Path(args.demos)
    videos = sorted(p for p in demo_dir.iterdir() if p.suffix.lower() in VIDEO_EXTS)
    vtt_only = sorted(p for p in demo_dir.glob("*.vtt") if not any(p.stem == v.stem for v in videos))
    rows = []
    for i, item in enumerate(videos + vtt_only):
        video = item if item.suffix.lower() in VIDEO_EXTS else None
        vtt = item.with_suffix(".vtt") if item.with_suffix(".vtt").exists() else None
        sid = sample_id(item, "demo", i)
        print(f"  demo {sid} ({'vtt' if vtt else 'Groq transcription'}) …", end="", flush=True)
        try:
            r = assess(video, vtt, cache, ref)
        except (RateLimited, JudgeError, MediaError, ValueError) as e:
            print(f"\n! {sid}: {e}  (not cached; rerun to retry)")
            continue
        print(f" {r['model']}")
        rows.append({"tier": "demo", "id": sid, "true": None, **r})
    if rows:
        t = table(rows, w, cuts, with_truth=False)
        print("\n" + t + "\n\nHeld-out demos: labels reported as-is; no tuning afterwards.")
        text = README.read_text(encoding="utf-8")
        marker = "<!-- CALIBRATION:END -->"
        demo = f"\n### Held-out demo classes ({MODEL}; run once, no retuning)\n\n{t}\n"
        if "### Held-out demo classes" not in text and marker in text:
            README.write_text(text.replace(marker, demo + marker), encoding="utf-8")
            print("Added demo results to README.md")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--samples", default="samples")
    ap.add_argument("--demos", help="folder with the 2 unlabelled demo classes; runs them with the saved config")
    ap.add_argument("--model", help="model to calibrate (default: GEMINI_MODEL secret or gemini-3.5-flash)")
    args = ap.parse_args()
    global MODEL, CACHE_PATH, CONFIG_PATH
    MODEL = args.model or get_secret("GEMINI_MODEL", rubric.DEFAULT_GEMINI_MODEL)
    CACHE_PATH = ROOT / "calibration" / f"judge_scores_{rubric.model_slug(MODEL)}.json"
    CONFIG_PATH = rubric.calibration_path(MODEL)
    print(f"Model: {MODEL}  ·  scores cache: {CACHE_PATH.relative_to(ROOT)}  ·  config: {CONFIG_PATH.relative_to(ROOT)}")
    run_demos(args) if args.demos else run_samples(args)


if __name__ == "__main__":
    main()
