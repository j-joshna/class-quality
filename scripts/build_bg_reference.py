"""Build the 8x8 background reference from tutor tiles in good samples, and report
setup metrics for every sample so you can check the Quality-issue pair triggers a warning.

Stores histogram NUMBERS only (assets/bg_reference.json). No frames or crops are saved.

Usage (from the repo root):
    python scripts/build_bg_reference.py --samples samples --ref-tiers Excellent Good
    python scripts/build_bg_reference.py --threshold 0.75      # rebuild with a chosen threshold
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from core import rubric  # noqa: E402
from core.media import map_keyframes, probe  # noqa: E402
from core.setup_check import analyse_frame, assess_setup, quality_complaints, similarity  # noqa: E402
from core.transcript import parse_vtt  # noqa: E402

VIDEO_EXTS = {".mp4", ".mkv", ".mov", ".webm", ".m4v"}


def pick_prototypes(hists: np.ndarray, keep_frac: float = 0.4, max_n: int = 40) -> np.ndarray:
    """The branded background is the most repeated tile appearance in good classes:
    keep the histograms with the highest similarity to their nearest neighbours."""
    c = np.corrcoef(hists)
    np.fill_diagonal(c, -1)
    k = min(10, len(hists) - 1)
    density = np.sort(c, axis=1)[:, -k:].mean(axis=1)
    order = np.argsort(-density)[: max(1, int(len(hists) * keep_frac))]
    if len(order) > max_n:
        order = order[np.linspace(0, len(order) - 1, max_n).astype(int)]
    return hists[order]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--samples", default="samples")
    ap.add_argument("--ref-tiers", nargs="+", default=["Excellent", "Good"])
    ap.add_argument("--threshold", type=float, default=rubric.BG_SIMILARITY_DEFAULT)
    ap.add_argument("--out", default=str(ROOT / rubric.BG_REFERENCE_PATH))
    args = ap.parse_args()

    videos = sorted(p for p in Path(args.samples).rglob("*") if p.suffix.lower() in VIDEO_EXTS)
    if not videos:
        sys.exit(f"No videos under {args.samples}")
    ref_tiers = {t.lower() for t in args.ref_tiers}

    per_video = {}
    for v in videos:
        info = probe(v)
        frames = map_keyframes(v, info["duration_s"], analyse_frame) if info["has_video"] else []
        per_video[v] = (frames, info)
        print(f"  read {len(frames):2d} keyframes  {v.parent.name}/{v.name}", flush=True)

    ref_hists = [f["tile"]["hist"] for v, (frames, _) in per_video.items()
                 if v.parent.name.lower() in ref_tiers
                 for f in frames if f["tile"]["mean"] >= rubric.BLACK_MEAN_MAX]
    if len(ref_hists) < 10:
        sys.exit("Too few tile crops from the reference tiers. Check --ref-tiers matches your folder names.")
    protos = pick_prototypes(np.stack(ref_hists))
    ref = {"prototypes": protos, "threshold": args.threshold}

    print(f"\nReference: {len(protos)} prototypes from {len(ref_hists)} tiles. Threshold {args.threshold}\n")
    print(f"{'sample':38s} {'mode':5s} {'bg@.6':>6s} {'bg@.7':>6s} {'bg@.8':>6s} {'face':>5s} "
          f"{'camOff':>6s} {'dark':>5s} {'noFace|bg':>9s} {'cmpl':>4s}  status / issues")
    for v, (frames, info) in per_video.items():
        sims = [similarity(f["tile"]["hist"], protos) for f in frames]
        at = lambda thr: f"{np.mean([s >= thr for s in sims]):.0%}" if sims else "-"
        vtt = v.with_suffix(".vtt")
        complaints = quality_complaints(parse_vtt(vtt.read_bytes())) if vtt.exists() else []
        res = assess_setup(frames, ref, None, complaints, info["has_video"])
        m = res["metrics"]
        fmt = lambda x: "-" if x is None else f"{x:.0%}"
        issues = "; ".join(i["severity"][:3] + ": " + i["text"] for i in res["issues"]) or "-"
        print(f"{(v.parent.name + '/' + v.stem)[:38]:38s} {m.get('mode', '-')[:5]:5s} {at(.6):>6s} {at(.7):>6s} "
              f"{at(.8):>6s} {fmt(m.get('face_share')):>5s} {fmt(m.get('camera_off_share')):>6s} "
              f"{fmt(m.get('dark_share')):>5s} {fmt(m.get('face_missing_with_bg')):>9s} "
              f"{m.get('quality_complaints', 0):>4d}  {res['status'].upper()} | {issues}")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({
        "bins": [18, 16], "threshold": args.threshold, "n_prototypes": int(len(protos)),
        "built_from_tiers": sorted(ref_tiers), "n_tiles": len(ref_hists),
        "prototypes": np.round(protos, 5).tolist()}), encoding="utf-8")
    print(f"\nWrote {out} (numbers only). Both Quality-issue samples should show MODERATE or SEVERE;")
    print("Excellent/Good should be OK. If not, rerun with a different --threshold or tune core/rubric.py.")


if __name__ == "__main__":
    main()
