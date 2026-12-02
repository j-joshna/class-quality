"""Deterministic scoring: weighted mean -> label, confidence.

The LLM never picks the label. It scores criteria with evidence; this module turns
those scores into Poor / Average / Good / Excellent using the cut-offs calibrated
for the model that actually produced the scores. Setup (criterion 6) is display-only.
"""
from __future__ import annotations

from core import rubric

SETUP_STUB = {"status": "not_assessed", "score": None, "issues": [],
              "note": "Setup not assessed (transcript-only run)."}
NOT_ASSESSED = "Teaching not assessed — try again"


def label_from_score(x: float, thresholds: dict | None = None) -> str:
    t = thresholds or rubric.THRESHOLDS
    if x >= t["Excellent"]:
        return "Excellent"
    if x >= t["Good"]:
        return "Good"
    if x >= t["Average"]:
        return "Average"
    return "Poor"


def apply_setup(label: str, status: str) -> tuple[str, str]:
    """Setup is advisory: never changes the label (kept for clarity in tests and UI)."""
    return label, ""


def score_class(criteria: dict, setup: dict | None = None, transcript_low_quality: bool = False,
                calib: dict | None = None) -> dict:
    setup = setup or SETUP_STUB
    calib = calib or rubric.calibration_for(None)
    weights_cfg, thresholds = calib["weights"], calib["thresholds"]

    scores: dict[str, float] = {}
    for c in rubric.CRITERIA:
        if c.source == "local":
            val = setup.get("score") if setup.get("status") != "not_assessed" else None
        else:
            val = (criteria.get(c.id) or {}).get("score")
        if val is not None:
            scores[c.id] = float(val)
    na = [c.id for c in rubric.CRITERIA if c.id not in scores]
    llm_scored = [cid for cid in rubric.LLM_CRITERIA_IDS if cid in scores]
    llm_na = [cid for cid in rubric.LLM_CRITERIA_IDS if cid not in scores]

    result = {
        "weighted_score": None, "base_label": None, "label": None, "not_assessed_message": None,
        "setup_status": setup.get("status", "not_assessed"), "setup_issues": setup.get("issues", []),
        "setup_adjustment": "", "weights_used": {}, "scores": scores, "na": na,
        "thresholds": thresholds, "calibration_file": calib.get("file"), "calibration_note": calib.get("note", ""),
        "confidence": "Low", "confidence_reasons": [],
    }
    if not llm_scored:
        result["not_assessed_message"] = NOT_ASSESSED
        result["confidence_reasons"].append("No teaching criterion could be scored, so no label is given.")
        return result

    used = {cid: weights_cfg.get(cid, 0.0) for cid in llm_scored}
    total_w = sum(used.values())
    if total_w <= 0:
        result["not_assessed_message"] = NOT_ASSESSED
        result["confidence_reasons"].append("Only zero-weight criteria could be scored.")
        return result
    weights = {cid: w / total_w for cid, w in used.items()}
    weighted = sum(scores[cid] * weights[cid] for cid in weights)
    label = label_from_score(weighted, thresholds)

    levels = ["Low", "Medium", "High"]
    level, reasons = 2, []
    if len(llm_na) >= 2:
        level = 0
        reasons.append(f"{len(llm_na)} teaching criteria could not be scored.")
    elif len(llm_na) == 1:
        level = 1
        reasons.append(f"'{rubric.CRITERIA_BY_ID[llm_na[0]].name}' could not be scored.")
    if transcript_low_quality and level > 0:
        level -= 1
        reasons.append("Transcript quality is low in parts.")
    if calib.get("note") and level > 0:
        level -= 1
        reasons.append(calib["note"])
    edge = min(abs(weighted - v) for v in thresholds.values())
    if edge < 0.1 and level > 0:
        level -= 1
        reasons.append(f"Score {weighted:.2f} is within 0.1 of a label boundary.")

    result.update(weighted_score=round(weighted, 2), base_label=label, label=label,
                  weights_used={k: round(v, 3) for k, v in weights.items()},
                  confidence=levels[level], confidence_reasons=reasons)
    return result
