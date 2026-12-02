"""Deterministic scoring: weighted mean -> label, setup adjustment, confidence.

The LLM never picks the label. It scores criteria with evidence; this module
turns those scores into Poor / Average / Good / Excellent.
"""
from __future__ import annotations

from core import rubric

SETUP_STUB = {"status": "not_assessed", "score": None, "issues": [],
              "note": "Setup not assessed (transcript-only run)."}


def label_from_score(x: float) -> str:
    t = rubric.THRESHOLDS
    if x >= t["Excellent"]:
        return "Excellent"
    if x >= t["Good"]:
        return "Good"
    if x >= t["Average"]:
        return "Average"
    return "Poor"


def apply_setup(label: str, status: str) -> tuple[str, str]:
    """Severe -> drop one tier. Moderate -> cannot be Excellent. Never more than one tier."""
    i = rubric.LABELS.index(label)
    if status == "severe":
        new = rubric.LABELS[max(0, i - 1)]
        return new, ("Severe setup problem: label lowered one tier." if new != label
                     else "Severe setup problem (label already Poor).")
    if status == "moderate" and label == "Excellent":
        return "Good", "Setup problem: Excellent capped at Good."
    return label, ""


def score_class(criteria: dict, setup: dict | None = None, transcript_low_quality: bool = False) -> dict:
    """criteria: {criterion_id: {"score": int|None, ...}} for the LLM criteria.
    setup: {"status": "not_assessed"|"ok"|"moderate"|"severe", "score": float|None, "issues": [...]}.
    """
    setup = setup or SETUP_STUB
    scores: dict[str, float] = {}
    na: list[str] = []
    for c in rubric.CRITERIA:
        if c.source == "local":
            val = setup.get("score") if setup.get("status") != "not_assessed" else None
        else:
            val = (criteria.get(c.id) or {}).get("score")
        if val is None:
            na.append(c.id)
        else:
            scores[c.id] = float(val)

    llm_scored = [cid for cid in rubric.LLM_CRITERIA_IDS if cid in scores]
    llm_na = [cid for cid in rubric.LLM_CRITERIA_IDS if cid not in scores]

    result = {
        "weighted_score": None, "base_label": None, "label": None,
        "setup_status": setup.get("status", "not_assessed"),
        "setup_issues": setup.get("issues", []),
        "setup_adjustment": "", "weights_used": {}, "scores": scores, "na": na,
        "confidence": "Low", "confidence_reasons": [],
    }

    if not scores:
        result["confidence_reasons"].append("No criterion could be scored.")
        return result

    total_w = sum(rubric.CRITERIA_BY_ID[cid].weight for cid in scores)
    weights = {cid: rubric.CRITERIA_BY_ID[cid].weight / total_w for cid in scores}
    weighted = sum(scores[cid] * weights[cid] for cid in scores)
    base = label_from_score(weighted)
    final, adj = apply_setup(base, result["setup_status"])
    if not llm_scored:
        cap = rubric.SETUP_ONLY_LABEL_CAP
        if rubric.LABELS.index(final) > rubric.LABELS.index(cap):
            final = cap
            adj = (adj + " " if adj else "") + f"Teaching not assessed: label capped at {cap}."

    # Confidence
    levels = ["Low", "Medium", "High"]
    level = 2
    reasons = []
    if not llm_scored:
        level = 0
        reasons.append("No teaching criterion scored (no usable transcript); label rests on setup only.")
    elif len(llm_na) >= 2:
        level = 0
        reasons.append(f"{len(llm_na)} teaching criteria could not be scored.")
    elif len(llm_na) == 1:
        level = 1
        reasons.append(f"'{rubric.CRITERIA_BY_ID[llm_na[0]].name}' could not be scored.")
    if transcript_low_quality and level > 0:
        level -= 1
        reasons.append("Transcript quality is low in parts.")
    if result["setup_status"] == "not_assessed":
        reasons.append("Camera/background/lighting not assessed.")
    edge = min(abs(weighted - v) for v in rubric.THRESHOLDS.values())
    if edge < 0.1 and level > 0:
        level -= 1
        reasons.append(f"Score {weighted:.2f} is within 0.1 of a label boundary.")

    result.update(weighted_score=round(weighted, 2), base_label=base, label=final,
                  setup_adjustment=adj, weights_used={k: round(v, 3) for k, v in weights.items()},
                  confidence=levels[level], confidence_reasons=reasons)
    return result
