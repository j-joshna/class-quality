"""LLM judge: builds the prompt, calls Gemini (Groq fallback on rate limit),
parses JSON and verifies every quote against the transcript.

Only transcript TEXT is sent. Never audio, video or frames.
"""
from __future__ import annotations

import json
import os
import re
import time
import unicodedata
from pathlib import Path
from string import Template

from openai import (APIConnectionError, APIStatusError, APITimeoutError, BadRequestError,
                    InternalServerError, OpenAI, RateLimitError)

from core import rubric
from core.transcript import (Segment, compact_transcript, fmt_ts, malayalam_ratio,
                             parse_ts, transcript_stats)

ROOT = Path(__file__).resolve().parent.parent
PROMPT_PATH = ROOT / "prompts" / "judge.md"
SCHEMA_PATH = ROOT / "prompts" / "judge_schema.json"

GEMINI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai/"
GROQ_BASE_URL = "https://api.groq.com/openai/v1"
MAX_TOKENS = 4000
RETRYABLE = (InternalServerError, APITimeoutError, APIConnectionError)  # 5xx incl. 503, timeouts

# Injectable for tests.
_sleep = time.sleep
_now = time.monotonic


class JudgeError(Exception):
    pass


class RateLimited(JudgeError):
    pass


def get_secret(name: str, default: str | None = None) -> str | None:
    """Environment variable first, then Streamlit secrets (works in scripts too)."""
    if os.environ.get(name):
        return os.environ[name]
    try:
        import streamlit as st
        return st.secrets.get(name, default)
    except Exception:
        return default


# --- prompt -------------------------------------------------------------------
def _schema() -> dict:
    return json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))


_SCHEMA_HINT = """{
  "detected_languages": ["English", "Malayalam"],
  "teacher_identification": "string",
  "summary": "string",
  "criteria": [
    {"id": "rapport_intro", "score": 1-5 or 0 if N/A, "na_reason": "", "rationale": "string",
     "evidence": [{"timestamp": "MM:SS", "quote": "exact transcript text", "quote_language": "English",
                   "english_explanation": "string", "polarity": "positive|negative"}]},
    ... one object for each of: individual_questions, energy_interaction, teaching, conclusion_homework
  ],
  "recommendations": ["string"]
}"""


def _meta_text(stats: dict, compacted: bool) -> str:
    lines = [f"- Transcript length: {fmt_ts(stats['duration_s'])} ({stats['words']} words, {stats['n_segments']} lines)",
             f"- First speech at: {fmt_ts(stats['first_speech_s'])}"]
    if stats["speakers"]:
        lines.append("- Speaker word shares: " + ", ".join(
            f"{s['speaker']} {s['word_share']:.0%}" for s in stats["speakers"]))
    else:
        lines.append("- No speaker labels in transcript.")
    if compacted:
        lines.append("- The middle of the transcript was shortened; first and last 8 minutes are complete. "
                     "Judge 'teaching' from what is shown.")
    if stats.get("low_confidence_share", 0) > 0.2:
        lines.append(f"- {stats['low_confidence_share']:.0%} of lines were transcribed with low confidence.")
    return "\n".join(lines)


def _language_note(stats: dict) -> str:
    if stats["malayalam_ratio"] > 0.05:
        return ("This class uses Malayalam, possibly mixed with English (code-switching) and Manglish "
                "(Malayalam written in Latin letters). Quote exactly as written, in the original script, "
                "and give an English translation in english_explanation.")
    return ("The transcript appears to be mainly English. If you find Malayalam or other languages, quote them "
            "exactly as written and translate in english_explanation.")


def build_prompt(segments: list[Segment], budget_chars: int) -> tuple[str, dict, bool]:
    stats = transcript_stats(segments)
    text, compacted = compact_transcript(segments, budget_chars)
    prompt = Template(PROMPT_PATH.read_text(encoding="utf-8")).safe_substitute(
        rubric=rubric.rubric_for_prompt(),
        meta=_meta_text(stats, compacted),
        language_note=_language_note(stats),
        schema_hint=_SCHEMA_HINT,
        transcript=text,
    )
    return prompt, stats, compacted


# --- LLM calls ----------------------------------------------------------------
def _parse_json(text: str) -> dict:
    text = (text or "").strip()
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text)
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end == -1:
        raise JudgeError("Model did not return JSON.")
    try:
        return json.loads(text[start:end + 1])
    except json.JSONDecodeError as e:
        raise JudgeError(f"Model returned invalid JSON: {e}") from e


def _chat(client: OpenAI, model: str, prompt: str, attempts: list[dict], max_tokens: int = MAX_TOKENS) -> str:
    """Try each set of extra arguments in order; move to the next if the API rejects it
    (e.g. a model that doesn't support json_schema or reasoning_effort)."""
    last_err = None
    for extra in attempts:
        kwargs = {"model": model, "temperature": 0, "max_tokens": max_tokens,
                  "messages": [{"role": "user", "content": prompt}], **extra}
        try:
            resp = client.chat.completions.create(**kwargs)
            return resp.choices[0].message.content or ""
        except BadRequestError as e:
            last_err = e
            continue
    raise JudgeError(f"Model rejected the request: {last_err}")


def model_chain() -> list[dict]:
    """Main Gemini model (retried) -> Gemini lite -> Groq. Model ids come from secrets."""
    return [
        {"tier": "primary", "provider": "gemini", "model": get_secret("GEMINI_MODEL", rubric.DEFAULT_GEMINI_MODEL)},
        {"tier": "lite", "provider": "gemini", "model": get_secret("GEMINI_LITE_MODEL", rubric.DEFAULT_LITE_MODEL)},
        {"tier": "groq", "provider": "groq", "model": get_secret("GROQ_LLM_MODEL", rubric.DEFAULT_GROQ_LLM_MODEL)},
    ]


def _call_model(provider: str, model: str, prompt: str, timeout: float) -> dict:
    """One request (plus format downgrades on 400). Raises openai errors or JudgeError."""
    if provider == "gemini":
        key = get_secret("GEMINI_API_KEY")
        if not key:
            raise JudgeError("GEMINI_API_KEY is not set.")
        client = OpenAI(api_key=key, base_url=GEMINI_BASE_URL, timeout=timeout, max_retries=0)
        schema = {"type": "json_schema", "json_schema": {"name": "class_assessment", "schema": _schema()}}
        attempts = [{"response_format": schema, "reasoning_effort": "low"},
                    {"response_format": {"type": "json_object"}, "reasoning_effort": "low"},
                    {"response_format": {"type": "json_object"}}, {}]
        return _parse_json(_chat(client, model, prompt, attempts))
    key = get_secret("GROQ_API_KEY")
    if not key:
        raise JudgeError("GROQ_API_KEY is not set.")
    client = OpenAI(api_key=key, base_url=GROQ_BASE_URL, timeout=timeout, max_retries=0)
    attempts = [{"response_format": {"type": "json_object"}, "reasoning_effort": "low"},
                {"response_format": {"type": "json_object"}}, {}]
    return _parse_json(_chat(client, model, prompt, attempts, max_tokens=rubric.GROQ_MAX_TOKENS))


def _short(e: Exception) -> str:
    code = getattr(e, "status_code", None)
    return f"{type(e).__name__}{f' {code}' if code else ''}: {str(e)[:120]}"


def _try_model(step: dict, prompt: str, retries: bool, log: list) -> dict | None:
    """Primary: retries on 5xx/timeout with backoff, all within PRIMARY_BUDGET_S.
    Fallbacks: one attempt of at most FALLBACK_TIMEOUT_S. Returns parsed JSON or None."""
    budget = rubric.PRIMARY_BUDGET_S if retries else rubric.FALLBACK_TIMEOUT_S
    deadline = _now() + budget
    waits = (0,) + (tuple(rubric.RETRY_BACKOFF_S) if retries else ())
    for wait in waits:
        if wait:
            if _now() + wait + rubric.MIN_ATTEMPT_S > deadline:
                log.append(f"{step['model']}: no time left for another retry")
                break
            _sleep(wait)
        remaining = deadline - _now()
        if remaining < rubric.MIN_ATTEMPT_S and wait:
            break
        t = _now()
        try:
            out = _call_model(step["provider"], step["model"], prompt, timeout=max(remaining, rubric.MIN_ATTEMPT_S))
            log.append(f"{step['model']}: ok in {_now() - t:.0f} s")
            return out
        except RateLimitError as e:  # quota: waiting 10-30 s rarely helps -> fall back now
            log.append(f"{step['model']}: rate limited ({_short(e)})")
            return None
        except RETRYABLE as e:
            log.append(f"{step['model']}: {_short(e)}")
            continue
        except (JudgeError, APIStatusError) as e:  # bad output / other API error: don't retry
            log.append(f"{step['model']}: {_short(e)}")
            return None
    return None


# --- quote verification -------------------------------------------------------
def _norm(s: str) -> str:
    """NFC, casefold, drop punctuation and invisible format chars (ZWJ/ZWNJ), collapse spaces."""
    s = unicodedata.normalize("NFC", s or "").casefold()
    out = []
    for ch in s:
        cat = unicodedata.category(ch)
        if cat[0] in "LMN":
            out.append(ch)
        elif cat == "Cf":
            continue
        else:
            out.append(" ")
    return re.sub(r"\s+", " ", "".join(out)).strip()


def _grams(s: str, n: int = 3) -> set[str]:
    if len(s) < n:
        return {s} if s else set()
    return {s[i:i + n] for i in range(len(s) - n + 1)}


class QuoteMatcher:
    """Matches a quote against windows of up to 3 consecutive segments using
    character-trigram coverage (works for English, Malayalam and mixed text)."""

    def __init__(self, segments: list[Segment]):
        self.segments = segments
        self.seg_norm = [_norm(s.text) for s in segments]
        self.seg_grams = [_grams(t) for t in self.seg_norm]
        self.win_grams = []
        for i in range(len(segments)):
            joined = " ".join(self.seg_norm[i:i + 3])
            self.win_grams.append(_grams(joined))

    def match(self, quote: str, claimed_s: float | None) -> tuple[bool, float, int | None]:
        q = _norm(quote)
        qg = _grams(q)
        if not qg:
            return False, 0.0, None
        is_ml = malayalam_ratio(quote) >= rubric.MALAYALAM_QUOTE_RATIO
        threshold = rubric.QUOTE_MATCH_MALAYALAM if is_ml else rubric.QUOTE_MATCH_LATIN
        short = len(q) < rubric.SHORT_QUOTE_CHARS
        if short and claimed_s is None:
            return False, 0.0, None

        best = (-1.0, float("inf"), None)  # (coverage, distance, window index)
        for i, wg in enumerate(self.win_grams):
            dist = abs(self.segments[i].start - claimed_s) if claimed_s is not None else 0.0
            if short and dist > rubric.SHORT_QUOTE_WINDOW_S:
                continue
            cov = len(qg & wg) / len(qg)
            if cov > best[0] or (cov == best[0] and dist < best[1]):
                best = (cov, dist, i)
        cov, _, idx = best
        if idx is None or cov < threshold:
            return False, max(cov, 0.0), None
        # Pin the timestamp to the single segment in the window that matches best.
        cands = range(idx, min(idx + 3, len(self.segments)))
        seg_idx = max(cands, key=lambda j: len(qg & self.seg_grams[j]))
        return True, cov, seg_idx


def _name_patterns(segments: list[Segment]) -> list[tuple[re.Pattern, str]]:
    """Speaker labels from the transcript -> regexes that replace them with roles.
    The speaker with the most words is treated as the tutor."""
    words: dict[str, int] = {}
    for s in segments:
        if s.speaker:
            words[s.speaker] = words.get(s.speaker, 0) + len(s.text.split())
    if not words:
        return []
    tutor = max(words, key=words.get)
    pats = []
    for name in sorted(words, key=len, reverse=True):
        role = "the tutor" if name == tutor else "a student"
        variants = {name} | {tok for tok in re.split(r"\s+", name) if len(tok) >= 3}
        for v in sorted(variants, key=len, reverse=True):
            pats.append((re.compile(rf"(?<!\w){re.escape(v)}(?!\w)", re.IGNORECASE), role))
    return pats


def scrub(text: str, pats: list[tuple[re.Pattern, str]]) -> str:
    if not pats or not text:
        return text
    for pat, role in pats:
        text = pat.sub(role, text)
    # Capitalise a role that now starts a sentence.
    return re.sub(r"(^|[.!?]\s+)(the tutor|a student)", lambda m: m.group(1) + m.group(2)[0].upper() + m.group(2)[1:], text)


def verify(result: dict, segments: list[Segment]) -> dict:
    """Keep only evidence whose quote is found in the transcript. A criterion with
    no verified quote becomes N/A (score None), never 1."""
    matcher = QuoteMatcher(segments)
    raw = {c.get("id"): c for c in result.get("criteria", []) if isinstance(c, dict)}
    criteria, rejected = {}, []
    for cid in rubric.LLM_CRITERIA_IDS:
        c = raw.get(cid)
        if c is None:
            criteria[cid] = {"score": None, "na_reason": "Model returned no assessment.",
                             "rationale": "", "evidence": []}
            continue
        try:
            score = int(c.get("score", 0))
        except (TypeError, ValueError):
            score = 0
        verified = []
        for ev in c.get("evidence", []) or []:
            if not isinstance(ev, dict):
                continue
            claimed = parse_ts(ev.get("timestamp"))
            ok, cov, seg_idx = matcher.match(ev.get("quote", ""), claimed)
            item = {**ev, "match_score": round(cov, 2), "claimed_timestamp": ev.get("timestamp")}
            if ok:
                seg = segments[seg_idx]
                item.update(timestamp=fmt_ts(seg.start), timestamp_s=seg.start, verified=True)
                verified.append(item)
            else:
                item.update(verified=False, criterion=cid)
                rejected.append(item)
        verified.sort(key=lambda e: e["timestamp_s"])
        entry = {"rationale": c.get("rationale", ""), "evidence": verified,
                 "na_reason": c.get("na_reason", "") or ""}
        if score <= 0:
            entry.update(score=None, na_reason=entry["na_reason"] or "Model could not judge from the transcript.")
        elif not verified:
            entry.update(score=None, na_reason="No quote could be matched to the transcript.")
        else:
            entry["score"] = max(1, min(5, score))
            positives = [e for e in verified if e.get("polarity") == "positive"]
            if entry["score"] == 5 and len(positives) < rubric.FIVE_NEEDS_QUOTES:
                entry["score"] = 4
                entry["capped"] = f"5 capped at 4: fewer than {rubric.FIVE_NEEDS_QUOTES} verified positive quotes."
        criteria[cid] = entry
    # Privacy: names may stay only inside verbatim quotes.
    pats = _name_patterns(segments)
    for entry in criteria.values():
        entry["rationale"] = scrub(entry["rationale"], pats)
        for ev in entry["evidence"]:
            ev["english_explanation"] = scrub(ev.get("english_explanation", ""), pats)
    for ev in rejected:
        ev["english_explanation"] = scrub(ev.get("english_explanation", ""), pats)
    return {
        "criteria": criteria,
        "rejected_evidence": rejected,
        "summary": scrub(result.get("summary", ""), pats),
        "teacher_identification": scrub(result.get("teacher_identification", ""), pats),
        "detected_languages": result.get("detected_languages", []),
        "recommendations": [scrub(r, pats) for r in result.get("recommendations", []) if isinstance(r, str)][:3],
    }


# --- entry point --------------------------------------------------------------
def run_judge(segments: list[Segment], chain: list[dict] | None = None, allow_fallback: bool = True) -> dict:
    """Score with the main model (retries within ~90 s), then lite, then Groq.
    chain: override the model list (calibrate.py passes a single model, no fallback).
    Raises RateLimited / JudgeError if every model fails."""
    if not segments:
        raise JudgeError("Empty transcript.")
    steps = chain or model_chain()
    if not allow_fallback:
        steps = steps[:1]
    log: list[str] = []
    rate_limited_all = True
    for i, step in enumerate(steps):
        budget_chars = rubric.GROQ_MAX_TRANSCRIPT_CHARS if step["provider"] == "groq" else rubric.GEMINI_MAX_TRANSCRIPT_CHARS
        prompt, stats, compacted = build_prompt(segments, budget_chars)
        n_before = len(log)
        raw = _try_model(step, prompt, retries=(i == 0), log=log)
        if raw is not None:
            out = verify(raw, segments)
            public_stats = {**stats, "speakers": [
                {"speaker": "Speaker 1 (likely tutor)" if j == 0 else f"Speaker {j + 1}", "word_share": sp["word_share"]}
                for j, sp in enumerate(stats.get("speakers", []))]}
            notes = []
            if step["tier"] != "primary":
                notes.append(f"Main model unavailable; scored by fallback {step['model']} "
                             f"({'; '.join(log[:-1])}).")
            out.update(model_used=f"{step['model']}", model_id=step["model"], model_tier=step["tier"],
                       transcript_stats=public_stats, transcript_compacted=compacted, notes=notes, attempts=log)
            return out
        if not all("rate limited" in m for m in log[n_before:]):
            rate_limited_all = False
    msg = "All judge models failed: " + "; ".join(log)
    raise RateLimited(msg) if rate_limited_all else JudgeError(msg)
