"""Groq Whisper transcription. Used only when no .vtt is supplied.

Audio chunks (10 min each) are transcribed in parallel. Language is auto-detected
per chunk, so a 10-minute chunk is the unit for English/Malayalam code-switching.
"""
from __future__ import annotations

import re
import unicodedata
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from openai import APIConnectionError, APIStatusError, BadRequestError, OpenAI, RateLimitError

from core import rubric
from core.judge import get_secret
from core.media import reencode_mp3
from core.transcript import Segment

GROQ_BASE_URL = "https://api.groq.com/openai/v1"
_HALLUCINATIONS = re.compile(
    r"^(thank you( so much)?( for watching)?|thanks for watching|please subscribe|subscribe|"
    r"bye|you)[.! ]*$", re.IGNORECASE)


class ASRError(Exception):
    pass


class ASRRateLimited(ASRError):
    pass


def _as_dict(resp) -> dict:
    if isinstance(resp, dict):
        return resp
    if hasattr(resp, "model_dump"):
        return resp.model_dump()
    if hasattr(resp, "to_dict"):
        return resp.to_dict()
    return dict(resp)


def _transcribe_one(client: OpenAI, chunk: Path, offset: float) -> dict:
    model = get_secret("GROQ_ASR_MODEL", rubric.ASR_MODEL)

    def call(p: Path):
        with open(p, "rb") as f:
            return client.audio.transcriptions.create(
                model=model, file=(p.name, f.read()), response_format="verbose_json",
                temperature=0)  # no language: auto-detect per chunk

    fmt = chunk.suffix.lstrip(".")
    try:
        resp = call(chunk)
    except BadRequestError:
        if chunk.suffix == ".mp3":
            raise
        resp = call(reencode_mp3(chunk))  # Groq rejected .ogg -> retry as mp3
        fmt = "mp3 (fallback)"
    data = _as_dict(resp)
    return {"offset": offset, "language": data.get("language"), "segments": data.get("segments") or [],
            "format": fmt}


def clean_segments(chunk: dict) -> tuple[list[Segment], dict]:
    """Drop hallucinations; mark low-confidence segments; return per-chunk quality."""
    out, prev, repeats, logprobs = [], None, 0, []
    for s in chunk["segments"]:
        text = unicodedata.normalize("NFC", (s.get("text") or "").strip())
        if not text:
            continue
        lp = float(s.get("avg_logprob", 0) or 0)
        nsp = float(s.get("no_speech_prob", 0) or 0)
        cr = float(s.get("compression_ratio", 0) or 0)
        if nsp > rubric.ASR_NO_SPEECH_DROP and lp < rubric.ASR_LOW_LOGPROB:
            continue
        if cr > rubric.ASR_COMPRESSION_DROP:
            continue
        if _HALLUCINATIONS.match(text) and nsp > 0.3:
            continue
        repeats = repeats + 1 if text == prev else 0
        prev = text
        if repeats >= 2:  # same line three times in a row
            continue
        logprobs.append(lp)
        out.append(Segment(start=chunk["offset"] + float(s.get("start", 0)),
                           end=chunk["offset"] + float(s.get("end", 0)), text=text,
                           lang=chunk.get("language"), low_confidence=lp < rubric.ASR_LOW_LOGPROB))
    mean_lp = sum(logprobs) / len(logprobs) if logprobs else None
    quality = {"offset": chunk["offset"], "language": chunk.get("language"), "segments": len(out),
               "mean_logprob": round(mean_lp, 3) if mean_lp is not None else None,
               "unintelligible": mean_lp is not None and mean_lp < rubric.ASR_LOW_LOGPROB,
               "format": chunk.get("format")}
    return out, quality


def transcribe(chunks: list[tuple[Path, float]]) -> tuple[list[Segment], dict]:
    """Returns (segments, asr_summary). Raises ASRRateLimited or ASRError."""
    key = get_secret("GROQ_API_KEY")
    if not key:
        raise ASRError("GROQ_API_KEY is not set.")
    client = OpenAI(api_key=key, base_url=GROQ_BASE_URL, timeout=120, max_retries=1)
    try:
        with ThreadPoolExecutor(max_workers=min(6, len(chunks) or 1)) as ex:
            raw = list(ex.map(lambda c: _transcribe_one(client, c[0], c[1]), chunks))
    except RateLimitError as e:
        raise ASRRateLimited("Transcription rate limited.") from e
    except (APIStatusError, APIConnectionError) as e:
        raise ASRError(f"Transcription failed: {str(e)[:200]}") from e

    segments, chunk_q = [], []
    for c in raw:
        segs, q = clean_segments(c)
        segments.extend(segs)
        chunk_q.append(q)
    segments.sort(key=lambda s: s.start)
    judged = [q for q in chunk_q if q["mean_logprob"] is not None]
    summary = {
        "model": get_secret("GROQ_ASR_MODEL", rubric.ASR_MODEL),
        "chunks": chunk_q,
        "languages": sorted({q["language"] for q in chunk_q if q["language"]}),
        "unintelligible_share": round(sum(q["unintelligible"] for q in judged) / len(judged), 3) if judged else None,
        "formats": sorted({q["format"] for q in chunk_q if q["format"]}),
    }
    return segments, summary
