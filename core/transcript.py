"""Transcript handling: WebVTT parsing, timestamps, stats and prompt formatting.

Module (c) will add Groq Whisper output, converted into the same Segment list.
"""
from __future__ import annotations

import html
import re
import unicodedata
from collections import Counter
from dataclasses import dataclass, field

from core import rubric


@dataclass
class Segment:
    start: float
    end: float
    text: str
    speaker: str | None = None
    lang: str | None = None          # set by ASR (module c)
    low_confidence: bool = False     # set by ASR (module c)
    extra: dict = field(default_factory=dict)


# --- timestamps ---------------------------------------------------------------
_VTT_TS = re.compile(r"(?:(\d+):)?(\d{1,2}):(\d{2})[.,](\d{1,3})")
_PLAIN_TS = re.compile(r"^\[?\s*(?:(\d+):)?(\d{1,2}):(\d{2})(?:[.,]\d+)?\s*\]?$")


def _vtt_seconds(s: str) -> float | None:
    m = _VTT_TS.search(s)
    if not m:
        return None
    h, mi, se, frac = m.groups()
    return int(h or 0) * 3600 + int(mi) * 60 + int(se) + int(frac.ljust(3, "0")) / 1000


def fmt_ts(seconds: float) -> str:
    s = max(0, int(seconds))
    h, rem = divmod(s, 3600)
    m, s = divmod(rem, 60)
    return f"{h}:{m:02d}:{s:02d}" if h else f"{m:02d}:{s:02d}"


def parse_ts(text: str | None) -> float | None:
    """Parse 'MM:SS', 'H:MM:SS' or '[MM:SS]' into seconds."""
    if not text:
        return None
    m = _PLAIN_TS.match(str(text).strip())
    if not m:
        return None
    h, mi, se = m.groups()
    return int(h or 0) * 3600 + int(mi) * 60 + int(se)


# --- VTT parsing --------------------------------------------------------------
_TAG = re.compile(r"<[^>]+>")
_VOICE = re.compile(r"<v(?:\.[^\s>]+)?\s+([^>]+)>")
_NAME_PREFIX = re.compile(r"^([^:]{1,40}):\s+(.+)$", re.S)


def _split_speaker(body: str) -> tuple[str | None, str]:
    m = _VOICE.search(body)
    if m:
        return m.group(1).strip(), html.unescape(_TAG.sub("", body)).strip()
    body = html.unescape(_TAG.sub("", body)).strip()
    m = _NAME_PREFIX.match(body)
    # Zoom/Meet style "Name: text". Guard against sentences that contain a colon.
    if m and not re.search(r"[.?!,]", m.group(1)) and len(m.group(1).split()) <= 4:
        return m.group(1).strip(), m.group(2).strip()
    return None, body


def parse_vtt(data: bytes | str) -> list[Segment]:
    """Parse a WebVTT file into time-ordered segments. Raises ValueError if empty."""
    text = data.decode("utf-8-sig", errors="replace") if isinstance(data, bytes) else data
    text = text.lstrip("﻿").replace("\r\n", "\n").replace("\r", "\n")
    segments: list[Segment] = []
    for block in re.split(r"\n[ \t]*\n", text):
        if block.lstrip().startswith(("NOTE", "STYLE", "REGION", "WEBVTT")) and "-->" not in block:
            continue
        lines = block.split("\n")
        idx = next((i for i, line in enumerate(lines) if "-->" in line), None)
        if idx is None:
            continue
        left, right = lines[idx].split("-->", 1)
        start, end = _vtt_seconds(left), _vtt_seconds(right)
        if start is None or end is None:
            continue
        body = " ".join(line.strip() for line in lines[idx + 1:] if line.strip())
        speaker, body = _split_speaker(body)
        body = unicodedata.normalize("NFC", re.sub(r"\s+", " ", body)).strip()
        if not body:
            continue
        prev = segments[-1] if segments else None
        if prev and prev.text == body and prev.speaker == speaker and start - prev.end < 2:
            prev.end = max(prev.end, end)  # merge duplicated rolling captions
            continue
        segments.append(Segment(start=start, end=max(end, start), text=body, speaker=speaker))
    if not segments:
        raise ValueError("No cues found. Is this a WebVTT (.vtt) file?")
    segments.sort(key=lambda s: s.start)
    return segments


# --- stats --------------------------------------------------------------------
def malayalam_ratio(text: str) -> float:
    letters = [ch for ch in text if ch.isalpha() or unicodedata.category(ch).startswith("M")]
    if not letters:
        return 0.0
    return sum(1 for ch in letters if "ഀ" <= ch <= "ൿ") / len(letters)


def transcript_stats(segments: list[Segment]) -> dict:
    all_text = " ".join(s.text for s in segments)
    words_by_speaker: Counter = Counter()
    for s in segments:
        if s.speaker:
            words_by_speaker[s.speaker] += len(s.text.split())
    total_words = len(all_text.split())
    speakers = [
        {"speaker": name, "word_share": round(n / total_words, 3)}
        for name, n in words_by_speaker.most_common(8)
    ] if total_words else []
    return {
        "duration_s": round(max(s.end for s in segments), 1),
        "first_speech_s": round(segments[0].start, 1),
        "n_segments": len(segments),
        "words": total_words,
        "malayalam_ratio": round(malayalam_ratio(all_text), 3),
        "speakers": speakers,
        "low_confidence_share": round(sum(s.low_confidence for s in segments) / len(segments), 3),
    }


# --- prompt formatting --------------------------------------------------------
def _line(s: Segment) -> str:
    who = f"{s.speaker}: " if s.speaker else ""
    return f"[{fmt_ts(s.start)}] {who}{s.text}"


def format_transcript(segments: list[Segment]) -> str:
    return "\n".join(_line(s) for s in segments)


def compact_transcript(segments: list[Segment], budget_chars: int,
                       head_s: float = rubric.COMPACT_HEAD_S,
                       tail_s: float = rubric.COMPACT_TAIL_S) -> tuple[str, bool]:
    """Fit the transcript into budget_chars.

    Keeps the first and last minutes in full (intro, conclusion, homework) and
    fills the middle with question turns, then evenly spaced lines.
    Returns (text, was_compacted).
    """
    full = format_transcript(segments)
    if len(full) <= budget_chars:
        return full, False

    end_time = max(s.end for s in segments)
    marker_cost = 45  # length of an "[... a-b omitted ...]" line
    keep: set[int] = set()
    used = 0

    def take(indices, limit, gap_cost=0):
        nonlocal used
        for i in indices:
            if i in keep:
                continue
            cost = len(_line(segments[i])) + 1 + gap_cost
            if used + cost > limit:
                return
            keep.add(i)
            used += cost

    head = [i for i, s in enumerate(segments) if s.start <= head_s]
    tail = [i for i, s in enumerate(segments) if s.start >= end_time - tail_s]
    take(head, budget_chars * 0.35 - marker_cost)                 # opening, from the start
    take(reversed(tail), budget_chars * 0.70 - 2 * marker_cost)  # closing, from the very end backwards
    middle = [i for i in range(len(segments)) if i not in keep]
    questions = [i for i in middle if "?" in segments[i].text]
    others = [i for i in middle if "?" not in segments[i].text]
    step = max(1, len(others) // 200) if others else 1
    take(questions + others[::step], budget_chars, gap_cost=marker_cost)

    out, last = [], None
    for i in sorted(keep):
        if last is not None and i != last + 1:
            out.append(f"[... {fmt_ts(segments[last].end)}-{fmt_ts(segments[i].start)} omitted ...]")
        out.append(_line(segments[i]))
        last = i
    return "\n".join(out), True
