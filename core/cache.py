"""Server-side result cache: AI results and derived metrics only, never media.

Key = sha256(video) + sha256(vtt or '-') + PIPELINE_VERSION. Entries expire after 24 h.
"""
from __future__ import annotations

import hashlib
import json
import os
import tempfile
import time
from pathlib import Path

from core import rubric

CACHE_DIR = Path(os.environ.get("CLS_CACHE_DIR") or Path(tempfile.gettempdir()) / "cls_cache")

# Keys allowed in a cached result. Anything else (e.g. transcript text) is dropped.
ALLOWED_KEYS = {"judge", "score", "setup", "asr", "media", "elapsed_s", "pipeline_version",
                "input", "timings", "warnings"}


def make_key(video_sha: str | None, vtt_sha: str | None) -> str:
    return f"{video_sha or '-'}|{vtt_sha or '-'}|{rubric.PIPELINE_VERSION}|{rubric.config_hash()}"


def _path(key: str) -> Path:
    return CACHE_DIR / (hashlib.sha256(key.encode()).hexdigest() + ".json")


def get(key: str) -> dict | None:
    p = _path(key)
    if not p.exists():
        return None
    try:
        entry = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if time.time() - entry.get("saved_at", 0) > rubric.CACHE_TTL_S:
        p.unlink(missing_ok=True)
        return None
    return entry.get("result")


def put(key: str, result: dict) -> None:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    safe = {k: v for k, v in result.items() if k in ALLOWED_KEYS}
    tmp = _path(key).with_suffix(".tmp")
    tmp.write_text(json.dumps({"saved_at": time.time(), "result": safe}, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, _path(key))


def clear() -> int:
    n = 0
    if CACHE_DIR.exists():
        for p in CACHE_DIR.glob("*.json"):
            p.unlink(missing_ok=True)
            n += 1
    return n


def purge_expired() -> None:
    if not CACHE_DIR.exists():
        return
    now = time.time()
    for p in CACHE_DIR.glob("*.json"):
        try:
            if now - json.loads(p.read_text(encoding="utf-8")).get("saved_at", 0) > rubric.CACHE_TTL_S:
                p.unlink(missing_ok=True)
        except (OSError, json.JSONDecodeError):
            p.unlink(missing_ok=True)
