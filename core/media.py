"""ffmpeg/ffprobe helpers. The full video is never decoded:
audio is extracted with -vn, and frames are single keyframes read by seeking.
Frames go through a pipe into memory and are never written to disk.
"""
from __future__ import annotations

import json
import re
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from core import rubric


class MediaError(Exception):
    pass


def _run(cmd: list[str], timeout: int = 300) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, capture_output=True, timeout=timeout)


def probe(path: Path) -> dict:
    r = _run(["ffprobe", "-v", "error", "-show_entries",
              "format=duration:stream=codec_type,width,height,avg_frame_rate",
              "-of", "json", str(path)], timeout=60)
    if r.returncode != 0:
        raise MediaError("Could not read this file: it may be corrupt, incomplete, or not a video. Try re-exporting it as .mp4.")
    info = json.loads(r.stdout or b"{}")
    streams = info.get("streams", [])
    video = next((s for s in streams if s.get("codec_type") == "video"), None)
    audio = next((s for s in streams if s.get("codec_type") == "audio"), None)
    try:
        duration = float(info.get("format", {}).get("duration", 0) or 0)
    except ValueError:
        duration = 0.0
    if duration <= 0:
        raise MediaError("Could not read the recording's duration: the file may be corrupt or incomplete.")
    return {"duration_s": round(duration, 1), "has_video": video is not None, "has_audio": audio is not None,
            "width": (video or {}).get("width"), "height": (video or {}).get("height")}


# --- audio --------------------------------------------------------------------
def _codec(fmt: str) -> list[str]:
    if fmt == "ogg":  # Opus in .ogg: smallest files, but ~4x slower to encode than mp3
        return ["-c:a", "libopus", "-b:a", "16k", "-application", "voip"]
    return ["-c:a", "libmp3lame", "-b:a", rubric.ASR_MP3_BITRATE]


def extract_audio_chunks(path: Path, out_dir: Path, duration: float, fmt: str = rubric.ASR_FORMAT,
                         chunk_s: int = rubric.ASR_CHUNK_S, workers: int = 3) -> list[tuple[Path, float]]:
    """16 kHz mono chunks of chunk_s seconds, encoded in parallel (one ffmpeg per chunk,
    seeking with -ss so no chunk decodes more than its own audio). Returns [(path, offset_s)]."""
    out_dir.mkdir(parents=True, exist_ok=True)
    offsets = [i * chunk_s for i in range(max(1, int(-(-duration // chunk_s))))]

    def one(i_off):
        i, off = i_off
        out = out_dir / f"chunk_{i:03d}.{fmt}"
        r = _run(["ffmpeg", "-nostdin", "-v", "error", "-y", "-ss", str(off), "-t", str(chunk_s),
                  "-i", str(path), "-vn", "-map", "0:a:0", "-ac", "1", "-ar", "16000", *_codec(fmt), str(out)],
                 timeout=300)
        if r.returncode != 0 or not out.exists() or out.stat().st_size < 1000:
            return None
        return out, float(off)

    with ThreadPoolExecutor(max_workers=workers) as ex:
        chunks = [c for c in ex.map(one, enumerate(offsets)) if c is not None]
    if not chunks:
        if fmt == "ogg":
            return extract_audio_chunks(path, out_dir, duration, "mp3", chunk_s, workers)
        raise MediaError("Audio extraction failed.")
    return chunks


def reencode_mp3(chunk: Path) -> Path:
    out = chunk.with_name(chunk.stem + "_fallback.mp3")
    r = _run(["ffmpeg", "-nostdin", "-v", "error", "-y", "-i", str(chunk), "-ac", "1", "-ar", "16000",
              "-c:a", "libmp3lame", "-b:a", rubric.ASR_MP3_BITRATE, str(out)], timeout=120)
    if r.returncode != 0:
        raise MediaError("mp3 re-encode failed.")
    return out


# --- keyframes ----------------------------------------------------------------
_PTS = re.compile(r"pts_time:\s*([\d.]+)")


def _grab_keyframe(path: Path, t: float) -> tuple[float | None, np.ndarray | None]:
    """Seek to t and decode the nearest keyframe at native resolution, into memory only.
    Returns (actual keyframe time, BGR image)."""
    import cv2
    cmd = ["ffmpeg", "-nostdin", "-v", "info", "-hide_banner",
           "-skip_frame", "nokey", "-noaccurate_seek", "-ss", f"{t:.2f}", "-copyts",
           "-i", str(path), "-an", "-frames:v", "1", "-vf", "showinfo",
           "-pix_fmt", "bgr24", "-c:v", "bmp", "-f", "image2pipe", "pipe:1"]
    try:
        r = _run(cmd, timeout=30)
    except subprocess.TimeoutExpired:
        return None, None
    if r.returncode != 0 or not r.stdout:
        return None, None
    img = cv2.imdecode(np.frombuffer(r.stdout, np.uint8), cv2.IMREAD_COLOR)
    m = _PTS.search(r.stderr.decode(errors="replace"))
    return (float(m.group(1)) if m else None), img


def keyframe_times(duration: float, n: int = rubric.N_KEYFRAMES) -> list[float]:
    start, end = duration * 0.02, duration * 0.98
    if n <= 1 or end <= start:
        return [duration / 2]
    return [start + i * (end - start) / (n - 1) for i in range(n)]


def map_keyframes(path: Path, duration: float, fn, n: int = rubric.N_KEYFRAMES, workers: int = 4) -> list:
    """Decode n keyframes in parallel and apply fn(requested_t, actual_t, img) to each.
    Images are dropped as soon as fn returns, so at most `workers` frames are in memory."""
    def job(t):
        actual, img = _grab_keyframe(path, t)
        if img is None:
            return None
        return fn(t, actual, img)

    with ThreadPoolExecutor(max_workers=workers) as ex:
        return [r for r in ex.map(job, keyframe_times(duration, n)) if r is not None]
