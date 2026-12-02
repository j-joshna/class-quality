"""Ingest: write an upload or a downloaded link to a private temp folder, hashing as we go.

The video lives only in the temp folder and is deleted by `cleanup()` after processing.
"""
from __future__ import annotations

import hashlib
import ipaddress
import re
import shutil
import socket
import tempfile
from pathlib import Path
from urllib.parse import urlparse

from core import rubric

CHUNK = 8 * 1024 * 1024
VIDEO_EXTS = {".mp4", ".mkv", ".mov", ".webm", ".m4v", ".avi"}


class IngestError(Exception):
    pass


def new_workdir() -> Path:
    return Path(tempfile.mkdtemp(prefix="clsjob_"))


def cleanup(workdir: Path | None) -> None:
    if workdir:
        shutil.rmtree(workdir, ignore_errors=True)


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(CHUNK), b""):
            h.update(block)
    return h.hexdigest()


def save_upload(uploaded, workdir: Path) -> tuple[Path, str, int]:
    """Stream a Streamlit UploadedFile to disk in 8 MB blocks while hashing it."""
    suffix = Path(uploaded.name).suffix.lower() or ".mp4"
    dest = workdir / f"input{suffix}"
    h = hashlib.sha256()
    size = 0
    uploaded.seek(0)
    with open(dest, "wb") as out:
        while True:
            block = uploaded.read(CHUNK)
            if not block:
                break
            h.update(block)
            out.write(block)
            size += len(block)
    if size == 0:
        raise IngestError("The uploaded file is empty.")
    return dest, h.hexdigest(), size


_DRIVE = re.compile(r"(drive|docs)\.google\.com")


def _check_public_host(url: str) -> None:
    """Refuse links that point at this server or a private network."""
    host = urlparse(url).hostname
    if not host:
        raise IngestError("Invalid link.")
    try:
        infos = socket.getaddrinfo(host, None)
    except socket.gaierror as e:
        raise IngestError(f"Cannot resolve {host}.") from e
    for info in infos:
        ip = ipaddress.ip_address(info[4][0])
        if ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_reserved:
            raise IngestError("Links to private or local addresses are not allowed.")


def download_link(url: str, workdir: Path) -> tuple[Path, str, int]:
    """Download a Google Drive share link or a direct https link; hash while writing."""
    url = url.strip()
    if urlparse(url).scheme not in ("http", "https"):
        raise IngestError("Only http(s) links are supported.")
    _check_public_host(url)
    dest = workdir / "input.mp4"
    if _DRIVE.search(url):
        import gdown
        not_shared = ("Google Drive download failed. Share the file as 'Anyone with the link' "
                      "(Viewer) and paste the share link again.")
        try:
            out = gdown.download(url, str(dest), quiet=True, fuzzy=True)
        except Exception as e:
            raise IngestError(not_shared) from e
        if not out or not dest.exists() or dest.stat().st_size == 0:
            raise IngestError(not_shared)
        with open(dest, "rb") as f:
            head = f.read(512).lstrip().lower()
        if head.startswith((b"<!doctype html", b"<html")):
            raise IngestError(not_shared)
        size = dest.stat().st_size
        if size > rubric.MAX_DOWNLOAD_BYTES:
            raise IngestError("File is larger than the 600 MB limit.")
        return dest, sha256_file(dest), size

    import requests
    h = hashlib.sha256()
    size = 0
    with requests.get(url, stream=True, timeout=(10, 60), allow_redirects=True) as r:
        if r.status_code != 200:
            raise IngestError(f"Download failed (HTTP {r.status_code}).")
        ctype = r.headers.get("content-type", "")
        if "text/html" in ctype:
            raise IngestError("The link returned a web page, not a video file. Use a direct or Google Drive link.")
        with open(dest, "wb") as out:
            for block in r.iter_content(CHUNK):
                size += len(block)
                if size > rubric.MAX_DOWNLOAD_BYTES:
                    raise IngestError("File is larger than the 600 MB limit.")
                h.update(block)
                out.write(block)
    if size == 0:
        raise IngestError("Downloaded file is empty.")
    return dest, h.hexdigest(), size
