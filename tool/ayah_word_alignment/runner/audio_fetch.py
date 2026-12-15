"""EveryAyah MP3 URL, validation, download, and library path helpers.

Kept free of torch so the GUI download thread can reuse it.
"""

from __future__ import annotations

import logging
import os
import threading
import time
from pathlib import Path

import requests
from requests.adapters import HTTPAdapter

from text.surah_folders import surah_folder_name

log = logging.getLogger("audio_fetch")

BYTES_PER_AYAH_ESTIMATE = 350_000
AUDIO_DOWNLOAD_WORKERS = 64

_session: requests.Session | None = None
_session_lock = threading.Lock()
_dest_locks: dict[str, threading.Lock] = {}
_dest_locks_guard = threading.Lock()


class RateLimited(RuntimeError):
    """EveryAyah asked us to slow down (429/503)."""


class PermanentDownloadError(RuntimeError):
    """Remote object is gone (404/410) — do not retry."""


_PERMANENT_HTTP = frozenset({404, 410})


def everyayah_url(folder: str, surah: int, ayah: int) -> str:
    return f"https://everyayah.com/data/{folder}/{surah:03d}{ayah:03d}.mp3"


def ayah_stem(surah: int, ayah: int) -> str:
    """EveryAyah-style stem: SSSAAA (e.g. '002255')."""
    return f"{surah:03d}{ayah:03d}"


def looks_like_mp3(path: Path) -> bool:
    try:
        size = path.stat().st_size
        head = path.read_bytes()[:16]
    except OSError:
        return False
    if size < 1000 or len(head) < 3:
        return False
    if head.startswith(b"ID3"):
        return True
    if head[:1] == b"\xff" and (head[1] & 0xE0) == 0xE0:
        return True
    return False


def _norm(path: Path) -> Path:
    text = str(path.resolve())
    if text.startswith("\\\\?\\"):
        text = text[4:]
    return Path(text)


def _under_root(dest: Path, audio_root: Path) -> Path:
    resolved = _norm(dest)
    resolved.relative_to(_norm(audio_root))
    return resolved


def library_mp3_path(audio_root: Path, folder: str, surah: int, ayah: int) -> Path:
    dest = audio_root / folder / surah_folder_name(surah) / f"{ayah_stem(surah, ayah)}.mp3"
    return _under_root(dest, audio_root)


def library_flat_mp3_path(audio_root: Path, folder: str, surah: int, ayah: int) -> Path:
    dest = audio_root / folder / f"{ayah_stem(surah, ayah)}.mp3"
    return _under_root(dest, audio_root)


def existing_library_mp3(
    audio_root: Path,
    folder: str,
    surah: int,
    ayah: int,
) -> Path | None:
    try:
        candidates = (
            library_mp3_path(audio_root, folder, surah, ayah),
            library_flat_mp3_path(audio_root, folder, surah, ayah),
        )
    except ValueError:
        return None
    for candidate in candidates:
        if candidate.is_file() and looks_like_mp3(candidate):
            return candidate
    return None


def resolve_mp3_dest(
    tmp_dir: Path,
    audio_root: Path | None,
    folder: str,
    surah: int,
    ayah: int,
) -> Path:
    if audio_root is not None:
        found = existing_library_mp3(audio_root, folder, surah, ayah)
        if found is not None:
            return found
        return library_mp3_path(audio_root, folder, surah, ayah)
    return tmp_dir / f"{ayah_stem(surah, ayah)}.mp3"


def is_under_library(path: Path, audio_root: Path | None) -> bool:
    if audio_root is None:
        return False
    try:
        _norm(path).relative_to(_norm(audio_root))
        return True
    except (OSError, ValueError):
        return False


def part_path(dest: Path) -> Path:
    return dest.with_name(dest.name + ".part")


def dest_lock(path: Path) -> threading.Lock:
    try:
        key = str(_norm(path))
    except OSError:
        key = str(path)
    with _dest_locks_guard:
        lock = _dest_locks.get(key)
        if lock is None:
            lock = threading.Lock()
            _dest_locks[key] = lock
        return lock


def shared_session() -> requests.Session:
    global _session
    with _session_lock:
        if _session is None:
            session = requests.Session()
            adapter = HTTPAdapter(
                pool_connections=AUDIO_DOWNLOAD_WORKERS,
                pool_maxsize=AUDIO_DOWNLOAD_WORKERS,
                max_retries=0,
            )
            session.mount("https://", adapter)
            session.mount("http://", adapter)
            _session = session
        return _session


def wait_library_ready(dest: Path, *, timeout: float = 30.0) -> bool:
    """Wait if a sibling .part is in flight, then accept a complete MP3."""
    part = part_path(dest)
    deadline = time.time() + max(0.2, timeout)
    lock = dest_lock(dest)
    while time.time() < deadline:
        if dest.is_file() and looks_like_mp3(dest):
            return True
        if not part.exists():
            return dest.is_file() and looks_like_mp3(dest)
        acquired = lock.acquire(timeout=0.4)
        if acquired:
            try:
                return dest.is_file() and looks_like_mp3(dest)
            finally:
                lock.release()
        time.sleep(0.05)
    return dest.is_file() and looks_like_mp3(dest)


def download(url: str, dest: Path, *, attempts: int = 3, session: requests.Session | None = None) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = part_path(dest)
    sess = session or shared_session()
    lock = dest_lock(dest)
    with lock:
        if dest.is_file() and looks_like_mp3(dest):
            return
        last: Exception | None = None
        delay = 0.8
        for attempt in range(1, attempts + 1):
            try:
                with sess.get(url, stream=True, timeout=60) as response:
                    if response.status_code in {429, 503}:
                        raise RateLimited(f"HTTP {response.status_code}")
                    if response.status_code in _PERMANENT_HTTP:
                        raise PermanentDownloadError(
                            f"HTTP {response.status_code} for {url}"
                        )
                    response.raise_for_status()
                    ctype = (response.headers.get("Content-Type") or "").lower()
                    if "html" in ctype or "json" in ctype:
                        raise RuntimeError(f"not audio: {ctype or 'unknown type'}")
                    with part.open("wb") as handle:
                        for chunk in response.iter_content(chunk_size=1 << 16):
                            if chunk:
                                handle.write(chunk)
                if not looks_like_mp3(part):
                    part.unlink(missing_ok=True)
                    raise RuntimeError("downloaded file is not a valid MP3")
                os.replace(part, dest)
                return
            except RateLimited:
                part.unlink(missing_ok=True)
                raise
            except PermanentDownloadError:
                part.unlink(missing_ok=True)
                raise
            except Exception as exc:  # noqa: BLE001
                last = exc
                log.warning("download attempt %s/%s failed: %s", attempt, attempts, exc)
                part.unlink(missing_ok=True)
                if attempt < attempts:
                    time.sleep(delay)
                    delay *= 2
        raise RuntimeError(f"download failed: {last}")
