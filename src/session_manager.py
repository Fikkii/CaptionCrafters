"""
session_manager.py — Session-isolated upload storage with auto-expiry.

Each Streamlit session gets its own UUID-keyed folder under data/uploads/.
A background daemon thread scans every 60 seconds and deletes any folder
whose files are older than EXPIRY_SECONDS (10 minutes).
"""

import os
import uuid
import time
import shutil
import threading
from pathlib import Path
from datetime import datetime, timedelta

# ─── Config ───────────────────────────────────────────────────────────────────

UPLOADS_ROOT   = Path("data/uploads")
EXPIRY_SECONDS = 600          # 10 minutes
CLEANUP_INTERVAL = 60         # run cleanup every 60 seconds

# Tracks when each session folder was created: {session_id: timestamp}
_session_timestamps: dict[str, float] = {}
_lock = threading.Lock()

# ─── Session helpers ───────────────────────────────────────────────────────────

def create_session_id() -> str:
    """Generate a fresh UUID for a new Streamlit session."""
    return uuid.uuid4().hex


def get_session_dir(session_id: str) -> Path:
    """Return the upload directory for this session (creates it if needed)."""
    path = UPLOADS_ROOT / session_id
    path.mkdir(parents=True, exist_ok=True)
    return path


def register_session(session_id: str) -> None:
    """Record the creation timestamp for a session (idempotent)."""
    with _lock:
        if session_id not in _session_timestamps:
            _session_timestamps[session_id] = time.time()


def save_uploaded_file(session_id: str, uploaded_file) -> Path:
    """
    Save a Streamlit UploadedFile to the session's private directory.

    Args:
        session_id: Current session's UUID.
        uploaded_file: The object returned by st.file_uploader.

    Returns:
        Path to the saved file.
    """
    session_dir = get_session_dir(session_id)
    dest = session_dir / uploaded_file.name

    with open(dest, "wb") as f:
        f.write(uploaded_file.getbuffer())

    # Refresh session timestamp on each upload so the 10-min clock restarts
    with _lock:
        _session_timestamps[session_id] = time.time()

    return dest


def get_session_files(session_id: str) -> list[Path]:
    """Return all video files currently in the session's upload folder."""
    session_dir = get_session_dir(session_id)
    supported = {".mp4", ".mov", ".avi", ".mkv", ".webm"}
    return sorted([f for f in session_dir.iterdir() if f.suffix.lower() in supported])


def session_expires_at(session_id: str) -> datetime | None:
    """Return the datetime when this session's files will be deleted."""
    with _lock:
        ts = _session_timestamps.get(session_id)
    if ts is None:
        return None
    return datetime.fromtimestamp(ts + EXPIRY_SECONDS)


def seconds_remaining(session_id: str) -> float:
    """Seconds until this session expires. Returns 0 if already expired."""
    with _lock:
        ts = _session_timestamps.get(session_id)
    if ts is None:
        return 0.0
    remaining = (ts + EXPIRY_SECONDS) - time.time()
    return max(0.0, remaining)


def delete_session(session_id: str) -> None:
    """Immediately delete all files for a session."""
    session_dir = UPLOADS_ROOT / session_id
    if session_dir.exists():
        shutil.rmtree(session_dir, ignore_errors=True)
    with _lock:
        _session_timestamps.pop(session_id, None)


# ─── Background cleanup thread ────────────────────────────────────────────────

def _cleanup_loop() -> None:
    """
    Daemon thread: every CLEANUP_INTERVAL seconds, delete all session folders
    whose upload timestamp is older than EXPIRY_SECONDS.
    Also removes orphaned folders on disk that have no in-memory record.
    """
    while True:
        time.sleep(CLEANUP_INTERVAL)
        now = time.time()

        # 1. Delete expired in-memory sessions
        with _lock:
            expired = [
                sid for sid, ts in _session_timestamps.items()
                if now - ts >= EXPIRY_SECONDS
            ]

        for sid in expired:
            delete_session(sid)

        # 2. Remove any orphaned folders on disk (e.g. from a previous server run)
        if UPLOADS_ROOT.exists():
            for folder in UPLOADS_ROOT.iterdir():
                if not folder.is_dir():
                    continue
                with _lock:
                    known = folder.name in _session_timestamps
                # If not tracked in memory, check mtime
                if not known:
                    mtime = folder.stat().st_mtime
                    if now - mtime >= EXPIRY_SECONDS:
                        shutil.rmtree(folder, ignore_errors=True)


_cleanup_thread: threading.Thread | None = None


def start_cleanup_thread() -> None:
    """
    Start the background cleanup daemon (safe to call multiple times —
    only one thread is ever started per process).
    """
    global _cleanup_thread
    if _cleanup_thread is not None and _cleanup_thread.is_alive():
        return

    # Also do an immediate sweep on startup for stale files from previous runs
    _immediate_cleanup()

    _cleanup_thread = threading.Thread(
        target=_cleanup_loop,
        name="caption-crafters-cleanup",
        daemon=True,   # dies when main process exits
    )
    _cleanup_thread.start()


def _immediate_cleanup() -> None:
    """Delete orphaned upload folders left over from a previous server run."""
    if not UPLOADS_ROOT.exists():
        return
    now = time.time()
    for folder in UPLOADS_ROOT.iterdir():
        if folder.is_dir():
            try:
                mtime = folder.stat().st_mtime
                if now - mtime >= EXPIRY_SECONDS:
                    shutil.rmtree(folder, ignore_errors=True)
            except OSError:
                pass
