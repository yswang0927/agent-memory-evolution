"""Path resolution, file locking, state management, and token estimation."""
from __future__ import annotations

import contextlib
import json
import logging
import os
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

from ._constants import (
    LOCK_STALE_SECONDS,
    LOCK_TIMEOUT_SECONDS,
    MAX_PROCESSED_IDS,
    STATE_NAME,
)

logger = logging.getLogger("memory-evolution")


# --------------------------------------------------------------------------- #
# path resolution (no global mutable state)
# --------------------------------------------------------------------------- #

def resolve_memory_dir(memory_dir: str | os.PathLike | None = None) -> Path:
    """Resolve the memory directory path.

    When *memory_dir* is ``None``, fall back to the ``MEMORY_EVOLUTION_DIR``
    environment variable, or ``./memory`` relative to the current working
    directory.

    Unlike the previous ``_resolve_memory_dir``, this function is stateless
    and does **not** cache the result in a global variable.
    """
    if memory_dir is not None:
        path = Path(memory_dir)
    else:
        env = os.environ.get("MEMORY_EVOLUTION_DIR")
        path = Path(env) if env else Path.cwd() / "memory"
    return path.expanduser().resolve()


# --------------------------------------------------------------------------- #
# cross-platform file lock
# --------------------------------------------------------------------------- #

@contextlib.contextmanager
def locked(state_path: Path):
    """Cross-platform exclusive lock using atomic lock-file creation.

    No POSIX-only dependency (``fcntl``): works on Windows, Linux and macOS.
    A lock older than LOCK_STALE_SECONDS is treated as abandoned.
    """
    state_path.parent.mkdir(parents=True, exist_ok=True)
    lock_path = state_path.with_name(state_path.name + ".lock")
    deadline = time.monotonic() + LOCK_TIMEOUT_SECONDS
    while True:
        try:
            fd = os.open(lock_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
        except FileExistsError:
            try:
                stale = time.time() - lock_path.stat().st_mtime > LOCK_STALE_SECONDS
            except FileNotFoundError:
                continue
            if stale:
                logger.warning("removing stale lock file: %s", lock_path)
                with contextlib.suppress(OSError):
                    lock_path.unlink()
            if time.monotonic() >= deadline:
                raise TimeoutError(f"timed out waiting for lock: {lock_path}")
            time.sleep(0.05)
            continue
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(str(os.getpid()))
        break
    try:
        yield
    finally:
        with contextlib.suppress(OSError):
            lock_path.unlink()


# --------------------------------------------------------------------------- #
# token estimation
# --------------------------------------------------------------------------- #

def estimate_tokens(text: str) -> int:
    """Conservative token estimate: CJK ~1 token/char, ASCII ~1 token/4 chars.

    Use it with ``max_tokens`` when the downstream model has a small context
    window. It is an estimate, not an exact tokenizer count.
    """
    if not text:
        return 0
    cjk = sum(
        1 for ch in text
        if "\u3400" <= ch <= "\u9fff"       # CJK unified ideographs
        or "\uf900" <= ch <= "\ufaff"       # compatibility ideographs
        or "\u3040" <= ch <= "\u30ff"       # kana
        or "\uac00" <= ch <= "\ud7af"       # hangul
        or "\u3000" <= ch <= "\u303f"       # CJK punctuation
        or "\uff00" <= ch <= "\uffef"       # fullwidth forms
    )
    return cjk + (len(text) - cjk + 3) // 4


# --------------------------------------------------------------------------- #
# state persistence
# --------------------------------------------------------------------------- #

def load_state(memory_dir: Path) -> dict:
    """Load the incremental-processing state from *memory_dir*."""
    path = memory_dir / STATE_NAME
    if path.exists():
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            data.setdefault("processed", [])
            data.setdefault("runs", [])
            return data
        except Exception:
            logger.warning("failed to parse state file %s; starting with empty state", path)
    return {"processed": [], "runs": []}


def atomic_write_text(path: Path, text: str, encoding: str = "utf-8") -> None:
    """Atomically write *text* to *path* using a same-directory temp file and os.replace."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding=encoding) as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_name, path)
    except BaseException:
        with contextlib.suppress(OSError):
            os.unlink(tmp_name)
        raise


def save_state(memory_dir: Path, state: dict) -> None:
    """Write the incremental-processing state to *memory_dir*."""
    _evict_processed(state)
    atomic_write_text(
        memory_dir / STATE_NAME,
        json.dumps(state, ensure_ascii=False, indent=2),
    )


def _evict_processed(state: dict) -> None:
    """Evict oldest processed IDs when the list exceeds MAX_PROCESSED_IDS."""
    processed = state.get("processed", [])
    if len(processed) > MAX_PROCESSED_IDS:
        excess = len(processed) - MAX_PROCESSED_IDS
        state["processed"] = processed[excess:]
        logger.info("evicted %d oldest processed IDs (kept %d)", excess, MAX_PROCESSED_IDS)


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #

def iso_z(timestamp: float) -> str:
    """Format a UNIX timestamp as an ISO-8601 UTC string with 'Z' suffix."""
    return (
        datetime.fromtimestamp(timestamp, timezone.utc)
        .isoformat(timespec="milliseconds")
        .replace("+00:00", "Z")
    )
