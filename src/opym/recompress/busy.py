"""Read-only per-store busy test and the store lock helpers for the raw recompress.

A store is busy when a backfill lock names another owner, when it was written inside
the settle window, or when the registry shows a stage of its dataset in flight. The
lock has the form the backfill receiver uses: a file whose text is the owner and
whose mtime is the heartbeat.
"""

from __future__ import annotations

import os
import socket
import time
from pathlib import Path

from opym import discovery, registry
from opym.stream import bfill

OWNER_PREFIX = "opym-recompress-raw"


def lock_owner() -> str:
    return f"{OWNER_PREFIX} {socket.gethostname()} pid {os.getpid()}"


def settle_seconds() -> float:
    raw = os.environ.get("OPYM_BACKFILL_SETTLE_SECONDS")
    if raw is None or not raw.strip():
        return bfill.DEFAULT_SETTLE_S
    return float(raw)


def _lock_reason(store: Path, now: float, own_lock: str | None) -> str | None:
    lock = store / bfill.LOCK_NAME
    try:
        text = lock.read_text()
        age = now - lock.stat().st_mtime
    except FileNotFoundError:
        return None
    if own_lock is not None and text == own_lock:
        return None
    owner = text.strip()
    if owner.startswith(OWNER_PREFIX) and age >= bfill.LOCK_STALE_S:
        return None
    if age < bfill.LOCK_STALE_S:
        return f"under a backfill lock ({owner})"
    return f"stale backfill lock ({owner})"


def _registry_reason(store: Path, registry_path: Path | None) -> str | None:
    key = str(store.parent / discovery.parse_zarr_group_prefix(store))
    with registry.RegistryReader(registry_path) as reader:
        keys = [
            r["dataset_key"]
            for r in reader.datasets()
            if r.get("master_file") == str(store) or r.get("dataset_key") == key
        ]
        if not keys:
            return None
        for row in reader.stage_rows(keys):
            if row.get("status") in ("running", "pending"):
                return f"registry stage in flight ({row['stage']} {row['status']})"
    return None


def store_busy(
    store: Path,
    *,
    now: float | None = None,
    settle_s: float | None = None,
    registry_path: Path | None = None,
    own_lock: str | None = None,
) -> str | None:
    """Why `store` must not be touched now, or None. Writes nothing."""
    store = Path(store)
    now = time.time() if now is None else now
    reason = _lock_reason(store, now, own_lock)
    if reason:
        return reason
    settle = settle_seconds() if settle_s is None else settle_s
    if settle > 0:
        age = now - bfill.newest_mtime(store, "p0")
        if age < settle:
            return f"inside the settle window (written {age:.0f} s ago)"
    return _registry_reason(store, registry_path)


def take_lock(store: Path, owner: str) -> None:
    (Path(store) / bfill.LOCK_NAME).write_text(owner)


def refresh_lock(store: Path, owner: str) -> bool:
    lock = Path(store) / bfill.LOCK_NAME
    try:
        if lock.read_text() != owner:
            return False
        os.utime(lock)
    except FileNotFoundError:
        return False
    return True


def release_lock(store: Path, owner: str) -> None:
    lock = Path(store) / bfill.LOCK_NAME
    try:
        if lock.read_text() == owner:
            lock.unlink()
    except FileNotFoundError:
        pass
