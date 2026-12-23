"""Durable per-store state record for the in-place raw recompress tool.

One JSON file per store, kept in a journal directory outside the data. Stdlib
and ``opym.recompress.fsops`` only.
"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

from opym.recompress import fsops

STATES = ("copying", "verified", "swapping", "swapped", "removing", "done", "failed")
FORMAT = 1


class JournalError(Exception):
    """A journal record is unreadable, of another format, or for another store."""


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="microseconds")


class Journal:
    def __init__(self, directory: Path, *, create: bool = True) -> None:
        self.directory = Path(directory)
        if create:
            self.directory.mkdir(parents=True, exist_ok=True)

    def path_for(self, store: Path) -> Path:
        store = Path(store)
        digest = hashlib.sha256(str(store).encode()).hexdigest()[:16]
        return self.directory / f"{digest}-{store.name}.json"

    def _load(self, path: Path) -> dict:
        try:
            record = json.loads(path.read_text())
        except (OSError, ValueError) as exc:
            raise JournalError(f"unreadable journal record {path}: {exc}") from exc
        if not isinstance(record, dict):
            raise JournalError(f"journal record {path} is not an object")
        if record.get("format") != FORMAT:
            raise JournalError(
                f"journal record {path} has format {record.get('format')!r}, expected {FORMAT}"
            )
        return record

    def read(self, store: Path) -> dict | None:
        path = self.path_for(store)
        if not path.exists():
            return None
        record = self._load(path)
        if record.get("store") != str(store):
            raise JournalError(
                f"journal record {path} is for {record.get('store')!r}, not {str(store)!r}"
            )
        return record

    def write(self, store: Path, state: str, note: str = "", **fields) -> dict:
        if state not in STATES:
            raise ValueError(f"unknown journal state {state!r}")
        if not self.directory.is_dir():
            raise JournalError(f"journal directory {self.directory} does not exist")
        now = _now()
        record = self.read(store)
        if record is None:
            record = {"format": FORMAT, "created_at": now, "events": []}
        record.update(fields)
        record["format"] = FORMAT
        record["store"] = str(store)
        record["state"] = state
        record["updated_at"] = now
        record["events"] = [
            *record.get("events", []),
            {"at": now, "state": state, "note": note},
        ]
        path = self.path_for(store)
        fsops.write_durable(path, json.dumps(record, indent=2).encode())
        fsops.fsync_dir(self.directory)
        return record

    def records(self) -> list[dict]:
        if not self.directory.is_dir():
            return []
        return [self._load(p) for p in sorted(self.directory.glob("*.json"))]
