"""The once roll's `status.json`: a typed, read-only reader that never raises.

Written by bioimaging `backfill/once_roll.py` (`write_status`), every 30 s, atomically
(temp file, then rename). The format is the writer's; this module only reads it. The
per-dataset map `datasets` is nearly all of the file (about 166 kB for 991 datasets on
2026-12-25); it is parsed with the file and still not kept: only the skipped datasets,
counted per label and reason, are.
Light: standard library and `opym._status_file` only.
"""

from __future__ import annotations

import calendar
import math
import time
import types
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from opym._status_file import (
    REASON_INVALID,
    REASON_MISSING,
    REASON_STALE,
    REASON_UNREADABLE,
    is_number,
    read,
    resolve,
)

__all__ = [
    "ARGUS_STATUS_PATH",
    "REASON_INVALID",
    "REASON_MISSING",
    "REASON_STALE",
    "REASON_UNREADABLE",
    "STALE_S",
    "STATUS_NAME",
    "TIFF_NOT_KEYED",
    "TIFF_UNLABELLED",
    "OnceRollReading",
    "OnceRollStatus",
    "OnceRollWorker",
    "read_once_roll_status",
]

STATUS_NAME = "status.json"
ARGUS_STATUS_PATH = (
    "/mmfs2/scratch/SDSMT.LOCAL/bscott/opym_backfill/once_roll/status.json"
)
# Ten write periods: a registry scan in the writer's loop can delay a write.
STALE_S = 300.0

# The texts of the same-named constants in bioimaging `backfill/once_roll.py`; they
# must equal them.
TIFF_UNLABELLED = "OME-TIFF raw, unlabelled (needs the user's word)"
TIFF_NOT_KEYED = "OME-TIFF raw, held (key not in OPYM_ONCE_TIFF_KEYS)"

_TIME_FORMAT = "%Y-%m-%dT%H:%M:%SZ"


def _epoch(v: Any) -> float | None:
    """Epoch seconds from the writer's UTC text, else None."""
    if not isinstance(v, str):
        return None
    try:
        return float(calendar.timegm(time.strptime(v, _TIME_FORMAT)))
    except (ValueError, OverflowError):
        return None


def _int(v: Any) -> int | None:
    return v if isinstance(v, int) and not isinstance(v, bool) else None


def _float(v: Any) -> float | None:
    return float(v) if is_number(v) and math.isfinite(v) else None


def _str(v: Any) -> str | None:
    return v if isinstance(v, str) else None


def _skipped_reasons(datasets: Any) -> Mapping[str, Mapping[str, int]] | None:
    """label -> reason -> count over the `skipped` items; None if the map is malformed."""
    if not isinstance(datasets, dict):
        return None
    out: dict[str, Mapping[str, int]] = {}
    for lab, states in datasets.items():
        if not isinstance(states, dict):
            return None
        items = states.get("skipped", [])
        if not isinstance(items, list):
            return None
        tally: dict[str, int] = {}
        for item in items:
            if not isinstance(item, dict):
                return None
            why = item.get("why")
            if why is None:
                continue
            if not isinstance(why, str):
                return None
            tally[why] = tally.get(why, 0) + 1
        out[str(lab)] = types.MappingProxyType(tally)
    return types.MappingProxyType(out)


@dataclass(frozen=True)
class OnceRollWorker:
    worker: str = ""
    gpu: str | None = None
    pid: int | None = None
    state: str | None = None  # free text, e.g. "idle (queue empty)"
    key: str | None = None
    t: int | None = None
    since: float | None = None  # epoch s, parsed from the file's text
    age_s: float | None = None  # since its last heartbeat, when the file was written
    progress: str | None = None  # "12/40 t", only while on a dataset

    @classmethod
    def from_record(cls, rec: dict) -> OnceRollWorker:
        return cls(
            worker=_str(rec.get("worker")) or "",
            gpu=_str(rec.get("gpu")),
            pid=_int(rec.get("pid")),
            state=_str(rec.get("state")),
            key=_str(rec.get("key")),
            t=_int(rec.get("t")),
            since=_epoch(rec.get("since")),
            age_s=_float(rec.get("age_s")),
            progress=_str(rec.get("progress")),
        )


@dataclass(frozen=True)
class OnceRollStatus:
    updated_at: float  # epoch s
    # label -> state -> datasets, as in the file
    counts: Mapping[str, Mapping[str, int]]
    volumes_done: int | None = None
    volumes_left: int | None = None
    volumes_per_min_30min: float | None = None
    bytes_written: int | None = None
    bytes_freed: int | None = None
    bytes_projected_left: int | None = None
    workers: tuple[OnceRollWorker, ...] = ()
    # label -> reason -> skipped datasets; None when the file has no usable map;
    # items without a reason are not counted
    skipped_reasons: Mapping[str, Mapping[str, int]] | None = None

    def _reason_total(self, reason: str) -> int | None:
        if self.skipped_reasons is None:
            return None
        return sum(r.get(reason, 0) for r in self.skipped_reasons.values())

    @property
    def tiff_unlabelled(self) -> int | None:
        """OME-TIFF raw with no triage label: waits on the user's word."""
        return self._reason_total(TIFF_UNLABELLED)

    @property
    def tiff_not_keyed(self) -> int | None:
        """Labelled, held because the key is not in `OPYM_ONCE_TIFF_KEYS`."""
        return self._reason_total(TIFF_NOT_KEYED)

    @property
    def counts_by_state(self) -> dict[str, int]:
        """Totals over all labels, in the file's state order."""
        out: dict[str, int] = {}
        for states in self.counts.values():
            for state, n in states.items():
                out[state] = out.get(state, 0) + n
        return out

    @classmethod
    def from_record(cls, rec: dict) -> OnceRollStatus:
        if not isinstance(rec, dict):
            raise ValueError("status record is not an object")
        updated_at = _epoch(rec.get("updated_at"))
        if updated_at is None:
            raise ValueError("updated_at is not a UTC time text")
        raw = rec.get("counts")
        if not isinstance(raw, dict) or not all(
            isinstance(states, dict)
            and all(_int(n) is not None for n in states.values())
            for states in raw.values()
        ):
            raise ValueError("counts is not an object of objects of ints")
        counts = types.MappingProxyType(
            {
                str(lab): types.MappingProxyType(dict(states))
                for lab, states in raw.items()
            }
        )
        workers = rec.get("workers", [])
        if not isinstance(workers, list) or not all(
            isinstance(w, dict) for w in workers
        ):
            raise ValueError("workers is not a list of objects")
        return cls(
            updated_at=updated_at,
            counts=counts,
            volumes_done=_int(rec.get("volumes_done")),
            volumes_left=_int(rec.get("volumes_left")),
            volumes_per_min_30min=_float(rec.get("volumes_per_min_30min")),
            bytes_written=_int(rec.get("bytes_written")),
            bytes_freed=_int(rec.get("bytes_freed")),
            bytes_projected_left=_int(rec.get("bytes_projected_left")),
            workers=tuple(OnceRollWorker.from_record(w) for w in workers),
            skipped_reasons=_skipped_reasons(rec.get("datasets")),
        )


@dataclass(frozen=True)
class OnceRollReading:
    reporting: bool
    reason: str  # "" when reporting, else one of the REASON_* values
    status: OnceRollStatus | None
    age_s: float | None
    path: Path


def read_once_roll_status(
    path: Path | str | None = None,
    *,
    now: float | None = None,
    stale_after_s: float = STALE_S,
) -> OnceRollReading:
    """Read the once roll's status file. Never raises, never writes.

    `path` is the file or the directory holding it (default `ARGUS_STATUS_PATH`).
    A file dated in the future is `invalid`.
    """
    p = resolve(path if path is not None else ARGUS_STATUS_PATH, STATUS_NAME)
    reason, status, age_s = read(
        p, OnceRollStatus.from_record, now=now, stale_after_s=stale_after_s
    )
    return OnceRollReading(reason == "", reason, status, age_s, p)
