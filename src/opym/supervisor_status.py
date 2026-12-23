"""`supervisor_status.json`: the GPU worker supervisor's status file.

`opym.local_gpu_worker` writes it every 2 s into the jobs directory. This module
is the one definition of its fields, for the writer and for every reader, plus a
read-only reader that never raises. It is light: standard library and
`opym.lanes` only.
"""

from __future__ import annotations

import dataclasses
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from opym import lanes

__all__ = [
    "REASON_INVALID",
    "REASON_MISSING",
    "REASON_STALE",
    "REASON_UNREADABLE",
    "STALE_S",
    "STATUS_NAME",
    "ServerStatus",
    "SupervisorReading",
    "SupervisorStatus",
    "read_supervisor_status",
    "status_path",
]

STATUS_NAME = "supervisor_status.json"
# Older than this counts as not reporting.
STALE_S = 30.0
REASON_MISSING = "missing"
REASON_UNREADABLE = "unreadable"
REASON_INVALID = "invalid"
REASON_STALE = "stale"


def _is_number(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool)


@dataclass(frozen=True)
class ServerStatus:
    server_id: str = ""
    cuda_device: str = ""
    running: bool = False
    pid: int | None = None
    consecutive_failures: int = 0
    next_launch_at: float = 0.0
    ticket: str | None = None
    lane: str | None = None
    claimed_at: float | None = None
    idle_s: float | None = None
    suspected_hang: bool = False
    last_exit_code: int | None = None
    launch_env_broken: bool = False

    def to_record(self) -> dict:
        return {f.name: getattr(self, f.name) for f in dataclasses.fields(self)}

    @classmethod
    def from_record(cls, rec: dict) -> ServerStatus:
        return cls(
            **{f.name: rec.get(f.name, f.default) for f in dataclasses.fields(cls)}
        )


@dataclass(frozen=True)
class SupervisorStatus:
    updated_at: float
    live_lease_active: bool = False
    warm_lease_active: bool = False
    live_queued: int = 0
    backfill_queued: int = 0
    servers: tuple[ServerStatus, ...] = ()

    def to_record(self) -> dict:
        rec: dict = {}
        for f in dataclasses.fields(self):
            v = getattr(self, f.name)
            rec[f.name] = [s.to_record() for s in v] if f.name == "servers" else v
        return rec

    @classmethod
    def from_record(cls, rec: dict) -> SupervisorStatus:
        if not isinstance(rec, dict):
            raise ValueError("status record is not an object")
        if not _is_number(rec.get("updated_at")):
            raise ValueError("updated_at is not a number")
        servers = rec.get("servers", [])
        if not isinstance(servers, list) or not all(
            isinstance(s, dict) for s in servers
        ):
            raise ValueError("servers is not a list of objects")
        kwargs: dict = {}
        for f in dataclasses.fields(cls):
            if f.name == "servers":
                kwargs[f.name] = tuple(ServerStatus.from_record(s) for s in servers)
            elif f.name == "updated_at":
                kwargs[f.name] = rec["updated_at"]
            else:
                kwargs[f.name] = rec.get(f.name, f.default)
        return cls(**kwargs)


@dataclass(frozen=True)
class SupervisorReading:
    reporting: bool
    reason: str  # "" when reporting, else one of the REASON_* values
    status: SupervisorStatus | None
    age_s: float | None
    path: Path


def status_path(jobs: Path | str | None = None) -> Path:
    """`<jobs>/supervisor_status.json`; `jobs` defaults to `lanes.jobs_dir()`
    (so `PETAKIT_JOBS_DIR` is honoured)."""
    return (Path(jobs) if jobs is not None else lanes.jobs_dir()) / STATUS_NAME


def read_supervisor_status(
    path: Path | str | None = None,
    *,
    now: float | None = None,
    stale_after_s: float = STALE_S,
) -> SupervisorReading:
    """Read the supervisor's status file. Never raises, never writes.

    `path` is the file or a jobs directory holding it (default `status_path()`).
    """
    p = Path(path) if path is not None else status_path()
    if p.is_dir():
        p = p / STATUS_NAME

    def bad(reason: str) -> SupervisorReading:
        return SupervisorReading(False, reason, None, None, p)

    try:
        text = p.read_text(encoding="utf-8")
    except FileNotFoundError:
        return bad(REASON_MISSING)
    except UnicodeDecodeError:
        return bad(REASON_INVALID)
    except OSError:
        return bad(REASON_UNREADABLE)
    try:
        status = SupervisorStatus.from_record(json.loads(text))
    except (ValueError, TypeError, AttributeError):
        return bad(REASON_INVALID)
    age_s = (time.time() if now is None else now) - status.updated_at
    if age_s > stale_after_s:
        return SupervisorReading(False, REASON_STALE, status, age_s, p)
    return SupervisorReading(True, "", status, age_s, p)
