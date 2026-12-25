"""Read a JSON status file, judge its age, never raise.

Private and light (standard library only): the one copy of the read and age rules
for the status files the pipeline's writers refresh every few seconds.
"""

from __future__ import annotations

import json
import math
import os
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any, TypeVar

T = TypeVar("T")

REASON_MISSING = "missing"
REASON_UNREADABLE = "unreadable"
REASON_INVALID = "invalid"
REASON_STALE = "stale"
# Writer and reader share a host; the slack covers a clock step.
FUTURE_SLACK_S = 5.0


def is_number(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def resolve(path: Path | str, name: str) -> Path:
    """`path / name` when `path` is a directory, else `path`."""
    # os.path.isdir, not Path.is_dir: that raises PermissionError before Python 3.14.
    return Path(path) / name if os.path.isdir(path) else Path(path)


def read(
    path: Path,
    parse: Callable[[Any], T],
    *,
    now: float | None,
    stale_after_s: float,
) -> tuple[str, T | None, float | None]:
    """Return `(reason, status, age_s)`; reason `""` means reporting.

    `parse` gets the decoded JSON and returns an object with a numeric `updated_at`
    (epoch seconds), or raises.
    """
    try:
        text = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        return REASON_MISSING, None, None
    except OSError:
        return REASON_UNREADABLE, None, None
    except ValueError:
        return REASON_INVALID, None, None
    try:
        status = parse(json.loads(text))
        age_s = (time.time() if now is None else now) - status.updated_at  # type: ignore[attr-defined]
    except (ValueError, TypeError, AttributeError, OverflowError, RecursionError):
        return REASON_INVALID, None, None
    if not math.isfinite(age_s) or age_s < -FUTURE_SLACK_S:
        return REASON_INVALID, None, None
    if age_s > stale_after_s:
        return REASON_STALE, status, age_s
    return "", status, age_s
