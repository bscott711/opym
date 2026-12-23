"""Global pause: the signals that say the pipeline is busy, and the gate that
waits on them. Read-only; nothing is written in the jobs directory."""

from __future__ import annotations

import threading
import time
from collections.abc import Callable
from pathlib import Path

from opym import lanes
from opym.stream import backfill_runs, outcome


def pause_reason(
    *,
    now: float | None = None,
    jobs: Path | None = None,
    runs_directory: Path | None = None,
) -> str | None:
    """Why the tool must wait now, or None when the pipeline is free."""
    now = time.time() if now is None else now
    if lanes.live_lease_active(jobs, now=now):
        return "live acquisition (live lease)"
    if lanes.warm_lease_active(jobs, now=now):
        return "acquisition being set up (warm lease)"
    n = lanes.backfill_inflight(jobs)
    if n > 0:
        return f"backfill tickets in flight ({n})"
    n = sum(1 for _ in lanes.live_queue_dir(jobs).glob("*.json"))
    if n > 0:
        return f"live tickets in flight ({n})"
    health = outcome.read_health(outcome.health_path(jobs))
    if health:
        try:
            fresh = now - float(health.get("updated_at") or 0) <= outcome.HEALTH_STALE_S
        except (TypeError, ValueError):
            fresh = False
        sessions = health.get("sessions")
        if fresh and sessions:
            return f"stream session open ({len(sessions)})"
    for doc in backfill_runs.recent_runs(limit=5, directory=runs_directory):
        if doc.get("state") in ("planning", "running") and not backfill_runs.is_stale(
            doc, now
        ):
            return f"backfill run in progress ({doc.get('run_id')})"
    return None


def make_gate(
    *,
    stop: threading.Event,
    poll_s: float = 5.0,
    on_wait: Callable[[str], None] | None = None,
    sleep: Callable[[float], None] | None = None,
    reason: Callable[[], str | None] = pause_reason,
    on_poll: Callable[[], None] | None = None,
) -> Callable[[], bool]:
    """A gate that returns True when free and False when `stop` is set."""

    def gate() -> bool:
        waiting = False
        while True:
            if stop.is_set():
                return False
            why = reason()
            if why is None:
                return True
            if not waiting:
                waiting = True
                if on_wait is not None:
                    on_wait(why)
            if on_poll is not None:
                on_poll()
            (sleep if sleep is not None else time.sleep)(poll_s)

    return gate


def throttled(
    gate: Callable[[], bool],
    *,
    every_s: float = 2.0,
    clock: Callable[[], float] = time.monotonic,
) -> Callable[[], bool]:
    """Wrap `gate` for callers that ask very often: it is really called at most
    once per `every_s`; a False answer is final."""
    state: dict[str, float | bool | None] = {"last": None, "stopped": False}

    def wrapped() -> bool:
        if state["stopped"]:
            return False
        t = clock()
        last = state["last"]
        if last is not None and every_s > 0 and t - last < every_s:  # type: ignore[operator]
            return True
        state["last"] = t
        if not gate():
            state["stopped"] = True
            return False
        return True

    return wrapped
