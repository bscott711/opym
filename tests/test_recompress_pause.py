"""Tests for opym.recompress.pause (the global pause)."""

from __future__ import annotations

import json
import os
import threading
import time

import pytest

from opym import lanes
from opym.recompress import pause
from opym.stream import backfill_runs, outcome


@pytest.fixture
def env(tmp_path):
    jobs = tmp_path / "jobs"
    jobs.mkdir()
    runs = tmp_path / "runs"
    runs.mkdir()
    return jobs, runs


def reason(env, now=None):
    jobs, runs = env
    return pause.pause_reason(now=now, jobs=jobs, runs_directory=runs)


def age(path, seconds):
    t = time.time() - seconds
    os.utime(path, (t, t))


def put_health(jobs, *, updated_at, sessions):
    outcome.health_path(jobs).write_text(
        json.dumps({"updated_at": updated_at, "sessions": sessions})
    )


def put_run(runs, run_id, state, last_seen):
    (runs / f"{run_id}.json").write_text(
        json.dumps({"run_id": run_id, "state": state, "updated_at": last_seen})
    )


def test_nothing_present(env):
    assert reason(env) is None


def test_live_lease(env):
    lanes.write_lease(["s"], env[0])
    assert reason(env) == "live acquisition (live lease)"


def test_warm_lease(env):
    lanes.write_warm_lease({"who": "t"}, env[0])
    assert reason(env) == "acquisition being set up (warm lease)"


def test_backfill_ticket(env):
    q = lanes.backfill_queue_dir(env[0])
    q.mkdir()
    (q / "a.json").write_text("{}")
    assert reason(env) == "backfill tickets in flight (1)"


def test_backfill_active_claim(env):
    q = lanes.backfill_queue_dir(env[0])
    q.mkdir()
    (q / ".active_x.json").write_text("{}")
    assert reason(env) == "backfill tickets in flight (1)"


def test_live_ticket(env):
    q = lanes.live_queue_dir(env[0])
    q.mkdir()
    (q / "a.json").write_text("{}")
    (q / "b.json").write_text("{}")
    assert reason(env) == "live tickets in flight (2)"


def test_health_session(env):
    put_health(env[0], updated_at=time.time(), sessions=["s1"])
    assert reason(env) == "stream session open (1)"


@pytest.mark.parametrize("state", ["running", "planning"])
def test_open_run(env, state):
    put_run(env[1], "20261223-a", state, time.time())
    assert reason(env) == "backfill run in progress (20261223-a)"


def test_stale_leases(env):
    jobs = env[0]
    lanes.write_lease(["s"], jobs)
    age(lanes.lease_path(jobs), lanes.LEASE_MAX_AGE_S + 30)
    lanes.write_warm_lease({}, jobs)
    age(lanes.warm_lease_path(jobs), lanes.WARM_LEASE_MAX_AGE_S + 30)
    assert reason(env) is None


def test_stale_health(env):
    put_health(
        env[0], updated_at=time.time() - outcome.HEALTH_STALE_S - 30, sessions=["s"]
    )
    assert reason(env) is None


def test_health_without_sessions(env):
    put_health(env[0], updated_at=time.time(), sessions=[])
    assert reason(env) is None


def test_stale_running_run(env):
    put_run(env[1], "r1", "running", time.time() - backfill_runs.STALE_S - 60)
    assert reason(env) is None


def test_complete_run(env):
    put_run(env[1], "r1", "complete", time.time())
    assert reason(env) is None


def test_pause_reason_writes_nothing(env):
    jobs, runs = env
    pause.pause_reason(jobs=jobs, runs_directory=runs)
    assert list(jobs.rglob("*")) == []
    lanes.write_lease(["s"], jobs)
    before = sorted((p.name, p.stat().st_mtime_ns) for p in jobs.rglob("*"))
    pause.pause_reason(jobs=jobs, runs_directory=runs)
    assert before == sorted((p.name, p.stat().st_mtime_ns) for p in jobs.rglob("*"))


def test_gate_default_sleep_resolved_at_call_time(monkeypatch):
    calls = []
    monkeypatch.setattr(pause.time, "sleep", lambda s: calls.append(s))
    answers = iter(["busy", None])
    gate = pause.make_gate(
        stop=threading.Event(), poll_s=7.0, reason=lambda: next(answers)
    )
    assert gate() is True
    assert calls == [7.0]


def test_gate_free_at_once():
    slept = []
    gate = pause.make_gate(
        stop=threading.Event(), reason=lambda: None, sleep=slept.append
    )
    assert gate() is True
    assert slept == []


def test_gate_waits_then_free():
    answers = iter(["busy", "busy", None])
    waits, polls, slept = [], [], []
    gate = pause.make_gate(
        stop=threading.Event(),
        poll_s=3.0,
        on_wait=waits.append,
        on_poll=lambda: polls.append(1),
        sleep=slept.append,
        reason=lambda: next(answers),
    )
    assert gate() is True
    assert waits == ["busy"]
    assert len(polls) == 2
    assert slept == [3.0, 3.0]


def test_gate_without_on_poll():
    answers = iter(["busy", "busy", None])
    waits, slept = [], []
    gate = pause.make_gate(
        stop=threading.Event(),
        on_wait=waits.append,
        sleep=slept.append,
        reason=lambda: next(answers),
    )
    assert gate() is True
    assert waits == ["busy"]
    assert len(slept) == 2


def test_gate_stop_before():
    stop = threading.Event()
    stop.set()
    gate = pause.make_gate(stop=stop, reason=lambda: None, sleep=lambda s: None)
    assert gate() is False


def test_gate_stop_during_wait():
    stop = threading.Event()
    gate = pause.make_gate(stop=stop, reason=lambda: "busy", sleep=lambda s: stop.set())
    assert gate() is False


def test_throttled_rate_limit():
    now = [0.0]
    calls = []

    def g():
        calls.append(1)
        return True

    t = pause.throttled(g, every_s=2.0, clock=lambda: now[0])
    assert t() is True and len(calls) == 1
    now[0] = 1.0
    assert t() is True and len(calls) == 1
    now[0] = 2.0
    assert t() is True and len(calls) == 2


def test_throttled_false_is_final():
    now = [0.0]
    calls = []

    def g():
        calls.append(1)
        return False

    t = pause.throttled(g, every_s=2.0, clock=lambda: now[0])
    assert t() is False
    now[0] = 100.0
    assert t() is False
    assert len(calls) == 1


def test_throttled_zero_every():
    calls = []
    t = pause.throttled(lambda: calls.append(1) or True, every_s=0, clock=lambda: 0.0)
    for _ in range(3):
        assert t() is True
    assert len(calls) == 3
