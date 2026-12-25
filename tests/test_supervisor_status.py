"""opym.supervisor_status: the field definitions and the never-raising reader."""

from __future__ import annotations

import dataclasses
import json

import pytest

from opym.supervisor_status import (
    ServerStatus,
    SupervisorStatus,
    read_supervisor_status,
    status_path,
)

T0 = 1_000_000.0


def _status(updated_at: float = T0) -> SupervisorStatus:
    return SupervisorStatus(
        updated_at=updated_at,
        live_lease_active=True,
        live_queued=3,
        backfill_queued=7,
        servers=(
            ServerStatus(
                server_id="a",
                cuda_device="0",
                running=True,
                pid=11,
                ticket="t1",
                lane="live",
            ),
            ServerStatus(
                server_id="b",
                cuda_device="1",
                suspected_hang=True,
                consecutive_failures=4,
            ),
        ),
    )


def _write(tmp_path, status: SupervisorStatus | None = None):
    p = tmp_path / "supervisor_status.json"
    p.write_text(json.dumps((status or _status()).to_record(), indent=1))
    return p


def test_good_file(tmp_path):
    p = _write(tmp_path)
    r = read_supervisor_status(p, now=T0 + 5)
    assert r.reporting is True
    assert r.reason == ""
    assert r.age_s == 5
    assert r.path == p
    assert r.status.live_queued == 3
    assert r.status.backfill_queued == 7
    a, b = r.status.servers
    assert a.running is True and a.pid == 11
    assert b.suspected_hang is True and b.consecutive_failures == 4


def test_jobs_dir_and_status_path(tmp_path):
    p = _write(tmp_path)
    assert status_path(tmp_path) == tmp_path / "supervisor_status.json"
    assert read_supervisor_status(tmp_path, now=T0) == read_supervisor_status(p, now=T0)


def test_missing(tmp_path):
    r = read_supervisor_status(tmp_path / "nope.json", now=T0)
    assert (r.reporting, r.reason, r.status, r.age_s) == (False, "missing", None, None)


_GOOD_TEXT = json.dumps(_status().to_record(), indent=1)


@pytest.mark.parametrize(
    "content",
    [
        "",
        "{",
        _GOOD_TEXT[: len(_GOOD_TEXT) // 2],
        "[]",
        "null",
        '{"updated_at": "x", "servers": []}',
        '{"updated_at": true}',
        '{"updated_at": 1.0, "servers": {}}',
        '{"updated_at": 1.0, "servers": [1]}',
        b"\xff\xfe",
        '{"updated_at": NaN}',
        '{"updated_at": Infinity}',
        "[" * 200_000,
        '{"updated_at": 1' + "0" * 400 + "}",
    ],
)
def test_invalid(tmp_path, content):
    p = tmp_path / "supervisor_status.json"
    if isinstance(content, bytes):
        p.write_bytes(content)
    else:
        p.write_text(content)
    r = read_supervisor_status(p, now=T0)
    assert (r.reporting, r.reason, r.status, r.age_s) == (False, "invalid", None, None)


def test_unreadable(tmp_path):
    (tmp_path / "f").write_text("x")
    r = read_supervisor_status(tmp_path / "f" / "x.json", now=T0)
    assert (r.reporting, r.reason, r.status, r.age_s) == (
        False,
        "unreadable",
        None,
        None,
    )


def test_stale(tmp_path):
    p = _write(tmp_path)
    r = read_supervisor_status(p, now=T0 + 31)
    assert r.reporting is False
    assert r.reason == "stale"
    assert r.status is not None
    assert r.age_s == 31
    assert read_supervisor_status(p, now=T0 + 30).reporting is True
    assert read_supervisor_status(p, now=T0 + 31, stale_after_s=100).reporting is True


def test_future_dated(tmp_path):
    p = _write(tmp_path)
    r = read_supervisor_status(p, now=T0 - 5)
    assert r.reporting is True
    assert r.age_s == -5
    r = read_supervisor_status(p, now=T0 - 6)
    assert (r.reporting, r.reason, r.status, r.age_s) == (False, "invalid", None, None)


def test_unknown_and_missing_fields(tmp_path):
    rec = _status().to_record()
    rec["extra"] = 1
    rec["servers"][0]["extra"] = 2
    del rec["servers"][0]["launch_env_broken"]
    p = tmp_path / "supervisor_status.json"
    p.write_text(json.dumps(rec))
    r = read_supervisor_status(p, now=T0)
    assert r.reporting is True
    assert r.status.servers[0].launch_env_broken is False
    assert r.status.servers[0].server_id == "a"


def test_to_record_order_and_roundtrip():
    s = _status()
    assert tuple(s.to_record()) == tuple(
        f.name for f in dataclasses.fields(SupervisorStatus)
    )
    assert isinstance(s.to_record()["servers"], list)
    assert all(isinstance(d, dict) for d in s.to_record()["servers"])
    names = tuple(f.name for f in dataclasses.fields(ServerStatus))
    assert all(tuple(d) == names for d in s.to_record()["servers"])
    assert SupervisorStatus.from_record(s.to_record()) == s


def test_frozen():
    s = _status()
    with pytest.raises(dataclasses.FrozenInstanceError):
        s.live_queued = 0
    with pytest.raises(dataclasses.FrozenInstanceError):
        s.servers[0].running = False


def test_reader_does_not_write(tmp_path):
    p = _write(tmp_path)
    before = (sorted(tmp_path.iterdir()), p.read_bytes(), p.stat().st_mtime_ns)
    read_supervisor_status(p, now=T0)
    read_supervisor_status(tmp_path, now=T0 + 99)
    assert (sorted(tmp_path.iterdir()), p.read_bytes(), p.stat().st_mtime_ns) == before


# --- writer to reader: the supervisor's own file ---------------------------


class _FakeProc:
    pid = 4242

    def poll(self):
        return None


def _supervisor(tmp_path):
    from opym import local_gpu_worker

    clock = [T0]
    sup = local_gpu_worker.ServerSupervisor(
        tmp_path / "petakit_jobs",
        launch=lambda slot: _FakeProc(),
        clock=lambda: clock[0],
        any_server_alive=lambda: False,
        lease_active=lambda: True,
        spawn=local_gpu_worker.run_inline,
    )
    for d, name in ((sup.live_queue_dir, "LIVE_t000.json"), (sup.queue_dir, "bf.json")):
        d.mkdir(parents=True, exist_ok=True)
        (d / name).write_text(
            json.dumps({"jobType": "deskew", "dataDir": "/nonexistent"})
        )
    sup.tick()
    return sup


def test_writer_round_trip(tmp_path):
    sup = _supervisor(tmp_path)
    text = (sup.base_dir / "supervisor_status.json").read_text()
    updated_at = json.loads(text)["updated_at"]
    reading = read_supervisor_status(sup.base_dir, now=updated_at)
    assert reading.reporting
    status = reading.status
    assert status.live_queued == 1
    assert status.backfill_queued == 1
    assert status.live_lease_active is True
    assert len(status.servers) == len(sup.slots)
    for srv, slot in zip(status.servers, sup.slots):
        assert srv.server_id == slot.server_id
        assert srv.cuda_device == slot.cuda_device
        assert srv.running == (slot.proc is not None)
        assert srv.consecutive_failures == slot.consecutive_failures
        assert srv.suspected_hang == (slot.hang_flagged_ticket is not None)
    assert status.to_record() == json.loads(text)


def test_writer_bytes_match_legacy_layout(tmp_path):
    sup = _supervisor(tmp_path)
    text = (sup.base_dir / "supervisor_status.json").read_text()
    parsed = json.loads(text)
    legacy = {
        "updated_at": parsed["updated_at"],
        "live_lease_active": True,
        "warm_lease_active": parsed["warm_lease_active"],
        "live_queued": 1,
        "backfill_queued": 1,
        "servers": [
            {
                "server_id": slot.server_id,
                "cuda_device": slot.cuda_device,
                "running": slot.proc is not None,
                "pid": ps["pid"],
                "consecutive_failures": slot.consecutive_failures,
                "next_launch_at": ps["next_launch_at"],
                "ticket": ps["ticket"],
                "lane": ps["lane"],
                "claimed_at": ps["claimed_at"],
                "idle_s": ps["idle_s"],
                "suspected_hang": slot.hang_flagged_ticket is not None,
                "last_exit_code": slot.last_exit_code,
                "launch_env_broken": slot.last_exit_code == 127,
            }
            for slot, ps in zip(sup.slots, parsed["servers"])
        ],
    }
    assert text == json.dumps(legacy, indent=1)


def test_writer_file_name(tmp_path):
    from opym import supervisor_status

    assert supervisor_status.STATUS_NAME == "supervisor_status.json"
    sup = _supervisor(tmp_path)
    assert (sup.base_dir / supervisor_status.STATUS_NAME).is_file()
