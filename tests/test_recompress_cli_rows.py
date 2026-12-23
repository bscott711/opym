"""`opym-recompress-raw`: once ledger, report file, pause, limit and exit code rows."""

from __future__ import annotations

import json
import os
import sqlite3
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest

import recompress_synth as synth
from opym import lanes
from opym.recompress import busy, cli, pause, runner
from opym.recompress.journal import Journal
from opym.recompress.verify import VerifyFailed

OLD = 1_600_000_000


def _age(root: Path) -> None:
    for dirpath, dirnames, filenames in os.walk(root):
        for n in dirnames + filenames:
            os.utime(os.path.join(dirpath, n), (OLD, OLD), follow_symlinks=False)
    os.utime(root, (OLD, OLD))


@pytest.fixture(autouse=True)
def _isolated(monkeypatch, tmp_path):
    monkeypatch.setenv("OPYM_BACKFILL_RUNS_DIR", str(tmp_path / "runs"))
    monkeypatch.setattr(
        cli.fsops, "set_low_priority", lambda: {"nice": 0, "io_class": "stub"}
    )


def _make_root(tmp_path, n=2):
    r = tmp_path / "data"
    leaf = r / "day" / "leaf"
    leaf.mkdir(parents=True)
    for i in range(1, n + 1):
        synth.make_store(leaf, f"cell_00{i}_mNG_488nm.ome.zarr")
    _age(r)
    return r


@pytest.fixture
def root(tmp_path):
    return _make_root(tmp_path)


def _stores(root):
    return [
        next(root.rglob(f"cell_00{n}_mNG_488nm.ome.zarr")).resolve() for n in (1, 2)
    ]


def _common(tmp_path):
    return ["--settle-seconds", "0", "--registry", str(tmp_path / "none.sqlite3")]


def _ledger(tmp_path, rows):
    path = tmp_path / "once.sqlite3"
    con = sqlite3.connect(path)
    con.execute(
        "CREATE TABLE datasets(key TEXT PRIMARY KEY, state TEXT, raw_stores TEXT)"
    )
    for key, state, store in rows:
        con.execute(
            "INSERT INTO datasets VALUES (?, ?, ?)",
            (key, state, json.dumps([str(store)])),
        )
    con.commit()
    con.close()
    return path


def _report(tmp_path, argv):
    out = tmp_path / "report.json"
    code = cli.main([*argv, "--report", str(out)])
    return code, json.loads(out.read_text())


def _by_store(doc):
    return {Path(s["store"]).name: s for s in doc["stores"]}


def _is_compressed(store: Path) -> bool:
    return json.loads((store / "p0" / ".zarray").read_text())["compressor"] is not None


def test_once_ledger_states(root, tmp_path):
    s1, s2 = _stores(root)
    synth.make_store(s1.parent, "cell_003_mNG_488nm.ome.zarr")
    _age(root)
    s3 = s1.parent / "cell_003_mNG_488nm.ome.zarr"
    ledger = _ledger(tmp_path, [("a", "queued", s2), ("b", "done", s3)])
    code, doc = _report(
        tmp_path, [str(root), "--once-ledger", str(ledger), *_common(tmp_path)]
    )
    assert code == 0
    got = _by_store(doc)
    assert (
        got["cell_001_mNG_488nm.ome.zarr"]["reason"] == "not yet seen by the once roll"
    )
    assert got["cell_002_mNG_488nm.ome.zarr"]["reason"] == "once roll: queued"
    assert got["cell_003_mNG_488nm.ome.zarr"]["action"] == "would recompress"


def test_once_ledger_from_env(root, tmp_path, monkeypatch):
    s1, _s2 = _stores(root)
    monkeypatch.setenv("OPYM_ONCE_LEDGER", str(_ledger(tmp_path, [("a", "done", s1)])))
    code, doc = _report(tmp_path, [str(s1), *_common(tmp_path)])
    assert code == 0
    assert doc["stores"][0]["action"] == "would recompress"


def test_no_once_ledger_overrides_env(root, tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("OPYM_ONCE_LEDGER", str(tmp_path / "missing.sqlite3"))
    s1, _s2 = _stores(root)
    code, doc = _report(tmp_path, [str(s1), "--no-once-ledger", *_common(tmp_path)])
    assert code == 0
    assert "error" not in capsys.readouterr().err
    assert doc["stores"][0]["action"] == "would recompress"


def test_report_file(root, tmp_path):
    code, doc = _report(tmp_path, [str(root), "--no-once-ledger", *_common(tmp_path)])
    assert code == 0
    assert doc["mode"] == "dry run"
    assert len(doc["stores"]) == 2
    assert "skips" in doc["summary"]
    assert doc["priority"] == {"nice": 0, "io_class": "stub"}
    assert "pause_reason" in doc and doc["pause_reason"] is None


def test_live_lease_dry_run_lists_stores(root, tmp_path, capsys):
    lanes.write_lease(["s"])
    code, doc = _report(tmp_path, [str(root), "--no-once-ledger", *_common(tmp_path)])
    out = capsys.readouterr().out
    assert code == 0
    assert "pause: live acquisition (live lease)" in out
    assert "cell_001_mNG_488nm.ome.zarr" in out and "cell_002_mNG_488nm.ome.zarr" in out
    assert doc["pause_reason"] == "live acquisition (live lease)"
    assert len(doc["stores"]) == 2


def test_apply_with_stop_set_processes_nothing(root, tmp_path, monkeypatch):
    class _Set(threading.Event):
        def __init__(self):
            super().__init__()
            self.set()

    monkeypatch.setattr(cli, "threading", SimpleNamespace(Event=_Set))
    lanes.write_lease(["s"])
    jdir = tmp_path / "journal"
    argv = [
        str(root),
        "--no-once-ledger",
        *_common(tmp_path),
        "--apply",
        "--journal",
        str(jdir),
    ]
    code, doc = _report(tmp_path, argv)
    assert code == 0
    assert doc["stores"] == []
    for store in _stores(root):
        assert not _is_compressed(store)
        assert not runner.work_dir(store).exists()
        assert Journal(jdir).read(store) is None


def test_pause_is_wired_into_apply(root, tmp_path, monkeypatch):
    store, _other = _stores(root)
    jdir = tmp_path / "journal"
    work = runner.work_dir(store)
    lanes.write_lease(["s"])
    lease = lanes.lease_path()
    sleeps = []
    refreshes = []

    def fake_sleep(_s):
        sleeps.append(1)
        if lease.exists():
            assert not (work.exists() and any(f.is_file() for f in work.rglob("*")))
        if len(sleeps) == 3:
            lease.unlink()

    real_refresh = busy.refresh_lock

    def spy(*args, **kwargs):
        refreshes.append(lease.exists())
        return real_refresh(*args, **kwargs)

    monkeypatch.setattr(pause.time, "sleep", fake_sleep)
    monkeypatch.setattr(busy, "refresh_lock", spy)
    argv = [
        str(store),
        "--no-once-ledger",
        *_common(tmp_path),
        "--apply",
        "--journal",
        str(jdir),
    ]
    assert cli.main(argv) == 0
    assert len(sleeps) >= 3
    assert any(refreshes)
    assert _is_compressed(store)
    assert Journal(jdir).read(store)["state"] == "done"


def test_failed_store_stops_run_with_exit_1(root, tmp_path, monkeypatch, capsys):
    first, second = _stores(root)
    jdir = tmp_path / "journal"

    def boom(*args, **kwargs):
        raise VerifyFailed("stub")

    monkeypatch.setattr(runner, "verify_array", boom)
    argv = [
        str(root),
        "--no-once-ledger",
        *_common(tmp_path),
        "--apply",
        "--journal",
        str(jdir),
    ]
    assert cli.main(argv) == 1
    out = capsys.readouterr().out
    assert "failed" in out
    assert not _is_compressed(first)
    assert not _is_compressed(second)
    assert Journal(jdir).read(second) is None
    assert not runner.work_dir(second).exists()


def test_limit_one(root, tmp_path):
    first, second = _stores(root)
    jdir = tmp_path / "journal"
    argv = [
        str(root),
        "--no-once-ledger",
        *_common(tmp_path),
        "--apply",
        "--journal",
        str(jdir),
        "--limit",
        "1",
    ]
    assert cli.main(argv) == 0
    assert _is_compressed(first)
    assert not _is_compressed(second)
    assert Journal(jdir).read(second) is None


def test_failed_store_gives_exit_1(root, tmp_path, monkeypatch):
    store, _other = _stores(root)

    def boom(*args, **kwargs):
        raise VerifyFailed("stub")

    monkeypatch.setattr(runner, "verify_array", boom)
    argv = [
        str(store),
        "--no-once-ledger",
        *_common(tmp_path),
        "--apply",
        "--journal",
        str(tmp_path / "j"),
    ]
    code, doc = _report(tmp_path, argv)
    assert code == 1
    assert doc["stores"][0]["action"] == "failed"
    assert doc["summary"]["failures"]
