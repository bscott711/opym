"""process_store, resume path: a store killed at each fault point is finished by a plain rerun."""

from __future__ import annotations

import os
import time
from pathlib import Path

import numpy as np
import pytest

import recompress_synth as synth
from opym.recompress import busy, fsops, reconcile, runner
from opym.recompress.journal import Journal
from opym.stream import bfill

OLD = 1_600_000_000


class Crash(BaseException):
    """Stands for a kill: the runner catches Exception only."""


def _no_exchange(a, b):
    raise fsops.ExchangeUnsupported(22, "refused")


EXCHANGE, PAIR = fsops.exchange, _no_exchange
POINTS = [
    ("copying", EXCHANGE),
    ("copying", PAIR),
    ("verified", EXCHANGE),
    ("verified", PAIR),
    ("swapping", EXCHANGE),
    ("swapping", PAIR),
    ("pair-intent", PAIR),
    ("pair-mid", PAIR),
    ("exchanged", EXCHANGE),
    ("exchanged", PAIR),
    ("swapped", EXCHANGE),
    ("swapped", PAIR),
    ("removing", EXCHANGE),
    ("removing", PAIR),
    ("removed", EXCHANGE),
    ("removed", PAIR),
    ("done", EXCHANGE),
    ("done", PAIR),
]


def _age(root: Path) -> None:
    for dirpath, dirnames, filenames in os.walk(root):
        for n in dirnames + filenames:
            os.utime(os.path.join(dirpath, n), (OLD, OLD), follow_symlinks=False)
    os.utime(root, (OLD, OLD))


@pytest.fixture
def leaf(tmp_path):
    d = tmp_path / "leaf"
    d.mkdir()
    return d


@pytest.fixture
def store(leaf):
    s = synth.make_store(leaf, ny=32, nx=32)
    for f in (s / "p0").rglob("*"):  # smooth planes, so the codec shrinks them
        if f.is_file() and f.name[0] != ".":
            f.write_bytes((np.arange(32 * 32, dtype="<u2") // 64).tobytes())
    _age(s)
    os.utime(leaf, (OLD, OLD))
    return s


@pytest.fixture
def journal(tmp_path):
    return Journal(tmp_path / "journal")


def _opts(journal, tmp_path, **kw):
    kw.setdefault("settle_s", 0.0)
    kw.setdefault("registry_path", tmp_path / "none.sqlite3")
    return runner.Options(journal=journal, **kw)


def _crash_at(point):
    def fault(p):
        if p == point:
            raise Crash(p)

    return fault


def _mtimes(store):
    return (
        store.parent.stat().st_mtime_ns,
        store.stat().st_mtime_ns,
        (store / "p0").stat().st_mtime_ns,
    )


@pytest.mark.parametrize(
    "point,method",
    POINTS,
    ids=[f"{p}-{'pair' if m is PAIR else 'exchange'}" for p, m in POINTS],
)
def test_kill_then_rerun_finishes(point, method, store, journal, tmp_path):
    pixels = synth.read_pixels(store)
    sides = synth.side_files(store)
    original_tree = synth.tree(store / "p0")
    mtimes = _mtimes(store)
    work = runner.work_dir(store)

    with pytest.raises(Crash):
        runner.process_store(
            store, _opts(journal, tmp_path, exchange=method, fault=_crash_at(point))
        )

    if point == "pair-mid":
        assert not (store / "p0").exists()
        assert synth.tree(work / "old") == original_tree
        assert (work / "new" / ".zarray").is_file()
        assert synth.tree(work / "new") != original_tree
    else:
        assert np.array_equal(synth.read_pixels(store), pixels)

    result = runner.process_store(store, _opts(journal, tmp_path, exchange=method))

    if point == "done":
        assert result.action == "skipped"
        assert result.reason == "already recompressed (journal)"
    else:
        assert result.action == "recompressed"
    assert np.array_equal(synth.read_pixels(store), pixels)
    assert synth.side_files(store) == sides
    assert not work.exists()
    assert journal.read(store)["state"] == "done"
    assert not (store / bfill.LOCK_NAME).exists()
    assert _mtimes(store) == mtimes
    assert reconcile.codec(store / "p0") == "blosc"


def test_foreign_fresh_lock_skips_and_keeps_state(store, journal, tmp_path):
    with pytest.raises(Crash):
        runner.process_store(
            store, _opts(journal, tmp_path, fault=_crash_at("verified"))
        )
    (store / bfill.LOCK_NAME).write_text("backfill receiver pid 1")
    before = journal.read(store)

    result = runner.process_store(
        store, _opts(journal, tmp_path, owner="opym-recompress-raw other pid 2")
    )

    assert result.action == "skipped"
    assert "backfill lock" in result.reason
    assert journal.read(store) == before
    assert (store / bfill.LOCK_NAME).read_text() == "backfill receiver pid 1"


def test_stale_own_lock_is_taken_over(store, journal, tmp_path):
    with pytest.raises(Crash):
        runner.process_store(
            store, _opts(journal, tmp_path, fault=_crash_at("verified"))
        )
    lock = store / bfill.LOCK_NAME
    lock.write_text(f"{busy.OWNER_PREFIX} deadhost pid 1")
    old = time.time() - bfill.LOCK_STALE_S - 60
    os.utime(lock, (old, old))

    result = runner.process_store(store, _opts(journal, tmp_path))

    assert result.action == "recompressed"
    assert not lock.exists()


def test_two_full_runs_second_writes_nothing(store, journal, tmp_path):
    assert (
        runner.process_store(store, _opts(journal, tmp_path)).action == "recompressed"
    )
    snap = {
        str(f): (f.lstat().st_mtime_ns, f.read_bytes() if f.is_file() else None)
        for f in [store, *sorted(store.rglob("*"))]
    }
    journal_before = journal.read(store)

    result = runner.process_store(store, _opts(journal, tmp_path))

    assert result.action == "skipped"
    assert result.reason == "already recompressed (journal)"
    assert snap == {
        str(f): (f.lstat().st_mtime_ns, f.read_bytes() if f.is_file() else None)
        for f in [store, *sorted(store.rglob("*"))]
    }
    assert journal.read(store) == journal_before
