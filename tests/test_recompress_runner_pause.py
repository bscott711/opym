"""process_store: verification and removal wait for the gate, honour a stop request and keep the lock fresh."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest

import recompress_synth as synth
from opym.recompress import busy, fsops, reconcile, runner
from opym.recompress import copy as rcopy
from opym.recompress.journal import Journal
from opym.stream import bfill

OLD = 1_600_000_000


class Crash(BaseException):
    """Stands for a kill: the runner catches Exception only."""


def _no_exchange(a, b):
    raise fsops.ExchangeUnsupported(22, "refused")


EXCHANGE, PAIR = fsops.exchange, _no_exchange
METHODS = [
    pytest.param(EXCHANGE, "new", id="exchange"),
    pytest.param(PAIR, "old", id="pair"),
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
    kw.setdefault("removal_poll_s", 0.0)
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


def _chunks(directory: Path) -> list[Path]:
    return [f for f in directory.rglob("*") if f.is_file() and f.name[0] != "."]


def _state(journal, store):
    return (journal.read(store) or {}).get("state")


def _complete_copy(store, pixels, n_chunks):
    assert reconcile.codec(store / "p0") == "blosc"
    assert np.array_equal(synth.read_pixels(store), pixels)
    assert len(_chunks(store / "p0")) == n_chunks


def test_verification_is_gated_on_the_fresh_path(store, journal, tmp_path, monkeypatch):
    original_tree = synth.tree(store / "p0")
    mtimes = _mtimes(store)
    work = runner.work_dir(store)
    encoded: list[int] = []
    orig_encode = rcopy.encode_chunk

    def counting_encode(*args, **kwargs):
        encoded.append(1)
        return orig_encode(*args, **kwargs)

    monkeypatch.setattr(rcopy, "encode_chunk", counting_encode)

    result = runner.process_store(
        store,
        _opts(journal, tmp_path, gate=lambda: not (work / "new" / ".zarray").exists()),
    )

    assert result.action == "interrupted"
    assert len(encoded) == 12
    assert _state(journal, store) == "copying"
    assert synth.tree(store / "p0") == original_tree
    assert not (store / bfill.LOCK_NAME).exists()
    assert _mtimes(store) == mtimes
    encoded.clear()

    result = runner.process_store(store, _opts(journal, tmp_path))

    assert result.action == "recompressed"
    assert encoded == []
    assert _state(journal, store) == "done"
    assert reconcile.codec(store / "p0") == "blosc"


@pytest.mark.parametrize("method,old_at", METHODS)
def test_removal_is_gated(method, old_at, store, journal, tmp_path, monkeypatch):
    pixels = synth.read_pixels(store)
    n_chunks = len(_chunks(store / "p0"))
    mtimes = _mtimes(store)
    work = runner.work_dir(store)
    swaps: list[str | None] = []
    orig_rename = os.rename

    def counting_exchange(a, b):
        swaps.append(_state(journal, store))
        return method(a, b)

    def counting_rename(a, b, *args, **kwargs):
        swaps.append(_state(journal, store))
        return orig_rename(a, b, *args, **kwargs)

    monkeypatch.setattr(os, "rename", counting_rename)

    result = runner.process_store(
        store,
        _opts(
            journal,
            tmp_path,
            exchange=counting_exchange,
            gate=lambda: _state(journal, store) != "removing",
        ),
    )

    assert result.action == "interrupted"
    assert _state(journal, store) == "removing"
    assert (
        swaps and "removing" not in swaps
    )  # nothing was exchanged or renamed after the stop
    _complete_copy(store, pixels, n_chunks)
    assert (work / old_at).is_dir()
    assert not (store / bfill.LOCK_NAME).exists()
    monkeypatch.undo()

    result = runner.process_store(store, _opts(journal, tmp_path, exchange=method))

    assert result.action == "recompressed"
    assert not work.exists()
    assert _state(journal, store) == "done"
    assert _mtimes(store) == mtimes
    _complete_copy(store, pixels, n_chunks)


def test_the_lock_is_refreshed_in_both_phases(store, journal, tmp_path, monkeypatch):
    work = runner.work_dir(store)
    calls: list[tuple[str | None, bool, bool]] = []
    orig = busy.refresh_lock

    def recording(s, owner):
        calls.append(
            (
                _state(journal, store),
                (work / "new" / ".zarray").exists(),
                reconcile.codec(store / "p0") == "blosc",
            )
        )
        return orig(s, owner)

    monkeypatch.setattr(busy, "refresh_lock", recording)

    result = runner.process_store(store, _opts(journal, tmp_path))

    assert result.action == "recompressed"
    assert (
        "copying",
        True,
        False,
    ) in calls  # verification: the copy is complete, p0 not yet swapped
    assert any(state == "removing" for state, _new, _swapped in calls)


@pytest.mark.parametrize("method,old_at", METHODS)
def test_a_lost_lock_stops_the_removal(
    method, old_at, store, journal, tmp_path, monkeypatch
):
    pixels = synth.read_pixels(store)
    n_chunks = len(_chunks(store / "p0"))
    orig = busy.refresh_lock

    def losing(s, owner):
        if _state(journal, store) == "removing":
            return False
        return orig(s, owner)

    monkeypatch.setattr(busy, "refresh_lock", losing)

    result = runner.process_store(store, _opts(journal, tmp_path, exchange=method))

    assert result.action == "interrupted"
    assert _state(journal, store) == "removing"
    _complete_copy(store, pixels, n_chunks)
    assert (runner.work_dir(store) / old_at).is_dir()


@pytest.mark.parametrize("method,old_at", METHODS)
def test_after_swap_verification_is_gated(method, old_at, store, journal, tmp_path):
    pixels = synth.read_pixels(store)
    n_chunks = len(_chunks(store / "p0"))
    original_tree = synth.tree(store / "p0")
    work = runner.work_dir(store)

    with pytest.raises(Crash):
        runner.process_store(
            store,
            _opts(journal, tmp_path, exchange=method, fault=_crash_at("exchanged")),
        )

    result = runner.process_store(
        store, _opts(journal, tmp_path, exchange=method, gate=lambda: False)
    )

    assert result.action == "interrupted"
    assert _state(journal, store) == "swapping"
    _complete_copy(store, pixels, n_chunks)
    assert synth.tree(work / old_at) == original_tree
    assert not (store / bfill.LOCK_NAME).exists()

    result = runner.process_store(store, _opts(journal, tmp_path, exchange=method))

    assert result.action == "recompressed"
    assert not work.exists()
    assert _state(journal, store) == "done"


def test_finish_pair_does_not_wait(store, journal, tmp_path):
    pixels = synth.read_pixels(store)
    n_chunks = len(_chunks(store / "p0"))
    work = runner.work_dir(store)

    with pytest.raises(Crash):
        runner.process_store(
            store, _opts(journal, tmp_path, exchange=PAIR, fault=_crash_at("pair-mid"))
        )
    assert not (store / "p0").exists()

    result = runner.process_store(
        store, _opts(journal, tmp_path, exchange=PAIR, gate=lambda: False)
    )

    assert (
        result.action == "interrupted"
    )  # honoured at the removal, not while p0 was absent
    assert _state(journal, store) == "removing"
    _complete_copy(store, pixels, n_chunks)

    result = runner.process_store(store, _opts(journal, tmp_path, exchange=PAIR))

    assert result.action == "recompressed"
    assert not work.exists()
    assert _state(journal, store) == "done"


@pytest.mark.parametrize("method,old_at", METHODS)
def test_resume_at_removing_with_a_damaged_p0_is_refused(
    method, old_at, store, journal, tmp_path
):
    work = runner.work_dir(store)

    with pytest.raises(Crash):
        runner.process_store(
            store,
            _opts(journal, tmp_path, exchange=method, fault=_crash_at("removing")),
        )
    _chunks(store / "p0")[0].unlink()
    old_tree = synth.tree(work / old_at)

    result = runner.process_store(store, _opts(journal, tmp_path, exchange=method))

    assert result.action == "failed"
    assert "removal not finished" in result.reason
    assert synth.tree(work / old_at) == old_tree
    assert _state(journal, store) == "removing"
