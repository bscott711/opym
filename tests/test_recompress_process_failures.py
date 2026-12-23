"""process_store, fresh path: every failure leaves the original at `p0` and says why."""

from __future__ import annotations

import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

import recompress_synth as synth
from opym.recompress import copy as copy_mod
from opym.recompress import fsops, runner
from opym.recompress.journal import Journal
from opym.stream import bfill

OLD = 1_600_000_000


def _no_exchange(a, b):
    raise fsops.ExchangeUnsupported(22, "refused")


METHODS = [
    pytest.param(fsops.exchange, id="exchange"),
    pytest.param(_no_exchange, id="pair"),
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
    return s


@pytest.fixture
def journal(tmp_path):
    return Journal(tmp_path / "journal")


def _opts(journal, tmp_path, **kw):
    kw.setdefault("settle_s", 0.0)
    kw.setdefault("registry_path", tmp_path / "none.sqlite3")
    return runner.Options(journal=journal, **kw)


def _a_chunk(directory: Path) -> Path:
    return sorted(f for f in directory.rglob("*") if f.is_file() and f.name[0] != ".")[
        0
    ]


def _corrupting_copy(real=copy_mod.copy_array):
    """copy_array, then one chunk of the copy is overwritten with a valid Blosc chunk of other pixels."""

    def wrapped(plan, dest, *args, **kwargs):
        out = real(plan, dest, *args, **kwargs)
        other = np.full(32 * 32, 4321, dtype="<u2").tobytes()
        _a_chunk(Path(dest)).write_bytes(copy_mod.encode_chunk(other, "uint16"))
        return out

    return wrapped


def _assert_clean_failure(store, journal, before, changed=()):
    after = synth.tree(store)
    assert {k: v for k, v in after.items() if k not in changed} == {
        k: v for k, v in before.items() if k not in changed
    }
    assert set(after) == set(before)
    assert not runner.work_dir(store).exists()
    assert journal.read(store)["state"] == "failed"
    assert not (store / bfill.LOCK_NAME).exists()


def test_corrupted_copy_fails_verification(store, journal, tmp_path, monkeypatch):
    before = synth.tree(store)
    monkeypatch.setattr(runner, "copy_array", _corrupting_copy())

    result = runner.process_store(store, _opts(journal, tmp_path))

    assert result.action == "failed"
    assert "decoded pixels differ" in result.reason
    _assert_clean_failure(store, journal, before)
    assert not (runner.work_dir(store) / "new").exists()


def test_corrupted_copy_control_passes_only_without_verify(
    store, journal, tmp_path, monkeypatch
):
    pixels = synth.read_pixels(store)
    monkeypatch.setattr(runner, "copy_array", _corrupting_copy())
    monkeypatch.setattr(
        runner,
        "verify_array",
        lambda *a, **k: SimpleNamespace(
            digest="stub",
            bytes_out=1,
            n_chunks=len(list((store / "p0").glob("*/*/*/*/*"))),
        ),
    )

    result = runner.process_store(store, _opts(journal, tmp_path))

    assert result.action == "recompressed"
    assert not np.array_equal(synth.read_pixels(store), pixels)


def test_short_read_fails_and_leaves_original(store, journal, tmp_path, monkeypatch):
    victim = _a_chunk(store / "p0")
    real = copy_mod.copy_array

    def truncating(plan, dest, *args, **kwargs):
        victim.write_bytes(victim.read_bytes()[:-10])
        return real(plan, dest, *args, **kwargs)

    monkeypatch.setattr(runner, "copy_array", truncating)
    before = synth.tree(store)

    result = runner.process_store(store, _opts(journal, tmp_path))

    assert result.action == "failed"
    assert "short read" in result.reason
    # only the chunk the test itself truncated differs
    _assert_clean_failure(
        store, journal, before, changed={victim.relative_to(store).as_posix()}
    )


def test_retry_failed_after_corrupted_copy_recompresses(
    store, journal, tmp_path, monkeypatch
):
    pixels = synth.read_pixels(store)
    monkeypatch.setattr(runner, "copy_array", _corrupting_copy())
    assert runner.process_store(store, _opts(journal, tmp_path)).action == "failed"
    assert not runner.work_dir(store).exists()
    monkeypatch.undo()

    assert runner.process_store(store, _opts(journal, tmp_path)).action == "skipped"
    result = runner.process_store(store, _opts(journal, tmp_path, retry_failed=True))

    assert result.action == "recompressed", result.reason
    assert np.array_equal(synth.read_pixels(store), pixels)
    assert journal.read(store)["state"] == "done"


@pytest.mark.parametrize("base", METHODS)
def test_chunk_count_mismatch_at_read_back_restores_original(
    store, journal, tmp_path, base
):
    before = synth.tree(store)
    work = runner.work_dir(store)
    calls = []

    def dropping(a, b):
        if not calls:  # only the swap itself, not the way back
            _a_chunk(work / "new").unlink()
        calls.append((a, b))
        return base(a, b)

    result = runner.process_store(store, _opts(journal, tmp_path, exchange=dropping))

    assert result.action == "failed"
    assert "read-back" in result.reason
    _assert_clean_failure(store, journal, before)


def test_second_rename_of_pair_fails_and_restores(
    store, journal, tmp_path, monkeypatch
):
    before = synth.tree(store)
    work = runner.work_dir(store)
    real = os.rename
    state = {"raised": False}

    def rename(src, dst, *args, **kwargs):
        if (
            not state["raised"]
            and Path(src) == work / "new"
            and Path(dst) == store / "p0"
        ):
            state["raised"] = True
            raise OSError(5, "boom")
        return real(src, dst, *args, **kwargs)

    monkeypatch.setattr(os, "rename", rename)

    result = runner.process_store(
        store, _opts(journal, tmp_path, exchange=_no_exchange)
    )

    assert state["raised"]
    assert result.action == "failed"
    _assert_clean_failure(store, journal, before)


def test_restore_failure_is_reported_and_removes_nothing(store, journal, tmp_path):
    calls = []

    def exchange(a, b):
        calls.append(1)
        if len(calls) > 1:
            raise OSError(5, "no way back")
        fsops.exchange(a, b)

    def fault(point):
        if point == "exchanged":
            raise RuntimeError("after the swap")

    result = runner.process_store(
        store, _opts(journal, tmp_path, exchange=exchange, fault=fault)
    )

    assert result.action == "failed"
    assert "restore failed" in result.reason
    assert journal.read(store)["state"] == "swapping"
    work = runner.work_dir(store)
    assert (work / "new" / ".zarray").exists()
    assert (store / "p0" / ".zarray").exists()
    assert not (store / bfill.LOCK_NAME).exists()


def test_busy_before_the_swap_skips(store, journal, tmp_path):
    before = synth.tree(store)
    answers = iter([None, "viewer is open"])

    result = runner.process_store(
        store, _opts(journal, tmp_path, once=lambda s: next(answers))
    )

    assert result.action == "skipped"
    assert result.reason == "became busy before the swap: viewer is open"
    assert synth.tree(store) == before
    assert journal.read(store)["state"] == "verified"
    assert not (store / bfill.LOCK_NAME).exists()


def test_gate_false_during_copy_interrupts(store, journal, tmp_path):
    before = synth.tree(store)

    result = runner.process_store(store, _opts(journal, tmp_path, gate=lambda: False))

    assert result.action == "interrupted"
    assert synth.tree(store) == before
    assert not (store / bfill.LOCK_NAME).exists()


def _deny_utime(monkeypatch, target: Path):
    real = os.utime

    def utime(path, *args, **kwargs):
        if Path(path) == target and "ns" in kwargs:
            raise PermissionError(1, "not permitted")
        return real(path, *args, **kwargs)

    monkeypatch.setattr(os, "utime", utime)


@pytest.mark.parametrize("name", ["leaf", "store"])
def test_mtimes_not_restored_is_best_effort(
    store, leaf, journal, tmp_path, monkeypatch, name
):
    pixels = synth.read_pixels(store)
    _deny_utime(monkeypatch, leaf if name == "leaf" else store)

    result = runner.process_store(store, _opts(journal, tmp_path))

    assert result.action == "recompressed", result.reason
    rec = journal.read(store)
    assert rec["state"] == "done"
    assert rec["mtimes_not_restored"] == [name]
    assert np.array_equal(synth.read_pixels(store), pixels)
    assert not (store / bfill.LOCK_NAME).exists()
    assert not runner.work_dir(store).exists()


def test_p0_mtime_refused_leaves_removal_unfinished(
    store, journal, tmp_path, monkeypatch
):
    _deny_utime(monkeypatch, store / "p0")

    result = runner.process_store(store, _opts(journal, tmp_path))

    assert result.action == "failed"
    assert "removal not finished" in result.reason
    assert journal.read(store)["state"] == "removing"
