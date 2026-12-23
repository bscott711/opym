"""process_store: the failure handlers prove on disk where the original is before anything is removed."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest

import recompress_synth as synth
from opym.recompress import fsops, reconcile, runner
from opym.recompress import verify as rverify
from opym.recompress.journal import Journal
from opym.stream import bfill

OLD = 1_600_000_000


class Crash(BaseException):
    """Stands for a kill: the runner catches Exception only."""


def _no_exchange(a, b):
    raise fsops.ExchangeUnsupported(22, "refused")


METHODS = [
    pytest.param(fsops.exchange, "new", id="exchange"),
    pytest.param(_no_exchange, "old", id="pair"),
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
    for f in (s / "p0").rglob("*"):
        if f.is_file() and f.name[0] != ".":
            f.write_bytes((np.arange(32 * 32, dtype="<u2") // 64).tobytes())
    _age(s)
    os.utime(leaf, (OLD, OLD))
    return s


@pytest.fixture
def journal(tmp_path):
    return Journal(tmp_path / "journal")


@pytest.fixture
def fault_codec(monkeypatch, store):
    """`reconcile.codec` answers "missing" for the store's p0 once `on["v"]` is set."""
    on = {"v": False}
    real = reconcile.codec

    def wrapped(directory):
        if on["v"] and Path(directory) == store / "p0":
            return "missing"
        return real(directory)

    monkeypatch.setattr(reconcile, "codec", wrapped)
    return on


def _opts(journal, tmp_path, **kw):
    kw.setdefault("settle_s", 0.0)
    kw.setdefault("registry_path", tmp_path / "none.sqlite3")
    return runner.Options(journal=journal, **kw)


def _crash_at(point):
    def fault(p):
        if p == point:
            raise Crash(p)

    return fault


def _after_exchange(method, on):
    def exchange(a, b):
        method(a, b)
        on["v"] = True

    return exchange


def _after_second_rename(on, monkeypatch):
    real = os.rename
    calls = []

    def rename(a, b, *args, **kwargs):
        real(a, b, *args, **kwargs)
        if Path(b).name == "p0":
            on["v"] = True
        calls.append(b)

    monkeypatch.setattr(os, "rename", rename)


def _lock_free(store, opts=None):
    return not (store / bfill.LOCK_NAME).exists()


@pytest.mark.parametrize("method,old_at", METHODS)
def test_fresh_swap_then_unreadable_p0(
    method, old_at, store, journal, tmp_path, fault_codec, monkeypatch
):
    orig = synth.tree(store / "p0")
    n_chunks = 12
    if method is fsops.exchange:
        opts = _opts(journal, tmp_path, exchange=_after_exchange(method, fault_codec))
    else:
        opts = _opts(journal, tmp_path, exchange=method)
        _after_second_rename(fault_codec, monkeypatch)

    # the failure to provoke: the read-back (after the swap) raises
    def boom(*a, **k):
        raise RuntimeError("boom")

    monkeypatch.setattr(runner, "_read_back", boom)

    result = runner.process_store(store, opts)

    work = runner.work_dir(store)
    assert result.action == "failed" and result.reason.startswith("restore failed")
    assert journal.read(store)["state"] == "swapping"
    assert synth.tree(work / old_at) == orig
    assert len(synth.tree(store / "p0")) - 1 == n_chunks  # .zarray plus every chunk
    assert (store / "p0" / ".zarray").exists()
    assert _lock_free(store, opts)

    fault_codec["v"] = False
    monkeypatch.undo()
    result = runner.process_store(store, _opts(journal, tmp_path, exchange=method))
    assert result.action == "recompressed"
    assert not work.exists()
    expected = (np.arange(32 * 32, dtype="<u2") // 64).reshape(32, 32)
    assert (synth.read_pixels(store) == expected).all()


def test_resume_after_swap_verify_failed(
    store, journal, tmp_path, fault_codec, monkeypatch
):
    orig = synth.tree(store / "p0")
    with pytest.raises(Crash):
        runner.process_store(
            store, _opts(journal, tmp_path, fault=_crash_at("exchanged"))
        )

    def failing(*a, **k):
        fault_codec["v"] = True
        raise rverify.VerifyFailed("forced")

    monkeypatch.setattr(runner, "verify_array", failing)
    result = runner.process_store(store, _opts(journal, tmp_path))

    work = runner.work_dir(store)
    assert result.action == "failed" and result.reason.startswith("restore failed")
    assert journal.read(store)["state"] == "swapping"
    assert synth.tree(work / "new") == orig
    assert _lock_free(store, None)


def test_pre_intent_failure_never_removes_uncompressed_new(store, journal, tmp_path):
    work = runner.work_dir(store)
    work.mkdir()
    (work / "new").mkdir()
    # an uncompressed array at work/new, as after an exchange
    import shutil

    shutil.copytree(store / "p0", work / "new", dirs_exist_ok=True)
    orig = synth.tree(work / "new")
    opts = _opts(journal, tmp_path)
    from opym.recompress import busy

    busy.take_lock(store, opts.owner)
    with pytest.raises(runner.RestoreError):
        runner._pre_intent_failure(store, opts, work, {"p0": 0}, "x")
    assert synth.tree(work / "new") == orig
    assert (journal.read(store) or {}).get("state") != "failed"


def test_pre_intent_guard_through_a_failing_run(store, journal, tmp_path, monkeypatch):
    import shutil

    work = runner.work_dir(store)
    orig = synth.tree(store / "p0")

    def copy_then_fail(store_, opts, plan, work_):
        shutil.copytree(store_ / "p0", work_ / "new")
        raise RuntimeError("copy failed")

    monkeypatch.setattr(runner, "_copy_verify", copy_then_fail)
    result = runner.process_store(store, _opts(journal, tmp_path))
    assert result.action == "failed" and result.reason.startswith("restore failed")
    assert synth.tree(work / "new") == orig
    assert synth.tree(store / "p0") == orig
    assert (journal.read(store) or {}).get("state") != "failed"
    assert _lock_free(store)
