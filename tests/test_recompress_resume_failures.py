"""process_store, resume path: no redo, kills mid-removal, corrupt copies, journal control, unclear disk."""

from __future__ import annotations

import os
import shutil
from pathlib import Path

import numpy as np
import pytest

import recompress_synth as synth
from opym.recompress import copy as rcopy
from opym.recompress import fsops, reconcile, runner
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
    kw.setdefault("registry_path", tmp_path / "none.sqlite3")
    return runner.Options(journal=journal, **kw)


def _crash_at(point):
    def fault(p):
        if p == point:
            raise Crash(p)

    return fault


def _chunks(directory: Path) -> list[Path]:
    return sorted(f for f in directory.rglob("*") if f.is_file() and f.name[0] != ".")


def _half_remover(orig, exc):
    """A `remove_tree` that deletes half of the chunk files of the tree and then raises `exc`."""

    def wrapper(path, *args, **kwargs):
        files = _chunks(Path(path))
        for f in files[: len(files) // 2]:
            f.unlink()
        raise exc

    return wrapper


@pytest.mark.parametrize("point", ["swapped", "removing", "removed"])
@pytest.mark.parametrize("method,old_at", METHODS)
def test_rerun_encodes_nothing_and_removes_once(
    point, method, old_at, store, journal, tmp_path, monkeypatch
):
    encoded: list[int] = []
    removals: list[tuple[Path, bool]] = []
    orig_encode, orig_remove = rcopy.encode_chunk, fsops.remove_tree

    def counting_encode(*args, **kwargs):
        encoded.append(1)
        return orig_encode(*args, **kwargs)

    def counting_remove(path, *args, **kwargs):
        removals.append((Path(path), Path(path).exists()))
        return orig_remove(path, *args, **kwargs)

    monkeypatch.setattr(rcopy, "encode_chunk", counting_encode)
    monkeypatch.setattr(fsops, "remove_tree", counting_remove)
    work = runner.work_dir(store)

    with pytest.raises(Crash):
        runner.process_store(
            store, _opts(journal, tmp_path, exchange=method, fault=_crash_at(point))
        )
    assert len(encoded) == 3 * 4
    encoded.clear()
    crash_calls = len(removals)

    result = runner.process_store(store, _opts(journal, tmp_path, exchange=method))

    assert result.action == "recompressed"
    assert encoded == []
    assert all(path == work / old_at for path, _ in removals)
    assert (
        sum(existed for _, existed in removals) == 1
    )  # the old directory is removed exactly once
    if point == "removed":
        assert crash_calls == 1
        assert (
            len(removals) == 2 and removals[1][1] is False
        )  # the rerun removes nothing that exists
    assert not work.exists()
    assert journal.read(store)["state"] == "done"


@pytest.mark.parametrize("method,old_at", METHODS)
def test_kill_in_the_middle_of_the_removal(
    method, old_at, store, journal, tmp_path, monkeypatch
):
    pixels = synth.read_pixels(store)
    n_chunks = len(_chunks(store / "p0"))
    work = runner.work_dir(store)
    monkeypatch.setattr(
        fsops, "remove_tree", _half_remover(fsops.remove_tree, Crash("mid-removal"))
    )

    with pytest.raises(Crash):
        runner.process_store(store, _opts(journal, tmp_path, exchange=method))

    assert journal.read(store)["state"] == "removing"
    assert 0 < len(_chunks(work / old_at)) < n_chunks
    monkeypatch.undo()

    result = runner.process_store(store, _opts(journal, tmp_path, exchange=method))

    assert result.action == "recompressed"
    assert reconcile.codec(store / "p0") == "blosc"
    assert np.array_equal(synth.read_pixels(store), pixels)
    assert len(_chunks(store / "p0")) == n_chunks
    assert not work.exists()
    assert journal.read(store)["state"] == "done"


def test_finish_pair_with_corrupt_new_restores_the_original(store, journal, tmp_path):
    original_tree = synth.tree(store / "p0")
    work = runner.work_dir(store)
    with pytest.raises(Crash):
        runner.process_store(
            store, _opts(journal, tmp_path, exchange=PAIR, fault=_crash_at("pair-mid"))
        )
    assert not (store / "p0").exists()
    _chunks(work / "new")[0].write_bytes(b"garbage")

    result = runner.process_store(store, _opts(journal, tmp_path, exchange=PAIR))

    assert result.action == "failed"
    assert synth.tree(store / "p0") == original_tree
    assert not work.exists()
    assert journal.read(store)["state"] == "failed"
    assert not (store / bfill.LOCK_NAME).exists()


def test_oserror_from_the_rename_in_finish_pair_then_rerun(
    store, journal, tmp_path, monkeypatch
):
    pixels = synth.read_pixels(store)
    original_tree = synth.tree(store / "p0")
    work = runner.work_dir(store)
    with pytest.raises(Crash):
        runner.process_store(
            store, _opts(journal, tmp_path, exchange=PAIR, fault=_crash_at("pair-mid"))
        )

    real_rename, fired = os.rename, []

    def flaky_rename(src, dst, *args, **kwargs):
        if not fired and Path(src) == work / "new":
            fired.append(1)
            raise OSError(5, "injected rename error")
        return real_rename(src, dst, *args, **kwargs)

    monkeypatch.setattr(os, "rename", flaky_rename)
    result = runner.process_store(store, _opts(journal, tmp_path, exchange=PAIR))
    monkeypatch.undo()

    assert fired == [1]
    assert result.action == "failed"
    state = journal.read(store)["state"]
    assert state in ("failed", "swapping")
    if state == "failed":
        assert synth.tree(store / "p0") == original_tree
        assert not work.exists()

    # a `failed` record is retried only with retry_failed (D01 inspect_store); `swapping` needs no option
    result = runner.process_store(
        store, _opts(journal, tmp_path, exchange=PAIR, retry_failed=state == "failed")
    )

    assert result.action == "recompressed"
    assert reconcile.codec(store / "p0") == "blosc"
    assert np.array_equal(synth.read_pixels(store), pixels)
    assert not work.exists()
    assert journal.read(store)["state"] == "done"


@pytest.mark.parametrize("method,old_at", METHODS)
def test_after_swap_with_corrupt_p0_restores_the_original(
    method, old_at, store, journal, tmp_path
):
    original_tree = synth.tree(store / "p0")
    work = runner.work_dir(store)
    with pytest.raises(Crash):
        runner.process_store(
            store, _opts(journal, tmp_path, exchange=method, fault=_crash_at("swapped"))
        )
    assert journal.read(store)["state"] == "swapped"
    _chunks(store / "p0")[0].write_bytes(b"garbage")

    result = runner.process_store(store, _opts(journal, tmp_path, exchange=method))

    assert result.action == "failed"
    assert synth.tree(store / "p0") == original_tree
    assert not work.exists()
    assert journal.read(store)["state"] == "failed"
    assert not (store / bfill.LOCK_NAME).exists()


@pytest.mark.parametrize("method,old_at", METHODS)
def test_exception_during_removal_never_restores(
    method, old_at, store, journal, tmp_path, monkeypatch
):
    pixels = synth.read_pixels(store)
    n_chunks = len(_chunks(store / "p0"))
    work = runner.work_dir(store)
    exchanges: list[int] = []
    renames: list[int] = []
    real_rename = os.rename

    def counting_exchange(a, b):
        exchanges.append(1)
        return method(a, b)

    def counting_rename(*args, **kwargs):
        renames.append(1)
        return real_rename(*args, **kwargs)

    seen: dict = {}
    half = _half_remover(fsops.remove_tree, OSError(5, "injected removal error"))

    def remove_and_note(path, *args, **kwargs):
        seen["counts"] = (len(exchanges), len(renames))
        return half(path, *args, **kwargs)

    monkeypatch.setattr(os, "rename", counting_rename)
    monkeypatch.setattr(fsops, "remove_tree", remove_and_note)

    result = runner.process_store(
        store, _opts(journal, tmp_path, exchange=counting_exchange)
    )

    assert result.action == "failed"
    assert "rerun to finish" in result.reason
    assert (len(exchanges), len(renames)) == seen[
        "counts"
    ]  # nothing moved after the error
    assert reconcile.codec(store / "p0") == "blosc"
    assert np.array_equal(synth.read_pixels(store), pixels)
    assert len(_chunks(store / "p0")) == n_chunks
    assert journal.read(store)["state"] == "removing"
    assert work.exists()
    monkeypatch.undo()

    result = runner.process_store(store, _opts(journal, tmp_path, exchange=method))

    assert result.action == "recompressed"
    assert not work.exists()
    assert journal.read(store)["state"] == "done"
    assert np.array_equal(synth.read_pixels(store), pixels)


@pytest.mark.parametrize(
    "point,reason",
    [
        # D01 inspect_store checks "p0 missing and no record" before reconcile, so a store killed between
        # the two renames is skipped as "no p0"; `verified` leaves p0 in place and reaches reconcile.
        ("pair-mid", "unexpected layout: no p0"),
        ("verified", "work directory without a journal record"),
    ],
)
def test_without_the_journal_nothing_is_recovered(
    point, reason, store, journal, tmp_path, monkeypatch
):
    work = runner.work_dir(store)
    with monkeypatch.context() as m:
        m.setattr(Journal, "write", lambda self, *args, **kwargs: {})
        with pytest.raises(Crash):
            runner.process_store(
                store, _opts(journal, tmp_path, exchange=PAIR, fault=_crash_at(point))
            )
    assert journal.read(store) is None
    p0_present = (store / "p0").exists()
    work_before = synth.tree(work)

    result = runner.process_store(store, _opts(journal, tmp_path, exchange=PAIR))

    assert result.action == "skipped"
    assert result.reason == reason
    assert (store / "p0").exists() == p0_present
    assert p0_present == (point != "pair-mid")
    assert synth.tree(work) == work_before  # nothing removed
    assert journal.read(store) is None


@pytest.mark.parametrize(
    "point,method,reason",
    [
        ("swapping", EXCHANGE, "exchange intent"),
        ("pair-mid", PAIR, "pair intent"),
    ],
)
def test_unclear_disk_state_is_skipped_untouched(
    point, method, reason, store, journal, leaf, tmp_path
):
    with pytest.raises(Crash):
        runner.process_store(
            store, _opts(journal, tmp_path, exchange=method, fault=_crash_at(point))
        )
    assert journal.read(store)["state"] == "swapping"
    shutil.rmtree(runner.work_dir(store) / "new")
    before_tree = synth.tree(leaf)
    before_dirs = sorted(
        str(d.relative_to(leaf)) for d in leaf.rglob("*") if d.is_dir()
    )
    before_record = journal.read(store)

    result = runner.process_store(store, _opts(journal, tmp_path, exchange=method))

    assert result.action == "skipped"
    assert result.reason.startswith(reason)
    assert synth.tree(leaf) == before_tree
    assert (
        sorted(str(d.relative_to(leaf)) for d in leaf.rglob("*") if d.is_dir())
        == before_dirs
    )
    assert journal.read(store) == before_record
