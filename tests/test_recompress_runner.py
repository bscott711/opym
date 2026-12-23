"""inspect_store: the read-only decision per store; nothing is written."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

import recompress_synth as synth
from opym.recompress import runner
from opym.recompress.journal import Journal
from opym.registry import StatusRegistry
from opym.stream import bfill
from opym.stream.rawmirror import RAW_COMPRESSOR

OLD = 1_600_000_000


def _age(root: Path) -> None:
    for dirpath, dirnames, filenames in os.walk(root):
        for n in dirnames + filenames:
            os.utime(os.path.join(dirpath, n), (OLD, OLD), follow_symlinks=False)
    os.utime(root, (OLD, OLD))


def _snapshot(root: Path) -> dict:
    out = {}
    for f in [root, *sorted(root.rglob("*"))]:
        st = f.lstat()
        data = f.read_bytes() if f.is_file() and not f.is_symlink() else None
        out[str(f)] = (st.st_mtime_ns, st.st_size, data)
    return out


@pytest.fixture
def leaf(tmp_path):
    d = tmp_path / "leaf"
    d.mkdir()
    return d


@pytest.fixture
def store(leaf):
    s = synth.make_store(leaf)
    _age(s)
    return s


@pytest.fixture
def journal(tmp_path):
    return Journal(tmp_path / "journal")


def _opts(journal, tmp_path, **kw):
    kw.setdefault("settle_s", 0.0)
    kw.setdefault("registry_path", tmp_path / "none.sqlite3")
    return runner.Options(journal=journal, **kw)


def _edit_zarray(store, **fields):
    p = store / "p0" / ".zarray"
    doc = json.loads(p.read_text())
    doc.update(fields)
    p.write_text(json.dumps(doc))
    os.utime(p, (OLD, OLD))


def _registry(tmp_path, store, status):
    path = tmp_path / "reg.sqlite3"
    key = str(store.parent / "cell_001")
    with StatusRegistry(path) as reg:
        reg.register_dataset(
            key, root=str(tmp_path), leaf_dir=str(store.parent), master_file=str(store)
        )
        reg.start_stage(key, "deskew")
        if status != "running":
            reg.finish_stage(key, "deskew", status=status)
    return path


def _inspect_skip(store, opts, reason):
    before = _snapshot(store.parent)
    result, plan = runner.inspect_store(store, opts)
    assert (result.action, result.reason, plan) == ("skipped", reason, None)
    assert _snapshot(store.parent) == before


def test_work_dir(store):
    assert runner.work_dir(store) == store.parent / f".{store.name}.recompress"


def test_skip_zmetadata(store, journal, tmp_path):
    (store / ".zmetadata").write_text("{}")
    _inspect_skip(
        store,
        _opts(journal, tmp_path),
        "unexpected layout: consolidated metadata (.zmetadata)",
    )


def test_skip_already_compressed(leaf, journal, tmp_path):
    s = synth.make_store(leaf, compressor=RAW_COMPRESSOR)
    _age(s)
    _inspect_skip(s, _opts(journal, tmp_path), "already compressed")


def test_skip_filters(store, journal, tmp_path):
    _edit_zarray(store, filters=[{"id": "delta", "dtype": "<u2"}])
    _inspect_skip(store, _opts(journal, tmp_path), "filters present")


def test_skip_dot_separator(store, journal, tmp_path):
    _edit_zarray(store, dimension_separator=".")
    result, plan = runner.inspect_store(store, _opts(journal, tmp_path))
    assert result.action == "skipped"
    assert result.reason.startswith("unexpected layout: ")
    assert plan is None


def test_skip_symlinked_p0(store, journal, tmp_path):
    real = tmp_path / "elsewhere"
    (store / "p0").rename(real)
    (store / "p0").symlink_to(real)
    _inspect_skip(store, _opts(journal, tmp_path), "unexpected layout: p0 is a symlink")


def test_skip_missing_p0(store, journal, tmp_path):
    (store / "p0").rename(tmp_path / "gone")
    _inspect_skip(store, _opts(journal, tmp_path), "unexpected layout: no p0")


def test_skip_inside_settle_window(leaf, journal, tmp_path):
    s = synth.make_store(leaf)
    opts = _opts(journal, tmp_path, settle_s=900.0)
    before = _snapshot(leaf)
    result, plan = runner.inspect_store(s, opts)
    assert result.action == "skipped"
    assert result.reason.startswith("inside the settle window")
    assert plan is None
    assert _snapshot(leaf).keys() == before.keys()


def test_skip_foreign_lock(store, journal, tmp_path):
    lock = store / bfill.LOCK_NAME
    lock.write_text("backfill host pid 1")
    _age(store)
    os.utime(lock, None)
    _inspect_skip(
        store, _opts(journal, tmp_path), "under a backfill lock (backfill host pid 1)"
    )


def test_skip_registry_running(store, journal, tmp_path):
    path = _registry(tmp_path, store, "running")
    opts = _opts(journal, tmp_path, registry_path=path)
    _inspect_skip(store, opts, "registry stage in flight (deskew running)")


def test_skip_once_reason(store, journal, tmp_path):
    seen = []

    def once(s):
        seen.append(s)
        return "once roll: queued"

    _inspect_skip(store, _opts(journal, tmp_path, once=once), "once roll: queued")
    assert seen == [store]


def test_skip_journal_done(store, journal, tmp_path):
    journal.write(store, "done")
    _inspect_skip(store, _opts(journal, tmp_path), "already recompressed (journal)")


def test_skip_journal_failed_without_retry(store, journal, tmp_path):
    journal.write(store, "failed", error="boom")
    _inspect_skip(store, _opts(journal, tmp_path), "failed earlier: boom")


def test_skip_work_dir_without_record(store, journal, tmp_path):
    runner.work_dir(store).mkdir()
    _inspect_skip(
        store, _opts(journal, tmp_path), "work directory without a journal record"
    )


def test_skip_work_dir_without_record_no_journal(store, tmp_path):
    runner.work_dir(store).mkdir()
    _inspect_skip(
        store, _opts(None, tmp_path), "work directory without a journal record"
    )


@pytest.mark.parametrize("use_journal", [True, False])
def test_would_recompress_writes_nothing(store, journal, tmp_path, use_journal):
    before = _snapshot(store.parent)
    opts = _opts(journal if use_journal else None, tmp_path)
    result, plan = runner.inspect_store(store, opts)
    assert result.action == "would recompress"
    assert result.n_chunks == 12 == plan.n_chunks
    assert result.bytes_before == 12 * 8 * 6 * 2
    assert plan is not None
    assert _snapshot(store.parent) == before
    assert not (tmp_path / "journal").exists() or not list(
        (tmp_path / "journal").glob("*.json")
    )


def test_would_resume_copying(store, journal, tmp_path):
    work = runner.work_dir(store)
    (work / "new").mkdir(parents=True)
    journal.write(store, "copying", n_chunks=12, bytes_before=1152)
    before = _snapshot(store.parent)
    result, plan = runner.inspect_store(store, _opts(journal, tmp_path))
    assert (result.action, result.state, plan) == ("would resume", "copying", None)
    assert (result.n_chunks, result.bytes_before) == (12, 1152)
    assert _snapshot(store.parent) == before


def test_unclear_record_is_skipped_with_reconcile_reason(leaf, journal, tmp_path):
    s = synth.make_store(leaf, compressor=RAW_COMPRESSOR)
    _age(s)
    journal.write(s, "copying")
    _inspect_skip(s, _opts(journal, tmp_path), "copying record but p0 is blosc")


def test_failed_with_retry_and_no_work_dir_would_recompress(store, journal, tmp_path):
    journal.write(store, "failed", error="boom")
    opts = _opts(journal, tmp_path, retry_failed=True)
    result, plan = runner.inspect_store(store, opts)
    assert result.action == "would recompress"
    assert plan is not None
