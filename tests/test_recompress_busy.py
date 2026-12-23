"""Tests for opym.recompress.busy (read-only busy test and store lock)."""

import os
import time

import pytest

from opym.recompress import busy
from opym.registry import StatusRegistry
from opym.stream import bfill

NOW = 2_000_000_000.0
OLD = NOW - 100_000.0


def _age_tree(root, mtime=OLD):
    for dirpath, dirnames, filenames in os.walk(root):
        for n in dirnames + filenames:
            os.utime(os.path.join(dirpath, n), (mtime, mtime))
    os.utime(root, (mtime, mtime))


@pytest.fixture
def store(tmp_path):
    leaf = tmp_path / "leaf"
    s = leaf / "cell_001_GFP_488.ome.zarr"
    (s / "p0" / "0").mkdir(parents=True)
    (s / "p0" / ".zarray").write_text("{}")
    _age_tree(s)
    return s


def _lock(store, text, mtime):
    p = store / bfill.LOCK_NAME
    p.write_text(text)
    os.utime(p, (mtime, mtime))


def _busy(store, **kw):
    kw.setdefault("now", NOW)
    kw.setdefault("settle_s", 0.0)
    kw.setdefault("registry_path", store.parent / "none.sqlite3")
    return busy.store_busy(store, **kw)


def test_quiet_old_store_is_not_busy(store):
    assert _busy(store, settle_s=900.0) is None


def test_fresh_foreign_lock(store):
    _lock(store, "backfill host pid 1", NOW - 10)
    assert _busy(store) == "under a backfill lock (backfill host pid 1)"


def test_stale_foreign_lock(store):
    _lock(store, "backfill host pid 1", NOW - bfill.LOCK_STALE_S - 1)
    assert _busy(store) == "stale backfill lock (backfill host pid 1)"


def test_own_lock_is_no_reason(store):
    own = busy.lock_owner()
    _lock(store, own, NOW - 1)
    assert _busy(store, own_lock=own) is None


def test_stale_recompress_lock_may_be_taken_over(store):
    _lock(store, busy.OWNER_PREFIX + " h pid 9", NOW - bfill.LOCK_STALE_S - 1)
    assert _busy(store) is None


def test_fresh_recompress_lock_of_another_process(store):
    _lock(store, busy.OWNER_PREFIX + " h pid 9", NOW - 5)
    reason = _busy(store, own_lock=busy.OWNER_PREFIX + " h pid 10")
    assert reason.startswith("under a backfill lock")


@pytest.mark.parametrize("which", ["store", "p0", "t"])
def test_written_inside_settle_window(store, which):
    target = {"store": store, "p0": store / "p0", "t": store / "p0" / "0"}[which]
    os.utime(target, (NOW - 30, NOW - 30))
    reason = _busy(store, settle_s=900.0)
    assert reason == "inside the settle window (written 30 s ago)"


def test_settle_zero_turns_it_off(store):
    os.utime(store / "p0", (NOW - 30, NOW - 30))
    assert _busy(store, settle_s=0.0) is None


def test_settle_env_is_read(store, monkeypatch):
    os.utime(store / "p0", (NOW - 30, NOW - 30))
    monkeypatch.setenv("OPYM_BACKFILL_SETTLE_SECONDS", "10")
    assert busy.settle_seconds() == 10.0
    assert _busy(store, settle_s=None) is None
    monkeypatch.setenv("OPYM_BACKFILL_SETTLE_SECONDS", "100")
    assert _busy(store, settle_s=None).startswith("inside the settle window")
    monkeypatch.delenv("OPYM_BACKFILL_SETTLE_SECONDS")
    assert busy.settle_seconds() == bfill.DEFAULT_SETTLE_S


def _registry(tmp_path, store, *, by_master, stage_status, other=False):
    path = tmp_path / "reg.sqlite3"
    key = str(store.parent / "cell_001")
    if other:
        key = str(store.parent / "cell_999")
    with StatusRegistry(path) as reg:
        reg.register_dataset(
            key,
            root=str(tmp_path),
            leaf_dir=str(store.parent),
            master_file=str(store) if by_master else str(store.parent / "x.ome.tif"),
        )
        reg.start_stage(key, "deskew")
        if stage_status == "pending":
            reg.reset_stage(key, "deskew")
        elif stage_status in ("done", "failed"):
            reg.finish_stage(key, "deskew", status=stage_status)
    return path


@pytest.mark.parametrize("by_master", [True, False])
@pytest.mark.parametrize("status", ["running", "pending"])
def test_registry_stage_in_flight(tmp_path, store, by_master, status):
    path = _registry(tmp_path, store, by_master=by_master, stage_status=status)
    if by_master:
        # keep the key from matching, so only master_file can
        with StatusRegistry(path) as reg:
            reg._conn.execute("UPDATE datasets SET dataset_key=dataset_key||'_z'")
            reg._conn.execute("UPDATE stage_status SET dataset_key=dataset_key||'_z'")
            reg._conn.commit()
    reason = _busy(store, registry_path=path)
    assert reason == f"registry stage in flight (deskew {status})"


@pytest.mark.parametrize("status", ["done", "failed"])
def test_registry_finished_stage_is_no_reason(tmp_path, store, status):
    path = _registry(tmp_path, store, by_master=True, stage_status=status)
    assert _busy(store, registry_path=path) is None


def test_registry_other_dataset_is_no_reason(tmp_path, store):
    path = _registry(
        tmp_path, store, by_master=False, stage_status="running", other=True
    )
    assert _busy(store, registry_path=path) is None


def test_registry_missing_file_is_no_reason(tmp_path, store):
    assert _busy(store, registry_path=tmp_path / "nope.sqlite3") is None


def test_lock_helpers(store):
    owner = "opym-recompress-raw h pid 1"
    busy.take_lock(store, owner)
    lock = store / bfill.LOCK_NAME
    assert lock.read_text() == owner
    os.utime(lock, (OLD, OLD))
    assert busy.refresh_lock(store, owner) is True
    assert lock.stat().st_mtime > time.time() - 60

    lock.write_text("someone else")
    assert busy.refresh_lock(store, owner) is False
    busy.release_lock(store, owner)
    assert lock.read_text() == "someone else"

    lock.unlink()
    assert busy.refresh_lock(store, owner) is False
    busy.release_lock(store, owner)

    busy.take_lock(store, owner)
    busy.release_lock(store, owner)
    assert not lock.exists()


def test_store_busy_writes_nothing(tmp_path, store):
    path = _registry(tmp_path, store, by_master=True, stage_status="done")
    _lock(store, "backfill host pid 1", NOW - 10)

    def snapshot():
        snap = {}
        for root in (store, path.parent):
            for dirpath, dirnames, filenames in os.walk(root):
                for n in dirnames + filenames:
                    p = os.path.join(dirpath, n)
                    if n.endswith(("-wal", "-shm")):
                        continue
                    st = os.stat(p)
                    snap[p] = (
                        st.st_mtime_ns,
                        st.st_size if os.path.isfile(p) else 0,
                    )
        return snap

    before = snapshot()
    _busy(store, registry_path=path, settle_s=900.0)
    assert snapshot() == before
    (store / bfill.LOCK_NAME).unlink()
    before = snapshot()
    _busy(store, registry_path=path, settle_s=900.0)
    assert snapshot() == before
