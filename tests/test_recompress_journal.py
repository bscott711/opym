"""Journal: durable per-store state records."""

from __future__ import annotations

import os

import pytest

from opym.recompress.journal import Journal, JournalError


def test_write_read_and_merge(tmp_path):
    j = Journal(tmp_path / "j")
    store = tmp_path / "a" / "s.ome.zarr"
    assert j.read(store) is None
    first = j.write(store, "copying", "start", n_chunks=3, mtimes={"p0": 1})
    assert j.read(store) == first
    second = j.write(store, "verified", "ok", digest="abc")
    assert second["created_at"] == first["created_at"]
    assert second["updated_at"] >= first["updated_at"]
    assert second["n_chunks"] == 3 and second["digest"] == "abc"
    assert second["mtimes"] == {"p0": 1}
    assert second["state"] == "verified"
    assert [e["state"] for e in second["events"]] == ["copying", "verified"]
    assert second["events"][1]["note"] == "ok"
    assert j.read(store) == second


def test_unknown_state_leaves_file_unchanged(tmp_path):
    j = Journal(tmp_path / "j")
    store = tmp_path / "s.ome.zarr"
    j.write(store, "copying")
    before = j.path_for(store).read_bytes()
    with pytest.raises(ValueError):
        j.write(store, "bogus")
    assert j.path_for(store).read_bytes() == before


def test_same_name_different_folders(tmp_path):
    j = Journal(tmp_path / "j")
    a = tmp_path / "x" / "s.ome.zarr"
    b = tmp_path / "y" / "s.ome.zarr"
    assert j.path_for(a) != j.path_for(b)
    j.write(a, "copying")
    j.write(b, "done")
    assert j.read(a)["state"] == "copying"
    assert j.read(b)["state"] == "done"
    assert sorted(r["store"] for r in j.records()) == sorted([str(a), str(b)])


def test_bad_records_raise(tmp_path):
    j = Journal(tmp_path / "j")
    store = tmp_path / "s.ome.zarr"
    j.write(store, "copying")
    path = j.path_for(store)
    good = path.read_text()

    path.write_text(good[: len(good) // 2])
    with pytest.raises(JournalError):
        j.read(store)

    path.write_text(good.replace('"format": 1', '"format": 2'))
    with pytest.raises(JournalError):
        j.read(store)

    path.write_text(good.replace(str(store), str(tmp_path / "other.ome.zarr")))
    with pytest.raises(JournalError):
        j.read(store)


def test_failed_replace_keeps_previous_record(tmp_path, monkeypatch):
    j = Journal(tmp_path / "j")
    store = tmp_path / "s.ome.zarr"
    first = j.write(store, "copying")

    def boom(*a, **k):
        raise OSError("replace failed")

    monkeypatch.setattr(os, "replace", boom)
    with pytest.raises(OSError):
        j.write(store, "verified")
    monkeypatch.undo()
    assert j.read(store) == first


def test_create_false_on_missing_directory(tmp_path):
    d = tmp_path / "missing"
    j = Journal(d, create=False)
    store = tmp_path / "s.ome.zarr"
    assert not d.exists()
    assert j.read(store) is None
    assert j.records() == []
    with pytest.raises(JournalError):
        j.write(store, "copying")
    assert not d.exists()


def test_nothing_written_outside_journal_directory(tmp_path):
    root = tmp_path / "root"
    root.mkdir()
    jdir = root / "j"
    store = root / "data" / "s.ome.zarr"
    store.mkdir(parents=True)
    j = Journal(jdir)
    j.write(store, "copying")
    j.write(store, "done")
    assert sorted(p.name for p in root.iterdir()) == ["data", "j"]
    assert list(store.parent.iterdir()) == [store]
    assert list(store.iterdir()) == []
    assert [p.name for p in jdir.iterdir()] == [j.path_for(store).name]
