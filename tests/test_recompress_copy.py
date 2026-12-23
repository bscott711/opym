"""The compressed copy of a planned raw `p0`."""

from __future__ import annotations

import json
import os

import numpy as np
import pytest
import zarr

import recompress_synth as synth
from opym.recompress import chunks, copy
from opym.stream.rawmirror import RAW_COMPRESSOR


def _chunk_files(p0):
    return sorted(
        f.relative_to(p0).as_posix()
        for f in p0.rglob("*")
        if f.is_file() and f.name not in (".zarray", ".zattrs")
    )


def _mtimes(p0):
    return {
        f.relative_to(p0).as_posix(): f.stat().st_mtime_ns for f in [p0, *p0.rglob("*")]
    }


def _store(tmp_path, **kw):
    return synth.make_store(tmp_path / "src", **kw) / "p0"


def test_full_store_roundtrip(tmp_path):
    (tmp_path / "src").mkdir()
    p0 = _store(tmp_path)
    (p0 / ".zattrs").write_text('{"k": 1}')
    plan = chunks.plan_array(p0)
    dest = tmp_path / "dest"
    res = copy.copy_array(plan, dest)
    assert res.written == plan.n_chunks and res.kept == 0 and res.bytes_out > 0
    assert np.array_equal(
        zarr.open(str(dest), mode="r")[:], zarr.open(str(p0), mode="r")[:]
    )
    src_doc = json.loads((p0 / ".zarray").read_text())
    dst_doc = json.loads((dest / ".zarray").read_text())
    assert dst_doc.pop("compressor") == RAW_COMPRESSOR.get_config()
    src_doc.pop("compressor")
    assert dst_doc == src_doc
    assert (dest / ".zattrs").read_bytes() == (p0 / ".zattrs").read_bytes()


def test_missing_planes_not_created(tmp_path):
    (tmp_path / "src").mkdir()
    p0 = _store(
        tmp_path, n_t=3, n_z=4, missing=((1, 2), (2, 0), (2, 1), (2, 2), (2, 3))
    )
    plan = chunks.plan_array(p0)
    dest = tmp_path / "dest"
    copy.copy_array(plan, dest)
    assert _chunk_files(dest) == _chunk_files(p0)
    assert len(_chunk_files(dest)) == 7


def test_only_dest_written_and_mtimes_kept(tmp_path):
    (tmp_path / "src").mkdir()
    p0 = _store(tmp_path)
    for i, f in enumerate(sorted(p0.rglob("*"))):
        t = 1_600_000_000_000_000_000 + i * 1_000_000_007
        os.utime(f, ns=(t, t))
    store = p0.parent
    store_mtime = store.stat().st_mtime_ns
    before = _mtimes(p0)
    tree = synth.tree(store)
    dest = tmp_path / "dest"
    copy.copy_array(chunks.plan_array(p0), dest)
    assert store.stat().st_mtime_ns == store_mtime
    assert _mtimes(p0) == before
    after = _mtimes(dest)
    for rel, m in before.items():
        if rel == ".zarray" or rel == ".zattrs" or rel == ".":
            continue
        assert after[rel] == m, rel
    assert after["."] == before["."]
    assert synth.tree(store) == tree
    assert sorted(x.name for x in tmp_path.iterdir()) == ["dest", "src"]


def test_resume_keeps_chunks_and_removes_part(tmp_path):
    (tmp_path / "src").mkdir()
    p0 = _store(tmp_path, n_t=17, n_z=4)
    plan = chunks.plan_array(p0)
    dest = tmp_path / "dest"
    calls = []

    def gate():
        calls.append(1)
        return len(calls) < 2

    with pytest.raises(chunks.Interrupted):
        copy.copy_array(plan, dest, gate=gate)
    assert not (dest / ".zarray").exists()
    assert len(_chunk_files(dest)) == 64
    part = dest / "0" / "0" / "0" / "x.part"
    part.write_bytes(b"junk")
    res = copy.copy_array(plan, dest)
    assert res.kept == 64 and res.written == 4
    assert not part.exists()
    assert (dest / ".zarray").exists()
    assert np.array_equal(
        zarr.open(str(dest), mode="r")[:], synth.read_pixels(p0.parent)
    )


def test_truncated_source_chunk(tmp_path):
    (tmp_path / "src").mkdir()
    p0 = _store(tmp_path)
    plan = chunks.plan_array(p0)
    victim = p0 / plan.chunks[2].rel
    victim.write_bytes(victim.read_bytes()[:-5])
    dest = tmp_path / "dest"
    with pytest.raises(copy.CopyError, match="short read"):
        copy.copy_array(plan, dest)
    assert not (dest / ".zarray").exists()


def test_source_tree_unchanged(tmp_path):
    (tmp_path / "src").mkdir()
    p0 = _store(tmp_path)
    store = p0.parent
    before = synth.tree(store)
    copy.copy_array(chunks.plan_array(p0), tmp_path / "dest")
    assert synth.tree(store) == before


def test_incompressible_roundtrip(tmp_path):
    src = tmp_path / "src"
    src.mkdir()
    p0 = src / "p0"
    arr = zarr.open_array(
        str(p0),
        mode="w",
        shape=(2, 2, 16, 16),
        chunks=(1, 1, 16, 16),
        dtype="uint16",
        compressor=None,
        dimension_separator="/",
    )
    rng = np.random.default_rng(1)
    arr[:] = rng.integers(0, 65536, size=arr.shape, dtype=np.uint16)
    plan = chunks.plan_array(p0)
    dest = tmp_path / "dest"
    copy.copy_array(plan, dest)
    assert np.array_equal(zarr.open(str(dest), mode="r")[:], arr[:])
