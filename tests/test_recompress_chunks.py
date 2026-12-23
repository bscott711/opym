"""The read-only plan of a raw `p0` and its refusal reasons."""

from __future__ import annotations

import json
import os

import numcodecs
import pytest

import recompress_synth as synth
from opym.recompress import chunks

NY, NX = 8, 6
CHUNK = NY * NX * 2


def _p0(tmp_path, **kw):
    return synth.make_store(tmp_path, ny=NY, nx=NX, **kw) / "p0"


def _edit_zarray(p0, **fields):
    doc = json.loads((p0 / ".zarray").read_text())
    doc.update(fields)
    (p0 / ".zarray").write_text(json.dumps(doc))


def _reason(p0) -> str:
    with pytest.raises(chunks.Refused) as e:
        chunks.plan_array(p0)
    return e.value.reason


def test_plan_of_a_full_store(tmp_path):
    p0 = _p0(tmp_path, n_t=12, n_z=3)
    plan = chunks.plan_array(p0)
    assert plan.n_chunks == 36
    assert plan.nbytes == 36 * CHUNK
    assert plan.chunk_nbytes == CHUNK and plan.dtype == "<u2"
    rels = [c.rel for c in plan.chunks]
    assert rels == [f"{t}/{z}/0/0" for t in range(12) for z in range(3)]
    assert rels.index("10/0/0/0") == rels.index("9/2/0/0") + 1
    names = {d for d, _ in plan.dirs}
    expect = {""}
    for t in range(12):
        expect |= (
            {str(t)} | {f"{t}/{z}" for z in range(3)} | {f"{t}/{z}/0" for z in range(3)}
        )
    assert names == expect
    assert plan.extra_files == (".zattrs",) or plan.extra_files == ()
    assert plan.zarray_bytes == (p0 / ".zarray").read_bytes()


def test_partial_last_timepoint_lists_exactly_the_files_present(tmp_path):
    p0 = _p0(tmp_path, n_t=3, n_z=4, missing=((2, 2), (2, 3)))
    plan = chunks.plan_array(p0)
    assert [c.rel for c in plan.chunks] == [
        f"{t}/{z}/0/0"
        for t in range(3)
        for z in range(4)
        if (t, z) not in ((2, 2), (2, 3))
    ]


def test_store_that_stopped_early_lists_exactly_the_files_present(tmp_path):
    gone = tuple((t, z) for t in (1, 2) for z in range(4))
    plan = chunks.plan_array(_p0(tmp_path, missing=gone))
    assert [c.rel for c in plan.chunks] == [f"0/{z}/0/0" for z in range(4)]
    assert {d for d, _ in plan.dirs} == {"", "0"} | {f"0/{z}" for z in range(4)} | {
        f"0/{z}/0" for z in range(4)
    }


def test_refuse_no_zarray(tmp_path):
    p0 = _p0(tmp_path)
    (p0 / ".zarray").unlink()
    assert _reason(p0) == "unexpected layout: no p0/.zarray"


def test_refuse_compressed(tmp_path):
    p0 = _p0(tmp_path, compressor=numcodecs.Blosc(cname="zstd", clevel=1))
    assert _reason(p0) == "already compressed"


def test_refuse_filters(tmp_path):
    p0 = _p0(tmp_path)
    _edit_zarray(p0, filters=[{"id": "delta", "dtype": "<u2"}])
    assert _reason(p0) == "filters present"


def test_refuse_dot_separator(tmp_path):
    p0 = _p0(tmp_path)
    _edit_zarray(p0, dimension_separator=".")
    assert _reason(p0).startswith("unexpected layout: dimension_separator")


def test_refuse_5d(tmp_path):
    p0 = _p0(tmp_path)
    _edit_zarray(p0, shape=[1, 3, 4, NY, NX], chunks=[1, 1, 1, NY, NX])
    assert _reason(p0).startswith("unexpected layout: shape")


def test_refuse_wrong_chunks(tmp_path):
    p0 = _p0(tmp_path)
    _edit_zarray(p0, chunks=[1, 2, NY, NX])
    assert _reason(p0).startswith("unexpected layout: chunks")


def test_refuse_f_order(tmp_path):
    p0 = _p0(tmp_path)
    _edit_zarray(p0, order="F")
    assert _reason(p0).startswith("unexpected layout: order")


def test_refuse_symlinked_chunk(tmp_path):
    p0 = _p0(tmp_path)
    real = tmp_path / "elsewhere"
    (p0 / "1/1/0/0").rename(real)
    (p0 / "1/1/0/0").symlink_to(real)
    assert _reason(p0) == "unexpected layout: symlink: 1/1/0/0"


def test_refuse_symlinked_p0(tmp_path):
    p0 = _p0(tmp_path)
    moved = tmp_path / "p0_real"
    p0.rename(moved)
    p0.symlink_to(moved)
    assert _reason(p0).startswith("unexpected layout: symlink")


def test_refuse_stray_file(tmp_path):
    p0 = _p0(tmp_path)
    (p0 / "1/0/0/0.partial").write_bytes(b"x")
    assert _reason(p0) == "unexpected layout: unexpected file: 1/0/0/0.partial"


def test_refuse_truncated_chunk(tmp_path):
    p0 = _p0(tmp_path)
    with open(p0 / "2/1/0/0", "r+b") as f:
        f.truncate(CHUNK - 1)
    assert (
        _reason(p0) == "unexpected layout: chunk file of the wrong byte size: 2/1/0/0"
    )


def test_refuse_chunk_index_beyond_shape(tmp_path):
    p0 = _p0(tmp_path, n_t=3)
    (p0 / "7/0/0").mkdir(parents=True)
    (p0 / "7/0/0/0").write_bytes(bytes(CHUNK))
    assert _reason(p0) == "unexpected layout: chunk index outside the shape: 7/0/0/0"


def test_refuse_no_chunk_files(tmp_path):
    p0 = _p0(tmp_path, n_t=2, n_z=2, missing=((0, 0), (0, 1), (1, 0), (1, 1)))
    assert _reason(p0) == "no chunk files"


def test_plan_array_changes_nothing(tmp_path):
    p0 = _p0(tmp_path, missing=((1, 1),))
    paths = [p0, *p0.rglob("*")]

    def snap():
        return {p: (p.stat().st_mtime_ns, p.stat().st_size) for p in paths}

    # give files distinct old mtimes so a rewrite would show
    for i, p in enumerate(paths):
        os.utime(p, ns=(10**9 * (i + 1),) * 2)
    before_stat, before_bytes = snap(), synth.tree(p0)
    chunks.plan_array(p0)
    assert snap() == before_stat
    assert synth.tree(p0) == before_bytes
