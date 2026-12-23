"""verify_array: every chunk of both trees read back and compared; never writes."""

from __future__ import annotations

import json
import os

import numpy as np
import pytest
from numcodecs import Blosc

import recompress_synth as synth
from opym.recompress import chunks, verify
from opym.stream.rawmirror import RAW_COMPRESSOR

NY, NX = 8, 6


def _pair(tmp_path, **kw):
    src = synth.make_store(tmp_path / "s", ny=NY, nx=NX, **kw) / "p0"
    dst = (
        synth.make_store(tmp_path / "d", ny=NY, nx=NX, compressor=RAW_COMPRESSOR, **kw)
        / "p0"
    )
    return src, dst


def _fails(src, dst, match=None, **kw):
    with pytest.raises(verify.VerifyFailed, match=match):
        verify.verify_array(src, dst, **kw)


def _edit(p, **fields):
    doc = json.loads((p / ".zarray").read_text())
    doc.update(fields)
    (p / ".zarray").write_text(json.dumps(doc))


def test_identical_copy_passes(tmp_path):
    src, dst = _pair(tmp_path)
    r = verify.verify_array(src, dst)
    assert r.n_chunks == 12
    assert r.bytes_in == 12 * NY * NX * 2
    assert r.bytes_out == sum(f.stat().st_size for f in dst.rglob("0") if f.is_file())
    assert verify.verify_array(src, dst, threads=1).digest == r.digest
    src2, dst2 = _pair(tmp_path / "o", seed=5)
    assert verify.verify_array(src2, dst2).digest != r.digest


def test_one_bit_flipped_in_a_valid_chunk(tmp_path):
    src, dst = _pair(tmp_path)
    f = dst / "1/2/0/0"
    arr = np.frombuffer(RAW_COMPRESSOR.decode(f.read_bytes()), dtype="<u2").copy()
    arr[0] ^= 1
    f.write_bytes(bytes(RAW_COMPRESSOR.encode(arr)))
    _fails(src, dst, "1/2/0/0")


def test_truncated_chunk(tmp_path):
    src, dst = _pair(tmp_path)
    f = dst / "0/1/0/0"
    f.write_bytes(f.read_bytes()[:-9])
    _fails(src, dst, "0/1/0/0")


def test_garbage_chunk(tmp_path):
    src, dst = _pair(tmp_path)
    (dst / "2/3/0/0").write_bytes(b"\x00garbage" * 7)
    _fails(src, dst, "2/3/0/0")


def test_missing_destination_chunk(tmp_path):
    src, dst = _pair(tmp_path)
    (dst / "1/1/0/0").unlink()
    _fails(src, dst, "1/1/0/0")


def test_extra_destination_chunk(tmp_path):
    src, dst = _pair(tmp_path, missing=((2, 3),))
    full = (
        synth.make_store(tmp_path / "f", ny=NY, nx=NX, compressor=RAW_COMPRESSOR) / "p0"
    )
    (dst / "2/3/0").mkdir(parents=True)
    (dst / "2/3/0/0").write_bytes((full / "2/3/0/0").read_bytes())
    _fails(src, dst, "2/3/0/0")


@pytest.mark.parametrize("field,value", [("fill_value", 7), ("dtype", "<u4")])
def test_destination_zarray_differs(tmp_path, field, value):
    src, dst = _pair(tmp_path)
    _edit(dst, **{field: value})
    _fails(src, dst, field)


def test_destination_without_compressor(tmp_path):
    src, dst = _pair(tmp_path)
    _edit(dst, compressor=None)
    _fails(src, dst, "compressor")


def test_other_compressor_config(tmp_path):
    src, dst = _pair(tmp_path)
    _edit(dst, compressor=Blosc(cname="lz4", clevel=1).get_config())
    _fails(src, dst, "compressor")


def test_zattrs_differ(tmp_path):
    src, dst = _pair(tmp_path)
    (src / ".zattrs").write_text('{"a": 1}')
    (dst / ".zattrs").write_text('{"a": 2}')
    _fails(src, dst, "zattrs")


def test_zattrs_only_in_source(tmp_path):
    src, dst = _pair(tmp_path)
    (src / ".zattrs").write_text('{"a": 1}')
    _fails(src, dst, "extra files")


def test_source_chunk_rewritten_after_plan(tmp_path):
    src, dst = _pair(tmp_path)
    plan = chunks.plan_array(src)
    f = src / "0/0/0/0"
    st = f.stat()
    f.write_bytes(f.read_bytes())
    os.utime(f, ns=(st.st_atime_ns, st.st_mtime_ns + 5_000_000_000))
    _fails(src, dst, "source changed since the plan", plan=plan)


def test_new_source_chunk_after_plan(tmp_path):
    src, dst = _pair(tmp_path, missing=((2, 3),))
    plan = chunks.plan_array(src)
    (src / "2/3/0").mkdir(parents=True)
    (src / "2/3/0/0").write_bytes(bytes(NY * NX * 2))
    _fails(src, dst, "source changed since the plan", plan=plan)


def test_zarray_changed_after_plan(tmp_path):
    src, dst = _pair(tmp_path)
    plan = chunks.plan_array(src)
    _edit(src, fill_value=3)
    _fails(src, dst, "source changed since the plan", plan=plan)


def test_with_plan_passes_when_unchanged(tmp_path):
    src, dst = _pair(tmp_path)
    plan = chunks.plan_array(src)
    assert verify.verify_array(src, dst, plan).n_chunks == 12


def test_gate_false_interrupts(tmp_path):
    src, dst = _pair(tmp_path)
    with pytest.raises(chunks.Interrupted):
        verify.verify_array(src, dst, gate=lambda: False)


def test_never_writes(tmp_path):
    src, dst = _pair(tmp_path)

    def snap():
        return (
            synth.tree(src),
            synth.tree(dst),
            sorted((p.as_posix(), p.stat().st_mtime_ns) for p in tmp_path.rglob("*")),
        )

    before = snap()
    verify.verify_array(src, dst)
    assert snap() == before
    (dst / "1/1/0/0").write_bytes(b"x")
    before = snap()
    _fails(src, dst)
    assert snap() == before
