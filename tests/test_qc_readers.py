"""opym.stream.live_status QC readers: the latest verdict and the log tail,
against real records kept in tests/fixtures/qc."""

from __future__ import annotations

import builtins
import dataclasses
import json
import os
import shutil
import time
from pathlib import Path

import pytest

from opym.stream import live, live_status
from opym.stream.live_status import (
    QC_VERDICTS,
    QCVerdict,
    qc_dir_for_leaf,
    read_qc_latest,
    read_qc_tail,
)

FIX = Path(__file__).parent / "fixtures" / "qc"


def _latest(tmp_path: Path, fixture: str) -> Path:
    d = tmp_path / "qc"
    d.mkdir(exist_ok=True)
    shutil.copyfile(FIX / fixture, d / "qc_latest.json")
    return d


def _log(tmp_path: Path, text: str | bytes | None = None) -> Path:
    d = tmp_path / "qc"
    d.mkdir(exist_ok=True)
    if text is None:
        shutil.copyfile(FIX / "live_qc_tail.jsonl", d / "live_qc.jsonl")
    elif isinstance(text, bytes):
        (d / "live_qc.jsonl").write_bytes(text)
    else:
        (d / "live_qc.jsonl").write_text(text)
    return d


@pytest.mark.parametrize(
    ("fixture", "verdict", "stage", "flags", "advice0", "t", "seq"),
    [
        ("qc_latest_ok.json", "ok", "dsr", (), None, 0, 2),
        (
            "qc_latest_warn.json",
            "warn",
            "dsr",
            ("bleaching_Electra_405nm",),
            "Electra_405nm: signal 76% of start",
            None,
            None,
        ),
        (
            "qc_latest_act.json",
            "act",
            "dsr",
            ("clipped_scan_high",),
            "Cell cut off at the end of the scan",
            49,
            100,
        ),
        ("qc_latest_no_cell.json", "no_cell", "dsr", ("no_cell",), None, 0, 2),
        (
            "qc_latest_raw_act.json",
            "act",
            "raw",
            ("clipped_scan_low",),
            None,
            66,
            67,
        ),
    ],
)
def test_real_latest_files(tmp_path, fixture, verdict, stage, flags, advice0, t, seq):
    d = _latest(tmp_path, fixture)
    v = read_qc_latest(d)
    assert v is not None
    assert (v.verdict, v.stage, v.flags) == (verdict, stage, flags)
    assert v.verdict in QC_VERDICTS
    if advice0 is None:
        if fixture != "qc_latest_raw_act.json":
            assert v.advice == ()
    else:
        assert len(v.advice) == 1
        assert v.advice[0].startswith(advice0)
    if t is not None:
        assert (v.t, v.seq) == (t, seq)
    assert isinstance(v.session_id, str) and v.session_id
    assert isinstance(v.base_name, str) and v.base_name
    assert v.time == (d / "qc_latest.json").stat().st_mtime


def test_missing(tmp_path):
    empty = tmp_path / "empty"
    empty.mkdir()
    for d in (empty, tmp_path / "nope"):
        assert read_qc_latest(d) is None
        assert read_qc_tail(d) == []


_ACT = (FIX / "qc_latest_act.json").read_text()


@pytest.mark.parametrize(
    "content",
    [
        "",
        "{",
        _ACT[: len(_ACT) // 2],
        "[]",
        "null",
        '{"stage": "session", "seq": 0}',
        '{"stage": "dsr"}',
        '{"stage": "dsr", "verdict": 3}',
        b"\xff\xfe",
    ],
)
def test_invalid_latest(tmp_path, content):
    d = tmp_path / "qc"
    d.mkdir()
    p = d / "qc_latest.json"
    if isinstance(content, bytes):
        p.write_bytes(content)
    else:
        p.write_text(content)
    assert read_qc_latest(d) is None


def test_stale_file_is_not_none(tmp_path):
    d = _latest(tmp_path, "qc_latest_ok.json")
    old = time.time() - 30 * 86400
    os.utime(d / "qc_latest.json", (old, old))
    v = read_qc_latest(d)
    assert v is not None
    assert v.verdict == "ok"
    assert v.time == old


def test_unknown_extra_fields_ignored(tmp_path):
    d = _latest(tmp_path, "qc_latest_act.json")
    base = read_qc_latest(d)
    rec = json.loads(_ACT)
    rec["new_field"] = {"a": 1}
    rec["advice"][0]["extra"] = "x"
    p = d / "qc_latest.json"
    mtime = p.stat().st_mtime
    p.write_text(json.dumps(rec))
    os.utime(p, (mtime, mtime))
    assert read_qc_latest(d) == base

    rec["flags"] = ["clipped_scan_high", 7]
    rec["t"] = True
    p.write_text(json.dumps(rec))
    v = read_qc_latest(d)
    assert v is not None
    assert v.flags == ("clipped_scan_high",)
    assert v.t is None


EXPECT_FLAGS = {13: ("exit_soon_depth_low",), 14: ("exit_soon_depth_low",)}


def _check_tail_full(recs):
    assert [r.seq for r in recs] == list(range(9, 21))
    assert [r.t for r in recs] == [4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9]
    assert [r.stage for r in recs] == ["raw", "dsr"] * 6
    for r in recs:
        assert r.time is None
        if r.seq in EXPECT_FLAGS:
            assert r.verdict == "warn"
            assert r.flags == EXPECT_FLAGS[r.seq]
            assert len(r.advice) == 1
            assert r.advice[0].startswith("Cell moving toward the top of the ROI")
        else:
            assert r.verdict == "ok"


def test_tail_real_log(tmp_path):
    d = _log(tmp_path)
    _check_tail_full(read_qc_tail(d))
    assert [r.seq for r in read_qc_tail(d, 3)] == [18, 19, 20]
    assert read_qc_tail(d, 0) == []


def test_tail_edge_cases(tmp_path):
    lines = (FIX / "live_qc_tail.jsonl").read_text().splitlines()
    session, v1, v2 = lines[0], lines[1], lines[2]
    d = _log(tmp_path, "\n".join([session, v1, v2]) + "\n" + v2[: len(v2) // 2])
    assert [r.seq for r in read_qc_tail(d)] == [9, 10]
    d = _log(tmp_path, "\n".join([session, v1, "garbage{", "", v2]) + "\n")
    assert [r.seq for r in read_qc_tail(d)] == [9, 10]
    assert [r.seq for r in read_qc_tail(d, 1)] == [10]
    d = _log(tmp_path, session + "\n")
    assert read_qc_tail(d) == []
    d = _log(tmp_path, b"")
    assert read_qc_tail(d) == []


def test_tail_block_boundaries(tmp_path, monkeypatch):
    d = _log(tmp_path)
    monkeypatch.setattr(live_status, "QC_TAIL_BLOCK", 256)
    _check_tail_full(read_qc_tail(d))
    _check_tail_full(read_qc_tail(d, 12))
    _check_tail_full(read_qc_tail(d, 50))
    assert [r.seq for r in read_qc_tail(d, 1)] == [20]
    assert [r.seq for r in read_qc_tail(d, 3)] == [18, 19, 20]


def test_tail_does_not_read_whole_file(tmp_path, monkeypatch):
    lines = (FIX / "live_qc_tail.jsonl").read_text().splitlines()[1:]
    text = "\n".join(lines) + "\n"
    big = text * (1_100_000 // len(text) + 1)
    d = _log(tmp_path, big)
    assert (d / "live_qc.jsonl").stat().st_size > 1_000_000

    total = [0]
    real_open = builtins.open

    class Proxy:
        def __init__(self, f):
            self._f = f

        def read(self, *a):
            data = self._f.read(*a)
            total[0] += len(data)
            return data

        def __getattr__(self, name):
            return getattr(self._f, name)

        def __enter__(self):
            return self

        def __exit__(self, *a):
            self._f.close()

    monkeypatch.setattr(
        live_status, "open", lambda *a, **k: Proxy(real_open(*a, **k)), raising=False
    )
    assert len(read_qc_tail(d, 5)) == 5
    assert 0 < total[0] <= 2 * 65536


def test_dir_for_leaf_and_read_only(tmp_path):
    leaf = tmp_path / "Cell_001"
    leaf.mkdir()
    assert qc_dir_for_leaf(leaf) == leaf / "qc"
    assert not (leaf / "qc").exists()
    assert live.live_qc_dir(leaf) == qc_dir_for_leaf(leaf)

    d = _latest(tmp_path, "qc_latest_ok.json")
    _log(tmp_path)

    def snap():
        return {p.name: p.stat().st_mtime_ns for p in d.iterdir()}

    before = snap()
    read_qc_latest(d)
    read_qc_tail(d)
    assert snap() == before


def test_verdict_frozen_and_exported(tmp_path):
    v = read_qc_latest(_latest(tmp_path, "qc_latest_ok.json"))
    with pytest.raises(dataclasses.FrozenInstanceError):
        v.verdict = "act"  # type: ignore[misc]
    assert QCVerdict is live_status.QCVerdict
    for name in (
        "QC_DIR",
        "QC_VERDICTS",
        "QC_VERDICT_STAGES",
        "QC_TAIL_BLOCK",
        "QCVerdict",
        "qc_dir_for_leaf",
        "qc_verdict_from_record",
        "read_qc_latest",
        "read_qc_tail",
    ):
        assert name in live_status.__all__
