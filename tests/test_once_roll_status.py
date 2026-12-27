"""opym.once_roll_status: the typed, never-raising reader of the once roll's status.json."""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path

import pytest

from opym.once_roll_status import (
    ARGUS_STATUS_PATH,
    OnceRollWorker,
    read_once_roll_status,
)

FIXTURE = Path(__file__).parent / "fixtures" / "once_roll" / "status.json"
T0 = 1798225513.0  # the fixture's updated_at, 2026-12-25T19:05:13Z
_TEXT = FIXTURE.read_text()


def _rec() -> dict:
    return json.loads(_TEXT)


def _write(tmp_path, rec=None, name="status.json"):
    p = tmp_path / name
    p.write_text(json.dumps(_rec() if rec is None else rec))
    return p


def _read(tmp_path, rec, **kw):
    return read_once_roll_status(_write(tmp_path, rec), now=T0, **kw)


def test_default_path():
    assert ARGUS_STATUS_PATH.endswith("/once_roll/status.json")


def test_real_fixture():
    r = read_once_roll_status(FIXTURE, now=T0 + 10)
    assert (r.reporting, r.reason, r.age_s, r.path) == (True, "", 10, FIXTURE)
    s = r.status
    assert not hasattr(s, "datasets")
    assert s.updated_at == 1798225513
    assert list(s.counts) == ["keep", "interrogate", "none", "delete"]
    assert s.counts["keep"]["done"] == 34
    assert s.counts["keep"]["hold_old"] == 1
    assert s.counts["none"]["skipped"] == 600
    assert s.counts_by_state["done"] == 119
    assert s.counts_by_state["skipped"] == 871
    assert s.counts_by_state["hold_old"] == 1
    assert list(s.counts_by_state)[:2] == ["queued", "running"]
    assert s.volumes_done == 17142
    assert s.volumes_left == 0
    assert s.volumes_per_min_30min == 0.0
    assert s.bytes_written == 4828541860652
    assert s.bytes_freed == 3432405641816
    assert s.bytes_projected_left == 0
    assert s.workers == (
        OnceRollWorker(
            worker="gpu0",
            gpu="0",
            pid=2873340,
            state="idle (queue empty)",
            since=1797977608,
            age_s=30,
        ),
        OnceRollWorker(
            worker="gpu1",
            gpu="1",
            pid=2873341,
            state="idle (queue empty)",
            since=1797978231,
            age_s=11,
        ),
    )


def test_directory_equals_file(tmp_path):
    p = _write(tmp_path)
    assert read_once_roll_status(tmp_path, now=T0) == read_once_roll_status(p, now=T0)


def test_missing(tmp_path):
    r = read_once_roll_status(tmp_path / "nope.json", now=T0)
    assert (r.reporting, r.reason, r.status, r.age_s) == (False, "missing", None, None)


def test_unreadable(tmp_path):
    (tmp_path / "f").write_text("x")
    r = read_once_roll_status(tmp_path / "f" / "status.json", now=T0)
    assert (r.reporting, r.reason, r.status, r.age_s) == (
        False,
        "unreadable",
        None,
        None,
    )


def _with(**kw):
    rec = _rec()
    rec.update(kw)
    return rec


def _without(key):
    rec = _rec()
    del rec[key]
    return rec


@pytest.mark.parametrize(
    "content",
    [
        "",
        _TEXT[: len(_TEXT) // 2],
        "[]",
        "null",
        b"\xff\xfe\x00bad",
        _with(updated_at=1798225513),
        _with(updated_at="yesterday"),
        _without("counts"),
        _with(counts=[]),
        _with(counts={"keep": {"done": "3"}}),
        _with(counts={"keep": {"done": True}}),
        _with(counts={"keep": []}),
        _with(workers={}),
        _with(workers=[1]),
    ],
)
def test_invalid(tmp_path, content):
    p = tmp_path / "status.json"
    if isinstance(content, bytes):
        p.write_bytes(content)
    elif isinstance(content, dict):
        p.write_text(json.dumps(content))
    else:
        p.write_text(content)
    r = read_once_roll_status(p, now=T0)
    assert (r.reporting, r.reason, r.status, r.age_s) == (False, "invalid", None, None)


def test_stale(tmp_path):
    p = _write(tmp_path)
    r = read_once_roll_status(p, now=T0 + 301)
    assert (r.reporting, r.reason, r.age_s) == (False, "stale", 301)
    assert r.status is not None
    assert read_once_roll_status(p, now=T0 + 300).reporting is True
    assert read_once_roll_status(p, now=T0 + 31, stale_after_s=30).reason == "stale"
    assert read_once_roll_status(p, now=T0 + 30, stale_after_s=30).reporting is True


def test_future_dated(tmp_path):
    p = _write(tmp_path)
    assert read_once_roll_status(p, now=T0 - 5).reporting is True
    r = read_once_roll_status(p, now=T0 - 6)
    assert (r.reporting, r.reason, r.status, r.age_s) == (False, "invalid", None, None)


def test_unknown_fields_ignored(tmp_path):
    rec = _with(brand_new=1)
    rec["workers"][0]["extra"] = "x"
    rec["counts"]["keep"]["novel_state"] = 4
    r = _read(tmp_path, rec)
    assert r.reporting is True
    assert r.status.counts["keep"]["novel_state"] == 4
    assert r.status.workers[0].worker == "gpu0"


@pytest.mark.parametrize("bad", ["x", None, True, float("nan"), [1], 1.5])
def test_wrong_types_are_none(tmp_path, bad):
    rec = _rec()
    for k in (
        "volumes_done",
        "volumes_left",
        "bytes_written",
        "bytes_freed",
        "bytes_projected_left",
    ):
        rec[k] = bad
    rec["volumes_per_min_30min"] = bad if not isinstance(bad, float) else "x"
    s = _read(tmp_path, rec).status
    assert s.volumes_done is None and s.volumes_left is None
    assert s.bytes_written is None and s.bytes_freed is None
    assert s.bytes_projected_left is None and s.volumes_per_min_30min is None


def test_absent_numbers_are_none(tmp_path):
    rec = {"updated_at": "2026-12-25T19:05:13Z", "counts": {}, "workers": [{}]}
    s = _read(tmp_path, rec).status
    assert s.volumes_done is None and s.bytes_freed is None
    assert s.volumes_per_min_30min is None
    assert s.workers == (OnceRollWorker(),)
    assert s.counts_by_state == {}


def test_worker_with_progress_and_bad_since(tmp_path):
    rec = _rec()
    rec["workers"] = [
        {
            "worker": "gpu0",
            "key": "/d/a",
            "t": 12,
            "progress": "12/40 t",
            "since": "2026-12-25T19:00:00Z",
        },
        {
            "worker": "gpu1",
            "t": True,
            "pid": "7",
            "age_s": float("inf"),
            "since": "last tuesday",
        },
        {"worker": 5, "since": 12345},
    ]
    a, b, c = _read(tmp_path, rec).status.workers
    assert (a.key, a.t, a.progress, a.since) == ("/d/a", 12, "12/40 t", 1798225200)
    assert (b.worker, b.t, b.pid, b.age_s, b.since) == ("gpu1", None, None, None, None)
    assert (c.worker, c.since) == ("", None)


def test_frozen(tmp_path):
    s = read_once_roll_status(_write(tmp_path), now=T0).status
    with pytest.raises(dataclasses.FrozenInstanceError):
        s.volumes_done = 1
    with pytest.raises(dataclasses.FrozenInstanceError):
        s.workers[0].pid = 1
    with pytest.raises(TypeError):
        s.counts["new"] = {}
    with pytest.raises(TypeError):
        s.counts["keep"]["done"] = 0


def test_reader_does_not_write(tmp_path):
    p = _write(tmp_path)
    before = (sorted(tmp_path.iterdir()), p.read_bytes(), p.stat().st_mtime_ns)
    read_once_roll_status(p, now=T0)
    read_once_roll_status(tmp_path, now=T0 + 999)
    assert (sorted(tmp_path.iterdir()), p.read_bytes(), p.stat().st_mtime_ns) == before


_UNLAB = "OME-TIFF raw, unlabelled (needs the user's word)"
_NOKEY = "OME-TIFF raw, held (key not in OPYM_ONCE_TIFF_KEYS)"
_COV = "coverage: fewer timepoints than the old product (138 < 139); not swapped"


def _map_status(tmp_path, datasets):
    rec = _rec()
    rec["datasets"] = datasets
    return _read(tmp_path, rec)


def _sk(*whys):
    return {"skipped": [{"key": f"/d/{i}", "why": w} for i, w in enumerate(whys)]}


def test_fixture_skipped_reasons():
    s = read_once_roll_status(FIXTURE, now=T0).status
    assert not hasattr(s, "datasets")
    assert {k: dict(v) for k, v in s.skipped_reasons.items()} == {
        "keep": {_COV: 1, _NOKEY: 1},
        "interrogate": {"finer step (0.1 um < 0.4 um)": 1, _NOKEY: 1},
        "none": {_COV: 1, "raw missing (no channel store)": 1, _UNLAB: 1},
        "delete": {
            "coverage: fewer timepoints than the old product (13 < 14); not swapped": 1,
            "delete": 1,
        },
    }
    assert list(s.skipped_reasons) == ["keep", "interrogate", "none", "delete"]
    assert s.tiff_unlabelled == 1
    assert s.tiff_not_keyed == 2


def test_reasons_summed_over_labels(tmp_path):
    ds = {
        "keep": _sk(_UNLAB, _NOKEY, "other", _UNLAB),
        "none": _sk(_NOKEY, _NOKEY, "other"),
        "delete": {},
    }
    s = _map_status(tmp_path, ds).status
    assert dict(s.skipped_reasons["keep"]) == {_UNLAB: 2, _NOKEY: 1, "other": 1}
    assert dict(s.skipped_reasons["none"]) == {_NOKEY: 2, "other": 1}
    assert dict(s.skipped_reasons["delete"]) == {}
    assert (s.tiff_unlabelled, s.tiff_not_keyed) == (2, 3)


def test_items_without_reason_left_out(tmp_path):
    ds = {
        "keep": {
            "skipped": [
                {"key": "/a"},
                {"key": "/b", "why": None},
                {"key": "/c", "why": _NOKEY},
            ]
        }
    }
    s = _map_status(tmp_path, ds).status
    assert dict(s.skipped_reasons["keep"]) == {_NOKEY: 1}
    assert (s.tiff_unlabelled, s.tiff_not_keyed) == (0, 1)


def test_only_skipped_counts(tmp_path):
    item = [{"key": "/a", "why": _UNLAB}, {"key": "/b", "why": _NOKEY}]
    ds = {"keep": {"written": item, "held": item, "skipped": []}}
    s = _map_status(tmp_path, ds).status
    assert dict(s.skipped_reasons["keep"]) == {}
    assert (s.tiff_unlabelled, s.tiff_not_keyed) == (0, 0)


def test_absent_map(tmp_path):
    rec = _without("datasets")
    r = _read(tmp_path, rec)
    assert r.reporting is True
    s = r.status
    assert s.skipped_reasons is None
    assert (s.tiff_unlabelled, s.tiff_not_keyed) == (None, None)
    assert s.counts["keep"]["done"] == 34
    assert s.volumes_done == 17142


@pytest.mark.parametrize(
    "bad",
    [
        None,
        [],
        "x",
        {"keep": []},
        {"keep": {"skipped": {}}},
        {"keep": {"skipped": ["x"]}},
        {"keep": {"skipped": [{"why": 3}]}},
    ],
)
def test_wrong_shaped_map(tmp_path, bad):
    r = _map_status(tmp_path, bad)
    assert r.reporting is True
    s = r.status
    assert s.skipped_reasons is None
    assert (s.tiff_unlabelled, s.tiff_not_keyed) == (None, None)
    assert s.counts["keep"]["done"] == 34
    assert s.volumes_done == 17142


@pytest.mark.parametrize(
    "ds", [{"keep": _sk("other", "delete"), "none": {"done": []}}, {}]
)
def test_map_without_the_two_reasons(tmp_path, ds):
    s = _map_status(tmp_path, ds).status
    assert s.skipped_reasons is not None
    assert (s.tiff_unlabelled, s.tiff_not_keyed) == (0, 0)


def test_skipped_reasons_read_only(tmp_path):
    s = _map_status(tmp_path, {"keep": _sk(_UNLAB)}).status
    with pytest.raises(TypeError):
        s.skipped_reasons["new"] = {}
    with pytest.raises(TypeError):
        s.skipped_reasons["keep"][_UNLAB] = 0
