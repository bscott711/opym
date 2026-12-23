import dataclasses
import json

import pytest

from opym.recompress.report import (
    StoreResult,
    class_of,
    format_store,
    format_summary,
    summarize,
)


@pytest.mark.parametrize(
    "reason, expected",
    [
        ("inside the settle window (written 12 s ago)", "inside the settle window"),
        ("under a backfill lock (x)", "under a backfill lock"),
        ("once roll: queued", "once roll: queued"),
        (
            "unexpected layout: chunk file of the wrong byte size: 3/1/0/0",
            "unexpected layout: chunk file of the wrong byte size",
        ),
        ("unexpected layout: no p0/.zarray", "unexpected layout: no p0/.zarray"),
        ("already compressed", "already compressed"),
        ("filters present", "filters present"),
        ("not yet seen by the once roll", "not yet seen by the once roll"),
        ("registry stage in flight (deskew running)", "registry stage in flight"),
        (
            "became busy before the swap: under a backfill lock (x)",
            "became busy before the swap",
        ),
        ("failed earlier: boom", "failed earlier"),
    ],
)
def test_class_of(reason, expected):
    assert class_of(reason) == expected


def _results():
    return [
        StoreResult("/a", "would recompress", n_chunks=10, bytes_before=1000),
        StoreResult(
            "/b", "would resume", n_chunks=5, bytes_before=500, state="copying"
        ),
        StoreResult("/c", "recompressed", n_chunks=2, bytes_before=200, bytes_after=50),
        StoreResult("/d", "skipped", reason="already compressed"),
        StoreResult("/e", "skipped", reason="under a backfill lock (x)"),
        StoreResult("/f", "skipped", reason="under a backfill lock (y)"),
        StoreResult("/g", "skipped", reason="under a backfill lock (z)"),
        StoreResult("/h", "skipped", reason="under a backfill lock (w)"),
        StoreResult("/i", "failed", reason="boom", n_chunks=99, bytes_before=9999),
        StoreResult("/j", "interrupted", n_chunks=77, bytes_before=7777),
    ]


def test_summarize():
    s = summarize(_results(), examples=3)
    assert s["stores"] == 10
    assert s["by_action"] == {
        "would recompress": 1,
        "would resume": 1,
        "recompressed": 1,
        "skipped": 5,
        "failed": 1,
        "interrupted": 1,
    }
    assert s["bytes_before"] == 1700
    assert s["bytes_after"] == 50
    assert s["n_chunks"] == 17
    assert s["skips"]["under a backfill lock"] == {
        "count": 4,
        "examples": ["/e", "/f", "/g"],
    }
    assert s["skips"]["already compressed"] == {"count": 1, "examples": ["/d"]}
    assert s["failures"] == [{"store": "/i", "reason": "boom"}]


def test_format_store_and_summary():
    results = _results()
    text = format_store(results[0])
    assert text.startswith("/a\n    ")
    assert "10" in text and "1000" in text
    assert "boom" in format_store(results[8])
    assert "already compressed" in format_store(results[3])

    summary = summarize(results, examples=2)
    dry = format_summary(summary, apply=False)
    done = format_summary(summary, apply=True)
    lines = dry.splitlines()
    assert lines[0] == "10 store(s)"
    assert "bytes before: 1700 (0.00 TB)" in lines
    assert "chunk files: 17" in lines
    assert not any(line.startswith("bytes after") for line in lines)
    assert "skip: under a backfill lock: 4" in lines
    assert "skip: already compressed: 1" in lines
    # count descending: the larger class comes first, examples indented below it
    i = lines.index("skip: under a backfill lock: 4")
    assert lines[i + 1 : i + 3] == ["    /e", "    /f"]
    assert i < lines.index("skip: already compressed: 1")
    assert any("boom" in line for line in lines)
    assert lines[-1] == "dry run; --apply to write"
    assert "bytes after: 50 (0.00 TB)" in done.splitlines()
    assert done.splitlines()[-1] == "applied"


def test_store_result_json():
    r = StoreResult("/a", "recompressed", n_chunks=1, bytes_before=2, bytes_after=1)
    assert json.loads(json.dumps(dataclasses.asdict(r)))["bytes_after"] == 1
