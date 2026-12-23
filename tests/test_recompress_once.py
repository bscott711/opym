"""once.py: read-only reader of the once roll's ledger."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import pytest

from opym.recompress.once import FREE_STATES, LedgerError, OnceLedger


def make_ledger(path: Path, rows) -> Path:
    conn = sqlite3.connect(path)
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute(
        "CREATE TABLE datasets (key TEXT PRIMARY KEY, state TEXT, raw_stores TEXT)"
    )
    for key, state, stores in rows:
        conn.execute("INSERT INTO datasets VALUES (?, ?, ?)", (key, state, stores))
    conn.commit()
    conn.close()
    return path


def j(*stores) -> str:
    return json.dumps([str(s) for s in stores])


@pytest.mark.parametrize("state", ["done", "hold_old", "skipped"])
def test_free_states_give_none(tmp_path, state):
    store = tmp_path / "a.zarr"
    led = make_ledger(tmp_path / "l.sqlite", [("k", state, j(store))])
    assert state in FREE_STATES
    assert OnceLedger(led).reason(store) is None


@pytest.mark.parametrize(
    "state",
    [
        "queued",
        "running",
        "written",
        "swapping",
        "swapped",
        "releasing",
        "held",
        "failed",
    ],
)
def test_busy_states_give_reason(tmp_path, state):
    store = tmp_path / "a.zarr"
    led = make_ledger(tmp_path / "l.sqlite", [("k", state, j(store))])
    assert OnceLedger(led).reason(store) == f"once roll: {state}"


def test_done_and_queued_gives_queued(tmp_path):
    store = tmp_path / "a.zarr"
    led = make_ledger(
        tmp_path / "l.sqlite", [("a", "done", j(store)), ("b", "queued", j(store))]
    )
    assert OnceLedger(led).reason(store) == "once roll: queued"


def test_unseen_store(tmp_path):
    led = make_ledger(
        tmp_path / "l.sqlite", [("a", "done", j(tmp_path / "other.zarr"))]
    )
    assert (
        OnceLedger(led).reason(tmp_path / "a.zarr") == "not yet seen by the once roll"
    )


def test_null_and_invalid_raw_stores_ignored(tmp_path):
    store = tmp_path / "a.zarr"
    led = make_ledger(
        tmp_path / "l.sqlite",
        [
            ("a", "queued", None),
            ("b", "queued", "not json"),
            ("c", "queued", '{"x": 1}'),
            ("d", "done", j(store)),
        ],
    )
    assert OnceLedger(led).reason(store) is None
    led2 = make_ledger(
        tmp_path / "l2.sqlite", [("a", "queued", None), ("b", "failed", "{bad")]
    )
    assert OnceLedger(led2).reason(store) == "not yet seen by the once roll"


def test_matches_by_real_path(tmp_path):
    real = tmp_path / "real"
    (real / "a.zarr").mkdir(parents=True)
    link = tmp_path / "link"
    link.symlink_to(real)
    led = make_ledger(tmp_path / "l.sqlite", [("k", "queued", j(real / "a.zarr"))])
    assert OnceLedger(led).reason(link / "a.zarr") == "once roll: queued"
    led2 = make_ledger(tmp_path / "l2.sqlite", [("k", "queued", j(link / "a.zarr"))])
    assert OnceLedger(led2).reason(link / "a.zarr") == "once roll: queued"


def test_missing_file_raises(tmp_path):
    with pytest.raises(LedgerError):
        OnceLedger(tmp_path / "nope.sqlite")


def test_missing_table_raises_from_reason(tmp_path):
    path = tmp_path / "l.sqlite"
    sqlite3.connect(path).close()
    led = OnceLedger(path)
    with pytest.raises(LedgerError):
        led.reason(tmp_path / "a.zarr")


def test_file_unchanged_and_writer_change_seen(tmp_path):
    store = tmp_path / "a.zarr"
    path = make_ledger(tmp_path / "l.sqlite", [("k", "queued", j(store))])
    led = OnceLedger(path)
    before = path.read_bytes()
    assert led.reason(store) == "once roll: queued"
    assert path.read_bytes() == before
    conn = sqlite3.connect(path)
    conn.execute("UPDATE datasets SET state='done'")
    conn.commit()
    conn.close()
    assert led.reason(store) is None
