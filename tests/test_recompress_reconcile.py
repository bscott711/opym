"""reconcile: every journal state against every disk shape (synthetic, tmp_path only)."""

from __future__ import annotations

import itertools
import json

import pytest

from opym.recompress.reconcile import Step, codec, reconcile

BLOSC = {"id": "blosc", "cname": "zstd", "clevel": 1, "shuffle": 1, "blocksize": 0}


def _zarray(directory, kind):
    """kind: 'none' | 'blosc' | 'missing' (no directory) | 'empty' (directory, no .zarray)."""
    if kind == "missing":
        return
    directory.mkdir(parents=True)
    if kind == "empty":
        return
    comp = None if kind == "none" else BLOSC
    (directory / ".zarray").write_text(json.dumps({"compressor": comp}))


def _disk(tmp_path, p0, new, old, work=True):
    store = tmp_path / "s.ome.zarr"
    store.mkdir()
    wd = tmp_path / ".s.ome.zarr.recompress"
    if work:
        wd.mkdir()
    _zarray(store / "p0", p0)
    _zarray(wd / "new", new) if new != "missing" else None
    _zarray(wd / "old", old) if old != "missing" else None
    return store, wd


def _tree(root):
    return sorted(
        (
            str(p.relative_to(root)),
            p.stat().st_mtime_ns,
            p.read_bytes() if p.is_file() else b"",
        )
        for p in root.rglob("*")
    )


# (state, swap_method, old_at, p0, new, old, work present, kind, expected old_at)
TABLE = [
    (None, None, None, "none", "missing", "missing", False, "fresh", None),
    (None, None, None, "none", "none", "missing", True, "unclear", None),
    ("done", None, None, "blosc", "missing", "missing", False, "done", None),
    ("done", None, None, "none", "none", "none", True, "done", None),
    ("failed", None, None, "none", "missing", "missing", False, "fresh", None),
    ("failed", None, None, "none", "none", "missing", True, "unclear", None),
    ("copying", None, None, "none", "missing", "missing", True, "copy", None),
    ("copying", None, None, "none", "blosc", "missing", True, "copy", None),
    ("copying", None, None, "blosc", "blosc", "missing", True, "unclear", None),
    ("verified", None, None, "none", "blosc", "missing", True, "copy", None),
    ("verified", None, None, "missing", "blosc", "missing", True, "unclear", None),
    (
        "swapping",
        "exchange",
        None,
        "blosc",
        "none",
        "missing",
        True,
        "after_swap",
        "new",
    ),
    ("swapping", "exchange", None, "none", "blosc", "missing", True, "copy", None),
    ("swapping", "pair", None, "none", "blosc", "missing", True, "copy", None),
    ("swapping", "pair", None, "missing", "blosc", "none", True, "finish_pair", None),
    ("swapping", "pair", None, "blosc", "missing", "none", True, "after_swap", "old"),
    (
        "swapped",
        "exchange",
        "new",
        "blosc",
        "none",
        "missing",
        True,
        "after_swap",
        "new",
    ),
    ("swapped", "pair", "old", "blosc", "missing", "none", True, "after_swap", "old"),
    ("removing", "exchange", "new", "blosc", "none", "missing", True, "remove", "new"),
    (
        "removing",
        "exchange",
        "new",
        "blosc",
        "missing",
        "missing",
        True,
        "remove",
        "new",
    ),
    ("removing", "pair", "old", "blosc", "missing", "none", True, "remove", "old"),
]


@pytest.mark.parametrize(
    "row", TABLE, ids=[f"{i}-{r[0]}-{r[1]}-{r[7]}" for i, r in enumerate(TABLE)]
)
def test_table(tmp_path, row):
    state, method, old_at, p0, new, old, work, kind, want_old_at = row
    store, wd = _disk(tmp_path, p0, new, old, work)
    record = None if state is None else {"state": state}
    if method:
        record["swap_method"] = method
    if old_at:
        record["old_at"] = old_at
    step = reconcile(store, record, wd)
    assert step.kind == kind
    assert step.old_at == want_old_at
    if kind == "unclear":
        assert step.why


def test_codec(tmp_path):
    _zarray(tmp_path / "a", "none")
    _zarray(tmp_path / "b", "blosc")
    _zarray(tmp_path / "c", "empty")
    (tmp_path / "d").mkdir()
    (tmp_path / "d" / ".zarray").write_text("not json")
    assert [codec(tmp_path / x) for x in "abcde"] == [
        "none",
        "blosc",
        "missing",
        "missing",
        "missing",
    ]


_SHAPES = ["none", "blosc", "missing"]
_ALLOWED_EXCHANGE = {("blosc", "none"), ("none", "blosc")}


@pytest.mark.parametrize("p0,new", list(itertools.product(_SHAPES, _SHAPES)))
def test_exchange_every_other_combination_unclear(tmp_path, p0, new):
    store, wd = _disk(tmp_path, p0, new, "missing")
    step = reconcile(store, {"state": "swapping", "swap_method": "exchange"}, wd)
    if (p0, new) in _ALLOWED_EXCHANGE:
        assert step.kind != "unclear"
    else:
        assert step.kind == "unclear" and step.why


def test_exchange_both_uncompressed_and_p0_missing(tmp_path):
    for p0, new in (("none", "none"), ("missing", "blosc"), ("missing", "none")):
        d = tmp_path / f"{p0}-{new}"
        d.mkdir()
        store, wd = _disk(d, p0, new, "missing")
        assert (
            reconcile(store, {"state": "swapping", "swap_method": "exchange"}, wd).kind
            == "unclear"
        )


_ALLOWED_PAIR = {
    ("none", "blosc", "missing"),
    ("missing", "blosc", "none"),
    ("blosc", "missing", "none"),
}


@pytest.mark.parametrize(
    "p0,new,old", list(itertools.product(_SHAPES, _SHAPES, _SHAPES))
)
def test_pair_every_other_combination_unclear(tmp_path, p0, new, old):
    store, wd = _disk(tmp_path, p0, new, old)
    step = reconcile(store, {"state": "swapping", "swap_method": "pair"}, wd)
    if (p0, new, old) in _ALLOWED_PAIR:
        assert step.kind != "unclear"
    else:
        assert step.kind == "unclear" and step.why


def test_pair_all_three_present_unclear(tmp_path):
    store, wd = _disk(tmp_path, "none", "blosc", "none")
    step = reconcile(store, {"state": "swapping", "swap_method": "pair"}, wd)
    assert step.kind == "unclear" and step.why


@pytest.mark.parametrize("old_at", ["new", "old"])
@pytest.mark.parametrize(
    "p0,new,old", list(itertools.product(_SHAPES, _SHAPES, _SHAPES))
)
def test_swapped_every_other_combination_unclear(tmp_path, old_at, p0, new, old):
    store, wd = _disk(tmp_path, p0, new, old)
    step = reconcile(store, {"state": "swapped", "old_at": old_at}, wd)
    held = new if old_at == "new" else old
    if p0 == "blosc" and held == "none":
        assert step == Step("after_swap", old_at=old_at)
    else:
        assert step.kind == "unclear" and step.why


def test_swapped_without_old_at_unclear(tmp_path):
    store, wd = _disk(tmp_path, "blosc", "none", "missing")
    assert reconcile(store, {"state": "swapped"}, wd).kind == "unclear"


def test_removing_old_directory_already_gone(tmp_path):
    store, wd = _disk(tmp_path, "blosc", "missing", "missing")
    step = reconcile(store, {"state": "removing", "old_at": "new"}, wd)
    assert step == Step("remove", old_at="new")


def test_removing_work_dir_gone_still_remove(tmp_path):
    store, wd = _disk(tmp_path, "blosc", "missing", "missing", work=False)
    assert reconcile(store, {"state": "removing", "old_at": "old"}, wd).kind == "remove"


@pytest.mark.parametrize("p0", ["none", "missing"])
def test_removing_p0_not_compressed_unclear(tmp_path, p0):
    store, wd = _disk(tmp_path, p0, "missing", "none")
    step = reconcile(store, {"state": "removing", "old_at": "old"}, wd)
    assert step.kind == "unclear" and step.why


def test_failed_without_work_is_fresh(tmp_path):
    store, wd = _disk(tmp_path, "none", "missing", "missing", work=False)
    assert reconcile(store, {"state": "failed"}, wd).kind == "fresh"


def test_failed_with_work_is_unclear(tmp_path):
    store, wd = _disk(tmp_path, "none", "missing", "missing", work=True)
    step = reconcile(store, {"state": "failed"}, wd)
    assert step.kind == "unclear" and step.why


def test_unknown_state_unclear(tmp_path):
    store, wd = _disk(tmp_path, "none", "missing", "missing")
    step = reconcile(store, {"state": "bogus"}, wd)
    assert step.kind == "unclear" and step.why


def test_swapping_without_swap_method_unclear(tmp_path):
    store, wd = _disk(tmp_path, "blosc", "none", "missing")
    step = reconcile(store, {"state": "swapping"}, wd)
    assert step.kind == "unclear" and step.why


def test_reconcile_writes_nothing(tmp_path):
    store, wd = _disk(tmp_path, "none", "blosc", "none")
    before = _tree(tmp_path)
    for state in (
        "copying",
        "swapping",
        "swapped",
        "removing",
        "failed",
        "done",
        "bogus",
    ):
        for method in ("exchange", "pair", None):
            reconcile(
                store, {"state": state, "swap_method": method, "old_at": "old"}, wd
            )
    reconcile(store, None, wd)
    assert _tree(tmp_path) == before
