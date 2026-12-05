"""opym.store.once_product and the golden once product (opym.testing.store).

The pipeline (bioimaging) leaves a store alone when `once_product` returns its
marker, so the reader must say None for anything short of a finished once product
and must never raise. The golden marker's bytes are what bioimaging tests against.
"""

from __future__ import annotations

import json

import pytest

from opym import store
from opym.testing import store as golden


def test_marker_names_are_pinned():
    assert store.ONCE_MARKER == ".opym_dealias_lane.json"
    assert store.ONCE_CREATED_BY == "opym.dealias_lane.run_once_prod"


def test_golden_marker_vector():
    m = golden.golden_once_marker()
    assert golden.GOLDEN_ONCE_MARKER_JSON == json.dumps(m, indent=1)
    assert m["created_by"] == store.ONCE_CREATED_BY
    assert m["route_version"] == golden.GOLDEN_ONCE_ROUTE_VERSION == "once-d09-1"
    # finished short: 3 of 4 declared timepoints, the store's T is the prefix
    assert (m["n_t"], m["n_t_used"], m["n_t_declared"]) == (3, 3, 4)
    assert m["raw_shape_tzyx"][0] == m["n_t_declared"]
    assert m["created_at"] == "2026-12-05T12:00:00Z"
    assert m["completed_at"] == "2026-12-05T12:30:00Z"
    assert isinstance(m["provenance"], dict) and m["provenance"]["opym_commit"]
    assert golden.golden_once_marker() is not golden.golden_once_marker()


@pytest.mark.parametrize("arrays", [False, True])
def test_golden_once_store(tmp_path, arrays):
    if arrays:
        pytest.importorskip("zarr")
    path = golden.write_golden_once_store(
        tmp_path / "viewer" / "Cell_001_dsr.ome.zarr", arrays=arrays
    )
    assert (path / store.ONCE_MARKER).read_text() == golden.GOLDEN_ONCE_MARKER_JSON
    assert store.once_product(path) == golden.golden_once_marker()
    prog = store.read_progress(path)
    assert prog["state"] == "complete"
    assert store.complete_timepoints(prog) == list(range(golden.GOLDEN_N_T))
    assert store.frame_count(path) == golden.GOLDEN_N_T
    assert golden.write_golden_once_store(root=tmp_path / "r", arrays=arrays) == (
        tmp_path / "r" / golden.GOLDEN_NAME
    )
    with pytest.raises(ValueError, match="path or root"):
        golden.write_golden_once_store(arrays=arrays)


def test_golden_once_store_has_every_volume(tmp_path):
    pytest.importorskip("zarr")
    import numpy as np

    path = golden.write_golden_once_store(root=tmp_path)
    arr = store.image_group(path)["0"]
    for t, c in golden.GOLDEN_ONCE_DONE:
        assert np.array_equal(arr[t, c], golden.golden_volume(t, c)), (t, c)


# --- once_product: None for anything else, never raising -----------------------------


@pytest.fixture
def once(tmp_path):
    return golden.write_golden_once_store(tmp_path / "s_dsr.ome.zarr", arrays=False)


def _edit_json(path, fn):
    rec = json.loads(path.read_text())
    fn(rec)
    path.write_text(json.dumps(rec))


def test_once_product_positive_control(once):
    assert store.once_product(once) == golden.golden_once_marker()
    assert store.once_product(str(once)) == golden.golden_once_marker()


def test_no_marker(once):
    (once / store.ONCE_MARKER).unlink()
    assert store.is_processed_store(once)  # still a finished processed store
    assert store.read_progress(once)["state"] == "complete"
    assert store.once_product(once) is None


def test_progress_running_or_missing(once):
    prog = once / store.PROGRESS_NAME
    _edit_json(prog, lambda r: r.update(state="running"))
    assert store.once_product(once) is None
    _edit_json(prog, lambda r: r.update(state="failed"))
    assert store.once_product(once) is None
    prog.unlink()
    assert store.once_product(once) is None
    prog.write_text("[]")  # parses, but not a record
    assert store.once_product(once) is None


def test_wrong_created_by(once):
    m = once / store.ONCE_MARKER
    _edit_json(m, lambda r: r.update(created_by="opym.something_else"))
    assert store.once_product(once) is None
    _edit_json(m, lambda r: r.pop("created_by"))
    assert store.once_product(once) is None


def test_broken_marker(once):
    m = once / store.ONCE_MARKER
    m.write_text(golden.GOLDEN_ONCE_MARKER_JSON[:-40])  # cut short mid-write
    assert store.once_product(once) is None
    m.write_text("[1, 2]")  # JSON, not a dict
    assert store.once_product(once) is None
    m.write_bytes(b"\xff\xfe\x00")  # not text
    assert store.once_product(once) is None
    m.write_text("[" * 100_000 + "]" * 100_000)  # too deep for the parser
    assert store.once_product(once) is None
    m.unlink()
    m.mkdir()  # a directory where the marker should be
    assert store.once_product(once) is None


def test_not_processed_layout(once):
    _edit_json(once / ".zattrs", lambda r: r.pop(store.LAYOUT_KEY))
    assert store.once_product(once) is None
    (once / ".zattrs").unlink()
    assert store.once_product(once) is None


def test_missing_or_odd_paths(tmp_path, once):
    assert store.once_product(None) is None
    assert store.once_product(tmp_path / "nope_dsr.ome.zarr") is None
    f = tmp_path / "file.ome.zarr"
    f.write_text("x")
    assert store.once_product(f) is None
    assert store.once_product(tmp_path) is None  # a directory, not a store
    assert store.once_product(once / store.ONCE_MARKER) is None  # the marker itself
