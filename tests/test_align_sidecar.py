# Ruff style: Compliant
"""opym.align.sidecar: the schema-1 sidecar contract (read, locate, write).

Ported from channelaligner's tests/test_core.py (the sidecar tests), against the
dict records of opym.align.sidecar. Every test gets its own XDG_DATA_HOME, so nothing
touches the real ~/.local/share; nothing is written outside tmp_path.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pytest

from opym import register
from opym.align import sidecar
from opym.testing.align import (
    GOLDEN_ALIGNMENT,
    PRIVATE_PATH_GOLDEN,
    golden_alignment,
)

VOX = (0.2, 0.2, 0.2)
SHAPE = (16, 32, 32)

needs_non_root = pytest.mark.skipif(
    os.geteuid() == 0, reason="root ignores file permissions"
)


@pytest.fixture(autouse=True)
def _private_home(tmp_path_factory, monkeypatch):
    """Never touch the real ~/.local/share: every test gets its own XDG_DATA_HOME."""
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path_factory.mktemp("xdg")))


def _record(store, shift=(0.0, 0.0, 0.4), **kw):
    kw.setdefault("method", "manual")
    return sidecar.make_record(
        store=store,
        shape_zyx=(1, 1, 1),
        voxel_um=VOX,
        reference=0,
        reference_label="a",
        moving=[(1, "b", shift)],
        **kw,
    )


def _readonly_store(tmp_path):
    ro = tmp_path / "ro" / "viewer"
    ro.mkdir(parents=True)
    store = ro / "C_dsr.ome.zarr"
    store.mkdir()
    return ro, store


def test_sidecar_round_trip_and_mismatch(tmp_path):
    store = tmp_path / "Cell_dsr.ome.zarr"
    store.mkdir()
    rec = sidecar.make_record(
        store=store,
        shape_zyx=SHAPE,
        voxel_um=VOX,
        reference=0,
        reference_label="a",
        moving=[(1, "b", (1.6, -0.2, 0.0))],
        method="phase_xcorr",
        confidence=0.4,
    )
    path = sidecar.save_manual(store, rec)
    assert path == tmp_path / "Cell_dsr.align.json" == sidecar.sidecar_path(store)
    assert sidecar.locate(store) == (path, "shared")
    got = sidecar.load_for_store(store)
    assert sidecar.shift_um_by_channel(got) == {1: (1.6, -0.2, 0.0)}
    # whole voxels at level 0: 1.6 / 0.2 = 8, -0.2 / 0.2 = -1
    vox = np.asarray(sidecar.shift_um_by_channel(got)[1]) / np.asarray(VOX)
    assert np.allclose(vox, [8, -1, 0])
    sidecar.check_matches(got, SHAPE, VOX)
    assert sidecar.load_for_store(store, SHAPE, VOX) == got
    with pytest.raises(sidecar.AlignmentError):  # negative control: another shape
        sidecar.check_matches(got, (16, 32, 40), VOX)
    with pytest.raises(sidecar.AlignmentError, match="shape"):
        sidecar.load_for_store(store, (16, 32, 40), VOX)
    with pytest.raises(sidecar.AlignmentError):  # and another voxel size
        sidecar.check_matches(got, SHAPE, (0.2, 0.2, 0.3))
    sidecar.check_matches(got, SHAPE, (0.2001, 0.2, 0.2))  # within rtol 1e-3
    assert sidecar.load_for_store(tmp_path / "other.ome.zarr") is None


def test_private_path_golden_vector(monkeypatch):
    g = PRIVATE_PATH_GOLDEN
    monkeypatch.setenv("XDG_DATA_HOME", g["xdg_data_home"])
    assert os.path.realpath(g["store"]) == g["store"]
    assert sidecar.private_sidecar_path(g["store"]) == Path(g["path"])
    monkeypatch.delenv("XDG_DATA_HOME")
    private = sidecar.private_sidecar_path(g["store"])
    assert (
        private.parent == Path.home() / ".local" / "share" / "chanalign" / "alignments"
    )
    assert sidecar.is_private(private) and not sidecar.is_private(g["path"])


@needs_non_root
def test_unwritable_folder_saves_a_private_file_that_load_finds(tmp_path):
    ro, store = _readonly_store(tmp_path)
    rec = _record(store)
    ro.chmod(0o555)
    try:
        path = sidecar.save_manual(store, rec)
        assert path == sidecar.private_sidecar_path(store) and sidecar.is_private(path)
        assert not list(ro.glob("*.json"))  # nothing written next to the data
        assert sidecar.locate(store) == (path, "private")
        got = sidecar.load_for_store(store)
        assert got["store"] == os.path.realpath(store)
        assert sidecar.shift_um_by_channel(got) == {1: (0.0, 0.0, 0.4)}
        # a reader that must not see private files (the dashboard badge) sees nothing
        assert sidecar.locate(store, private=False) is None
        assert sidecar.load_for_store(store, private=False) is None
    finally:
        ro.chmod(0o755)
    # with write access again the shared file is written and wins over the private
    shared = sidecar.save_manual(store, rec)
    assert shared == ro / "C_dsr.align.json" and not sidecar.is_private(shared)
    assert sidecar.locate(store) == (shared, "shared")


def test_writable_folder_still_saves_beside_the_data(tmp_path):
    store = tmp_path / "C_dsr.ome.zarr"
    store.mkdir()
    path = sidecar.save_manual(store, _record(store))
    assert path == tmp_path / "C_dsr.align.json" and not sidecar.is_private(path)
    assert not sidecar.private_dir().exists()


def test_beside_wins_over_private_when_both_exist(tmp_path):
    store = tmp_path / "C_dsr.ome.zarr"
    store.mkdir()
    mine = _record(store, shift=(1.0, 0.0, 0.0))
    shared = _record(store, shift=(2.0, 0.0, 0.0))
    priv = sidecar.private_sidecar_path(store)
    priv.parent.mkdir(parents=True)
    priv.write_text(json.dumps(mine))
    assert sidecar.locate(store) == (priv, "private")  # alone, the private file is used
    sidecar.save_manual(store, shared)
    assert sidecar.locate(store) == (tmp_path / "C_dsr.align.json", "shared")
    got = sidecar.load_for_store(store)
    assert sidecar.shift_um_by_channel(got) == {1: (2.0, 0.0, 0.0)}


def test_a_private_file_for_another_store_is_ignored(tmp_path):
    store = tmp_path / "C_dsr.ome.zarr"
    store.mkdir()
    rec = _record(store)
    # same name and hash slot, but recorded for a different path
    rec["store"] = "/somewhere/else/C_dsr.ome.zarr"
    priv = sidecar.private_sidecar_path(store)
    priv.parent.mkdir(parents=True)
    priv.write_text(json.dumps(rec))
    assert sidecar.locate(store) is None
    assert sidecar.load_for_store(store) is None
    # corrupt: reported as an AlignmentError (the widget shows it), not hidden
    for junk in ("{not json", "[1, 2]"):
        priv.write_text(junk)
        with pytest.raises(sidecar.AlignmentError, match="unreadable|version"):
            sidecar.load_for_store(store)


@needs_non_root
def test_a_shared_file_that_cannot_be_replaced_refuses_the_save(tmp_path):
    ro, store = _readonly_store(tmp_path)
    rec = _record(store)
    sidecar.save_manual(store, rec)  # the shared file exists ...
    shared = ro / "C_dsr.align.json"
    ro.chmod(0o555)
    shared.chmod(0o444)  # ... and is now read-only in a read-only folder
    try:
        with pytest.raises(
            sidecar.AlignmentError, match="shared alignment already exists"
        ) as e:
            sidecar.save_manual(store, rec)
        assert str(ro) in str(e.value) and "write access" in str(e.value)
        assert not sidecar.private_dir().exists()  # the private file was not written
    finally:
        ro.chmod(0o755)
        shared.chmod(0o644)


@needs_non_root
def test_neither_place_writable_is_an_error_naming_both(tmp_path, monkeypatch):
    ro, store = _readonly_store(tmp_path)
    xdg = tmp_path / "xdg_ro"
    xdg.mkdir()
    monkeypatch.setenv("XDG_DATA_HOME", str(xdg))
    xdg.chmod(0o555)
    ro.chmod(0o555)
    try:
        with pytest.raises(sidecar.AlignmentError) as e:
            sidecar.save_manual(store, _record(store))
        assert str(ro) in str(e.value) and str(sidecar.private_dir()) in str(e.value)
        assert not list(ro.glob("*.json")) and not list(xdg.iterdir())
    finally:
        ro.chmod(0o755)
        xdg.chmod(0o755)


def test_golden_sidecar(tmp_path):
    """The cross-repo contract (argus-desktop's tests read the same file)."""
    path = tmp_path / "g.align.json"
    path.write_text(json.dumps(GOLDEN_ALIGNMENT))
    rec = sidecar.read_alignment(path)
    assert rec == GOLDEN_ALIGNMENT and list(rec) == list(GOLDEN_ALIGNMENT)
    assert json.loads(json.dumps(rec)) == GOLDEN_ALIGNMENT
    assert sidecar.shift_um_by_channel(rec) == {1: (1.7, -0.15, -0.26)}
    assert list(GOLDEN_ALIGNMENT) == list(sidecar.RECORD_KEYS)
    # the same record, built from its parts, is the golden
    built = sidecar.make_record(
        store="/x/viewer/x_dsr.ome.zarr",
        shape_zyx=[8, 16, 16],
        voxel_um=[0.136] * 3,
        reference=0,
        reference_label="GFP",
        moving=[(1, "mSc", (1.7, -0.15, -0.26))],
        method=sidecar.METHOD_AUTO,
        axes_used=("z", "y", "x"),
        timepoints_used=[99, 0, 50],
        confidence=0.86,
        spread_um=[0.2, 0.2, 0.1],
        created="2026-10-26T12:00:00",
        tool="0.1.0",
    )
    assert built == GOLDEN_ALIGNMENT and list(built) == list(GOLDEN_ALIGNMENT)


def _golden_with(**changes):
    rec = json.loads(json.dumps(GOLDEN_ALIGNMENT))
    rec.update(changes)
    return rec


MALFORMED_MOVING = [
    pytest.param([{"channel": 1, "label": "b"}], id="no-shift_um"),
    pytest.param(None, id="null"),
    pytest.param({"channel": 1, "shift_um": [0, 0, 0]}, id="object-not-list"),
    pytest.param(["x"], id="item-not-object"),
    pytest.param([{"shift_um": [0, 0, 0]}], id="no-channel"),
    pytest.param([{"channel": "1", "shift_um": [0, 0, 0]}], id="channel-str"),
    pytest.param([{"channel": True, "shift_um": [0, 0, 0]}], id="channel-bool"),
    pytest.param([{"channel": 1, "shift_um": [0, 0]}], id="two-shifts"),
    pytest.param([{"channel": 1, "shift_um": [0, 0, "x"]}], id="shift-str"),
    pytest.param([{"channel": 1, "shift_um": [0, 0, True]}], id="shift-bool"),
    pytest.param([{"channel": 1, "shift_um": [0, 0, None]}], id="shift-null"),
    pytest.param([{"channel": 1, "shift_um": 0.4}], id="shift-scalar"),
]


@pytest.mark.parametrize("moving", MALFORMED_MOVING)
def test_a_malformed_moving_list_is_an_alignment_error(tmp_path, moving):
    store = tmp_path / "C_dsr.ome.zarr"
    store.mkdir()
    sidecar.sidecar_path(store).write_text(json.dumps(_golden_with(moving=moving)))
    with pytest.raises(sidecar.AlignmentError, match="moving"):
        sidecar.read_alignment(sidecar.sidecar_path(store))
    with pytest.raises(sidecar.AlignmentError):
        sidecar.load_for_store(store)


def test_a_malformed_private_sidecar_is_an_alignment_error_too(tmp_path):
    store = tmp_path / "C_dsr.ome.zarr"
    store.mkdir()
    private = sidecar.private_sidecar_path(store)
    private.parent.mkdir(parents=True)
    private.write_text(
        json.dumps(_golden_with(store=os.path.realpath(store), moving=None))
    )
    with pytest.raises(sidecar.AlignmentError, match="moving"):
        sidecar.load_for_store(store)


def test_unknown_top_level_keys_and_an_empty_moving_list_are_accepted(tmp_path):
    path = tmp_path / "x.align.json"
    path.write_text(json.dumps(_golden_with(moving=[], future_key={"a": 1})))
    rec = sidecar.read_alignment(path)
    assert sidecar.shift_um_by_channel(rec) == {} and rec["future_key"] == {"a": 1}


def test_integer_shifts_and_channels_are_accepted(tmp_path):
    path = tmp_path / "x.align.json"
    moving = [{"channel": 2, "label": "c", "shift_um": [1, -2, 0]}]
    path.write_text(json.dumps(_golden_with(moving=moving)))
    rec = sidecar.read_alignment(path)
    assert sidecar.shift_um_by_channel(rec) == {2: (1.0, -2.0, 0.0)}


def test_a_file_written_by_the_manual_aligner_reads_the_same(tmp_path):
    """The manual aligner (0.1.1) wrote `version` LAST and unrounded floats."""
    text = json.dumps(
        {
            "store": str(tmp_path / "C_dsr.ome.zarr"),
            "shape_zyx": [16, 32, 32],
            "voxel_um": [0.2, 0.2, 0.2],
            "reference": 0,
            "reference_label": "a",
            "moving": [
                {"channel": 1, "label": "b", "shift_um": [0.123456789, -0.2, 1.0 / 3]}
            ],
            "method": "manual",
            "model": "translation",
            "axes_used": ["z", "y", "x"],
            "timepoints_used": [],
            "confidence": None,
            "spread_um": None,
            "created": "2026-12-01T10:00:00+0000",
            "tool_version": "0.1.1",
            "version": 1,
        },
        indent=2,
    )
    (tmp_path / "C_dsr.ome.zarr").mkdir()
    path = tmp_path / "C_dsr.align.json"
    path.write_text(text)
    rec = sidecar.read_alignment(path)
    assert list(rec)[-1] == "version" and rec["tool_version"] == "0.1.1"
    assert sidecar.shift_um_by_channel(rec) == {1: (0.123456789, -0.2, 1.0 / 3)}
    assert sidecar.load_for_store(tmp_path / "C_dsr.ome.zarr", SHAPE, VOX) == rec
    # opym's reader of the same file is the same function
    assert register.read_alignment(path) == rec
    # a manual file is protected from an automatic apply (opym-register) ...
    with pytest.raises(sidecar.AlignmentError, match="manual"):
        sidecar.write_alignment(tmp_path / "C_dsr.ome.zarr", golden_alignment())
    # ... and an explicit manual save replaces it, in RECORD_KEYS order
    new = sidecar.make_record(
        store=tmp_path / "C_dsr.ome.zarr",
        shape_zyx=SHAPE,
        voxel_um=VOX,
        reference=0,
        reference_label="a",
        moving=[(1, "b", (0.5, 0.0, 0.0))],
    )
    assert sidecar.save_manual(tmp_path / "C_dsr.ome.zarr", new) == path
    assert list(json.loads(path.read_text())) == list(sidecar.RECORD_KEYS)


def test_make_record_has_the_keys_in_order_and_rounds_to_four_places(tmp_path):
    rec = sidecar.make_record(
        store=tmp_path / "s.ome.zarr",
        shape_zyx=SHAPE,
        voxel_um=VOX,
        reference=0,
        reference_label="a",
        moving=[(1, "b", (1 / 3, 2 / 3, -1 / 7))],
        confidence=0.123456,
        spread_um=(0.123456, 0.0, 0.00004),
    )
    assert list(rec) == list(sidecar.RECORD_KEYS) and rec["version"] == 1
    assert rec["moving"][0]["shift_um"] == [0.3333, 0.6667, -0.1429]
    assert rec["confidence"] == 0.1235 and rec["spread_um"] == [0.1235, 0.0, 0.0]
    assert rec["voxel_um"] == [0.2, 0.2, 0.2]  # not rounded
    assert rec["store"] == str((tmp_path / "s.ome.zarr").resolve())
    assert rec["method"] == "manual" and rec["model"] == "translation"
    assert rec["created"] and rec["tool_version"].startswith("opym ")
    json.dumps(rec)  # plain JSON values only


def test_save_manual_is_atomic_and_leaves_no_temporary_file(tmp_path, monkeypatch):
    store = tmp_path / "C_dsr.ome.zarr"
    store.mkdir()
    rec = _record(store)
    path = sidecar.save_manual(store, rec)
    assert [p.name for p in tmp_path.iterdir() if ".tmp" in p.name] == []
    before = path.read_text()

    def boom(*a, **k):
        raise OSError("disk full")

    monkeypatch.setattr(os, "replace", boom)
    with pytest.raises(sidecar.AlignmentError, match="disk full"):
        sidecar.save_manual(store, _record(store, shift=(9.0, 0.0, 0.0)))
    assert path.read_text() == before  # the old file is intact
    assert [p.name for p in tmp_path.iterdir() if ".tmp" in p.name] == []
    with pytest.raises(sidecar.AlignmentError, match="version"):
        sidecar.save_manual(store, {**rec, "version": 2})


def test_write_alignment_still_protects_a_manual_file_and_stays_beside(tmp_path):
    store = tmp_path / "C_dsr.ome.zarr"
    store.mkdir()
    path = sidecar.save_manual(store, _record(store))
    with pytest.raises(sidecar.AlignmentError, match="manual"):
        sidecar.write_alignment(store, _record(store, method="phase_xcorr"))
    sidecar.write_alignment(store, _record(store, method="phase_xcorr"), force=True)
    assert sidecar.read_alignment(path)["method"] == "phase_xcorr"
    # an automatic file is replaced by the next automatic write
    sidecar.write_alignment(store, _record(store, shift=(1.0, 0.0, 0.0)))
    assert sidecar.shift_um_by_channel(sidecar.read_alignment(path)) == {
        1: (1.0, 0.0, 0.0)
    }
    assert not sidecar.private_dir().exists()


def test_register_reexports_the_moved_names():
    for name in (
        "SCHEMA_VERSION",
        "RECORD_KEYS",
        "AlignmentError",
        "sidecar_path",
        "read_alignment",
        "write_alignment",
        "_replace_blocker",
        "_tool_version",
    ):
        assert hasattr(register, name), name
    assert register.read_alignment is sidecar.read_alignment
    assert register.write_alignment is sidecar.write_alignment
    assert register.sidecar_path is sidecar.sidecar_path
    assert register.AlignmentError is sidecar.AlignmentError
    assert register.RECORD_KEYS is sidecar.RECORD_KEYS
    assert register.METHOD == sidecar.METHOD_AUTO and register.MODEL == sidecar.MODEL
    from opym.align import store as align_store

    assert register._Store is align_store.Store
    assert register.READ_THREADS == align_store.READ_THREADS == 16
