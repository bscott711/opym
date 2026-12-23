"""process_store, fresh path: a store is recompressed in place and nothing else changes."""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pytest
import zarr

import recompress_synth as synth
from opym.recompress import fsops, runner
from opym.recompress.journal import Journal
from opym.stream import bfill
from opym.stream.rawmirror import RAW_COMPRESSOR

OLD = 1_600_000_000
FAULTS = [
    "copying",
    "verified",
    "swapping",
    "pair-intent",
    "pair-mid",
    "exchanged",
    "swapped",
    "removing",
    "removed",
    "done",
]


def _no_exchange(a, b):
    raise fsops.ExchangeUnsupported(22, "refused")


METHODS = [
    pytest.param(fsops.exchange, "exchange", id="exchange"),
    pytest.param(_no_exchange, "pair", id="pair"),
]


def _age(root: Path) -> None:
    for dirpath, dirnames, filenames in os.walk(root):
        for n in dirnames + filenames:
            os.utime(os.path.join(dirpath, n), (OLD, OLD), follow_symlinks=False)
    os.utime(root, (OLD, OLD))


def _mtimes(root: Path) -> dict:
    return {
        f.relative_to(root).as_posix(): f.stat().st_mtime_ns
        for f in [root, *root.rglob("*")]
        if f.name
        not in (
            ".zarray",
            ".zattrs",
        )  # metadata files are rewritten; chunks and dirs are kept
    }


def _chunk_names(p0: Path) -> list[str]:
    return sorted(
        f.relative_to(p0).as_posix()
        for f in p0.rglob("*")
        if f.is_file() and f.name not in (".zarray", ".zattrs")
    )


@pytest.fixture
def leaf(tmp_path):
    d = tmp_path / "leaf"
    d.mkdir()
    return d


@pytest.fixture
def store(leaf):
    # stopped early: the last timepoint has one plane of four; t=1 lacks a middle plane
    s = synth.make_store(leaf, ny=32, nx=32, missing=((1, 2), (2, 1), (2, 2), (2, 3)))
    for f in (s / "p0").rglob("*"):  # smooth planes, so the codec shrinks them
        if f.is_file() and f.name[0] != ".":
            f.write_bytes((np.arange(32 * 32, dtype="<u2") // 64).tobytes())
    (s / ".opym_complete.json").write_text('{"complete": false}')
    (s / "p0" / ".zattrs").write_text('{"note": "kept"}')
    _age(s)
    return s


@pytest.fixture
def journal(tmp_path):
    return Journal(tmp_path / "journal")


def _opts(journal, tmp_path, **kw):
    kw.setdefault("settle_s", 0.0)
    kw.setdefault("registry_path", tmp_path / "none.sqlite3")
    return runner.Options(journal=journal, **kw)


@pytest.mark.parametrize(("exchange", "method"), METHODS)
def test_recompresses_in_place_and_changes_only_p0(
    store, leaf, journal, tmp_path, exchange, method
):
    other = synth.make_store(leaf, "cell_002_mNG_488nm.ome.zarr", seed=5)
    viewer = leaf / "viewer"
    (viewer / "x").mkdir(parents=True)
    (viewer / "x" / "f.bin").write_bytes(b"viewer")
    _age(other)
    _age(viewer)
    os.utime(leaf, (OLD, OLD))

    pixels = synth.read_pixels(store)
    sides = synth.side_files(store)
    zarray = json.loads((store / "p0" / ".zarray").read_text())
    names = _chunk_names(store / "p0")
    p0_zattrs = (store / "p0" / ".zattrs").read_bytes()
    bytes_before = sum((store / "p0" / n).stat().st_size for n in names)
    leaf_names = sorted(p.name for p in leaf.iterdir())
    mt_leaf, mt_store, mt_p0 = (
        leaf.stat().st_mtime_ns,
        store.stat().st_mtime_ns,
        _mtimes(store / "p0"),
    )
    other_before = (synth.tree(other), _mtimes(other))
    viewer_before = (synth.tree(viewer), _mtimes(viewer))

    result = runner.process_store(store, _opts(journal, tmp_path, exchange=exchange))

    assert result.action == "recompressed", result.reason
    assert result.swap_method == method
    assert np.array_equal(zarr.open(str(store))["p0"][:], pixels)
    new_zarray = json.loads((store / "p0" / ".zarray").read_text())
    assert new_zarray.pop("compressor") == RAW_COMPRESSOR.get_config()
    zarray.pop("compressor")
    assert new_zarray == zarray
    assert _chunk_names(store / "p0") == names
    assert (store / "p0" / ".zattrs").read_bytes() == p0_zattrs

    rec = journal.read(store)
    assert rec["state"] == "done"
    assert rec["swap_method"] == method
    assert rec["n_chunks"] == len(names)
    assert rec["bytes_before"] == bytes_before
    assert 0 < rec["bytes_after"] < rec["bytes_before"]
    assert rec["digest"]
    assert rec["mtimes_not_restored"] == []
    assert not runner.work_dir(store).exists()
    assert not (store / bfill.LOCK_NAME).exists()

    assert synth.side_files(store) == sides
    assert sorted(p.name for p in leaf.iterdir()) == leaf_names
    assert leaf.stat().st_mtime_ns == mt_leaf
    assert store.stat().st_mtime_ns == mt_store
    assert _mtimes(store / "p0") == mt_p0

    assert (synth.tree(other), _mtimes(other)) == other_before
    assert (synth.tree(viewer), _mtimes(viewer)) == viewer_before


def test_fault_points_in_order(store, journal, tmp_path):
    seen: list[str] = []
    opts = _opts(journal, tmp_path, fault=seen.append, exchange=_no_exchange)
    assert runner.process_store(store, opts).action == "recompressed"
    assert seen == FAULTS

    seen.clear()
    store2 = synth.make_store(store.parent, "cell_003_mNG_488nm.ome.zarr")
    _age(store2)
    runner.process_store(store2, _opts(journal, tmp_path, fault=seen.append))
    assert seen == [f for f in FAULTS if not f.startswith("pair")]
