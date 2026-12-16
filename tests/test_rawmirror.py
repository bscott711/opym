"""The live stream's raw store: `p0` is Blosc zstd, the small arrays are not, a reopen keeps its codec."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import zarr

from opym.stream import rawmirror

NZ, NY, NX = 3, 8, 10


def _zarray(store: Path, name: str) -> dict:
    return json.loads((store / name / ".zarray").read_text())


def _volume(seed: int) -> np.ndarray:
    return np.random.default_rng(seed).integers(
        0, 4000, size=(NZ, NY, NX), dtype=np.uint16
    )


def _create(store: Path, n_t: int = 3) -> zarr.Array:
    return rawmirror.create_channel_store(
        store,
        num_timepoints=n_t,
        shape_zyx=(NZ, NY, NX),
        dtype="uint16",
        z_step_um=0.5,
        session_id="s1",
    )


def test_a_new_store_has_a_zstd_blosc_pixel_array_and_plain_small_arrays(tmp_path):
    store = tmp_path / "cell_488.ome.zarr"
    _create(store)
    comp = _zarray(store, "p0")["compressor"]
    assert comp == {
        "id": "blosc",
        "cname": "zstd",
        "clevel": 1,
        "shuffle": 1,
        "blocksize": 0,
    }
    # chunk shape and layout are the acquisition writer's
    meta = _zarray(store, "p0")
    assert meta["chunks"] == [1, 1, NY, NX] and meta["dimension_separator"] == "/"
    assert _zarray(store, "t_epoch_s")["compressor"] is None
    z = _zarray(store, "z")
    assert z["compressor"]["cname"] == "lz4"  # zarr's default, unchanged
    assert z["shape"] == [NZ]


def test_timepoints_round_trip_exactly(tmp_path):
    store = tmp_path / "cell_488.ome.zarr"
    arr = _create(store)
    vols = [_volume(i) for i in range(3)]
    for t, v in enumerate(vols):
        rawmirror.write_timepoint(arr, t, v)
    back = zarr.open_array(str(store / "p0"), mode="r")
    for t, v in enumerate(vols):
        assert np.array_equal(back[t], v)
    rawmirror.write_planes(arr, 0, 1, vols[2][:2])
    back = zarr.open_array(str(store / "p0"), mode="r")
    assert np.array_equal(back[0, 1:3], vols[2][:2])


def test_an_existing_uncompressed_store_keeps_its_codec_and_stays_usable(tmp_path):
    """A session resumed across the upgrade: zarr 2 reopens the array as it is."""
    store = tmp_path / "cell_488.ome.zarr"
    store.mkdir()
    old = zarr.open(
        str(store / "p0"),
        mode="a",
        shape=(3, NZ, NY, NX),
        chunks=(1, 1, NY, NX),
        dtype=np.dtype("uint16"),
        compressor=None,
        dimension_separator="/",
    )
    first = _volume(1)
    old[0] = first
    arr = _create(store)
    assert _zarray(store, "p0")["compressor"] is None
    assert arr.compressor is None
    assert np.array_equal(arr[0], first)
    second = _volume(2)
    rawmirror.write_timepoint(arr, 1, second)
    back = zarr.open_array(str(store / "p0"), mode="r")
    assert np.array_equal(back[0], first) and np.array_equal(back[1], second)
    assert _zarray(store, "p0")["compressor"] is None
