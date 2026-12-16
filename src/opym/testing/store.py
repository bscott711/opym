# Ruff style: Compliant
"""A tiny layout-3 processed store for consumers' tests.

`golden_layout3_attrs()` is the attribute tree `create_processed_store` writes,
built by the writer's own helpers (numpy only). `write_golden_store(path)` writes
a real store with `create_processed_store` (zarr, numcodecs and ome-types, imported
lazily: the `opym[server]` stack), fills it, and marks it complete.
`write_golden_attrs(path)` writes only the JSON (`.zgroup`, `.zattrs`, the progress
record and each pyramid level's `.zarray` shape), which is all the zarr-free readers
in `opym.store` need.

A golden once product (`opym.store.once_product`): `GOLDEN_ONCE_MARKER_JSON` is the
marker's bytes (the fields `opym.dealias_lane.run_once_prod` writes, finished short:
3 of 4 declared timepoints), `golden_once_marker()` a fresh dict of it, and
`write_golden_once_store(path)` the golden store with every (t, c) written, progress
`complete` and that marker. If a vector has to change, the marker contract changed:
fix the reader's consumers (bioimaging) too.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from opym.ome_zarr_writer import PYRAMID_LEVELS, _multiscales, _omero
from opym.store import DSR_SERIES, LAYOUT_KEY, MIP_SERIES, ONCE_MARKER, PROGRESS_NAME

GOLDEN_NAME = "golden_dsr.ome.zarr"
GOLDEN_N_T = 3
GOLDEN_N_C = 2
GOLDEN_SHAPE_ZYX = (8, 16, 16)
GOLDEN_LABELS = ("GFP 488", "mScarlet 561")
GOLDEN_VOXEL_UM = 0.136
GOLDEN_TIME_INTERVAL_S = 7.5
# Timepoints with every channel written (the third has channel 0 only).
GOLDEN_FRAME_COUNT = GOLDEN_N_T  # `opym.store.frame_count`: t, the first axis
GOLDEN_DONE = ([0, 0], [0, 1], [1, 0], [1, 1], [2, 0])

# --- the golden once product -------------------------------------------------------

GOLDEN_ONCE_ROUTE_VERSION = "once-d09-1"
GOLDEN_ONCE_N_T_DECLARED = 4  # finished short: the store holds the first 3 of 4
GOLDEN_ONCE_DONE = tuple([t, c] for t in range(GOLDEN_N_T) for c in range(GOLDEN_N_C))
# The marker as `run_once_prod` writes it, and its bytes (`json.dumps(.., indent=1)`).
# Literal on purpose: a field the writer renames or drops shows up here.
_GOLDEN_ONCE_MARKER = {
    "created_by": "opym.dealias_lane.run_once_prod",
    "version": 2,
    "route_version": GOLDEN_ONCE_ROUTE_VERSION,
    "raw_stores": [
        "/data/20261204/golden_GFP_488.ome.zarr",
        "/data/20261204/golden_mScarlet_561.ome.zarr",
    ],
    "raw_shape_tzyx": [GOLDEN_ONCE_N_T_DECLARED, 12, 48, 16],
    "geometry": {"xy_um": 0.136, "dz_um": 0.5, "theta_deg": 60.0},
    "shape_zyx": list(GOLDEN_SHAPE_ZYX),
    "n_t": GOLDEN_N_T,
    "n_t_declared": GOLDEN_ONCE_N_T_DECLARED,
    "n_t_used": GOLDEN_N_T,
    "n_c": GOLDEN_N_C,
    "channel_labels": list(GOLDEN_LABELS),
    "settings": {
        "route": "once_prod",
        "omw_frame": "raw",
        "mask": "otf",
        "floor": 0.01,
        "out_pitch_um": None,
        "k_edge": "scan_edge_support",
        "edge_erosion": 3,
        "camera_offset": 100.0,
    },
    "psf_dz_um": 0.1,
    "psf_sha1": ["0123456789abcdef0123456789abcdef01234567"] * GOLDEN_N_C,
    "decon": "omw_torch.opym.OpymDecon",
    "decon_params": {"preset": "prod"},
    "provenance": {
        "opym_commit": "0000000",
        "opym_dirty": False,
        "omw_torch_commit": "0000000",
        "psf": [
            {
                "path": "/data/PSF/golden_psf.tif",
                "sha1": "0123456789abcdef0123456789abcdef01234567",
            }
        ],
        "decon_preset": "prod",
        "k_edge": "scan_edge_support",
        "erosion_um": 1.5,
    },
    "timepoint_index": "acquisition (product t = raw t)",
    "edge_mask": "first timepoint of channel 0 (> 0), every channel and "
    "timepoint; k: e*dc from the hull (scan_edge_support, D09)",
    "created_at": "2026-12-05T12:00:00Z",
    "completed_at": "2026-12-05T12:30:00Z",
}
GOLDEN_ONCE_MARKER_JSON = json.dumps(_GOLDEN_ONCE_MARKER, indent=1)


def golden_once_marker() -> dict:
    """A fresh copy of the golden once marker (what `once_product` returns for
    `write_golden_once_store`)."""
    return json.loads(GOLDEN_ONCE_MARKER_JSON)


def golden_layout3_attrs(*, legacy_red: bool = False) -> dict[str, dict]:
    """Group attributes of the golden store by path relative to its root
    ("" is the root, "0" the DSR series, "1" its Z-MIP). With `legacy_red`,
    channel 1 names FF3D3D, as stores written before 2026-09-26 do."""
    name = GOLDEN_NAME.removesuffix(".ome.zarr").removesuffix("_dsr")
    labels = list(GOLDEN_LABELS)

    def omero(n):
        om = _omero(n, GOLDEN_N_C, labels)
        if legacy_red:
            om["channels"][1]["color"] = "FF3D3D"
        return om

    def ms(n, levels):
        return _multiscales(n, levels, GOLDEN_VOXEL_UM, GOLDEN_TIME_INTERVAL_S)

    root_ms = ms(name, PYRAMID_LEVELS)
    for ds in root_ms[0]["datasets"]:
        ds["path"] = f"{DSR_SERIES}/{ds['path']}"
    return {
        "": {LAYOUT_KEY: 3, "multiscales": root_ms, "omero": omero(name)},
        DSR_SERIES: {"multiscales": ms(name, PYRAMID_LEVELS), "omero": omero(name)},
        MIP_SERIES: {
            "multiscales": ms(f"{name} Z-MIP", 1),
            "omero": omero(f"{name} Z-MIP"),
        },
        "OME": {"series": [DSR_SERIES, MIP_SERIES]},
    }


def _progress(state: str = "running", done=GOLDEN_DONE) -> dict:
    return {
        "state": state,
        "n_t": GOLDEN_N_T,
        "n_c": GOLDEN_N_C,
        "done": [list(d) for d in done],
        "updated_at": 0.0,
    }


def write_golden_attrs(path: Path | str, *, legacy_red: bool = False) -> Path:
    """The golden store's JSON only (no arrays, no zarr), enough for `opym.store`."""
    path = Path(path)
    for rel, attrs in golden_layout3_attrs(legacy_red=legacy_red).items():
        group = path / rel
        group.mkdir(parents=True, exist_ok=True)
        (group / ".zgroup").write_text(json.dumps({"zarr_format": 2}))
        (group / ".zattrs").write_text(json.dumps(attrs))
    for series, z in ((DSR_SERIES, GOLDEN_SHAPE_ZYX[0]), (MIP_SERIES, 1)):
        for level in range(PYRAMID_LEVELS if series == DSR_SERIES else 1):
            shape = [
                GOLDEN_N_T,
                GOLDEN_N_C,
                z,
                GOLDEN_SHAPE_ZYX[1] >> level,
                GOLDEN_SHAPE_ZYX[2] >> level,
            ]
            arr = path / series / str(level)
            arr.mkdir(parents=True, exist_ok=True)
            (arr / ".zarray").write_text(json.dumps({"zarr_format": 2, "shape": shape}))
    (path / PROGRESS_NAME).write_text(json.dumps(_progress()))
    return path


def write_golden_store(
    path: Path | str | None = None, *, root: Path | str | None = None
):
    """Write the golden store with `create_processed_store` and fill the timepoints
    `GOLDEN_DONE` lists with `golden_volume(t, c)`. Pass `path` (the store) or `root`
    (a directory to put `GOLDEN_NAME` in). Returns the store path."""
    from opym.ome_zarr_writer import (
        create_processed_store,
        write_progress,
        write_timepoint,
    )

    if path is None:
        if root is None:
            raise ValueError("pass path or root")
        path = Path(root) / GOLDEN_NAME
    path = Path(path)
    create_processed_store(
        path,
        n_t=GOLDEN_N_T,
        n_c=GOLDEN_N_C,
        shape_zyx=GOLDEN_SHAPE_ZYX,
        channel_labels=list(GOLDEN_LABELS),
        voxel_um=GOLDEN_VOXEL_UM,
        time_interval_s=GOLDEN_TIME_INTERVAL_S,
    )
    for t, c in GOLDEN_DONE:
        write_timepoint(path, t, c, golden_volume(t, c))
    write_progress(
        path, n_t=GOLDEN_N_T, n_c=GOLDEN_N_C, done=list(GOLDEN_DONE), state="running"
    )
    return path


def golden_volume(t: int, c: int) -> np.ndarray:
    """The uint16 (z, y, x) volume written at (t, c): 1 + 1000 t + 100 c + z."""
    z = np.arange(GOLDEN_SHAPE_ZYX[0], dtype=np.uint16)[:, None, None]
    base = np.uint16(1 + 1000 * t + 100 * c)
    return np.broadcast_to(base + z, GOLDEN_SHAPE_ZYX).copy()


def write_golden_once_store(
    path: Path | str | None = None,
    *,
    root: Path | str | None = None,
    arrays: bool = True,
) -> Path:
    """The golden once product: the golden store with every (t, c) of
    `GOLDEN_ONCE_DONE` written (`golden_volume`), progress `complete`, and the
    marker `GOLDEN_ONCE_MARKER_JSON` at its root (`opym.store.ONCE_MARKER`). Pass
    `path` (the store, e.g. a dataset's `viewer/<leaf>_dsr.ome.zarr`) or `root` (a
    directory to put `GOLDEN_NAME` in). `arrays=False` writes the JSON only
    (`write_golden_attrs`, numpy only), enough for `once_product`. Returns the path."""
    if path is None:
        if root is None:
            raise ValueError("pass path or root")
        path = Path(root) / GOLDEN_NAME
    path = Path(path)
    done = [list(d) for d in GOLDEN_ONCE_DONE]
    if arrays:
        from opym.ome_zarr_writer import write_progress, write_timepoint

        write_golden_store(path)
        for t, c in done:
            if [t, c] not in [list(d) for d in GOLDEN_DONE]:
                write_timepoint(path, t, c, golden_volume(t, c))
        (path / ONCE_MARKER).write_text(GOLDEN_ONCE_MARKER_JSON)
        write_progress(
            path, n_t=GOLDEN_N_T, n_c=GOLDEN_N_C, done=done, state="complete"
        )
    else:
        write_golden_attrs(path)
        (path / ONCE_MARKER).write_text(GOLDEN_ONCE_MARKER_JSON)
        (path / PROGRESS_NAME).write_text(json.dumps(_progress("complete", done)))
    return path
