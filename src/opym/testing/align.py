# Ruff style: Compliant
"""Golden vector of the channel-alignment sidecar (schema version 1).

`GOLDEN_ALIGNMENT` is the cross-repo contract (argus-desktop's tests read the same
file). A sidecar `<stem>.align.json` sits beside a viewer store;
`opym.align.sidecar.read_alignment` must return it unchanged and
`opym.align.sidecar.make_record` (`opym.register.alignment_record`) must produce
exactly its keys, in this order. If a value has to change, the sidecar format
changed: fix argus-desktop (`napari_open.py`), chimerax-ngff (`alignment.py`) and
opym-dashboard (`viewer_links.py`) too.

`PRIVATE_PATH_GOLDEN` pins the per-user private sidecar path (the fallback when the
store's folder is not writable): `opym.align.sidecar.private_sidecar_path(store)`
with `XDG_DATA_HOME=xdg_data_home` must equal `path`. Deployed readers compute the
same formula (`<stem>-<sha256(realpath)[:12]>.align.json`), so it must not change.

Numpy-free: plain JSON values.
"""

from __future__ import annotations

import copy

GOLDEN_ALIGNMENT = {
    "version": 1,
    "store": "/x/viewer/x_dsr.ome.zarr",
    "shape_zyx": [8, 16, 16],
    "voxel_um": [0.136] * 3,
    "reference": 0,
    "reference_label": "GFP",
    "moving": [{"channel": 1, "label": "mSc", "shift_um": [1.7, -0.15, -0.26]}],
    "method": "phase_xcorr",
    "model": "translation",
    "axes_used": ["z", "y", "x"],
    "timepoints_used": [0, 50, 99],
    "confidence": 0.86,
    "spread_um": [0.2, 0.2, 0.1],
    "created": "2026-10-26T12:00:00",
    "tool_version": "0.1.0",
}

PRIVATE_PATH_GOLDEN = {
    "xdg_data_home": "/x",
    # need not exist: the realpath of a missing path is itself
    "store": "/mmfs1/scratch/lab/viewer/Cell_001_dsr.ome.zarr",
    "path": "/x/chanalign/alignments/Cell_001_dsr-10c764dded7d.align.json",
}


def golden_alignment() -> dict:
    """A fresh deep copy of `GOLDEN_ALIGNMENT`."""
    return copy.deepcopy(GOLDEN_ALIGNMENT)
