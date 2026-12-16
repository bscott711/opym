# Ruff style: Compliant
"""Write an aligned copy of a store: a new OME-Zarr in which the moving channels
already carry their shift.

The source store is only read. A channel with no shift is copied chunk for chunk; a
shifted channel is shifted at level 0 and its coarser levels are rebuilt from that with
the pipeline's 2x block mean (`opym.ome_zarr_writer.downsample2`), so every level agrees
with level 0. The copy is built in `<out>.partial` and renamed when complete. Both zarr
2 and zarr 3 write the copy (as a zarr-format-2 store). The alignment is a sidecar
record (`opym.align.sidecar`).

Light: zarr and scipy are imported inside the functions that need them.
"""

from __future__ import annotations

import json
import os
import shutil

import numpy as np

from opym.ome_zarr_writer import downsample2
from opym.store import aligned_store_name, read_attrs

from . import sidecar
from .shift import shift_volume
from .store import Store

ATTRS_KEY = "chanalign"  # the group attribute that records how the copy was made


class ExportError(Exception):
    pass


def _zarr3() -> bool:
    import zarr

    return int(zarr.__version__.split(".")[0]) >= 3


def default_out_path(store: Store) -> str:
    stem = os.path.basename(store.path.rstrip("/"))
    for suffix in (".ome.zarr", ".zarr"):
        if stem.endswith(suffix):
            stem = stem[: -len(suffix)]
            break
    return os.path.join(
        os.path.dirname(sidecar.sidecar_path(store.path)), aligned_store_name(stem)
    )


def _tree_bytes(path: str) -> int:
    return sum(
        os.path.getsize(os.path.join(d, f)) for d, _, fs in os.walk(path) for f in fs
    )


def export_steps(
    store: Store,
    record: dict,
    out_path: str,
    snap: bool = False,
    check_space: bool = True,
):
    """Generator that writes the aligned copy and yields (done, total) after every
    (t, c) volume. `record` is the store's sidecar record."""
    import zarr

    zarr3 = _zarr3()
    out_path = os.path.abspath(out_path)
    real_src = os.path.realpath(store.path)
    if out_path == real_src or out_path.startswith(real_src + os.sep):
        raise ExportError("the aligned copy cannot be written inside the source store")
    if os.path.exists(out_path):
        raise ExportError(
            f"{out_path} already exists; remove it or choose another name"
        )
    sidecar.check_matches(record, store.shape_zyx(0), store.voxel_um(0))
    attrs = read_attrs(store.path)
    if "multiscales" not in attrs:
        raise ExportError(
            f"{store.path}: export needs multiscales at the store root "
            "(a layout-3 store is not supported)"
        )
    partial = out_path + ".partial"
    if os.path.exists(partial):
        shutil.rmtree(partial)
    parent = os.path.dirname(out_path)
    os.makedirs(parent, exist_ok=True)
    if check_space:
        need = int(_tree_bytes(store.path) * 1.1)
        free = shutil.disk_usage(parent).free
        if free < need:
            raise ExportError(
                f"not enough space in {parent}: need about {need / 2**30:.0f} GB, "
                f"{free / 2**30:.0f} GB free"
            )

    vox0 = np.asarray(store.voxel_um(0), dtype=float)
    by_channel = sidecar.shift_um_by_channel(record)
    shifts = {}
    for c in range(store.n_c):
        v = np.asarray(by_channel.get(c, (0.0, 0.0, 0.0)), dtype=float) / vox0
        shifts[c] = np.round(v) if snap else v
    effective = {c: (shifts[c] * vox0).tolist() for c in shifts}

    src_root = zarr.open_group(store.path, mode="r")
    dst = (
        zarr.open_group(partial, mode="w", zarr_format=2)
        if zarr3
        else zarr.open_group(partial, mode="w", zarr_version=2)
    )
    dst.attrs.update(json.loads(json.dumps(dict(src_root.attrs))))
    dst.attrs[ATTRS_KEY] = {
        "version": sidecar.tool_version(),
        "source": real_src,
        "reference": int(record["reference"]),
        "applied_shift_um_zyx": {str(c): effective[c] for c in effective},
        "snapped_to_whole_voxels": snap,
    }
    ms = attrs["multiscales"][0]
    outs = []
    for k, ds in enumerate(ms["datasets"]):
        src = store.arrays[k]
        if zarr3:
            out = dst.create_array(
                ds["path"],
                shape=src.shape,
                chunks=src.chunks,
                dtype=src.dtype,
                compressors=src.compressors,
                fill_value=src.fill_value,
                chunk_key_encoding={"name": "v2", "separator": "/"},
            )
        else:
            out = dst.create_dataset(
                ds["path"],
                shape=src.shape,
                chunks=src.chunks,
                dtype=src.dtype,
                compressor=src.compressor,
                fill_value=src.fill_value,
                dimension_separator="/",
            )
        outs.append(out)
    total = store.n_t * store.n_c
    done = 0

    def index(t, c):
        return tuple(
            t if n == "t" else c if n == "c" else slice(None) for n in store.names
        )

    for t in range(store.n_t):
        for c in range(store.n_c):
            idx = index(t, c)
            if not np.any(shifts[c]):
                for k in range(store.n_levels):
                    outs[k][idx] = store.arrays[k][idx]
            else:
                vol = shift_volume(store.volume(0, t, c), shifts[c])
                for k in range(store.n_levels):
                    if k:
                        vol = downsample2(vol)
                        if vol.shape != tuple(store.shape_zyx(k)):
                            raise ExportError(
                                f"level {k} would be {vol.shape}, "
                                f"the source has {store.shape_zyx(k)}"
                            )
                    outs[k][idx] = vol
            done += 1
            yield done, total
    os.rename(partial, out_path)


def export_aligned(
    store: Store, record: dict, out_path: str, snap: bool = False, progress=None
) -> str:
    """Write the aligned copy of `store` from the sidecar `record`; returns its path."""
    for done, total in export_steps(store, record, out_path, snap=snap):
        if progress is not None:
            progress(done, total)
    return os.path.abspath(out_path)
