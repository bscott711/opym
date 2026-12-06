# Ruff style: Compliant
"""One entry point for the `once_prod` route: an acquisition's raw stores in, one
product-layout OME-Zarr out.

`run_once_prod(raw_stores, out_store, psf=..., decon=..., out_root=...)` reads the
raw stores the stream receiver writes (one per channel, `p0` `(T, Z, Y, X)` uint16,
the un-rotated camera frame; `opym.stream.rawmirror`) and writes the store the live
lane writes as `viewer/<base>_dsr.ome.zarr` (`opym.ome_zarr_writer`: bioformats2raw
layout, series 0 the DSR pyramid of `PYRAMID_LEVELS` levels as `downsample2` builds
them, series 1 the Z-MIP, the OME-XML, `.opym_live.json`; channel 1 magenta; then the
raw stores' acquisition times via `opym.timeline.sync_processed`). Timepoint `t` of
the acquisition is timepoint `t` of the product, whichever timepoints a run writes.

An old OME-TIFF (Micro-Manager MMStack) acquisition goes in through
`opym.dealias_tiff.open_tiff_raw(master)` in place of `raw_stores`: it yields the same
un-rotated `(Z, Y, X)` volume per (t, c) (the crop PetaKit deskewed), its own z step,
labels, times and completeness rule, and from there the staging, route and writer
are the ones below. Its record has `raw_stores` = `[master]` plus `raw_input` (the
files, the crop and channel provenance); a zarr record has no `raw_input`.

Per (t, c) volume, on the device: the raw volume is staged as
`rot90(p0[t], 1, (1, 2))` (the canonical handedness; the decon frame
`orient_zyx_for_decon_tiff` gives), then `opym.dealias_route.prepare_route` with
`omw_frame="raw"`, otf mask, floor 1e-2 at the 0.136 um output pitch (recover once onto
0.136 um in the raw frame, deconvolve there, exact shear onto PetaKit's DSR grid of the
coarse stack; D06), then the pyramid and the Z-MIP. Plans are built once per distinct
PSF and reused for every channel and timepoint that uses it. Reads are prefetched and
writes run behind the next volume's GPU work.

Edge mask (as production, `run_live_zarr.m` `ftpMaskZeros`): built once from the
first timepoint (t = 0) of channel 0 as stored, `first > 0` in the staged frame, and
handed to the deconvolution as `support=` for every channel and timepoint (the
deconvolution erodes it, `prepare_route` docstring). Mapping onto the recovered grid:
recovered plane `i` lies at `i * o / dc` coarse planes from coarse plane 0 (`o` the
output pitch, `dc` the acquired step); it counts as acquired at `(v, u)` when both
coarse planes around it (`floor` and `ceil` of that position, the last coarse plane
for positions past it) are. Rows and columns map one to one. Along k it is ANDed
with `dealias_route.scan_edge_support` (D09): the decon erodes `e` planes of its own
grid, only `e*o` along k, and its box runs past the hull at the far face, so the
support is cut back such that the result keeps production's `e*dc` (1.5 um at
0.5 um) from the hull on both scan faces, to within half a recovered plane; v and u
keep the decon's `e` pixels, as production. A first volume that is `> 0`
everywhere (every real acquisition: the camera offset) gives that k support alone,
`(Kf, 1, 1)`; only a zero-filled region of the first volume adds to it. A script
that calls the route directly gets the same result by ANDing
`scan_edge_support(K, Kf, dc, o)` into the `support` its decon receives
(`_EdgeSupport` does exactly that with an all-True first volume).

Resumable: `.opym_live.json`'s `done` list is the record, and a (t, c) enters it only
after every pyramid level and the MIP of that volume are written, so a crash leaves
the volume unrecorded and the next run writes it again. A run skips what is recorded.
The store is `complete` once every (t, c) of the product's T is recorded; until then
it stays `running`. A caller's `gate(t)` (called before each timepoint; it may block
to pause) stops a run cleanly by returning False, and `on_progress(t)` reports each
timepoint once it is recorded.

Finished short (`n_timepoints`): an aborted acquisition is processed over a prefix of
its timepoints. The product's T is that prefix, so `complete` is honest; the raw
stores' declared T is kept in the record. The rule below for timepoints that have not
arrived holds inside the prefix.

The record (`opym.store.ONCE_MARKER`, `.opym_dealias_lane.json` at the store root;
it moves with the store when it is renamed): `created_by`, `route_version`
(`ROUTE_VERSION`, bumped whenever pixel values change), the inputs (raw stores and
shape, geometry, labels, settings, PSF sha1, decon type and parameters), the caller's
`provenance` dict verbatim, `n_t_declared` / `n_t_used`, and `created_at` /
`completed_at` (ISO UTC; `completed_at` is set just before the progress turns
`complete`). A resume must match every input field. `provenance` (commits) is not
one: a resume under another provenance keeps the original and appends
`{"at", "provenance", "from_t"}` to `provenance_resumes` before its first volume
is recorded, so a deploy that changes only commits does not strand a store.
`opym.store.once_product(store)` is the reader: the record when the store is a
finished once product, else None. The pipeline (bioimaging) consults it so that it
never re-processes or exports over a once product.

Timepoints that have not arrived (an aborted acquisition, or one still being
acquired): zarr reads a missing chunk as zeros, so before reading, a timepoint must
have every chunk file of `p0[t]` on disk in every channel (`raw_timepoint_present`).
One that does not is skipped in every channel: not written, not recorded (listed in
`LaneResult.missing`), so the store is not `complete` and a later run, once the data
is there, writes it. Chunk presence, not the acquisition times: `t_epoch_s` is NaN
for a volume whose time could not be recorded (an old rig sends milliseconds) even
when its planes arrived. The receiver writes every plane, so a chunk is absent only
when its plane did not arrive. A writer that leaves out chunks equal to the fill
value (zarr 3's default `write_empty_chunks=False`) would make an all-zero plane
look absent; a camera plane carries the offset and is never all zero, and such a
volume would only be held back (the store stays `running`), never filled with
zeros.

Safety (checked before anything is written): `out_root` must be given; the store must
lie inside it, must not overlap any raw store (inside one, or containing one), must
not lie inside another zarr store, and must not exist unless this function created it
(its `.opym_dealias_lane.json` record, checked against the run's inputs). Under the
dataset trees (`/mmfs1`, `/mmfs2`) it is refused unless `allow_dataset_tree=True`,
and with it production's own product path `<dataset>/viewer/<base>_dsr.ome.zarr` is
refused (the live lane and the backfill write and adopt that store). The roll
writes `<dataset>/viewer/.once/<base>_dsr.ome.zarr` (`out_root` that `.once` folder),
which is allowed: the store has its final folder name, so its multiscales, omero and
OME-XML names are production's (`<base>`) and a later rename into `viewer/` changes
nothing inside it.
Nothing is ever overwritten or deleted: a new store is built under a temporary
parent next to it and renamed into place. The rename fails if a non-empty `out`
appeared after the check; an EMPTY directory that appeared meanwhile is replaced by
the rename (POSIX `rename`), which loses nothing.

The deconvolution is injected (`decon`, the `prepare_route` contract); the library
never imports an implementation. `load_decon(psf_path, preset)` builds production's
(the PSF clean-up and `omw_torch.opym_decon`), importing `omw_torch` only when called;
the command line (`python -m opym.dealias_lane`) uses it.

Light base: numpy only at module top; zarr and torch are imported inside functions.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import time
import uuid
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from opym.dealias import OPMGeometry, _cuda_usable
from opym.decon_config import DECON_EDGE_EROSION, XY_PIXEL_SIZE_UM
from opym.store import (
    CHUNKS_ZYX,
    DSR_SERIES,
    DSR_STORE_SUFFIX,
    ONCE_CREATED_BY,
    ONCE_MARKER,
    PYRAMID_LEVELS,
    VIEWER_DIR,
    dsr_store_name,
    read_progress,
)
from opym.utils import dsr_shape_zyx

logger = logging.getLogger(__name__)

__all__ = [
    "CREATED_BY",
    "LaneRefused",
    "LaneResult",
    "MARKER_NAME",
    "ROUTE_SETTINGS",
    "ROUTE_VERSION",
    "check_output_location",
    "first_timepoint_support",
    "load_decon",
    "raw_geometry",
    "raw_timepoint_present",
    "recovered_support",
    "run_once_prod",
]

# The record's contract lives in opym.store (`once_product` reads it).
CREATED_BY = ONCE_CREATED_BY
MARKER_NAME = ONCE_MARKER
# The marker's `route_version`: bump it whenever the route's pixel values change
# (a store with another version is not resumed, and the pipeline tells products
# apart by it).
ROUTE_VERSION = "once-d09-1"
# The dataset trees: raw acquisitions and their products live under these.
DATASET_ROOTS = (Path("/mmfs1"), Path("/mmfs2"))
SHEET_ANGLE_DEG = 60.0  # opym.stream.live_zarr.SHEET_ANGLE_DEG
# The `once_prod` route as chosen (Follow-up 10): recover once onto 0.136 um in the
# raw frame, otf mask with floor 1e-2, deconvolve there (D06), production decon.
ROUTE_SETTINGS = {
    "route": "once_prod",
    "omw_frame": "raw",
    "mask": "otf",
    "floor": 1e-2,
    "out_pitch_um": None,  # = xy, the product's 0.136 um grid
    # k edge: production's e acquired planes from the hull, both faces (D09); a
    # store written before D09 differs here and is not resumed
    "k_edge": "scan_edge_support",
    "edge_erosion": DECON_EDGE_EROSION,
}


class LaneRefused(ValueError):
    """The output location breaks a safety rule; nothing was written."""


# --- where the product may go ------------------------------------------------------


def _within(p: Path, root: Path) -> bool:
    return p == root or root in p.parents


def _is_zarr_dir(p: Path) -> bool:
    return any((p / n).is_file() for n in (".zgroup", ".zarray", "zarr.json"))


def check_output_location(
    out_store,
    out_root,
    raw_stores: Sequence,
    *,
    allow_dataset_tree: bool = False,
    dataset_roots: Sequence | None = None,
) -> Path:
    """The resolved product path, or `LaneRefused`. Reads the file system only.

    `out_store` relative is taken inside `out_root`; absolute, it must lie inside it.
    Refused: no `out_root`; a store not named `*.ome.zarr`; a store that is a raw
    store, lies inside one or contains one; a store inside another zarr store (any
    ancestor with zarr metadata or named `*.ome.zarr`); a store under a dataset tree
    (`DATASET_ROOTS`) unless `allow_dataset_tree`; with `allow_dataset_tree`, also
    production's own product path, `<dataset>/viewer/<base>_dsr.ome.zarr` (`<base>`
    the dataset folder's name or the raw stores' base name): the live lane and the
    backfill write and adopt that store. Whether an existing store may be resumed is
    `run_once_prod`'s check (its record)."""
    if out_root is None or str(out_root).strip() == "":
        raise LaneRefused("out_root must be given explicitly")
    root = Path(out_root).expanduser().resolve()
    out = Path(out_store).expanduser()
    out = (out if out.is_absolute() else root / out).resolve()
    if not _within(out, root) or out == root:
        raise LaneRefused(f"{out} is not inside out_root {root}")
    if not out.name.endswith(".ome.zarr"):
        raise LaneRefused(f"{out.name}: the product store must be named *.ome.zarr")
    for r in raw_stores:
        rr = Path(r).expanduser().resolve()
        if _within(out, rr) or _within(rr, out):
            raise LaneRefused(f"{out} overlaps the raw store {rr}")
        if _within(root, rr):
            raise LaneRefused(f"out_root {root} is inside the raw store {rr}")
    for anc in out.parents:
        if _is_zarr_dir(anc) or anc.name.endswith(".ome.zarr"):
            raise LaneRefused(f"{out} would lie inside the zarr store {anc}")
    roots = DATASET_ROOTS if dataset_roots is None else dataset_roots
    for dr in roots:
        dr = Path(dr).resolve()
        if _within(out, dr) and not allow_dataset_tree:
            raise LaneRefused(
                f"{out} is under the dataset tree {dr}; pass allow_dataset_tree=True "
                "(with out_root that location) to write there"
            )
    if allow_dataset_tree and out.parent.name == VIEWER_DIR:
        bases = {out.parent.parent.name} | {_raw_base(Path(r)) for r in raw_stores}
        if out.name in {dsr_store_name(b) for b in bases}:
            raise LaneRefused(
                f"{out} is production's product path ({VIEWER_DIR}/<base>"
                f"{DSR_STORE_SUFFIX}); name the lane's store differently"
            )
    return out


# --- inputs ----------------------------------------------------------------------


def raw_geometry(
    raw_store,
    *,
    dz_um: float | None = None,
    xy_um: float = XY_PIXEL_SIZE_UM,
    theta_deg: float = SHEET_ANGLE_DEG,
) -> OPMGeometry:
    """The staged-frame geometry of a raw store: the z step from its `z` coordinate
    array (`opym.metadata.parse_zarr_z_step_from_store`, the only geometry the rig
    records) unless `dz_um` is given; the camera pixel and sheet angle as production
    (0.136 um, 60 deg)."""
    if dz_um is None:
        from opym.metadata import parse_zarr_z_step_from_store

        dz_um = parse_zarr_z_step_from_store(Path(raw_store))
        if dz_um is None:
            raise ValueError(
                f"{raw_store}: no usable z coordinate array; pass the geometry"
            )
    return OPMGeometry(
        xy_um=float(xy_um),
        dz_um=float(dz_um),
        theta_deg=float(theta_deg),
        tilt_axis=2,
        tilt_sign=-1,
    )


def _channel_label(store: Path) -> str:
    """`<base>_<Channel>_<wavelength>.ome.zarr` -> `<Channel>_<wavelength>` (the
    receiver's naming, `rawmirror.store_path_for_channel`); else the store's name."""
    from opym.timeline import _CHANNEL_TAIL

    name = store.name.removesuffix(".ome.zarr")
    parts = name.rsplit("_", 2)
    if len(parts) == 3 and _CHANNEL_TAIL.match(f"{parts[1]}_{parts[2]}"):
        return f"{parts[1]}_{parts[2]}"
    return name


def _raw_base(store: Path) -> str:
    """`<base>_<Channel>_<wavelength>.ome.zarr` -> `<base>`; else the store's name."""
    name = store.name.removesuffix(".ome.zarr")
    label = _channel_label(store)
    return name.removesuffix(f"_{label}") if label != name else name


def _psf_list(psf, n_c: int) -> list[np.ndarray]:
    if isinstance(psf, np.ndarray) or not isinstance(psf, Sequence):
        return [np.asarray(psf, dtype=np.float32)] * n_c
    if len(psf) != n_c:
        raise ValueError(f"{len(psf)} PSFs for {n_c} channels")
    return [np.asarray(p, dtype=np.float32) for p in psf]


def _sha1(a: np.ndarray) -> str:
    a = np.ascontiguousarray(a, dtype=np.float32)
    return hashlib.sha1(a.tobytes() + str(a.shape).encode()).hexdigest()


# --- the edge mask -----------------------------------------------------------------


def first_timepoint_support(first_raw_zyx: np.ndarray) -> np.ndarray:
    """`first > 0` of channel 0's first raw volume as stored, in the staged frame
    `(k, v, u)` (production's `decon_mask_edge_erosion(first > 0, e)` input)."""
    return np.rot90(np.asarray(first_raw_zyx), 1, axes=(1, 2)) > 0


def recovered_support(
    ok_kvu: np.ndarray,
    n_out: int,
    dc_um: float,
    o_um: float,
    erosion: int = DECON_EDGE_EROSION,
):
    """`ok_kvu` (coarse planes) on `n_out` recovered planes at pitch `o_um`, ANDed
    with the scan-axis support `dealias_route.scan_edge_support(K, n_out, dc, o,
    erosion)` (D09: after the decon's own erosion, production's `erosion * dc` from
    the hull on both scan faces). Plane `i` at coarse position `s = i*o/dc` is
    acquired where coarse planes `floor(s)` and `ceil(s)` (clipped to the last) both
    are. All True -> the scan-axis support alone, `(n_out, 1, 1)`."""
    from opym.dealias_route import scan_edge_support

    ok = np.asarray(ok_kvu, dtype=bool)
    K = ok.shape[0]
    k_sup = scan_edge_support(K, n_out, dc_um, o_um, erosion)
    if ok.all():
        return k_sup
    s = np.arange(n_out) * (float(o_um) / float(dc_um))
    lo = np.minimum(np.floor(s + 1e-9).astype(int), K - 1)
    hi = np.minimum(np.ceil(s - 1e-9).astype(int), K - 1)
    return ok[lo] & ok[hi] & k_sup


class _EdgeSupport:
    """The injected decon with the lane's edge support: `prepare` gets the first
    timepoint's support on the recovered planes with the D09 k support
    (`recovered_support`), AND the route's own `support`."""

    def __init__(self, inner, ok_kvu: np.ndarray, dc_um: float, o_um: float):
        self.inner, self.ok, self.dc, self.o = inner, ok_kvu, dc_um, o_um
        self.support_shape = None

    def prepare(self, psf, shape, *, support, **kw):
        import torch

        e = ROUTE_SETTINGS["edge_erosion"]
        sup = recovered_support(self.ok, int(shape[0]), self.dc, self.o, e)
        if sup.shape[1:] not in ((1, 1), tuple(int(s) for s in shape[1:])):
            raise ValueError(f"edge support {sup.shape} does not fit {tuple(shape)}")
        mine = torch.from_numpy(np.ascontiguousarray(sup)).to(support.device)
        sup_t = mine & support.to(torch.bool)
        self.support_shape = tuple(sup_t.shape)
        prep = self.inner.prepare if hasattr(self.inner, "prepare") else self.inner
        return prep(psf, shape, support=sup_t, **kw)


# --- device pieces -----------------------------------------------------------------


def _stage(x):
    """`(Z, Y, X)` uint16 device tensor -> `rot90(x, 1, (1, 2))`, C order (on the
    int16 view: CUDA has no uint16 flip)."""
    import torch

    return x.view(torch.int16).flip(2).transpose(1, 2).contiguous().view(torch.uint16)


def _as_i32(v):
    import torch

    return v.view(torch.int16).to(torch.int32) & 0xFFFF


def _to_u16(w):
    import torch

    return torch.where(w > 32767, w - 65536, w).to(torch.int16).view(torch.uint16)


def _pyramid(vol, levels: int):
    """Every level as `ome_zarr_writer.downsample2` builds them (trim odd, uint32 sum
    of the 8 voxels // 8), plus the Z-MIP, on the device."""
    out = [vol]
    for _ in range(1, levels):
        v = out[-1]
        z, y, x = (s - s % 2 for s in v.shape)
        w = _as_i32(v[:z, :y, :x]).reshape(z // 2, 2, y // 2, 2, x // 2, 2)
        out.append(_to_u16(w.sum(dim=(1, 3, 5)) // 8).contiguous())
    mip = _to_u16(_as_i32(vol).amax(dim=0)).contiguous()
    return out, mip


def _p0_meta(raw_store: Path) -> dict:
    return json.loads((raw_store / "p0" / ".zarray").read_text())


def raw_timepoint_present(raw_store: Path, t: int, meta: dict | None = None) -> bool:
    """True when every chunk file of `p0[t]` is on disk (zarr v2 key layout from
    `p0/.zarray`: `dimension_separator`, default `.`). zarr reads a missing chunk as
    the fill value, so an absent or partly written volume would otherwise pass for
    data. The receiver writes one chunk per plane, each file atomically (zarr's
    DirectoryStore writes a temporary file and renames it), so presence of all of
    them is a whole volume. With `chunks[0] > 1` a chunk holds several timepoints
    and presence says only that one of them was written."""
    import itertools

    meta = _p0_meta(raw_store) if meta is None else meta
    shape, chunks = meta["shape"], meta["chunks"]
    sep = meta.get("dimension_separator") or "."
    ranges = [range(-(-s // c)) for s, c in zip(shape[1:], chunks[1:], strict=True)]
    d = raw_store / "p0"
    for idx in itertools.product([int(t) // chunks[0]], *ranges):
        if not (d / sep.join(str(i) for i in idx)).is_file():
            return False
    return True


def _read_raw(arr, t: int, threads: int) -> np.ndarray:
    """`p0[t]` read plane by plane in threads (the chunks are single planes)."""
    from concurrent.futures import ThreadPoolExecutor

    out = np.empty(arr.shape[1:], dtype=arr.dtype)

    def rd(k):
        out[k] = arr[t, k]

    with ThreadPoolExecutor(max(1, threads)) as ex:
        list(ex.map(rd, range(arr.shape[1])))
    return out


def _write_volume(arrays, t: int, c: int, levels, mip, threads: int) -> None:
    """One (t, c): every level in z-slabs of whole chunks (threads write disjoint
    chunks), then the Z-MIP, as `write_timepoint` plus the MIP write."""
    from concurrent.futures import ThreadPoolExecutor

    jobs = []
    for arr, vol in zip(arrays["levels"], levels, strict=True):
        z, y, x = arr.shape[2:]
        for z0 in range(0, z, CHUNKS_ZYX[0]):
            z1 = min(z, z0 + CHUNKS_ZYX[0])
            jobs.append((arr, vol, z0, z1, y, x))

    def wr(j):
        arr, vol, z0, z1, y, x = j
        arr[t, c, z0:z1, :y, :x] = vol[z0:z1, :y, :x]

    with ThreadPoolExecutor(max(1, threads)) as ex:
        list(ex.map(wr, jobs))
    arrays["mip"][t, c, 0] = mip


# --- the store ---------------------------------------------------------------------


def _plain_json(value, what: str):
    """`value` if it survives a JSON round trip unchanged (dicts, lists, str,
    finite numbers, bools, None), else ValueError."""
    try:
        back = json.loads(json.dumps(value, allow_nan=False))
    except (TypeError, ValueError) as e:
        raise ValueError(f"{what} is not plain JSON: {e}") from None
    if back != value:
        raise ValueError(f"{what} does not survive JSON unchanged (tuples? keys?)")
    return back


def _decon_params(decon):
    """The decon's own parameters when it exposes them (omw_torch `OpymDecon.params`,
    the preset resolved), as JSON; None otherwise."""
    params = getattr(decon, "params", None)
    if not isinstance(params, dict):
        return None
    return json.loads(json.dumps(params, sort_keys=True, default=repr))


def _utc_now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def _record(
    raw,
    raw_shape,
    geom,
    shape_zyx,
    labels,
    psfs,
    psf_dz,
    offset,
    decon,
    *,
    n_t,
    provenance,
    n_c=None,
    raw_input=None,
):
    rec = {
        "created_by": CREATED_BY,
        "version": 2,
        "route_version": ROUTE_VERSION,
        "raw_stores": [str(p) for p in raw],
        "raw_shape_tzyx": list(raw_shape),
        "geometry": {
            "xy_um": geom.xy_um,
            "dz_um": geom.dz_um,
            "theta_deg": geom.theta_deg,
        },
        "shape_zyx": list(shape_zyx),
        "n_t": int(n_t),  # the product's T
        "n_t_declared": int(raw_shape[0]),  # the raw stores' T
        "n_t_used": int(n_t),  # the prefix processed (finished short: < declared)
        "n_c": len(raw) if n_c is None else int(n_c),
        "channel_labels": list(labels),
        "settings": dict(ROUTE_SETTINGS, camera_offset=float(offset)),
        "psf_dz_um": float(psf_dz),
        "psf_sha1": [_sha1(p) for p in psfs],
        "decon": f"{type(decon).__module__}.{type(decon).__qualname__}",
        "decon_params": _decon_params(decon),
        "provenance": provenance,
        "timepoint_index": "acquisition (product t = raw t)",
        "edge_mask": "first timepoint of channel 0 (> 0), every channel and "
        "timepoint; k: e*dc from the hull (scan_edge_support, D09)",
    }
    if raw_input is not None:  # an OME-TIFF source; a zarr record has no such key
        rec["raw_input"] = raw_input
    return rec


# What a resume must match: every field that affects pixels (route version,
# settings, PSF, decon parameters, T...). Not the times, and not `provenance`: a
# resume under other commits is recorded in `provenance_resumes` instead.
# `raw_input` (the OME-TIFF source: files, crop, channel map) is absent, so equal,
# for zarr.
_CHECKED = (
    "created_by",
    "route_version",
    "raw_stores",
    "raw_shape_tzyx",
    "geometry",
    "shape_zyx",
    "n_t",
    "n_t_declared",
    "n_t_used",
    "n_c",
    "channel_labels",
    "settings",
    "psf_dz_um",
    "psf_sha1",
    "decon",
    "decon_params",
    "raw_input",
)


def _read_marker(out: Path) -> dict | None:
    try:
        rec = json.loads((out / MARKER_NAME).read_text())
    except (OSError, ValueError):
        return None
    return rec if isinstance(rec, dict) else None


def _check_resume(out: Path, rec: dict) -> None:
    old = _read_marker(out)
    if old is None or old.get("created_by") != CREATED_BY:
        raise LaneRefused(
            f"{out} exists and was not created by {CREATED_BY}; refusing to touch it"
        )
    diff = [k for k in _CHECKED if old.get(k) != rec.get(k)]
    if diff:
        raise LaneRefused(
            f"{out} was created by an earlier run with other inputs "
            f"({', '.join(diff)}); refusing to mix them (write a new store)"
        )
    prog = read_progress(out)
    if not prog or (prog.get("n_t"), prog.get("n_c")) != (rec["n_t"], rec["n_c"]):
        raise LaneRefused(f"{out}: progress record missing or for another grid")
    shape = json.loads((out / DSR_SERIES / "0" / ".zarray").read_text())["shape"]
    if list(shape) != [rec["n_t"], rec["n_c"], *rec["shape_zyx"]]:
        raise LaneRefused(f"{out}: level 0 is {shape}, expected another grid")


def _create(out: Path, rec: dict, time_interval_s) -> None:
    """Build the empty store under a temporary parent, write the record, rename it
    into place (fails, and leaves nothing, if `out` appeared meanwhile)."""
    from opym.ome_zarr_writer import create_processed_store

    tmp_parent = out.parent / f".{out.name}.creating-{uuid.uuid4().hex[:12]}"
    tmp_parent.mkdir(parents=True)
    tmp = tmp_parent / out.name
    try:
        create_processed_store(
            tmp,
            n_t=rec["n_t"],
            n_c=rec["n_c"],
            shape_zyx=tuple(rec["shape_zyx"]),
            channel_labels=rec["channel_labels"],
            time_interval_s=time_interval_s,
            on_complete="refuse",
        )
        (tmp / MARKER_NAME).write_text(
            json.dumps(dict(rec, created_at=_utc_now(), completed_at=None), indent=1)
        )
        os.rename(tmp, out)  # an existing `out` (non-empty dir) makes this fail
    except BaseException:
        import shutil

        shutil.rmtree(tmp_parent, ignore_errors=True)  # only our temporary tree
        raise
    tmp_parent.rmdir()


def _write_marker(out: Path, rec: dict) -> None:
    """Replace the record atomically (tmp + `os.replace`)."""
    tmp = out / f".{MARKER_NAME}.tmp-{uuid.uuid4().hex[:12]}"
    tmp.write_text(json.dumps(rec, indent=1))
    os.replace(tmp, out / MARKER_NAME)


def _mark_completed(out: Path) -> None:
    """Set the record's `completed_at` (kept if already set), atomically."""
    rec = _read_marker(out)
    if rec is None or rec.get("completed_at"):
        return
    rec["completed_at"] = _utc_now()
    _write_marker(out, rec)


def _current_provenance(rec: dict):
    """The provenance the store was last written under: the latest
    `provenance_resumes` entry, else the original."""
    resumes = rec.get("provenance_resumes")
    if isinstance(resumes, list) and resumes and isinstance(resumes[-1], dict):
        return resumes[-1].get("provenance")
    return rec.get("provenance")


def _note_provenance_resume(out: Path, provenance: dict, from_t: int) -> None:
    """Append a resume under another provenance to the record, atomically; the
    original `provenance` is kept."""
    rec = _read_marker(out)
    if rec is None:
        raise RuntimeError(f"{out}: record vanished during the run")
    resumes = rec.get("provenance_resumes")
    resumes = list(resumes) if isinstance(resumes, list) else []
    resumes.append({"at": _utc_now(), "provenance": provenance, "from_t": int(from_t)})
    rec["provenance_resumes"] = resumes
    _write_marker(out, rec)


def _sync_times(out: Path, raw: list, n_t: int) -> None:
    """The raw stores' acquisition times into the store, its first `n_t` (the
    product's T: a finished-short product leaves out the declared tail)."""
    from opym import timeline

    times = timeline.from_raw_stores(raw)
    if times is None or len(times) <= n_t:
        timeline.sync_processed(out, raw)
        return
    names = sorted(s.name for s in raw if timeline.read_raw_times(s))
    timeline.write_times(out, list(times[:n_t]), source="raw store " + ", ".join(names))


def _sync_source_times(out: Path, src, n_t: int) -> None:
    """An OME-TIFF source's times (`src.times_s`, relative) into the store, its
    first `n_t`."""
    from opym import timeline

    if src.times_s:
        timeline.write_times(out, list(src.times_s[:n_t]), source=src.times_source)


# --- the run -----------------------------------------------------------------------


@dataclass
class LaneResult:
    """What a run did. `volumes`: per written (t, c), seconds for read (prefetch
    thread), gpu (stage + route + pyramid), d2h and write (writer thread);
    `wall_s` the run from the first read to the last write. `missing`: the asked
    timepoints left out because their raw volume is absent or incomplete in some
    channel (`raw_timepoint_present`); not written, not recorded."""

    out_store: Path
    written: list = field(default_factory=list)
    skipped: list = field(default_factory=list)
    missing: list = field(default_factory=list)
    volumes: list = field(default_factory=list)
    plans: dict = field(default_factory=dict)
    edge_support: dict = field(default_factory=dict)
    prepare_s: float = 0.0
    wall_s: float = 0.0
    complete: bool = False
    stopped: bool = False  # `gate` returned False: the store stays running


def _is_source(raw) -> bool:
    """A raw source object (`opym.dealias_tiff.TiffRaw`), not a list of stores."""
    return hasattr(raw, "read_volume") and hasattr(raw, "shape_tzyx")


def run_once_prod(
    raw_stores: Sequence,
    out_store,
    *,
    psf,
    decon,
    out_root,
    timepoints=None,
    geometry: OPMGeometry | None = None,
    psf_dz_um: float = 0.1,
    channel_labels: Sequence[str] | None = None,
    camera_offset: float = 100.0,
    device=None,
    allow_dataset_tree: bool = False,
    read_threads: int = 16,
    write_threads: int = 16,
    gate=None,
    on_progress=None,
    provenance: dict | None = None,
    n_timepoints: int | None = None,
) -> LaneResult:
    """Process `timepoints` (default all) of one acquisition with the `once_prod`
    route into the product store `out_store` (module docstring for layout, edge mask,
    resume, the record and safety).

    `raw_stores`: one receiver store per channel, in channel order (channel 0 first;
    it also gives the edge mask), or an OME-TIFF source
    (`opym.dealias_tiff.open_tiff_raw`; its geometry is its own, and a `geometry`
    with another z step is refused). `psf`: the PSF in the staged raw frame `(k, v, u)`
    at `psf_dz_um` (one array for every channel, or one per channel), as the route
    takes it. `decon`: the deconvolution, `prepare_route`'s injected contract
    (`load_decon` gives production's). `geometry`: None reads the z step from the
    raw store (`raw_geometry`). `channel_labels`: None takes them from the raw store
    names. `device`: CUDA when usable, else CPU.

    `n_timepoints`: the product's T, a prefix of the acquisition (finished short:
    an aborted run processed over its complete prefix); default the raw stores' T.
    Timepoints at or past it are never read. `gate(t) -> bool` is called before
    each timepoint's first volume (before anything is prepared for the first); it
    may block to pause, and False stops the run cleanly (what is written is
    recorded, the store stays `running` and a later call resumes it;
    `LaneResult.stopped`). `on_progress(t)` is called once every channel of
    timepoint `t` is recorded in the progress file. `provenance`: the caller's dict
    (commits, PSF paths, presets...), stored verbatim in the record; it must be
    plain JSON. A resume with another `n_timepoints`, route, settings, PSF or
    decon parameters is refused; one with another provenance proceeds and appends
    it to the record's `provenance_resumes` (with the first t it records)."""
    import torch
    import zarr

    from opym.dealias_route import prepare_route

    src = raw_stores if _is_source(raw_stores) else None
    if src is None:
        raw = [Path(s).expanduser().resolve() for s in raw_stores]
    else:
        raw = [Path(p) for p in src.paths]  # every file it reads, for the checks
    if not raw:
        raise ValueError("no raw stores")
    if decon is None:
        raise ValueError("once_prod needs a deconvolution (decon=)")
    out = check_output_location(
        out_store, out_root, raw, allow_dataset_tree=allow_dataset_tree
    )
    if src is None:
        arrs = [zarr.open(str(p / "p0"), mode="r") for p in raw]
        raw_shape = tuple(int(s) for s in arrs[0].shape)
        for p, a in zip(raw, arrs, strict=True):
            if tuple(a.shape) != raw_shape or a.dtype != np.uint16 or a.ndim != 4:
                raise ValueError(
                    f"{p}: p0 {a.shape} {a.dtype}, expected {raw_shape} uint16"
                )
        n_t_declared, n_c = raw_shape[0], len(raw)
    else:
        raw_shape = tuple(int(s) for s in src.shape_tzyx)
        n_t_declared, n_c = raw_shape[0], src.n_c
    n_t = n_t_declared if n_timepoints is None else int(n_timepoints)
    if not 1 <= n_t <= n_t_declared:
        raise ValueError(f"n_timepoints must lie in [1, {n_t_declared}], got {n_t}")
    provenance = _plain_json({} if provenance is None else provenance, "provenance")
    if not isinstance(provenance, dict):
        raise ValueError("provenance must be a dict")
    if src is not None:
        geom = geometry or src.geometry()
        if not math.isclose(geom.dz_um, src.dz_um, rel_tol=1e-9):
            raise ValueError(f"geometry dz {geom.dz_um} != the source's {src.dz_um}")
    else:
        geom = geometry or raw_geometry(raw[0])
    if geometry is None and src is None:
        for p in raw[1:]:
            if not math.isclose(raw_geometry(p).dz_um, geom.dz_um, rel_tol=1e-9):
                raise ValueError(f"{p}: z step differs from {raw[0]}")
    staged = (raw_shape[1], raw_shape[3], raw_shape[2])
    shape_zyx = dsr_shape_zyx(raw_shape[1:], geom.dz_um, geom.xy_um, geom.theta_deg)
    if src is None:
        labels = list(channel_labels or [_channel_label(p) for p in raw])
    else:
        labels = list(channel_labels or src.labels)
    if len(labels) != n_c:
        raise ValueError(f"{len(labels)} labels for {n_c} channels")
    psfs = _psf_list(psf, n_c)
    tps = sorted({int(t) for t in (range(n_t) if timepoints is None else timepoints)})
    if tps and (tps[0] < 0 or tps[-1] >= n_t):
        raise ValueError(f"timepoints must lie in [0, {n_t})")
    rec = _record(
        raw if src is None else [src.master],
        raw_shape,
        geom,
        shape_zyx,
        labels,
        psfs,
        psf_dz_um,
        camera_offset,
        decon,
        n_t=n_t,
        provenance=provenance,
        n_c=n_c,
        raw_input=None if src is None else src.record(),
    )

    from opym import timeline

    on_first_record = None
    if out.exists() or out.is_symlink():
        _check_resume(out, rec)
        if _current_provenance(_read_marker(out)) != provenance:

            def on_first_record(t):
                _note_provenance_resume(out, provenance, t)

    else:
        if src is None:
            times = timeline.from_raw_stores(raw, strict=False)
        else:
            times = src.times_s
        _create(out, rec, timeline.interval_s(times[:n_t]) if times else None)
    res = LaneResult(out_store=out)
    prog = read_progress(out) or {}
    done = {(int(t), int(c)) for t, c in prog.get("done", [])}
    todo = [(t, c) for t in tps for c in range(n_c) if (t, c) not in done]
    res.skipped = [(t, c) for t in tps for c in range(n_c) if (t, c) in done]
    if src is None:
        metas = [_p0_meta(p) for p in raw]

        def present(t):
            return all(
                raw_timepoint_present(p, t, m) for p, m in zip(raw, metas, strict=True)
            )

        def read_volume(t, c):
            return _read_raw(arrs[c], t, read_threads)

        first_name = raw[0].name
    else:
        present = src.present

        def read_volume(t, c):
            return src.read_volume(t, c, read_threads)

        first_name = f"{src.master.name} {src.labels[0]}"
    res.missing = [t for t in sorted({t for t, _ in todo}) if not present(t)]
    if res.missing:
        logger.info("once_prod: raw volume absent or incomplete, t=%s", res.missing)
        todo = [tc for tc in todo if tc[0] not in set(res.missing)]

    if todo and gate is not None and not gate(todo[0][0]):
        res.stopped = True
        todo = []
    if todo:
        if device is None:
            device = "cuda" if _cuda_usable() else "cpu"
        dev = torch.device(device)
        if src is None:
            first_ok = raw_timepoint_present(raw[0], 0, metas[0])
        else:
            first_ok = src.present(0)
        if not first_ok:
            raise ValueError(
                f"{raw[0]}: the first timepoint has not arrived (the edge mask "
                "comes from it)"
            )
        ok = first_timepoint_support(read_volume(0, 0))
        if not ok.any():
            raise ValueError(f"{raw[0]}: the first timepoint is empty (not written?)")
        res.edge_support = {
            "source": f"{first_name} t=0",
            "full_box": bool(ok.all()),
            "zero_voxels": int(ok.size - np.count_nonzero(ok)),
        }
        o = ROUTE_SETTINGS["out_pitch_um"] or geom.xy_um
        plans: dict[str, object] = {}
        t_prep = time.perf_counter()

        def plan_for(c: int):
            key = rec["psf_sha1"][c]
            if key not in plans:
                wrapped = _EdgeSupport(decon, ok, geom.dz_um, o)
                plan = prepare_route(
                    geom,
                    psfs[c],
                    shape=staged,
                    psf_dz_um=psf_dz_um,
                    out_pitch_um=ROUTE_SETTINGS["out_pitch_um"],
                    mask=ROUTE_SETTINGS["mask"],
                    floor=ROUTE_SETTINGS["floor"],
                    decon=wrapped,
                    omw_frame=ROUTE_SETTINGS["omw_frame"],
                    camera_offset=camera_offset,
                    device=dev,
                )
                if tuple(plan.grid.shape) != tuple(shape_zyx):
                    raise RuntimeError(
                        f"route grid {plan.grid.shape} != product {shape_zyx}"
                    )
                plans[key] = plan
                res.plans[key] = dict(
                    plan.info, edge_support_shape=wrapped.support_shape
                )
            return plans[key]

        for c in sorted({c for _, c in todo}):
            plan_for(c)
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
        res.prepare_s = time.perf_counter() - t_prep
        _run(
            res,
            out,
            read_volume,
            todo,
            plan_for,
            dev,
            n_t,
            n_c,
            done,
            write_threads,
            gate=gate,
            on_progress=on_progress,
            on_first_record=on_first_record,
        )

    if src is None:
        _sync_times(out, raw, n_t)
    else:
        _sync_source_times(out, src, n_t)
    if len(done) == n_t * n_c:
        from opym.ome_zarr_writer import write_progress

        _mark_completed(out)
        write_progress(out, n_t=n_t, n_c=n_c, done=sorted(done), state="complete")
        res.complete = True
    return res


def _run(
    res,
    out,
    read_volume,
    todo,
    plan_for,
    dev,
    n_t,
    n_c,
    done,
    write_threads,
    *,
    gate=None,
    on_progress=None,
    on_first_record=None,
) -> None:
    """The loop: read (t, c) i+1 (`read_volume(t, c)`, the raw `(Z, Y, X)`) while
    the device runs i; write i while the device runs i+1; record i in the progress
    file once its write has finished.

    `gate(t)` before each timepoint after the first (the caller gated that one):
    the write in flight is recorded first only if it has already finished, so a
    pause does not stall the pipeline; on False the loop stops after recording
    what was written. `on_progress(t)` after the record that completes t.
    `on_first_record(t)` once, just before the first volume of this run is
    recorded."""
    from concurrent.futures import ThreadPoolExecutor

    import torch
    import zarr

    from opym.ome_zarr_writer import processed_arrays, write_progress

    pa = processed_arrays(out)
    arrays = {
        "levels": [zarr.open(str(p), mode="r+") for p in pa.levels[:PYRAMID_LEVELS]],
        "mip": zarr.open(str(pa.mip), mode="r+"),
    }
    cuda = dev.type == "cuda"
    pinned: list[list] = [[], []]

    def read(tc):
        t0 = time.perf_counter()
        v = read_volume(tc[0], tc[1])
        return v, time.perf_counter() - t0

    def write(tc, host, stats):
        t0 = time.perf_counter()
        _write_volume(arrays, tc[0], tc[1], host[:-1], host[-1], write_threads)
        stats["write_s"] = time.perf_counter() - t0
        return tc

    def to_host(slot, tensors):
        if not cuda:
            return [x.numpy() for x in tensors]
        if not pinned[slot]:
            pinned[slot] = [
                torch.empty(x.shape, dtype=x.dtype, pin_memory=True) for x in tensors
            ]
        for buf, x in zip(pinned[slot], tensors, strict=True):
            buf.copy_(x)
        return [buf.numpy() for buf in pinned[slot]]

    first = [on_first_record]

    def record(fut, stats):
        tc = fut.result()
        if first[0] is not None:
            first[0](tc[0])
            first[0] = None
        done.add(tc)
        write_progress(out, n_t=n_t, n_c=n_c, done=sorted(done), state="running")
        res.written.append(tc)
        res.volumes.append(stats)
        if on_progress is not None and all((tc[0], c) in done for c in range(n_c)):
            on_progress(tc[0])

    t_start = time.perf_counter()
    with ThreadPoolExecutor(1) as reader, ThreadPoolExecutor(1) as writer:
        nxt = reader.submit(read, todo[0])
        pending = None
        for i, tc in enumerate(todo):
            if gate is not None and i > 0 and tc[0] != todo[i - 1][0]:
                if pending is not None and pending[0].done():
                    record(*pending)
                    pending = None
                if not gate(tc[0]):
                    res.stopped = True
                    break
            host_raw, read_s = nxt.result()
            if i + 1 < len(todo):
                nxt = reader.submit(read, todo[i + 1])
            stats = {"t": tc[0], "c": tc[1], "read_s": read_s}
            t0 = time.perf_counter()
            with torch.no_grad():
                x = _stage(torch.from_numpy(host_raw).to(dev))
                vol = plan_for(tc[1])(x)
                del x
                levels, mip = _pyramid(vol, PYRAMID_LEVELS)
                del vol
                if cuda:
                    torch.cuda.synchronize(dev)
            stats["gpu_s"] = time.perf_counter() - t0
            t1 = time.perf_counter()
            host = to_host(i % 2, [*levels, mip])
            del levels, mip
            stats["d2h_s"] = time.perf_counter() - t1
            fut = writer.submit(write, tc, host, stats)
            if pending is not None:
                record(*pending)  # the other slot's write: done before its reuse
            pending = (fut, stats)
        if pending is not None:
            record(*pending)
    res.wall_s = time.perf_counter() - t_start
    for s in res.volumes:
        logger.info(
            "once_prod t=%d c=%d: read %.2f s, gpu %.2f s, d2h %.2f s, write %.2f s",
            s["t"],
            s["c"],
            s["read_s"],
            s["gpu_s"],
            s["d2h_s"],
            s["write_s"],
        )


# --- command line ------------------------------------------------------------------


def _parse_timepoints(spec: str | None):
    if not spec:
        return None
    out: list[int] = []
    for part in spec.split(","):
        a, _, b = part.partition("-")
        out.extend(range(int(a), int(b) + 1) if b else [int(a)])
    return out


def _clean_psf(psf: np.ndarray, dz: float) -> np.ndarray:
    """The PSF clean-up the trials used (omw_torch `psf_gen_new` at the PSF's own
    step, 1.5, 'masked'), in the staged frame."""
    from omw_torch.psfgen import psf_gen_new

    c = psf_gen_new(np.transpose(psf, (1, 2, 0)), dz, dz, 1.5, "masked")
    return np.ascontiguousarray(np.transpose(c.astype(np.float32), (2, 0, 1)))


def load_decon(
    psf_path,
    preset="prod",
    device=None,
    *,
    psf_dz_um: float = 0.1,
    clean: bool = True,
):
    """`(psf, decon)` for `run_once_prod`, as the command line builds them: the PSF
    TIFF (staged raw frame `(k, v, u)` at `psf_dz_um`) read as float32 and, unless
    `clean=False`, cleaned as the trials did (`_clean_psf`); `decon =
    omw_torch.opym_decon(preset)` (`preset`: "prod", "prod_mod" or a dict of
    overrides) with its nearest-edge search on `device` (None: the data's device).

    omw_torch (GPL, bscott711/omw-torch) is imported here, never at module import;
    ImportError says so when it is missing."""
    try:
        import omw_torch
    except ImportError as e:
        raise ImportError(
            "the once_prod deconvolution needs omw_torch (the GPL deconvolution "
            "package, bscott711/omw-torch) on the path; opym does not depend on it"
        ) from e
    import tifffile

    psf = tifffile.imread(str(psf_path)).astype(np.float32)
    if clean:
        psf = _clean_psf(psf, psf_dz_um)
    return psf, omw_torch.opym_decon(preset, knn_device=device)


def main(argv=None) -> int:
    import argparse

    ap = argparse.ArgumentParser(
        prog="python -m opym.dealias_lane",
        description="Raw stores of one acquisition -> one product-layout OME-Zarr, "
        "once_prod route (recover once onto 0.136 um, production decon via omw_torch).",
    )
    ap.add_argument(
        "raw_stores",
        nargs="+",
        help="one raw store per channel, ch0 first; or one OME-TIFF master file",
    )
    ap.add_argument("--out", required=True, help="product store (*.ome.zarr)")
    ap.add_argument("--out-root", required=True, help="the store must lie inside it")
    ap.add_argument("--psf", required=True, help="PSF TIFF, staged raw frame (k, v, u)")
    ap.add_argument("--psf-dz", type=float, default=0.1, help="the PSF's z step (um)")
    ap.add_argument(
        "--no-psf-clean",
        action="store_true",
        help="use the PSF as read (default: omw_torch psf_gen_new clean-up, as the "
        "trials did)",
    )
    ap.add_argument("--decon", default="prod", help="omw_torch params: prod, prod_mod")
    ap.add_argument("--timepoints", help="e.g. 59-61 or 0,5,10-12 (default: all)")
    ap.add_argument(
        "--dz", type=float, help="z step (default: the raw store's z array)"
    )
    ap.add_argument("--device", help="torch device (default: cuda when usable)")
    ap.add_argument("--allow-dataset-tree", action="store_true")
    ap.add_argument(
        "--crop-dir",
        help="OME-TIFF: the directory PetaKit read the crop from (default: as "
        "production resolves it)",
    )
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    try:
        psf, decon = load_decon(
            a.psf, a.decon, a.device, psf_dz_um=a.psf_dz, clean=not a.no_psf_clean
        )
    except ImportError as e:
        ap.error(str(e))
    raw = a.raw_stores
    if len(raw) == 1 and raw[0].lower().endswith((".ome.tif", ".ome.tiff")):
        from opym.dealias_tiff import open_tiff_raw

        raw = open_tiff_raw(raw[0], a.crop_dir)
        if a.dz:
            ap.error("--dz: an OME-TIFF's z step comes from its AcqSettings.txt")
    geom = raw_geometry(a.raw_stores[0], dz_um=a.dz) if a.dz else None
    res = run_once_prod(
        raw,
        a.out,
        psf=psf,
        decon=decon,
        out_root=a.out_root,
        timepoints=_parse_timepoints(a.timepoints),
        geometry=geom,
        psf_dz_um=a.psf_dz,
        device=a.device,
        allow_dataset_tree=a.allow_dataset_tree,
    )
    n = max(1, len(res.written))
    print(
        json.dumps(
            {
                "out_store": str(res.out_store),
                "written": res.written,
                "skipped": res.skipped,
                "missing": res.missing,
                "complete": res.complete,
                "prepare_s": round(res.prepare_s, 3),
                "wall_s": round(res.wall_s, 3),
                "per_volume_s": round(res.wall_s / n, 3),
                "edge_support": res.edge_support,
            }
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
