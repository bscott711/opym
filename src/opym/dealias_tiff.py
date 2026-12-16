# Ruff style: Compliant
"""Read-only OME-TIFF raw input for the once lane: an old Micro-Manager MMStack
acquisition in, the same `(Z, Y, X)` volumes the zarr path reads out.

`open_tiff_raw(master)` returns a `TiffRaw`, which `opym.dealias_lane.run_once_prod`
takes in place of the raw stores: the volumes go through the unchanged staging
(`rot90(v, 1, (1, 2))`), route and writer, so a TIFF-raw dataset gets exactly the
product a zarr one would (T60 established the layout; the numbers below are its).

Layout. One acquisition is one tifffile series (`series[0]`, kind `mmstack`, axes
`TZCYX`, uint16) over the master `<prefix>_MMStack_Pos0.ome.tif` and its 4 GB
continuations, of full dual-half camera frames. The page order in the files is NOT
regular (the two camera halves land in arrival order, C0 and C1 swap at some z), so a
plane is found through the series' own frame list (tifffile builds it from each
file's IndexMap; an OME-TIFF from its TiffData), never by page-index arithmetic.

What PetaKit deskewed, and so what the existing product was made from, is a crop of
one half of a raw channel's frame, rotated: `rot90(raw[t, :, c_raw, y0:y1, x0:x1], 1,
(1, 2))`. Per output channel ID `o` (the crop stage's numbering): raw channel
`o // 2`, the bottom ROI for `o % 4` in (0, 3) and the top ROI for (1, 2)
(`opym.core.process_dataset` TIFF branch: exc = o // 4, IDs 4exc+0 raw 2exc bottom,
+1 raw 2exc top, +2 raw 2exc+1 top, +3 raw 2exc+1 bottom; `run_bigtiff_cropper.m` is
the same map). The lane reads `raw[t, :, c_raw, y0:y1, x0:x1]` and stages it.

The crop comes from the directory PetaKit used (`opym.petakit.
resolve_deskew_working_dir`, or `crop_dir`), which holds exactly one of:

* the pipeline crop: `<stem>_processing_log.json` (`channels_exported`, `rois` as
  Python `[start, stop)` pairs, `rotate_90_degrees`, `source_base_file`), staged
  TIFFs `<stem>_C<o>_T<ttt>.tif`;
* the MATLAB hand crop: `petakit_settings.json` (`rois.top` / `.bottom` as
  `"y0:y1,x0:x1"`, 1-based inclusive; `rotate`; `source_file`), staged TIFFs
  `<stem>_C<oo>_T<tttt>.tif`.

Anything else (both, neither, a log for another master, channels that disagree with
the staged files, a staged TIFF of another shape, no rotation) is refused
(`TiffRefused`): a wrong crop would silently replace a good product. With
`check_product_grid` (default) the deskew output in that directory (`Decon/DSR_decon`,
else `DSR`) must exist and have the grid `dsr_shape_zyx` gives for the crop, so the
crop is proven to be the one the existing product was made from. The output channels
are the IDs in ascending order, labelled `C<o>` (the existing product's order and
labels, `viewer_export.write_ome_zarr`).

Geometry: the z step from `AcqSettings.txt` `stepSizeUm` only (refused when missing;
no 0.3 um fallback), checked against the OME `PhysicalSizeZ` and MM `z-step_um` when
those are present; camera pixel 0.136 um and sheet angle 60 deg as production (the
files record neither).

Times: per timepoint the OME `Plane DeltaT` of plane (t, z=0) of each raw channel
used (milliseconds since the acquisition began, the rig's `t` convention), combined
and made relative by `opym.timeline` (earliest channel; measured only, no nominal
fill). `Summary.StartTime` (the absolute start) goes into the record.

Completeness (the F1 rule): a timepoint is present only when every plane it needs
(every z of every raw channel used) is in the series' frame list with a data offset
inside its file. tifffile lists a frame no IndexMap names as None, and one past the
end of a truncated file with offset 0; a series tifffile had to squeeze (missing
continuation files) is refused outright.

Reading: a plane is uncompressed and contiguous in every MMStack seen, so only the
crop's rows are read (`os.pread` of one byte range per plane, threads over z); a plane
stored otherwise is read whole by tifffile (`stack_pages`) and cropped. The two give
the same bytes (tested on an irregular page order).

Read only: files are opened `O_RDONLY`; nothing is written anywhere.

Light base: numpy only at module top; tifffile is imported inside functions.
"""

from __future__ import annotations

import json
import math
import os
import re
import threading
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import numpy as np

from opym.dealias import OPMGeometry
from opym.dealias_lane import SHEET_ANGLE_DEG, LaneRefused
from opym.decon_config import XY_PIXEL_SIZE_UM

__all__ = [
    "CROP_MATLAB",
    "CROP_PIPELINE",
    "TiffRaw",
    "TiffRefused",
    "acq_z_step_um",
    "crop_provenance",
    "open_tiff_raw",
    "output_channel_source",
]

CROP_PIPELINE = "pipeline crop"
CROP_MATLAB = "matlab hand crop"
ACQ_SETTINGS = "AcqSettings.txt"
MATLAB_SETTINGS = "petakit_settings.json"
# deskew output PetaKit wrote into the directory it read, most processed first
DSR_DIRS = ("Decon/DSR_decon", "DSR")


class TiffRefused(LaneRefused):
    """The TIFF input cannot be read unambiguously; nothing was written."""


def _stem(master: Path) -> str:
    n = master.name
    for suf in (".ome.tif", ".tif"):
        if n.lower().endswith(suf):
            return n[: -len(suf)]
    return n


# --- the crop and channel map -------------------------------------------------------


def output_channel_source(o: int) -> tuple[int, str]:
    """`(raw channel, "top"|"bottom")` of crop-stage output channel ID `o`."""
    o = int(o)
    if o < 0:
        raise ValueError(f"output channel {o}")
    return o // 2, ("bottom" if o % 4 in (0, 3) else "top")


def _roi_pairs(roi, what: str) -> tuple[int, int, int, int]:
    """`[[y0, y1], [x0, x1]]` (Python, end exclusive) -> `(y0, y1, x0, x1)`."""
    try:
        (y0, y1), (x0, x1) = roi
        out = tuple(int(v) for v in (y0, y1, x0, x1))
    except (TypeError, ValueError):
        raise TiffRefused(f"{what}: ROI {roi!r} is not [[y0, y1], [x0, x1]]") from None
    if any(isinstance(v, bool) or v != int(v) for v in (y0, y1, x0, x1)):
        raise TiffRefused(f"{what}: ROI {roi!r} is not integers")
    return out  # type: ignore[return-value]


_MATLAB_RANGE = re.compile(r"^\s*(\d+)\s*:\s*(\d+)\s*$")


def _roi_matlab(s, what: str) -> tuple[int, int, int, int]:
    """`"y0:y1,x0:x1"` (MATLAB, 1-based inclusive) -> `(y0-1, y1, x0-1, x1)`; any
    other MATLAB expression is refused."""
    parts = str(s).split(",") if isinstance(s, str) else []
    m = [_MATLAB_RANGE.match(p) for p in parts]
    if len(parts) != 2 or not all(m):
        raise TiffRefused(f"{what}: ROI {s!r} is not 'y0:y1,x0:x1'")
    (a, b), (c, d) = ((int(x.group(1)), int(x.group(2))) for x in m)  # type: ignore[union-attr]
    if a < 1 or c < 1:
        raise TiffRefused(f"{what}: ROI {s!r} is not 1-based")
    return a - 1, b, c - 1, d


def _staged_ids(crop_dir: Path, stem: str, digits: int) -> dict[int, list[Path]]:
    """Output channel ID -> staged TIFFs `<stem>_C<id>_T<t>.tif` in `crop_dir`
    (`digits`: the channel field's width, 0 = any)."""
    cpat = r"\d+" if digits == 0 else rf"\d{{{digits}}}"
    rx = re.compile(rf"^{re.escape(stem)}_C({cpat})_T(\d+)\.tif$")
    out: dict[int, list[Path]] = {}
    for p in crop_dir.iterdir():
        m = rx.match(p.name)
        if m:
            out.setdefault(int(m.group(1)), []).append(p)
    return {k: sorted(v) for k, v in sorted(out.items())}


def _pipeline_crop(crop_dir: Path, master: Path) -> dict:
    stem = _stem(master)
    log_path = crop_dir / f"{stem}_processing_log.json"
    try:
        log = json.loads(log_path.read_text())
    except (OSError, ValueError) as e:
        raise TiffRefused(f"{log_path}: unreadable processing log ({e})") from None
    src = log.get("source_base_file")
    if not src or Path(src).name != master.name:
        raise TiffRefused(f"{log_path}: source_base_file {src!r} is not {master.name}")
    if log.get("rotate_90_degrees") is not True:
        raise TiffRefused(f"{log_path}: the staged crop was not rotated by 90 deg")
    chans = log.get("channels_exported")
    if (
        not isinstance(chans, list)
        or not chans
        or not all(isinstance(c, int) and not isinstance(c, bool) for c in chans)
        or len(set(chans)) != len(chans)
    ):
        raise TiffRefused(f"{log_path}: channels_exported {chans!r}")
    rois = log.get("rois") or {}
    halves = {}
    for half in ("top", "bottom"):
        r = rois.get(f"{half}_roi")
        halves[half] = None if r is None else _roi_pairs(r, f"{log_path} {half}_roi")
    return {
        "crop_source": CROP_PIPELINE,
        "crop_file": str(log_path),
        "out_channels": sorted(chans),
        "rois": halves,
        "staged": _staged_ids(crop_dir, stem, 0),
    }


def _matlab_crop(crop_dir: Path, master: Path) -> dict:
    path = crop_dir / MATLAB_SETTINGS
    try:
        st = json.loads(path.read_text())
    except (OSError, ValueError) as e:
        raise TiffRefused(f"{path}: unreadable ({e})") from None
    if st.get("source_file") != master.name:
        raise TiffRefused(f"{path}: source_file {st.get('source_file')!r}")
    if st.get("rotate") is not True:
        raise TiffRefused(f"{path}: the staged crop was not rotated by 90 deg")
    rois = st.get("rois") or {}
    halves = {}
    for half in ("top", "bottom"):
        r = rois.get(half)
        halves[half] = None if not r else _roi_matlab(r, f"{path} {half}")
    staged = _staged_ids(crop_dir, _stem(master), 2)
    return {
        "crop_source": CROP_MATLAB,
        "crop_file": str(path),
        "out_channels": sorted(staged),
        "rois": halves,
        "staged": staged,
    }


def _deskew_input_dir(master: Path) -> Path:
    from opym.petakit import resolve_deskew_working_dir

    try:
        return resolve_deskew_working_dir(master)
    except FileNotFoundError as e:
        raise TiffRefused(f"{master}: no crop stage output ({e})") from None


def _tiff_shape(path: Path) -> tuple[int, ...]:
    import tifffile

    with tifffile.TiffFile(str(path)) as tf:
        s = tf.series[0]
        return tuple(int(v) for v in s.shape)


def crop_provenance(
    master,
    crop_dir=None,
    *,
    raw_zc: tuple[int, int] | None = None,
    frame_yx: tuple[int, int] | None = None,
) -> dict:
    """Where the staged crop came from, as the record stores it: `crop_source`,
    `crop_dir`, `crop_file`, `out_channels` (ascending), `rois` (`{"top"|"bottom":
    [y0, y1, x0, x1]}`, Python, end exclusive), `channel_map` (`[[o, raw c, half],
    ...]`). `TiffRefused` unless exactly one crop source is in `crop_dir` (default:
    the directory PetaKit read, `resolve_deskew_working_dir`), it agrees with the
    staged files there (same channel IDs, `(Z, X_crop, Y_crop)` shape), and every
    output channel's ROI exists and fits in `frame_yx` and its raw channel in
    `raw_zc` `(Z, C)` when given."""
    master = Path(master)
    cdir = Path(crop_dir) if crop_dir is not None else _deskew_input_dir(master)
    stem = _stem(master)
    has_log = (cdir / f"{stem}_processing_log.json").is_file()
    has_mat = (cdir / MATLAB_SETTINGS).is_file()
    others = [
        p.name
        for p in cdir.glob("*_processing_log.json")
        if p.name != f"{stem}_processing_log.json"
    ]
    if others:
        raise TiffRefused(f"{cdir}: processing logs of another master: {others}")
    if has_log == has_mat:
        what = (
            "both a processing log and" if has_log else "neither a processing log nor"
        )
        raise TiffRefused(
            f"{cdir}: {what} {MATLAB_SETTINGS}; cannot tell which crop PetaKit read"
        )
    prov = _pipeline_crop(cdir, master) if has_log else _matlab_crop(cdir, master)
    staged = prov.pop("staged")
    chans = prov["out_channels"]
    if not chans:
        raise TiffRefused(f"{cdir}: no staged channel TIFFs for {stem}")
    if sorted(staged) != chans:
        raise TiffRefused(
            f"{cdir}: staged channel TIFFs {sorted(staged)} disagree with the "
            f"crop record's channels {chans}"
        )
    cmap = []
    sizes = set()
    for o in chans:
        rc, half = output_channel_source(o)
        roi = prov["rois"].get(half)
        if roi is None:
            raise TiffRefused(f"{cdir}: output channel {o} needs the {half} ROI")
        y0, y1, x0, x1 = roi
        if not (0 <= y0 < y1 and 0 <= x0 < x1):
            raise TiffRefused(f"{cdir}: empty or negative {half} ROI {roi}")
        if frame_yx is not None and (y1 > frame_yx[0] or x1 > frame_yx[1]):
            raise TiffRefused(f"{cdir}: {half} ROI {roi} exceeds the frame {frame_yx}")
        if raw_zc is not None and rc >= raw_zc[1]:
            raise TiffRefused(f"{cdir}: output channel {o} needs raw channel {rc}")
        sizes.add((y1 - y0, x1 - x0))
        cmap.append([o, rc, half])
    if len(sizes) != 1:
        raise TiffRefused(f"{cdir}: the ROIs used differ in size {sorted(sizes)}")
    for o, _, half in cmap:
        y0, y1, x0, x1 = prov["rois"][half]
        got = _tiff_shape(staged[o][0])
        want = (got[0] if raw_zc is None else raw_zc[0], x1 - x0, y1 - y0)
        if got != want:
            raise TiffRefused(
                f"{staged[o][0]}: staged shape {got}, the crop gives {want} "
                "(Z, X_crop, Y_crop)"
            )
    prov["rois"] = {
        k: (None if v is None else list(v)) for k, v in prov["rois"].items()
    }
    prov["channel_map"] = cmap
    prov["crop_dir"] = str(cdir)
    return prov


# --- geometry and times -------------------------------------------------------------


def acq_z_step_um(leaf_dir) -> float:
    """`stepSizeUm` from `<leaf>/AcqSettings.txt`, strictly: `TiffRefused` when the
    file, the key or a positive finite value is missing (no default)."""
    path = Path(leaf_dir) / ACQ_SETTINGS
    try:
        st = json.loads(path.read_text(encoding="latin-1"))
    except (OSError, ValueError) as e:
        raise TiffRefused(f"{path}: no readable acquisition settings ({e})") from None
    v = st.get("stepSizeUm") if isinstance(st, dict) else None
    try:
        dz = float(v)
    except (TypeError, ValueError):
        dz = float("nan")
    if isinstance(v, bool) or not math.isfinite(dz) or dz <= 0:
        raise TiffRefused(f"{path}: stepSizeUm {v!r}; refusing to guess a z step")
    return dz


def _ome_planes(ome_xml: str | None) -> tuple[dict, float | None]:
    """`({(t, z, c): DeltaT in ms}, PhysicalSizeZ or None)` from the OME-XML."""
    if not ome_xml:
        return {}, None
    root = ET.fromstring(ome_xml)
    pix = next((e for e in root.iter() if e.tag.endswith("}Pixels")), None)
    if pix is None:
        pix = next((e for e in root.iter() if e.tag == "Pixels"), None)
    psz = None
    if pix is not None and pix.get("PhysicalSizeZ"):
        unit = pix.get("PhysicalSizeZUnit", "µm")
        if unit in ("µm", "um", "µm"):
            psz = float(pix.get("PhysicalSizeZ"))
    scale = {"ms": 1.0, "s": 1000.0}
    out = {}
    for e in root.iter():
        if not (e.tag == "Plane" or e.tag.endswith("}Plane")):
            continue
        dt = e.get("DeltaT")
        unit = e.get("DeltaTUnit", "s")  # the OME default unit is seconds
        if dt is None or unit not in scale:
            continue
        key = tuple(int(e.get(a, 0)) for a in ("TheT", "TheZ", "TheC"))
        out[key] = float(dt) * scale[unit]
    return out, psz


def _start_time(summary: dict | None) -> tuple[str | None, float | None]:
    s = (summary or {}).get("StartTime")
    if not isinstance(s, str):
        return None, None
    for fmt in ("%Y-%m-%d %H:%M:%S %z", "%Y-%m-%d %H:%M:%S.%f %z"):
        try:
            return s, datetime.strptime(s, fmt).timestamp()
        except ValueError:
            continue
    return s, None


# --- the source ---------------------------------------------------------------------


@dataclass
class TiffRaw:
    """One OME-TIFF acquisition as the once lane's raw input (`open_tiff_raw`).

    `shape_tzyx` is one output channel's raw volume, `(T, Z, Y_crop, X_crop)`, like a
    raw store's `p0`; `read_volume(t, c)` returns it for output channel index `c`
    (position in `out_channels`). `paths` are every file the series reads (master
    first), `record()` what the lane's marker keeps."""

    master: Path
    paths: list
    shape_tzyx: tuple
    out_channels: list
    channel_map: list  # [[o, raw c, half], ...] in out_channels order
    rois: dict
    provenance: dict
    dz_um: float
    times_s: list | None
    start_time: str | None
    start_epoch_s: float | None
    series_kind: str
    _pages: object = field(repr=False, default=None)
    _index: object = field(repr=False, default=None)  # (T, Z, C) -> frame list index
    _fds: dict = field(repr=False, default_factory=dict)
    _sizes: dict = field(repr=False, default_factory=dict)
    _lock: object = field(repr=False, default_factory=threading.Lock)
    _frame_yx: tuple = (0, 0)  # the camera frame (H, W)
    _fast: bool = True  # the ROI-rows pread path where the planes allow it

    kind = "ome-tiff"
    # pread threads per volume at least: the crop rows of one volume come from NFS
    # in ~0.35 s with 16 threads and ~0.28 s with 32 (50 planes x 576 rows, cold,
    # T61), about one volume's GPU time; more threads gained nothing further
    min_read_threads = 32

    @property
    def n_c(self) -> int:
        return len(self.out_channels)

    @property
    def labels(self) -> list:
        return [f"C{o}" for o in self.out_channels]

    @property
    def times_source(self) -> str:
        return f"OME Plane DeltaT of {self.master.name}"

    def geometry(self) -> OPMGeometry:
        return OPMGeometry(
            xy_um=float(XY_PIXEL_SIZE_UM),
            dz_um=float(self.dz_um),
            theta_deg=float(SHEET_ANGLE_DEG),
            tilt_axis=2,
            tilt_sign=-1,
        )

    def record(self) -> dict:
        """The record's `raw_input`: the master, the files, the crop provenance."""
        return {
            "kind": self.kind,
            "series": self.series_kind,
            "master": str(self.master),
            "files": [str(p) for p in self.paths],
            "out_channels": list(self.out_channels),
            "channel_map": [list(m) for m in self.channel_map],
            "rois": {k: (None if v is None else list(v)) for k, v in self.rois.items()},
            "crop_source": self.provenance["crop_source"],
            "crop_dir": self.provenance["crop_dir"],
            "crop_file": self.provenance["crop_file"],
            "dz_source": ACQ_SETTINGS + " stepSizeUm",
            "start_time": self.start_time,
        }

    # -- frames --

    def _frame(self, t: int, z: int, rc: int):
        return self._pages[int(self._index[t, z, rc])]

    def _size(self, path: str) -> int:
        s = self._sizes.get(path)
        if s is None:
            s = self._sizes[path] = os.stat(path).st_size
        return s

    def _plane_ok(self, fr) -> bool:
        if fr is None:
            return False
        offs, cnts = fr.dataoffsets, fr.databytecounts
        if not offs or offs[0] <= 0 or not cnts or cnts[0] <= 0:
            return False
        path = fr.parent.filehandle.path
        return max(o + n for o, n in zip(offs, cnts, strict=True)) <= self._size(path)

    def present(self, t: int) -> bool:
        """Every plane of timepoint `t` that some output channel needs is listed and
        lies inside its file (the F1 rule)."""
        T, Z = self.shape_tzyx[:2]
        if not 0 <= int(t) < T:
            return False
        rcs = sorted({m[1] for m in self.channel_map})
        return all(
            self._plane_ok(self._frame(t, z, rc)) for rc in rcs for z in range(Z)
        )

    # -- reading --

    def _fd(self, path: str) -> int:
        with self._lock:
            fd = self._fds.get(path)
            if fd is None:
                fd = self._fds[path] = os.open(path, os.O_RDONLY)
            return fd

    def close(self) -> None:
        with self._lock:
            for fd in self._fds.values():
                os.close(fd)
            self._fds.clear()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def _contiguous(self, fr, H: int, W: int) -> bool:
        kf = fr.keyframe
        if (
            kf.compression != 1
            or kf.predictor != 1
            or kf.samplesperpixel != 1
            or kf.dtype != np.uint16
            or tuple(kf.shape) != (H, W)
            or kf.parent.byteorder != "<"
            or kf.fillorder != 1
        ):
            return False
        offs, cnts = fr.dataoffsets, fr.databytecounts
        if sum(cnts) != H * W * 2:
            return False
        return all(offs[i] + cnts[i] == offs[i + 1] for i in range(len(offs) - 1))

    def _read_rows(self, fr, y0, y1, x0, x1, W, out):
        path = fr.parent.filehandle.path
        n = (y1 - y0) * W * 2
        buf = os.pread(self._fd(path), n, fr.dataoffsets[0] + y0 * W * 2)
        if len(buf) != n:
            raise OSError(f"{path}: short read ({len(buf)} of {n} bytes)")
        out[...] = np.frombuffer(buf, "<u2").reshape(y1 - y0, W)[:, x0:x1]

    def read_volume(self, t: int, c: int, threads: int = 16) -> np.ndarray:
        """Output channel `c`'s raw volume at `t`: `raw[t, :, c_raw, y0:y1, x0:x1]`,
        `(Z, Y_crop, X_crop)` uint16 (unrotated, as a raw store's `p0[t]`)."""
        from concurrent.futures import ThreadPoolExecutor

        _, rc, half = self.channel_map[c]
        y0, y1, x0, x1 = self.rois[half]
        Z = self.shape_tzyx[1]
        frames = [self._frame(t, z, rc) for z in range(Z)]
        if not all(self._plane_ok(f) for f in frames):
            raise ValueError(f"{self.master}: t={t} raw channel {rc} is incomplete")
        H, W = self._frame_yx
        out = np.empty((Z, y1 - y0, x1 - x0), dtype=np.uint16)
        if self._fast and all(self._contiguous(f, H, W) for f in frames):

            def rd(z):
                self._read_rows(frames[z], y0, y1, x0, x1, W, out[z])

            with ThreadPoolExecutor(max(threads, self.min_read_threads)) as ex:
                list(ex.map(rd, range(Z)))
            return out
        from tifffile.tifffile import stack_pages  # not re-exported by tifffile

        full = stack_pages(frames, maxworkers=max(1, threads))
        out[...] = full.reshape(Z, H, W)[:, y0:y1, x0:x1]
        return out


def _series_index(series, summary: dict | None):
    """`(index (T, Z, C) -> position in series' frame list, (T, Z, C), (H, W))`;
    `TiffRefused` unless the series is `T`, `Z`, `C` (any order, other axes of size
    1) over `Y`, `X` (a trailing `S` of 1 dropped) and, for an MMStack, its shape is
    the Summary's."""
    shape = tuple(int(s) for s in series.get_shape(False))
    axes = series.get_axes(False)
    if axes.endswith("S") and shape[-1] == 1:
        axes, shape = axes[:-1], shape[:-1]
    if axes[-2:] != "YX" or len(set(axes)) != len(axes):
        raise TiffRefused(f"series axes {axes!r}: expected ...YX")
    lead = dict(zip(axes[:-2], shape[:-2], strict=True))
    if any(n != 1 for a, n in lead.items() if a not in "TZC"):
        raise TiffRefused(f"series axes {axes!r} shape {shape}: extra axes")
    tzc = tuple(lead.get(a, 1) for a in "TZC")
    if series.kind == "mmstack":
        want = tuple(
            int((summary or {}).get(k, -1)) for k in ("Frames", "Slices", "Channels")
        )
        if tzc != want:
            raise TiffRefused(
                f"MMStack series is {tzc} (T, Z, C), its Summary says {want}: "
                "continuation files missing?"
            )
    n = int(np.prod(shape[:-2]))
    if len(series.pages) != n:
        raise TiffRefused(f"series lists {len(series.pages)} frames, expected {n}")
    grids = np.indices(tzc).reshape(3, -1)
    coords = []
    for a in axes[:-2]:
        coords.append(grids["TZC".index(a)] if a in "TZC" else np.zeros_like(grids[0]))
    flat = np.ravel_multi_index(coords, shape[:-2])
    return flat.reshape(tzc), tzc, (shape[-2], shape[-1])


def open_tiff_raw(master, crop_dir=None, *, check_product_grid: bool = True) -> TiffRaw:
    """The OME-TIFF acquisition whose master file is `master` (or the leaf directory
    holding it: the shortest `*.ome.tif` name, `opym.discovery`'s rule), with the
    crop from `crop_dir` (default: the directory PetaKit read). Reads metadata only.
    `TiffRefused` for anything ambiguous (module docstring)."""
    import tifffile

    from opym.utils import dsr_shape_zyx

    master = Path(master).expanduser().resolve()
    if master.is_dir():
        from opym.discovery import select_master_ome_tif

        found = select_master_ome_tif(master)
        if found is None:
            raise TiffRefused(f"{master}: no *.ome.tif")
        master = found.resolve()
    dz = acq_z_step_um(master.parent)
    tf = tifffile.TiffFile(str(master))
    try:
        series = tf.series[0]
        kind = series.kind
        if kind not in ("mmstack", "ome"):
            raise TiffRefused(f"{master}: series kind {kind!r}, expected mmstack/ome")
        if series.dtype != np.uint16:
            raise TiffRefused(f"{master}: dtype {series.dtype}, expected uint16")
        mm = tf.micromanager_metadata or {}
        summary = mm.get("Summary") if isinstance(mm, dict) else None
        index, (T, Z, C), (H, W) = _series_index(series, summary)
        planes, psz = _ome_planes(tf.ome_metadata)
        pages = list(series.pages)
    finally:
        tf.close()
    for what, v in (
        ("OME PhysicalSizeZ", psz),
        ("MM z-step_um", (summary or {}).get("z-step_um")),
    ):
        if (
            v is not None
            and float(v) > 0
            and not math.isclose(float(v), dz, rel_tol=1e-6)
        ):
            raise TiffRefused(f"{master}: {ACQ_SETTINGS} stepSizeUm {dz} != {what} {v}")
    prov = crop_provenance(master, crop_dir, raw_zc=(Z, C), frame_yx=(H, W))
    rois = {k: (None if v is None else tuple(v)) for k, v in prov["rois"].items()}
    y0, y1, x0, x1 = rois[prov["channel_map"][0][2]]
    shape = (T, Z, y1 - y0, x1 - x0)
    if check_product_grid:
        grid = tuple(dsr_shape_zyx(shape[1:], dz, XY_PIXEL_SIZE_UM, SHEET_ANGLE_DEG))
        cdir = Path(prov["crop_dir"])
        dsr = next(
            (
                f
                for d in DSR_DIRS
                if (cdir / d).is_dir()
                for f in sorted((cdir / d).glob("*.tif"))[:1]
            ),
            None,
        )
        if dsr is None:
            raise TiffRefused(
                f"{cdir}: no deskew output ({', '.join(DSR_DIRS)}); cannot show this "
                "crop made the existing product (check_product_grid=False to skip)"
            )
        got = _tiff_shape(dsr)
        if got != grid:
            raise TiffRefused(
                f"{dsr}: deskew grid {got}, the crop and step give {grid}; the "
                "product was not made from this crop"
            )
    rcs = sorted({m[1] for m in prov["channel_map"]})
    from opym import timeline

    per = [
        timeline.times_from_arrays(
            t_ms=[planes.get((t, 0, rc), float("nan")) for t in range(T)]
        )
        for rc in rcs
    ]
    start, start_epoch = _start_time(summary)
    files = []
    for fr in pages:
        if fr is not None:
            p = fr.parent.filehandle.path
            if p not in files:
                files.append(p)
    files = [str(master)] + sorted(
        (p for p in files if Path(p).resolve() != master),
        key=lambda p: (len(Path(p).name), Path(p).name),
    )
    src = TiffRaw(
        master=master,
        paths=[Path(p) for p in files],
        shape_tzyx=shape,
        out_channels=list(prov["out_channels"]),
        channel_map=prov["channel_map"],
        rois=rois,
        provenance=prov,
        dz_um=dz,
        times_s=timeline.combine_stores(per),
        start_time=start,
        start_epoch_s=start_epoch,
        series_kind=kind,
        _pages=pages,
        _index=index,
        _frame_yx=(H, W),
    )
    return src
