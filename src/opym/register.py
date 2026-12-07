# Ruff style: Compliant
"""Automatic channel (camera-to-camera) registration of a processed store.

    opym-register STORE [STORE ...]            show the estimate (default)
    opym-register --apply STORE [STORE ...]    write the reliable results
    opym-register --json STORE [STORE ...]     one JSON object on stdout (README)

STORE is a processed viewer store (``<base>/viewer/<leaf>_dsr.ome.zarr``). For each
moving channel the (z, y, x) shift that lands it on the reference channel is
estimated and, with ``--apply``, written to ``<stem>.align.json`` beside the store:
the schema-1 sidecar the manual aligner (channelaligner) writes, so a manual and an
automatic result are interchangeable. opym does not resample pixels; viewers apply
the shift (napari translate, ChimeraX) and ``chanalign export`` writes an aligned copy.

Sign: a shift is in micrometres (z, y, x), to ADD to the moving channel's positions
so it lands on the reference (a feature at p is drawn at p + shift). This is
``scipy.ndimage.shift`` and napari's ``layer.translate``.

Method (docs: README "Channel registration"). Per timepoint each channel is made
float32, the background (the median of its nonzero voxels plus `BACKGROUND_SD` robust
sd of them; the zero fill outside a deskewed hull is not background) is subtracted, it
is clipped at 0 and smoothed (gaussian, 1 voxel).
The two volumes are registered by 3-D phase cross-correlation (upsample 20, no
window), on a coarse pyramid level (the finest with at most `COARSE_VOXELS` voxels)
and then on a fine one (the finest with at most `FINE_VOXELS`): the fine moving volume
is first moved by the coarse estimate rounded to whole fine voxels and the residual is
correlated (that fine correlation is the residual pass), so the total is the whole
part plus the residual. With a single level the extra residual pass is run on that
level. An axis that is
not searched is max-projected away. The result is the median over a few timepoints. It
is reported as reliable only when all of these hold:

- the 3-D normalised cross-correlation (NCC) of the pair after the shift (fine level,
  interior only) is at least `MIN_NCC_AFTER`;
- on every searched axis the coarse and the fine estimate differ by at most
  `MAX_DISAGREEMENT_VOX` coarse voxel;
- no axis shifts by more than `max_shift_um`;
- the shift varies by at most `MAX_SPREAD_UM` over the timepoints used;
- when some axis shifts by `GAIN_MIN_SHIFT_VOX` fine voxel or more, the NCC rose by at
  least `MIN_NCC_GAIN` (so an already aligned pair is not refused).

An unreliable result is reported and never written.

Backends: the estimate runs in numpy (the reference) or in torch on a CUDA device
(`opym._register_torch`, the same math, imported only when used). `backend` is "auto"
(torch on CUDA when a test FFT runs there and enough memory is free, else numpy),
"numpy" or "torch" (CUDA if usable, else torch on the CPU); `OPYM_REGISTER_BACKEND`
sets it when the argument is not given.

The module imports with numpy only (the light base); scipy, skimage and zarr are
imported inside the functions that use them.
"""

from __future__ import annotations

import argparse
import contextlib
import itertools
import json
import math
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .store import LAYOUT_KEY, read_attrs, read_progress

AXES = ("z", "y", "x")
SCHEMA_VERSION = 1
METHOD = "phase_xcorr"
MODEL = "translation"

SIGMA_VOX = 1.0  # smoothing before correlating
BACKGROUND_SD = 3.0  # background = median + this many robust sd of the nonzero voxels
UPSAMPLE = 20  # the correlation peak is found to 1/UPSAMPLE voxel
DEFAULT_MAX_SHIFT_UM = 5.0
COARSE_VOXELS = 8 * 2**20  # coarse level: the finest with at most this many voxels
FINE_VOXELS = 64 * 2**20  # fine level: the finest with at most this many voxels
DEFAULT_TIMEPOINTS = 3
# The reliability gates (see the module docstring).
MIN_NCC_AFTER = 0.15
MAX_DISAGREEMENT_VOX = 1.0  # coarse vs fine estimate, in coarse voxels
MAX_SPREAD_UM = 1.0
MIN_NCC_GAIN = 0.02
GAIN_MIN_SHIFT_VOX = 1.0
MIN_DIM = 8  # a volume needs at least this many voxels along every axis
BACKENDS = ("auto", "numpy", "torch")
BACKEND_ENV = "OPYM_REGISTER_BACKEND"
READ_THREADS = 16  # chunk-parallel read of one volume: at most this many threads
# Peak torch reserved memory per voxel of the fine level: measured 44 to 51.2 bytes on
# the four real stores (what the GPU loses besides the CUDA context; the allocated
# peak is 40.2); the check takes the worst.
GPU_BYTES_PER_VOXEL = 52
GPU_MEMORY_MARGIN = 1.25  # free memory must be this much above the estimate
# The CUDA context of the process (measured 647 MiB bare, 721 MiB held after a full
# estimate on an RTX PRO 6000 Blackwell): added to the free-memory need. The probe has
# usually made the context by then, so it is counted twice (the safe side).
GPU_CONTEXT_BYTES = 700 * 2**20

# The key set and order of the sidecar (channelaligner schema 1).
RECORD_KEYS = (
    "version",
    "store",
    "shape_zyx",
    "voxel_um",
    "reference",
    "reference_label",
    "moving",
    "method",
    "model",
    "axes_used",
    "timepoints_used",
    "confidence",
    "spread_um",
    "created",
    "tool_version",
)
_REQUIRED_KEYS = RECORD_KEYS[:7]


class AlignmentError(ValueError):
    """A sidecar that cannot be read, or must not be written."""


@dataclass
class ShiftEstimate:
    """The shift of one moving volume onto a reference volume.

    `shift_vox` and `shift_um` are (z, y, x) and are ADDED to the moving volume to
    land it on the reference (`scipy.ndimage.shift` convention); an axis that was not
    searched is 0. `ncc_before` / `ncc_after` are the 3-D NCC of the pair (interior)
    without and with the shift. `level_disagreement_vox` is the largest difference,
    over the searched axes, between the coarse and the fine estimate, in coarse
    voxels (0 when one level was used). `reasons` says why `reliable` is False.
    """

    shift_vox: tuple[float, float, float]
    shift_um: tuple[float, float, float]
    ncc_before: float
    ncc_after: float
    level_disagreement_vox: float
    reliable: bool
    reasons: list[str] = field(default_factory=list)
    axes: tuple[str, ...] = AXES
    featureless: bool = False  # a channel had no signal: nothing was estimated


@dataclass
class ChannelResult:
    """One moving channel of a store: the median over the timepoints used.

    `shift_um` is in micrometres, so it is the same on every pyramid level;
    `shift_vox` is in voxels of `level`.
    """

    channel: int
    label: str
    shift_um: tuple[float, float, float]
    shift_vox: tuple[float, float, float]
    spread_um: tuple[float, float, float]
    timepoints_used: list[int]
    ncc_before: float
    ncc_after: float
    level_disagreement_vox: float
    level: int
    reliable: bool
    reasons: list[str] = field(default_factory=list)

    @property
    def confidence(self) -> float:
        return self.ncc_after


@dataclass
class StoreEstimate:
    """The estimate for every moving channel of one store."""

    store: str  # real path
    shape_zyx: tuple[int, int, int]  # level 0
    voxel_um: tuple[float, float, float]  # level 0
    reference: int
    reference_label: str
    axes: tuple[str, ...]
    level: int  # the fine level
    channels: list[ChannelResult] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    coarse_level: int | None = None
    backend: str = "numpy"  # "numpy", "torch:cuda:0", "torch:cpu"
    device_name: str = ""  # the GPU's name, "" on the CPU
    timings_s: dict = field(default_factory=dict)  # stage -> seconds (_STAGES), total
    # peak torch RESERVED memory (what the GPU loses besides the CUDA context) and peak
    # torch ALLOCATED memory; None off the GPU
    gpu_peak_mb: float | None = None
    gpu_alloc_peak_mb: float | None = None


# --- the estimator ---------------------------------------------------------------


def _axes_tuple(axes) -> tuple[str, ...]:
    chosen = {a.lower() for a in axes}
    if not chosen or not chosen <= set(AXES):
        raise ValueError(f"axes must be a non-empty subset of z, y, x, got {axes!r}")
    return tuple(a for a in AXES if a in chosen)


def _preprocess(vol: np.ndarray) -> np.ndarray:
    """Float32, background subtracted, clipped at 0, smoothed.

    The background is the median + 3 robust sd of the nonzero voxels.
    """
    from scipy import ndimage

    v = np.array(vol, dtype=np.float32)
    if v.ndim != 3 or min(v.shape) < MIN_DIM:
        raise ValueError(
            f"need a 3-D volume with at least {MIN_DIM} voxels per axis, "
            f"got shape {v.shape}"
        )
    # The background is the median of the NONZERO voxels plus BACKGROUND_SD robust
    # standard deviations of them (1.4826 MAD): a deskewed product is 0 outside the raw
    # hull, and that fill must not set the background (when it is more than half the
    # volume the median is 0, a pedestal survives and the shared fill footprint
    # dominates the correlation). The extra margin removes the positive half of the
    # noise, which a dim pair would otherwise share inside the fill. A volume with no
    # nonzero voxel keeps the plain median.
    nonzero = v[v != 0]
    ref = nonzero if nonzero.size else v
    med = float(np.median(ref))
    mad = float(np.median(np.abs(ref - np.float32(med))))
    v -= np.float32(med + BACKGROUND_SD * 1.4826 * mad)
    np.maximum(v, 0, out=v)
    return ndimage.gaussian_filter(v, SIGMA_VOX)


def _featureless(vol: np.ndarray) -> bool:
    """True when a preprocessed volume has no signal (or is not finite)."""
    return not np.isfinite(vol).all() or float(vol.max() - vol.min()) <= 0


def _ncc(a: np.ndarray, b: np.ndarray) -> float:
    """Zero-mean normalised cross-correlation of two arrays."""
    x = a.astype(np.float64).ravel()
    y = b.astype(np.float64).ravel()
    x -= x.mean()
    y -= y.mean()
    d = math.sqrt(float(x @ x) * float(y @ y))
    return float(x @ y) / d if d > 0 else 0.0


def _volume_ncc(ref: np.ndarray, mov: np.ndarray, shift_vox) -> tuple[float, float]:
    """3-D NCC of the preprocessed volumes, (without, with) the shift, over the
    interior: a margin of the shift plus one voxel is cut on every side, so what moved
    in from outside does not count."""
    from scipy import ndimage

    margin = [math.ceil(abs(float(v))) + 1 for v in shift_vox]
    if any(n - 2 * k < 2 for n, k in zip(ref.shape, margin)):
        return 0.0, 0.0
    sl = tuple(slice(k, n - k) for n, k in zip(ref.shape, margin))
    moved = ndimage.shift(
        mov,
        np.asarray(shift_vox, dtype=float),
        order=1,
        mode="constant",
        prefilter=False,
    )
    return _ncc(ref[sl], mov[sl]), _ncc(ref[sl], moved[sl])


def _shift_whole(vol: np.ndarray, shift_vox) -> np.ndarray:
    """`vol` moved by whole voxels (an exact copy); 0 moves in from outside."""
    s = [int(v) for v in shift_vox]
    out = np.zeros_like(vol)
    src, dst = [], []
    for n, d in zip(vol.shape, s):
        if abs(d) >= n:
            return out
        src.append(slice(max(0, -d), n - max(0, d)))
        dst.append(slice(max(0, d), n - max(0, -d)))
    out[tuple(dst)] = vol[tuple(src)]
    return out


def _correlate(ref: np.ndarray, mov: np.ndarray, axes: tuple[str, ...]) -> np.ndarray:
    """The (z, y, x) shift, in voxels, that moves `mov` onto `ref` (3-D phase
    cross-correlation, no window). The axes not searched are max-projected away
    (a lateral-only search correlates the z projections); they stay 0."""
    from skimage.registration import phase_cross_correlation

    flags = [a in axes for a in AXES]
    drop = tuple(i for i, f in enumerate(flags) if not f)
    if drop:
        ref, mov = ref.max(axis=drop), mov.max(axis=drop)
    found = phase_cross_correlation(
        ref, mov, upsample_factor=UPSAMPLE, normalization=None
    )[0]
    out = np.zeros(3)
    out[[i for i, f in enumerate(flags) if f]] = np.asarray(found, dtype=float)
    return out


def _correlate_refined(
    ref: np.ndarray, mov: np.ndarray, axes: tuple[str, ...], be=None
) -> np.ndarray:
    """`_correlate`, then one residual pass: `mov` is moved by the first estimate
    rounded to whole voxels (exact, no interpolation), the residual is correlated, and
    the total is the whole part plus the residual. One correlation alone pulls a shift
    toward zero; the residual is small, so its error is too. `be` is the backend whose
    volumes `ref` and `mov` are (default numpy)."""
    be = be or _NUMPY
    whole = np.round(be.correlate(ref, mov, axes))
    return whole + be.correlate(ref, be.shift_whole(mov, whole), axes)


def _gate_reasons(
    shift_vox,
    voxel_um,
    ncc_before: float,
    ncc_after: float,
    disagreement_vox: float,
    axes: tuple[str, ...],
    max_shift_um: float,
) -> list[str]:
    """Why a result is not reliable (empty when it is). `disagreement_vox` is the
    coarse/fine difference in coarse voxels (0 for a single level)."""
    reasons = []
    if ncc_after < MIN_NCC_AFTER:
        reasons.append(f"ncc after the shift {ncc_after:.3f} < {MIN_NCC_AFTER}")
    if disagreement_vox > MAX_DISAGREEMENT_VOX:
        reasons.append(
            f"the coarse and fine levels disagree by {disagreement_vox:.2f} coarse "
            f"voxel > {MAX_DISAGREEMENT_VOX}"
        )
    for a, v, u in zip(AXES, shift_vox, voxel_um):
        if a in axes and abs(v * u) > max_shift_um:
            reasons.append(f"shift {v * u:+.2f} um on {a} exceeds {max_shift_um} um")
    if max(abs(v) for v in shift_vox) >= GAIN_MIN_SHIFT_VOX:
        gain = ncc_after - ncc_before
        if gain < MIN_NCC_GAIN:
            reasons.append(
                f"the shift raises the ncc by only {gain:.3f} < {MIN_NCC_GAIN}"
            )
    return reasons


def _featureless_estimate(axes) -> ShiftEstimate:
    zero = (0.0, 0.0, 0.0)
    return ShiftEstimate(
        zero,
        zero,
        0.0,
        0.0,
        0.0,
        False,
        ["featureless: a channel has no signal above its background"],
        axes,
        True,
    )


# open: the store open; setup: backend resolution (torch import, CUDA init); read: the
# time spent waiting for a volume (reads overlap the compute); the rest is compute
_STAGES = ("open", "setup", "read", "preprocess", "correlate", "gate")


class _Backend:
    """Where the volumes live and the five operations of the estimate: `prep` (cast,
    background, clip, smooth), `featureless`, `shift_whole`, `correlate` (the (z, y, x)
    voxel shift as a numpy array) and `ncc` (before, after). A subclass implements the
    underscored versions; these wrappers add the wall time per stage (after `sync`, so
    asynchronous device work is counted) to `timings`."""

    name = "numpy"
    device_name = ""

    def __init__(self):
        self.timings = dict.fromkeys(_STAGES, 0.0)

    def sync(self):
        pass

    def peak_mb(self):
        return None

    def alloc_peak_mb(self):
        return None

    def release(self):
        pass

    def timed(self, stage, fn, *args):
        t0 = time.perf_counter()
        out = fn(*args)
        self.sync()
        self.timings[stage] += time.perf_counter() - t0
        return out

    def prep(self, vol):
        return self.timed("preprocess", self._prep, vol)

    def featureless(self, vol):
        return self.timed("preprocess", self._featureless, vol)

    def shift_whole(self, vol, whole):
        return self.timed("correlate", self._shift_whole, vol, whole)

    def correlate(self, ref, mov, axes):
        return self.timed("correlate", self._correlate, ref, mov, axes)

    def ncc(self, ref, mov, shift):
        return self.timed("gate", self._ncc, ref, mov, shift)


class _NumpyBackend(_Backend):
    """The reference: numpy / scipy / skimage on the CPU."""

    # looked up at call time, so the module functions can be patched in tests
    def _prep(self, vol):
        return _preprocess(vol)

    def _featureless(self, vol):
        return _featureless(vol)

    def _shift_whole(self, vol, whole):
        return _shift_whole(vol, whole)

    def _correlate(self, ref, mov, axes):
        return _correlate(ref, mov, axes)

    def _ncc(self, ref, mov, shift):
        return _volume_ncc(ref, mov, shift)


_NUMPY = _NumpyBackend()


def _backend_name(backend) -> str:
    """The requested backend: the argument, else `OPYM_REGISTER_BACKEND`, else auto."""
    from_env = backend is None
    if from_env:
        backend = os.environ.get(BACKEND_ENV) or "auto"
    name = str(backend).strip().lower()
    if name not in BACKENDS:
        where = f" (from {BACKEND_ENV})" if from_env and name else ""
        raise ValueError(f"backend must be one of {BACKENDS}, got {backend!r}{where}")
    return name


def _resolve_backend(backend, device, voxels: int):
    """(backend object, notes). `voxels` is the largest volume that will be
    processed (sizes the device-memory check). "auto" is torch on CUDA when a test FFT
    runs there (`opym.dealias._cuda_usable`), else numpy; "torch" is torch on CUDA if
    usable, else torch on the CPU; either falls back to numpy (and says why in the
    notes, or raises for an unimportable torch under "torch") when the device lacks
    the free memory the estimate needs. `device` pins the torch device ("cpu",
    "cuda:1"); it is used only by "torch" (and by "auto" for a CUDA device)."""
    name = _backend_name(backend)
    if name == "numpy":
        return _NumpyBackend(), []
    try:
        import torch
    except ImportError as e:
        if name == "torch":
            raise
        return _NumpyBackend(), [f"auto: torch is not importable ({e}); used numpy"]
    from . import dealias

    want = torch.device(device) if device is not None else None
    if want is not None and want.type == "cpu":
        if name == "auto":
            return _NumpyBackend(), ["auto: a cpu device was given; used numpy"]
        dev = want
    else:
        try:
            usable = dealias._cuda_usable()
        except Exception as e:  # noqa: BLE001
            usable = False
            why = f"{type(e).__name__}: {e}"
        else:
            why = "no CUDA device on which torch can run an FFT"
        if not usable:
            if want is not None:
                raise RuntimeError(f"device {want} requested but CUDA is not usable")
            if name == "auto":
                return _NumpyBackend(), [f"auto: {why}; used numpy"]
            dev = torch.device("cpu")
        else:
            dev = want or torch.device("cuda")
        if dev.type == "cuda" and dev.index is None:
            dev = torch.device("cuda", torch.cuda.current_device())
    notes: list[str] = []
    if dev.type == "cuda":
        need = int(voxels * GPU_BYTES_PER_VOXEL * GPU_MEMORY_MARGIN) + GPU_CONTEXT_BYTES
        try:
            free = int(torch.cuda.mem_get_info(dev)[0])
        except Exception as e:  # noqa: BLE001
            return _NumpyBackend(), [f"{name}: cannot query {dev} ({e}); used numpy"]
        if free < need:
            return _NumpyBackend(), [
                f"{name}: {dev} has {free / 2**20:.0f} MiB free, the estimate needs "
                f"about {need / 2**20:.0f} MiB; used numpy"
            ]
    from ._register_torch import TorchBackend

    return TorchBackend(dev), notes


def _finish(
    ref, mov, shift, voxel_um, axes, max_shift_um, disagreement: float = 0.0, be=None
) -> ShiftEstimate:
    """The estimate for preprocessed `ref`, `mov` and a (z, y, x) voxel `shift`:
    NCC before and after, the gates."""
    shift = [float(v) for v in shift]
    before, after = (be or _NUMPY).ncc(ref, mov, shift)
    shift_um = tuple(s * u for s, u in zip(shift, voxel_um))
    reasons = _gate_reasons(
        shift, voxel_um, before, after, disagreement, axes, max_shift_um
    )
    return ShiftEstimate(
        tuple(shift),
        shift_um,
        before,
        after,
        float(disagreement),
        not reasons,
        reasons,
        axes,
    )


def estimate_shift(
    ref: np.ndarray,
    mov: np.ndarray,
    *,
    voxel_um=(1.0, 1.0, 1.0),
    axes=AXES,
    max_shift_um: float = DEFAULT_MAX_SHIFT_UM,
    backend: str | None = None,
    device: str | None = None,
) -> ShiftEstimate:
    """The (z, y, x) shift of `mov` that lands it on `ref` (both 3-D, same shape).

    Adding `shift_vox` to the positions of `mov` (`scipy.ndimage.shift(mov,
    shift_vox)`) moves it onto `ref`. `voxel_um` is the (z, y, x) voxel size; only
    `axes` are searched. One level, 3-D phase correlation to 1/`UPSAMPLE` voxel, plus
    one residual pass after a whole-voxel pre-shift; `level_disagreement_vox` is 0
    (`estimate_store` adds the coarse/fine check). `backend` ("auto", "numpy",
    "torch"; default: `OPYM_REGISTER_BACKEND`, else "auto") and `device` are as in
    `estimate_store`.
    """
    ref, mov = np.asarray(ref), np.asarray(mov)
    if ref.shape != mov.shape:
        raise ValueError(f"shapes differ: {ref.shape} and {mov.shape}")
    axes = _axes_tuple(axes)
    voxel_um = tuple(float(v) for v in voxel_um)
    be, _ = _resolve_backend(backend, device, ref.size)
    try:
        ref_p, mov_p = be.prep(ref), be.prep(mov)
        if be.featureless(ref_p) or be.featureless(mov_p):
            return _featureless_estimate(axes)
        shift = _correlate_refined(ref_p, mov_p, axes, be)
        return _finish(ref_p, mov_p, shift, voxel_um, axes, max_shift_um, be=be)
    finally:
        ref_p = mov_p = None
        be.release()


def _estimate_levels(
    store, t, ref_c, mov_c, coarse, fine, axes, max_shift_um, be=None
) -> ShiftEstimate:
    """One timepoint: correlate on the coarse level, pre-shift the fine moving volume
    by that rounded to whole fine voxels, correlate the residual; total = whole +
    residual (fine voxels). With one level (`coarse == fine`): one correlation plus one
    residual pass."""
    be = be or _NUMPY
    vox_c, vox_f = store.voxel_um(coarse), store.voxel_um(fine)

    def load(level, c):
        vol = be.timed("read", store.volume, level, t, c)
        return be.prep(vol)

    ref, mov = load(coarse, ref_c), load(coarse, mov_c)
    if be.featureless(ref) or be.featureless(mov):
        return _featureless_estimate(axes)
    if fine == coarse:
        shift_c = _correlate_refined(ref, mov, axes, be)
        return _finish(ref, mov, shift_c, vox_c, axes, max_shift_um, be=be)
    shift_c = be.correlate(ref, mov, axes)
    shift_um_c = shift_c * np.array(vox_c)
    ref = mov = None  # free the coarse volumes before the fine ones are loaded
    ref, mov = load(fine, ref_c), load(fine, mov_c)
    if be.featureless(ref) or be.featureless(mov):
        return _featureless_estimate(axes)
    whole = np.round(shift_um_c / np.array(vox_f))
    total = whole + be.correlate(ref, be.shift_whole(mov, whole), axes)
    disagreement = max(
        (
            abs(total[i] * vox_f[i] - shift_um_c[i]) / vox_c[i]
            for i, a in enumerate(AXES)
            if a in axes
        ),
        default=0.0,
    )
    return _finish(ref, mov, total, vox_f, axes, max_shift_um, disagreement, be=be)


# --- stores ----------------------------------------------------------------------


@dataclass
class _Store:
    path: str
    arrays: list = field(repr=False)
    names: list[str]
    scales: list[list[float]]
    labels: list[str]

    @property
    def n_t(self) -> int:
        return self.arrays[0].shape[self.names.index("t")] if "t" in self.names else 1

    @property
    def n_c(self) -> int:
        return len(self.labels)

    def shape_zyx(self, level: int = 0) -> tuple[int, int, int]:
        return tuple(int(n) for n in self.arrays[level].shape[-3:])

    def voxel_um(self, level: int = 0) -> tuple[float, float, float]:
        return tuple(float(v) for v in self.scales[level][-3:])

    def volume(self, level: int, t: int, c: int) -> np.ndarray:
        idx = [t if n == "t" else c if n == "c" else 0 for n in self.names[:-3]]
        return _read_volume(self.arrays[level], tuple(idx))


def _read_volume(arr, idx: tuple) -> np.ndarray:
    """`np.asarray(arr[idx])` for the (z, y, x) volume at the leading index `idx`, read
    chunk by chunk on a small thread pool (Blosc decoding releases the GIL; 4 to 5
    times faster on a fine volume). The result is identical to the serial read. A
    store without chunks, or with one chunk to read, is read serially."""
    chunks = getattr(arr, "chunks", None)
    shape = tuple(arr.shape[-3:]) if chunks is not None else ()
    if chunks is None or len(shape) != 3:
        return np.asarray(arr[idx])
    grid = [
        [slice(i, min(i + c, n)) for i in range(0, n, c)]
        for n, c in zip(shape, chunks[-3:])
    ]
    tasks = list(itertools.product(*grid))
    if len(tasks) <= 1:
        return np.asarray(arr[idx])
    out = np.empty(shape, dtype=arr.dtype)

    def fetch(sl):
        out[sl] = arr[idx + sl]

    workers = max(1, min(READ_THREADS, len(tasks), os.cpu_count() or 1))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        list(pool.map(fetch, tasks))
    return out


def _read_plan(ts, reference, movers, coarse, fine) -> tuple[list, int]:
    """(the volumes `_estimate_levels` asks for, in its order; how many are one
    timepoint's): (level, t, c) keys, the reference once per moving channel."""
    plan = []
    for t in ts:
        for c in movers:
            plan += [(coarse, t, reference), (coarse, t, c)]
            if fine != coarse:
                plan += [(fine, t, reference), (fine, t, c)]
    return plan, len(plan) // max(1, len(ts))


class _Prefetcher:
    """A `_Store` look-alike (`voxel_um`, `volume`) that reads the volumes of `plan`
    ahead of the caller on one background thread, in the plan's order. At most `window`
    volumes (one timepoint's) beyond the last one asked for are queued or held, so the
    host memory is bounded. Each read is the store's own chunk-parallel one, so the
    volumes are identical to direct reads; a read error is raised at the `volume` call
    that wanted it. A volume not in the plan, or asked for out of order, is read
    directly (planned ones it skips are dropped). `close` cancels the queue and joins
    the thread; it is safe after an error."""

    def __init__(self, store, plan, window: int):
        self._store = store
        self._plan = list(plan)
        self._window = max(1, int(window))
        self._futures: dict[int, object] = {}
        self._pos = 0  # the plan entries before it are consumed or dropped
        self._next = 0  # the next plan entry to queue
        self._pool = (
            ThreadPoolExecutor(max_workers=1, thread_name_prefix="opym-register-read")
            if self._plan
            else None
        )
        self._fill()

    def voxel_um(self, level: int = 0):
        return self._store.voxel_um(level)

    def _fill(self):
        if self._pool is None:
            return
        self._next = max(self._next, self._pos)
        for i in range(self._next, min(len(self._plan), self._pos + self._window)):
            self._futures[i] = self._pool.submit(self._store.volume, *self._plan[i])
            self._next = i + 1

    def volume(self, level: int, t: int, c: int) -> np.ndarray:
        key = (level, t, c)
        i = next(
            (j for j in range(self._pos, len(self._plan)) if self._plan[j] == key),
            None,
        )
        if i is None:
            return self._store.volume(*key)
        for j in range(self._pos, i):
            dropped = self._futures.pop(j, None)
            if dropped is not None:
                dropped.cancel()
        self._pos = i + 1
        fut = self._futures.pop(i, None)
        self._fill()
        return self._store.volume(*key) if fut is None else fut.result()

    def close(self):
        pool, self._pool = self._pool, None
        if pool is not None:
            pool.shutdown(wait=True, cancel_futures=True)
        self._futures.clear()


def _open_store(path) -> _Store:
    """Open a processed store (layout 3, or a legacy store with multiscales at its
    root) read-only: its levels, per-level voxel size and channel labels."""
    import zarr

    path = Path(os.path.realpath(path))
    attrs, base = read_attrs(path), path
    if "multiscales" not in attrs:
        if LAYOUT_KEY not in attrs:
            raise ValueError(f"{path}: not a processed OME-Zarr store (no multiscales)")
        base = path / "0"
        attrs = read_attrs(base)
        if "multiscales" not in attrs:
            raise ValueError(f"{path}: no multiscales in series 0")
    ms = attrs["multiscales"][0]
    datasets = ms.get("datasets") or []
    if not datasets:
        raise ValueError(f"{path}: multiscales has no datasets")
    arrays = [zarr.open_array(str(base / d["path"]), mode="r") for d in datasets]
    ndim = arrays[0].ndim
    axes = ms.get("axes")
    if axes:
        names = [(a["name"] if isinstance(a, dict) else str(a)).lower() for a in axes]
    else:
        names = list("tczyx"[-ndim:])
    if len(names) != ndim or names[-3:] != ["z", "y", "x"]:
        raise ValueError(f"{path}: axes {names} do not end in z, y, x")
    scales = []
    for d in datasets:
        scale = [1.0] * ndim
        coord = list(d.get("coordinateTransformations") or [])
        coord += list(ms.get("coordinateTransformations") or [])
        for tr in coord:
            if tr.get("type") == "scale" and len(tr.get("scale", ())) == ndim:
                scale = [s * float(v) for s, v in zip(scale, tr["scale"])]
        scales.append(scale)
    n_c = arrays[0].shape[names.index("c")] if "c" in names else 1
    omero = attrs.get("omero") if isinstance(attrs.get("omero"), dict) else {}
    entries = omero.get("channels") or []
    labels = []
    for c in range(n_c):
        e = entries[c] if c < len(entries) and isinstance(entries[c], dict) else {}
        labels.append(str(e.get("label") or f"channel {c}"))
    return _Store(str(path), arrays, names, scales, labels)


def choose_level(shapes_zyx, max_voxels: int = FINE_VOXELS) -> int:
    """The finest pyramid level whose volume has at most `max_voxels` voxels (the
    coarsest level if none does)."""
    for k, shape in enumerate(shapes_zyx):
        if int(np.prod(shape, dtype=np.int64)) <= max_voxels:
            return k
    return len(shapes_zyx) - 1


def spread_timepoints(candidates, n: int) -> list[int]:
    """`n` of the timepoints `candidates`, spread evenly (first and last included
    when n >= 2)."""
    cand = sorted(candidates)
    if not cand:
        return []
    n = max(1, min(int(n), len(cand)))
    if n == 1:
        return [cand[0]]
    return sorted({cand[round(i * (len(cand) - 1) / (n - 1))] for i in range(n)})


def _eligible_timepoints(store: _Store, channels) -> list[int]:
    """Timepoints at which every channel in `channels` is written: all of them,
    unless the store's progress record lists what is done."""
    progress = read_progress(store.path)
    done = progress.get("done") if isinstance(progress, dict) else None
    if not done:
        return list(range(store.n_t))
    have = {(int(t), int(c)) for t, c in done}
    return [t for t in range(store.n_t) if all((t, c) in have for c in channels)]


def _aggregate(
    per_t: list[tuple[int, ShiftEstimate]],
    channel: int,
    label: str,
    voxel_um,
    level: int,
    axes,
    max_shift_um,
) -> ChannelResult:
    used = [(t, e) for t, e in per_t if not e.featureless]
    if not used:
        reasons = sorted({r for _, e in per_t for r in e.reasons}) or [
            "no usable timepoint"
        ]
        zero = (0.0, 0.0, 0.0)
        return ChannelResult(
            channel, label, zero, zero, zero, [], 0.0, 0.0, 0.0, level, False, reasons
        )
    vox = np.array([e.shift_vox for _, e in used])
    shift_vox = np.median(vox, axis=0)
    shift_um = shift_vox * np.array(voxel_um)
    um = vox * np.array(voxel_um)
    spread = um.max(axis=0) - um.min(axis=0)
    before = float(np.median([e.ncc_before for _, e in used]))
    after = float(np.median([e.ncc_after for _, e in used]))
    disagreement = max(e.level_disagreement_vox for _, e in used)
    reasons = _gate_reasons(
        shift_vox, voxel_um, before, after, disagreement, axes, max_shift_um
    )
    for a, s in zip(AXES, spread):
        if a in axes and s > MAX_SPREAD_UM:
            reasons.append(
                f"{a} varies by {s:.2f} um over the timepoints > {MAX_SPREAD_UM} um"
            )
    return ChannelResult(
        channel,
        label,
        tuple(float(v) for v in shift_um),
        tuple(float(v) for v in shift_vox),
        tuple(float(v) for v in spread),
        [t for t, _ in used],
        before,
        after,
        float(disagreement),
        level,
        not reasons,
        reasons,
    )


def _is_cuda_oom(e: BaseException) -> bool:
    """True for torch's `OutOfMemoryError` (torch need not be imported)."""
    return type(e).__name__ == "OutOfMemoryError" and type(e).__module__.startswith(
        "torch"
    )


def estimate_store(
    store,
    *,
    reference: int = 0,
    moving=None,
    timepoints: int = DEFAULT_TIMEPOINTS,
    level: int | None = None,
    axes=AXES,
    max_shift_um: float = DEFAULT_MAX_SHIFT_UM,
    backend: str | None = None,
    device: str | None = None,
) -> StoreEstimate:
    """Estimate the shift of each moving channel of a processed store.

    `moving` is a list of channel indices (default: every channel but `reference`).
    `timepoints` evenly spread timepoints (those with every needed channel written)
    are used; the shift is their median. By default the coarse level is the finest
    with at most `COARSE_VOXELS` voxels and the fine level the finest with at most
    `FINE_VOXELS`; `level` forces one level for both. Shifts are in micrometres (the
    same on every level).

    `backend` is "auto" (torch on CUDA when it can run an FFT there and enough memory
    is free, else numpy), "numpy" or "torch" (CUDA if usable, else torch on the CPU);
    the default is `OPYM_REGISTER_BACKEND`, else "auto". `device` pins the torch
    device ("cpu", "cuda:1"). `StoreEstimate.backend`, `device_name`, `timings_s`,
    `gpu_peak_mb` (torch reserved peak), `gpu_alloc_peak_mb` and `notes` say what ran
    and why a GPU was not used. A CUDA out-of-memory error is not an error: the store
    is redone on numpy and `notes` says so.
    """
    t_start = time.perf_counter()
    s = _open_store(store)
    t_open = time.perf_counter() - t_start
    axes = _axes_tuple(axes)
    if not 0 <= reference < s.n_c:
        raise ValueError(f"reference channel {reference} not in 0..{s.n_c - 1}")
    movers = (
        [c for c in range(s.n_c) if c != reference] if moving is None else list(moving)
    )
    for c in movers:
        if not 0 <= c < s.n_c:
            raise ValueError(f"moving channel {c} not in 0..{s.n_c - 1}")
        if c == reference:
            raise ValueError("a moving channel is the reference channel")
    shapes = [s.shape_zyx(k) for k in range(len(s.arrays))]
    if level is None:
        coarse = choose_level(shapes, COARSE_VOXELS)
        level = max(0, min(choose_level(shapes, FINE_VOXELS), coarse))
    elif not 0 <= level < len(s.arrays):
        raise ValueError(f"level {level} not in 0..{len(s.arrays) - 1}")
    else:
        coarse = level
    out = StoreEstimate(
        s.path,
        s.shape_zyx(0),
        s.voxel_um(0),
        reference,
        s.labels[reference],
        axes,
        level,
        coarse_level=coarse,
    )
    if not movers:
        out.notes.append("only one channel: nothing to register")
        return out
    ts = spread_timepoints(_eligible_timepoints(s, [reference, *movers]), timepoints)
    if not ts:
        out.notes.append("no timepoint has every channel written")
    voxel_um = s.voxel_um(level)
    biggest = max(int(np.prod(shapes[k], dtype=np.int64)) for k in {coarse, level})
    plan = _read_plan(ts, reference, movers, coarse, level)

    def run(be, reader):
        """Every timepoint and moving channel on `be`: {channel: [(t, estimate)]}."""
        per: dict[int, list[tuple[int, ShiftEstimate]]] = {c: [] for c in movers}
        try:
            for t in ts:
                for c in movers:
                    est = _estimate_levels(
                        reader, t, reference, c, coarse, level, axes, max_shift_um, be
                    )
                    per[c].append((t, est))
        finally:
            reader.close()
        return per

    # the reads start now and overlap the backend setup (torch import, CUDA init)
    reader = _Prefetcher(s, *plan)
    try:
        t_setup = time.perf_counter()
        be, notes = _resolve_backend(backend, device, biggest)
        setup_s = time.perf_counter() - t_setup
    except BaseException:
        reader.close()
        raise
    out.notes += notes
    out.backend, out.device_name = be.name, be.device_name
    oom = None
    try:
        per = run(be, reader)
        out.gpu_peak_mb = be.peak_mb()
        out.gpu_alloc_peak_mb = be.alloc_peak_mb()
    except Exception as e:  # noqa: BLE001
        if be.name == "numpy" or not _is_cuda_oom(e):
            raise
        oom = str(e).splitlines()[0] if str(e) else "CUDA out of memory"
    finally:
        be.release()
    if oom is not None:
        # a shared GPU filled up under us: the device is given back (the failed run's
        # tensors die with its frames, outside the `except`), the store redone on numpy
        out.notes.append(
            f"{out.backend}: CUDA out of memory during the estimate ({oom}); "
            "redone on numpy"
        )
        be = _NumpyBackend()
        out.backend, out.device_name = be.name, be.device_name
        out.gpu_peak_mb = out.gpu_alloc_peak_mb = None
        per = run(be, _Prefetcher(s, *plan))
    be.timings["open"] = t_open
    be.timings["setup"] = setup_s
    for c in movers:
        out.channels.append(
            _aggregate(per[c], c, s.labels[c], voxel_um, level, axes, max_shift_um)
        )
    out.timings_s = {**be.timings, "total": time.perf_counter() - t_start}
    return out


# --- the sidecar -----------------------------------------------------------------


def _tool_version() -> str:
    try:
        from importlib.metadata import version

        return f"opym {version('opym')}"
    except Exception:
        return "opym unknown"


def sidecar_path(store) -> Path:
    """`<folder of the store>/<stem>.align.json`, stem = the store's name without
    `.ome.zarr` / `.zarr` (the file channelaligner reads and writes)."""
    real = Path(os.path.realpath(store))
    name = real.name
    for suffix in (".ome.zarr", ".zarr"):
        if name.endswith(suffix):
            name = name[: -len(suffix)]
            break
    return real.parent / f"{name}.align.json"


def alignment_record(
    est: StoreEstimate, channels=None, *, created: str | None = None
) -> dict:
    """The schema-1 sidecar dict for `channels` (default: the reliable ones) of `est`.

    With several channels `confidence` is the lowest `ncc_after` and `spread_um` the
    largest spread per axis, so the one value covers all of them.
    """
    chosen = [c for c in est.channels if c.reliable] if channels is None else channels
    chosen = list(chosen)
    if not chosen:
        raise ValueError("no channel to record")
    spread = np.max([c.spread_um for c in chosen], axis=0)
    return {
        "version": SCHEMA_VERSION,
        "store": os.path.realpath(est.store),
        "shape_zyx": [int(n) for n in est.shape_zyx],
        "voxel_um": [float(v) for v in est.voxel_um],
        "reference": int(est.reference),
        "reference_label": est.reference_label,
        "moving": [
            {
                "channel": int(c.channel),
                "label": c.label,
                "shift_um": [round(float(v), 4) for v in c.shift_um],
            }
            for c in chosen
        ],
        "method": METHOD,
        "model": MODEL,
        "axes_used": list(est.axes),
        "timepoints_used": sorted({int(t) for c in chosen for t in c.timepoints_used}),
        "confidence": round(min(c.ncc_after for c in chosen), 4),
        "spread_um": [round(float(v), 4) for v in spread],
        "created": created or time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "tool_version": _tool_version(),
    }


def read_alignment(path) -> dict:
    """The sidecar at `path` as a dict. Raises `AlignmentError` when the file is
    unreadable, is not schema version 1, or lacks a required key."""
    try:
        with open(path, encoding="utf-8") as f:
            rec = json.load(f)
    except (OSError, ValueError) as e:
        raise AlignmentError(f"{path}: unreadable alignment file ({e})") from e
    if not isinstance(rec, dict) or rec.get("version") != SCHEMA_VERSION:
        got = rec.get("version") if isinstance(rec, dict) else rec
        raise AlignmentError(
            f"{path}: alignment file version {got!r}, expected {SCHEMA_VERSION}"
        )
    missing = [k for k in _REQUIRED_KEYS if k not in rec]
    if missing:
        raise AlignmentError(f"{path}: alignment file lacks {', '.join(missing)}")
    return rec


def _replace_blocker(path: Path) -> str | None:
    """Why the sidecar at `path` must not be replaced without `--force` (made by hand,
    or unreadable), or None when it may be written."""
    if not path.exists():
        return None
    try:
        existing = read_alignment(path)
    except AlignmentError as e:
        return f"{e}; not replaced (use --force)"
    if existing.get("method") == "manual":
        return f"{path} was made by hand (method manual); not replaced (use --force)"
    return None


def write_alignment(store, record: dict, *, force: bool = False) -> Path:
    """Write `record` as the sidecar of `store`, atomically (a temporary file, then
    `os.replace`), and return its path.

    An existing sidecar made by hand (`method: "manual"`), or one that cannot be
    read, is never replaced unless `force`; an earlier automatic one is. Writes beside
    the store only (no per-user fallback): an unwritable folder is an
    `AlignmentError`.
    """
    if record.get("version") != SCHEMA_VERSION:
        raise AlignmentError(f"record version {record.get('version')!r}, expected 1")
    path = sidecar_path(store)
    if not force:
        why = _replace_blocker(path)
        if why:
            raise AlignmentError(why)
    tmp = path.with_name(path.name + f".tmp{os.getpid()}")
    try:
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(record, f, indent=2)
        os.replace(tmp, path)
    except OSError as e:
        tmp.unlink(missing_ok=True)
        raise AlignmentError(f"cannot write {path}: {e}") from e
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    return path


# --- the command -----------------------------------------------------------------


def _fmt3(v, nd=3) -> str:
    return " ".join(f"{x:+.{nd}f}" for x in v)


def _fmt3_unsigned(v, nd=2) -> str:
    return " ".join(f"{x:.{nd}f}" for x in v)


def _levels_text(est: StoreEstimate) -> str:
    if est.coarse_level is None or est.coarse_level == est.level:
        return f"level {est.level}"
    return f"coarse level {est.coarse_level}, fine level {est.level}"


def _backend_line(est: StoreEstimate, gpu_pick: str | None = None) -> str:
    what = est.backend
    name = _device_label(est, gpu_pick)
    if name:
        what += f" ({name})"
    total = est.timings_s.get("total")
    took = f", {total:.2f} s" if isinstance(total, float) else ""
    return f"  backend {what}{took}"


def _device_label(est: StoreEstimate, gpu_pick: str | None) -> str:
    """The GPU's name, with the nvidia-smi index the CLI chose (when it chose)."""
    if not est.device_name:
        return ""
    return f"{est.device_name}, {gpu_pick}" if gpu_pick else est.device_name


def _report(est: StoreEstimate, gpu_pick: str | None = None) -> list[str]:
    lines = [
        f"{est.store}",
        f"  reference {est.reference} '{est.reference_label}', "
        f"{_levels_text(est)}, axes {''.join(est.axes)}",
        _backend_line(est, gpu_pick),
    ]
    lines += [f"  {n}" for n in est.notes]
    for c in est.channels:
        verdict = "reliable" if c.reliable else "REFUSED: " + "; ".join(c.reasons)
        lines.append(
            f"  channel {c.channel} '{c.label}': shift um (z y x) {_fmt3(c.shift_um)}"
            f" = voxels (level {c.level}) {_fmt3(c.shift_vox, 2)}; "
            f"confidence {c.ncc_after:.3f} (before {c.ncc_before:.3f}), "
            f"spread um {_fmt3_unsigned(c.spread_um)}, "
            f"timepoints {c.timepoints_used}: {verdict}"
        )
    return lines


# --- the JSON output -------------------------------------------------------------


def _jsonable(x):
    """`x` with numpy values as Python ones, tuples as lists and every non-finite
    float as None, so `json.dumps(..., allow_nan=False)` accepts it."""
    if isinstance(x, dict):
        return {str(k): _jsonable(v) for k, v in x.items()}
    if isinstance(x, list | tuple | np.ndarray):
        return [_jsonable(v) for v in (x.tolist() if hasattr(x, "tolist") else x)]
    if isinstance(x, bool | np.bool_):
        return bool(x)
    if isinstance(x, int | np.integer):
        return int(x)
    if isinstance(x, float | np.floating):
        return float(x) if math.isfinite(x) else None
    return x


def _sidecar_info(store) -> dict:
    """Where the sidecar goes, whether one is there, its `method`, and why `--apply`
    would refuse to replace it without `--force` (None when it would write)."""
    path = sidecar_path(store)
    method = None
    if path.exists():
        try:
            method = read_alignment(path).get("method")
        except AlignmentError:
            method = None
    return {
        "path": str(path),
        "exists": path.exists(),
        "method": method,
        "blocker": _replace_blocker(path),
    }


def _channel_json(c: ChannelResult) -> dict:
    return {
        "channel": c.channel,
        "label": c.label,
        "shift_um": list(c.shift_um),
        "spread_um": list(c.spread_um),
        "timepoints_used": list(c.timepoints_used),
        "ncc_before": c.ncc_before,
        "ncc_after": c.ncc_after,
        "reliable": c.reliable,
        "reasons": list(c.reasons),
        "shift_vox": list(c.shift_vox),
        "confidence": c.confidence,
    }


def _store_json(
    store,
    est: StoreEstimate | None,
    *,
    error=None,
    elapsed_s=0.0,
    gpu_pick=None,
    record=None,
    written=None,
    write_error=None,
) -> dict:
    """The per-store JSON object (keys in the README table). `est` None: the store
    could not be estimated and `error` says why."""
    out: dict = {
        "store": str(store),
        "ok": est is not None,
        "error": error,
        "reference": None,
        "reference_label": None,
        "axes": [],
        "shape_zyx": None,
        "voxel_um": None,
        "notes": [],
        "channels": [],
        "record": None,
        "backend": None,
        "elapsed_s": elapsed_s,
        "coarse_level": None,
        "level": None,
        "device_name": None,
        "timings_s": {},
        "gpu_peak_mb": None,
        "gpu_alloc_peak_mb": None,
        "sidecar": None,
        "written": None,
        "write_error": None,
    }
    if est is None:
        return out
    out.update(
        reference=est.reference,
        reference_label=est.reference_label,
        axes=list(est.axes),
        shape_zyx=list(est.shape_zyx),
        voxel_um=list(est.voxel_um),
        notes=list(est.notes),
        channels=[_channel_json(c) for c in est.channels],
        record=record,
        backend=est.backend,
        coarse_level=est.coarse_level,
        level=est.level,
        device_name=_device_label(est, gpu_pick) or None,
        timings_s=dict(est.timings_s),
        gpu_peak_mb=est.gpu_peak_mb,
        gpu_alloc_peak_mb=est.gpu_alloc_peak_mb,
        sidecar=_sidecar_info(store),
        written=written,
        write_error=write_error,
    )
    return _jsonable(out)


# --- the GPU choice --------------------------------------------------------------


def _nvidia_smi_gpus() -> list[tuple[int, int, int, str | None]]:
    """[(index, free MiB, utilisation %, compute capability "12.0" or None)] from
    nvidia-smi; raises when it is missing, fails, times out or prints something
    else."""
    res = subprocess.run(
        [
            "nvidia-smi",
            "--query-gpu=index,memory.free,utilization.gpu,compute_cap",
            "--format=csv,noheader,nounits",
        ],
        capture_output=True,
        text=True,
        timeout=5,
        check=True,
    )
    gpus = []
    for line in res.stdout.splitlines():
        if line.strip():
            f = [v.strip() for v in line.split(",")]
            cap = f[3] if len(f) > 3 and f[3] and f[3][0].isdigit() else None
            gpus.append((int(float(f[0])), int(float(f[1])), int(float(f[2])), cap))
    return gpus


def _pick_gpu(info: dict | None = None) -> str | None:
    """Set `CUDA_VISIBLE_DEVICES` to the GPU with the most free memory (tie: lower
    utilisation) and return a description, or return None (and set nothing) when it
    is already set or nvidia-smi gives no answer. `info`, when given, receives the
    pick's "compute_cap". Called by `main` before torch is imported, never by the
    library. The index is nvidia-smi's, which is CUDA's under `CUDA_DEVICE_ORDER=
    PCI_BUS_ID` (`main` sets it)."""
    if "CUDA_VISIBLE_DEVICES" in os.environ:
        return None
    try:
        gpus = _nvidia_smi_gpus()
    except Exception:  # noqa: BLE001  (missing, failing or odd nvidia-smi: no pick)
        return None
    if not gpus:
        return None
    idx, free, util, cap = max(gpus, key=lambda g: (g[1], -g[2]))
    os.environ["CUDA_VISIBLE_DEVICES"] = str(idx)
    if info is not None:
        info["compute_cap"] = cap
    note = f"nvidia-smi GPU {idx} ({free} MiB free, {util}% busy)"
    print(f"opym-register: using {note}", file=sys.stderr)
    return note


def _torch_lacks_kernels(cap: str | None) -> str | None:
    """ "sm_120" when the installed torch build has no kernels for a GPU of compute
    capability `cap` ("12.0"), else None (also when torch is not installed, cap is
    unknown or the build carries PTX the GPU can JIT). `torch.cuda.get_arch_list()`
    does not initialise CUDA, so no context is made."""
    if not cap or "." not in cap:
        return None
    try:
        import torch

        archs = list(torch.cuda.get_arch_list())
        major, minor = (int(v) for v in cap.split(".")[:2])
    except Exception:  # noqa: BLE001  (no torch, or an odd capability string)
        return None
    for a in archs:
        kind, _, ver = a.partition("_")
        if not ver.isdigit() or len(ver) < 2:  # e.g. "sm_90a": skipped
            continue
        a_major, a_minor = int(ver[:-1]), int(ver[-1])
        if kind == "sm" and a_major == major and a_minor <= minor:
            return None  # SASS runs on the same major, equal or newer minor
        if kind == "compute" and (a_major, a_minor) <= (major, minor):
            return None  # PTX of an older architecture runs on a newer GPU
    return f"sm_{major}{minor}"


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="opym-register",
        description="Estimate the camera-to-camera shift of a processed store's "
        "channels and (with --apply) write it as <stem>.align.json beside the store. "
        "Shifts are in micrometres (z y x), added to the moving channel to land it "
        "on the reference. Dry run unless --apply.",
    )
    p.add_argument("stores", nargs="+", metavar="STORE", help="*_dsr.ome.zarr")
    p.add_argument("--reference", type=int, default=0, help="reference channel (0)")
    p.add_argument(
        "--moving", type=int, nargs="+", metavar="N", help="moving channels (the rest)"
    )
    p.add_argument("--axes", default="zyx", help="axes to search, e.g. yx (zyx)")
    p.add_argument(
        "--timepoints",
        type=int,
        default=DEFAULT_TIMEPOINTS,
        help=f"timepoints to use, spread evenly ({DEFAULT_TIMEPOINTS})",
    )
    p.add_argument(
        "--level",
        type=int,
        help="use this one pyramid level (default: coarse up to 8 M voxels, then "
        "fine up to 64 M voxels)",
    )
    p.add_argument(
        "--max-shift-um",
        type=float,
        default=DEFAULT_MAX_SHIFT_UM,
        help=f"refuse a larger shift on any axis ({DEFAULT_MAX_SHIFT_UM})",
    )
    p.add_argument(
        "--backend",
        choices=BACKENDS,
        help="auto: torch on a CUDA GPU when it can run and has the memory, else "
        f"numpy; numpy; torch (default: ${BACKEND_ENV}, else auto)",
    )
    p.add_argument(
        "--device",
        help="pin the torch device, e.g. cuda:1 or cpu (skips the nvidia-smi pick)",
    )
    p.add_argument(
        "--json",
        action="store_true",
        help="print one JSON object (schema in the README) and nothing else on "
        "stdout; progress and warnings go to stderr",
    )
    p.add_argument("--apply", action="store_true", help="write the reliable results")
    p.add_argument(
        "--force", action="store_true", help="replace a sidecar made by hand"
    )
    return p


def _run_store(store, args, axes, gpu_pick) -> tuple[dict, list[str], bool]:
    """Estimate (and with `--apply` write) one store: (its JSON object, the human
    lines, whether this store makes the exit code 1)."""
    t0 = time.perf_counter()
    try:
        est = estimate_store(
            store,
            reference=args.reference,
            moving=args.moving,
            timepoints=args.timepoints,
            level=args.level,
            axes=axes,
            max_shift_um=args.max_shift_um,
            backend=args.backend,
            device=args.device,
        )
    except Exception as e:  # one bad store must not stop the others
        err = f"{type(e).__name__}: {e}" if not str(e) else str(e)
        entry = _store_json(store, None, error=err, elapsed_s=time.perf_counter() - t0)
        return entry, [f"{store}", f"  error: {err}"], True
    elapsed = time.perf_counter() - t0
    if getattr(args, "no_kernels_note", None):
        est.notes.append(args.no_kernels_note)
    lines = _report(est, gpu_pick)
    refused = [c for c in est.channels if not c.reliable]
    good = [c for c in est.channels if c.reliable]
    failed = bool(refused)
    record = alignment_record(est, good) if good else None
    written = write_error = None
    if good and not args.apply:
        why = None if args.force else _replace_blocker(sidecar_path(store))
        if why:
            lines.append(f"  dry run: --apply would refuse without --force: {why}")
        else:
            lines.append(
                f"  would write {sidecar_path(store)} (dry run; --apply to write)"
            )
    elif good:
        try:
            written = str(write_alignment(store, record, force=args.force))
            lines.append(f"  wrote {written}")
        except AlignmentError as e:
            write_error = str(e)
            lines.append(f"  not written: {e}")
            failed = True
    entry = _store_json(
        store,
        est,
        elapsed_s=elapsed,
        gpu_pick=gpu_pick,
        record=record,
        written=written,
        write_error=write_error,
    )
    return entry, lines, failed


def main(argv=None) -> int:
    """Exit 0 when every store was estimated, every channel was reliable and (with
    --apply) written; 1 when a result was refused, a store could not be read or a
    sidecar was not replaced; 2 for bad arguments. With `--json` stdout is one JSON
    object (everything else goes to stderr)."""
    args = _build_parser().parse_args(argv)
    try:
        axes = _axes_tuple(args.axes)
        backend = _backend_name(args.backend)
    except ValueError as e:
        print(f"opym-register: {e}", file=sys.stderr)
        return 2
    args.backend = backend
    gpu_pick = None
    args.no_kernels_note = None
    if backend != "numpy" and args.device is None:
        if "CUDA_VISIBLE_DEVICES" not in os.environ:
            # nvidia-smi's index is CUDA's only in PCI order; set before torch is
            # imported, and only when we pick (a caller's own index keeps its meaning)
            os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
        info: dict = {}
        gpu_pick = _pick_gpu(info)  # before torch is imported
        sm = _torch_lacks_kernels(info.get("compute_cap")) if gpu_pick else None
        if sm and backend == "auto":
            # a context for nothing: the probe would fail on this GPU
            args.backend = "numpy"
            args.no_kernels_note = (
                f"torch build has no kernels for this GPU ({sm}); used numpy"
            )
    failed = False
    entries = []
    # --json: nothing but the object may reach stdout, whatever the estimate prints
    with (
        contextlib.redirect_stdout(sys.stderr)
        if args.json
        else contextlib.nullcontext()
    ):
        for store in args.stores:
            entry, lines, bad = _run_store(store, args, axes, gpu_pick)
            failed |= bad
            entries.append(entry)
            print("\n".join(lines))
    if args.json:
        doc = {"schema": 1, "tool_version": _tool_version(), "stores": entries}
        print(json.dumps(_jsonable(doc), allow_nan=False))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
