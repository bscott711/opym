# Ruff style: Compliant
"""Automatic channel (camera-to-camera) registration of a processed store.

    opym-register STORE [STORE ...]            show the estimate (default)
    opym-register --apply STORE [STORE ...]    write the reliable results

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

The module imports with numpy only (the light base); scipy, skimage and zarr are
imported inside the functions that use them.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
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
    ref: np.ndarray, mov: np.ndarray, axes: tuple[str, ...]
) -> np.ndarray:
    """`_correlate`, then one residual pass: `mov` is moved by the first estimate
    rounded to whole voxels (exact, no interpolation), the residual is correlated, and
    the total is the whole part plus the residual. One correlation alone pulls a shift
    toward zero; the residual is small, so its error is too."""
    whole = np.round(_correlate(ref, mov, axes))
    return whole + _correlate(ref, _shift_whole(mov, whole), axes)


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


def _finish(
    ref, mov, shift, voxel_um, axes, max_shift_um, disagreement: float = 0.0
) -> ShiftEstimate:
    """The estimate for preprocessed `ref`, `mov` and a (z, y, x) voxel `shift`:
    NCC before and after, the gates."""
    shift = [float(v) for v in shift]
    before, after = _volume_ncc(ref, mov, shift)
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
) -> ShiftEstimate:
    """The (z, y, x) shift of `mov` that lands it on `ref` (both 3-D, same shape).

    Adding `shift_vox` to the positions of `mov` (`scipy.ndimage.shift(mov,
    shift_vox)`) moves it onto `ref`. `voxel_um` is the (z, y, x) voxel size; only
    `axes` are searched. One level, 3-D phase correlation to 1/`UPSAMPLE` voxel, plus
    one residual pass after a whole-voxel pre-shift; `level_disagreement_vox` is 0
    (`estimate_store` adds the coarse/fine check).
    """
    ref, mov = np.asarray(ref), np.asarray(mov)
    if ref.shape != mov.shape:
        raise ValueError(f"shapes differ: {ref.shape} and {mov.shape}")
    axes = _axes_tuple(axes)
    voxel_um = tuple(float(v) for v in voxel_um)
    ref_p, mov_p = _preprocess(ref), _preprocess(mov)
    if _featureless(ref_p) or _featureless(mov_p):
        return _featureless_estimate(axes)
    shift = _correlate_refined(ref_p, mov_p, axes)
    return _finish(ref_p, mov_p, shift, voxel_um, axes, max_shift_um)


def _estimate_levels(
    store, t, ref_c, mov_c, coarse, fine, axes, max_shift_um
) -> ShiftEstimate:
    """One timepoint: correlate on the coarse level, pre-shift the fine moving volume
    by that rounded to whole fine voxels, correlate the residual; total = whole +
    residual (fine voxels). With one level (`coarse == fine`): one correlation plus one
    residual pass."""
    vox_c, vox_f = store.voxel_um(coarse), store.voxel_um(fine)
    ref = _preprocess(store.volume(coarse, t, ref_c))
    mov = _preprocess(store.volume(coarse, t, mov_c))
    if _featureless(ref) or _featureless(mov):
        return _featureless_estimate(axes)
    if fine == coarse:
        shift_c = _correlate_refined(ref, mov, axes)
        return _finish(ref, mov, shift_c, vox_c, axes, max_shift_um)
    shift_c = _correlate(ref, mov, axes)
    shift_um_c = shift_c * np.array(vox_c)
    ref = _preprocess(store.volume(fine, t, ref_c))
    mov = _preprocess(store.volume(fine, t, mov_c))
    if _featureless(ref) or _featureless(mov):
        return _featureless_estimate(axes)
    whole = np.round(shift_um_c / np.array(vox_f))
    total = whole + _correlate(ref, _shift_whole(mov, whole), axes)
    disagreement = max(
        (
            abs(total[i] * vox_f[i] - shift_um_c[i]) / vox_c[i]
            for i, a in enumerate(AXES)
            if a in axes
        ),
        default=0.0,
    )
    return _finish(ref, mov, total, vox_f, axes, max_shift_um, disagreement)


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
        return np.asarray(self.arrays[level][tuple(idx)])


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


def estimate_store(
    store,
    *,
    reference: int = 0,
    moving=None,
    timepoints: int = DEFAULT_TIMEPOINTS,
    level: int | None = None,
    axes=AXES,
    max_shift_um: float = DEFAULT_MAX_SHIFT_UM,
) -> StoreEstimate:
    """Estimate the shift of each moving channel of a processed store.

    `moving` is a list of channel indices (default: every channel but `reference`).
    `timepoints` evenly spread timepoints (those with every needed channel written)
    are used; the shift is their median. By default the coarse level is the finest
    with at most `COARSE_VOXELS` voxels and the fine level the finest with at most
    `FINE_VOXELS`; `level` forces one level for both. Shifts are in micrometres (the
    same on every level).
    """
    s = _open_store(store)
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
    per: dict[int, list[tuple[int, ShiftEstimate]]] = {c: [] for c in movers}
    for t in ts:
        for c in movers:
            est = _estimate_levels(
                s, t, reference, c, coarse, level, axes, max_shift_um
            )
            per[c].append((t, est))
    for c in movers:
        out.channels.append(
            _aggregate(per[c], c, s.labels[c], voxel_um, level, axes, max_shift_um)
        )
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


def _report(est: StoreEstimate) -> list[str]:
    lines = [
        f"{est.store}",
        f"  reference {est.reference} '{est.reference_label}', "
        f"{_levels_text(est)}, axes {''.join(est.axes)}",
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
    p.add_argument("--apply", action="store_true", help="write the reliable results")
    p.add_argument(
        "--force", action="store_true", help="replace a sidecar made by hand"
    )
    return p


def main(argv=None) -> int:
    """Exit 0 when every store was estimated and (with --apply) written or skipped
    for having one channel; 1 when a result was refused, a store could not be read
    or a sidecar was not replaced."""
    args = _build_parser().parse_args(argv)
    try:
        axes = _axes_tuple(args.axes)
    except ValueError as e:
        print(f"opym-register: {e}", file=sys.stderr)
        return 2
    failed = False
    for store in args.stores:
        try:
            est = estimate_store(
                store,
                reference=args.reference,
                moving=args.moving,
                timepoints=args.timepoints,
                level=args.level,
                axes=axes,
                max_shift_um=args.max_shift_um,
            )
        except Exception as e:  # one bad store must not stop the others
            print(f"{store}\n  error: {e}")
            failed = True
            continue
        print("\n".join(_report(est)))
        refused = [c for c in est.channels if not c.reliable]
        good = [c for c in est.channels if c.reliable]
        failed |= bool(refused)
        if not good:
            continue
        record = alignment_record(est, good)
        if not args.apply:
            why = None if args.force else _replace_blocker(sidecar_path(store))
            if why:
                print(f"  dry run: --apply would refuse without --force: {why}")
            else:
                print(
                    f"  would write {sidecar_path(store)} (dry run; --apply to write)"
                )
            continue
        try:
            print(f"  wrote {write_alignment(store, record, force=args.force)}")
        except AlignmentError as e:
            print(f"  not written: {e}")
            failed = True
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
