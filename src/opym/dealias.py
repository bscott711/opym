# Ruff style: Compliant
"""Recovering a fully sampled OPM volume from a scan-undersampled one (dealiasing).

Light base: numpy only at module top; scipy-free; torch is imported inside the
functions that offer a GPU path.

Two methods, both working in the RAW (sheared) frame of the camera stack
`(k, rows, cols)`; de-skew, rotation and deconvolution stay PetaKit5D and run
afterwards on the fine stack, unchanged.

Geometry. Sample (lab) coordinates are `x = v*xy`, `y = s*u*xy*cos(th) + k*dz`,
`z = u*xy*sin(th)` with `(k, u, v)` the raw indices (`k` the scan plane, `u` the
camera axis the sheet is tilted along, `v` the other camera axis), `dz` the FINE scan
step, `th` the sheet angle and `s = tilt_sign = +-1`. De-skew is a linear map, so a
mask in the de-skewed spectrum is the same mask in raw-frame frequencies. In the raw
frame the sampling lattice is rectangular: keeping every N-th of `L = N*K` fine planes
(the rest zero) copies the spectrum along the scan-frequency axis by exactly `K` FFT
bins (`1/(N*dz)` cycles/um), the copies are pure shifts, no de-skew wedge needs
filling, and the output feeds production decon (which runs in the raw frame) as is.
In lab frequencies the copy offset is `b = (1/(N*dz)) * (1, -s*cot(th))` in
`(ky, kz)`; in the raw frame it is `(1/(N*dz), 0)` in `(fk, fu)`.

Fourier-mask dealiasing (`dealias`): zero-interleave the coarse stack to the fine
step, FFT, keep one copy with a mask (a partition of unity over the copies, so no
frequency is dropped or counted twice), inverse FFT, real part, times N (the copy kept
carries 1/N of the counts). Method: C. McFadden, J. D. Manton, H. Merta, R. Fiolka,
"Increasing the acquisition speed in oblique plane microscopy via aliasing", Biomed.
Opt. Express 16(4):1742 (2025): zero interleave, de-skew, FFT, top-hat band along the
tilted OTF, inverse FFT. Ours, not theirs: masking in the raw frame, the soft edge,
the data-derived centre line (`fit_slab_angle`) and the OTF-argmax mask (`otf_mask`).

Preprint Richardson-Lucy (`rl_decimated`): J. R. Lamb, C. McFadden, R. Fiolka,
J. D. Manton, bioRxiv 2025.04.30.651458: `u <- u * H^T(d / (H u))`, H = blur with the
PSF on the fully sampled grid then drop the unacquired planes, H^T = re-insert empty
planes then blur with the flipped PSF; outputs `u` and `r = h * u` (no plane drop).
Ours (the preprint leaves them open): raw-frame operation, division by `H^T(1)`,
camera-offset subtraction, flat start, zero-padded FFT convolution, the epsilons.

Counts: zero insertion divides the mean by N; `dealias` rescales by N so the output
has the counts of a fully sampled stack (`rescale=False` leaves the 1/N mean). Nothing
is clipped here: the output may be slightly negative (the mask is a sinc in real
space); callers that write uint16 clip and report the clipped fraction.
"""

from __future__ import annotations

import functools
import math
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

__all__ = [
    "OPMGeometry",
    "dealias",
    "decimate",
    "fit_slab_angle",
    "lab_from_raw_freq",
    "otf_abs_from_psf",
    "otf_mask",
    "raw_freq_grid",
    "raw_from_lab_freq",
    "replica_vector_lab",
    "rl_decimated",
    "slab_mask",
    "zero_interleave",
]


# --- geometry -------------------------------------------------------------------


@dataclass(frozen=True, kw_only=True)
class OPMGeometry:
    """The sampling geometry of an OPM raw stack `(k, rows, cols)`.

    `dz_um` is the FINE scan step (the step the stack would have if fully sampled),
    `tilt_axis` the camera axis (1 or 2) the sheet is tilted along (`u`; the other
    camera axis is `v`), `tilt_sign` the sign `s` of the tilt (see the module doc).
    """

    xy_um: float = 0.136
    dz_um: float
    theta_deg: float = 60.0
    tilt_axis: int
    tilt_sign: int

    def __post_init__(self) -> None:
        if self.tilt_axis not in (1, 2):
            raise ValueError(f"tilt_axis must be 1 or 2, got {self.tilt_axis}")
        if self.tilt_sign not in (1, -1):
            raise ValueError(f"tilt_sign must be +1 or -1, got {self.tilt_sign}")
        if not (self.xy_um > 0 and self.dz_um > 0):
            raise ValueError("xy_um and dz_um must be positive")
        if not (0.0 < self.theta_deg <= 90.0):
            raise ValueError(f"theta_deg must be in (0, 90], got {self.theta_deg}")

    @property
    def other_axis(self) -> int:
        """The camera axis `v` that is not the tilt axis."""
        return 3 - self.tilt_axis


def _check_n(shape0: int, n: int) -> int:
    """K = coarse plane count for a fine stack of `shape0` planes decimated by `n`."""
    if int(n) != n or n < 1:
        raise ValueError(f"n must be a positive integer, got {n}")
    if shape0 % n:
        raise ValueError(f"fine plane count {shape0} is not a multiple of n={n}")
    return shape0 // int(n)


def replica_vector_lab(geom: OPMGeometry, n: int) -> tuple[float, float]:
    """Lab `(ky, kz)` offset (cycles/um) between neighbouring spectrum copies when
    the scan is sampled at `n * geom.dz_um`: `(1/dc) * (1, -s*cot(theta))`."""
    dc = n * geom.dz_um
    th = math.radians(geom.theta_deg)
    cot = math.cos(th) / math.sin(th)
    return (1.0 / dc, -geom.tilt_sign * cot / dc)


def raw_freq_grid(
    shape: tuple[int, int, int], geom: OPMGeometry
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Physical raw-frame frequencies `(fk, fu, fv)` (cycles/um) of an FFT of `shape`
    (unshifted order), as open grids broadcastable against the stack: `fk` along
    axis 0 (scan, step `dz_um`), `fu` along the tilt axis, `fv` along the other."""
    fk = np.fft.fftfreq(shape[0], geom.dz_um)
    fu = np.fft.fftfreq(shape[geom.tilt_axis], geom.xy_um)
    fv = np.fft.fftfreq(shape[geom.other_axis], geom.xy_um)
    shp = [1, 1, 1]
    out = []
    for axis, f in ((0, fk), (geom.tilt_axis, fu), (geom.other_axis, fv)):
        s = list(shp)
        s[axis] = -1
        out.append(f.reshape(s))
    return out[0], out[1], out[2]


def lab_from_raw_freq(fk, fu, fv, geom: OPMGeometry):
    """Raw `(fk, fu, fv)` -> lab `(kx, ky, kz)`:
    `ky = fk`, `kz = (fu - s*fk*cos(th))/sin(th)`, `kx = fv`."""
    th = math.radians(geom.theta_deg)
    fk, fu, fv = np.asarray(fk), np.asarray(fu), np.asarray(fv)
    return fv, fk, (fu - geom.tilt_sign * fk * math.cos(th)) / math.sin(th)


def raw_from_lab_freq(kx, ky, kz, geom: OPMGeometry):
    """Lab `(kx, ky, kz)` -> raw `(fk, fu, fv)`:
    `fk = ky`, `fu = s*ky*cos(th) + kz*sin(th)`, `fv = kx`."""
    th = math.radians(geom.theta_deg)
    kx, ky, kz = np.asarray(kx), np.asarray(ky), np.asarray(kz)
    return ky, geom.tilt_sign * ky * math.cos(th) + kz * math.sin(th), kx


# --- decimation ------------------------------------------------------------------


def decimate(fine, n: int, offset: int = 0) -> np.ndarray:
    """Keeps every `n`-th plane of `fine` along axis 0, starting at `offset`
    (digital undersampling of a fully sampled stack)."""
    if int(n) != n or n < 1 or not 0 <= offset < n:
        raise ValueError(f"need integer n >= 1 and 0 <= offset < n, got {n}, {offset}")
    return np.ascontiguousarray(np.asarray(fine)[offset::n])


def zero_interleave(coarse, n: int, offset: int = 0) -> np.ndarray:
    """Coarse stack of K planes -> float32 fine stack of `n*K` planes with the data at
    planes `offset, offset+n, ...` and zeros between (no interpolation)."""
    coarse = np.asarray(coarse, dtype=np.float32)
    if int(n) != n or n < 1 or not 0 <= offset < n:
        raise ValueError(f"need integer n >= 1 and 0 <= offset < n, got {n}, {offset}")
    out = np.zeros((coarse.shape[0] * n, *coarse.shape[1:]), dtype=np.float32)
    out[offset::n] = coarse
    return out


# --- slab mask ---------------------------------------------------------------------


def _window(t: np.ndarray, soft: float) -> np.ndarray:
    """Raised-cosine band window of unit width: 1 for |t| <= (1-soft)/2, 0 for
    |t| >= (1+soft)/2, a cosine between; `w(t) + w(t-1) = 1`."""
    a = np.abs(t)
    x = np.clip((a - (1.0 - soft) / 2.0) / soft, 0.0, 1.0)
    return 0.5 * (1.0 + np.cos(np.pi * x))


def _slab_den(geom: OPMGeometry, alpha_deg: float) -> float:
    """`s*cos(a)*cos(th) + sin(a)*sin(th)`; zero when the centre line is parallel to
    the copy offset (then the band cannot separate the copies)."""
    a = math.radians(alpha_deg)
    th = math.radians(geom.theta_deg)
    den = geom.tilt_sign * math.cos(a) * math.cos(th) + math.sin(a) * math.sin(th)
    if abs(den) < 1e-9:
        raise ValueError(
            f"slab centre line at {alpha_deg} deg is parallel to the copy offset"
        )
    return den


def _slab_columns(
    shape: tuple[int, int, int], geom: OPMGeometry, n: int, alpha_deg: float
) -> tuple[np.ndarray, np.ndarray, int]:
    """The slab is `t = i/K + c*fu` in units of one band (`i` the signed scan bin),
    `c = -dc*cos(a)/den`. Returns `(i, x, K)` with `i` (L,) int and `x = K*c*fu`
    (n_tilt,) float so that `t = (i + x)/K`."""
    L = shape[0]
    K = _check_n(L, n)
    dc = n * geom.dz_um
    a = math.radians(alpha_deg)
    c = -dc * math.cos(a) / _slab_den(geom, alpha_deg)
    i = np.rint(np.fft.fftfreq(L) * L).astype(np.int64)
    fu = np.fft.fftfreq(shape[geom.tilt_axis], geom.xy_um)
    return i, K * c * fu, K


def _broadcast_cols(w2: np.ndarray, geom: OPMGeometry) -> np.ndarray:
    """(L, n_tilt) -> (L, n_tilt, 1) or (L, 1, n_tilt) to broadcast over the stack."""
    return w2[:, :, None] if geom.tilt_axis == 1 else w2[:, None, :]


def _slab_weights(
    shape: tuple[int, int, int],
    geom: OPMGeometry,
    n: int,
    alpha_deg: float,
    soft: float,
) -> tuple[np.ndarray, np.ndarray]:
    """`(weights, copy_index)`, both (L, n_tilt): the slab weight of each (scan bin,
    tilt-frequency) column, and the integer copy index `q` (0 = the kept band) that
    shifts by `+m` mod N when the bin shifts by `m*K` (the OTF mask's tie-break)."""
    i, x, K = _slab_columns(shape, geom, n, alpha_deg)
    L = shape[0]
    j = (i[:, None] + np.floor(K / 2.0 + x)[None, :].astype(np.int64)) % L
    q = j // K
    if soft <= 0.0:
        return (j < K).astype(np.float64), q  # integer arithmetic: exact partition
    t = (i[:, None] + x[None, :]) / K
    tf = np.mod(t + n / 2.0, n) - n / 2.0
    return _window(tf, soft), q


def slab_mask(
    shape: tuple[int, int, int],
    geom: OPMGeometry,
    n: int,
    angle_deg: float,
    bump_deg: float = 0.0,
    soft: float = 0.0,
) -> np.ndarray:
    """Slab (band) mask on the FFT grid of a fine stack `shape` (unshifted order),
    float32, broadcastable to `shape` (size 1 along the non-tilt camera axis: the slab
    does not depend on `fv`).

    The centre line passes through the origin at `alpha = angle_deg + bump_deg` from
    the +ky axis in the lab `(ky, kz)` plane (alpha 0 = the kz = 0 line; alpha 90 =
    the fk = 0 line, an ordinary low-pass along the scan). One band is one copy period
    wide measured along the copy offset: for a lab frequency k,
    `t = cross(l, k)/cross(l, b)`, `l = (cos a, sin a)`, kept for `t` in [-1/2, 1/2).
    `soft` (0..1) is the fraction of a band over which the edge is a raised cosine.
    Summed over the N copies (shifts of `K = shape[0]//n` bins along axis 0) the mask
    is 1 everywhere."""
    if not 0.0 <= soft <= 1.0:
        raise ValueError(f"soft must be in [0, 1], got {soft}")
    w, _ = _slab_weights(shape, geom, n, angle_deg + bump_deg, soft)
    return _broadcast_cols(w, geom).astype(np.float32)


# --- OTF mask ----------------------------------------------------------------------


def otf_abs_from_psf(psf, shape: tuple[int, int, int]) -> np.ndarray:
    """`|OTF|` (float32, DC = 1, unshifted FFT order) of a PSF in the raw frame at the
    fine step, on the FFT grid of `shape`. The PSF centre (`size // 2` per axis) goes
    to the origin; a PSF larger than `shape` is centre-cropped, a smaller one padded."""
    psf = np.asarray(psf, dtype=np.float32)
    if psf.ndim != 3:
        raise ValueError("psf must be 3-D")
    buf = np.zeros(shape, dtype=np.float32)  # float32 / complex64: half the memory
    src, dst = [], []
    for ax in range(3):
        p, s = psf.shape[ax], shape[ax]
        c = p // 2
        lo, hi = max(-c, -(s // 2)), min(p - c, s - s // 2)  # offsets from centre
        src.append(slice(c + lo, c + hi))
        dst.append(np.arange(lo, hi) % s)
    buf[np.ix_(*dst)] = psf[tuple(src)]
    tot = float(buf.sum(dtype=np.float64))
    if tot <= 0:
        raise ValueError("psf sums to <= 0")
    buf /= np.float32(tot)
    return np.abs(np.fft.fftn(buf)).astype(np.float32, copy=False)


def _check_floor(floor: float) -> None:
    """`floor` must be > 0: at 0 a coset with `|OTF|` zero on every copy would get
    weight 0 on all of them in `otf_mask` (the partition of unity breaks)."""
    if not floor > 0:
        raise ValueError(f"floor must be > 0, got {floor}")


def fit_slab_angle(otf_abs, geom: OPMGeometry, n: int, floor: float = 1e-2) -> float:
    """The slab angle `alpha` (degrees, in (-90, 90]) whose centre line best follows
    the chord midpoints of the OTF support along the copy offset.

    `otf_abs` is `|OTF|` on the fine FFT grid (axis order of the data, unshifted;
    `otf_abs_from_psf`). Support = `|OTF| >= floor * |OTF(0)|` (relative to DC, the
    same rule as `otf_mask`; DC is the maximum for a non-negative PSF; `floor > 0`).
    For each `(fu, fv)` column the support's extent along `fk` is a chord; the
    least-squares line `fk = sigma*fu` through the origin (weights = chord lengths)
    over the columns whose chord fits in one band (`n` sets the band: `K` bins; all
    columns if none does) gives `sigma`, and
    `alpha = atan2(1 - sigma*s*cos(th), sigma*sin(th))`. Add `bump_deg` yourself if a
    hand correction is wanted.

    The default `floor` is 1e-2, not lower: a measured `|OTF|` has a noise floor near
    1e-3 of DC, and a support taken at that level is noise, so the chord midpoints and
    the fitted angle are garbage (-78..+79 deg on the measured PSF; 1e-2 to 5e-2 give
    -8.0..-8.7 deg for every N). Only go below 1e-2 for a noise-free (synthetic) OTF."""
    A = np.asarray(otf_abs)
    if A.ndim != 3:
        raise ValueError("otf_abs must be 3-D")
    return _fit_slab_angle(A, geom, _check_n(A.shape[0], n), floor)


def _fit_slab_angle(A: np.ndarray, geom: OPMGeometry, K: int, floor: float) -> float:
    """`fit_slab_angle` with the copy spacing given directly as `K` FFT bins (`A`
    sampled at `geom.dz_um` along axis 0; `K` need not divide `A.shape[0]`)."""
    L = A.shape[0]
    _check_floor(floor)
    sup = np.fft.fftshift(A >= floor * float(A.flat[0]), axes=0)  # fk bins increasing
    other = geom.other_axis
    sup = np.moveaxis(sup, (0, geom.tilt_axis, other), (0, 1, 2))
    has = sup.any(axis=0)
    first = np.argmax(sup, axis=0)
    last = L - 1 - np.argmax(sup[::-1], axis=0)
    length = (last - first + 1).astype(np.float64)
    mid_bin = (first + last) / 2.0 - (L // 2)  # signed bin of the chord midpoint
    mid_fk = mid_bin / (L * geom.dz_um)
    fu = np.fft.fftfreq(sup.shape[1], geom.xy_um)[:, None] * np.ones_like(length)
    use = has & (length <= K)
    if not use.any():
        use = has
    w = np.where(use, length, 0.0)
    den = float((w * fu * fu).sum())
    if den <= 0:
        raise ValueError("OTF support has no extent along the tilt axis")
    sigma = float((w * mid_fk * fu).sum()) / den
    th = math.radians(geom.theta_deg)
    alpha = math.degrees(
        math.atan2(1.0 - sigma * geom.tilt_sign * math.cos(th), sigma * math.sin(th))
    )
    if alpha > 90.0:
        alpha -= 180.0
    elif alpha <= -90.0:
        alpha += 180.0
    return alpha


def otf_mask(
    otf_abs,
    geom: OPMGeometry,
    n: int,
    *,
    power: float | None = None,
    floor: float = 1e-2,
    angle_deg: float | None = None,
    bump_deg: float = 0.0,
    soft: float = 0.0,
) -> np.ndarray:
    """OTF-argmax mask, float32, the full shape of `otf_abs` (`|OTF|` on the fine
    FFT grid, DC first, `otf_abs_from_psf`).

    The copies are `|OTF_m|(f) = |OTF|(f + m*b)` (rolled by `m*K` bins along axis 0).
    Hard (`power=None`): keep `f` where copy 0 is the strongest (exact ties go to the
    copy with the smallest slab band index, so the choice is the same for every member
    of a coset). Soft: `w0 = |OTF_0|^p / sum_m |OTF_m|^p`. Where `max_m |OTF_m|` is
    below `floor * |OTF(0)|` (noise only) the slab rule decides, with centre line
    `angle_deg` (fitted by `fit_slab_angle` when None), `bump_deg` and edge `soft`,
    so the partition of unity holds there too. Summed over the N copies the mask is 1
    everywhere. `floor` (> 0) defaults to 1e-2 (a measured `|OTF|` has a noise floor
    near 1e-3 of DC; see `fit_slab_angle`)."""
    A = np.ascontiguousarray(otf_abs, dtype=np.float32)
    shape = A.shape
    K = _check_n(shape[0], n)
    _check_floor(floor)
    if power is not None and power <= 0:
        raise ValueError(f"power must be positive, got {power}")
    if angle_deg is None:
        angle_deg = fit_slab_angle(A, geom, n, floor)
    sw, q = _slab_weights(shape, geom, n, angle_deg + bump_deg, soft)
    sw_b = _broadcast_cols(sw, geom).astype(np.float32)
    q_b = _broadcast_cols(q, geom)
    dc = float(A.flat[0])
    best = A.copy()  # m = 0
    if power is None:
        win = np.zeros(shape, dtype=np.int16)  # winning copy, ties -> smallest q
        kt = np.int8 if n <= 127 else np.int16  # q < n
        key = np.broadcast_to(q_b, shape).astype(kt)
        for m in range(1, n):
            Am = np.roll(A, -m * K, axis=0)
            qm = np.broadcast_to((q_b + m) % n, shape)
            better = (Am > best) | ((Am == best) & (qm < key))
            win[better] = m
            key[better] = qm[better]
            best = np.where(better, Am, best)
        w0 = (win == 0).astype(np.float32)
    else:
        p = np.float32(power)
        total = A**p
        for m in range(1, n):
            Am = np.roll(A, -m * K, axis=0)
            total += Am**p
            best = np.maximum(best, Am)
        w0 = (A**p) / np.maximum(total, np.float32(1e-30))
    signal = best >= floor * dc
    return np.where(signal, w0, sw_b).astype(np.float32)


# --- backends ----------------------------------------------------------------------


@functools.lru_cache(maxsize=1)
def _cuda_usable() -> bool:
    """True if torch sees CUDA AND can run an FFT on it (an installed torch build can
    report a device it has no kernels for, e.g. a Blackwell GPU with a cu126 wheel)."""
    import torch

    if not torch.cuda.is_available():
        return False
    try:
        torch.fft.fftn(torch.ones(4, 4, 4, device="cuda")).abs().sum().item()
    except Exception:  # noqa: BLE001
        return False
    return True


def _resolve_backend(backend: str):
    """`("numpy", None, None)` or `("torch", torch_module, device)`. `"torch"` uses
    CUDA if usable else torch CPU; `"auto"` is torch on CUDA if usable else numpy."""
    if backend not in ("numpy", "torch", "auto"):
        raise ValueError(f"backend must be 'numpy', 'torch' or 'auto', got {backend!r}")
    if backend == "numpy":
        return ("numpy", None, None)
    try:
        import torch
    except ImportError:
        if backend == "torch":
            raise
        return ("numpy", None, None)
    cuda = _cuda_usable()
    if backend == "auto" and not cuda:
        return ("numpy", None, None)
    return ("torch", torch, torch.device("cuda" if cuda else "cpu"))


def _fft_mask(stack: np.ndarray, mask: np.ndarray, be) -> np.ndarray:
    """`real(ifftn(fftn(stack) * mask))` as float32 on the chosen backend."""
    if be[0] == "numpy":
        spec = np.fft.fftn(stack)
        spec *= mask
        return np.fft.ifftn(spec).real.astype(np.float32)
    _, torch, dev = be
    with torch.no_grad():
        t = torch.from_numpy(np.ascontiguousarray(stack)).to(dev)
        spec = torch.fft.fftn(t)
        spec *= torch.from_numpy(np.ascontiguousarray(mask, dtype=np.float32)).to(dev)
        return torch.fft.ifftn(spec).real.to(torch.float32).cpu().numpy()


# --- dealias -----------------------------------------------------------------------


def dealias(
    coarse,
    n: int,
    geom: OPMGeometry,
    mask="slab",
    *,
    angle_deg: float | None = None,
    bump_deg: float = 0.0,
    soft: float = 0.0,
    psf=None,
    otf_power: float | None = None,
    floor: float = 1e-2,
    offset: int = 0,
    rescale: bool = True,
    backend: str = "numpy",
) -> np.ndarray:
    """Fourier-mask dealiasing of a scan-undersampled raw stack.

    `coarse` is `(K, rows, cols)` acquired at `n * geom.dz_um`; the result is float32
    `(n*K, rows, cols)` on the fine step (plane `i` is the plane at `i*dz_um`; the
    acquired planes are `offset, offset+n, ...`).

    `mask`: `"slab"` (`slab_mask`; `angle_deg`, or fitted from `psf` when None),
    `"otf"` (`otf_mask` from `psf`, with `otf_power`, `floor`, and the slab fallback
    `angle_deg`/`bump_deg`/`soft`), or an array broadcastable to the fine shape.
    `rescale` multiplies by `n` so the counts match a fully sampled stack (mean of the
    output = mean of `coarse`); False leaves the zero-interleave mean, 1/n of that. No
    clipping. `floor` (> 0; default 1e-2, 10x the noise floor near 1e-3 of DC that a
    measured `|OTF|` has) is the support level for the fitted angle and the OTF mask.
    `backend` defaults to `"numpy"`; `"torch"` and `"auto"` are opt-in (the GPUs are
    shared, so a library call opens no CUDA context unasked); see `_resolve_backend`
    (numpy and torch agree to float32 tolerance).

    No plane padding: reflecting along `k` in the raw frame mirrors the shear, so the
    padded planes' spectrum lies on the mirrored line `fk = -sigma*fu` and leaks
    through the mask (interior error 2.7-2.8x worse than no pad on a non-periodic
    object)."""
    coarse = np.asarray(coarse, dtype=np.float32)
    if coarse.ndim != 3:
        raise ValueError("coarse must be 3-D (k, rows, cols)")
    be = _resolve_backend(backend)
    fine = zero_interleave(coarse, n, offset)
    shape = fine.shape
    if isinstance(mask, str):
        if mask == "slab":
            alpha = angle_deg
            if alpha is None:
                if psf is None:
                    raise ValueError("slab mask needs angle_deg or psf")
                alpha = fit_slab_angle(otf_abs_from_psf(psf, shape), geom, n, floor)
            m = slab_mask(shape, geom, n, alpha, bump_deg, soft)
        elif mask == "otf":
            if psf is None:
                raise ValueError("otf mask needs psf")
            m = otf_mask(
                otf_abs_from_psf(psf, shape),
                geom,
                n,
                power=otf_power,
                floor=floor,
                angle_deg=angle_deg,
                bump_deg=bump_deg,
                soft=soft,
            )
        else:
            raise ValueError(f"mask must be 'slab', 'otf' or an array, got {mask!r}")
    else:
        m = np.asarray(mask, dtype=np.float32)
    out = _fft_mask(fine, m, be)
    if rescale:
        out *= np.float32(n)
    return np.ascontiguousarray(out)


# --- preprint Richardson-Lucy -------------------------------------------------------


def _fast_len(m: int) -> int:
    """Smallest 2/3/5-smooth integer >= m (a fast FFT size)."""
    while True:
        r = m
        for f in (2, 3, 5):
            while r % f == 0:
                r //= f
        if r == 1:
            return m
        m += 1


def rl_decimated(
    coarse,
    psf,
    n: int,
    iterations: int,
    *,
    background: float = 100.0,
    normalize: bool = True,
    init=None,
    pad=None,
    psf_dz_um: float | None = None,
    fine_dz_um: float | None = None,
    backend: str = "numpy",
    return_reblurred: bool = True,
    callback: Callable[[int, np.ndarray], None] | None = None,
    offset: int = 0,
):
    """Richardson-Lucy on a scan-undersampled raw stack (Lamb et al. 2025 bioRxiv; the
    open parts are ours, see the module doc).

    `coarse` `(K, rows, cols)` acquired at `n` times the fine step; `psf` a 3-D PSF in
    the SAME raw frame and axis order at the FINE step (centre voxel `size // 2`),
    normalised here to sum 1. If `psf_dz_um` is given, `fine_dz_um` must be given and
    equal (the preprint: PSF and result must share one sampling) or ValueError.

    `background` (camera offset) is subtracted and the result clamped at 0 before RL;
    `u` and `r` carry no offset. Start: flat at the mean of the offset-subtracted data,
    or `init` (fine shape, floored at `1e-6 * max(init)`, so no voxel starts at or
    below 0). Each step: `H u` = FFT blur then keep the acquired planes `offset::n`;
    `ratio = d / max(H u, eps)` on those planes (zero elsewhere);
    `u *= H^T(ratio) / H^T(1)` (`normalize=True`, the default and required for correct
    values near the faces; False omits the `H^T(1)`, which scales the estimate by about
    1/n in the interior, but `H^T(1)` is not constant near the volume faces: for the
    measured PSF on a zero-padded finite volume `n*H^T(1)` falls to 0.42-0.65 at the
    faces, with a +-1.7% interior ripple). Convolutions are FFT
    with `pad` (>= 0) zeros appended per axis (default the PSF half-size, so no wrap
    from the far edge).
    `backend` defaults to `"numpy"` (`"torch"`/`"auto"` opt-in, as in `dealias`).
    `callback(i, u)` after iteration `i` (1-based) with a float32 copy of `u` on the
    fine grid.

    Returns `(u, r)`, float32 on the `n*K` fine planes: the deconvolved estimate and
    `r = h * u` (no plane drop; `None` if `return_reblurred` is False)."""
    coarse = np.asarray(coarse, dtype=np.float32)
    psf = np.asarray(psf, dtype=np.float32)
    if coarse.ndim != 3 or psf.ndim != 3:
        raise ValueError("coarse and psf must be 3-D")
    if psf_dz_um is not None:
        if fine_dz_um is None:
            raise ValueError("psf_dz_um given: fine_dz_um is needed to check it")
        if not math.isclose(psf_dz_um, fine_dz_um, rel_tol=1e-6, abs_tol=1e-9):
            raise ValueError(
                f"PSF step {psf_dz_um} um differs from the fine step {fine_dz_um} um"
            )
    if int(iterations) != iterations or iterations < 1:
        raise ValueError("iterations must be a positive integer")
    if int(n) != n or n < 1 or not 0 <= offset < n:
        raise ValueError(f"need integer n >= 1 and 0 <= offset < n, got {n}, {offset}")
    K = coarse.shape[0]
    S = (K * n, coarse.shape[1], coarse.shape[2])
    # PSF: centre-crop to fit, then half-size zero padding on every axis
    cs = []
    for ax in range(3):
        c = psf.shape[ax] // 2
        lo = max(-c, -(S[ax] // 2))
        hi = min(psf.shape[ax] - c, S[ax] - S[ax] // 2)
        cs.append((c + lo, c + hi, lo))
    psf = psf[tuple(slice(a, b) for a, b, _ in cs)]
    psf_c = tuple(-lo for _, _, lo in cs)  # index of the centre voxel in the crop
    if pad is None:
        pad = tuple(s // 2 for s in psf.shape)
    elif np.isscalar(pad):
        pad = (int(pad),) * 3
    if len(pad) != 3 or any(int(p) < 0 for p in pad):
        raise ValueError(f"pad must be >= 0 (a scalar or one per axis), got {pad}")
    F = tuple(_fast_len(S[ax] + int(pad[ax])) for ax in range(3))
    if any(F[ax] < psf.shape[ax] for ax in range(3)):
        raise ValueError("FFT size smaller than the cropped PSF; increase pad")
    h = np.zeros(F, dtype=np.float32)
    idx = np.ix_(*[(np.arange(psf.shape[ax]) - psf_c[ax]) % F[ax] for ax in range(3)])
    h[idx] = psf
    tot = float(h.sum())
    if tot <= 0:
        raise ValueError("psf sums to <= 0")
    h /= np.float32(tot)

    d_c = np.maximum(coarse - np.float32(background), 0.0).astype(np.float32)
    if init is None:
        u0 = np.full(S, float(d_c.mean()), dtype=np.float32)
    else:
        u0 = np.asarray(init, dtype=np.float32)
        if u0.shape != S:
            raise ValueError(f"init shape {u0.shape} != fine shape {S}")
        u0 = np.maximum(u0, 0.0)
        u0 = np.maximum(u0, np.float32(1e-6 * max(float(u0.max()), 1e-30)))
    sampled = np.zeros(S, dtype=np.float32)
    sampled[offset::n] = 1.0
    d_full = np.zeros(S, dtype=np.float32)
    d_full[offset::n] = d_c

    be = _resolve_backend(backend)
    if be[0] == "numpy":

        def to_dev(a):
            return a

        def to_np(a):
            return a

        otf = np.fft.rfftn(h)

        def blur(x, flip=False):
            spec = np.fft.rfftn(x, s=F, axes=(0, 1, 2))
            spec *= np.conj(otf) if flip else otf
            return np.fft.irfftn(spec, s=F, axes=(0, 1, 2))[: S[0], : S[1], : S[2]]

        def maximum(a, v):
            return np.maximum(a, np.float32(v))

        def vmax(a):
            return float(a.max())

    else:
        _, torch, dev = be

        def to_dev(a):
            return torch.from_numpy(np.ascontiguousarray(a)).to(dev)

        def to_np(a):
            return a.cpu().numpy()

        otf = torch.fft.rfftn(to_dev(h))

        def blur(x, flip=False):
            spec = torch.fft.rfftn(x, s=F)
            spec = spec * (torch.conj(otf) if flip else otf)
            return torch.fft.irfftn(spec, s=F)[: S[0], : S[1], : S[2]]

        def maximum(a, v):
            return torch.clamp(a, min=float(v))

        def vmax(a):
            return float(a.max())

    with _no_grad(be):
        u = to_dev(u0)
        samp = to_dev(sampled)
        d = to_dev(d_full)
        if normalize:
            norm = blur(samp, flip=True)
            norm = maximum(norm, 1e-6 * max(vmax(norm), 1e-30))
        for i in range(1, int(iterations) + 1):
            hu = blur(u)
            hu = maximum(hu, 1e-6 * max(vmax(hu), 1e-30))
            ratio = samp * d / hu
            corr = maximum(blur(ratio, flip=True), 0.0)  # FFT ripple can dip below 0
            u = u * (corr / norm if normalize else corr)
            if callback is not None:
                callback(i, np.array(to_np(u), dtype=np.float32, copy=True))
        u_out = np.array(to_np(u), dtype=np.float32, copy=True)
        r_out = np.array(to_np(blur(u)), dtype=np.float32) if return_reblurred else None
    return u_out, r_out


class _no_grad:
    """`torch.no_grad()` for the torch backend, a no-op for numpy."""

    def __init__(self, be):
        self._ctx = be[1].no_grad() if be[0] == "torch" else None

    def __enter__(self):
        if self._ctx is not None:
            self._ctx.__enter__()

    def __exit__(self, *exc):
        if self._ctx is not None:
            self._ctx.__exit__(*exc)
