# Ruff style: Compliant
"""Recovery straight onto the isotropic lab grid, exact de-skew/rotation, and a
device-resident route (coarse uint16 in, final lab-grid uint16 out).

Light base: numpy only at module top; torch is imported inside the functions that
use it. No code here is translated from PetaKit5D: the de-skew/rotation is our own
band-limited resampler; only the OUTPUT GRID (shape, origin) is chosen to equal what
PetaKit5D `deskewRotateFrame3D` writes, so stores stay interchangeable.

Frame (the staged rot90 frame): a raw stack is `(k, v, u)` (`tilt_axis=2`), lab
`x = v*xy`, `y = k*dz + s*u*xy*cos(th)`, `z = u*xy*sin(th)`, `s = tilt_sign = -1`
(PetaKit `reverse=true`). Unlike `opym.dealias`, `geom.dz_um` here is the step of the
stack passed in (the ACQUIRED step for `recover_to_pitch` and `prepare_route`).

1. Arbitrary-pitch recovery (`recover_to_pitch`). The DFT of `Kp` coarse planes at
   step `dc` has bin spacing `1/(Kp*dc)`; an output grid of pitch `o` over the same
   extent `Kp*dc = Lout*o` has the same bin spacing, so output bin `j` (signed) holds
   coarse bin `j mod Kp` (the spectrum tiled), times a mask that keeps one copy per
   coset `{j + m*Kp}` (copies outside the output band do not exist on that grid),
   times `Lout/Kp` (counts: the mean over the `Lout` output planes equals the mean
   over the `Kp` coarse planes, i.e. the integral is kept). Padding rule: with
   `dc/o = p/q` in lowest terms, the coarse stack gets `pad_planes` zero planes
   appended, then more up to `Kp`, the smallest multiple of `q` that is
   `>= K + pad_planes` (and long enough for what follows); `Lout = Kp*p/q`. The
   recovery is periodic along k over `Kp`: with `recover_to_pitch`'s default
   `pad_planes=0` and `K` a multiple of `q` no zero plane is added, so content at
   the far k face wraps onto the near face. That default is what equals
   `opym.dealias.dealias(n=N)` for `o = dc/N`; `prepare_route` pads by default
   (see there). For `o > dc` (no copy in the band) it is an ideal low-pass at the
   new Nyquist followed by decimation.
2. Exact raw -> lab resampling (`raw_to_lab`), for a stack whose scan pitch equals
   the output pitch `o`. Three separable, band-limited steps, no interpolation
   kernel other than the ideal one: (a) a 2-D low-pass in raw frequencies to the
   output band, `|ky| = |fk| < 1/(2o)` and `|kz| = |fu - s*fk*cos|/sin < 1/(2o)`
   (the new Nyquist, applied BEFORE anything is decimated; it also keeps the next
   step free of aliasing); (b) the shear: along `k`, per `u` row, a phase ramp
   `exp(2*pi*i*fk*a(u))` evaluated so the inverse FFT lands on the output `y`
   positions; (c) `u -> z`: per `(y, x)` column the samples sit at
   `z = u*xy*sin(th)`, resampled onto the output `z` pitch with the sinc kernel
   (the trigonometric interpolant of the zero-extended sequence; cutoff the new
   Nyquist). Zero padding only (never reflection, which mirrors the shear): `k` is
   padded so every `y` the shear reads, plus `guard` samples each side, fits in one
   period; `u` gets `guard` zero rows each side. Output voxels whose source lies
   outside the raw hull are set to 0, as PetaKit does (`support=True`).
3. Output grid (`lab_grid`): PetaKit's DSR grid for the coarse stack, see there.
4. Route (`prepare_route`): masks, phase ramps, the z matrix, the support and the
   deconvolution's prepared state are built once and kept on the device;
   `plan(coarse)` runs on device tensors only. Recommended: `omw_frame="raw"`
   (deconvolve in the raw frame, the frame the PSF was measured in and production
   deconvolves in, then the exact shear). `"lab"` (deconvolve on the lab grid) stays
   as an option but is not recommended: at the hull edge the deconvolution sees the
   zeros outside the sheared hull (a pile-up at the u face and a stair-stepped edge
   on ground truth), with no gain inside the cell.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from fractions import Fraction

import numpy as np

from opym.dealias import (
    OPMGeometry,
    _cuda_usable,
    _fast_len,
    _fit_slab_angle,
    _resolve_backend,
    _slab_den,
    otf_abs_from_psf,
)
from opym.decon_config import DECON_EDGE_EROSION

__all__ = [
    "LabGrid",
    "RoutePlan",
    "lab_grid",
    "pitch_ratio",
    "prepare_route",
    "psf_to_lab",
    "psf_to_pitch",
    "raw_to_lab",
    "recover_to_pitch",
    "scan_edge_support",
]


# --- pitch arithmetic -----------------------------------------------------------


def pitch_ratio(step_um: float, out_um: float, max_den: int = 1000) -> tuple[int, int]:
    """`(p, q)` coprime with `step_um / out_um = p / q` (to 1e-9 relative), e.g.
    0.5/0.136 -> (125, 34), 0.1/0.136 -> (25, 34)."""
    if not (step_um > 0 and out_um > 0):
        raise ValueError("pitches must be positive")
    r = step_um / out_um
    fr = Fraction(r).limit_denominator(max_den)
    p, q = fr.numerator, fr.denominator
    if abs(p / q - r) > 1e-9 * r:
        raise ValueError(
            f"{step_um}/{out_um} is not a ratio of integers with denominator <= "
            f"{max_den}"
        )
    return p, q


def scan_edge_support(
    K: int,
    n_out: int,
    dc_um: float,
    o_um: float,
    erosion: int = DECON_EDGE_EROSION,
) -> np.ndarray:
    """The scan-axis (k) support, `(n_out, 1, 1)` bool, for a deconvolution on
    `n_out` recovered planes at pitch `o_um` (plane `i` at `i*o`) of `K` coarse
    planes acquired at `dc_um` (D09). Pass it as the decon's `support` (ANDed with
    any other support) in place of the route's `(1, 1, 1)`; the decon erodes it by
    `erosion` planes itself (`decon_mask_edge_erosion`, everything outside the box
    counted as outside).

    Production erodes `e = erosion` ACQUIRED planes, i.e. keeps `[e*dc, hull -
    e*dc]` with `hull = (K-1)*dc`; on the recovered grid `e` planes are only
    `e*o`, and the far face of the decon box (`ceil(K*dc/o)` planes) lies past the
    hull. So: the planes kept after the decon's erosion are the planes nearest the
    two production faces, `round(e*dc/o)` and `round((hull - e*dc)/o)` (each within
    `o/2` of production's face); the support is that range widened by `e` planes
    on each side for the decon's own erosion (at the near face `a = round(e*dc/o) -
    e` planes, D09), clipped at 0 and at the last plane inside the hull. With
    `o = dc` it is the whole box (`a = 0`, the route's `(1, 1, 1)` broadcast); with
    `o > dc` the decon alone erodes more than production and `a` is clipped at 0.
    v and u are untouched (3 px at the camera pixel, as production)."""
    e = int(erosion)
    if e < 0 or not (dc_um > 0 and o_um > 0) or K < 1 or n_out < 1:
        raise ValueError("need K, n_out >= 1, positive pitches and erosion >= 0")
    hull = (K - 1) * float(dc_um)
    o, d = float(o_um), e * float(dc_um)
    last_in = min(n_out - 1, math.floor(hull / o + 1e-9))
    lo = max(0, math.floor(d / o + 0.5 + 1e-9) - e)
    hi = min(last_in, math.floor((hull - d) / o + 0.5 + 1e-9) + e)
    hi = max(hi, lo - 1)  # hull < 2*e*dc: empty, never a negative (wrapping) end
    keep = np.zeros(n_out, dtype=bool)
    keep[lo : hi + 1] = True
    return keep[:, None, None]


def _tiling(K: int, p: int, q: int, min_out: int = 0) -> tuple[int, int]:
    """`(Kp, Lout)`: `Kp` the smallest multiple of `q` with `Kp >= K` and
    `Lout = Kp*p/q >= min_out`."""
    Kp = q * -(-K // q)
    while Kp * p // q < min_out:
        Kp += q
    return Kp, Kp * p // q


def _signed_bins(n: int) -> np.ndarray:
    return np.rint(np.fft.fftfreq(n) * n).astype(np.int64)


def _sinc_matrix(pos: np.ndarray, n: int, b: float, src=None) -> np.ndarray:
    """`M[p, i] = 2b*sinc(2b*(pos[p] - src[i]))` (float64), `src` default
    `arange(n)`: band-limited interpolation of a zero-extended sequence with cutoff
    `b` cycles per input sample (`b = 0.5`: plain trigonometric interpolation)."""
    src = np.arange(n, dtype=np.float64) if src is None else np.asarray(src, float)
    return 2.0 * b * np.sinc(2.0 * b * (np.asarray(pos, float)[:, None] - src[None, :]))


def _staged(geom: OPMGeometry) -> None:
    if geom.tilt_axis != 2 or geom.tilt_sign != -1:
        raise ValueError(
            "the lab resampler is written for the staged frame (tilt_axis=2, "
            "tilt_sign=-1, PetaKit reverse=true)"
        )


# --- PSF along k -------------------------------------------------------------------


def psf_to_pitch(psf, psf_dz_um: float, out_dz_um: float, n_out: int | None = None):
    """PSF resampled along axis 0 (the scan) from `psf_dz_um` to `out_dz_um` with the
    sinc kernel (trigonometric interpolation of the zero-extended PSF; when the new
    step is coarser the cutoff is the new Nyquist, so it is low-passed before it is
    decimated). The centre plane `size // 2` stays the centre: output plane
    `n_out // 2` (default: the most planes of the new step inside the old extent,
    odd). float32, normalised to sum 1."""
    psf = np.asarray(psf, dtype=np.float64)
    if psf.ndim != 3:
        raise ValueError("psf must be 3-D")
    nk = psf.shape[0]
    c = nk // 2
    if n_out is None:
        half = int(math.floor(c * psf_dz_um / out_dz_um + 1e-9))
        n_out = 2 * half + 1
    half = n_out // 2
    pos = c + (np.arange(n_out) - half) * (out_dz_um / psf_dz_um)
    b = min(0.5, 0.5 * psf_dz_um / out_dz_um)
    out = np.tensordot(_sinc_matrix(pos, nk, b), psf, axes=(1, 0))
    tot = out.sum()
    if tot <= 0:
        raise ValueError("psf sums to <= 0")
    return (out / tot).astype(np.float32)


def _psf_at(psf, psf_dz_um, out_dz_um):
    """The PSF at the output pitch: as given if `psf_dz_um` is None or equal."""
    if psf_dz_um is None or math.isclose(psf_dz_um, out_dz_um, rel_tol=1e-9):
        return np.asarray(psf, dtype=np.float32)
    return psf_to_pitch(psf, psf_dz_um, out_dz_um)


# --- masks on an arbitrary-pitch output grid ----------------------------------------


def _cosets(Lout: int, Kp: int):
    """`(ncop, shifts)`: the members of each coset `{j + m*Kp}` that lie in the output
    band, as `(m, valid (Lout,) bool, fft index (Lout,) int64)` for every `m != 0`
    that has one; `ncop = ceil(Lout/Kp)` (the most members a coset can have)."""
    js = _signed_bins(Lout)
    lo, hi = -(Lout // 2), (Lout - 1) // 2
    ncop = -(-Lout // Kp)
    shifts = []
    for m in range(-ncop, ncop + 1):
        if m == 0:
            continue
        jm = js + m * Kp
        valid = (jm >= lo) & (jm <= hi)
        if valid.any():
            shifts.append((m, valid, np.mod(jm, Lout)))
    return ncop, shifts


def _slab_beta(
    Lout: int, Kp: int, n_u: int, geom: OPMGeometry, alpha_deg: float
) -> np.ndarray:
    """Slab band index `beta` (Lout, n_u) of each (scan bin, tilt frequency); it rises
    by `m` when the bin moves by `m*Kp` (the `opym.dealias` slab, `geom.dz_um` the
    coarse step, `Kp` bins per copy)."""
    js = _signed_bins(Lout)
    a = math.radians(alpha_deg)
    c = -geom.dz_um * math.cos(a) / _slab_den(geom, alpha_deg)
    fu = np.fft.fftfreq(n_u, geom.xy_um)
    off = np.floor(Kp / 2.0 + Kp * c * fu).astype(np.int64)
    return np.floor_divide(js[:, None] + off[None, :], Kp)


def _weights(A, beta, shifts, ncop, *, kind, dc, floor, power, xp):
    """Mask weights on the output grid; `xp` is numpy or torch (all arrays of it).

    Keys `(beta + m) mod ncop` order the members of a coset (distinct within one).
    slab: keep the member with the smallest key. otf (hard): keep the member with the
    largest `|OTF|` (ties: smallest key); soft (`power`): `|OTF_0|^p / sum |OTF_m|^p`
    over the members in band; where the best member is below `floor * dc` the slab
    rule decides. With `Lout = N*Kp` this is `opym.dealias.slab_mask`/`otf_mask`."""
    key0 = beta % ncop
    minkey = key0
    for m, valid, _ in shifts:
        km = (beta + m) % ncop
        minkey = xp.where(valid[:, None] & (km < minkey), km, minkey)
    slab = (key0 == minkey)[:, None, :]
    if kind == "slab":
        return slab
    v3 = [valid[:, None, None] for _, valid, _ in shifts]
    if power is None:
        best = A
        key = key0[:, None, :]
        own = None
        for (m, _, idx), valid in zip(shifts, v3):
            Am = xp.where(valid, A[idx], -1.0)
            km = ((beta + m) % ncop)[:, None, :]
            better = (Am > best) | ((Am == best) & (km < key))
            own = ~better if own is None else own & ~better
            best = xp.where(better, Am, best)
            key = xp.where(better, km, key)
        w0 = own if own is not None else (A >= 0)
    else:
        num = A**power
        total = num
        best = A
        for (_, _, idx), valid in zip(shifts, v3):
            Am = xp.where(valid, A[idx], 0.0)
            total = total + Am**power
            best = xp.maximum(best, Am)
        w0 = num / xp.maximum(total, xp.ones_like(total) * 1e-30)
        slab = slab * xp.ones_like(A[:1, :1, :1])  # bool -> float, same backend
    return xp.where(best >= floor * dc, w0, slab)


def _np_weights(shape, Kp, geom, kind, *, otf_abs, angle_deg, floor, power):
    """float32 weights (numpy) on the output grid `shape` (canonical `(k, v, u)`)."""
    Lout, _, n_u = shape
    ncop, shifts = _cosets(Lout, Kp)
    beta = _slab_beta(Lout, Kp, n_u, geom, angle_deg)
    w = _weights(
        otf_abs,
        beta,
        shifts,
        ncop,
        kind=kind,
        dc=None if otf_abs is None else float(otf_abs.flat[0]),
        floor=floor,
        power=power,
        xp=np,
    )
    return np.asarray(w, dtype=np.float32)


# --- arbitrary-pitch recovery -------------------------------------------------------


def _check_mask_args(mask, psf, angle_deg, floor, otf_power):
    if mask not in ("otf", "slab", None):
        raise ValueError(f"mask must be 'otf', 'slab' or None, got {mask!r}")
    if mask == "otf" and psf is None:
        raise ValueError("otf mask needs psf")
    if mask == "slab" and angle_deg is None and psf is None:
        raise ValueError("slab mask needs angle_deg or psf")
    if not floor > 0:
        raise ValueError(f"floor must be > 0, got {floor}")
    if otf_power is not None and otf_power <= 0:
        raise ValueError(f"otf_power must be positive, got {otf_power}")


def recover_to_pitch(
    coarse,
    geom: OPMGeometry,
    out_dz_um: float,
    mask: str | None = "otf",
    *,
    psf=None,
    psf_dz_um: float | None = None,
    angle_deg: float | None = None,
    floor: float = 1e-2,
    otf_power: float | None = None,
    pad_planes: int = 0,
    crop: bool = True,
    backend: str = "numpy",
) -> np.ndarray:
    """Recovers a scan-undersampled raw stack onto ANY scan pitch (module doc, 1).

    `coarse` `(K, rows, cols)` at `geom.dz_um` (the acquired step). Output float32 on
    pitch `out_dz_um`, plane `i` at `i*out_dz_um` from coarse plane 0: `crop=True`
    keeps `ceil(K*dc/o)` planes (for `o = dc/N`: the `N*K` planes of
    `dealias(n=N)`), `crop=False` the whole period `Lout`. `pad_planes` (>= 0) zero
    coarse planes are appended before `Kp` is rounded up (see the module doc).

    `mask`: `"otf"` (|OTF| of `psf` on the output grid; argmax, or soft with
    `otf_power`; slab fallback below `floor`), `"slab"` (`angle_deg`, or fitted from
    `psf`), or None (keep every copy: only meaningful when `out_dz_um >= dc`). `psf`
    is in the raw frame and axis order of `coarse`, at `psf_dz_um` (None: already at
    `out_dz_um`); it is resampled along k with `psf_to_pitch`. The fitted angle uses
    `fit_slab_angle`'s rule with the copy spacing of this grid. No clipping."""
    coarse = np.asarray(coarse, dtype=np.float32)
    if coarse.ndim != 3:
        raise ValueError("coarse must be 3-D (k, rows, cols)")
    _check_mask_args(mask, psf, angle_deg, floor, otf_power)
    if int(pad_planes) != pad_planes or pad_planes < 0:
        raise ValueError(f"pad_planes must be an integer >= 0, got {pad_planes}")
    swap = geom.tilt_axis == 1
    g = replace(geom, tilt_axis=2)
    if swap:
        coarse = coarse.swapaxes(1, 2)
        psf = None if psf is None else np.asarray(psf).swapaxes(1, 2)
    K = coarse.shape[0]
    p, q = pitch_ratio(g.dz_um, out_dz_um)
    Kp, Lout = _tiling(K + int(pad_planes), p, q)
    shape = (Lout, coarse.shape[1], coarse.shape[2])
    w = None
    if mask is not None:
        g_out = replace(g, dz_um=out_dz_um)
        otf = None
        if psf is not None:
            otf = otf_abs_from_psf(_psf_at(psf, psf_dz_um, out_dz_um), shape)
        alpha = angle_deg
        if alpha is None:
            alpha = _fit_slab_angle(otf, g_out, Kp, floor)
        w = _np_weights(
            shape,
            Kp,
            g,
            mask,
            otf_abs=otf,
            angle_deg=alpha,
            floor=floor,
            power=otf_power,
        )
    buf = np.zeros((Kp, *coarse.shape[1:]), dtype=np.float32)
    buf[:K] = coarse
    src = np.mod(_signed_bins(Lout), Kp)
    scale = np.float32(Lout / Kp)
    be = _resolve_backend(backend)
    if be[0] == "numpy":
        spec = np.fft.fftn(buf)[src]
        if w is not None:
            spec *= w
        out = np.fft.ifftn(spec).real.astype(np.float32)
    else:
        _, torch, dev = be
        with torch.no_grad():
            spec = torch.fft.fftn(torch.from_numpy(buf).to(dev))
            spec = spec.index_select(0, torch.from_numpy(src).to(dev))
            if w is not None:
                spec *= torch.from_numpy(w).to(dev)
            out = torch.fft.ifftn(spec).real.to(torch.float32).cpu().numpy()
    out *= scale
    if crop:
        out = out[: (K * p + q - 1) // q]
    if swap:
        out = out.swapaxes(1, 2)
    return np.ascontiguousarray(out)


# --- the lab grid --------------------------------------------------------------------


@dataclass(frozen=True)
class LabGrid:
    """An isotropic lab grid in PetaKit's DSR layout: array `(pages, rows, cols)` =
    `(z, x, -y)`. Lab coordinates (um) are relative to raw sample `(k, u, v) = 0`:
    `z(P) = z0_um + P*pitch_um`, `x(R) = R*xy_um` (rows are the camera `v` axis,
    copied, never resampled), `y(C) = y0_um - C*pitch_um` (columns run toward -y,
    PetaKit's mirrored output)."""

    shape: tuple[int, int, int]
    pitch_um: float
    xy_um: float
    y0_um: float
    z0_um: float

    def y_um(self) -> np.ndarray:
        return self.y0_um - np.arange(self.shape[2]) * self.pitch_um

    def z_um(self) -> np.ndarray:
        return self.z0_um + np.arange(self.shape[0]) * self.pitch_um


def _mround(x: float) -> int:
    """MATLAB `round` (half away from zero)."""
    return int(math.floor(abs(x) + 0.5)) * (1 if x >= 0 else -1)


def lab_grid(
    geom: OPMGeometry, shape: tuple[int, int, int], pitch_um: float | None = None
) -> LabGrid:
    """The output grid for a raw stack `shape = (nz, ny, nx)` = `(k, v, u)` at
    `geom.dz_um`.

    At `pitch_um = xy` (default) it is the grid PetaKit5D `deskewRotateFrame3D` writes
    for that stack with production's arguments (`reverse` true, `objectiveScan`
    false, no `resampleFactor`, `crop` true; `deskewRotateFrame3D.m:53-65,131-177`,
    derived from its transform, not copied): with `dx = cos*dz/xy`,
    `zA = sin*dz/xy`, `C0 = ceil((nz-1)*dx)`, `h = (C0 - nx + 1)/2`,
    shape `(round((nx-1)*sin - 4), ny, round((nx-1)*cos + (nz-1)*dz/xy))` (MATLAB
    round; the `-4` drops two pages each side), and a raw point `(k, u)` lands at
    `C = cos*u - (dz/xy)*k + cC`, `P = sin*u + cP` with
    `cC = cos*h + sin*zA*(nz-1)/2 + (nC-1)/2`, `cP = sin*h - cos*zA*(nz-1)/2 +
    (nP-1)/2`. Because of the `ceil`, PetaKit's box centre sits `xy*eps/2` (eps =
    `C0 - (nz-1)*dx` in [0, 1)) off the hull centre along `(y, z) = (cos, -sin)`;
    the grid keeps that offset. Other pitches: the same centre and extent, sampled at
    `pitch_um` (`round(extent/pitch) + 1` samples per axis)."""
    _staged(geom)
    nz, ny, nx = (int(s) for s in shape)
    xy, dz = geom.xy_um, geom.dz_um
    th = geom.theta_deg * math.pi / 180
    cos, sin = math.cos(th), math.sin(abs(th))
    dx = cos * dz / xy
    zA = sin * dz / xy
    nC = _mround((nx - 1) * cos + (nz - 1) * zA / sin)
    nP = _mround((nx - 1) * sin - 4)
    C0 = math.ceil((nz - 1) * dx)
    h = C0 - (C0 + nx - 1) / 2
    cC = cos * h + sin * zA * (nz - 1) / 2 + (nC - 1) / 2
    cP = sin * h - cos * zA * (nz - 1) / 2 + (nP - 1) / 2
    y0, z0 = cC * xy, -cP * xy
    o = xy if pitch_um is None else float(pitch_um)
    if math.isclose(o, xy, rel_tol=1e-12):
        return LabGrid((nP, ny, nC), xy, xy, y0, z0)
    ymid, zmid = y0 - (nC - 1) / 2 * xy, z0 + (nP - 1) / 2 * xy
    nC2 = _mround((nC - 1) * xy / o) + 1
    nP2 = _mround((nP - 1) * xy / o) + 1
    return LabGrid(
        (nP2, ny, nC2), o, xy, ymid + (nC2 - 1) / 2 * o, zmid - (nP2 - 1) / 2 * o
    )


# --- exact raw -> lab resampler ----------------------------------------------------


@dataclass
class _Shear:
    """Tables of the shear + z step (numpy; moved to a device by the route)."""

    Kb: int
    Ub: int
    nC: int
    ramp: np.ndarray  # (Kb, Ub) complex64, times `scale`
    lowpass: np.ndarray | None  # (Kb, Ub) bool, raw-frequency output band
    mzt: np.ndarray  # (Ub, nP) float32, u -> z
    support: np.ndarray  # (nP, nC) float32, 1 inside the raw hull
    info: dict = field(default_factory=dict)


def _u_rows(U: int, Ub: int) -> np.ndarray:
    """Physical `u` of each padded row: data rows `0..U-1`, then the zero rows; the
    second half of the padding is read as negative `u` (periodic FFT)."""
    n = np.arange(Ub)
    return np.where(n < U + (Ub - U) // 2, n, n - Ub).astype(np.float64)


def _shear_need(grid: LabGrid, geom: OPMGeometry, u: np.ndarray, n_in: int, guard):
    """Samples (at the output pitch) the shear reads, as a period length: every
    `j + a(u)` for the output columns, the data `0..n_in-1`, `guard` each side."""
    o, xy = grid.pitch_um, geom.xy_um
    th = math.radians(geom.theta_deg)
    y_lo = grid.y0_um - (grid.shape[2] - 1) * o
    a = (y_lo - geom.tilt_sign * u * xy * math.cos(th)) / o
    lo = min(math.floor(a.min()), 0) - guard
    hi = max(math.ceil(a.max()) + grid.shape[2] - 1, n_in - 1) + guard
    return a, hi - lo + 1


def _shear_tables(
    grid: LabGrid,
    geom: OPMGeometry,
    U: int,
    n_in: int,
    *,
    hull_k_um: float,
    guard: int,
    lowpass: bool,
    support: bool,
    Kb: int | None = None,
    Ub: int | None = None,
    scale: float = 1.0,
) -> _Shear:
    o, xy = grid.pitch_um, geom.xy_um
    if not math.isclose(geom.dz_um, o, rel_tol=1e-9):
        raise ValueError(
            f"stack pitch {geom.dz_um} != output pitch {o}: resample k first "
            "(recover_to_pitch)"
        )
    if int(guard) != guard or guard < 0:
        raise ValueError(f"guard must be an integer >= 0, got {guard}")
    th = math.radians(geom.theta_deg)
    cos, sin, s = math.cos(th), math.sin(th), geom.tilt_sign
    Ub = _fast_len(U + 2 * guard) if Ub is None else Ub
    u = _u_rows(U, Ub)
    a, need = _shear_need(grid, geom, u, n_in, guard)
    Kb = _fast_len(need) if Kb is None else Kb
    if Kb < need:
        raise ValueError(f"period {Kb} < {need} samples the shear reads")
    fk = _signed_bins(Kb) / Kb  # cycles per sample
    ramp = np.exp(2j * np.pi * fk[:, None] * a[None, :]) * scale
    lp = None
    if lowpass:
        fu = np.fft.fftfreq(Ub, xy)
        kz = (fu[None, :] - s * (fk[:, None] / o) * cos) / sin
        eps = 1e-9
        lp = (
            (np.abs(fk)[:, None] < 0.5 - eps)
            & (np.abs(fu)[None, :] < 0.5 / xy - eps)
            & (np.abs(kz) < 0.5 / o - eps)
        )
    upos = grid.z_um() / (xy * sin)  # output z in u samples
    b = min(0.5, xy * sin / (2.0 * o))
    mzt = _sinc_matrix(upos, Ub, b, src=u).T
    if support:
        yC = grid.y_um()
        k_um = yC[None, :] - s * upos[:, None] * xy * cos
        tol = 1e-6
        sup = (
            (k_um >= -tol * o)
            & (k_um <= hull_k_um + tol * o)
            & (upos[:, None] >= -tol)
            & (upos[:, None] <= U - 1 + tol)
        )
    else:
        sup = np.ones((grid.shape[0], grid.shape[2]), dtype=bool)
    return _Shear(
        Kb=Kb,
        Ub=Ub,
        nC=grid.shape[2],
        ramp=ramp.astype(np.complex64),
        lowpass=lp,
        mzt=mzt.astype(np.float32),
        support=sup.astype(np.float32),
        info={"Kb": Kb, "Ub": Ub, "need": need, "b_z": b},
    )


def _np_shear_apply(Fk: np.ndarray, T: _Shear) -> np.ndarray:
    """k-spectrum with real-space u `(Kb, V, Ub)` -> lab `(nP, V, nC)` (numpy)."""
    Fk = Fk * T.ramp[:, None, :]
    g = np.fft.ifft(Fk, axis=0)[: T.nC].real
    out = g @ T.mzt.astype(np.float64)  # (nC, V, nP)
    out = out.transpose(2, 1, 0)[:, :, ::-1]
    return out * T.support[:, None, :]


def raw_to_lab(
    stack,
    geom: OPMGeometry,
    grid: LabGrid | None = None,
    *,
    hull_k_um: float | None = None,
    lowpass: bool = True,
    support: bool = True,
    guard: int = 8,
    backend: str = "numpy",
) -> np.ndarray:
    """Exact (band-limited) de-skew + rotation of a raw stack `(k, v, u)` onto a lab
    grid (module doc, 2). `geom.dz_um` (the stack's scan pitch) must equal
    `grid.pitch_um`; resample k first with `recover_to_pitch` otherwise. `grid`
    defaults to `lab_grid(geom, stack.shape)` (PetaKit's grid for this stack).
    `hull_k_um` is the scan extent of the acquired data for the support (default
    `(n-1)*dz`). float32 `grid.shape`, no clipping, no offset handling."""
    _staged(geom)
    f = np.asarray(stack, dtype=np.float32)
    if f.ndim != 3:
        raise ValueError("stack must be 3-D (k, v, u)")
    n, V, U = f.shape
    grid = lab_grid(geom, f.shape) if grid is None else grid
    if grid.shape[1] != V:
        raise ValueError(f"grid rows {grid.shape[1]} != stack rows {V}")
    hull = (n - 1) * geom.dz_um if hull_k_um is None else float(hull_k_um)
    T = _shear_tables(
        grid,
        geom,
        U,
        n,
        hull_k_um=hull,
        guard=guard,
        lowpass=lowpass,
        support=support,
    )
    be = _resolve_backend(backend)
    if be[0] == "numpy":
        buf = np.zeros((T.Kb, V, T.Ub), dtype=np.float32)
        buf[:n, :, :U] = f
        if T.lowpass is not None:
            F = np.fft.fft2(buf, axes=(0, 2)) * T.lowpass[:, None, :]
            F = np.fft.ifft(F, axis=2)
        else:
            F = np.fft.fft(buf, axis=0)
        return np.ascontiguousarray(_np_shear_apply(F, T), dtype=np.float32)
    _, torch, dev = be
    D = _DevShear(T, torch, dev)
    with torch.no_grad():
        x = torch.from_numpy(np.ascontiguousarray(f)).to(dev)
        return D.from_real(x, n, U).cpu().numpy()


class _DevShear:
    """`_Shear` tables on a torch device and the device-only apply."""

    def __init__(self, T: _Shear, torch, dev):
        self.T, self.torch, self.dev = T, torch, dev
        self.ramp = torch.from_numpy(T.ramp).to(dev)[:, None, :]
        self.lp = None
        if T.lowpass is not None:
            self.lp = torch.from_numpy(T.lowpass).to(dev)[:, None, :]
        self.mzt = torch.from_numpy(T.mzt).to(dev)
        self.support = torch.from_numpy(T.support).to(dev)[:, None, :]

    def from_kspec(self, Fk):
        """`(Kb, V, Ub)` k-spectrum with real-space u -> `(nP, V, nC)` float32."""
        torch = self.torch
        Fk.mul_(self.ramp)
        g = torch.fft.ifft(Fk, dim=0)[: self.T.nC].real
        out = torch.matmul(g, self.mzt)  # (nC, V, nP)
        out = out.permute(2, 1, 0).flip(2)
        return out * self.support

    def from_real(self, x, n: int, U: int):
        """Real `(n, V, U)` at the output pitch -> lab `(nP, V, nC)` float32."""
        torch, T = self.torch, self.T
        buf = torch.zeros(
            (T.Kb, x.shape[1], T.Ub), dtype=torch.float32, device=x.device
        )
        buf[:n, :, :U] = x
        if self.lp is not None:
            F = torch.fft.fft2(buf, dim=(0, 2))
            del buf
            F.mul_(self.lp)
            F = torch.fft.ifft(F, dim=2)
        else:
            F = torch.fft.fft(buf, dim=0)
        return self.from_kspec(F)


def psf_to_lab(
    psf,
    psf_dz_um: float | None,
    geom: OPMGeometry,
    pitch_um: float | None = None,
    *,
    guard: int = 8,
) -> tuple[np.ndarray, LabGrid]:
    """The raw-frame PSF taken through the same raw -> lab transform (for a
    deconvolution in the lab frame). The PSF (raw frame `(k, v, u)` at `psf_dz_um`,
    centre voxel `size // 2`) is resampled along k to the output pitch
    (`psf_to_pitch`) and resampled with `raw_to_lab` onto an odd-sized grid whose
    centre voxel `size // 2` is the lab position of the PSF centre, in the product's
    layout `(z, x, -y)`. Returns `(psf_lab float32 sum 1, grid)`; the grid's lab
    coordinates have their origin at the PSF centre (`y = z = 0` at the centre
    voxel), not at raw sample 0 as for a data grid."""
    _staged(geom)
    o = geom.xy_um if pitch_um is None else float(pitch_um)
    p = _psf_at(psf, psf_dz_um, o).astype(np.float64)
    p = p / p.sum()
    nk, nv, nu = p.shape
    xy = geom.xy_um
    th = math.radians(geom.theta_deg)
    kc, uc = nk // 2, nu // 2
    yc = kc * o + geom.tilt_sign * uc * xy * math.cos(th)
    zc = uc * xy * math.sin(th)
    hy = math.ceil(((nk - 1) * o + (nu - 1) * xy * math.cos(th)) / (2 * o))
    hz = math.ceil((nu - 1) * xy * math.sin(th) / (2 * o))
    grid = LabGrid((2 * hz + 1, nv, 2 * hy + 1), o, xy, yc + hy * o, zc - hz * o)
    g = replace(geom, dz_um=o)
    lab = raw_to_lab(p, g, grid, guard=guard).astype(np.float64)
    grid = replace(grid, y0_um=hy * o, z0_um=-hz * o)
    return (lab / lab.sum()).astype(np.float32), grid


# --- route -------------------------------------------------------------------------


@dataclass
class RoutePlan:
    """A prepared route: `plan(coarse)` -> uint16 lab-grid volume, all on `device`."""

    grid: LabGrid
    frame: str
    in_shape: tuple[int, int, int]
    device: object
    info: dict
    _fn: Callable = field(repr=False)

    def __call__(self, coarse):
        if tuple(coarse.shape) != self.in_shape:
            raise ValueError(f"coarse shape {tuple(coarse.shape)} != {self.in_shape}")
        return self._fn(coarse)


def _place(n_src: int, n_dst: int):
    """Centre (`n_src // 2`) of a length-`n_src` axis to index 0 of a length-`n_dst`
    FFT axis, centre-cropped if longer: `(src slice, dst indices)`."""
    c = n_src // 2
    lo, hi = max(-c, -(n_dst // 2)), min(n_src - c, n_dst - n_dst // 2)
    return slice(c + lo, c + hi), np.arange(lo, hi) % n_dst


def _dev_weights(
    psf_o, shape, Kp, geom, kind, *, angle_deg, floor, power, torch, dev, v_chunk
):
    """Mask weights on the device for the output grid `shape = (Lout, V, Uw)`:
    `(Lout, 1, Uw)` bool (slab) or `(Lout, V, Uw)` bool/float32 (otf), built in
    chunks of `v_chunk` rows so a full frame fits (`|OTF|` by FFT along v, u of the
    placed PSF, then along k per chunk; the same numbers as `otf_abs_from_psf`)."""
    Lout, V, Uw = shape
    ncop, shifts_np = _cosets(Lout, Kp)
    beta = torch.from_numpy(_slab_beta(Lout, Kp, Uw, geom, angle_deg)).to(dev)
    shifts = [
        (m, torch.from_numpy(v).to(dev), torch.from_numpy(i).to(dev))
        for m, v, i in shifts_np
    ]
    kw = dict(floor=floor, power=power, xp=torch)
    if kind == "slab":
        return _weights(None, beta, shifts, ncop, kind="slab", dc=None, **kw)
    p = np.asarray(psf_o, dtype=np.float32)
    sk, dk = _place(p.shape[0], Lout)
    sv, dv = _place(p.shape[1], V)
    su, du = _place(p.shape[2], Uw)
    p = p[sk, sv, su]
    tot = float(p.sum(dtype=np.float64))
    if tot <= 0:
        raise ValueError("psf sums to <= 0")
    B = torch.zeros((p.shape[0], V, Uw), dtype=torch.complex64, device=dev)
    B[:, torch.from_numpy(dv).to(dev)[:, None], torch.from_numpy(du).to(dev)] = (
        torch.from_numpy(p / np.float32(tot)).to(dev).to(torch.complex64)
    )
    B = torch.fft.fft2(B, dim=(1, 2))
    dk_t = torch.from_numpy(dk).to(dev)
    dtype = torch.bool if power is None else torch.float32
    W = torch.empty((Lout, V, Uw), dtype=dtype, device=dev)
    dc = None
    for v0 in range(0, V, v_chunk):
        v1 = min(V, v0 + v_chunk)
        buf = torch.zeros((Lout, v1 - v0, Uw), dtype=torch.complex64, device=dev)
        buf[dk_t] = B[:, v0:v1]
        A = torch.fft.fft(buf, dim=0).abs()
        del buf
        if dc is None:
            dc = float(A[0, 0, 0])  # chunk 0 holds fv = 0
        W[:, v0:v1] = _weights(A, beta, shifts, ncop, kind="otf", dc=dc, **kw)
    return W


def prepare_route(
    geom: OPMGeometry,
    psf=None,
    *,
    shape: tuple[int, int, int],
    psf_dz_um: float | None = None,
    out_pitch_um: float | None = None,
    mask: str | None = "otf",
    angle_deg: float | None = None,
    floor: float = 1e-2,
    otf_power: float | None = None,
    decon=None,
    omw_frame: str = "raw",
    camera_offset: float = 100.0,
    guard: int = 8,
    pad_planes: int | None = None,
    lowpass: bool = True,
    support: bool = True,
    device=None,
    v_chunk: int = 256,
) -> RoutePlan:
    """Builds the device-resident route for coarse stacks of `shape` `(K, v, u)` at
    `geom.dz_um` (staged frame). `plan(coarse)` takes the coarse stack as stored
    (uint16 with the camera offset, a device tensor) and returns the final volume on
    `plan.grid` (`lab_grid(geom, shape, out_pitch_um)`, PetaKit's DSR grid of the
    coarse stack at `xy`) as a C-contiguous uint16 device tensor, with no host
    transfer inside.

    Per call: `x = max(coarse - camera_offset, 0)`, recovery
    (counts kept, `recover_to_pitch`), then by `omw_frame`:
    - `"raw"` (recommended): recover in the raw frame at scan pitch `out_pitch_um`
      (`ceil(K*dc/o)` planes), deconvolve there, then the exact shear and z
      resample (`raw_to_lab`). The deconvolution runs in the frame the PSF was
      measured in and production deconvolves in. Zero padding (never periodic
      content): the coarse stack gets at least `pad_planes` zero planes along k
      before `Kp` is rounded up to a multiple of `q` (default: enough planes for
      `max(4 * guard, 32)` samples at the output pitch, so the far face's Gibbs
      tail has decayed before it wraps onto the near face, also when `K` is a
      multiple of `q`), and u is padded to the same `Uw = fast_len(U + 2*guard)`
      as in the lab frame. `pad_planes` applies to this frame only;
    - `"lab"` (not recommended, kept as an option): recovery, shear and z resample
      in one pass (one forward FFT of the coarse stack, the masks and the output
      low-pass applied together, the inverse transforms land on the lab grid), then
      deconvolve on the lab grid with the PSF taken through the same transform
      (`psf_to_lab`). On ground truth it scores the same as `"raw"` inside the cell
      but fails at the hull edge: the deconvolution sees the zeros outside the
      sheared hull (a pile-up at the u face, a stair-stepped edge). k is padded
      as the shear needs; `pad_planes` is not used and giving it raises ValueError.
    Then 0 outside the raw hull, `+ camera_offset` only when there is no `decon`
    (the stored product's convention: deskew-only keeps the offset, decon output has
    none), clip to [0, 65535], round half up (`floor(x + 0.5)`). That is MATLAB's
    `uint16` rounding of PetaKit's decon output; PetaKit's deskew (DSR mex) adds 0.5
    before it rounds, so a deskew-only product of this route reads 0.5 count lower
    on average than PetaKit's.

    `decon` contract: an object with `prepare(psf, shape, *, psf_pitch_um, pitch_um,
    frame, support)` returning `apply`, or a callable with that signature (used as
    `prepare`). `psf` is a float32 tensor on the device in the volume's frame and
    axis order (`"raw"`: the PSF as given, `(k, v, u)` at `psf_pitch_um =
    (psf_dz_um, xy, xy)`; the deconvolution resamples it along k itself, as
    production's `psf_gen` does. `"lab"`: `psf_to_lab`, `(z, x, -y)` at the volume's
    pitch). `support` is a bool device tensor broadcastable to `shape`, True where
    the volume holds acquired data: `"raw"` `(1, 1, 1)` True (the whole box),
    `"lab"` `(nP, 1, nC)`, the raw hull on the lab grid. `apply(x)` gets float32
    `shape`, offset-free (the camera offset already subtracted) and clamped at 0,
    and returns a tensor of the same shape in offset-free counts, on the device.
    `prepare` runs once, here.

    Edge mask: a deconvolution that blanks an eroded edge (PetaKit's
    `decon_mask_edge_erosion`) must build that mask from `support`, never from
    `x`. `x` has exact zeros INSIDE the hull wherever `coarse - camera_offset` or
    the recovered value was clamped; production builds its mask from the first
    volume as stored, with the offset (> 0 everywhere in practice), so it takes the
    full-box branch (the outer `e` planes of every axis blanked); only a first
    volume with a zero voxel (a zero-filled frame) would send it to the eroded
    branch. The production-equivalent mask is
    `support` eroded by a `(2e+1)^3` cube with everything outside the box counted
    as outside: in `"raw"` exactly the full-box branch, in `"lab"` the hull eroded
    by `e` voxels in `(z, -y)` and the outer `e` rows of x. In `"raw"` those `e`
    planes are recovered planes, `e*o` along k, and the box's far face lies past the
    hull; for production's `e*dc` from the hull on both scan faces, AND
    `scan_edge_support` into `support` (D09; `opym.dealias_lane` does).

    `mask`, `angle_deg`, `floor`, `otf_power` as in `recover_to_pitch` (`psf` at
    `psf_dz_um`, None = already at `out_pitch_um`). With a non-integer pitch ratio a
    coset whose slab member lies outside the output band keeps another member
    under the slab rule (with `"otf"` only bins below the floor are affected, i.e.
    noise). When `angle_deg` is None the fallback angle is fitted on `|OTF|`
    sampled on `(Lout, min(V, 256), min(Uw, 256))` (the angle depends on the OTF,
    not on the data grid size). `device` defaults to CUDA when usable, else CPU."""
    import torch

    _staged(geom)
    _check_mask_args(mask, psf, angle_deg, floor, otf_power)
    if omw_frame not in ("raw", "lab"):
        raise ValueError(f"omw_frame must be 'raw' or 'lab', got {omw_frame!r}")
    if decon is not None and psf is None:
        raise ValueError("decon needs psf")
    if device is None:
        device = "cuda" if _cuda_usable() else "cpu"
    dev = torch.device(device)
    K, V, U = (int(s) for s in shape)
    xy, dc = geom.xy_um, geom.dz_um
    o = xy if out_pitch_um is None else float(out_pitch_um)
    p, q = pitch_ratio(dc, o)
    Kf = (K * p + q - 1) // q  # recovered planes inside the coarse extent
    grid = lab_grid(geom, shape, o)
    g_out = replace(geom, dz_um=o)
    hull = (K - 1) * dc
    psf_o = None if psf is None else _psf_at(psf, psf_dz_um, o)
    if pad_planes is not None and (int(pad_planes) != pad_planes or pad_planes < 0):
        raise ValueError(f"pad_planes must be an integer >= 0, got {pad_planes}")
    if pad_planes is not None and omw_frame == "lab":
        raise ValueError("pad_planes applies to omw_frame='raw' only")

    Uw = _fast_len(U + 2 * guard)
    if omw_frame == "raw":
        if pad_planes is None:
            pad_planes = math.ceil(max(4 * guard, 32) * o / dc)
        Kp, Lout = _tiling(K + int(pad_planes), p, q, Kf)
    else:
        _, need = _shear_need(grid, g_out, _u_rows(U, Uw), Kf, guard)
        Kp, Lout = _tiling(K, p, q, need)
    alpha = angle_deg
    if mask is not None and alpha is None:
        small = (Lout, min(V, 256), min(Uw, 256))
        alpha = _fit_slab_angle(otf_abs_from_psf(psf_o, small), g_out, Kp, floor)
    W = None
    with torch.no_grad():
        if mask is not None:
            W = _dev_weights(
                psf_o,
                (Lout, V, Uw),
                Kp,
                geom,
                mask,
                angle_deg=alpha,
                floor=floor,
                power=otf_power,
                torch=torch,
                dev=dev,
                v_chunk=v_chunk,
            )
        src = torch.from_numpy(np.mod(_signed_bins(Lout), Kp)).to(dev)
        scale = Lout / Kp
        common = dict(hull_k_um=hull, guard=guard, lowpass=lowpass, support=support)
        if omw_frame == "raw":
            T = _shear_tables(grid, g_out, U, Kf, **common)
        else:
            T = _shear_tables(grid, g_out, U, Kf, Kb=Lout, Ub=Uw, scale=scale, **common)
            if T.lowpass is not None:  # fold the output band into the mask
                lp = torch.from_numpy(T.lowpass).to(dev)[:, None, :]
                W = lp if W is None else W * lp
                T.lowpass = None
        D = _DevShear(T, torch, dev)

        apply = None
        dpsf, dpitch, dshape = None, None, None
        if decon is not None:
            prep = decon.prepare if hasattr(decon, "prepare") else decon
            if omw_frame == "raw":
                dpsf = np.asarray(psf, dtype=np.float32)
                dpitch = (psf_dz_um if psf_dz_um is not None else o, xy, xy)
                dshape, vpitch = (Kf, V, U), (o, xy, xy)
                dsup = torch.ones((1, 1, 1), dtype=torch.bool, device=dev)
            else:
                dpsf, _ = psf_to_lab(psf, psf_dz_um, geom, o, guard=guard)
                dpitch = (o, xy, o)
                dshape, vpitch = grid.shape, (o, xy, o)
                dsup = D.support > 0.5
            apply = prep(
                torch.from_numpy(np.ascontiguousarray(dpsf)).to(dev),
                dshape,
                psf_pitch_um=dpitch,
                pitch_um=vpitch,
                frame=omw_frame,
                support=dsup,
            )

    off = float(camera_offset)
    add_back = off if decon is None else 0.0

    def finish(lab, decon_here):
        if decon_here and apply is not None:
            lab = apply(lab.clamp_(min=0.0)).to(torch.float32) * D.support
        elif add_back:
            lab = lab + add_back * D.support
        lab = torch.floor(lab.clamp(0.0, 65535.0) + 0.5)
        # C order: the shear's permute would otherwise reach the host consumers
        return lab.clamp_(max=65535.0).to(torch.uint16).contiguous()

    def run_raw(coarse):
        with torch.no_grad():
            x = (coarse.to(torch.float32) - off).clamp_(min=0.0)
            buf = torch.zeros((Kp, V, Uw), dtype=torch.float32, device=x.device)
            buf[:K, :, :U] = x
            spec = torch.fft.fftn(buf).index_select(0, src)
            del buf
            if W is not None:
                spec.mul_(W)
            r = torch.fft.ifftn(spec)[:Kf, :, :U].real.mul(scale)
            del spec
            if apply is not None:
                r = apply(r.clamp_(min=0.0)).to(torch.float32)
            return finish(D.from_real(r, Kf, U), False)

    def run_lab(coarse):
        with torch.no_grad():
            x = (coarse.to(torch.float32) - off).clamp_(min=0.0)
            buf = torch.zeros((Kp, V, Uw), dtype=torch.float32, device=x.device)
            buf[:K, :, :U] = x
            spec = torch.fft.fftn(buf).index_select(0, src)
            del buf
            if W is not None:
                spec.mul_(W)
            spec = torch.fft.ifftn(spec, dim=(1, 2))
            return finish(D.from_kspec(spec), True)

    info = {
        "frame": omw_frame,
        "pitch_ratio": (p, q),
        "K": K,
        "Kp": Kp,
        "Lout": Lout,
        "Kf": Kf,
        "Uw": Uw,
        "pad_planes": pad_planes if omw_frame == "raw" else None,
        "Kb": T.Kb,
        "Ub": T.Ub,
        "angle_deg": alpha,
        "mask": mask,
        "scale": scale,
        "decon_shape": dshape,
        "decon_psf_shape": None if dpsf is None else tuple(dpsf.shape),
        "decon_psf_pitch_um": dpitch,
    }
    fn = run_raw if omw_frame == "raw" else run_lab
    return RoutePlan(grid, omw_frame, (K, V, U), dev, info, fn)
