"""Torch backend of `opym.register`: the same math as the numpy path, on a device.

Private to `opym.register`, which imports it only when a torch backend is chosen (so
`import opym.register` stays numpy-only). Every step ports its numpy/scipy/skimage
counterpart; where torch differs from numpy the difference is handled here:

- the median of an even count is the mean of the two middle values (`torch.median`
  returns the lower one); it is taken from a sort, which has no element cap;
- the gaussian is nine shifted slices summed in float32 (no convolution, so no TF32
  or cuDNN), padded half-sample symmetric like scipy's mode "reflect" (torch's
  "reflect" pad is scipy's "mirror");
- the phase correlation is skimage 0.26's with `normalization=None`: the integer peak
  from a complex64 `fftn` / `ifftn`, then its upsampled-DFT refinement (the scalar
  logic stays in numpy float32 exactly as skimage has it);
- the NCC gate moves the volume with a constant shift as a weighted sum of 8 shifted
  slices (what `ndimage.shift(order=1)` is for a constant shift) on the interior crop
  only, and sums in float64.

Volumes stay on the device between stages and intermediates are freed as soon as they
are used.
"""

from __future__ import annotations

import itertools
import math
from contextlib import contextmanager

import numpy as np
import torch

from .register import (
    BACKGROUND_SD,
    MIN_DIM,
    SIGMA_VOX,
    UPSAMPLE,
    _Backend,
)

_CHUNK_ELEMENTS = 1 << 22  # float64 working chunk of the NCC sums (32 MiB)


@contextmanager
def _no_tf32():
    """No TF32 in any matmul inside the block (the global switches are restored)."""
    cuda_flag = torch.backends.cuda.matmul.allow_tf32
    precision = torch.get_float32_matmul_precision()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    try:
        yield
    finally:
        torch.backends.cuda.matmul.allow_tf32 = cuda_flag
        torch.set_float32_matmul_precision(precision)


# --- preprocess ------------------------------------------------------------------


def _median(x: torch.Tensor) -> float:
    """`float(np.median(x))` for a float32 1-D tensor: the mean of the two middle
    values for an even count (computed in float32 like numpy). One sort: on a CUDA
    device it is 100 times faster than `kthvalue` on 35 M elements, and a few hundred
    MiB of indices is all it costs."""
    n = x.numel()
    k = n // 2
    s = x.sort().values
    if n % 2:
        return float(s[k].item())
    return float(((s[k - 1] + s[k]) / 2).item())


def _median_mad(ref: torch.Tensor) -> tuple[float, float]:
    """(median, median absolute deviation) of a float32 1-D tensor, as numpy has them.
    Non-finite values take the numpy route for these two scalars (a sort orders NaN
    differently)."""
    if not bool(torch.isfinite(ref).all()):
        a = ref.cpu().numpy()
        med = float(np.median(a))
        return med, float(np.median(np.abs(a - np.float32(med))))
    med = _median(ref)
    d = ref.sub(med).abs_()
    return med, _median(d)


def _gaussian_weights(sigma: float, truncate: float = 4.0) -> list[float]:
    """scipy `gaussian_filter1d`'s order-0 kernel: radius int(truncate*sigma + 0.5),
    normalised."""
    sd = float(sigma)
    radius = int(truncate * sd + 0.5)
    x = np.arange(-radius, radius + 1)
    phi = np.exp(-0.5 / (sd * sd) * x**2)
    return [float(w) for w in phi / phi.sum()]


def gaussian_filter(v: torch.Tensor, sigma: float = SIGMA_VOX) -> torch.Tensor:
    """`scipy.ndimage.gaussian_filter(v, sigma)` (mode "reflect", truncate 4) for a
    float32 tensor, one axis at a time (float32 in between, as scipy writes its
    float32 output after every pass)."""
    w = _gaussian_weights(sigma)
    r = len(w) // 2
    for a in range(v.ndim):
        n = v.shape[a]
        if n < r:  # scipy reflects repeatedly; the estimator never gets here
            raise ValueError(f"axis {a} has {n} voxels, fewer than the kernel radius")
        lead = v.narrow(a, 0, r).flip(a)
        trail = v.narrow(a, n - r, r).flip(a)
        padded = torch.cat([lead, v, trail], dim=a)
        del lead, trail
        out = padded.narrow(a, r, n) * w[r]
        for k in range(1, r + 1):
            out.add_(padded.narrow(a, r + k, n), alpha=w[r + k])
            out.add_(padded.narrow(a, r - k, n), alpha=w[r - k])
        del padded
        v = out
    return v


def preprocess(v: torch.Tensor) -> torch.Tensor:
    """`register._preprocess` on a float32 tensor that may be modified in place: the
    background (median + 3 robust sd of the nonzero voxels) subtracted, clipped at 0,
    smoothed."""
    if v.ndim != 3 or min(v.shape) < MIN_DIM:
        raise ValueError(
            f"need a 3-D volume with at least {MIN_DIM} voxels per axis, "
            f"got shape {tuple(v.shape)}"
        )
    nonzero = v[v != 0]
    ref = nonzero if nonzero.numel() else v.reshape(-1)
    med, mad = _median_mad(ref)
    del nonzero, ref
    v.sub_(float(np.float32(med + BACKGROUND_SD * 1.4826 * mad)))
    v.clamp_(min=0)
    return gaussian_filter(v)


def featureless(v: torch.Tensor) -> bool:
    """`register._featureless` for a preprocessed tensor."""
    if not bool(torch.isfinite(v).all()):
        return True
    return float((v.max() - v.min()).item()) <= 0


def shift_whole(v: torch.Tensor, shift_vox) -> torch.Tensor:
    """`register._shift_whole`: `v` moved by whole voxels; 0 moves in from outside."""
    s = [int(x) for x in shift_vox]
    out = torch.zeros_like(v)
    src, dst = [], []
    for n, d in zip(v.shape, s):
        if abs(d) >= n:
            return out
        src.append(slice(max(0, -d), n - max(0, d)))
        dst.append(slice(max(0, d), n - max(0, -d)))
    out[tuple(dst)] = v[tuple(src)]
    return out


# --- phase correlation -----------------------------------------------------------


def _upsample_kernels(shape, upsample_factor, offsets) -> list[np.ndarray]:
    """skimage `_upsampled_dft`'s per-axis kernels (complex64), last axis first, built
    in numpy with the same expressions (so the same numbers)."""
    from scipy.fft import fftfreq

    region = np.ceil(upsample_factor * 1.5)
    im2pi = 1j * 2 * np.pi
    kernels = []
    for n_items, ax_offset in list(zip(shape, offsets))[::-1]:
        kernel = (np.arange(region) - ax_offset)[:, None] * fftfreq(
            n_items, upsample_factor
        )
        kernel = np.exp(-im2pi * kernel)
        kernels.append(kernel.astype(np.complex64, copy=False))
    return kernels


def phase_shift(
    ref: torch.Tensor, mov: torch.Tensor, upsample: int = UPSAMPLE
) -> np.ndarray:
    """`skimage.registration.phase_cross_correlation(ref, mov, upsample_factor=
    upsample, normalization=None)[0]` for float32 tensors of the same shape (only the
    shift is computed). Returns a float32 array, one entry per dimension."""
    shape = tuple(ref.shape)
    spec = torch.fft.fftn(ref)
    other = torch.fft.fftn(mov)
    spec.mul_(other.conj())  # the image product
    del other
    cc = torch.fft.ifftn(spec)
    flat = int(torch.argmax(cc.abs()).item())
    del cc
    maxima = np.unravel_index(flat, shape)
    midpoint = np.array([np.trunc(n / 2) for n in shape])
    shift = np.stack(maxima).astype(np.float32, copy=False)
    shift[shift > midpoint] -= np.array(shape)[shift > midpoint]
    up = np.array(upsample, dtype=np.float32)
    shift = np.round(shift * up) / up
    region = np.ceil(up * 1.5)
    dftshift = np.trunc(region / 2.0)
    offsets = dftshift - shift * up
    kernels = _upsample_kernels(shape, up, offsets)
    # skimage: cc = conj(dft(conj(P))) = dft with conj(kernel) applied to P, and only
    # |cc| is used, so P is never conjugated
    with _no_tf32():
        data = spec
        for k in kernels:
            kt = torch.from_numpy(np.ascontiguousarray(k.conj())).to(spec.device)
            data = torch.tensordot(kt, data, dims=([1], [-1]))
        small = data.abs().cpu().numpy()
    del spec, data
    peak = np.unravel_index(np.argmax(small), small.shape)
    maxima = np.stack(peak).astype(np.float32, copy=False)
    maxima -= dftshift
    shift += maxima / up
    for dim, n in enumerate(shape):
        if n == 1:
            shift[dim] = 0
    return shift


def correlate(ref: torch.Tensor, mov: torch.Tensor, axes) -> np.ndarray:
    """`register._correlate` on tensors: the (z, y, x) shift of `mov` onto `ref`;
    axes not searched are max-projected away and stay 0."""
    flags = [a in axes for a in ("z", "y", "x")]
    drop = tuple(i for i, f in enumerate(flags) if not f)
    if drop:
        ref, mov = ref.amax(dim=drop), mov.amax(dim=drop)
    found = phase_shift(ref, mov)
    out = np.zeros(3)
    out[[i for i, f in enumerate(flags) if f]] = np.asarray(found, dtype=float)
    return out


# --- the NCC gate ----------------------------------------------------------------


def _ncc(a: torch.Tensor, b: torch.Tensor) -> float:
    """`register._ncc`: zero-mean normalised cross-correlation, sums in float64, in
    chunks along dim 0 (a and b may be non-contiguous views)."""
    n = a.numel()
    rows = max(1, _CHUNK_ELEMENTS // max(1, n // a.shape[0]))
    chunks = [(i, min(i + rows, a.shape[0])) for i in range(0, a.shape[0], rows)]
    sx = torch.zeros((), dtype=torch.float64, device=a.device)
    sy = torch.zeros_like(sx)
    for i, j in chunks:
        sx += a[i:j].sum(dtype=torch.float64)
        sy += b[i:j].sum(dtype=torch.float64)
    mx, my = sx / n, sy / n
    sxx, syy, sxy = torch.zeros_like(sx), torch.zeros_like(sx), torch.zeros_like(sx)
    for i, j in chunks:
        x = a[i:j].to(torch.float64) - mx
        y = b[i:j].to(torch.float64) - my
        sxx += (x * x).sum()
        syy += (y * y).sum()
        sxy += (x * y).sum()
    xx, yy, xy = float(sxx.item()), float(syy.item()), float(sxy.item())
    d = math.sqrt(xx * yy)
    return xy / d if d > 0 else 0.0


def _moved_interior(mov: torch.Tensor, shift_vox, margin) -> torch.Tensor:
    """`ndimage.shift(mov, shift_vox, order=1, mode="constant", prefilter=False)`
    restricted to the interior (`margin` voxels cut on every side): for a constant
    shift, trilinear interpolation is a weighted sum of up to 8 shifted slices."""
    per_axis = []
    for n, k, s in zip(mov.shape, margin, shift_vox):
        d = -float(s)  # the output at o samples the input at o - s
        f = math.floor(d)
        frac = d - f
        terms = [(f, 1.0 - frac)]
        if frac != 0.0:
            terms.append((f + 1, frac))
        per_axis.append([(slice(k + off, n - k + off), w) for off, w in terms])
    shape = [n - 2 * k for n, k in zip(mov.shape, margin)]
    moved = torch.zeros(shape, dtype=mov.dtype, device=mov.device)
    for combo in itertools.product(*per_axis):
        w = 1.0
        for _, wi in combo:
            w *= wi
        moved.add_(mov[tuple(sl for sl, _ in combo)], alpha=w)
    return moved


def volume_ncc(ref: torch.Tensor, mov: torch.Tensor, shift_vox) -> tuple[float, float]:
    """`register._volume_ncc` on tensors: (without, with) the shift, interior only."""
    margin = [math.ceil(abs(float(v))) + 1 for v in shift_vox]
    if any(n - 2 * k < 2 for n, k in zip(ref.shape, margin)):
        return 0.0, 0.0
    sl = tuple(slice(k, n - k) for n, k in zip(ref.shape, margin))
    r = ref[sl]
    before = _ncc(r, mov[sl])
    moved = _moved_interior(mov, shift_vox, margin)
    after = _ncc(r, moved)
    return before, after


# --- the backend object ----------------------------------------------------------


class TorchBackend(_Backend):
    """`register`'s backend contract on a torch device (cuda or cpu)."""

    def __init__(self, device):
        super().__init__()
        self.device = torch.device(device)
        self.name = f"torch:{self.device}"
        self.is_cuda = self.device.type == "cuda"
        self.device_name = (
            torch.cuda.get_device_name(self.device) if self.is_cuda else ""
        )
        if self.is_cuda:
            torch.cuda.reset_peak_memory_stats(self.device)

    def sync(self):
        if self.is_cuda:
            torch.cuda.synchronize(self.device)

    def peak_mb(self):
        """Peak torch RESERVED memory: what the device loses (besides the CUDA
        context), which is more than the allocated peak by the cached blocks."""
        if not self.is_cuda:
            return None
        return torch.cuda.max_memory_reserved(self.device) / 2**20

    def alloc_peak_mb(self):
        if not self.is_cuda:
            return None
        return torch.cuda.max_memory_allocated(self.device) / 2**20

    def release(self):
        if self.is_cuda:
            torch.cuda.empty_cache()

    @torch.no_grad()
    def _prep(self, vol):
        arr = np.ascontiguousarray(vol)
        v = torch.from_numpy(arr).to(self.device).to(torch.float32)
        # `.to(float32)` of a float32 tensor is the same tensor: it is the caller's
        # array only when the dtype already matched, and a CPU device shares memory
        if v.data_ptr() == arr.ctypes.data:
            v = v.clone()
        out = preprocess(v)
        del v
        if self.is_cuda:
            # hand back the blocks the smoothing used: the FFTs that follow need
            # other sizes and would otherwise sit beside them (peak reserved
            # memory 3782 -> 2820 MiB on a 58 Mi-voxel level, for 0.03 s)
            torch.cuda.empty_cache()
        return out

    @torch.no_grad()
    def _featureless(self, v):
        return featureless(v)

    @torch.no_grad()
    def _shift_whole(self, v, whole):
        return shift_whole(v, whole)

    @torch.no_grad()
    def _correlate(self, ref, mov, axes):
        return correlate(ref, mov, axes)

    @torch.no_grad()
    def _ncc(self, ref, mov, shift):
        return volume_ncc(ref, mov, shift)
