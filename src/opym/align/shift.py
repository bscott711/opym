# Ruff style: Compliant
"""Apply a (z, y, x) shift to a volume. The convention is in `opym.align`:
out[p + shift] = vol[p], i.e. the shift is ADDED to the positions.

Light: numpy at import, scipy inside `shift_volume` (fractional shifts only).
"""

from __future__ import annotations

import numpy as np

_INT_TOL = 1e-6


def is_integer_shift(shift_vox) -> bool:
    s = np.asarray(shift_vox, dtype=float)
    return bool(np.all(np.abs(s - np.round(s)) < _INT_TOL))


def shift_volume(vol: np.ndarray, shift_vox) -> np.ndarray:
    """`vol` moved by `shift_vox` voxels (z, y, x), same shape and dtype; what moves
    in from outside is 0.

    A whole-voxel shift is an exact copy. A fractional one is a linear interpolation
    (so it softens the data a little).
    """
    s = np.asarray(shift_vox, dtype=float)
    if is_integer_shift(s):
        s = np.round(s).astype(int)
        out = np.zeros_like(vol)
        src, dst = [], []
        for n, d in zip(vol.shape, s):
            if abs(d) >= n:
                return out
            src.append(slice(max(0, -d), n - max(0, d)))
            dst.append(slice(max(0, d), n - max(0, -d)))
        out[tuple(dst)] = vol[tuple(src)]
        return out
    from scipy import ndimage

    moved = ndimage.shift(
        vol.astype(np.float32), s, order=1, mode="constant", cval=0.0, prefilter=False
    )
    if np.issubdtype(vol.dtype, np.integer):
        info = np.iinfo(vol.dtype)
        moved = np.clip(np.rint(moved), info.min, info.max)
    return moved.astype(vol.dtype)
