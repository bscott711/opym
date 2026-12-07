# Ruff style: Compliant
"""A small synthetic OME-Zarr store with known geometry, written the way the pipeline
writes its stores (zarr 2 or 3, as a zarr-format-2 store); for tests/test_align_*.py."""

from __future__ import annotations

import os

import numpy as np
import zarr
from scipy import ndimage


def blobs(shape, n=40, seed=0, sigma=2.0, amp=200.0):
    """Sparse bright blobs on a dark background (punctate fluorescence, float32)."""
    rng = np.random.default_rng(seed)
    v = np.zeros(shape, np.float32)
    for _ in range(n):
        v[
            tuple(int(rng.integers(min(8, s // 4), s - min(8, s // 4))) for s in shape)
        ] = rng.uniform(0.5, 1.0) * amp * sigma**3
    return ndimage.gaussian_filter(v, sigma)


def block_mean(vol):
    z, y, x = (s - s % 2 for s in vol.shape)
    return (
        vol[:z, :y, :x]
        .reshape(z // 2, 2, y // 2, 2, x // 2, 2)
        .mean(axis=(1, 3, 5))
        .astype(vol.dtype)
    )


def write_store(path, channels, voxel_um=(0.2, 0.2, 0.2), levels=3, labels=None, n_t=1):
    """`channels`: float (z, y, x) volumes, repeated at every timepoint."""
    nc = len(channels)
    labels = labels or [f"ch{c}" for c in range(nc)]
    zarr3 = int(zarr.__version__.split(".")[0]) >= 3
    g = (
        zarr.open_group(path, mode="w", zarr_format=2)
        if zarr3
        else zarr.open_group(path, mode="w", zarr_version=2)
    )
    datasets = []
    cur = [np.clip(c, 0, 65535).astype(np.uint16) for c in channels]
    for k in range(levels):
        kw = dict(
            shape=(n_t, nc) + cur[0].shape, chunks=(1, 1, 16, 32, 32), dtype="<u2"
        )
        if zarr3:
            a = g.create_array(
                str(k), chunk_key_encoding={"name": "v2", "separator": "/"}, **kw
            )
        else:
            a = g.create_dataset(str(k), **kw)
        for t in range(n_t):
            for c in range(nc):
                a[t, c] = cur[c]
        datasets.append(
            {
                "path": str(k),
                "coordinateTransformations": [
                    {
                        "type": "scale",
                        "scale": [1.0, 1.0] + [v * 2**k for v in voxel_um],
                    }
                ],
            }
        )
        cur = [block_mean(c) for c in cur]
    g.attrs.update(
        {
            "multiscales": [
                {
                    "version": "0.4",
                    "name": os.path.basename(path),
                    "axes": [
                        {"name": "t", "type": "time", "unit": "second"},
                        {"name": "c", "type": "channel"},
                        *[
                            {"name": n, "type": "space", "unit": "micrometer"}
                            for n in "zyx"
                        ],
                    ],
                    "datasets": datasets,
                }
            ],
            "omero": {
                "channels": [
                    {"label": lab, "color": col}
                    for lab, col in zip(labels, ("00FF00", "FF00FF"))
                ]
            },
        }
    )
    return path


def field(shape, seed=0, sigma=2.0):
    """A smoothed random field with sparse bright texture (float, 0..1000): two
    different seeds are two unrelated channels."""
    rng = np.random.default_rng(seed)
    f = ndimage.gaussian_filter(rng.random(shape), sigma)
    return ((f - f.min()) / (f.max() - f.min())) ** 4 * 1000.0
