# Ruff style: Compliant
"""The one reader of a processed OME-Zarr store (axes t, c, z, y, x or fewer), without
napari or ChimeraX: the estimator (`opym.register`), the aligner widget and the export
all read through `Store`.

Read only. `Store.open` accepts a layout-3 store (the series is `<store>/0`) and a
legacy store with `multiscales` at its root. Light: numpy at import, zarr inside
`Store.open`.
"""

from __future__ import annotations

import itertools
import os
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from opym.display import default_channel_color, normalize_color
from opym.store import LAYOUT_KEY, read_attrs

AXES = ("t", "c", "z", "y", "x")
READ_THREADS = 16  # chunk-parallel read of one volume: at most this many threads


class NotAStore(ValueError):
    """The path is not an OME-Zarr store this package understands."""


def read_volume(
    arr, idx: tuple, *, pool=ThreadPoolExecutor, max_threads: int = READ_THREADS
) -> np.ndarray:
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

    workers = max(1, min(max_threads, len(tasks), os.cpu_count() or 1))
    with pool(max_workers=workers) as ex:
        list(ex.map(fetch, tasks))
    return out


def choose_level(shapes_zyx, max_voxels: int) -> int:
    """The finest pyramid level whose volume has at most `max_voxels` voxels (the
    coarsest level if none does)."""
    for k, shape in enumerate(shapes_zyx):
        if int(np.prod(shape, dtype=np.int64)) <= max_voxels:
            return k
    return len(shapes_zyx) - 1


@dataclass
class Store:
    path: str
    names: list[str]
    arrays: list = field(repr=False)
    scales: list[list[float]]  # per level, one voxel size per axis (as stored)
    channels: list[tuple[str, str]]  # (label, "RRGGBB")
    name: str = ""

    @classmethod
    def open(cls, path) -> Store:
        """Open a store read-only. Raises `NotAStore` (a `ValueError`) when `path` is
        not one."""
        import zarr

        path = Path(os.path.realpath(path))
        attrs, base = read_attrs(path), path
        if "multiscales" not in attrs:
            if LAYOUT_KEY not in attrs:
                raise NotAStore(
                    f"{path}: not a processed OME-Zarr store (no multiscales)"
                )
            base = path / "0"
            attrs = read_attrs(base)
            if "multiscales" not in attrs:
                raise NotAStore(f"{path}: no multiscales in series 0")
        ms = attrs["multiscales"][0]
        datasets = ms.get("datasets") or []
        if not datasets:
            raise NotAStore(f"{path}: multiscales has no datasets")
        arrays = [zarr.open_array(str(base / d["path"]), mode="r") for d in datasets]
        ndim = arrays[0].ndim
        axes = ms.get("axes")
        if axes:
            names = [
                (a["name"] if isinstance(a, dict) else str(a)).lower() for a in axes
            ]
        else:
            names = list(AXES[-ndim:])
        if (
            len(names) != ndim
            or names[-3:] != ["z", "y", "x"]
            or not set(names) <= set(AXES)
        ):
            raise NotAStore(f"{path}: axes {names} are not (t, c,) z, y, x")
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
        channels = []
        for c in range(n_c):
            e = entries[c] if c < len(entries) and isinstance(entries[c], dict) else {}
            colour = normalize_color(e.get("color")) or default_channel_color(c)
            channels.append((str(e.get("label") or f"channel {c}"), colour))
        name = ms.get("name") or os.path.basename(str(path).rstrip("/"))
        return cls(str(path), names, arrays, scales, channels, name)

    @property
    def labels(self) -> list[str]:
        return [label for label, _ in self.channels]

    @property
    def n_levels(self) -> int:
        return len(self.arrays)

    @property
    def n_t(self) -> int:
        return self.arrays[0].shape[self.names.index("t")] if "t" in self.names else 1

    @property
    def n_c(self) -> int:
        return len(self.channels)

    def shape_zyx(self, level: int = 0) -> tuple[int, int, int]:
        return tuple(int(n) for n in self.arrays[level].shape[-3:])

    def voxel_um(self, level: int = 0) -> tuple[float, float, float]:
        """(z, y, x) voxel size of a level, in micrometres."""
        return tuple(float(v) for v in self.scales[level][-3:])

    def volume(self, level: int, t: int, c: int) -> np.ndarray:
        """One (t, c) volume of a level as a (z, y, x) numpy array."""
        idx = [t if n == "t" else c if n == "c" else 0 for n in self.names[:-3]]
        return read_volume(self.arrays[level], tuple(idx))

    def level_for_voxels(self, max_voxels: int) -> int:
        """The finest level whose volume has at most `max_voxels` voxels (the
        coarsest if none does)."""
        return choose_level(
            [self.shape_zyx(k) for k in range(self.n_levels)], max_voxels
        )
