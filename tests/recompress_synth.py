"""Synthetic raw stores for the recompress tests (imported as `import recompress_synth`)."""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import zarr


def make_store(
    root: Path,
    name: str = "cell_001_mNG_488nm.ome.zarr",
    *,
    n_t: int = 3,
    n_z: int = 4,
    ny: int = 8,
    nx: int = 6,
    missing: tuple[tuple[int, int], ...] = (),
    seed: int = 0,
    compressor=None,
) -> Path:
    """A raw store shaped like production; no plane is written for a (t, z) in `missing`."""
    store = Path(root) / name
    grp = zarr.open_group(str(store), mode="w")
    grp.attrs["session_id"] = "synthetic"
    p0 = grp.create_dataset(
        "p0",
        shape=(n_t, n_z, ny, nx),
        chunks=(1, 1, ny, nx),
        dtype="uint16",
        compressor=compressor,
        dimension_separator="/",
    )
    rng = np.random.default_rng(seed)
    for t in range(n_t):
        for z in range(n_z):
            plane = rng.integers(1, 4000, size=(ny, nx), dtype=np.uint16)
            if (t, z) not in missing:
                p0[t, z] = plane
    z_arr = grp.create_dataset("z", shape=(n_z,), dtype="float64")
    z_arr[:] = np.arange(n_z) * 0.5
    t_arr = grp.create_dataset(
        "t_epoch_s", shape=(n_t,), dtype="float64", compressor=None
    )
    t_arr[:] = 1.7e9 + np.arange(n_t)
    return store


def read_pixels(store: Path) -> np.ndarray:
    return zarr.open_array(str(Path(store) / "p0"), mode="r")[:]


def side_files(store: Path) -> dict[str, bytes]:
    """Every file of the store outside `p0`, by relative path."""
    store = Path(store)
    out = {}
    for f in sorted(store.rglob("*")):
        rel = f.relative_to(store)
        if f.is_file() and rel.parts[0] != "p0":
            out[rel.as_posix()] = f.read_bytes()
    return out


def tree(path: Path) -> dict[str, tuple[int, str]]:
    """Relative path -> (size, sha256) of every file under `path`."""
    path = Path(path)
    return {
        f.relative_to(path).as_posix(): (
            f.stat().st_size,
            hashlib.sha256(f.read_bytes()).hexdigest(),
        )
        for f in sorted(path.rglob("*"))
        if f.is_file()
    }
