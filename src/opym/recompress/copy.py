"""Build the compressed copy of a planned raw `p0` in a destination directory.

One chunk file at a time, never a chunk the source lacks (zarr's own array copy would
zero-fill missing planes and re-chunk). Resumable: a chunk already in the destination is
kept, and the `.zarray` is written last, so its presence marks a finished copy.
"""

from __future__ import annotations

import os
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from opym.recompress import fsops
from opym.recompress.chunks import ArrayPlan, ChunkFile, Interrupted

BATCH = 64


class CopyError(Exception):
    """A source chunk could not be read as planned."""


@dataclass(frozen=True)
class CopyResult:
    written: int
    kept: int
    bytes_out: int


def encode_chunk(raw: bytes, dtype: str) -> bytes:
    from opym.stream.rawmirror import RAW_COMPRESSOR

    return bytes(RAW_COMPRESSOR.encode(np.frombuffer(raw, dtype=dtype)))


def dest_zarray_bytes(plan: ArrayPlan) -> bytes:
    from zarr.util import json_dumps

    from opym.stream.rawmirror import RAW_COMPRESSOR

    doc = dict(plan.zarray)
    doc["compressor"] = RAW_COMPRESSOR.get_config()
    return json_dumps(doc)


def _remove_parts(dest: Path) -> None:
    for dirpath, _dirnames, filenames in os.walk(dest):
        for name in filenames:
            if name.endswith(".part"):
                os.unlink(os.path.join(dirpath, name))


def _copy_chunk(plan: ArrayPlan, dest: Path, chunk: ChunkFile) -> tuple[int, int]:
    """Returns (written, bytes_out); (0, size) for a chunk kept from an earlier run."""
    target = dest / chunk.rel
    if target.exists():
        return 0, target.stat().st_size
    try:
        with open(plan.array_dir / chunk.rel, "rb") as fh:
            raw = fh.read()
    except OSError as exc:
        raise CopyError(f"cannot read: {chunk.rel}: {exc}") from exc
    if len(raw) != chunk.size:
        raise CopyError(f"short read: {chunk.rel}")
    data = encode_chunk(raw, plan.dtype)
    fsops.write_durable(target, data, mtime_ns=chunk.mtime_ns)
    return 1, len(data)


def copy_array(
    plan: ArrayPlan,
    dest: Path,
    *,
    threads: int = 4,
    gate: Callable[[], bool] | None = None,
) -> CopyResult:
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    _remove_parts(dest)
    for rel, _mtime in plan.dirs:
        if rel:
            (dest / rel).mkdir(parents=True, exist_ok=True)

    written = kept = bytes_out = 0
    with ThreadPoolExecutor(max_workers=max(1, threads)) as pool:
        for i in range(0, len(plan.chunks), BATCH):
            if gate is not None and not gate():
                raise Interrupted("copy stopped")
            batch = plan.chunks[i : i + BATCH]
            for w, n in pool.map(lambda c: _copy_chunk(plan, dest, c), batch):
                written += w
                kept += 0 if w else 1
                bytes_out += n

    for name in plan.extra_files:
        fsops.write_durable(dest / name, (plan.array_dir / name).read_bytes())
    fsops.write_durable(dest / ".zarray", dest_zarray_bytes(plan))

    # deepest directories first, `dest` (rel "") last
    ordered = sorted(
        plan.dirs, key=lambda d: (d[0] == "", -len(d[0].split("/")) if d[0] else 0)
    )
    for rel, mtime_ns in ordered:
        path = dest / rel if rel else dest
        os.utime(path, ns=(mtime_ns, mtime_ns))
        fsops.fsync_dir(path)
    return CopyResult(written=written, kept=kept, bytes_out=bytes_out)
