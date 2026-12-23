"""Read-only plan of a raw `p0`: exactly the chunk files present, or the reason to refuse it.

Light base: stdlib and numpy only. Nothing here writes, and no symlink is ever followed.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np

REASON_NO_ZARRAY = "unexpected layout: no p0/.zarray"
REASON_COMPRESSED = "already compressed"
REASON_FILTERS = "filters present"
REASON_EMPTY = "no chunk files"

_PREFIX = "unexpected layout: "
_TOP_FILES = (".zarray", ".zattrs")


class Refused(Exception):
    """The array is not one this tool handles; `.reason` says why."""

    @property
    def reason(self) -> str:
        return str(self.args[0])


class Interrupted(Exception):
    """A stop request arrived between whole chunks or directories."""


@dataclass(frozen=True)
class ChunkFile:
    rel: str  # "<t>/<z>/0/0"
    size: int
    mtime_ns: int


@dataclass(frozen=True)
class ArrayPlan:
    array_dir: Path
    zarray_bytes: bytes
    zarray: dict
    dtype: str
    chunk_nbytes: int
    chunks: tuple[ChunkFile, ...]
    dirs: tuple[tuple[str, int], ...]
    extra_files: tuple[str, ...]

    @property
    def n_chunks(self) -> int:
        return len(self.chunks)

    @property
    def nbytes(self) -> int:
        return sum(c.size for c in self.chunks)


def _is_index(name: str) -> bool:
    return name.isascii() and name.isdigit() and str(int(name)) == name


def _refuse(detail: str) -> Refused:
    return Refused(_PREFIX + detail)


def scan_array_dir(
    array_dir: Path, chunk_nbytes: int | None
) -> tuple[tuple[ChunkFile, ...], tuple[tuple[str, int], ...], tuple[str, ...]]:
    """List chunks (numeric (t, z) order), every directory with its mtime, and the extra top-level files."""
    array_dir = Path(array_dir)
    chunks: list[ChunkFile] = []
    dirs: list[tuple[str, int]] = []
    extra: list[str] = []

    def walk(path: str, rel: str, depth: int) -> None:
        # depth 0 = array dir, 1 = <t>, 2 = <t>/<z>, 3 = <t>/<z>/0
        with os.scandir(path) as it:
            entries = list(it)
        for e in entries:
            erel = f"{rel}/{e.name}" if rel else e.name
            if e.is_symlink():
                raise _refuse(f"symlink: {erel}")
            if e.is_dir(follow_symlinks=False):
                ok = (depth in (0, 1) and _is_index(e.name)) or (
                    depth == 2 and e.name == "0"
                )
                if not ok:
                    raise _refuse(f"unexpected directory: {erel}")
                dirs.append((erel, e.stat(follow_symlinks=False).st_mtime_ns))
                walk(e.path, erel, depth + 1)
            elif e.is_file(follow_symlinks=False):
                if depth == 0:
                    if e.name not in _TOP_FILES:
                        raise _refuse(f"unexpected file: {erel}")
                    if e.name != ".zarray":
                        extra.append(e.name)
                elif depth == 3 and e.name == "0":
                    st = e.stat(follow_symlinks=False)
                    if chunk_nbytes is not None and st.st_size != chunk_nbytes:
                        raise _refuse(f"chunk file of the wrong byte size: {erel}")
                    chunks.append(ChunkFile(erel, st.st_size, st.st_mtime_ns))
                else:
                    raise _refuse(f"unexpected file: {erel}")
            else:
                raise _refuse(f"not a regular file or directory: {erel}")

    if array_dir.is_symlink():
        raise _refuse(f"symlink: {array_dir.name}")
    dirs.append(("", array_dir.stat().st_mtime_ns))
    walk(str(array_dir), "", 0)

    def key(c: ChunkFile) -> tuple[int, int]:
        t, z, _, _ = c.rel.split("/")
        return int(t), int(z)

    chunks.sort(key=key)
    dirs.sort(key=lambda d: [-1] if d[0] == "" else [int(p) for p in d[0].split("/")])
    return tuple(chunks), tuple(dirs), tuple(sorted(extra))


def plan_array(array_dir: Path) -> ArrayPlan:
    """Plan the array at `array_dir` (a raw `p0`), or raise `Refused`."""
    array_dir = Path(array_dir)
    try:
        zarray_bytes = (array_dir / ".zarray").read_bytes()
        doc = json.loads(zarray_bytes)
    except (OSError, ValueError):
        raise Refused(REASON_NO_ZARRAY) from None
    if not isinstance(doc, dict):
        raise Refused(REASON_NO_ZARRAY)
    if doc.get("compressor") is not None:
        raise Refused(REASON_COMPRESSED)
    if doc.get("filters"):
        raise Refused(REASON_FILTERS)
    if doc.get("zarr_format") != 2:
        raise _refuse(f"zarr_format {doc.get('zarr_format')!r}, not 2")
    if doc.get("order") != "C":
        raise _refuse(f"order {doc.get('order')!r}, not 'C'")
    if doc.get("dimension_separator") != "/":
        raise _refuse(
            f"dimension_separator {doc.get('dimension_separator')!r}, not '/'"
        )
    shape = doc.get("shape")
    if (
        not isinstance(shape, list)
        or len(shape) != 4
        or not all(
            isinstance(n, int) and not isinstance(n, bool) and n >= 0 for n in shape
        )
    ):
        raise _refuse(f"shape {shape!r} is not 4-D")
    if doc.get("chunks") != [1, 1, shape[2], shape[3]]:
        raise _refuse(
            f"chunks {doc.get('chunks')!r}, not [1, 1, {shape[2]}, {shape[3]}]"
        )
    dtype_text = doc.get("dtype")
    try:
        dt = np.dtype(dtype_text)
    except Exception:
        raise _refuse(f"dtype {dtype_text!r} not understood") from None
    if dt.hasobject or dt.itemsize == 0:
        raise _refuse(f"dtype {dtype_text!r} not a fixed-size number type")
    chunk_nbytes = shape[2] * shape[3] * dt.itemsize
    chunks, dirs, extra = scan_array_dir(array_dir, chunk_nbytes)
    for c in chunks:
        t, z, _, _ = (int(p) for p in c.rel.split("/"))
        if t >= shape[0] or z >= shape[1]:
            raise _refuse(f"chunk index outside the shape: {c.rel}")
    if not chunks:
        raise Refused(REASON_EMPTY)
    return ArrayPlan(
        array_dir=array_dir,
        zarray_bytes=zarray_bytes,
        zarray=doc,
        dtype=dtype_text,
        chunk_nbytes=chunk_nbytes,
        chunks=chunks,
        dirs=dirs,
        extra_files=extra,
    )
