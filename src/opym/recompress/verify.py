"""Prove a compressed copy of a raw `p0` identical to its source, reading every chunk back from disk.

Light base: stdlib and numpy only at top level; `zarr` stack and `rawmirror` are imported inside functions.
Nothing here writes.
"""

from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

from opym.recompress.chunks import (
    ArrayPlan,
    Interrupted,
    Refused,
    plan_array,
    scan_array_dir,
)

_BATCH = 64
_CHANGED = "source changed since the plan"


class VerifyFailed(Exception):
    """The copy is not provably identical to the source; the message names the chunk or cause."""


@dataclass(frozen=True)
class VerifyResult:
    n_chunks: int
    digest: str
    bytes_in: int
    bytes_out: int


def _read_from_disk(path: Path) -> bytes:
    """Read a whole file, asking the kernel to drop its cached pages first so the bytes come from disk."""
    fd = os.open(path, os.O_RDONLY)
    try:
        try:
            os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
        except (AttributeError, OSError):
            pass
        parts = []
        while True:
            buf = os.read(fd, 1 << 24)
            if not buf:
                break
            parts.append(buf)
        return b"".join(parts)
    finally:
        os.close(fd)


def verify_array(
    source_dir: Path,
    dest_dir: Path,
    plan: ArrayPlan | None = None,
    *,
    threads: int = 4,
    gate: Callable[[], bool] | None = None,
) -> VerifyResult:
    from opym.stream.rawmirror import RAW_COMPRESSOR

    source_dir = Path(source_dir)
    dest_dir = Path(dest_dir)
    try:
        fresh = plan_array(source_dir)
    except Refused as e:
        raise VerifyFailed(f"source cannot be planned: {e.reason}") from None
    if plan is not None and (
        fresh.zarray_bytes != plan.zarray_bytes
        or fresh.chunks != plan.chunks
        or fresh.dirs != plan.dirs
    ):
        raise VerifyFailed(_CHANGED)

    try:
        dest_doc = json.loads((dest_dir / ".zarray").read_bytes())
    except (OSError, ValueError) as e:
        raise VerifyFailed(f"destination .zarray unreadable: {e}") from None
    want = dict(fresh.zarray)
    want["compressor"] = RAW_COMPRESSOR.get_config()
    if dest_doc != want:
        keys = sorted(
            k
            for k in set(want) | set(dest_doc if isinstance(dest_doc, dict) else {})
            if not isinstance(dest_doc, dict) or want.get(k) != dest_doc.get(k)
        )
        raise VerifyFailed(
            f"destination .zarray differs from the source in: {', '.join(keys)}"
        )

    try:
        d_chunks, _d_dirs, d_extra = scan_array_dir(dest_dir, None)
    except (Refused, OSError) as e:
        raise VerifyFailed(f"destination layout: {getattr(e, 'reason', e)}") from None
    src_names = {c.rel for c in fresh.chunks}
    dst_names = {c.rel for c in d_chunks}
    if len(d_chunks) != len(fresh.chunks) or src_names != dst_names:
        missing = sorted(src_names - dst_names)
        extra = sorted(dst_names - src_names)
        raise VerifyFailed(
            f"chunk sets differ: missing {missing[:5]}, extra {extra[:5]}"
        )
    if d_extra != fresh.extra_files:
        raise VerifyFailed(
            f"extra files differ: source {fresh.extra_files}, destination {d_extra}"
        )
    for name in fresh.extra_files:
        if (source_dir / name).read_bytes() != (dest_dir / name).read_bytes():
            raise VerifyFailed(f"{name} differs")

    def check(rel: str) -> tuple[str, int]:
        try:
            raw = _read_from_disk(source_dir / rel)
            if len(raw) != fresh.chunk_nbytes:
                raise VerifyFailed(f"source chunk {rel}: short read")
            enc = _read_from_disk(dest_dir / rel)
            dec = bytes(RAW_COMPRESSOR.decode(enc))
        except VerifyFailed:
            raise
        except Exception as e:
            raise VerifyFailed(f"chunk {rel}: {type(e).__name__}: {e}") from None
        if len(dec) != fresh.chunk_nbytes:
            raise VerifyFailed(
                f"chunk {rel}: decoded length {len(dec)}, expected {fresh.chunk_nbytes}"
            )
        digest = hashlib.sha256(raw).hexdigest()
        if hashlib.sha256(dec).hexdigest() != digest:
            raise VerifyFailed(f"chunk {rel}: decoded pixels differ from the source")
        return digest, len(enc)

    rels = [c.rel for c in fresh.chunks]
    sha = hashlib.sha256()
    bytes_out = 0
    with ThreadPoolExecutor(max_workers=max(1, threads)) as pool:
        for i in range(0, len(rels), _BATCH):
            if gate is not None and not gate():
                raise Interrupted()
            batch = rels[i : i + _BATCH]
            for rel, (digest, n_out) in zip(batch, pool.map(check, batch)):
                sha.update(f"{rel}:{digest}\n".encode())
                bytes_out += n_out
    return VerifyResult(
        n_chunks=len(rels),
        digest=sha.hexdigest(),
        bytes_in=sum(c.size for c in fresh.chunks),
        bytes_out=bytes_out,
    )
