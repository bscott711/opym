"""File-system primitives for the in-place raw recompress tool.

Atomic directory exchange (``renameat2`` with ``RENAME_EXCHANGE``), durable file
write, symlink-safe tree removal and low process priority. Stdlib only.
"""

from __future__ import annotations

import ctypes
import errno
import os
import platform
from collections.abc import Callable
from pathlib import Path

AT_FDCWD = -100
RENAME_EXCHANGE = 2

_UNSUPPORTED_ERRNOS = frozenset(
    {errno.EINVAL, errno.ENOSYS, errno.ENOTSUP, errno.EOPNOTSUPP}
)


class ExchangeUnsupported(OSError):
    """The file system or kernel refuses ``RENAME_EXCHANGE``; nothing changed."""


def _renameat2(olddirfd: int, old: bytes, newdirfd: int, new: bytes, flags: int) -> int:
    """Call glibc ``renameat2``; raise ``AttributeError`` when it is missing."""
    libc = ctypes.CDLL(None, use_errno=True)
    fn = libc.renameat2
    fn.argtypes = [
        ctypes.c_int,
        ctypes.c_char_p,
        ctypes.c_int,
        ctypes.c_char_p,
        ctypes.c_uint,
    ]
    fn.restype = ctypes.c_int
    return fn(olddirfd, old, newdirfd, new, flags)


def exchange(a: Path, b: Path) -> None:
    """Swap two paths atomically; ``ExchangeUnsupported`` when it cannot be done."""
    try:
        rc = _renameat2(
            AT_FDCWD, os.fsencode(a), AT_FDCWD, os.fsencode(b), RENAME_EXCHANGE
        )
    except AttributeError as exc:
        raise ExchangeUnsupported(
            errno.ENOSYS, f"renameat2 not available: {exc}"
        ) from exc
    if rc == 0:
        return
    err = ctypes.get_errno()
    if err in _UNSUPPORTED_ERRNOS:
        raise ExchangeUnsupported(err, os.strerror(err), str(a), None, str(b))
    raise OSError(err, os.strerror(err), str(a), None, str(b))


def fsync_dir(path: Path) -> None:
    """Flush a directory's entries to disk; best effort."""
    try:
        fd = os.open(path, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
    except OSError:
        return
    try:
        os.fsync(fd)
    except OSError:
        pass
    finally:
        os.close(fd)


def write_durable(path: Path, data: bytes, *, mtime_ns: int | None = None) -> None:
    """Write ``data`` to ``path`` through ``<name>.part`` with fsync and replace."""
    part = path.with_name(path.name + ".part")
    with open(part, "wb") as fh:
        fh.write(data)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(part, path)
    if mtime_ns is not None:
        os.utime(path, ns=(mtime_ns, mtime_ns))


def remove_tree(path: Path, *, stop: Callable[[], bool] | None = None) -> bool:
    """Remove a tree bottom-up without following symlinks.

    Returns False when ``stop()`` turned true between directories, True otherwise.
    """
    path = Path(path)
    if path.is_symlink():
        raise ValueError(f"refusing to remove a symlinked root: {path}")
    if not path.exists():
        return True
    for dirpath, dirnames, filenames in os.walk(path, topdown=False, followlinks=False):
        if stop is not None and stop():
            return False
        base = Path(dirpath)
        # os.walk lists symlinks to directories in dirnames; unlink them as files.
        for name in filenames:
            os.unlink(base / name)
        for name in dirnames:
            child = base / name
            if child.is_symlink():
                os.unlink(child)
            else:
                os.rmdir(child)
    os.rmdir(path)
    return True


_IOPRIO_SYSCALL = {"x86_64": 251, "aarch64": 30}
_IOPRIO_WHO_PROCESS = 1
_IOPRIO_CLASS_IDLE = 3


def set_low_priority() -> dict:
    """Nice 19 and idle I/O class; never raises."""
    out: dict = {}
    try:
        os.setpriority(os.PRIO_PROCESS, 0, 19)
        out["nice"] = os.getpriority(os.PRIO_PROCESS, 0)
    except Exception as exc:
        try:
            out["nice"] = os.getpriority(os.PRIO_PROCESS, 0)
        except Exception:
            out["nice"] = -1
        out["nice_error"] = str(exc)
    try:
        number = _IOPRIO_SYSCALL.get(platform.machine())
        if number is None:
            out["io_class"] = f"unchanged (no syscall number for {platform.machine()})"
        else:
            libc = ctypes.CDLL(None, use_errno=True)
            rc = libc.syscall(number, _IOPRIO_WHO_PROCESS, 0, _IOPRIO_CLASS_IDLE << 13)
            if rc == 0:
                out["io_class"] = "idle"
            else:
                err = ctypes.get_errno()
                out["io_class"] = f"unchanged ({os.strerror(err)})"
    except Exception as exc:
        out["io_class"] = f"unchanged ({exc})"
    return out
