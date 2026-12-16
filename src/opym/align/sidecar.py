# Ruff style: Compliant
"""The alignment sidecar: the one file every viewer reads to line up a store's channels.

`<folder of the store>/<stem>.align.json` for a store `<stem>.ome.zarr`: a sibling next
to the data, never inside the store. That is the shared alignment every viewer reads
first. When the folder cannot be written, a manual save (`save_manual`) writes a private
per-user file instead,
`${XDG_DATA_HOME:-~/.local/share}/chanalign/alignments/<stem>-<h>.align.json` with
`h = sha256(realpath(store))[:12]` (the directory keeps its old name: deployed readers
compute it); a reader uses it only when no shared file exists and its `store` field is
this store. If neither place is writable, saving is an error that names both.

The records are plain dicts of schema version 1 (`RECORD_KEYS`, version first); the
shifts are in micrometres (z, y, x), ADDED to the channel's positions (see
`opym.align`). Light: stdlib and numpy only.

Who writes what: `write_alignment` is `opym-register --apply` (beside only, never
replaces a manual file without `force`); `save_manual` is the aligner widget (beside
if writable, else private, replaces anything: the user chose it).
"""

from __future__ import annotations

import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np

SCHEMA_VERSION = 1
METHOD_AUTO = "phase_xcorr"
METHOD_MANUAL = "manual"
MODEL = "translation"

# The key set and order of the sidecar.
RECORD_KEYS = (
    "version",
    "store",
    "shape_zyx",
    "voxel_um",
    "reference",
    "reference_label",
    "moving",
    "method",
    "model",
    "axes_used",
    "timepoints_used",
    "confidence",
    "spread_um",
    "created",
    "tool_version",
)
_REQUIRED_KEYS = RECORD_KEYS[:7]

PRIVATE_SUBDIR = ("chanalign", "alignments")  # kept: deployed readers compute it
VOXEL_RTOL = 1e-3  # a store matches its sidecar when the voxel sizes agree this closely


class AlignmentError(ValueError):
    """A sidecar that cannot be read, or must not be written."""


def tool_version() -> str:
    try:
        from importlib.metadata import version

        return f"opym {version('opym')}"
    except Exception:
        return "opym unknown"


def _now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S%z")


# --- where the file is -----------------------------------------------------------


def _stem(real_path: str) -> str:
    name = os.path.basename(real_path.rstrip("/"))
    for suffix in (".ome.zarr", ".zarr"):
        if name.endswith(suffix):
            return name[: -len(suffix)]
    return name


def sidecar_path(store) -> Path:
    """`<folder of the store>/<stem>.align.json`, stem = the store's name without
    `.ome.zarr` / `.zarr` (the shared file every viewer reads)."""
    real = os.path.realpath(store)
    return Path(os.path.dirname(real)) / f"{_stem(real)}.align.json"


def private_dir() -> Path:
    """`${XDG_DATA_HOME:-~/.local/share}/chanalign/alignments`."""
    base = os.environ.get("XDG_DATA_HOME") or os.path.join(
        os.path.expanduser("~"), ".local", "share"
    )
    return Path(base).joinpath(*PRIVATE_SUBDIR)


def private_sidecar_path(store) -> Path:
    """The per-user file of this store: `<stem>-<first 12 hex of sha256(realpath)>
    .align.json` under `private_dir()`."""
    real = os.path.realpath(store)
    h = hashlib.sha256(real.encode()).hexdigest()[:12]
    return private_dir() / f"{_stem(real)}-{h}.align.json"


def is_private(path) -> bool:
    """True when `path` is a per-user private sidecar (as `save_manual` or `locate`
    return it)."""
    return Path(path).parent == private_dir()


def locate(store, *, private: bool = True) -> tuple[Path, str] | None:
    """(path, "shared" | "private") of the sidecar to use, or None.

    The shared file beside the data wins. The private file counts only when
    `private` and it records this store's real path (a same-named store elsewhere is
    ignored); an unreadable private file is returned so that `read_alignment`
    reports it instead of hiding it."""
    beside = sidecar_path(store)
    if beside.is_file():
        return beside, "shared"
    if not private:
        return None
    mine = private_sidecar_path(store)
    if not mine.is_file():
        return None
    try:
        with open(mine, encoding="utf-8") as f:
            recorded = json.load(f).get("store")
    except (OSError, ValueError, AttributeError):
        return mine, "private"
    return (mine, "private") if recorded == os.path.realpath(store) else None


# --- read ------------------------------------------------------------------------


def read_alignment(path) -> dict:
    """The sidecar at `path` as a dict. Raises `AlignmentError` when the file is
    unreadable, is not schema version 1, lacks a required key, or has a malformed
    `moving` list (unknown extra keys are fine). Key order and
    float precision are the file's (a file from the manual aligner, with `version`
    last and unrounded shifts, reads the same)."""
    try:
        with open(path, encoding="utf-8") as f:
            rec = json.load(f)
    except (OSError, ValueError) as e:
        raise AlignmentError(f"{path}: unreadable alignment file ({e})") from e
    if not isinstance(rec, dict) or rec.get("version") != SCHEMA_VERSION:
        got = rec.get("version") if isinstance(rec, dict) else rec
        raise AlignmentError(
            f"{path}: alignment file version {got!r}, expected {SCHEMA_VERSION}"
        )
    missing = [k for k in _REQUIRED_KEYS if k not in rec]
    if missing:
        raise AlignmentError(f"{path}: alignment file lacks {', '.join(missing)}")
    _check_moving(path, rec["moving"])
    return rec


def _is_number(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def _check_moving(path, moving) -> None:
    """Raise `AlignmentError` unless `moving` is a list of objects, each with an int
    `channel` and a `shift_um` of three numbers (what `shift_um_by_channel` reads)."""
    ok = isinstance(moving, list) and all(
        isinstance(m, dict)
        and isinstance(m.get("channel"), int)
        and not isinstance(m.get("channel"), bool)
        and isinstance(m.get("shift_um"), list)
        and len(m["shift_um"]) == 3
        and all(_is_number(v) for v in m["shift_um"])
        for m in moving
    )
    if not ok:
        raise AlignmentError(
            f"{path}: alignment file has a malformed `moving` (a list of "
            f"{{channel: int, shift_um: [z, y, x]}} is required)"
        )


def check_matches(record: dict, shape_zyx, voxel_um) -> None:
    """Raise `AlignmentError` when the record was made for a differently shaped
    store: level-0 shape unequal, or voxel size off by more than `VOXEL_RTOL`."""
    rec_shape = tuple(int(n) for n in record["shape_zyx"])
    rec_vox = np.asarray(record["voxel_um"], dtype=float)
    ok = rec_shape == tuple(int(n) for n in shape_zyx)
    ok = (
        ok
        and rec_vox.shape == (3,)
        and np.allclose(rec_vox, np.asarray(voxel_um, dtype=float), rtol=VOXEL_RTOL)
    )
    if not ok:
        raise AlignmentError(
            f"alignment is for shape {rec_shape} / voxel {tuple(rec_vox.tolist())}, "
            f"this store is {tuple(int(n) for n in shape_zyx)} / "
            f"{tuple(float(v) for v in voxel_um)}"
        )


def load_for_store(
    store, shape_zyx=None, voxel_um=None, *, private: bool = True
) -> dict | None:
    """The store's alignment record, or None when there is none.

    Looks beside the store, then (with `private`) at the per-user file recorded for
    this very store (`locate`). With `shape_zyx` and `voxel_um` given the record is
    checked against them (`check_matches`). Raises `AlignmentError` for an unreadable
    file or a mismatch."""
    found = locate(store, private=private)
    if found is None:
        return None
    rec = read_alignment(found[0])
    if shape_zyx is not None and voxel_um is not None:
        check_matches(rec, shape_zyx, voxel_um)
    return rec


def shift_um_by_channel(record: dict) -> dict[int, tuple[float, float, float]]:
    """{channel: (z, y, x) micrometres} of the record's moving channels (a channel
    not listed, and the reference, are not in it: their shift is zero)."""
    return {
        int(m["channel"]): tuple(float(v) for v in m["shift_um"])
        for m in record["moving"]
    }


# --- build -----------------------------------------------------------------------


def make_record(
    *,
    store,
    shape_zyx,
    voxel_um,
    reference: int,
    reference_label: str,
    moving,
    method: str = METHOD_MANUAL,
    axes_used=("z", "y", "x"),
    timepoints_used=(),
    confidence: float | None = None,
    spread_um=None,
    created: str | None = None,
    tool: str | None = None,
) -> dict:
    """The schema-1 sidecar dict, keys in `RECORD_KEYS` order.

    `moving` is an iterable of `(channel, label, shift_um)`; `store` is stored as its
    real path. Shifts, `confidence` and `spread_um` are rounded to 4 decimals."""
    return {
        "version": SCHEMA_VERSION,
        "store": os.path.realpath(store),
        "shape_zyx": [int(n) for n in shape_zyx],
        "voxel_um": [float(v) for v in voxel_um],
        "reference": int(reference),
        "reference_label": str(reference_label),
        "moving": [
            {
                "channel": int(c),
                "label": str(label),
                "shift_um": [round(float(v), 4) for v in shift],
            }
            for c, label, shift in moving
        ],
        "method": method,
        "model": MODEL,
        "axes_used": [str(a) for a in axes_used],
        "timepoints_used": sorted({int(t) for t in timepoints_used}),
        "confidence": None if confidence is None else round(float(confidence), 4),
        "spread_um": (
            None if spread_um is None else [round(float(v), 4) for v in spread_um]
        ),
        "created": created or _now(),
        "tool_version": tool or tool_version(),
    }


# --- write -----------------------------------------------------------------------


def _check_version(record: dict) -> None:
    if record.get("version") != SCHEMA_VERSION:
        raise AlignmentError(f"record version {record.get('version')!r}, expected 1")


def _write_atomic(path: Path, payload: dict, *, mkdir: bool = False) -> None:
    """`payload` as JSON in `path` through a temporary file and `os.replace`; the
    temporary file is removed when anything fails."""
    tmp = path.with_name(path.name + f".tmp{os.getpid()}")
    try:
        if mkdir:
            path.parent.mkdir(parents=True, exist_ok=True)
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
        os.replace(tmp, path)
    except OSError as e:
        tmp.unlink(missing_ok=True)
        raise AlignmentError(f"cannot write {path}: {e}") from e
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def _replace_blocker(path: Path) -> str | None:
    """Why the sidecar at `path` must not be replaced without `--force` (made by hand,
    or unreadable), or None when it may be written."""
    if not path.exists():
        return None
    try:
        existing = read_alignment(path)
    except AlignmentError as e:
        return f"{e}; not replaced (use --force)"
    if existing.get("method") == METHOD_MANUAL:
        return f"{path} was made by hand (method manual); not replaced (use --force)"
    return None


def write_alignment(store, record: dict, *, force: bool = False) -> Path:
    """Write `record` as the sidecar of `store`, atomically (a temporary file, then
    `os.replace`), and return its path.

    An existing sidecar made by hand (`method: "manual"`), or one that cannot be
    read, is never replaced unless `force`; an earlier automatic one is. Writes beside
    the store only (no per-user fallback): an unwritable folder is an
    `AlignmentError`.
    """
    _check_version(record)
    path = sidecar_path(store)
    if not force:
        why = _replace_blocker(path)
        if why:
            raise AlignmentError(why)
    _write_atomic(path, record)
    return path


def _is_writable(beside: Path) -> bool:
    return os.access(beside.parent, os.W_OK) and (
        not beside.exists() or os.access(beside, os.W_OK)
    )


def writable_path(store) -> Path:
    """Where `save_manual` writes: beside the store when that is writable, else the
    private per-user file.

    Raises `AlignmentError` when a shared alignment exists that you cannot replace (a
    private file would be hidden behind it), or when neither place can be written."""
    beside = sidecar_path(store)
    if _is_writable(beside):
        return beside
    folder = beside.parent
    if beside.exists():
        raise AlignmentError(
            f"cannot save the alignment: a shared alignment already exists at "
            f"{beside} and you cannot replace it (a private copy would be hidden "
            f"behind it). Ask the owner of {folder} for write access."
        )
    private = private_sidecar_path(store)
    try:
        private.parent.mkdir(parents=True, exist_ok=True)
        ok = os.access(private.parent, os.W_OK) and (
            not private.exists() or os.access(private, os.W_OK)
        )
        why = "it is not writable"
    except OSError as e:
        ok, why = False, str(e)
    if not ok:
        raise AlignmentError(
            f"cannot save the alignment: you do not have write access to {folder}, "
            f"and your private folder {private.parent} cannot be used either "
            f"({why}). Ask for write access to {folder}."
        )
    return private


def save_manual(store, record: dict) -> Path:
    """Write `record` (an explicit user save) to `writable_path(store)`: beside the
    store if that is writable, else the private file (see `is_private`). Replaces
    any sidecar there, atomically, keys in `RECORD_KEYS` order; returns the path."""
    _check_version(record)
    path = writable_path(store)
    ordered = {k: record[k] for k in RECORD_KEYS if k in record}
    ordered.update({k: v for k, v in record.items() if k not in ordered})
    _write_atomic(path, ordered, mkdir=True)
    return path
