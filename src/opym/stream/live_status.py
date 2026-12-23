# Ruff style: Compliant
"""The live lane's hand-off files and names, as consumers read them.

What the live lane (`opym.stream.live`, `opym.stream.live_zarr`) writes for
viewers, the live QC service and the backfill, without the lane's own imports
(light: stdlib only). Consumers import these instead of re-typing the strings.

- `live_latest.json` in the jobs dir points viewers and CORE's live QC at the
  newest session (`LIVE_LATEST_KEYS`, `read_live_latest`).
- `.live_status.json` in a session's DSR directory tells the backfill whether
  the lane is still running (`read_live_status`, `live_status_is_fresh`).
- `T<tttt>_C<c>.npy` view buffers in the RAM-disk store (`buffer_name`).
- QC: `<leaf>/qc/qc_latest.json` (receiver pointer), `live_qc.jsonl` (CORE's
  verdict log) and `rawproj/` (raw-projection sidecars, `opym.stream.qcproj`:
  `RAWPROJ_DIR`, `sidecar_name`, `FORMAT_VERSION`; the fields CORE's
  `RawProjections` reads are listed in that module's docstring). Read-only
  readers: `read_qc_latest` (the latest verdict) and `read_qc_tail` (the last
  N log verdicts), both returning `QCVerdict`; `qc_dir_for_leaf` locates the dir.
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass
from pathlib import Path

from opym.stream.qcproj import FORMAT_VERSION as QCPROJ_FORMAT_VERSION
from opym.stream.qcproj import RAWPROJ_DIR, sidecar_name

__all__ = [
    "HEARTBEAT_S",
    "LIVE_LATEST_KEYS",
    "LIVE_LATEST_NAME",
    "LIVE_LATEST_ZARR_KEYS",
    "LIVE_STATUS_NAME",
    "LIVE_STATUS_STALE_S",
    "QCPROJ_FORMAT_VERSION",
    "QC_DIR",
    "QC_LATEST_NAME",
    "QC_LOG_NAME",
    "QC_TAIL_BLOCK",
    "QC_VERDICTS",
    "QC_VERDICT_STAGES",
    "RAWPROJ_DIR",
    "QCVerdict",
    "buffer_name",
    "live_status_is_fresh",
    "parse_buffer_name",
    "qc_dir_for_leaf",
    "qc_verdict_from_record",
    "read_live_latest",
    "read_live_status",
    "read_qc_latest",
    "read_qc_tail",
    "sidecar_name",
]

LIVE_STATUS_NAME = ".live_status.json"
LIVE_LATEST_NAME = "live_latest.json"
QC_LATEST_NAME = "qc_latest.json"
QC_LOG_NAME = "live_qc.jsonl"
QC_DIR = "qc"
# The verdicts CORE's live QC writes, and the stages whose records carry one
# (`session` records do not).
QC_VERDICTS = ("ok", "warn", "act", "no_cell")
QC_VERDICT_STAGES = ("raw", "dsr")
# Bytes per backward read of the verdict log.
QC_TAIL_BLOCK = 65536
# A "running" status older than this is treated as abandoned (receiver
# crashed): the backfill then reprocesses the dataset in batch.
LIVE_STATUS_STALE_S = 300.0
HEARTBEAT_S = 30.0

# The keys every `live_latest.json` carries (TIFF lane and zarr lane).
LIVE_LATEST_KEYS = (
    "session_id",
    "base_name",
    "store",
    "dsr_dir",
    "started_at",
    "qc_dir",
    "num_timepoints",
    "n_channels",
    "channel_labels",
    "z_step_um",
)
# The zarr lane adds the RAM-disk store and its buffers ("store" is then the
# archive store).
LIVE_LATEST_ZARR_KEYS = (*LIVE_LATEST_KEYS, "view_store", "buffers_dir")


def read_live_latest(path: Path | str) -> dict | None:
    """The pointer record at `path` (the file, or the jobs dir holding
    `live_latest.json`), or None if missing or unreadable."""
    path = Path(path)
    if path.is_dir():
        path = path / LIVE_LATEST_NAME
    try:
        rec = json.loads(path.read_text())
    except (OSError, ValueError):
        return None
    return rec if isinstance(rec, dict) else None


def read_live_status(dsr_dir: Path | str) -> dict | None:
    try:
        return json.loads((Path(dsr_dir) / LIVE_STATUS_NAME).read_text())
    except (OSError, ValueError):
        return None


def live_status_is_fresh(status: dict, now: float | None = None) -> bool:
    now = time.time() if now is None else now
    return now - float(status.get("updated_at", 0)) <= LIVE_STATUS_STALE_S


def buffer_name(t: int, c: int) -> str:
    """A (t, c) view buffer's file name (naparym-live reads the same)."""
    return f"T{t:04d}_C{c}.npy"


def parse_buffer_name(name: str) -> tuple[int, int] | None:
    if not (name.startswith("T") and name.endswith(".npy") and "_C" in name):
        return None
    try:
        t, c = name[1:-4].split("_C")
        return int(t), int(c)
    except ValueError:
        return None


def qc_dir_for_leaf(leaf: Path | str) -> Path:
    """Where a dataset's live QC output is: `<leaf>/qc`, with the output mirror
    honoured (`resolve_output_base`). Never creates anything."""
    from opym.utils import resolve_output_base  # numpy: keep the top level light

    return resolve_output_base(Path(leaf)) / QC_DIR


@dataclass(frozen=True)
class QCVerdict:
    """One live QC verdict. `time` is the mtime of `qc_latest.json` when read
    from it; None for a log record (the writer records no wall-clock time)."""

    verdict: str
    flags: tuple[str, ...]
    advice: tuple[str, ...]
    t: int | None
    seq: int | None
    stage: str
    session_id: str | None
    base_name: str | None
    time: float | None


def _int_or_none(v: object) -> int | None:
    return v if isinstance(v, int) and not isinstance(v, bool) else None


def _str_or_none(v: object) -> str | None:
    return v if isinstance(v, str) else None


def qc_verdict_from_record(rec: object, time: float | None = None) -> QCVerdict | None:
    """The verdict in a QC record, or None if `rec` is not a raw/dsr verdict
    record. Unknown keys are ignored. Never raises."""
    if not isinstance(rec, dict):
        return None
    stage = rec.get("stage")
    verdict = rec.get("verdict")
    if stage not in QC_VERDICT_STAGES or not isinstance(verdict, str) or not verdict:
        return None
    flags = rec.get("flags")
    advice = rec.get("advice")
    return QCVerdict(
        verdict=verdict,
        flags=tuple(f for f in flags if isinstance(f, str))
        if isinstance(flags, list)
        else (),
        advice=tuple(
            a["text"]
            for a in advice
            if isinstance(a, dict) and isinstance(a.get("text"), str) and a["text"]
        )
        if isinstance(advice, list)
        else (),
        t=_int_or_none(rec.get("t")),
        seq=_int_or_none(rec.get("seq")),
        stage=stage,
        session_id=_str_or_none(rec.get("session_id")),
        base_name=_str_or_none(rec.get("base_name")),
        time=time,
    )


def read_qc_latest(qc_dir: Path | str) -> QCVerdict | None:
    """The latest verdict in `<qc_dir>/qc_latest.json`, or None if missing,
    unreadable or not a verdict record. An old file is not None: its `time`
    is its mtime and the caller owns any age rule. Never raises, never writes."""
    try:
        with open(Path(qc_dir) / QC_LATEST_NAME, "rb") as f:
            mtime = os.fstat(f.fileno()).st_mtime
            rec = json.loads(f.read().decode("utf-8"))
    except (OSError, ValueError):
        return None
    return qc_verdict_from_record(rec, mtime)


def _verdict_from_line(line: bytes) -> QCVerdict | None:
    try:
        return qc_verdict_from_record(json.loads(line.decode("utf-8")))
    except ValueError:
        return None


def read_qc_tail(qc_dir: Path | str, n: int = 50) -> list[QCVerdict]:
    """The last `n` verdict records of `<qc_dir>/live_qc.jsonl`, oldest first.

    Reads blocks backwards from the end and stops once `n` are found, so a
    large log is not read whole. Only complete lines count (bytes after the
    last newline are still being written); lines that are not JSON or not
    verdict records are skipped. Never raises, never writes."""
    if n <= 0:
        return []
    found: list[QCVerdict] = []  # newest first
    try:
        with open(Path(qc_dir) / QC_LOG_NAME, "rb") as f:
            pos = f.seek(0, os.SEEK_END)
            # Drop the line being written: start at the last newline.
            carry = b""  # a block-leading partial line, still unparsed
            started = False  # past the unterminated tail
            while pos > 0 and len(found) < n:
                step = min(QC_TAIL_BLOCK, pos)
                pos -= step
                f.seek(pos)
                data = f.read(step) + carry
                if not started:
                    cut = data.rfind(b"\n")
                    if cut < 0:
                        carry = data
                        continue
                    data = data[: cut + 1]
                    started = True
                lines = data.split(b"\n")
                # lines[0] may be partial unless at the file start; the others
                # are complete (the carry ends where the later block began).
                carry = b"" if pos == 0 else lines[0]
                body = lines[1:] if pos > 0 else lines
                for line in reversed(body):
                    if not line.strip():
                        continue
                    v = _verdict_from_line(line)
                    if v is not None:
                        found.append(v)
                        if len(found) >= n:
                            break
    except OSError:
        return []
    found.reverse()
    return found
