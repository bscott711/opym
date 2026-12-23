"""Per-store runner of the in-place raw zarr recompress tool.

`Options` and `work_dir` are shared by every step; `inspect_store` is the read-only decision whether a
store would be recompressed, resumed or skipped (decision D01, "runner.py"). It writes nothing.
`process_store` runs the fresh path: copy and verify, swap, read back, remove the old `p0`.
"""

from __future__ import annotations

import os
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

from opym.recompress import busy, fsops, pause, reconcile
from opym.recompress.chunks import (
    ArrayPlan,
    Interrupted,
    Refused,
    plan_array,
    scan_array_dir,
)
from opym.recompress.copy import copy_array
from opym.recompress.journal import Journal, JournalError
from opym.recompress.report import StoreResult
from opym.recompress.verify import verify_array


def _no_fault(point: str) -> None:
    return None


@dataclass
class Options:
    journal: Journal | None
    threads: int = 4
    gate: Callable[[], bool] | None = None
    settle_s: float | None = None
    registry_path: Path | None = None
    once: Callable[[Path], str | None] | None = None
    retry_failed: bool = False
    owner: str = field(default_factory=busy.lock_owner)
    exchange: Callable[[Path, Path], None] = fsops.exchange
    fault: Callable[[str], None] = _no_fault
    removal_poll_s: float = 2.0


def work_dir(store: Path) -> Path:
    store = Path(store)
    return store.parent / f".{store.name}.recompress"


def _skip(store: Path, reason: str) -> tuple[StoreResult, None]:
    return StoreResult(str(store), "skipped", reason=reason), None


def inspect_store(store: Path, opts: Options) -> tuple[StoreResult, ArrayPlan | None]:
    """What a run would do with `store`; read-only. The plan is returned for a fresh recompress."""
    store = Path(store)
    p0 = store / "p0"
    try:
        record = opts.journal.read(store) if opts.journal is not None else None
    except JournalError as exc:
        return _skip(store, f"journal unreadable: {exc}")

    if store.is_symlink():
        return _skip(store, "unexpected layout: store is a symlink")
    if p0.is_symlink():
        return _skip(store, "unexpected layout: p0 is a symlink")
    if not p0.exists() and record is None:
        return _skip(store, "unexpected layout: no p0")
    if (store / ".zmetadata").exists():
        return _skip(store, "unexpected layout: consolidated metadata (.zmetadata)")

    state = record.get("state") if record else None
    if state == "done":
        return _skip(store, "already recompressed (journal)")
    if state == "failed" and not opts.retry_failed:
        return _skip(store, f"failed earlier: {record.get('error')}")

    step = reconcile.reconcile(store, record, work_dir(store))
    if step.kind == "unclear":
        return _skip(store, step.why)
    if step.kind != "fresh":
        result = StoreResult(
            str(store),
            "would resume",
            n_chunks=int(record.get("n_chunks") or 0),
            bytes_before=int(record.get("bytes_before") or 0),
            swap_method=record.get("swap_method"),
            state=state,
        )
        return result, None

    try:
        plan = plan_array(p0)
    except Refused as exc:
        return _skip(store, exc.reason)
    reason = busy.store_busy(
        store,
        settle_s=opts.settle_s,
        registry_path=opts.registry_path,
        own_lock=opts.owner,
    )
    if reason is None and opts.once is not None:
        reason = opts.once(store)
    if reason is not None:
        return _skip(store, reason)
    return (
        StoreResult(
            str(store),
            "would recompress",
            n_chunks=plan.n_chunks,
            bytes_before=plan.nbytes,
        ),
        plan,
    )


@dataclass
class _Run:
    """Where a process is in one store's sequence; decides which failure rule applies."""

    phase: str = (
        "pre"  # "pre" (before the swapping intent), "post" (until removing), "removing"
    )
    swap_method: str = "exchange"
    old_at: str | None = None


def _restore_mtimes(store: Path, mtimes: dict, *, p0: bool = True) -> list[str]:
    """Set the journaled mtimes back; returns the names ("store", "leaf") it was not allowed to set."""
    store = Path(store)
    if p0 and (store / "p0").exists():
        os.utime(store / "p0", ns=(mtimes["p0"], mtimes["p0"]))
    not_restored = []
    for name, path in (("store", store), ("leaf", store.parent)):
        try:
            os.utime(path, ns=(mtimes[name], mtimes[name]))
        except PermissionError:
            not_restored.append(name)
    return not_restored


def _store_gate(store: Path, opts: Options) -> Callable[[], bool]:
    def gate() -> bool:
        return (opts.gate is None or opts.gate()) and busy.refresh_lock(
            store, opts.owner
        )

    return gate


def _keepalive(store: Path, opts: Options) -> Callable[[], bool]:
    """Keeps the lock fresh and never pauses or stops: for steps that run while `p0` is absent."""

    def keep() -> bool:
        busy.refresh_lock(store, opts.owner)
        return True

    return keep


def _copy_verify(store: Path, opts: Options, plan: ArrayPlan, work: Path) -> dict:
    """Step 3: build `work/new`, verify it against `p0`, journal `verified`."""
    copy_array(plan, work / "new", threads=opts.threads, gate=_store_gate(store, opts))
    res = verify_array(
        store / "p0",
        work / "new",
        plan,
        threads=opts.threads,
        gate=_store_gate(store, opts),
    )
    opts.journal.write(
        store,
        "verified",
        digest=res.digest,
        bytes_after=res.bytes_out,
        n_chunks=res.n_chunks,
    )
    opts.fault("verified")
    return {
        "digest": res.digest,
        "bytes_after": res.bytes_out,
        "n_chunks": res.n_chunks,
    }


def _sync_parents(store: Path, work: Path) -> None:
    fsops.fsync_dir(store)
    fsops.fsync_dir(work)


def _swap(store: Path, opts: Options, work: Path, run: _Run) -> None:
    """Step 5: journal the intent, then exchange `p0` and `work/new` (or the rename pair)."""
    p0 = store / "p0"
    opts.journal.write(store, "swapping", swap_method="exchange")
    run.phase, run.swap_method = "post", "exchange"
    opts.fault("swapping")
    try:
        opts.exchange(p0, work / "new")
        run.old_at = "new"
    except fsops.ExchangeUnsupported:
        opts.journal.write(store, "swapping", note="rename pair", swap_method="pair")
        run.swap_method = "pair"
        opts.fault("pair-intent")
        os.rename(p0, work / "old")
        opts.fault("pair-mid")
        os.rename(work / "new", p0)
        run.old_at = "old"
    _sync_parents(store, work)
    opts.fault("exchanged")


def _read_back(
    store: Path, opts: Options, plan: ArrayPlan, work: Path, old_at: str
) -> None:
    """Step 6: the copy is at `p0`, the original is intact at `work/<old_at>`; journal `swapped`."""
    p0, old = store / "p0", work / old_at
    if reconcile.codec(p0) != "blosc":
        raise RuntimeError("read-back: p0 does not hold the compressed copy")
    n_chunks = len(scan_array_dir(p0, None)[0])
    if n_chunks != plan.n_chunks:
        raise RuntimeError(
            f"read-back: p0 has {n_chunks} chunks, expected {plan.n_chunks}"
        )
    if reconcile.codec(old) != "none":
        raise RuntimeError(f"read-back: work/{old_at} is not the uncompressed original")
    chunks, dirs, _extra = scan_array_dir(old, plan.chunk_nbytes)
    # the array directory's own mtime changes when it is moved (step 8 sets p0's back), so it is not compared
    if chunks != plan.chunks or dirs[1:] != plan.dirs[1:]:
        raise RuntimeError(
            f"read-back: work/{old_at} differs from the planned original"
        )
    opts.journal.write(store, "swapped", old_at=old_at)
    opts.fault("swapped")


def _remove_old(store: Path, opts: Options, work: Path, run: _Run) -> None:
    """Step 7: journal `removing`, remove the old `p0`, then the work directory."""
    old_at = run.old_at
    opts.journal.write(store, "removing", old_at=old_at)
    run.phase = "removing"
    opts.fault("removing")
    g = pause.throttled(_store_gate(store, opts), every_s=opts.removal_poll_s)
    if not fsops.remove_tree(work / old_at, stop=lambda: not g()):
        raise Interrupted("removal stopped")
    try:
        os.rmdir(work)
    except FileNotFoundError:
        pass
    opts.fault("removed")


def _finish(store: Path, opts: Options, mtimes: dict) -> None:
    """Step 8: mtimes back, lock released, journal `done`."""
    os.utime(store / "p0", ns=(mtimes["p0"], mtimes["p0"]))
    busy.release_lock(store, opts.owner)
    not_restored = _restore_mtimes(store, mtimes, p0=False)
    opts.journal.write(store, "done", mtimes_not_restored=not_restored)
    opts.fault("done")


class RestoreError(Exception):
    """The original cannot be proven back at `p0`; nothing is removed and `failed` is not journaled."""


def _restore(store: Path, opts: Options, work: Path, run: _Run, error: str) -> None:
    """Post-intent failure: put the original back at `p0`, and prove on disk that it is there."""
    p0 = store / "p0"
    opts.journal.write(
        store, "swapping", note=f"restoring: {error}", swap_method=run.swap_method
    )
    c = reconcile.codec(p0)
    if c == "missing" and p0.exists():
        raise RestoreError("cannot tell what p0 holds")
    if c == "blosc":
        if run.swap_method == "exchange":
            opts.exchange(p0, work / "new")
        else:
            os.rename(p0, work / "new")
    if not p0.exists():
        os.rename(work / "old", p0)
    _sync_parents(store, work)
    if reconcile.codec(p0) != "none" or (work / "old").exists():
        raise RestoreError("original not proven back at p0")


def _pre_intent_failure(
    store: Path, opts: Options, work: Path, mtimes: dict, error: str
) -> StoreResult:
    """Remove the copy (never the source), journal `failed`, release the lock, restore the mtimes."""
    if reconcile.codec(work / "new") == "none":
        raise RestoreError("work/new holds an uncompressed array")
    if reconcile.codec(store / "p0") != "none":
        raise RestoreError("original not proven at p0")
    fsops.remove_tree(work / "new")
    try:
        os.rmdir(work)
    except FileNotFoundError:
        pass
    opts.journal.write(store, "failed", error=error)
    busy.release_lock(store, opts.owner)
    _restore_mtimes(store, mtimes)
    return StoreResult(str(store), "failed", reason=error)


def _check_resume_remove(store: Path, record: dict) -> None:
    """Resume `remove`: `p0` must hold the complete copy before the old directory is touched."""
    p0 = store / "p0"
    if reconcile.codec(p0) != "blosc":
        raise RuntimeError("p0 does not hold the compressed copy")
    expected = record.get("n_chunks")
    n_chunks = len(scan_array_dir(p0, None)[0])
    if expected is not None and n_chunks != int(expected):
        raise RuntimeError(f"p0 has {n_chunks} chunks, expected {expected}")


def _finish_pair(store: Path, opts: Options, work: Path, run: _Run) -> None:
    """Resume `finish_pair`: `p0` is absent; verify the copy against the old directory, then rename it in."""
    run.phase, run.swap_method = "post", "pair"
    verify_array(
        work / "old", work / "new", threads=opts.threads, gate=_keepalive(store, opts)
    )
    os.rename(work / "new", store / "p0")
    run.old_at = "old"
    opts.fault("exchanged")
    _sync_parents(store, work)


def process_store(store: Path, opts: Options) -> StoreResult:
    """Recompress one store in place, or finish an interrupted one; see decision D01, "runner.py"."""
    store = Path(store)
    result, plan = inspect_store(store, opts)
    if result.action == "skipped":
        return result

    work = work_dir(store)
    record = opts.journal.read(store)
    step = reconcile.reconcile(store, record, work)
    if step.kind == "fresh":
        mtimes = (record or {}).get("mtimes") or {
            "leaf": store.parent.stat().st_mtime_ns,
            "store": store.stat().st_mtime_ns,
            "p0": (store / "p0").stat().st_mtime_ns,
        }
    else:
        reason = busy._lock_reason(store, time.time(), opts.owner)
        if reason is not None:
            return StoreResult(str(store), "skipped", reason=reason)
        mtimes = record["mtimes"]
    run = _Run(swap_method=(record or {}).get("swap_method") or "exchange")
    info = dict(record or {})
    verified = False  # this call itself verified the copy against the original
    busy.take_lock(store, opts.owner)
    try:
        if step.kind in ("fresh", "copy"):
            if plan is None:
                plan = plan_array(store / "p0")
            opts.journal.write(
                store,
                "copying",
                work_dir=str(work),
                mtimes=mtimes,
                n_chunks=plan.n_chunks,
                bytes_before=plan.nbytes,
            )
            opts.fault("copying")
            info = {
                "n_chunks": plan.n_chunks,
                "bytes_before": plan.nbytes,
                **_copy_verify(store, opts, plan, work),
            }
            verified = True
            reason = busy.store_busy(
                store,
                own_lock=opts.owner,
                settle_s=0.0,
                registry_path=opts.registry_path,
            )
            if reason is None and opts.once is not None:
                reason = opts.once(store)
            if reason is not None:
                busy.release_lock(store, opts.owner)
                _restore_mtimes(store, mtimes)
                return StoreResult(
                    str(store),
                    "skipped",
                    reason=f"became busy before the swap: {reason}",
                )
            _swap(store, opts, work, run)
        elif step.kind == "finish_pair":
            _finish_pair(store, opts, work, run)
            verified = True
        elif step.kind == "after_swap":
            run.phase, run.old_at = "post", step.old_at
            if not verified:
                verify_array(
                    work / run.old_at,
                    store / "p0",
                    threads=opts.threads,
                    gate=_store_gate(store, opts),
                )
                verified = True
        if step.kind == "remove":
            run.phase, run.old_at = "removing", step.old_at
            _check_resume_remove(store, record)
        else:
            if step.kind not in ("fresh", "copy"):
                plan = plan_array(
                    work / run.old_at
                )  # the old directory is the original: re-plan it
            _read_back(store, opts, plan, work, run.old_at)
        _remove_old(store, opts, work, run)
        _finish(store, opts, mtimes)
    except Interrupted:
        busy.release_lock(store, opts.owner)
        _restore_mtimes(store, mtimes)
        return StoreResult(
            str(store),
            "interrupted",
            n_chunks=int(info.get("n_chunks") or 0),
            bytes_before=int(info.get("bytes_before") or 0),
        )
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}" if not str(exc) else str(exc)
        if run.phase == "removing":
            busy.release_lock(store, opts.owner)
            return StoreResult(
                str(store),
                "failed",
                reason=f"removal not finished: {error}; rerun to finish",
            )
        try:
            if run.phase == "post":
                _restore(store, opts, work, run, error)
            return _pre_intent_failure(store, opts, work, mtimes, error)
        except Exception as restore_exc:
            busy.release_lock(store, opts.owner)
            return StoreResult(
                str(store),
                "failed",
                reason=f"restore failed: {restore_exc}; rerun to reconcile",
            )
    return StoreResult(
        str(store),
        "recompressed",
        n_chunks=int(info.get("n_chunks") or 0),
        bytes_before=int(info.get("bytes_before") or 0),
        bytes_after=info.get("bytes_after"),
        swap_method=run.swap_method,
        state="done",
    )
