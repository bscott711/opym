"""`opym-recompress-raw`: recompress raw OME-Zarr `p0` arrays in place (Blosc zstd).

Dry run unless `--apply`. Decision D01, "cli.py". Per-store logic is in `runner`, the output in `report`.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import os
import signal
import sys
import threading
from datetime import datetime, timezone
from pathlib import Path

from opym import discovery
from opym.recompress import busy, fsops, pause, report, runner
from opym.recompress.journal import Journal
from opym.recompress.once import LedgerError, OnceLedger

ONCE_LEDGER_ENV = "OPYM_ONCE_LEDGER"


def find_stores(paths) -> list[Path]:
    """Every raw store named by `paths`: a `*.ome.zarr` itself, or the stores of the leaves under a directory."""
    found: set[Path] = set()
    for path in map(Path, paths):
        if path.name.endswith(".ome.zarr"):
            found.add(path.resolve())
        elif path.is_dir():
            for leaf, kind in discovery.walk_leaf_datasets(path):
                if kind == discovery.KIND_ZARR_PRECROPPED:
                    found.update(
                        s.resolve() for s in discovery.find_channel_zarr_stores(leaf)
                    )
    return sorted(found)


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="opym-recompress-raw",
        description="Recompress raw OME-Zarr p0 arrays in place with Blosc zstd (dry run unless --apply).",
    )
    ap.add_argument(
        "paths", nargs="+", type=Path, help="a *.ome.zarr store or a directory to walk"
    )
    ap.add_argument(
        "--apply", action="store_true", help="change the stores (default: dry run)"
    )
    ap.add_argument(
        "--journal", type=Path, help="journal directory (required with --apply)"
    )
    ap.add_argument(
        "--once-ledger",
        type=Path,
        help=f"the once roll's ledger (default: ${ONCE_LEDGER_ENV})",
    )
    ap.add_argument("--no-once-ledger", action="store_true", help="read no once ledger")
    ap.add_argument(
        "--registry", type=Path, help="registry file (default: the production registry)"
    )
    ap.add_argument(
        "--threads", type=int, default=4, help="copy and verify threads, 1 to 16"
    )
    ap.add_argument(
        "--settle-seconds", type=float, help="settle window (default: the backfill's)"
    )
    ap.add_argument("--report", type=Path, help="write the JSON report here")
    ap.add_argument(
        "--limit", type=int, help="stop after N stores that were not skipped"
    )
    ap.add_argument(
        "--retry-failed",
        action="store_true",
        help="try stores whose journal says failed again",
    )
    ap.add_argument(
        "--examples", type=int, default=3, help="example paths per skip class"
    )
    return ap


class _Usage(Exception):
    """A usage error: exit 2, nothing done."""


def main(argv: list[str] | None = None) -> int:
    try:
        return _run(_parser().parse_args(argv))
    except _Usage as exc:
        print(f"opym-recompress-raw: error: {exc}", file=sys.stderr)
        return 2


def _run(args: argparse.Namespace) -> int:

    if not 1 <= args.threads <= 16:
        raise _Usage("--threads must be 1 to 16")
    if args.apply and args.journal is None:
        raise _Usage("--apply needs --journal DIR")
    if args.once_ledger is not None and args.no_once_ledger:
        raise _Usage("--once-ledger and --no-once-ledger exclude each other")
    ledger_path = args.once_ledger
    if (
        ledger_path is None
        and not args.no_once_ledger
        and os.environ.get(ONCE_LEDGER_ENV)
    ):
        ledger_path = Path(os.environ[ONCE_LEDGER_ENV])
    if ledger_path is None and not args.no_once_ledger:
        raise _Usage(
            f"give --once-ledger PATH (or set {ONCE_LEDGER_ENV}) or --no-once-ledger"
        )
    once = None
    if ledger_path is not None and not args.no_once_ledger:
        try:
            once = OnceLedger(ledger_path).reason
        except LedgerError as exc:
            raise _Usage(str(exc))

    stores = find_stores(args.paths)
    if not stores:
        print("no raw stores (*.ome.zarr) found", file=sys.stderr)
        return 2

    started = _now()
    priority = fsops.set_low_priority()
    print(f"priority: {priority}")
    if args.journal is None:
        journal = None
    elif args.apply:
        journal = Journal(args.journal)
    else:
        journal = Journal(args.journal, create=False) if args.journal.is_dir() else None
    opts = runner.Options(
        journal=journal,
        threads=args.threads,
        settle_s=args.settle_seconds,
        registry_path=args.registry,
        once=once,
        retry_failed=args.retry_failed,
    )
    pause_now = pause.pause_reason()
    if pause_now:
        print(f"pause: {pause_now}")

    stop = threading.Event()
    old_handlers = {}
    if args.apply:
        for sig in (signal.SIGINT, signal.SIGTERM):
            try:
                old_handlers[sig] = signal.signal(sig, lambda *_: stop.set())
            except ValueError:  # not the main thread
                pass

    results: list[report.StoreResult] = []
    worked = 0
    try:
        for store in stores:
            if stop.is_set() or (args.limit is not None and worked >= args.limit):
                break
            if args.apply:
                store_opts = dataclasses.replace(
                    opts,
                    gate=pause.make_gate(
                        stop=stop,
                        on_wait=lambda why: print(f"paused: {why}"),
                        on_poll=lambda store=store: busy.refresh_lock(
                            store, opts.owner
                        ),
                    ),
                )
                result = runner.process_store(store, store_opts)
            else:
                result, _plan = runner.inspect_store(store, opts)
            results.append(result)
            print(report.format_store(result), flush=True)
            if result.action != "skipped":
                worked += 1
            if result.action == "failed":
                break
    finally:
        for sig, handler in old_handlers.items():
            signal.signal(sig, handler)

    summary = report.summarize(results, examples=args.examples)
    print(report.format_summary(summary, apply=args.apply))
    if args.report is not None:
        doc = {
            "mode": "apply" if args.apply else "dry run",
            "paths": [str(p) for p in args.paths],
            "started_at": started,
            "finished_at": _now(),
            "priority": priority,
            "pause_reason": pause_now,
            "stores": [dataclasses.asdict(r) for r in results],
            "summary": summary,
        }
        fsops.write_durable(args.report, json.dumps(doc, indent=2).encode())
    return 1 if summary["failures"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
