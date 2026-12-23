"""Pure decision: a journal record and the disk give the next step of a store.

Reads only ``.zarray`` files and directory existence; never writes, never lists
chunks. The runner executes the step; a resume never removes anything on disk
state alone (see decision D01, "reconcile.py").
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

KINDS = ("fresh", "copy", "finish_pair", "after_swap", "remove", "done", "unclear")


@dataclass(frozen=True)
class Step:
    kind: str
    old_at: str | None = None
    why: str = ""


def codec(directory: Path) -> str:
    """``"none"``, ``"blosc"`` or ``"missing"`` from ``<directory>/.zarray``."""
    try:
        doc = json.loads((Path(directory) / ".zarray").read_bytes())
    except (OSError, ValueError):
        return "missing"
    if not isinstance(doc, dict) or "compressor" not in doc:
        return "missing"
    return "none" if doc["compressor"] is None else "blosc"


def _unclear(why: str) -> Step:
    return Step("unclear", why=why)


def reconcile(store: Path, record: dict | None, work: Path) -> Step:
    store = Path(store)
    work = Path(work)
    if record is None:
        if not work.exists():
            return Step("fresh")
        return _unclear("work directory without a journal record")

    state = record.get("state")
    if state == "done":
        return Step("done")
    if state == "failed":
        if not work.exists():
            return Step("fresh")
        return _unclear("failed record with a work directory")

    p0 = codec(store / "p0")
    new = codec(work / "new")
    old = codec(work / "old")

    if state in ("copying", "verified"):
        if p0 == "none":
            return Step("copy")
        return _unclear(f"{state} record but p0 is {p0}")

    if state == "swapping":
        method = record.get("swap_method")
        if method == "exchange":
            if p0 == "blosc" and new == "none":
                return Step("after_swap", old_at="new")
            if p0 == "none" and new == "blosc":
                return Step("copy")
            return _unclear(f"exchange intent but p0 is {p0} and work/new is {new}")
        if method == "pair":
            old_dir = (work / "old").exists()
            new_dir = (work / "new").exists()
            if p0 == "none" and new == "blosc" and not old_dir:
                return Step("copy")
            if (
                p0 == "missing"
                and not (store / "p0").exists()
                and old == "none"
                and new == "blosc"
            ):
                return Step("finish_pair")
            if p0 == "blosc" and old == "none" and not new_dir:
                return Step("after_swap", old_at="old")
            return _unclear(
                f"pair intent but p0 is {p0}, work/old is {old} and work/new is {new}"
            )
        return _unclear(f"swapping record with swap_method {method!r}")

    if state == "swapped":
        old_at = record.get("old_at")
        if old_at not in ("new", "old"):
            return _unclear(f"swapped record with old_at {old_at!r}")
        held = new if old_at == "new" else old
        if p0 == "blosc" and held == "none":
            return Step("after_swap", old_at=old_at)
        return _unclear(f"swapped record but p0 is {p0} and work/{old_at} is {held}")

    if state == "removing":
        old_at = record.get("old_at")
        if old_at not in ("new", "old"):
            return _unclear(f"removing record with old_at {old_at!r}")
        if p0 == "blosc":
            return Step("remove", old_at=old_at)
        return _unclear(f"removing record but p0 is {p0}")

    return _unclear(f"unknown journal state {state!r}")
