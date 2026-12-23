"""Per-store result of the raw recompress tool and the roll summary.

Shared by the runner (which builds `StoreResult`) and the CLI (which prints and saves them).
Skips are facts of one run: they are counted by class and shown with example paths.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

ACTIONS = (
    "would recompress",
    "would resume",
    "recompressed",
    "skipped",
    "failed",
    "interrupted",
)
# The actions whose stores count towards the byte and chunk sums.
COUNTED = ("would recompress", "would resume", "recompressed")

_KEEP_PREFIXES = ("once roll: ", "unexpected layout: ")
_TB = 1e12


@dataclass
class StoreResult:
    store: str
    action: str
    reason: str | None = None
    n_chunks: int = 0
    bytes_before: int = 0
    bytes_after: int | None = None
    swap_method: str | None = None
    state: str | None = None


def _cut(text: str) -> str:
    """The text before the first " (" or ": "."""
    ends = [i for i in (text.find(" ("), text.find(": ")) if i >= 0]
    return text[: min(ends)] if ends else text


def class_of(reason: str) -> str:
    for prefix in _KEEP_PREFIXES:
        if reason.startswith(prefix):
            return prefix + _cut(reason[len(prefix) :])
    return _cut(reason)


def summarize(results: Iterable[StoreResult], *, examples: int = 3) -> dict:
    stores = 0
    by_action: dict[str, int] = {}
    bytes_before = 0
    bytes_after = 0
    n_chunks = 0
    skips: dict[str, dict] = {}
    failures: list[dict] = []
    for r in results:
        stores += 1
        by_action[r.action] = by_action.get(r.action, 0) + 1
        if r.action in COUNTED:
            bytes_before += r.bytes_before
            bytes_after += r.bytes_after or 0
            n_chunks += r.n_chunks
        if r.action == "skipped":
            entry = skips.setdefault(
                class_of(r.reason or "no reason given"), {"count": 0, "examples": []}
            )
            entry["count"] += 1
            if len(entry["examples"]) < examples:
                entry["examples"].append(r.store)
        elif r.action == "failed":
            failures.append({"store": r.store, "reason": r.reason or ""})
    return {
        "stores": stores,
        "by_action": by_action,
        "bytes_before": bytes_before,
        "bytes_after": bytes_after,
        "n_chunks": n_chunks,
        "skips": skips,
        "failures": failures,
    }


def format_store(result: StoreResult) -> str:
    if result.action in COUNTED:
        detail = f"{result.action}: {result.n_chunks} chunk files, {result.bytes_before} bytes"
        if result.bytes_after is not None:
            detail += f" -> {result.bytes_after} bytes"
        if result.swap_method:
            detail += f" (swap by {result.swap_method})"
        if result.state:
            detail += f" [from {result.state}]"
    else:
        detail = result.action
        if result.reason:
            detail += f": {result.reason}"
    return f"{result.store}\n    {detail}"


def format_summary(summary: dict, *, apply: bool) -> str:
    lines = [f"{summary['stores']} store(s)"]
    for action, count in summary["by_action"].items():
        lines.append(f"{action}: {count}")
    lines.append(
        f"bytes before: {summary['bytes_before']} ({summary['bytes_before'] / _TB:.2f} TB)"
    )
    if apply:
        lines.append(
            f"bytes after: {summary['bytes_after']} ({summary['bytes_after'] / _TB:.2f} TB)"
        )
    lines.append(f"chunk files: {summary['n_chunks']}")
    for name, entry in sorted(
        summary["skips"].items(), key=lambda kv: (-kv[1]["count"], kv[0])
    ):
        lines.append(f"skip: {name}: {entry['count']}")
        lines.extend(f"    {path}" for path in entry["examples"])
    for failure in summary["failures"]:
        lines.append(f"failed: {failure['store']}: {failure['reason']}")
    lines.append("applied" if apply else "dry run; --apply to write")
    return "\n".join(lines)
