"""Read-only view of the once roll's ledger: is a raw store free of the roll?

The once roll (bioimaging `backfill/once_roll.py`) keeps a SQLite ledger with one
`datasets` row per dataset; `raw_stores` is a JSON list of absolute store paths.
opym cannot import bioimaging, so this reads the file directly, never writing it.
"""

from __future__ import annotations

import json
import os
import sqlite3
from pathlib import Path

from opym.registry import connect_ro

FREE_STATES = frozenset({"done", "hold_old", "skipped"})


class LedgerError(Exception):
    """The ledger is missing or cannot be read."""


class OnceLedger:
    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        if not self.path.exists():
            raise LedgerError(f"once ledger not found: {self.path}")

    def _rows(self) -> list[tuple[str, str, str | None]]:
        try:
            with connect_ro(self.path) as conn:
                if conn is None:
                    raise LedgerError(f"once ledger not found: {self.path}")
                cur = conn.execute(
                    "SELECT key, state, raw_stores FROM datasets ORDER BY key"
                )
                return [(r["key"], r["state"], r["raw_stores"]) for r in cur.fetchall()]
        except sqlite3.Error as exc:
            raise LedgerError(f"cannot read once ledger {self.path}: {exc}") from exc

    def reason(self, store: Path) -> str | None:
        """None when every ledger row naming `store` is in a free state; else why not."""
        wanted = {str(store), os.path.realpath(store)}
        found = False
        for _key, state, raw_stores in self._rows():
            if not raw_stores:
                continue
            try:
                stores = json.loads(raw_stores)
            except (TypeError, ValueError):
                continue
            if not isinstance(stores, list) or wanted.isdisjoint(
                s for s in stores if isinstance(s, str)
            ):
                continue
            found = True
            if state not in FREE_STATES:
                return f"once roll: {state}"
        return None if found else "not yet seen by the once roll"
