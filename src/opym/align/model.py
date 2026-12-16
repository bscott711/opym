# Ruff style: Compliant
"""The state behind the aligner widget, with no Qt or napari: which channel is the
reference, the shift of every other channel, the nudge step. The widget draws it and
calls these methods; tests call them directly.

Shifts are in micrometres (z, y, x), ADDED to a channel's positions (see
`opym.align`). The reference never moves, and changing it drops the shifts made
against the old one. Saving goes through `opym.align.sidecar` (a manual save: beside
the store if writable, else the private per-user file). Estimating goes through
`opym.register.estimate_store` (imported inside `estimate`, so this module needs
numpy only; numpy backend on a machine without torch).
"""

from __future__ import annotations

import numpy as np

from . import sidecar
from .store import Store

AXES = ("z", "y", "x")


class AlignModel:
    def __init__(
        self,
        store: Store,
        reference: int = 0,
        moving: int | None = None,
        on_change=None,
    ):
        if store.n_c < 2:
            raise ValueError("alignment needs a store with at least two channels")
        self.store = store
        self.reference = reference
        self.moving = (1 if reference == 0 else 0) if moving is None else moving
        # channel -> (z, y, x) micrometres; missing means zero
        self.shifts: dict[int, np.ndarray] = {}
        self.step_um = float(store.voxel_um(0)[0])  # one voxel to start with
        self.method = sidecar.METHOD_MANUAL
        self.estimate_result = None  # the StoreEstimate of the last estimate
        self.estimate_channel = None  # its ChannelResult for `moving`
        self.on_change = on_change or (lambda: None)

    # --- shifts -----------------------------------------------------------------
    def shift_for(self, channel: int) -> np.ndarray:
        if channel == self.reference:
            return np.zeros(3)
        return self.shifts.get(channel, np.zeros(3)).copy()

    @property
    def shift_um(self) -> np.ndarray:
        return self.shift_for(self.moving)

    @property
    def shift_vox(self) -> np.ndarray:
        return self.shift_um / np.asarray(self.store.voxel_um(0), dtype=float)

    def _drop_estimate(self) -> None:
        self.estimate_result = self.estimate_channel = None

    def set_shift(self, shift_um, method: str | None = None) -> None:
        self.shifts[self.moving] = np.asarray(shift_um, dtype=float).copy()
        if method is not None:
            self.method = method
        self.on_change()

    def nudge(self, axis: str, sign: int) -> None:
        """Move the moving channel one step along an axis ('z', 'y' or 'x'); sign is
        +1 or -1."""
        s = self.shift_um
        s[AXES.index(axis)] += sign * self.step_um
        self.set_shift(s, sidecar.METHOD_MANUAL)
        self._drop_estimate()

    def reset(self) -> None:
        self.set_shift(np.zeros(3), sidecar.METHOD_MANUAL)
        self._drop_estimate()

    def set_step_um(self, step_um: float) -> None:
        if not step_um > 0:
            raise ValueError("step must be positive")
        self.step_um = float(step_um)

    def set_channels(self, reference: int, moving: int) -> None:
        if reference == moving:
            raise ValueError("reference and channel to move must differ")
        if reference != self.reference:
            self.shifts.clear()  # shifts are relative to the reference
        self.reference, self.moving = reference, moving
        self._drop_estimate()
        self.on_change()

    # --- the automatic estimate -------------------------------------------------
    def estimate(
        self,
        *,
        axes=AXES,
        timepoints: int = 3,
        level: int | None = None,
        backend: str | None = "auto",
        device: str | None = None,
    ):
        """Estimate the shift of the moving channel onto the reference
        (`opym.register.estimate_store`). Returns the `StoreEstimate`; its channel
        entry for `moving` says whether it is reliable. Nothing is applied: call
        `apply_estimate` (the widget does so only for a reliable result, or when the
        user forces it)."""
        from opym.register import estimate_store

        return estimate_store(
            self.store.path,
            reference=self.reference,
            moving=[self.moving],
            timepoints=timepoints,
            level=level,
            axes=tuple(axes),
            backend=backend,
            device=device,
        )

    def apply_estimate(self, est) -> None:
        """Take the `moving` channel's shift from a `StoreEstimate` (method
        `phase_xcorr`)."""
        ch = next((c for c in est.channels if c.channel == self.moving), None)
        if ch is None:
            raise ValueError(f"the estimate has no channel {self.moving}")
        self.estimate_result, self.estimate_channel = est, ch
        self.set_shift(ch.shift_um, sidecar.METHOD_AUTO)

    # --- the sidecar ------------------------------------------------------------
    def to_alignment(self) -> dict:
        """The sidecar record of the current state (all non-reference channels)."""
        auto = self.method == sidecar.METHOD_AUTO and self.estimate_channel is not None
        est, ch = self.estimate_result, self.estimate_channel
        return sidecar.make_record(
            store=self.store.path,
            shape_zyx=self.store.shape_zyx(0),
            voxel_um=self.store.voxel_um(0),
            reference=self.reference,
            reference_label=self.store.labels[self.reference],
            moving=[
                (c, self.store.labels[c], self.shift_for(c))
                for c in range(self.store.n_c)
                if c != self.reference
            ],
            method=self.method,
            axes_used=est.axes if auto else AXES,
            timepoints_used=ch.timepoints_used if auto else (),
            confidence=ch.ncc_after if auto else None,
            spread_um=ch.spread_um if auto else None,
        )

    def load_alignment(self, record: dict) -> None:
        sidecar.check_matches(record, self.store.shape_zyx(0), self.store.voxel_um(0))
        by_channel = sidecar.shift_um_by_channel(record)
        self.reference = int(record["reference"])
        self.shifts = {c: np.array(v, dtype=float) for c, v in by_channel.items()}
        if self.moving == self.reference:
            self.moving = next(iter(by_channel), self.moving)
        self.method = record.get("method", sidecar.METHOD_MANUAL)
        self._drop_estimate()
        self.on_change()

    def save(self) -> str:
        """Write the sidecar (`sidecar.save_manual`); returns the path."""
        return str(sidecar.save_manual(self.store.path, self.to_alignment()))
