# Ruff style: Compliant
"""The napari front end: a dock widget that nudges one channel against another and
runs the automatic estimate.

`attach(viewer, store, layers)` is the entry point (argus-desktop's napari opener and
`opym-align show` call it): `layers` maps channel index to the napari layer showing
it; `show_layers` builds simple ones. Nothing is written until Save (or Export, which
saves first), so the arrows only move the moving layer's `translate`, and the
estimate only proposes a shift.

Not a light module: qtpy is imported at the top; napari and dask only inside the
functions that need them.
"""

from __future__ import annotations

import os

import numpy as np
from qtpy.QtCore import Qt
from qtpy.QtGui import QKeySequence
from qtpy.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QProgressBar,
    QPushButton,
    QShortcut,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from . import sidecar
from .model import AXES, AlignModel
from .store import Store

STEP_PRESETS_UM = (0.5, 1.0, 2.0)


class AlignWidget(QWidget):
    def __init__(
        self, viewer, store: Store, layers: dict, model: AlignModel | None = None
    ):
        super().__init__()
        self.viewer, self.store, self.layers = viewer, store, layers
        self.model = model or AlignModel(store, on_change=self._changed)
        self.model.on_change = self._changed
        self._base = {
            c: np.array(layer.translate, dtype=float) for c, layer in layers.items()
        }
        self._worker = None
        self._pending = None  # (channel result, estimate) waiting for "Apply anyway"
        self._build()
        self._load_existing()
        self._changed()

    # --- layout -----------------------------------------------------------------
    def _build(self) -> None:
        box = QVBoxLayout(self)
        labels = self.store.labels

        g = QGroupBox("Channels")
        gl = QGridLayout(g)
        self.ref_combo, self.mov_combo = QComboBox(), QComboBox()
        for combo in (self.ref_combo, self.mov_combo):
            combo.addItems(labels)
        self.ref_combo.setCurrentIndex(self.model.reference)
        self.mov_combo.setCurrentIndex(self.model.moving)
        gl.addWidget(QLabel("Reference"), 0, 0)
        gl.addWidget(self.ref_combo, 0, 1)
        gl.addWidget(QLabel("Channel to move"), 1, 0)
        gl.addWidget(self.mov_combo, 1, 1)
        self.ref_combo.currentIndexChanged.connect(self._channels_changed)
        self.mov_combo.currentIndexChanged.connect(self._channels_changed)
        box.addWidget(g)

        g = QGroupBox("Manual")
        gl = QGridLayout(g)
        self.step = QDoubleSpinBox()
        self.step.setDecimals(3)
        self.step.setRange(0.001, 100.0)
        self.step.setSingleStep(0.05)
        self.step.setSuffix(" µm per click")
        self.step.setValue(self.model.step_um)
        self.step.valueChanged.connect(self._step_changed)
        self.step_vox = QLabel()
        gl.addWidget(self.step, 0, 0, 1, 3)
        gl.addWidget(self.step_vox, 0, 3, 1, 2)
        presets = QHBoxLayout()
        b = QPushButton("1 voxel")
        b.clicked.connect(lambda: self.step.setValue(float(self.store.voxel_um(0)[0])))
        presets.addWidget(b)
        for um in STEP_PRESETS_UM:
            b = QPushButton(f"{um:g} µm")
            b.clicked.connect(lambda _=False, um=um: self.step.setValue(um))
            presets.addWidget(b)
        gl.addLayout(presets, 1, 0, 1, 5)
        self.arrows = {}
        # y grows downward on the screen
        rows = (("x", "◀", "▶", 2), ("y", "▲", "▼", 3), ("z", "Z −", "Z +", 4))
        for axis, minus, plus, row in rows:
            gl.addWidget(QLabel(f"{axis.upper()}"), row, 0)
            for col, (sign, text) in ((1, (-1, minus)), (2, (+1, plus))):
                b = QPushButton(text)
                b.setToolTip(f"{axis.upper()} {'+' if sign > 0 else '−'} one step")
                b.clicked.connect(
                    lambda _=False, a=axis, s=sign: self.model.nudge(a, s)
                )
                self.arrows[(axis, sign)] = b
                gl.addWidget(b, row, col)
        keys = (
            ("Left", "x", -1),
            ("Right", "x", +1),
            ("Up", "y", -1),
            ("Down", "y", +1),
            ("PgUp", "z", -1),
            ("PgDown", "z", +1),
        )
        self._shortcuts = []
        for key, axis, sign in keys:
            sc = QShortcut(QKeySequence(key), self)
            sc.setContext(Qt.WidgetWithChildrenShortcut)
            sc.activated.connect(lambda a=axis, s=sign: self.model.nudge(a, s))
            self._shortcuts.append(sc)
        self.readout = QLabel()
        self.readout.setTextInteractionFlags(Qt.TextSelectableByMouse)
        gl.addWidget(self.readout, 5, 0, 1, 5)
        reset = QPushButton("Reset to zero")
        reset.clicked.connect(self.model.reset)
        gl.addWidget(reset, 6, 0, 1, 5)
        box.addWidget(g)

        g = QGroupBox("Automatic (translation)")
        gl = QGridLayout(g)
        self.axis_boxes = {}
        for i, a in enumerate(AXES):
            cb = QCheckBox(a.upper())
            cb.setChecked(True)
            self.axis_boxes[a] = cb
            gl.addWidget(cb, 0, i)
        self.n_t = QSpinBox()
        self.n_t.setRange(1, max(1, self.store.n_t))
        self.n_t.setValue(min(3, self.store.n_t))
        self.n_t.setSuffix(" timepoints")
        gl.addWidget(self.n_t, 0, 3)
        self.est_btn = QPushButton("Estimate")
        self.est_btn.clicked.connect(self._estimate)
        gl.addWidget(self.est_btn, 1, 0, 1, 4)
        self.progress = QProgressBar()
        self.progress.setVisible(False)
        gl.addWidget(self.progress, 2, 0, 1, 4)
        self.est_label = QLabel("")
        self.est_label.setWordWrap(True)
        gl.addWidget(self.est_label, 3, 0, 1, 4)
        self.force_btn = QPushButton("Apply anyway")
        self.force_btn.setVisible(False)
        self.force_btn.clicked.connect(self._apply_pending)
        gl.addWidget(self.force_btn, 4, 0, 1, 4)
        box.addWidget(g)

        self.save_btn = QPushButton("Save alignment")
        self.save_btn.clicked.connect(self._save)
        box.addWidget(self.save_btn)
        self.export_btn = QPushButton("Export aligned copy")
        self.export_btn.clicked.connect(self._export)
        self.snap = QCheckBox("Whole voxels only (no interpolation)")
        self.snap.setToolTip(
            "Round the shift to whole voxels so the copy is an exact shifted copy, "
            "not interpolated"
        )
        box.addWidget(self.snap)
        self.export_btn.setToolTip(
            "Writes a new OME-Zarr with the shift applied; the source store is never "
            "changed"
        )
        box.addWidget(self.export_btn)
        self.status = QLabel("")
        self.status.setWordWrap(True)
        box.addWidget(self.status)
        box.addStretch(1)

    # --- state to layers --------------------------------------------------------
    def _changed(self) -> None:
        for c, layer in self.layers.items():
            t = self._base[c].copy()
            t[-3:] += self.model.shift_for(c)
            layer.translate = t
        s, v = self.model.shift_um, self.model.shift_vox
        self.readout.setText(
            "Shift of "
            + self.store.labels[self.model.moving]
            + "\n"
            + "  ".join(
                f"{a.upper()} {s[i]:+.3f} µm ({v[i]:+.1f} vox)"
                for i, a in enumerate(AXES)
            )
        )
        self.step_vox.setText(
            f"= {self.model.step_um / self.store.voxel_um(0)[0]:.2f} vox"
        )

    def _step_changed(self, value: float) -> None:
        self.model.set_step_um(value)
        self._changed()

    def _channels_changed(self) -> None:
        r, m = self.ref_combo.currentIndex(), self.mov_combo.currentIndex()
        if r == m:  # keep the two apart: move the other combo to the other channel
            other = next(c for c in range(self.store.n_c) if c != r)
            for combo, own in ((self.mov_combo, m), (self.ref_combo, r)):
                if combo is self.sender():
                    continue
                combo.blockSignals(True)
                combo.setCurrentIndex(other if own == r else own)
                combo.blockSignals(False)
            r, m = self.ref_combo.currentIndex(), self.mov_combo.currentIndex()
        self.model.set_channels(r, m)
        self._pending = None
        self.est_label.setText("")
        self.force_btn.setVisible(False)

    def _load_existing(self) -> None:
        try:
            found = sidecar.locate(self.store.path)
            record = sidecar.read_alignment(found[0]) if found else None
            if record is not None:
                self.model.load_alignment(record)
                for combo, val in (
                    (self.ref_combo, self.model.reference),
                    (self.mov_combo, self.model.moving),
                ):
                    combo.blockSignals(True)
                    combo.setCurrentIndex(val)
                    combo.blockSignals(False)
                what = (
                    "your private alignment (only you see it)"
                    if found[1] == "private"
                    else "the saved alignment"
                )
                self.status.setText(
                    f"Loaded {what} ({record.get('method')}, "
                    f"{record.get('created') or 'undated'})."
                )
        except sidecar.AlignmentError as e:
            self.status.setText(f"Saved alignment ignored: {e}")

    # --- automatic --------------------------------------------------------------
    def _estimate(self) -> None:
        axes = tuple(a for a, cb in self.axis_boxes.items() if cb.isChecked())
        if not axes:
            self.est_label.setText("Tick at least one axis.")
            return
        from napari.qt.threading import thread_worker

        ref, mov, n = self.model.reference, self.model.moving, self.n_t.value()
        model = self.model

        @thread_worker(start_thread=False, ignore_errors=True)
        def run():
            # backend None: $OPYM_REGISTER_BACKEND, else "auto" (torch on a usable
            # GPU, numpy otherwise: the napari runtime has no torch)
            return (ref, mov, model.estimate(axes=axes, timepoints=n, backend=None))

        self.est_btn.setEnabled(False)
        self.progress.setVisible(True)
        self.progress.setRange(0, 0)  # busy: the estimate reports when done
        self.est_label.setText("Estimating…")
        self._worker = run()
        self._worker.returned.connect(self._estimated)
        self._worker.errored.connect(self._estimate_failed)
        self._worker.start()

    def _estimate_failed(self, err) -> None:
        self.est_btn.setEnabled(True)
        self.progress.setVisible(False)
        self.est_label.setText(f"Estimate failed: {err}")

    def _estimated(self, result) -> None:
        ref, mov, est = result
        self.est_btn.setEnabled(True)
        self.progress.setVisible(False)
        if (ref, mov) != (self.model.reference, self.model.moving):
            self.est_label.setText("")  # the channels changed meanwhile: stale
            return
        ch = next((c for c in est.channels if c.channel == mov), None)
        if ch is None:
            self.est_label.setText("The estimate has no result for this channel.")
            return
        s = np.asarray(ch.shift_um, dtype=float)
        v = s / np.asarray(self.store.voxel_um(0), dtype=float)
        text = (
            "  ".join(
                f"{a.upper()} {s[i]:+.3f} µm ({v[i]:+.1f} vox)"
                for i, a in enumerate(AXES)
            )
            + f"\nagreement of the channels {ch.ncc_before:.2f} → {ch.ncc_after:.2f}"
            + f"; spread over timepoints {np.round(ch.spread_um, 2).tolist()} µm"
        )
        if ch.reliable:
            self._pending = None
            self.force_btn.setVisible(False)
            self.model.apply_estimate(est)
            self.est_label.setText(text + "\nApplied (not saved yet).")
        else:
            self._pending = est
            self.force_btn.setVisible(True)
            why = "; ".join(ch.reasons)
            self.est_label.setText(
                text + "\nThe channels do not agree better after this shift, so it was "
                "NOT applied." + (f" ({why})" if why else "")
            )

    def _apply_pending(self) -> None:
        if self._pending is not None:
            self.model.apply_estimate(self._pending)
            self.est_label.setText(
                self.est_label.text().replace(
                    "NOT applied.", "applied on your request (not saved yet)."
                )
            )
            self._pending = None
            self.force_btn.setVisible(False)

    # --- save -------------------------------------------------------------------
    def _save(self) -> None:
        try:
            path = self.model.save()
            if sidecar.is_private(path):
                folder = os.path.dirname(sidecar.sidecar_path(self.store.path))
                self.status.setText(
                    f"Saved privately for you at {path}. Other people will not see "
                    f"it; ask for write access to {folder} to share it."
                )
            else:
                self.status.setText(f"Saved {path}")
        except sidecar.AlignmentError as e:
            self.status.setText(f"Not saved: {e}")

    def _export(self) -> None:
        from napari.qt.threading import thread_worker

        from .export import ExportError, default_out_path, export_steps

        self._save()
        record, store = self.model.to_alignment(), self.store
        out = default_out_path(store)
        snap = self.snap.isChecked()

        @thread_worker(start_thread=False, ignore_errors=True)
        def run():
            yield from export_steps(store, record, out, snap=snap)
            return out

        def failed(err):
            self.export_btn.setEnabled(True)
            self.progress.setVisible(False)
            self.status.setText(
                f"Export failed: {err}"
                if isinstance(err, ExportError)
                else f"Export failed: {err!r}"
            )

        def finished(path):
            self.export_btn.setEnabled(True)
            self.progress.setVisible(False)
            self.status.setText(f"Aligned copy written: {path}")

        def stepped(step):
            self.progress.setRange(0, step[1])
            self.progress.setValue(step[0])

        self.export_btn.setEnabled(False)
        self.progress.setVisible(True)
        self.progress.setRange(0, 0)
        self.status.setText(f"Writing {out} …")
        self._worker = run()
        self._worker.yielded.connect(stepped)
        self._worker.returned.connect(finished)
        self._worker.errored.connect(failed)
        self._worker.start()


def attach(viewer, store: Store, layers: dict, area: str = "right") -> AlignWidget:
    w = AlignWidget(viewer, store, layers)
    viewer.window.add_dock_widget(w, name="Align channels", area=area)
    return w


def _colormap(hex_color: str):
    from napari.utils.colormaps import Colormap

    rgb = (
        [int(hex_color[i : i + 2], 16) / 255 for i in (0, 2, 4)]
        if len(hex_color) == 6
        else [1, 1, 1]
    )
    return Colormap([[0, 0, 0], rgb], name=f"#{hex_color}")


def show_layers(viewer, store: Store, level: int | None = None) -> dict:
    """One additive layer per channel at one level (lazy), contrast a ramp from the
    10th percentile to the maximum of timepoint 0. The argus-desktop opener has its
    own, richer layers; this is for `opym-align show`."""
    import dask.array as da

    level = store.level_for_voxels(16 * 2**20) if level is None else level
    layers = {}
    for c, (label, color) in enumerate(store.channels):
        t0 = store.volume(level, 0, c)
        lo, hi = float(np.percentile(t0, 10)), float(t0.max())
        arr = da.from_zarr(store.arrays[level])
        idx = tuple(c if n == "c" else slice(None) for n in store.names)
        layers[c] = viewer.add_image(
            arr[idx],
            name=label,
            colormap=_colormap(color),
            blending="additive",
            scale=store.voxel_um(level),
            contrast_limits=(lo, max(hi, lo + 1)),
        )
    return layers
