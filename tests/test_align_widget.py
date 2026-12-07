# Ruff style: Compliant
"""The napari alignment dock (`opym.align.widget`), driven through its buttons.

Needs napari, qtpy and pytest-qt, and OpenGL: run through `tests/run_gui_tests.sh`
(Xvfb with software GL). Skipped where napari is absent. Every test isolates
XDG_DATA_HOME, and the estimate runs on the numpy backend (no CUDA context on the
shared GPUs).
"""

from __future__ import annotations

import os

import numpy as np
import pytest

from align_synth import blobs, field, write_store

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("napari")
pytest.importorskip("pytestqt")

from opym import register  # noqa: E402
from opym.align import sidecar  # noqa: E402
from opym.align.export import default_out_path  # noqa: E402
from opym.align.shift import shift_volume  # noqa: E402
from opym.align.store import Store  # noqa: E402
from opym.align.widget import AlignWidget, attach, show_layers  # noqa: E402

VOX = (0.2, 0.2, 0.2)
SHAPE = (48, 96, 96)


@pytest.fixture(autouse=True)
def _private_home(tmp_path_factory, monkeypatch):
    """Never touch the real ~/.local/share: every test gets its own XDG_DATA_HOME;
    the estimate is numpy (the widget passes backend None, so the env decides)."""
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path_factory.mktemp("xdg")))
    monkeypatch.setenv(register.BACKEND_ENV, "numpy")


@pytest.fixture
def make_widget(tmp_path, qtbot):
    import napari

    viewers = []

    def make(true_shift=(-2, 1, 0), unrelated=None, sidecar_text=None):
        """`unrelated`: None (the moving channel is a shifted copy), "field",
        "puncta" (channelaligner's pair: 60 blobs, seeds 1 and 9) or "puncta10"
        (40 blobs, seeds 10 and 11): an independent second channel of that kind.
        `sidecar_text`: written as the shared sidecar before the dock opens."""
        if unrelated == "field":
            ref, mov = field(SHAPE, seed=10), field(SHAPE, seed=11)
        elif unrelated == "puncta":
            ref, mov = blobs(SHAPE, n=60, seed=1), blobs(SHAPE, n=60, seed=9)
        elif unrelated == "puncta10":
            ref, mov = blobs(SHAPE, seed=10), blobs(SHAPE, seed=11)
        else:
            ref = blobs(SHAPE, n=60, seed=1)
            mov = shift_volume(ref, true_shift)
        p = write_store(str(tmp_path / "Cell_dsr.ome.zarr"), [ref, mov], VOX, levels=2)
        v = napari.Viewer(show=False)
        viewers.append(v)
        store = Store.open(p)
        if sidecar_text is not None:
            sidecar.sidecar_path(p).write_text(sidecar_text)
        w = AlignWidget(v, store, show_layers(v, store, level=0))
        qtbot.addWidget(w)
        return w, v, p

    yield make
    for v in viewers:
        v.close()


def _estimate_done(w, qtbot, text):
    qtbot.waitUntil(
        lambda: w.est_btn.isEnabled() and text in w.est_label.text(), timeout=60000
    )


def _estimate_finished(w, qtbot):
    qtbot.waitUntil(
        lambda: w.est_btn.isEnabled() and "Estimating" not in w.est_label.text(),
        timeout=60000,
    )


def test_arrow_clicks_move_only_the_moving_layer_by_exactly_one_step(make_widget):
    w, v, _ = make_widget()
    mov, ref = v.layers[1], v.layers[0]
    base = np.array(mov.translate)
    w.step.setValue(0.5)
    w.arrows[("x", +1)].click()
    w.arrows[("x", +1)].click()
    w.arrows[("z", -1)].click()
    w.arrows[("y", +1)].click()
    assert (
        np.allclose((mov.translate - base)[-3:], [-0.5, 0.5, 1.0])
        and mov.translate[0] == base[0]
    )
    assert np.allclose(ref.translate, 0)
    # plain text: some fonts lack arrow glyphs
    assert w.arrows[("z", 1)].text() == "Z +" and w.arrows[("z", -1)].text() == "Z −"
    assert "X +1.000 µm" in w.readout.text() and "Z -0.500" in w.readout.text()
    w.step.setValue(0.2)
    assert "= 1.00 vox" in w.step_vox.text()
    w.model.reset()
    assert np.allclose(mov.translate, base)


def test_changing_the_moving_channel_moves_the_other_layer(make_widget):
    w, v, _ = make_widget()
    w.arrows[("z", +1)].click()
    # now 0 is the one to move: the reference flips so the two stay apart
    w.mov_combo.setCurrentIndex(0)
    assert w.model.moving == 0 and w.model.reference == 1
    assert np.allclose(v.layers[1].translate, 0)  # a new reference drops the old shifts


def test_save_writes_the_sidecar_and_a_second_widget_loads_it(make_widget):
    w, _v, p = make_widget()
    w.step.setValue(1.0)
    w.arrows[("z", +1)].click()
    w.save_btn.click()
    assert sidecar.locate(p) is not None and "Saved" in w.status.text()
    w2, v2, _ = make_widget()
    assert (
        np.allclose(v2.layers[1].translate[-3:], [1.0, 0, 0])
        and "Loaded" in w2.status.text()
    )


@pytest.mark.skipif(os.geteuid() == 0, reason="root ignores file permissions")
def test_save_into_a_read_only_data_folder_is_private_and_says_so(
    make_widget, tmp_path
):
    w, _v, p = make_widget()
    w.step.setValue(1.0)
    w.arrows[("z", +1)].click()
    tmp_path.chmod(0o555)
    try:
        w.save_btn.click()
    finally:
        tmp_path.chmod(0o755)
    priv = sidecar.private_sidecar_path(p)
    text = w.status.text()
    assert priv.is_file() and not (tmp_path / "Cell_dsr.align.json").exists()
    assert (
        f"Saved privately for you at {priv}" in text
        and "will not see it" in text
        and str(tmp_path) in text
    )
    w2, v2, _ = (
        make_widget()
    )  # a second widget on the same store finds the private file
    assert (
        np.allclose(v2.layers[1].translate[-3:], [1.0, 0, 0])
        and "private alignment" in w2.status.text()
    )


def test_estimate_applies_a_reliable_shift_and_holds_back_an_unreliable_one(
    make_widget, qtbot
):
    w, v, _ = make_widget(true_shift=(-2, 1, 0))
    for cb in w.axis_boxes.values():
        cb.setChecked(True)
    w.est_btn.click()
    _estimate_done(w, qtbot, "Applied")
    assert np.allclose(w.model.shift_um / VOX, (2, -1, 0), atol=0.4)
    assert np.allclose(v.layers[1].translate[-3:], w.model.shift_um)
    assert not w.force_btn.isVisible()


@pytest.mark.parametrize("unrelated", ["puncta", "field"])
def test_unrelated_channels_are_not_applied_until_forced(make_widget, qtbot, unrelated):
    w, v, _ = make_widget(unrelated=unrelated)
    w.show()
    w.est_btn.click()
    _estimate_done(w, qtbot, "NOT applied")
    assert not w.model.shift_um.any() and np.allclose(v.layers[1].translate, 0)
    assert w.force_btn.isVisible()
    w.force_btn.click()
    assert w.model.method == "phase_xcorr"


@pytest.mark.xfail(
    strict=True,
    reason=(
        "opym's estimator gates accept two unrelated sparse-puncta channels as "
        "reliable (shift (-9.45, 11.1, 20.25) voxels, ncc_after 0.42, level 0), "
        "which "
        "channelaligner's estimator refused; the gates are out of scope for the "
        "widget port, this keeps the gap visible"
    ),
)
def test_unrelated_sparse_blob_channels_are_not_applied(make_widget, qtbot):
    w, v, _ = make_widget(unrelated="puncta10")
    w.est_btn.click()
    _estimate_finished(w, qtbot)
    assert "NOT applied" in w.est_label.text()
    assert not w.model.shift_um.any() and np.allclose(v.layers[1].translate, 0)


@pytest.mark.parametrize(
    "moving", ['[{"channel": 1, "label": "b"}]', "null"], ids=["no-shift", "null"]
)
def test_a_malformed_saved_alignment_is_ignored_not_fatal(make_widget, moving):
    import json

    from opym.testing.align import GOLDEN_ALIGNMENT

    rec = dict(GOLDEN_ALIGNMENT, moving=json.loads(moving))
    w, v, _ = make_widget(sidecar_text=json.dumps(rec))
    assert "Saved alignment ignored" in w.status.text()
    assert not w.model.shift_um.any() and np.allclose(v.layers[1].translate, 0)


def test_the_widget_never_writes_a_sidecar_unless_save_is_pressed(
    make_widget, qtbot, tmp_path
):
    w, _v, p = make_widget(true_shift=(-2, 1, 0))
    w.est_btn.click()
    _estimate_done(w, qtbot, "Applied")
    w.step.setValue(0.4)
    w.arrows[("z", +1)].click()
    w.arrows[("x", -1)].click()
    assert not sidecar.sidecar_path(p).exists()
    assert not sidecar.private_sidecar_path(p).exists()
    assert not sidecar.private_dir().exists()
    assert not list(tmp_path.glob("*.align.json"))
    assert sidecar.locate(p) is None
    w.save_btn.click()
    assert sidecar.sidecar_path(p).is_file() and "Saved" in w.status.text()


def test_export_button_writes_the_aligned_copy_and_reports_it(make_widget, qtbot):
    w, _v, p = make_widget(true_shift=(-2, 1, 0))
    w.step.setValue(0.4)
    w.arrows[("z", +1)].click()
    w.snap.setChecked(True)
    w.export_btn.click()
    qtbot.waitUntil(
        lambda: w.export_btn.isEnabled() and "written" in w.status.text(),
        timeout=60000,
    )
    out = default_out_path(Store.open(p))
    assert out.endswith("Cell_dsr_aligned.ome.zarr")
    new = Store.open(out)
    assert np.array_equal(
        new.volume(0, 0, 1), shift_volume(Store.open(p).volume(0, 0, 1), (2, 0, 0))
    )
    w.export_btn.click()  # a second export would overwrite: refused, source untouched
    qtbot.waitUntil(
        lambda: w.export_btn.isEnabled() and "already exists" in w.status.text(),
        timeout=60000,
    )


def test_attach_docks_the_widget_in_the_viewer(make_widget):
    w, v, p = make_widget()
    store = Store.open(p)
    docked = attach(v, store, show_layers(v, store, level=0))
    assert isinstance(docked, AlignWidget)
    assert "Align channels" in v.window.dock_widgets
