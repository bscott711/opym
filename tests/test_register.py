"""opym.register: the channel-shift estimator, the sidecar and `opym-register`.

Everything is synthetic and lives in `tmp_path`. A pair is cut from one LARGER
smoothed random-blob field: the reference is a window of the field, the moving
volume the same window of the field moved by the NEGATIVE of the true shift
(`scipy.ndimage.shift`, order 3), so ADDING the estimate (the `scipy.ndimage.shift`
/ napari translate convention) recovers it. The field is not periodic and its content
is cut at the window edges, so circular wrap-around cannot flatter phase correlation.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from opym import register
from opym.testing.align import GOLDEN_ALIGNMENT, golden_alignment

# A recovered shift must be within this many voxels of the injected one on every
# axis. The estimator is one unwindowed 3-D phase correlation plus one residual pass
# after a whole-voxel pre-shift. Measured over the cases below, the largest error is
# 0.35 voxel (0.30 before the background gained its robust-sd margin), on the
# 32 x 64 x 64 volume (z is its shortest axis, so the edge content cut at the window
# pulls hardest there); 0.05 and 0.10 on the other two sizes. Every case has an axis
# shifted by more than 2 * TOL_VOX (see `test_every_case_is_a_real_test`), so an
# estimator returning zero fails.
TOL_VOX = 0.35
SHAPE = (48, 96, 96)
PAD = 16  # voxels of field kept around the window on every side (> any shift tested)


def field(shape, seed=0, sigma=2.0) -> np.ndarray:
    from scipy import ndimage

    rng = np.random.default_rng(seed)
    f = ndimage.gaussian_filter(rng.random(shape), sigma)
    return ((f - f.min()) / (f.max() - f.min())) ** 4 * 1000.0


def pair(shape=SHAPE, true_shift=(0.0, 0.0, 0.0), seed=0, pad=PAD):
    """(ref, mov): the same window of a larger field and of the field moved by
    -true_shift."""
    from scipy import ndimage

    big = field(tuple(n + 2 * pad for n in shape), seed)
    moved = ndimage.shift(
        big, -np.asarray(true_shift, dtype=float), order=3, mode="nearest"
    )
    win = tuple(slice(pad, pad + n) for n in shape)
    return big[win], moved[win]


def blobs(shape=SHAPE, seed=0) -> np.ndarray:
    return pair(shape, seed=seed)[0]


def assert_recovers(estimator, ref, mov, true_shift, tol=TOL_VOX):
    got = np.asarray(estimator(ref, mov).shift_vox, dtype=float)
    err = np.abs(got - np.asarray(true_shift, dtype=float)).max()
    # the estimate is on a 1/20 voxel grid in float32: an error of exactly `tol` is
    # 0.35000000596, so the bound carries a rounding epsilon (not a looser tolerance)
    assert err <= tol + 1e-6, f"estimated {got}, injected {true_shift}, error {err:.3f}"


@pytest.fixture(autouse=True)
def _numpy_backend(monkeypatch):
    """The numpy reference runs here, whatever the environment: the default backend
    "auto" would make a CUDA context (and run on the GPU in a CUDA-capable venv). The
    GPU is exercised by the `gpu`-marked tests of test_register_gpu.py, which pass
    `backend` explicitly (the argument wins over the variable)."""
    monkeypatch.setenv(register.BACKEND_ENV, "numpy")


SHIFTS = [
    (3.0, 0.0, 0.0),
    (-3.0, 0.0, 0.0),
    (0.0, 2.5, 0.0),
    (0.0, -2.5, 0.0),
    (0.0, 0.0, 3.5),
    (0.0, 0.0, -3.5),
    (1.35, -0.6, 2.25),  # sub-voxel on every axis
    (2.5, -3.2, 1.7),  # mixed
    (-1.1, 3.9, -4.4),
]
SIZES = [(48, 96, 96), (32, 64, 64), (40, 80, 120)]


def test_every_case_is_a_real_test():
    # a case that no axis moves by more than twice the tolerance could be passed by
    # an estimator that returns zero
    for shift in SHIFTS:
        assert np.abs(shift).max() > 2 * TOL_VOX, shift
    assert TOL_VOX <= 0.35


# --- the estimator ---------------------------------------------------------------


@pytest.mark.parametrize("shape", SIZES)
@pytest.mark.parametrize("shift", SHIFTS)
def test_recovers_injected_shift(shape, shift):
    ref, mov = pair(shape, shift)
    assert_recovers(register.estimate_shift, ref, mov, shift)
    est = register.estimate_shift(ref, mov)
    assert est.reliable, est.reasons
    assert est.reasons == []
    assert est.ncc_after > 0.9
    assert est.level_disagreement_vox == 0.0


def test_zero_shift_is_reliable_and_zero():
    ref = blobs()
    est = register.estimate_shift(ref, ref.copy())
    assert np.abs(est.shift_vox).max() < TOL_VOX
    assert est.reliable and est.reasons == []


def test_noisy_scaled_moving_channel():
    true = (2.0, -1.5, 3.0)
    ref, mov = pair(true_shift=true)
    rng = np.random.default_rng(5)
    mov = 0.4 * mov + 8.0 * rng.standard_normal(ref.shape)
    assert_recovers(register.estimate_shift, ref, mov, true)
    assert register.estimate_shift(ref, mov).reliable


def test_voxel_size_scales_um_not_voxels():
    true = (2.0, -1.5, 3.0)
    vox = (0.5, 0.136, 0.136)
    ref, mov = pair(true_shift=true)
    est = register.estimate_shift(ref, mov, voxel_um=vox)
    assert_recovers(lambda r, m: est, ref, None, true)  # voxels unchanged
    want = np.array(true) * np.array(vox)
    assert np.abs(np.array(est.shift_um) - want).max() <= TOL_VOX * 0.5


def test_axes_subset_leaves_other_axes_zero():
    true = (0.0, -1.5, 3.0)
    ref, mov = pair(true_shift=true)
    est = register.estimate_shift(ref, mov, axes=("y", "x"))
    assert est.shift_vox[0] == 0.0 and est.shift_um[0] == 0.0
    assert_recovers(lambda r, m: est, ref, None, true)
    assert est.axes == ("y", "x")
    with pytest.raises(ValueError):
        register.estimate_shift(ref, ref, axes=())
    with pytest.raises(ValueError):
        register.estimate_shift(ref, ref, axes=("t",))


def test_noise_pair_is_refused_with_a_reason():
    rng = np.random.default_rng(1)
    a, b = rng.random(SHAPE), rng.random(SHAPE)
    est = register.estimate_shift(a, b)
    assert not est.reliable
    # uniform noise has no tail above median + 3 robust sd: nothing is left
    assert est.reasons and any("ncc" in r or "featureless" in r for r in est.reasons), (
        est.reasons
    )
    # noise with a tail leaves isolated spikes that do not correlate
    g = lambda: 100.0 + 20.0 * rng.standard_normal(SHAPE)  # noqa: E731
    est = register.estimate_shift(g(), g())
    assert not est.reliable
    assert est.reasons and any("ncc" in r for r in est.reasons), est.reasons


def test_featureless_pair_is_refused_with_a_reason():
    flat = np.full(SHAPE, 500.0)
    est = register.estimate_shift(flat, flat.copy())
    assert not est.reliable and est.featureless
    assert est.reasons and "featureless" in est.reasons[0]
    assert est.shift_vox == (0.0, 0.0, 0.0)
    est = register.estimate_shift(blobs(), flat)
    assert not est.reliable and est.reasons


def test_implausibly_large_shift_is_unreliable():
    true = (0.0, 0.0, 8.0)  # 8 um at 1 um voxels, over the 5 um default
    ref, mov = pair((40, 96, 160), true)
    est = register.estimate_shift(ref, mov)
    assert not est.reliable
    assert any("exceeds" in r for r in est.reasons)
    # the same pair is reliable once the limit allows it: the refusal is the limit
    ok = register.estimate_shift(ref, mov, max_shift_um=10.0)
    assert ok.reliable, ok.reasons
    assert_recovers(register.estimate_shift, ref, mov, true, tol=TOL_VOX)


def test_shape_and_size_errors():
    with pytest.raises(ValueError):
        register.estimate_shift(np.zeros((8, 8, 8)), np.zeros((8, 8, 9)))
    with pytest.raises(ValueError):
        register.estimate_shift(np.zeros((4, 32, 32)), np.zeros((4, 32, 32)))


def test_gain_gate_alone_refuses_a_shift_that_does_not_raise_the_ncc():
    vox = (1.0, 1.0, 1.0)
    axes = register.AXES

    def reasons(shift, before, after):
        return register._gate_reasons(shift, vox, before, after, 0.0, axes, 5.0)

    # every other gate passes: the ncc after is high, no disagreement, shift small
    (why,) = reasons((1.5, 0.0, 0.0), 0.80, 0.81)
    assert why.startswith("the shift raises the ncc by only")
    assert reasons((1.5, 0.0, 0.0), 0.80, 0.90) == []  # a real gain
    assert reasons((0.0, -1.0, 0.0), 0.80, 0.81) != []  # from 1 voxel on, either sign
    # below one voxel an already aligned pair is not refused
    assert reasons((0.4, 0.0, 0.2), 0.90, 0.90) == []
    assert reasons((0.0, 0.0, 0.0), 1.0, 1.0) == []


def test_ncc_after_gate_alone_refuses_a_poor_overlap():
    vox = (1.0, 1.0, 1.0)
    axes = register.AXES
    # no shift (the gain gate is off), no disagreement: only the ncc gate can speak
    (why,) = register._gate_reasons((0.0, 0.0, 0.0), vox, 0.05, 0.10, 0.0, axes, 5.0)
    assert why.startswith("ncc after the shift 0.100")
    ok = register._gate_reasons(
        (0.0, 0.0, 0.0), vox, 0.0, register.MIN_NCC_AFTER, 0.0, axes, 5.0
    )
    assert ok == []


def test_spread_gate_alone_refuses_a_shift_that_varies_over_the_timepoints():
    def est(z):
        return register.ShiftEstimate(
            (z, 0.0, 0.0), (z, 0.0, 0.0), 0.5, 0.9, 0.0, True, [], register.AXES
        )

    def aggregate(zs, axes=register.AXES):
        per_t = [(t, est(z)) for t, z in enumerate(zs)]
        return register._aggregate(per_t, 1, "c", (1.0, 1.0, 1.0), 0, axes, 5.0)

    # the median is 0 (no gain gate), every other gate passes
    wide = aggregate([0.0, 0.0, 1.5])
    assert not wide.reliable
    (why,) = wide.reasons
    assert why.startswith("z varies by 1.50 um over the timepoints")
    narrow = aggregate([0.0, 0.0, 0.5])
    assert narrow.reliable, narrow.reasons
    # an axis that is not searched does not count
    assert aggregate([0.0, 0.0, 1.5], axes=("y", "x")).reliable


# --- negative controls: the check must be able to fail ---------------------------


def test_negative_control_wrong_sign_estimator_fails_the_check():
    true = (2.0, -1.5, 3.0)
    ref, mov = pair(true_shift=true)

    def wrong_sign(r, m):
        e = register.estimate_shift(r, m)
        e.shift_vox = tuple(-v for v in e.shift_vox)
        return e

    assert_recovers(register.estimate_shift, ref, mov, true)
    with pytest.raises(AssertionError):
        assert_recovers(wrong_sign, ref, mov, true)


@pytest.mark.parametrize("shift", [(0.6, -0.7, 0.0), (2.5, -3.2, 1.7)])
def test_negative_control_zero_estimator_fails_the_check(shift):
    ref, mov = pair(true_shift=shift)

    def zero(r, m):
        e = register.estimate_shift(r, m)
        e.shift_vox = (0.0, 0.0, 0.0)
        return e

    assert_recovers(register.estimate_shift, ref, mov, shift)
    with pytest.raises(AssertionError):
        assert_recovers(zero, ref, mov, shift)


def test_negative_control_axis_swapped_estimator_fails_the_check():
    true = (2.0, -1.5, 3.0)
    ref, mov = pair(true_shift=true)

    def swapped(r, m):
        e = register.estimate_shift(r, m)
        z, y, x = e.shift_vox
        e.shift_vox = (z, x, y)
        return e

    with pytest.raises(AssertionError):
        assert_recovers(swapped, ref, mov, true)


# --- the sidecar -----------------------------------------------------------------


def _estimate_for_record(store: Path) -> register.StoreEstimate:
    ch = register.ChannelResult(
        channel=1,
        label="mSc",
        shift_um=(1.7, -0.15, -0.26),
        shift_vox=(12.5, -1.1, -1.9),
        spread_um=(0.2, 0.2, 0.1),
        timepoints_used=[0, 50, 99],
        ncc_before=0.5,
        ncc_after=0.86,
        level_disagreement_vox=0.1,
        level=0,
        reliable=True,
    )
    return register.StoreEstimate(
        str(store),
        (8, 16, 16),
        (0.136, 0.136, 0.136),
        0,
        "GFP",
        ("z", "y", "x"),
        0,
        [ch],
    )


def test_golden_round_trips_through_read_alignment(tmp_path):
    path = tmp_path / "g.align.json"
    path.write_text(json.dumps(GOLDEN_ALIGNMENT))
    rec = register.read_alignment(path)
    assert rec == GOLDEN_ALIGNMENT
    assert list(rec) == list(GOLDEN_ALIGNMENT)
    assert json.loads(json.dumps(rec)) == GOLDEN_ALIGNMENT
    assert golden_alignment() == GOLDEN_ALIGNMENT
    assert golden_alignment() is not GOLDEN_ALIGNMENT


def test_record_has_the_golden_keys_in_order(tmp_path):
    store = tmp_path / "x" / "viewer" / "x_dsr.ome.zarr"
    rec = register.alignment_record(
        _estimate_for_record(store), created="2026-10-26T12:00:00"
    )
    assert list(rec) == list(GOLDEN_ALIGNMENT) == list(register.RECORD_KEYS)
    assert rec["method"] == "phase_xcorr" and rec["model"] == "translation"
    assert rec["store"] == str(store.resolve())
    assert rec["tool_version"].startswith("opym ")
    # every value but the ones that name this run equals the golden's
    for key in (
        "version",
        "shape_zyx",
        "voxel_um",
        "reference",
        "reference_label",
        "moving",
        "axes_used",
        "timepoints_used",
        "confidence",
        "spread_um",
    ):
        assert rec[key] == GOLDEN_ALIGNMENT[key], key


def test_record_needs_a_channel(tmp_path):
    est = _estimate_for_record(tmp_path / "s.ome.zarr")
    est.channels[0].reliable = False
    with pytest.raises(ValueError):
        register.alignment_record(est)


def test_sidecar_path_strips_the_store_suffix(tmp_path):
    base = tmp_path.resolve()
    assert (
        register.sidecar_path(tmp_path / "a_dsr.ome.zarr") == base / "a_dsr.align.json"
    )
    assert register.sidecar_path(tmp_path / "b.zarr") == base / "b.align.json"
    assert register.sidecar_path(tmp_path / "c") == base / "c.align.json"


def test_written_record_reads_back_equal(tmp_path):
    store = tmp_path / "s_dsr.ome.zarr"
    rec = register.alignment_record(_estimate_for_record(store))
    path = register.write_alignment(store, rec)
    assert path == tmp_path.resolve() / "s_dsr.align.json"
    assert register.read_alignment(path) == rec
    assert list(register.read_alignment(path)) == list(rec)
    assert not list(tmp_path.glob("*.tmp*"))
    # an earlier automatic result is replaced without --force
    rec2 = dict(rec, confidence=0.5)
    register.write_alignment(store, rec2)
    assert register.read_alignment(path)["confidence"] == 0.5


def test_manual_sidecar_is_not_overwritten_without_force(tmp_path):
    store = tmp_path / "s_dsr.ome.zarr"
    manual = golden_alignment()
    manual["method"] = "manual"
    path = tmp_path.resolve() / "s_dsr.align.json"
    path.write_text(json.dumps(manual))
    rec = register.alignment_record(_estimate_for_record(store))
    with pytest.raises(register.AlignmentError, match="manual"):
        register.write_alignment(store, rec)
    assert json.loads(path.read_text()) == manual
    register.write_alignment(store, rec, force=True)
    assert register.read_alignment(path)["method"] == "phase_xcorr"


def test_unreadable_or_future_sidecar_is_not_overwritten(tmp_path):
    store = tmp_path / "s_dsr.ome.zarr"
    path = tmp_path.resolve() / "s_dsr.align.json"
    rec = register.alignment_record(_estimate_for_record(store))
    path.write_text("{ not json")
    with pytest.raises(register.AlignmentError):
        register.write_alignment(store, rec)
    assert path.read_text() == "{ not json"


def test_read_alignment_rejects_other_versions(tmp_path):
    path = tmp_path / "v.align.json"
    path.write_text(json.dumps(dict(GOLDEN_ALIGNMENT, version=2)))
    with pytest.raises(register.AlignmentError, match="version"):
        register.read_alignment(path)
    path.write_text(json.dumps({"version": 1}))
    with pytest.raises(register.AlignmentError):
        register.read_alignment(path)
    with pytest.raises(register.AlignmentError):
        register.read_alignment(tmp_path / "missing.json")


# --- stores ----------------------------------------------------------------------

STORE_SHAPE = (32, 64, 64)
STORE_VOXEL_UM = 0.136
# level-0 voxels to add to channel 1 to land it on channel 0
STORE_SHIFT_VOX = (2.0, -1.5, 3.0)
STORE_SHIFT_UM = tuple(v * STORE_VOXEL_UM for v in STORE_SHIFT_VOX)


def _u16(vol):
    return np.clip(vol * 4.0, 0, 65535).astype(np.uint16)


FILL_SHIFT_VOX = (4.0, 0.0, 2.0)
FILL_PEDESTAL = 100.0
FILL_DATA_FRACTION = 0.38


def fill_mask(shape=STORE_SHAPE, data_fraction=FILL_DATA_FRACTION) -> np.ndarray:
    """True in the data region of a deskew-like product: a wedge invariant along y
    (the boundary runs along x and moves with z); the rest is the zero fill."""
    nz, _, nx = shape
    z = np.arange(nz)[:, None, None]
    x = np.arange(nx)[None, None, :]
    edge = 2 * nx * (1 - data_fraction) * (1 - z / (nz - 1))
    return np.broadcast_to(x >= edge, shape)


def fill_pair(shape=STORE_SHAPE, shift=FILL_SHIFT_VOX, seed=0, peak=1000.0, noise=10.0):
    """(ref, mov) like `pair`, but a pedestal plus noise (sd `noise`) sits under the
    content (peak `peak`) and everything outside `fill_mask` is exactly 0 (more than
    half the volume)."""
    mask = fill_mask(shape)
    rng = np.random.default_rng(1000 + seed)
    vols = []
    for v in pair(shape, shift, seed=seed):
        n = noise * rng.standard_normal(shape)
        vols.append(np.where(mask, FILL_PEDESTAL + v * (peak / 1000.0) + n, 0.0))
    return vols


def make_store(
    path: Path,
    *,
    n_t: int = 2,
    kind: str = "shifted",
    written: int | None = None,
    labels=("GFP 488", "mScarlet 561"),
    fill=(1000.0, 10.0),
) -> Path:
    """A product store with two channels, `n_t` timepoints and two pyramid levels.
    kind: "shifted" (channel 1 = channel 0 moved by -STORE_SHIFT_VOX), "fill" (the
    same with a pedestal and a zero-fill wedge, shifted by FILL_SHIFT_VOX), "noise"
    or "flat"; `fill` is the (content peak, noise sd) of the "fill" kind. Only the
    first `written` timepoints get pixels and a progress record."""
    from opym.ome_zarr_writer import (
        create_processed_store,
        write_progress,
        write_timepoint,
    )

    create_processed_store(
        path,
        n_t=n_t,
        n_c=2,
        shape_zyx=STORE_SHAPE,
        channel_labels=list(labels),
        voxel_um=STORE_VOXEL_UM,
        levels=2,
        time_interval_s=5.0,
    )
    written = n_t if written is None else written
    done = []
    for t in range(written):
        if kind == "shifted":
            vols = pair(STORE_SHAPE, STORE_SHIFT_VOX, seed=10 + t)
        elif kind == "fill":
            vols = fill_pair(seed=10 + t, peak=fill[0], noise=fill[1])
        elif kind == "noise":
            rng = np.random.default_rng(t)
            vols = [rng.random(STORE_SHAPE) * 1000, rng.random(STORE_SHAPE) * 1000]
        else:
            vols = [np.full(STORE_SHAPE, 250.0)] * 2
        for c, v in enumerate(vols):
            # the fill kind is already in counts (the dim cases need their small values)
            u = np.clip(v, 0, 65535).astype(np.uint16) if kind == "fill" else _u16(v)
            write_timepoint(path, t, c, u)
            done.append([t, c])
    write_progress(path, n_t=n_t, n_c=2, done=done, state="complete")
    return path


@pytest.fixture
def shifted_store(tmp_path):
    return make_store(tmp_path / "viewer" / "d_dsr.ome.zarr")


def _um_tol(level: int = 0) -> float:
    return TOL_VOX * STORE_VOXEL_UM * 2**level


def test_choose_level_is_the_finest_within_the_limit():
    shapes = [(100, 100, 100), (50, 50, 50), (25, 25, 25)]
    assert register.choose_level(shapes, 10**6) == 0
    assert register.choose_level(shapes, 200_000) == 1
    assert register.choose_level(shapes, 20_000) == 2
    assert register.choose_level(shapes, 10) == 2  # none fits: the coarsest
    assert register.FINE_VOXELS == 64 * 2**20 and register.COARSE_VOXELS == 8 * 2**20


def test_spread_timepoints():
    assert register.spread_timepoints(range(10), 3) == [0, 4, 9]
    assert register.spread_timepoints(range(10), 1) == [0]
    assert register.spread_timepoints(range(2), 5) == [0, 1]
    assert register.spread_timepoints([], 3) == []
    assert register.spread_timepoints([4, 7, 9], 2) == [4, 9]


def test_estimate_store_recovers_the_shift_in_level0_um(shifted_store):
    est = register.estimate_store(shifted_store)
    assert est.level == 0 and est.reference == 0
    assert est.reference_label == "GFP 488"
    assert est.shape_zyx == STORE_SHAPE
    assert est.voxel_um == pytest.approx((STORE_VOXEL_UM,) * 3)
    (ch,) = est.channels
    assert ch.channel == 1 and ch.label == "mScarlet 561"
    assert ch.reliable, ch.reasons
    assert ch.timepoints_used == [0, 1]
    assert np.abs(np.array(ch.shift_um) - STORE_SHIFT_UM).max() <= _um_tol()
    assert max(ch.spread_um) <= register.MAX_SPREAD_UM


@pytest.fixture
def two_levels(monkeypatch):
    """Coarse = level 1 (16 x 32 x 32 = 16384 voxels), fine = level 0."""
    monkeypatch.setattr(register, "COARSE_VOXELS", 20_000)
    monkeypatch.setattr(register, "FINE_VOXELS", 10**6)


def test_estimate_store_coarse_to_fine_gives_level0_um(shifted_store, two_levels):
    est = register.estimate_store(shifted_store)
    assert est.coarse_level == 1 and est.level == 0
    (ch,) = est.channels
    assert ch.reliable, ch.reasons
    assert ch.level == 0
    assert np.abs(np.array(ch.shift_um) - STORE_SHIFT_UM).max() <= _um_tol()
    assert np.abs(np.array(ch.shift_vox) - STORE_SHIFT_VOX).max() <= TOL_VOX
    assert ch.level_disagreement_vox <= register.MAX_DISAGREEMENT_VOX
    assert ch.ncc_after > 0.9
    assert "coarse level 1, fine level 0" in "\n".join(register._report(est))


def test_estimate_store_level_forces_one_level_for_both(shifted_store, two_levels):
    est = register.estimate_store(shifted_store, level=0)
    assert est.coarse_level == 0 and est.level == 0
    (ch,) = est.channels
    assert ch.level_disagreement_vox == 0.0 and ch.reliable, ch.reasons


def test_fine_level_that_disagrees_with_the_coarse_one_is_refused(tmp_path, two_levels):
    import zarr

    path = make_store(tmp_path / "d_dsr.ome.zarr")
    # replace level 0 of channel 1 by an unrelated blob field; level 1 stays correct
    arr = zarr.open_array(str(Path(register._open_store(path).arrays[0].store.path)))
    arr[:, 1] = np.stack([_u16(blobs(STORE_SHAPE, seed=90 + t)) for t in range(2)])
    (ch,) = register.estimate_store(path).channels
    assert not ch.reliable
    assert any("disagree" in r for r in ch.reasons), ch.reasons
    assert ch.level_disagreement_vox > register.MAX_DISAGREEMENT_VOX


def test_estimate_store_on_the_coarser_level_is_still_in_level0_um(shifted_store):
    est = register.estimate_store(shifted_store, level=1)
    (ch,) = est.channels
    assert est.level == 1 and ch.level == 1 and ch.reliable, ch.reasons
    assert np.abs(np.array(ch.shift_um) - STORE_SHIFT_UM).max() <= _um_tol(1)
    # voxels of that level: half as many
    assert np.allclose(ch.shift_vox, np.array(STORE_SHIFT_VOX) / 2, atol=TOL_VOX)
    # the record's voxel size is level 0's whatever level was used
    assert register.alignment_record(est)["voxel_um"] == pytest.approx(
        [STORE_VOXEL_UM] * 3
    )


def test_estimate_store_uses_only_timepoints_with_every_channel_written(tmp_path):
    path = make_store(tmp_path / "p_dsr.ome.zarr", n_t=4, written=2)
    est = register.estimate_store(path, timepoints=4)
    (ch,) = est.channels
    assert ch.timepoints_used == [0, 1]
    assert ch.reliable, ch.reasons


def test_estimate_store_validates_channels(shifted_store):
    with pytest.raises(ValueError):
        register.estimate_store(shifted_store, reference=5)
    with pytest.raises(ValueError):
        register.estimate_store(shifted_store, moving=[0])
    with pytest.raises(ValueError):
        register.estimate_store(shifted_store, moving=[2])
    with pytest.raises(ValueError):
        register.estimate_store(shifted_store, level=7)


def test_estimate_store_reference_can_be_channel_1(shifted_store):
    est = register.estimate_store(shifted_store, reference=1)
    (ch,) = est.channels
    assert ch.channel == 0 and ch.reliable, ch.reasons
    want = -np.array(STORE_SHIFT_UM)
    assert np.abs(np.array(ch.shift_um) - want).max() <= _um_tol()


def test_fill_wedge_covers_more_than_half_the_volume():
    mask = fill_mask()
    assert mask.mean() < 0.5
    ref, mov = fill_pair()
    assert (ref[~mask] == 0).all() and (mov[~mask] == 0).all()
    assert np.median(ref) == 0  # the whole-volume median would be the zero fill


def test_zero_fill_does_not_set_the_background(tmp_path, two_levels):
    # A deskewed product is 0 outside the raw hull. With a pedestal and the fill over
    # half the volume the whole-volume median is 0, the pedestal survives and the
    # shared wedge edge dominates the correlation: the shift read about 0 and was
    # reported reliable. Through the default two-level path on a store: recovered
    # (or refused), never "reliable, about 0". Pulled toward 0 by the content cut at
    # the wedge, so the tolerance is one voxel.
    path = make_store(tmp_path / "fill_dsr.ome.zarr", n_t=3, kind="fill")
    est = register.estimate_store(path)
    assert est.coarse_level == 1 and est.level == 0
    (ch,) = est.channels
    err = np.abs(np.array(ch.shift_vox) - FILL_SHIFT_VOX).max()
    assert ch.reliable, ch.reasons
    assert err <= 1.0, (ch.shift_vox, FILL_SHIFT_VOX, ch.confidence)
    assert abs(ch.shift_vox[0]) > 2.0  # a real shift, not about 0


def test_zero_fill_background_estimate_shift(tmp_path):
    ref, mov = fill_pair()
    est = register.estimate_shift(ref, mov)
    assert est.reliable, est.reasons
    assert np.abs(np.array(est.shift_vox) - FILL_SHIFT_VOX).max() <= 1.0


@pytest.mark.parametrize(
    "peak,noise", [(200.0, 10.0), (60.0, 3.0), (60.0, 10.0), (30.0, 10.0)]
)
def test_dim_pair_in_the_zero_fill_is_recovered_or_refused(
    tmp_path, two_levels, peak, noise
):
    # A dim pair (content peak / noise sd 200/10, 60/3, 60/10, 30/10 over a pedestal
    # of 100) in the shared zero-fill wedge: with only the nonzero median subtracted,
    # the positive half of the noise is a footprint both channels share, the shift
    # read about 0 and was reported reliable. Through the default two-level path:
    # recovered within the fill tolerance, or refused; never reliable and near 0.
    path = make_store(
        tmp_path / "dim_dsr.ome.zarr", n_t=3, kind="fill", fill=(peak, noise)
    )
    est = register.estimate_store(path)
    assert est.coarse_level == 1 and est.level == 0
    (ch,) = est.channels
    err = np.abs(np.array(ch.shift_vox) - FILL_SHIFT_VOX).max()
    if ch.reliable:
        assert err <= 1.0, (ch.shift_vox, FILL_SHIFT_VOX, ch.confidence)
        assert abs(ch.shift_vox[0]) > 2.0
    else:
        assert ch.reasons


def test_preprocess_background_is_median_plus_robust_sd_of_the_nonzero():
    rng = np.random.default_rng(5)
    vol = np.zeros(STORE_SHAPE)
    vol[16:] = 100.0 + 10.0 * rng.standard_normal((16, *STORE_SHAPE[1:]))
    vol[20:24, 20:24, 20:24] = 700.0
    out = register._preprocess(vol)
    # the noise (3 robust sd above the median) is gone, the feature stays
    assert (out[17:19, 5:60, 5:60] < 1.0).mean() > 0.95
    assert out[22, 22, 22] > 300.0


def test_preprocess_background_ignores_the_zero_fill():
    vol = np.zeros(STORE_SHAPE)
    vol[16:] = 100.0  # the nonzero half sits on a flat pedestal of 100
    vol[20:24, 20:24, 20:24] = 600.0
    out = register._preprocess(vol)
    assert out[17, 5, 5] < 1.0  # the pedestal is gone
    assert out[22, 22, 22] > 300.0  # the feature stays
    # no nonzero voxel: the plain median, nothing breaks
    assert register._featureless(register._preprocess(np.zeros(STORE_SHAPE)))


def test_estimate_store_noise_and_flat_are_refused(tmp_path):
    for kind in ("noise", "flat"):
        path = make_store(tmp_path / f"{kind}_dsr.ome.zarr", kind=kind)
        (ch,) = register.estimate_store(path).channels
        assert not ch.reliable and ch.reasons, kind


# --- the command -----------------------------------------------------------------


def test_cli_dry_run_reports_and_writes_nothing(shifted_store, capsys):
    assert register.main([str(shifted_store)]) == 0
    out = capsys.readouterr().out
    assert "reliable" in out and "mScarlet 561" in out and "dry run" in out
    assert not register.sidecar_path(shifted_store).exists()


def test_cli_apply_writes_the_sidecar(shifted_store, capsys):
    assert register.main([str(shifted_store), "--apply"]) == 0
    path = register.sidecar_path(shifted_store)
    rec = register.read_alignment(path)
    assert list(rec) == list(GOLDEN_ALIGNMENT)
    assert rec["method"] == "phase_xcorr"
    assert rec["store"] == str(shifted_store.resolve())
    assert rec["shape_zyx"] == list(STORE_SHAPE)
    assert rec["voxel_um"] == pytest.approx([STORE_VOXEL_UM] * 3)
    assert rec["reference"] == 0 and rec["reference_label"] == "GFP 488"
    (m,) = rec["moving"]
    assert m["channel"] == 1 and m["label"] == "mScarlet 561"
    assert np.abs(np.array(m["shift_um"]) - STORE_SHIFT_UM).max() <= _um_tol()
    assert rec["timepoints_used"] == [0, 1]
    assert rec["axes_used"] == ["z", "y", "x"]
    assert 0.5 < rec["confidence"] <= 1.0


def test_cli_options_reach_the_estimate(shifted_store, capsys):
    args = [str(shifted_store), "--apply", "--reference", "1", "--moving", "0"]
    args += ["--axes", "zyx", "--timepoints", "1", "--level", "1"]
    assert register.main(args) == 0
    rec = register.read_alignment(register.sidecar_path(shifted_store))
    assert rec["reference"] == 1 and rec["moving"][0]["channel"] == 0
    assert rec["timepoints_used"] == [0]
    # a limit below the true shift refuses it
    path = register.sidecar_path(shifted_store)
    path.unlink()
    assert register.main([str(shifted_store), "--apply", "--max-shift-um", "0.1"]) == 1
    assert not path.exists()
    assert register.main([str(shifted_store), "--axes", "tx"]) == 2


@pytest.mark.parametrize("kind", ["noise", "flat"])
def test_cli_apply_does_not_write_an_unreliable_result(tmp_path, capsys, kind):
    path = make_store(tmp_path / f"{kind}_dsr.ome.zarr", kind=kind)
    assert register.main([str(path), "--apply"]) == 1
    assert not register.sidecar_path(path).exists()
    assert "REFUSED" in capsys.readouterr().out


def test_cli_keeps_a_manual_sidecar_unless_forced(shifted_store, capsys):
    manual = golden_alignment()
    manual["method"] = "manual"
    path = register.sidecar_path(shifted_store)
    path.write_text(json.dumps(manual))
    assert register.main([str(shifted_store), "--apply"]) == 1
    assert json.loads(path.read_text()) == manual
    assert "manual" in capsys.readouterr().out
    assert register.main([str(shifted_store), "--apply", "--force"]) == 0
    assert register.read_alignment(path)["method"] == "phase_xcorr"


def test_cli_dry_run_says_a_manual_sidecar_would_not_be_replaced(shifted_store, capsys):
    manual = golden_alignment()
    manual["method"] = "manual"
    path = register.sidecar_path(shifted_store)
    path.write_text(json.dumps(manual))
    assert register.main([str(shifted_store)]) == 0
    out = capsys.readouterr().out
    assert "would write" not in out
    assert "--apply would refuse without --force" in out and "manual" in out
    assert json.loads(path.read_text()) == manual
    # with --force the dry run says it would write
    assert register.main([str(shifted_store), "--force"]) == 0
    assert "would write" in capsys.readouterr().out


def test_report_prints_the_spread_without_a_sign(shifted_store):
    est = register.estimate_store(shifted_store)
    (line,) = (ln for ln in register._report(est) if ln.lstrip().startswith("channel"))
    assert "spread um +" not in line and "spread um 0." in line


def test_cli_one_bad_store_does_not_stop_the_others(shifted_store, tmp_path, capsys):
    bad = tmp_path / "nope_dsr.ome.zarr"
    bad.mkdir()
    assert register.main([str(bad), str(shifted_store), "--apply"]) == 1
    assert register.sidecar_path(shifted_store).exists()
    assert "error" in capsys.readouterr().out


def test_cli_single_channel_store_is_not_a_failure(tmp_path, capsys):
    from opym.ome_zarr_writer import create_processed_store, write_timepoint

    path = tmp_path / "one_dsr.ome.zarr"
    create_processed_store(path, n_t=1, n_c=1, shape_zyx=(8, 16, 16), levels=1)
    write_timepoint(path, 0, 0, _u16(blobs((8, 16, 16))))
    assert register.main([str(path), "--apply"]) == 0
    assert "nothing to register" in capsys.readouterr().out
    assert not register.sidecar_path(path).exists()
