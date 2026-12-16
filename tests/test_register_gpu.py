"""opym.register on torch: parity with the numpy path, backend selection, reads.

The numpy path is the reference. The torch path runs on the CPU in the default suite
(same code, same math, no GPU needed) and on CUDA in the `gpu`-marked cases, which
skip unless torch can run an FFT on a device. Everything is synthetic; the helpers
(`pair`, `make_store`, ...) are the ones of test_register.py.
"""

from __future__ import annotations

import re
import subprocess
import sys

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from opym import _register_torch as rt  # noqa: E402
from opym import register  # noqa: E402
from test_register import (  # noqa: E402
    FILL_SHIFT_VOX,
    SHAPE,
    SHIFTS,
    STORE_SHAPE,
    TOL_VOX,
    assert_recovers,
    blobs,
    field,
    make_store,
    pair,
)

# One voxel is 1/20 on the correlation grid; the two backends differ only by float32
# rounding (cuFFT vs pocketfft), so a peak does not move by more than this.
SHIFT_TOL = 0.01
PREP_REL_TOL = 1e-4
NCC_TOL = 1e-5


def _cuda_ok() -> bool:
    try:
        from opym import dealias

        return dealias._cuda_usable()
    except Exception:  # noqa: BLE001
        return False


def _need(voxels: int) -> float:
    """What the free-memory check asks of a device for a level of `voxels`."""
    return voxels * register.GPU_BYTES_PER_VOXEL * register.GPU_MEMORY_MARGIN + (
        register.GPU_CONTEXT_BYTES
    )


@pytest.fixture(
    params=["cpu", pytest.param("cuda", marks=pytest.mark.gpu)], ids=["cpu", "cuda"]
)
def device(request):
    if request.param == "cuda" and not _cuda_ok():
        pytest.skip("torch cannot run an FFT on a CUDA device here")
    return request.param


def tensor(a, device):
    return torch.from_numpy(np.ascontiguousarray(a, dtype=np.float32)).to(device)


# --- the parity checks (also what the negative controls break) -------------------


def assert_prep_parity(vol, device, rel=PREP_REL_TOL):
    want = register._preprocess(vol)
    got = rt.preprocess(tensor(vol, device)).cpu().numpy()
    err = np.abs(want - got).max()
    assert err <= rel * max(float(want.max()), 1.0), f"preprocess differs by {err}"


def assert_shift_parity(want, got, tol=SHIFT_TOL):
    err = np.abs(np.asarray(want, float) - np.asarray(got, float)).max()
    assert err <= tol, f"shifts differ by {err:.4f} voxel: {want} vs {got}"


def _norm(reasons):
    return [re.sub(r"[-+]?\d+\.?\d*", "#", r) for r in reasons]


def assert_estimates_agree(a: register.ShiftEstimate, b: register.ShiftEstimate):
    assert_shift_parity(a.shift_vox, b.shift_vox)
    assert a.reliable == b.reliable, (a.reasons, b.reasons)
    assert a.featureless == b.featureless
    assert _norm(a.reasons) == _norm(b.reasons)
    assert abs(a.ncc_after - b.ncc_after) <= NCC_TOL
    assert abs(a.ncc_before - b.ncc_before) <= NCC_TOL


# --- the pieces ------------------------------------------------------------------


def _zero_fill_volume(nonzero_odd: bool, shape=(16, 24, 24), seed=3):
    rng = np.random.default_rng(seed)
    vol = 100.0 + 30.0 * rng.random(shape)
    vol[:6] = 0.0  # the zero fill
    vol[10:12, 10:12, 10:12] = 700.0
    if (np.count_nonzero(vol) % 2 == 1) != nonzero_odd:
        vol[-1, -1, -1] = 0.0
    assert (np.count_nonzero(vol) % 2 == 1) == nonzero_odd
    return vol


@pytest.mark.parametrize("odd", [False, True])
def test_preprocess_matches_numpy_for_even_and_odd_nonzero_counts(odd, device):
    assert_prep_parity(_zero_fill_volume(odd), device)


def test_preprocess_matches_numpy_on_a_blob_field_and_a_uint16_store_volume(device):
    assert_prep_parity(blobs(SHAPE, seed=2), device)
    vol = np.clip(blobs(STORE_SHAPE, seed=4) * 4, 0, 65535).astype(np.uint16)
    assert_prep_parity(vol, device)


def test_preprocess_without_a_nonzero_voxel_keeps_the_plain_median(device):
    assert_prep_parity(np.zeros((16, 16, 16)), device)


def test_median_even_count_is_the_mean_of_the_middle_two():
    x = torch.tensor([1.0, 2.0, 10.0, 40.0])
    assert rt._median(x) == 6.0  # torch.median would say 2
    assert rt._median(torch.tensor([5.0, 1.0, 3.0])) == 3.0


def test_gaussian_edges_are_scipy_reflect_not_mirror(device):
    from scipy import ndimage

    rng = np.random.default_rng(0)
    vol = rng.random((12, 14, 16)).astype(np.float32) * 100
    got = rt.gaussian_filter(tensor(vol, device)).cpu().numpy()
    want = ndimage.gaussian_filter(vol, 1.0)  # mode "reflect"
    assert np.abs(got - want).max() <= 1e-4 * vol.max()
    edges = np.zeros(vol.shape, bool)
    edges[:4] = edges[-4:] = True
    edges[:, :4] = edges[:, -4:] = True
    edges[:, :, :4] = edges[:, :, -4:] = True
    assert np.abs((got - want)[edges]).max() <= 1e-4 * vol.max()
    # the test can tell reflect from mirror: they differ at the edges by far more
    mirror = ndimage.gaussian_filter(vol, 1.0, mode="mirror")
    assert np.abs((mirror - want)[edges]).max() > 100 * np.abs(got - want).max()


def test_gaussian_kernel_is_scipys_normalised_nine_taps():
    w = rt._gaussian_weights(1.0)
    assert len(w) == 9 and abs(sum(w) - 1.0) < 1e-12 and w == w[::-1]


@pytest.mark.parametrize(
    "shift",
    [
        (0, 0, 0),
        (2, -3, 1),
        (-4, 0, 5),
        (1, 1, -1),
        (0, 0, 20),
        (60, 0, 0),
        (0, -40, 0),
    ],
)
def test_shift_whole_is_exact(shift, device):
    vol = np.random.default_rng(1).random((20, 30, 24)).astype(np.float32)
    got = rt.shift_whole(tensor(vol, device), shift).cpu().numpy()
    assert np.array_equal(got, register._shift_whole(vol, shift))


@pytest.mark.parametrize(
    "true", [SHIFTS[0], SHIFTS[4], SHIFTS[6], SHIFTS[7], SHIFTS[8]]
)
def test_phase_correlation_shift_matches_skimage(true, device):
    ref, mov = pair(SHAPE, true)
    ref_p, mov_p = register._preprocess(ref), register._preprocess(mov)
    want = register._correlate(ref_p, mov_p, register.AXES)
    got = rt.correlate(tensor(ref_p, device), tensor(mov_p, device), register.AXES)
    assert_shift_parity(want, got)


@pytest.mark.parametrize("axes", [("y", "x"), ("z",), ("x",)])
def test_phase_correlation_on_an_axis_subset(axes, device):
    ref, mov = pair(SHAPE, (1.35, -0.6, 2.25))
    ref_p, mov_p = register._preprocess(ref), register._preprocess(mov)
    want = register._correlate(ref_p, mov_p, axes)
    got = rt.correlate(tensor(ref_p, device), tensor(mov_p, device), axes)
    assert_shift_parity(want, got)
    for i, a in enumerate(register.AXES):
        if a not in axes:
            assert got[i] == 0.0


@pytest.mark.parametrize(
    "shift",
    [
        (0, 0, 0),
        (1.5, 0, 0),
        (0.3, -0.7, 2.25),
        (-2.0, 3.0, 1.0),
        (0, 0, -3.9),
        (13, 2, 1),
    ],
)
def test_volume_ncc_matches_numpy(shift, device):
    ref, mov = pair(SHAPE, (1.0, -1.0, 2.0))
    ref_p, mov_p = register._preprocess(ref), register._preprocess(mov)
    want = register._volume_ncc(ref_p, mov_p, shift)
    got = rt.volume_ncc(tensor(ref_p, device), tensor(mov_p, device), shift)
    assert abs(want[0] - got[0]) <= NCC_TOL and abs(want[1] - got[1]) <= NCC_TOL
    assert got[0] != got[1] or not any(shift)  # the shift is applied


def test_volume_ncc_with_no_interior_is_zero(device):
    small = tensor(np.random.default_rng(0).random((8, 8, 8)), device)
    assert rt.volume_ncc(small, small, (3.0, 0.0, 0.0)) == (0.0, 0.0)


def test_ncc_of_constant_arrays_is_zero(device):
    a = torch.full((6, 6, 6), 0.3, device=device)
    assert rt._ncc(a, a) == 0.0


# --- the estimators --------------------------------------------------------------


@pytest.mark.parametrize("true", SHIFTS)
def test_estimate_shift_matches_numpy(true, device):
    ref, mov = pair(SHAPE, true)
    want = register.estimate_shift(ref, mov, backend="numpy")
    got = register.estimate_shift(ref, mov, backend="torch", device=device)
    assert_estimates_agree(want, got)
    assert_recovers(
        lambda r, m: register.estimate_shift(r, m, backend="torch", device=device),
        ref,
        mov,
        true,
    )


def test_estimate_shift_negative_controls_match_numpy(device):
    rng = np.random.default_rng(1)
    a, b = rng.random(SHAPE), rng.random(SHAPE)
    g = lambda: 100.0 + 20.0 * rng.standard_normal(SHAPE)  # noqa: E731
    flat = np.full(SHAPE, 500.0)
    for x, y in [(a, b), (g(), g()), (flat, flat.copy()), (blobs(), flat)]:
        want = register.estimate_shift(x, y, backend="numpy")
        got = register.estimate_shift(x, y, backend="torch", device=device)
        assert not want.reliable and not got.reliable
        assert_estimates_agree(want, got)


def test_estimate_shift_axes_voxel_size_and_limit_match_numpy(device):
    ref, mov = pair((40, 96, 160), (0.0, 0.0, 8.0))
    for kw in [
        dict(),
        dict(max_shift_um=10.0),
        dict(axes=("y", "x")),
        dict(voxel_um=(0.5, 0.136, 0.136)),
    ]:
        want = register.estimate_shift(ref, mov, backend="numpy", **kw)
        got = register.estimate_shift(ref, mov, backend="torch", device=device, **kw)
        assert_estimates_agree(want, got)


def test_estimate_shift_validates_like_numpy(device):
    with pytest.raises(ValueError):
        register.estimate_shift(
            np.zeros((8, 8, 8)), np.zeros((8, 8, 9)), backend="torch", device=device
        )
    with pytest.raises(ValueError):
        register.estimate_shift(
            np.zeros((4, 32, 32)), np.zeros((4, 32, 32)), backend="torch", device=device
        )


@pytest.fixture
def two_levels(monkeypatch):
    monkeypatch.setattr(register, "COARSE_VOXELS", 20_000)
    monkeypatch.setattr(register, "FINE_VOXELS", 10**6)


def _compare_stores(path, device, **kw):
    want = register.estimate_store(path, backend="numpy", **kw)
    got = register.estimate_store(path, backend="torch", device=device, **kw)
    assert want.backend == "numpy" and want.gpu_peak_mb is None
    assert got.backend.startswith("torch:" + device)
    assert (want.level, want.coarse_level) == (got.level, got.coarse_level)
    assert len(want.channels) == len(got.channels) > 0
    for w, g in zip(want.channels, got.channels):
        assert_shift_parity(w.shift_vox, g.shift_vox)
        assert w.reliable == g.reliable, (w.reasons, g.reasons)
        assert _norm(w.reasons) == _norm(g.reasons)
        assert w.timepoints_used == g.timepoints_used
        assert abs(w.ncc_after - g.ncc_after) <= NCC_TOL
        assert abs(w.level_disagreement_vox - g.level_disagreement_vox) <= 0.01
    return want, got


def test_estimate_store_matches_numpy_one_level_and_two_levels(
    tmp_path, two_levels, device
):
    path = make_store(tmp_path / "s_dsr.ome.zarr", n_t=3)
    _, got = _compare_stores(path, device)
    assert got.coarse_level == 1 and got.level == 0
    _, got = _compare_stores(path, device, level=0)
    assert got.coarse_level == 0
    (ch,) = got.channels
    assert ch.reliable


def test_estimate_store_zero_fill_matches_numpy(tmp_path, two_levels, device):
    path = make_store(tmp_path / "fill_dsr.ome.zarr", n_t=3, kind="fill")
    want, got = _compare_stores(path, device)
    (ch,) = got.channels
    assert ch.reliable, ch.reasons
    assert np.abs(np.array(ch.shift_vox) - FILL_SHIFT_VOX).max() <= 1.0


@pytest.mark.parametrize("kind", ["noise", "flat"])
def test_estimate_store_negative_controls_match_numpy(tmp_path, kind, device):
    path = make_store(tmp_path / f"{kind}_dsr.ome.zarr", kind=kind)
    want, got = _compare_stores(path, device)
    assert not got.channels[0].reliable and got.channels[0].reasons


def test_estimate_store_reports_the_backend_and_timings(tmp_path, device):
    path = make_store(tmp_path / "t_dsr.ome.zarr")
    est = register.estimate_store(path, backend="torch", device=device)
    assert est.backend.startswith(f"torch:{device}")
    stages = ("open", "setup", "read", "preprocess", "correlate", "gate")
    assert set(est.timings_s) == {*stages, "total"}
    assert all(v >= 0 for v in est.timings_s.values())
    # the stages account for the total (the rest is a few ms of bookkeeping)
    spent = sum(est.timings_s[k] for k in stages)
    assert spent <= est.timings_s["total"] <= spent + 0.5
    if device == "cpu":
        assert est.device_name == "" and est.gpu_peak_mb is None
    else:
        assert est.device_name and est.gpu_peak_mb > 0
    est = register.estimate_store(path, backend="numpy")
    assert est.backend == "numpy" and est.device_name == ""
    assert est.timings_s["total"] > 0 and est.gpu_peak_mb is None


# --- negative controls: the parity checks must be able to fail -------------------


def test_negative_control_wrong_gaussian_is_caught_by_prep_parity(monkeypatch, device):
    vol = blobs(SHAPE, seed=2)
    assert_prep_parity(vol, device)
    real = rt._gaussian_weights
    monkeypatch.setattr(rt, "_gaussian_weights", lambda sigma, truncate=4.0: real(1.2))
    with pytest.raises(AssertionError, match="preprocess differs"):
        assert_prep_parity(vol, device)


def test_negative_control_shifted_torch_result_is_caught_by_parity(monkeypatch, device):
    ref, mov = pair(SHAPE, (1.35, -0.6, 2.25))
    want = register.estimate_shift(ref, mov, backend="numpy")
    assert_estimates_agree(
        want, register.estimate_shift(ref, mov, backend="torch", device=device)
    )
    real = rt.correlate
    monkeypatch.setattr(rt, "correlate", lambda r, m, a: real(r, m, a) + 0.3)
    got = register.estimate_shift(ref, mov, backend="torch", device=device)
    with pytest.raises(AssertionError, match="shifts differ"):
        assert_estimates_agree(want, got)


def test_negative_control_wrong_median_rule_is_caught_by_prep_parity(
    monkeypatch, device
):
    # two plateaus: the two middle values are 100 and 200, so the rules differ by 50
    vol = np.zeros((16, 24, 24))
    vol[4:] = 100.0
    vol[10:] = 200.0
    vol[12:14, 10:12, 10:12] = 900.0
    assert np.count_nonzero(vol) % 2 == 0
    assert_prep_parity(vol, device)
    # torch.median's rule: the LOWER of the two middle values
    monkeypatch.setattr(
        rt, "_median", lambda x: float(x.kthvalue((x.numel() + 1) // 2).values)
    )
    with pytest.raises(AssertionError, match="preprocess differs"):
        assert_prep_parity(vol, device, rel=1e-6)


# --- backend selection -----------------------------------------------------------


@pytest.fixture
def small_store(tmp_path):
    return make_store(tmp_path / "b_dsr.ome.zarr")


def test_auto_falls_back_to_numpy_when_cuda_is_not_usable(monkeypatch, small_store):
    from opym import dealias

    monkeypatch.setattr(dealias, "_cuda_usable", lambda: False)
    est = register.estimate_store(small_store, backend="auto")
    assert est.backend == "numpy" and est.device_name == ""
    assert any("numpy" in n and "auto" in n for n in est.notes), est.notes
    assert est.channels[0].reliable
    # no argument and no env means auto
    monkeypatch.delenv(register.BACKEND_ENV, raising=False)
    assert register.estimate_store(small_store).backend == "numpy"


def test_auto_falls_back_to_numpy_when_torch_cannot_be_imported(
    monkeypatch, small_store
):
    monkeypatch.setitem(sys.modules, "torch", None)  # `import torch` raises ImportError
    est = register.estimate_store(small_store, backend="auto")
    assert est.backend == "numpy"
    assert any("torch is not importable" in n for n in est.notes), est.notes
    with pytest.raises(ImportError):
        register.estimate_store(small_store, backend="torch")


def test_env_selects_the_backend_and_the_argument_beats_it(monkeypatch, small_store):
    from opym import dealias

    def boom():
        raise AssertionError("numpy must not probe CUDA")

    monkeypatch.setattr(dealias, "_cuda_usable", boom)
    monkeypatch.setenv(register.BACKEND_ENV, "numpy")
    assert register.estimate_store(small_store).backend == "numpy"
    est = register.estimate_store(small_store, backend="torch", device="cpu")
    assert est.backend == "torch:cpu"
    ref, mov = pair(SHAPE, (1.0, 1.0, 1.0))
    assert register.estimate_shift(ref, mov).reliable  # env numpy, no probe


def test_bad_backend_value_is_a_value_error(monkeypatch, small_store):
    ref = blobs()
    with pytest.raises(ValueError, match="backend"):
        register.estimate_shift(ref, ref, backend="cuda")
    with pytest.raises(ValueError, match="backend"):
        register.estimate_store(small_store, backend="gpu")
    monkeypatch.setenv(register.BACKEND_ENV, "fast")
    with pytest.raises(ValueError, match="OPYM_REGISTER_BACKEND"):
        register.estimate_store(small_store)


def test_torch_backend_falls_back_to_cpu_when_cuda_is_not_usable(
    monkeypatch, small_store
):
    from opym import dealias

    monkeypatch.setattr(dealias, "_cuda_usable", lambda: False)
    est = register.estimate_store(small_store, backend="torch")
    assert est.backend == "torch:cpu"
    assert est.channels[0].reliable


def test_low_free_gpu_memory_uses_numpy_and_says_so(monkeypatch, small_store):
    from opym import dealias

    monkeypatch.setattr(dealias, "_cuda_usable", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda dev=None: (1 << 20, 1 << 40))
    for backend in ("auto", "torch"):
        est = register.estimate_store(small_store, backend=backend)
        assert est.backend == "numpy", backend
        assert any("MiB free" in n for n in est.notes), est.notes
        assert est.channels[0].reliable


def test_the_free_memory_check_counts_the_context(monkeypatch, small_store):
    from opym import dealias

    voxels = 48 * 96 * 96
    per_vox = int(voxels * register.GPU_BYTES_PER_VOXEL * register.GPU_MEMORY_MARGIN)
    asked = []
    monkeypatch.setattr(dealias, "_cuda_usable", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    # enough for the volumes alone, not for the volumes and the context
    monkeypatch.setattr(
        torch.cuda,
        "mem_get_info",
        lambda dev=None: (asked.append(1) or per_vox + 1, 1 << 40),
    )
    be, notes = register._resolve_backend("auto", None, voxels)
    assert be.name == "numpy" and asked and "MiB free" in notes[0]


def test_a_bad_backend_argument_is_not_blamed_on_the_environment(monkeypatch):
    monkeypatch.delenv(register.BACKEND_ENV, raising=False)
    with pytest.raises(ValueError) as e:
        register.estimate_shift(
            np.zeros((8, 8, 8)), np.zeros((8, 8, 8)), backend="cuda"
        )
    assert "'cuda'" in str(e.value) and register.BACKEND_ENV not in str(e.value)
    monkeypatch.setenv(register.BACKEND_ENV, "cuda")
    with pytest.raises(ValueError, match=register.BACKEND_ENV):
        register.estimate_shift(np.zeros((8, 8, 8)), np.zeros((8, 8, 8)))


class _OomBackend(register._NumpyBackend):
    """Looks like a CUDA backend; its first volume runs out of memory."""

    name = "torch:cuda:0"
    device_name = "Fake GPU"

    def __init__(self):
        super().__init__()
        self.released = 0

    def _prep(self, vol):
        raise torch.cuda.OutOfMemoryError("CUDA out of memory. Tried to allocate 2 GiB")

    def peak_mb(self):
        return 1.0

    def alloc_peak_mb(self):
        return 1.0

    def release(self):
        self.released += 1


def test_cuda_out_of_memory_redoes_the_store_on_numpy(monkeypatch, small_store):
    bad = _OomBackend()
    monkeypatch.setattr(register, "_resolve_backend", lambda *a, **k: (bad, ["picked"]))
    want = register.estimate_store(small_store, backend="numpy")
    est = register.estimate_store(small_store, backend="auto")
    assert est.backend == "numpy" and est.device_name == ""
    assert est.gpu_peak_mb is None and est.gpu_alloc_peak_mb is None
    assert any("out of memory" in n and "redone on numpy" in n for n in est.notes)
    assert "picked" in est.notes and bad.released >= 1
    assert est.channels[0].reliable
    assert est.channels[0].shift_vox == want.channels[0].shift_vox
    assert est.timings_s["total"] > 0


def test_other_errors_on_the_gpu_are_not_swallowed(monkeypatch, small_store):
    bad = _OomBackend()

    def boom(vol):
        raise RuntimeError("CUDA error: an illegal memory access")

    bad._prep = boom
    monkeypatch.setattr(register, "_resolve_backend", lambda *a, **k: (bad, []))
    with pytest.raises(RuntimeError, match="illegal memory"):
        register.estimate_store(small_store, backend="auto")
    assert bad.released >= 1


def test_import_register_does_not_import_torch():
    code = (
        "import sys; sys.path.insert(0, sys.argv[1]);"
        "import opym.register; "
        "assert 'torch' not in sys.modules, 'torch imported';"
        "assert 'opym._register_torch' not in sys.modules"
    )
    src = str(__import__("pathlib").Path(register.__file__).resolve().parents[1])
    out = subprocess.run(
        [sys.executable, "-c", code, src], capture_output=True, text=True
    )
    assert out.returncode == 0, out.stderr


# --- chunk-parallel reads --------------------------------------------------------


def _zarr_volume(tmp_path, chunks, fill_missing=False):
    import zarr

    arr = zarr.open_array(
        str(tmp_path / "a.zarr"),
        mode="w",
        shape=(2, 2, 21, 40, 37),
        chunks=chunks,
        dtype="uint16",
        fill_value=7,
    )
    rng = np.random.default_rng(0)
    for t in range(2):
        for c in range(2):
            if fill_missing and (t, c) == (1, 1):
                continue  # never written: reads as the fill value
            arr[t, c] = rng.integers(0, 60000, (21, 40, 37), dtype=np.uint16)
    return arr


@pytest.mark.parametrize(
    "chunks", [(1, 1, 8, 16, 16), (1, 1, 21, 40, 37), (1, 1, 5, 40, 9)]
)
def test_parallel_read_is_identical_to_the_serial_read(tmp_path, chunks):
    arr = _zarr_volume(tmp_path, chunks)
    for t, c in [(0, 0), (1, 0), (0, 1)]:
        got = register._read_volume(arr, (t, c))
        assert got.dtype == np.uint16 and got.shape == (21, 40, 37)
        assert np.array_equal(got, np.asarray(arr[t, c]))


def test_parallel_read_of_an_unwritten_volume_is_the_fill_value(tmp_path):
    arr = _zarr_volume(tmp_path, (1, 1, 8, 16, 16), fill_missing=True)
    got = register._read_volume(arr, (1, 1))
    assert (got == 7).all() and np.array_equal(got, np.asarray(arr[1, 1]))


def test_read_threads_are_bounded(tmp_path, monkeypatch):
    arr = _zarr_volume(tmp_path, (1, 1, 2, 4, 4))  # hundreds of chunks
    seen = []
    real = register.ThreadPoolExecutor

    def spy(max_workers=None, **kw):
        seen.append(max_workers)
        return real(max_workers=max_workers, **kw)

    monkeypatch.setattr(register, "ThreadPoolExecutor", spy)
    got = register._read_volume(arr, (0, 0))
    assert np.array_equal(got, np.asarray(arr[0, 0]))
    assert seen and 1 <= max(seen) <= register.READ_THREADS == 16


def test_read_without_chunks_is_serial():
    arr = np.arange(2 * 2 * 8 * 8 * 8, dtype=np.uint16).reshape(2, 2, 8, 8, 8)
    assert np.array_equal(register._read_volume(arr, (1, 0)), arr[1, 0])


# --- prefetching reads ----------------------------------------------------------


class _FakeStore:
    """Volumes that are their own key; records the reads and their threads."""

    def __init__(self, fail_on=None):
        self.calls, self.threads = [], set()
        self.fail_on = fail_on

    def voxel_um(self, level=0):
        return (1.0, 1.0, 1.0)

    def volume(self, level, t, c):
        import threading

        self.calls.append((level, t, c))
        self.threads.add(threading.current_thread().name)
        if (level, t, c) == self.fail_on:
            raise OSError("unreadable chunk")
        return np.full((2, 2, 2), 100 * level + 10 * t + c, dtype=np.uint16)


def _opym_threads():
    import threading

    return [t for t in threading.enumerate() if t.name.startswith("opym-register")]


def test_read_plan_follows_the_order_estimate_levels_asks_in():
    plan, per_t = register._read_plan([0, 5], 0, [1, 2], 2, 1)
    assert per_t == 8 and len(plan) == 16
    assert plan[:8] == [(2, 0, 0), (2, 0, 1), (1, 0, 0), (1, 0, 1)] + [
        (2, 0, 0),
        (2, 0, 2),
        (1, 0, 0),
        (1, 0, 2),
    ]
    plan, per_t = register._read_plan([3], 0, [1], 1, 1)  # one level
    assert plan == [(1, 3, 0), (1, 3, 1)] and per_t == 2


def test_prefetcher_returns_the_planned_volumes_on_one_background_thread():
    store = _FakeStore()
    plan, per_t = register._read_plan([0, 1, 2], 0, [1], 2, 1)
    pre = register._Prefetcher(store, plan, per_t)
    try:
        for key in plan:
            assert (pre.volume(*key) == 100 * key[0] + 10 * key[1] + key[2]).all()
    finally:
        pre.close()
    assert store.calls == plan  # each read once, in order
    assert len(store.threads) == 1 and "MainThread" not in store.threads
    assert not _opym_threads()


def test_prefetcher_reads_at_most_one_timepoint_ahead():
    import threading

    store = _FakeStore()
    plan, per_t = register._read_plan([0, 1, 2, 3], 0, [1], 2, 1)
    assert per_t == 4
    gate = threading.Event()
    real = store.volume

    def held(level, t, c):
        gate.wait(5)
        return real(level, t, c)

    store.volume = held
    pre = register._Prefetcher(store, plan, per_t)
    try:
        assert len(pre._futures) == per_t  # queued at once, no further
        gate.set()
        pre.volume(*plan[0])
        assert len(pre._futures) <= per_t
        assert pre._next <= pre._pos + per_t
        for key in plan[1:]:
            pre.volume(*key)
            assert len(pre._futures) <= per_t
    finally:
        gate.set()
        pre.close()


def test_prefetcher_skipped_and_unplanned_volumes():
    store = _FakeStore()
    plan, per_t = register._read_plan([0, 1], 0, [1], 2, 1)
    pre = register._Prefetcher(store, plan, per_t)
    try:
        # the first timepoint ends early (featureless): its last three are never asked
        pre.volume(*plan[0])
        assert (pre.volume(*plan[4]) == 100 * 2 + 10 * 1 + 0).all()  # jumps ahead
        assert (pre.volume(7, 9, 9) == 700 + 90 + 9).all()  # not in the plan
        assert (pre.volume(*plan[5]) == 100 * 2 + 10 * 1 + 1).all()
    finally:
        pre.close()
    assert not _opym_threads()
    assert not pre._futures


def test_prefetcher_raises_the_read_error_where_it_is_asked_and_joins_its_thread():
    store = _FakeStore(fail_on=(2, 0, 1))
    plan, per_t = register._read_plan([0, 1, 2], 0, [1], 2, 1)
    pre = register._Prefetcher(store, plan, per_t)
    try:
        pre.volume(*plan[0])  # an error is not raised before its turn
        with pytest.raises(OSError, match="unreadable"):
            pre.volume(*plan[1])
    finally:
        pre.close()
    assert not _opym_threads()
    pre.close()  # idempotent
    assert len(store.calls) <= per_t + 2  # the queue was bounded and then cancelled


def test_estimate_store_closes_the_reader_when_the_backend_cannot_be_made(
    tmp_path, monkeypatch
):
    path = make_store(tmp_path / "e_dsr.ome.zarr")
    monkeypatch.setitem(sys.modules, "torch", None)
    with pytest.raises(ImportError):
        register.estimate_store(path, backend="torch")
    assert not _opym_threads()

    def boom(*a, **k):
        raise OSError("read failed")

    monkeypatch.setattr(register._Store, "volume", boom)
    with pytest.raises(OSError, match="read failed"):
        register.estimate_store(path, backend="numpy")
    assert not _opym_threads()


def test_estimate_store_with_prefetch_equals_direct_reads(tmp_path, monkeypatch):
    path = make_store(tmp_path / "p_dsr.ome.zarr", n_t=3)
    got = register.estimate_store(path, backend="numpy", timepoints=3)

    class Direct:  # the old behaviour: every volume read on the calling thread
        def __init__(self, store, plan, window):
            self._s = store

        def voxel_um(self, level=0):
            return self._s.voxel_um(level)

        def volume(self, level, t, c):
            return self._s.volume(level, t, c)

        def close(self):
            pass

    monkeypatch.setattr(register, "_Prefetcher", Direct)
    want = register.estimate_store(path, backend="numpy", timepoints=3)
    for a, b in zip(want.channels, got.channels):
        assert a.shift_vox == b.shift_vox and a.ncc_after == b.ncc_after
        assert a.ncc_before == b.ncc_before and a.timepoints_used == b.timepoints_used


# --- on a GPU --------------------------------------------------------------------


@pytest.mark.gpu
def test_gpu_recovers_the_injected_shift_and_frees_its_memory(tmp_path):
    if not _cuda_ok():
        pytest.skip("torch cannot run an FFT on a CUDA device here")
    path = make_store(tmp_path / "g_dsr.ome.zarr", n_t=3)
    torch.cuda.synchronize()
    before = torch.cuda.memory_allocated()
    est = register.estimate_store(path, backend="auto")
    assert est.backend.startswith("torch:cuda"), est.notes
    assert est.device_name and est.gpu_peak_mb and est.gpu_peak_mb > 0
    (ch,) = est.channels
    assert ch.reliable, ch.reasons
    assert np.abs(np.array(ch.shift_vox) - (2.0, -1.5, 3.0)).max() <= TOL_VOX
    assert torch.cuda.memory_allocated() == before  # nothing left on the device


@pytest.mark.gpu
def test_gpu_peak_memory_is_within_the_estimate_used_for_the_free_memory_check():
    if not _cuda_ok():
        pytest.skip("torch cannot run an FFT on a CUDA device here")
    shape = (96, 192, 192)  # 3.4 M voxels
    big = field(tuple(n + 8 for n in shape), seed=1)[4:-4, 4:-4, 4:-4]
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated()
    base_reserved = torch.cuda.memory_reserved()
    est = register.estimate_shift(big, big.copy(), backend="torch", device="cuda")
    assert est.reliable, est.reasons
    # what the device loses is the RESERVED peak, not the allocated one
    reserved = torch.cuda.max_memory_reserved() - base_reserved
    allocated = torch.cuda.max_memory_allocated() - base
    # (at 3.5 M voxels the fixed overhead of cuFFT and the 2 MiB blocks still shows:
    # 54 bytes per voxel, over the 52 measured on 50 M; the margin covers it)
    assert 0 < allocated <= reserved <= _need(big.size) - register.GPU_CONTEXT_BYTES
    assert torch.cuda.memory_allocated() == base


@pytest.mark.gpu
def test_gpu_peaks_in_the_estimate_are_reserved_and_allocated(tmp_path):
    if not _cuda_ok():
        pytest.skip("torch cannot run an FFT on a CUDA device here")
    path = make_store(tmp_path / "p_dsr.ome.zarr", n_t=2)
    est = register.estimate_store(path, backend="auto")
    assert est.backend.startswith("torch:cuda"), est.notes
    assert 0 < est.gpu_alloc_peak_mb <= est.gpu_peak_mb
    assert est.gpu_peak_mb * 2**20 <= _need(32 * 64 * 64)
