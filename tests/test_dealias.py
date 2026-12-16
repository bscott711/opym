"""opym.dealias: geometry, mask partition of unity and placement, recovery of a
band-limited object from a scan-undersampled stack (with negative controls), counts,
and the preprint Richardson-Lucy. CPU, numpy backend, small arrays.

The synthetic object: random points blurred by an anisotropic lab-frame Gaussian PSF
sampled on the raw lattice (`raw_psf`), so its spectrum fits one slab at N = 2 and 3
(theta 60, xy 0.136, fine dz 0.1, tilt on axis 2). Errors are `rms(a - b) / rms(b)`
against the fine truth. Measured values are in the comments beside each tolerance.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from opym import dealias as dl

XY, DZ, THETA = 0.136, 0.1, 60.0
SIG = (0.25, 0.15, 0.65)  # lab-frame Gaussian PSF sigma (x, y, z) in um
K = 32  # coarse planes of the synthetic stack
NV, NU = 32, 64  # camera axes (v, u): tilt on axis 2


def geom_for(axis=2, sign=1, dz=DZ):
    return dl.OPMGeometry(dz_um=dz, tilt_axis=axis, tilt_sign=sign)


def raw_psf(shape, geom, sig=SIG):
    """Lab-frame Gaussian sampled at the raw lattice, centred at index 0, sum 1."""
    th = math.radians(geom.theta_deg)
    idx = [np.fft.fftfreq(s, 1.0 / s) for s in shape]
    sh = [[-1, 1, 1], [1, -1, 1], [1, 1, -1]]
    k, a1, a2 = (a.reshape(s) for a, s in zip(idx, sh))
    u, v = (a1, a2) if geom.tilt_axis == 1 else (a2, a1)
    x = v * geom.xy_um
    y = geom.tilt_sign * u * geom.xy_um * math.cos(th) + k * geom.dz_um
    z = u * geom.xy_um * math.sin(th)
    h = np.exp(-((x / sig[0]) ** 2) / 2 - (y / sig[1]) ** 2 / 2 - (z / sig[2]) ** 2 / 2)
    return h / h.sum()


def synth(n, amp=(500.0, 1500.0), seed=0, npts=12):
    """(geom, h centred at index 0, fine truth) with L = n*K planes."""
    geom = geom_for()
    shape = (n * K, NV, NU)
    h = raw_psf(shape, geom)
    rng = np.random.default_rng(seed)
    pts = np.zeros(shape, np.float32)
    L = shape[0]
    for _ in range(npts):
        pts[
            rng.integers(L // 4, 3 * L // 4),
            rng.integers(NV // 4, 3 * NV // 4),
            rng.integers(NU // 4, 3 * NU // 4),
        ] += rng.uniform(*amp)
    truth = np.fft.ifftn(np.fft.fftn(pts) * np.fft.fftn(h)).real.astype(np.float32)
    return geom, h, truth


def nrms(a, b):
    return float(np.sqrt(np.mean((a - b) ** 2)) / np.sqrt(np.mean(b**2)))


def linear_interp(coarse, n):
    """Plain linear interpolation along k onto the fine grid (the naive route)."""
    pos = np.arange(coarse.shape[0] * n) / n
    j0 = np.minimum(np.floor(pos).astype(int), coarse.shape[0] - 1)
    j1 = np.minimum(j0 + 1, coarse.shape[0] - 1)
    w = (pos - j0)[:, None, None]
    return ((1 - w) * coarse[j0] + w * coarse[j1]).astype(np.float32)


@pytest.fixture(scope="module", params=[2, 3])
def case(request):
    n = request.param
    geom, h, truth = synth(n)
    psf = np.fft.fftshift(h)  # centre at size // 2: the PSF convention
    otf = dl.otf_abs_from_psf(psf, truth.shape)
    angle = dl.fit_slab_angle(otf, geom, n)
    return dict(
        n=n, geom=geom, psf=psf, truth=truth, otf=otf, angle=angle,
        coarse=dl.decimate(truth, n),
    )  # fmt: skip


# --- geometry ----------------------------------------------------------------------


def test_replica_vector_lab_values_and_sign():
    g = geom_for(dz=0.5)
    ky, kz = dl.replica_vector_lab(g, 1)
    assert ky == pytest.approx(2.0)
    assert kz == pytest.approx(-1.1547, abs=1e-4)
    ky, kz = dl.replica_vector_lab(geom_for(sign=-1, dz=0.5), 1)
    assert (ky, kz) == (pytest.approx(2.0), pytest.approx(1.1547, abs=1e-4))
    # the coarse step is n * the fine step
    assert dl.replica_vector_lab(geom_for(dz=0.1), 5)[0] == pytest.approx(2.0)


def test_geometry_validates():
    with pytest.raises(ValueError):
        dl.OPMGeometry(dz_um=0.1, tilt_axis=0, tilt_sign=1)
    with pytest.raises(ValueError):
        dl.OPMGeometry(dz_um=0.1, tilt_axis=1, tilt_sign=2)
    with pytest.raises(ValueError):
        dl.OPMGeometry(dz_um=0.0, tilt_axis=1, tilt_sign=1)
    g = dl.OPMGeometry(dz_um=0.1, tilt_axis=1, tilt_sign=-1)
    assert (g.xy_um, g.theta_deg, g.other_axis) == (0.136, 60.0, 2)


@pytest.mark.parametrize("axis", [1, 2])
@pytest.mark.parametrize("sign", [1, -1])
def test_raw_and_lab_frequency_maps_invert(axis, sign):
    g = geom_for(axis, sign)
    fk, fu, fv = dl.raw_freq_grid((12, 10, 14), g)
    assert fk.shape == (12, 1, 1)
    assert (fu.shape, fv.shape) == (
        ((1, 10, 1), (1, 1, 14)) if axis == 1 else ((1, 1, 14), (1, 10, 1))
    )
    kx, ky, kz = dl.lab_from_raw_freq(fk, fu, fv, g)
    fk2, fu2, fv2 = dl.raw_from_lab_freq(kx, ky, kz, g)
    for a, b in ((fk, fk2), (fu, fu2), (fv, fv2)):
        assert np.allclose(np.broadcast_to(a, np.broadcast(fk, fu, fv).shape), b)
    # the copy offset is (1/dc, 0) in raw (fk, fu)
    b_lab = dl.replica_vector_lab(g, 3)
    _, fu_b, _ = dl.raw_from_lab_freq(0.0, b_lab[0], b_lab[1], g)
    assert fu_b == pytest.approx(0.0, abs=1e-12)


@pytest.mark.parametrize("n", [2, 3, 5])
def test_interleaved_spectrum_copies_sit_k_bins_apart(n):
    rng = np.random.default_rng(1)
    coarse = rng.random((7, 5, 6)).astype(np.float32)
    fine = dl.zero_interleave(coarse, n)
    assert fine.shape == (7 * n, 5, 6)
    assert np.array_equal(dl.decimate(fine, n), coarse)
    spec = np.abs(np.fft.fftn(fine))
    assert np.allclose(spec, np.roll(spec, 7, axis=0), atol=1e-4)  # K = 7 bins
    # offset: the same magnitudes, data at planes offset::n
    f2 = dl.zero_interleave(coarse, n, offset=n - 1)
    assert np.array_equal(f2[n - 1 :: n], coarse)
    assert np.allclose(np.abs(np.fft.fftn(f2)), spec, atol=1e-4)


# --- masks -------------------------------------------------------------------------


def rolled_sum(mask, n, k):
    return sum(np.roll(mask, m * k, axis=0) for m in range(n))


@pytest.mark.parametrize("axis", [1, 2])
@pytest.mark.parametrize("sign", [1, -1])
@pytest.mark.parametrize("n", [2, 3, 4])
@pytest.mark.parametrize("soft", [0.0, 0.3, 1.0])
@pytest.mark.parametrize("angle", [-40.0, 0.0, 9.3, 90.0])
def test_slab_mask_is_a_partition_of_unity(axis, sign, n, soft, angle):
    g = geom_for(axis, sign)
    shape = (n * 9, 6, 8)
    m = dl.slab_mask(shape, g, n, angle, soft=soft)
    assert m.dtype == np.float32
    assert m.shape[g.other_axis] == 1 and m.shape[0] == shape[0]
    assert m.min() >= 0 and m.max() <= 1
    assert np.abs(rolled_sum(m, n, 9) - 1.0).max() < 1e-6


def test_slab_mask_hard_values_are_binary_and_bump_adds():
    g = geom_for()
    m = dl.slab_mask((40, 8, 16), g, 4, 5.0)
    assert set(np.unique(m)) <= {0.0, 1.0}
    assert np.array_equal(m, dl.slab_mask((40, 8, 16), g, 4, 2.0, bump_deg=3.0))
    with pytest.raises(ValueError):  # centre line parallel to the copy offset
        dl.slab_mask((40, 8, 16), g, 4, -30.0)  # th 60, s +1: b is at -30 deg
    with pytest.raises(ValueError):
        dl.slab_mask((41, 8, 16), g, 4, 5.0)  # not a multiple of n


@pytest.mark.parametrize("soft", [0.0, 0.5])
def test_slab_mask_placement(soft):
    n, kk = 3, 24
    g = geom_for()
    shape = (n * kk, 8, 40)
    angle = 25.0
    m = dl.slab_mask(shape, g, n, angle, soft=soft)[:, 0, :]  # (L, n_u)
    assert m[0, 0] == pytest.approx(1.0)  # DC kept
    assert m[kk, 0] == pytest.approx(0.0, abs=1e-6)  # the first copy's centre b
    assert m[-kk, 0] == pytest.approx(0.0, abs=1e-6)  # and the other neighbour
    # points on the centre line fk = sigma * fu are kept (non-zero sigma, in range)
    a, th = math.radians(angle), math.radians(g.theta_deg)
    sigma = math.cos(a) / (
        g.tilt_sign * math.cos(a) * math.cos(th) + math.sin(a) * math.sin(th)
    )
    fk = np.fft.fftfreq(shape[0], g.dz_um)
    fu = np.fft.fftfreq(shape[2], g.xy_um)
    checked = 0
    for j in range(1, shape[2]):
        target = sigma * fu[j]
        if abs(target) < 0.45 / g.dz_um:
            i = int(np.argmin(np.abs(fk - target)))
            assert m[i, j] == pytest.approx(1.0), (j, i)
            checked += 1
    assert checked > 5
    # a point off the line by one band is dropped
    j = 3
    i_off = int(np.argmin(np.abs(fk - (sigma * fu[j] + 1.0 / (n * g.dz_um)))))
    assert m[i_off, j] == pytest.approx(0.0, abs=1e-6)


def test_fit_slab_angle_recovers_a_known_centre_line(case):
    # the chord midpoints of the Gaussian OTF (spectral covariance diag(sy^2, sz^2)
    # in lab (ky, kz)) along b = (1, -s*cot) lie on the line m with m . S^-1 b = 0,
    # i.e. direction (s*cot/sz^2, 1/sy^2): compare with that analytic line
    g, n, otf = case["geom"], case["n"], case["otf"]
    th = math.radians(g.theta_deg)
    cot = math.cos(th) / math.sin(th)
    sy, sz = (1 / (2 * math.pi * s) for s in SIG[1:])
    alpha_exp = math.degrees(math.atan2(1 / sy**2, g.tilt_sign * cot / sz**2))
    assert case["angle"] == pytest.approx(
        alpha_exp, abs=0.2
    )  # measured 5.24 / 5.30 vs 5.31
    assert -90 < dl.fit_slab_angle(otf, g, n, floor=1e-2) <= 90


def test_default_floor_is_1e_2():
    import inspect

    for fn in (dl.fit_slab_angle, dl.otf_mask, dl.dealias):
        assert inspect.signature(fn).parameters["floor"].default == 1e-2


def test_fit_slab_angle_default_floor_survives_a_measured_noise_floor(case):
    # a measured |OTF| has a noise floor near 1e-3 of DC: add seeded random magnitudes
    # (rms 1.1e-3, as measured on the real PSF) to the noise-free |OTF|. At the default
    # floor (1e-2) the fitted angle stays within TOL_DEG of the noise-free angle; at
    # floor 1e-3 the support is noise and the angle deviates by more than MARGIN_DEG.
    # Measured (N = 2 / 3): noise-free 5.24 / 5.30 deg; default floor on noisy 5.25 /
    # 5.33 (deviation 0.01 / 0.03); floor 1e-3 on noisy -89.98 / +89.90 (95 / 85 off).
    g, n, otf = case["geom"], case["n"], case["otf"]
    rng = np.random.default_rng(7)
    noise = 1.1e-3 * np.abs(rng.standard_normal(otf.shape))  # rms 1.1e-3
    noisy = (otf + noise.astype(np.float32)).astype(np.float32)
    ref = dl.fit_slab_angle(otf, g, n)
    at_default = dl.fit_slab_angle(noisy, g, n)
    at_1e3 = dl.fit_slab_angle(noisy, g, n, floor=1e-3)
    TOL_DEG, MARGIN_DEG = 0.5, 5.0
    assert abs(at_default - ref) < TOL_DEG, (ref, at_default)
    assert abs(at_1e3 - ref) > MARGIN_DEG, (ref, at_1e3)


@pytest.mark.parametrize("axis", [1, 2])
@pytest.mark.parametrize("n", [2, 3])
@pytest.mark.parametrize("power", [None, 2.0])
def test_otf_mask_is_a_partition_of_unity(axis, n, power):
    g = geom_for(axis)
    shape = (n * 12, 10, 12)
    otf = dl.otf_abs_from_psf(np.fft.fftshift(raw_psf(shape, g)), shape)
    m = dl.otf_mask(otf, g, n, power=power, angle_deg=10.0)
    assert m.shape == shape and m.dtype == np.float32
    assert m.min() >= 0 and m.max() <= 1
    assert np.abs(rolled_sum(m, n, 12) - 1.0).max() < 1e-6
    if power is None:
        assert set(np.unique(m)) <= {0.0, 1.0}
    assert m[0, 0, 0] == pytest.approx(1.0, abs=1e-5)  # DC


def test_otf_mask_partition_holds_with_exact_ties():
    g = geom_for()
    n, shape = 3, (36, 6, 8)
    flat = np.ones(shape, np.float32)  # every copy ties everywhere
    m = dl.otf_mask(flat, g, n, angle_deg=10.0)
    assert np.abs(rolled_sum(m, n, 12) - 1.0).max() == 0.0


# --- recovery ----------------------------------------------------------------------

# recovery tolerance; measured at N = 2 / 3: slab 1.4e-7 / 5.9e-5, soft 0.3
# 2.6e-7 / 2.7e-4
TOL = 1e-3
K_CTRL = 20  # a control must be at least this many times worse than the recovery


def test_recovery_slab_and_otf(case):
    n, g, truth, coarse = case["n"], case["geom"], case["truth"], case["coarse"]
    for kw in (
        dict(mask="slab", angle_deg=case["angle"]),
        dict(mask="slab", angle_deg=case["angle"], soft=0.3),
        dict(mask="slab", psf=case["psf"]),  # angle fitted inside
        dict(mask="otf", psf=case["psf"]),
        dict(mask="otf", psf=case["psf"], otf_power=2.0),
    ):
        rec = dl.dealias(coarse, n, g, backend="numpy", **kw)
        assert rec.shape == truth.shape and rec.dtype == np.float32
        assert nrms(rec, truth) < TOL, kw


def test_otf_mask_recovers_where_a_bad_slab_angle_fails(case):
    # the OTF-argmax decides wherever there is signal; the slab angle only matters
    # in the noise-only region. A fk-only low-pass slab alone is not enough (below).
    n, g, truth, coarse = case["n"], case["geom"], case["truth"], case["coarse"]
    # the synthetic OTF is noise-free, so its signal reaches below the default floor
    # (1e-2): floor=1e-3 keeps this test about the argmax region, not the default
    otf_rec = dl.dealias(
        coarse,
        n,
        g,
        mask="otf",
        psf=case["psf"],
        angle_deg=90.0,
        floor=1e-3,
        backend="numpy",
    )
    slab_rec = dl.dealias(coarse, n, g, mask="slab", angle_deg=90.0, backend="numpy")
    # measured: otf 1.6e-3 / 2.2e-3, the same slab alone 0.039 / 0.22 (N = 2 / 3)
    assert nrms(otf_rec, truth) < 5e-3
    assert nrms(slab_rec, truth) > 10 * nrms(otf_rec, truth)


def test_negative_controls_fail_the_same_tolerance(case):
    n, g, truth, coarse = case["n"], case["geom"], case["truth"], case["coarse"]
    good = nrms(
        dl.dealias(coarse, n, g, mask="slab", angle_deg=case["angle"], backend="numpy"),
        truth,
    )
    assert good < TOL
    wrong_sign = dl.dealias(
        coarse, n, geom_for(sign=-1), mask="slab", angle_deg=case["angle"],
        backend="numpy",
    )  # fmt: skip
    no_tilt = dl.dealias(coarse, n, g, mask="slab", angle_deg=90.0, backend="numpy")
    interp = linear_interp(coarse, n)
    for name, rec in (
        ("wrong sign", wrong_sign),
        ("no tilt", no_tilt),
        ("linear", interp),
    ):
        err = nrms(rec, truth)
        assert err > TOL, name
        assert err > K_CTRL * max(good, 1e-9), name
    # measured: wrong sign 0.47 / 0.73, no tilt 0.039 / 0.22, linear 0.11 / 0.25


def test_offset_places_the_planes_on_the_fine_grid(case):
    n, g, truth = case["n"], case["geom"], case["truth"]
    for off in range(n):
        coarse = dl.decimate(truth, n, off)
        rec = dl.dealias(
            coarse, n, g, mask="slab", angle_deg=case["angle"], offset=off,
            backend="numpy",
        )  # fmt: skip
        assert nrms(rec, truth) < TOL, off


def test_dealias_argument_errors(case):
    n, g, coarse = case["n"], case["geom"], case["coarse"]
    with pytest.raises(ValueError):
        dl.dealias(coarse, n, g, mask="slab", backend="numpy")  # no angle, no psf
    with pytest.raises(ValueError):
        dl.dealias(coarse, n, g, mask="otf", backend="numpy")  # no psf
    with pytest.raises(ValueError):
        dl.dealias(coarse, n, g, mask="nope", angle_deg=1.0, backend="numpy")
    with pytest.raises(ValueError):
        dl.dealias(coarse, n, g, mask="slab", angle_deg=1.0, backend="cupy")
    for floor in (0.0, -1e-2):  # floor 0 would break the partition (all-zero coset)
        with pytest.raises(ValueError):
            dl.dealias(coarse, n, g, mask="otf", psf=case["psf"], floor=floor)
        with pytest.raises(ValueError):
            dl.fit_slab_angle(case["otf"], g, n, floor=floor)
        with pytest.raises(ValueError):  # angle given: otf_mask's own check
            dl.otf_mask(case["otf"], g, n, floor=floor, angle_deg=10.0)


def test_library_default_backend_is_numpy():
    # torch/CUDA are opt-in: a library call must not open a CUDA context on the
    # shared GPUs unasked
    import inspect

    for fn in (dl.dealias, dl.rl_decimated):
        assert inspect.signature(fn).parameters["backend"].default == "numpy"
    assert "pad_planes" not in inspect.signature(dl.dealias).parameters


# --- counts ------------------------------------------------------------------------


def test_counts_are_preserved_and_rescale_flag(case):
    n, g, truth, coarse = case["n"], case["geom"], case["truth"], case["coarse"]
    kw = dict(mask="slab", angle_deg=case["angle"], backend="numpy")
    rec = dl.dealias(coarse, n, g, **kw)
    assert abs(rec.sum() / truth.sum() - 1.0) < 1e-3
    assert rec.mean() == pytest.approx(coarse.mean(), rel=1e-5)  # exact: DC is kept
    raw = dl.dealias(coarse, n, g, rescale=False, **kw)
    assert raw.mean() == pytest.approx(coarse.mean() / n, rel=1e-5)
    assert np.allclose(raw * n, rec, atol=1e-3 * np.abs(rec).max())


# --- preprint Richardson-Lucy ------------------------------------------------------


@pytest.fixture(scope="module")
def rl_case():
    n = 3
    geom, h, truth = synth(n, amp=(2e4, 4e4))
    rng = np.random.default_rng(5)
    coarse = rng.poisson(np.maximum(dl.decimate(truth, n), 0)).astype(np.float32)
    psf = np.fft.fftshift(h)
    c = [s // 2 for s in psf.shape]
    psf = psf[c[0] - 20 : c[0] + 21, c[1] - 7 : c[1] + 8, c[2] - 20 : c[2] + 21]
    return dict(n=n, truth=truth, coarse=coarse, psf=psf)


def test_rl_reblurred_beats_linear_interpolation(rl_case):
    n, truth, coarse, psf = (rl_case[k] for k in ("n", "truth", "coarse", "psf"))
    u, r = dl.rl_decimated(coarse, psf, n, 20, background=0.0, backend="numpy")
    assert u.shape == r.shape == truth.shape and r.dtype == np.float32
    assert u.min() >= 0
    lin = nrms(linear_interp(coarse, n), truth)
    rl = nrms(r, truth)
    assert rl < 0.8 * lin  # measured 0.176 vs 0.274 (20 iterations)
    # flux: H u (blur, then keep the acquired planes) matches the data within 1%
    assert abs(r[::n].sum() / coarse.sum() - 1.0) < 0.01  # measured 1.0000


def test_rl_normalize_is_a_1_over_n_scale_here(rl_case):
    # RL divided by a constant c is the unnormalised iterate times 1/c, and the mean
    # of H^T(1) is about 1/n in the interior. Here dividing by H^T(1) acts as that 1/n
    # scale only because the object sits in the middle half of the volume: n*H^T(1)
    # does fall to about 0.025 at the faces, but no signal is there.
    n, truth, coarse, psf = (rl_case[k] for k in ("n", "truth", "coarse", "psf"))
    _, r1 = dl.rl_decimated(coarse, psf, n, 5, background=0.0, backend="numpy")
    _, r0 = dl.rl_decimated(
        coarse, psf, n, 5, background=0.0, normalize=False, backend="numpy"
    )
    assert np.isfinite(r0).all() and np.isfinite(r1).all()
    # without H^T(1) the flux is about 1/n (measured 0.3326 vs 1/3)
    assert abs(r0[::n].sum() / coarse.sum() - 1.0 / n) < 0.02
    # n * r0 matches r1 within 1% nrms (measured 0.3523 vs 0.3530, 5 iterations)
    assert abs(nrms(n * r0, truth) / nrms(r1, truth) - 1.0) < 0.01


def test_rl_options(rl_case):
    n, coarse, psf = rl_case["n"], rl_case["coarse"], rl_case["psf"]
    # background is subtracted and clamped; outputs carry no offset
    _, r = dl.rl_decimated(coarse + 100.0, psf, n, 3, backend="numpy")
    _, r_ref = dl.rl_decimated(coarse, psf, n, 3, background=0.0, backend="numpy")
    assert np.allclose(r, r_ref, rtol=1e-4, atol=1e-4)
    # data below the background clamp to 0: the back half of the planes at 40 with
    # background 100 gives what zeros there give (measured exact, max diff 0)
    low = np.zeros(coarse.shape, bool)
    low[coarse.shape[0] // 2 :] = True
    below = np.where(low, 40.0, coarse + 100.0).astype(np.float32)
    zeroed = np.where(low, 0.0, coarse).astype(np.float32)
    _, r_low = dl.rl_decimated(below, psf, n, 3, backend="numpy")
    _, r_zero = dl.rl_decimated(zeroed, psf, n, 3, background=0.0, backend="numpy")
    assert np.allclose(r_low, r_zero, rtol=1e-4, atol=1e-4)
    assert not np.allclose(r_zero, r_ref, rtol=1e-2, atol=1e-2)  # the region matters
    # callback sees every iteration; the last u equals the returned u
    seen = []
    u, _ = dl.rl_decimated(
        coarse, psf, n, 4, background=0.0, backend="numpy",
        callback=lambda i, x: seen.append((i, x)),
        return_reblurred=False,
    )  # fmt: skip
    assert [i for i, _ in seen] == [1, 2, 3, 4]
    assert np.array_equal(seen[-1][1], u)
    assert (
        dl.rl_decimated(coarse, psf, n, 1, backend="numpy", return_reblurred=False)[1]
        is None
    )
    # init: a given start is used (floored at 1e-6 * its max). A flat start of any
    # level gives the same first step (the level cancels), a shaped one does not
    # (measured nrms vs the default start: flat 2.0e-7, truth 1.15)
    kw = dict(background=0.0, backend="numpy", return_reblurred=False)
    u_def, _ = dl.rl_decimated(coarse, psf, n, 1, **kw)
    shape = (coarse.shape[0] * n, *coarse.shape[1:])
    u_flat, _ = dl.rl_decimated(
        coarse, psf, n, 1, init=np.full(shape, 2.0, np.float32), **kw
    )
    u_shaped, _ = dl.rl_decimated(coarse, psf, n, 1, init=rl_case["truth"], **kw)
    assert np.isfinite(u_flat).all() and np.isfinite(u_shaped).all()
    assert nrms(u_flat, u_def) < 1e-4
    assert nrms(u_shaped, u_def) > 0.5
    with pytest.raises(ValueError):
        dl.rl_decimated(coarse, psf, n, 1, pad=-1, backend="numpy")
    # the PSF step must equal the fine step
    with pytest.raises(ValueError):
        dl.rl_decimated(
            coarse, psf, n, 1, psf_dz_um=0.5, fine_dz_um=0.1, backend="numpy"
        )
    with pytest.raises(ValueError):
        dl.rl_decimated(coarse, psf, n, 1, psf_dz_um=0.1, backend="numpy")
    dl.rl_decimated(coarse, psf, n, 1, psf_dz_um=0.1, fine_dz_um=0.1, backend="numpy")
    with pytest.raises(ValueError):
        dl.rl_decimated(coarse, psf, n, 0, backend="numpy")


# --- GPU ---------------------------------------------------------------------------


@pytest.mark.gpu
def test_torch_backend_matches_numpy(case, rl_case):
    """Run with `CUDA_VISIBLE_DEVICES=0` (the shared GPUs): numpy == torch (float32)."""
    pytest.importorskip("torch")
    n, g, coarse = case["n"], case["geom"], case["coarse"]
    kw = dict(mask="slab", angle_deg=case["angle"])
    a = dl.dealias(coarse, n, g, backend="numpy", **kw)
    b = dl.dealias(coarse, n, g, backend="torch", **kw)
    assert np.abs(a - b).max() < 1e-3 * np.abs(a).max()
    args = (rl_case["coarse"], rl_case["psf"], rl_case["n"], 5)
    _, ra = dl.rl_decimated(*args, background=0.0, backend="numpy")
    _, rb = dl.rl_decimated(*args, background=0.0, backend="torch")
    assert np.abs(ra - rb).max() < 1e-3 * np.abs(ra).max()
