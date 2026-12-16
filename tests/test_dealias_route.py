"""opym.dealias_route: arbitrary-pitch recovery (equal to `dealias` at integer
factors, counts kept), the exact raw -> lab resampler against an analytic
band-limited object (negative controls: linear interpolation, wrong shear sign), the
PetaKit DSR grid formula, the PSF helpers, and the device-resident route with a
stand-in deconvolution. CPU: numpy, and torch on CPU where torch is installed.
GPU-marked: residency (no host transfer inside `plan(...)`) and CUDA == numpy.

Objects are sums of lab-frame Gaussians evaluated at the raw sample positions
(`y = k*dz - u*xy*cos(th)`, `z = u*xy*sin(th)`, `x = v*xy`; staged frame, tilt
sign -1). Errors are `rms(a - b) / rms(b)`. Measured values are beside each bound.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from opym import dealias as dl
from opym import dealias_route as dr

XY, TH = 0.136, math.radians(60.0)
SIG = (0.35, 0.3, 0.6)  # lab x, y, z sigma (um): band-limited at the 0.136 grid


def staged(dz, sign=-1):
    return dl.OPMGeometry(dz_um=dz, tilt_axis=2, tilt_sign=sign)


def blobs_lab(y, z, x, centres, sig=SIG):
    out = 0.0
    for cy, cz, cx, a in centres:
        out = out + a * np.exp(
            -(((x - cx) / sig[0]) ** 2) / 2
            - ((y - cy) / sig[1]) ** 2 / 2
            - ((z - cz) / sig[2]) ** 2 / 2
        )
    return out


def raw_blobs(shape, dz, centres, sign=-1, sig=SIG):
    K, V, U = shape
    k = np.arange(K)[:, None, None]
    v = np.arange(V)[None, :, None]
    u = np.arange(U)[None, None, :]
    y = k * dz + sign * u * XY * math.cos(TH)
    z = u * XY * math.sin(TH)
    return blobs_lab(y, z, v * XY, centres, sig) * np.ones(shape)


def centres_for(K, dz, U):
    """Three blobs well inside the hull of a (K, ., U) stack at step dz."""
    kc, uc = (K - 1) / 2, (U - 1) / 2
    cy, cz = kc * dz - uc * XY * math.cos(TH), uc * XY * math.sin(TH)
    return [
        (cy, cz, 8 * XY, 1000.0),
        (cy + 0.8, cz - 0.5, 6 * XY, 700.0),
        (cy - 0.9, cz + 0.4, 10 * XY, 800.0),
    ]


def on_grid(grid, centres, sig=SIG):
    y, z = grid.y_um(), grid.z_um()
    x = np.arange(grid.shape[1]) * XY
    return blobs_lab(y[None, None, :], z[:, None, None], x[None, :, None], centres, sig)


def nrms(a, b, m=None):
    m = np.ones(b.shape, bool) if m is None else m
    return float(np.sqrt(np.mean((a - b)[m] ** 2)) / np.sqrt(np.mean(b[m] ** 2)))


# --- pitch arithmetic ------------------------------------------------------------


def test_pitch_ratio_and_tiling_rule():
    assert dr.pitch_ratio(0.5, 0.136) == (125, 34)
    assert dr.pitch_ratio(0.1, 0.136) == (25, 34)
    assert dr.pitch_ratio(0.136, 0.136) == (1, 1)
    assert dr.pitch_ratio(0.5, 0.1) == (5, 1)
    with pytest.raises(ValueError):
        dr.pitch_ratio(math.pi, 1.0, max_den=10)
    # Kp: smallest multiple of q >= K (then >= min_out); Lout = Kp*p/q exactly
    assert dr._tiling(141, 125, 34) == (170, 625)
    assert dr._tiling(141, 125, 34, min_out=800) == (238, 875)
    assert dr._tiling(60, 5, 1) == (60, 300)


# --- arbitrary-pitch recovery ----------------------------------------------------


@pytest.mark.parametrize("n", [2, 3, 5])
@pytest.mark.parametrize(
    "kind",
    ["slab_angle", "slab_fit", "otf", "otf_soft", "otf_axis1"],
)
def test_recover_to_pitch_equals_dealias_at_integer_n(n, kind):
    rng = np.random.default_rng(n)
    K, V, U = 14, 10, 22
    axis = 1 if kind == "otf_axis1" else 2
    fine = dl.OPMGeometry(dz_um=0.1, tilt_axis=axis, tilt_sign=-1)
    coarse_g = dl.OPMGeometry(dz_um=n * 0.1, tilt_axis=axis, tilt_sign=-1)
    shp = (K, V, U) if axis == 2 else (K, U, V)
    coarse = rng.random(shp).astype(np.float32)
    psf = rng.random((9, 7, 5)).astype(np.float32)
    kw = {
        "slab_angle": dict(mask="slab", angle_deg=-8.0),
        "slab_fit": dict(mask="slab", psf=psf),
        "otf": dict(mask="otf", psf=psf),
        "otf_soft": dict(mask="otf", psf=psf, otf_power=2.0),
        "otf_axis1": dict(mask="otf", psf=psf),
    }[kind]
    a = dl.dealias(coarse, n, fine, **kw)
    b = dr.recover_to_pitch(coarse, coarse_g, 0.1, **kw)
    assert b.shape == a.shape
    assert np.abs(a - b).max() <= 1e-5 * np.abs(a).max()  # measured <= 2.3e-7


@pytest.mark.parametrize("step,out", [(0.5, 0.136), (0.3, 0.136), (0.1, 0.136)])
def test_recover_to_pitch_keeps_counts_at_any_pitch(step, out):
    rng = np.random.default_rng(1)
    coarse = rng.random((23, 6, 12)).astype(np.float32) * 100
    psf = rng.random((7, 5, 5)).astype(np.float32)
    g = staged(step)
    for mask in ("otf", "slab", None):
        kw = dict(psf=psf) if mask else {}
        b = dr.recover_to_pitch(coarse, g, out, mask=mask, crop=False, **kw)
        # integral kept: sum(out)*o == sum(coarse)*dc (mean over Lout == mean over Kp)
        assert b.sum() * out == pytest.approx(coarse.sum() * step, rel=1e-5)
    p, q = dr.pitch_ratio(step, out)
    assert b.shape[0] == dr._tiling(23, p, q)[1]
    cropped = dr.recover_to_pitch(coarse, g, out, mask=None)
    assert cropped.shape[0] == math.ceil(23 * step / out - 1e-9)


def test_recover_to_pitch_downsampling_is_the_ideal_lowpass():
    """0.1 -> 0.136 um with no mask: a smooth object comes out sampled exactly."""
    shape = (90, 8, 40)
    cents = centres_for(*shape[:1], 0.1, shape[2])
    f = raw_blobs(shape, 0.1, cents)
    out = dr.recover_to_pitch(f, staged(0.1), XY, mask=None)
    truth = raw_blobs((out.shape[0], 8, 40), XY, cents)
    assert nrms(out, truth) < 1e-5  # measured 1.4e-7


def test_recover_to_pitch_non_integer_recovers_and_beats_linear():
    """0.3 um coarse -> 0.136 um (ratio 75/34): slab and otf masks recover the
    object; linear interpolation along k (the naive route) is far worse."""
    K, V, U = 24, 12, 40
    cents = centres_for(K, 0.3, U)
    coarse = raw_blobs((K, V, U), 0.3, cents)
    g = staged(0.3)
    psf = raw_blobs(
        (31, 9, 11), XY, [(15 * XY - 5 * XY * 0.5, 5 * XY * 0.866, 4 * XY, 1)]
    )
    slab = dr.recover_to_pitch(coarse, g, XY, mask="slab", angle_deg=0.0)
    otf = dr.recover_to_pitch(coarse, g, XY, mask="otf", psf=psf)
    L = slab.shape[0]
    truth = raw_blobs((L, V, U), XY, cents)
    pos = np.arange(L) * XY / 0.3
    j0 = np.minimum(np.floor(pos).astype(int), K - 1)
    j1 = np.minimum(j0 + 1, K - 1)
    w = (pos - j0)[:, None, None]
    lin = (1 - w) * coarse[j0] + w * coarse[j1]
    inner = slice(4, L - 8)  # away from the k faces (the zero padding)
    e_slab = nrms(slab[inner], truth[inner])
    e_otf = nrms(otf[inner], truth[inner])
    e_lin = nrms(lin[inner], truth[inner])
    # the Gaussian object is not strictly inside one slab (kz tail at the band
    # edge cot/(2*0.3) ~ exp(-6.5)): that, not the method, sets the 1e-3 level
    assert e_slab < 5e-3  # measured 1.2e-3
    assert e_otf < 5e-3  # measured 1.4e-3
    assert e_lin > 20 * max(e_slab, e_otf)  # measured 0.060


def test_recover_to_pitch_argument_errors():
    c = np.zeros((6, 4, 8), np.float32)
    g = staged(0.5)
    with pytest.raises(ValueError):
        dr.recover_to_pitch(c, g, XY, mask="otf")  # no psf
    with pytest.raises(ValueError):
        dr.recover_to_pitch(c, g, XY, mask="slab")  # no angle, no psf
    with pytest.raises(ValueError):
        dr.recover_to_pitch(c, g, XY, mask="bogus", angle_deg=0.0)
    with pytest.raises(ValueError):
        dr.recover_to_pitch(c, g, XY, mask="slab", angle_deg=0.0, pad_planes=-1)
    with pytest.raises(ValueError):
        dr.recover_to_pitch(c, g, XY, mask="slab", angle_deg=0.0, floor=0.0)


# --- PetaKit DSR grid ------------------------------------------------------------


@pytest.mark.parametrize(
    "dz,shape,expect",
    [
        # PetaKit output sizes of deskewRotateFrame3D on synthetic stacks (probe run)
        (0.1, (20, 48, 64), (51, 48, 45)),
        (0.5, (20, 48, 64), (51, 48, 101)),
        (0.54, (20, 48, 64), (51, 48, 107)),
        (0.1, (40, 64, 96), (78, 64, 76)),
        (0.5, (40, 64, 96), (78, 64, 191)),
        # the cell_003 c0 DSR TIFF written by PetaKit, and a full frame
        (0.1, (300, 512, 490), (419, 512, 464)),
        (0.5, (141, 2048, 490), (419, 2048, 759)),
    ],
)
def test_lab_grid_shape_is_petakits(dz, shape, expect):
    assert dr.lab_grid(staged(dz), shape).shape == expect


def test_lab_grid_origin_formula():
    """`C = cos*u - (dz/xy)*k + cC`, `P = sin*u + cP` with the documented constants;
    PetaKit itself was checked on synthetic blobs (PetaKit's DSR output against this
    grid: cross-correlation offset 0.000 voxel on all axes at dz 0.1 and 0.5)."""
    g = staged(0.1)
    grid = dr.lab_grid(g, (40, 64, 96))
    cC, cP = grid.y0_um / XY, -grid.z0_um / XY
    assert cC == pytest.approx(28.2540, abs=1e-3)  # PetaKit impulse fit 28.093 (slope
    assert cP == pytest.approx(-2.3501, abs=1e-3)  # -0.7289 vs -0.7353), -2.328
    # a raw point lands where the forward map says
    k, u = 17.0, 41.0
    y = k * 0.1 - u * XY * 0.5
    z = u * XY * math.sin(TH)
    C = (grid.y0_um - y) / XY
    P = (z - grid.z0_um) / XY
    assert C == pytest.approx(0.5 * u - (0.1 / XY) * k + cC)
    assert P == pytest.approx(math.sin(TH) * u + cP)
    with pytest.raises(ValueError):
        dr.lab_grid(staged(0.1, sign=1), (40, 64, 96))


def test_lab_grid_other_pitch_keeps_centre():
    g = staged(0.5)
    a = dr.lab_grid(g, (40, 64, 96))
    b = dr.lab_grid(g, (40, 64, 96), pitch_um=0.1)
    assert b.y_um().mean() == pytest.approx(a.y_um().mean())
    assert b.z_um().mean() == pytest.approx(a.z_um().mean())
    assert b.shape[1] == a.shape[1]


# --- exact raw -> lab resampler ----------------------------------------------------


@pytest.fixture(scope="module")
def blob_case():
    shape = (60, 16, 48)
    cents = centres_for(shape[0], XY, shape[2])
    f = raw_blobs(shape, XY, cents)
    grid = dr.lab_grid(staged(XY), shape)
    return dict(shape=shape, cents=cents, f=f, grid=grid, truth=on_grid(grid, cents))


def test_raw_to_lab_matches_the_analytic_object(blob_case):
    c = blob_case
    out = dr.raw_to_lab(c["f"], staged(XY), c["grid"])
    assert out.shape == c["grid"].shape and out.dtype == np.float32
    sup = out != 0
    assert nrms(out, c["truth"], sup) < 1e-4  # measured 4.1e-6


def test_raw_to_lab_negative_controls(blob_case):
    """Linear interpolation at the same source positions is clearly worse; data with
    the opposite shear sign fail."""
    from scipy.ndimage import map_coordinates

    c = blob_case
    grid, truth = c["grid"], c["truth"]
    out = dr.raw_to_lab(c["f"], staged(XY), grid)
    sup = out != 0
    P, R, C = np.meshgrid(*[np.arange(s) for s in grid.shape], indexing="ij")
    u = grid.z_um()[P] / (XY * math.sin(TH))
    k = (grid.y_um()[C] + u * XY * math.cos(TH)) / XY
    lin = map_coordinates(c["f"], [k, R.astype(float), u], order=1) * sup
    e_exact, e_lin = nrms(out, truth, sup), nrms(lin, truth, sup)
    assert e_lin > 1e-2  # measured 1.7e-2
    assert e_lin > 1000 * e_exact
    wrong = raw_blobs(c["shape"], XY, c["cents"], sign=+1)
    e_wrong = nrms(dr.raw_to_lab(wrong, staged(XY), grid), truth, sup)
    assert e_wrong > 0.5  # measured 1.3


def test_raw_to_lab_support_and_options(blob_case):
    c = blob_case
    grid = c["grid"]
    a = dr.raw_to_lab(c["f"], staged(XY), grid)
    b = dr.raw_to_lab(c["f"], staged(XY), grid, support=False)
    inside = a != 0
    assert np.array_equal(a[inside], b[inside])
    assert 0.5 < inside.mean() < 0.9  # the sheared hull inside the box
    # the band-limited object has nothing beyond the output band: low-pass is a no-op
    nolp = dr.raw_to_lab(c["f"], staged(XY), grid, lowpass=False)
    assert nrms(nolp, a, inside) < 1e-5
    with pytest.raises(ValueError):
        dr.raw_to_lab(c["f"], staged(0.1), grid)  # pitch mismatch
    with pytest.raises(ValueError):
        dr.raw_to_lab(c["f"], staged(XY, sign=1), grid)
    with pytest.raises(ValueError):
        dr.raw_to_lab(c["f"], staged(XY), grid, guard=-1)


# --- PSF helpers -------------------------------------------------------------------


def test_psf_to_pitch():
    psf = raw_blobs(
        (41, 7, 7), 0.1, [(20 * 0.1 - 3 * XY * 0.5, 3 * XY * 0.866, 3 * XY, 1)]
    )
    same = dr.psf_to_pitch(psf, 0.1, 0.1)
    assert np.allclose(same, psf / psf.sum(), atol=1e-6 * same.max())
    out = dr.psf_to_pitch(psf, 0.1, XY)
    assert out.shape == (29, 7, 7)  # 20*0.1/0.136 = 14.7 -> 14 each side
    assert out.sum() == pytest.approx(1.0, rel=1e-5)
    kc = 20 * 0.1  # the centre plane stays at the centre
    cy = kc - 3 * XY * 0.5
    want = raw_blobs((29, 7, 7), XY, [(cy - (kc - 14 * XY), 3 * XY * 0.866, 3 * XY, 1)])
    assert nrms(out, want / want.sum()) < 1e-5  # measured 2.7e-8


def test_psf_to_lab_is_the_lab_psf_centred():
    sig = (0.3, 0.25, 0.5)
    nk, nv, nu = 41, 9, 41
    kc, uc, vc = nk // 2, nu // 2, nv // 2
    yc, zc = kc * 0.1 - uc * XY * 0.5, uc * XY * math.sin(TH)
    raw = raw_blobs((nk, nv, nu), 0.1, [(yc, zc, vc * XY, 1.0)], sig=sig)
    lab, grid = dr.psf_to_lab(raw, 0.1, staged(0.5))
    assert lab.shape == grid.shape and all(s % 2 == 1 for s in lab.shape)
    assert lab.sum() == pytest.approx(1.0, rel=1e-5)
    c = tuple(s // 2 for s in lab.shape)
    assert np.unravel_index(np.argmax(lab), lab.shape) == c
    assert grid.y_um()[c[2]] == 0.0 and grid.z_um()[c[0]] == 0.0  # centre-relative
    want = on_grid(grid, [(0.0, 0.0, vc * XY, 1.0)], sig=sig)
    m = lab != 0
    want = want * m
    assert nrms(lab, want / want.sum(), m) < 1e-4  # measured 4.4e-7


# --- route (torch on CPU) ------------------------------------------------------------


@pytest.fixture(scope="module")
def route_case():
    torch = pytest.importorskip("torch")
    K, V, U = 24, 16, 48
    cents = centres_for(K, 0.3, U)
    coarse = (100.0 + raw_blobs((K, V, U), 0.3, cents)).astype(np.float32)
    return dict(
        torch=torch,
        g=staged(0.3),
        shape=(K, V, U),
        cents=cents,
        coarse=np.round(coarse).astype(np.int32),
    )


def _u16(torch, a):
    return torch.from_numpy(np.asarray(a, np.int32)).to(torch.uint16)


def test_route_raw_frame_equals_the_numpy_composition(route_case):
    rc = route_case
    torch = rc["torch"]
    plan = dr.prepare_route(
        rc["g"], shape=rc["shape"], mask="slab", angle_deg=0.0, device="cpu"
    )
    out = plan(_u16(torch, rc["coarse"]))
    assert out.dtype == torch.uint16 and tuple(out.shape) == plan.grid.shape
    assert out.is_contiguous()  # C order for host consumers (the writer)
    x = np.maximum(rc["coarse"].astype(np.float32) - 100.0, 0.0)
    # the route's zero padding: pad_planes along k, u to Uw (cropped back after)
    U, Uw = rc["shape"][2], plan.info["Uw"]
    xp = np.pad(x, ((0, 0), (0, 0), (0, Uw - U)))
    kw = dict(mask="slab", angle_deg=0.0, pad_planes=plan.info["pad_planes"])
    r = dr.recover_to_pitch(xp, rc["g"], XY, **kw)[:, :, :U]
    lab = dr.raw_to_lab(r, staged(XY), plan.grid, hull_k_um=(rc["shape"][0] - 1) * 0.3)
    sup = lab != 0
    ref = np.floor(np.clip(lab + 100.0 * sup, 0, 65535) + 0.5)
    got = out.to(torch.int32).numpy()
    assert np.abs(got - ref).max() <= 1  # float32 vs float64 at .5 boundaries
    assert (got != ref).mean() < 1e-3  # measured 0
    assert np.all(got[~sup] == 0)  # 0 outside the raw hull, as PetaKit


def test_route_frames_agree_and_recover(route_case):
    rc = route_case
    torch = rc["torch"]
    outs = {}
    for frame in ("raw", "lab"):
        plan = dr.prepare_route(
            rc["g"],
            shape=rc["shape"],
            mask="slab",
            angle_deg=0.0,
            omw_frame=frame,
            device="cpu",
        )
        o = plan(_u16(torch, rc["coarse"]))
        assert o.is_contiguous()
        outs[frame] = o.to(torch.int32).numpy()
    d = np.abs(outs["raw"] - outs["lab"])
    assert d.max() <= 2 and (d > 0).mean() < 0.02  # measured 1 count, 0.12%
    truth = on_grid(plan.grid, rc["cents"])
    sup = outs["raw"] > 0
    for frame in outs:
        assert nrms(outs[frame] - 100.0 * sup, truth, sup) < 1e-2  # measured 2e-3


def _face_blob_residue(torch, K, kc, uc, frame, *, region, **kw):
    """Max |output| (offset removed) of the route on one blob (peak 1000) at raw
    `(kc, uc)` of a `(K, 16, 48)` stack at 0.3 um, in `region` of the final grid:
    `"near_k"` the first 2 coarse planes, `"far_u"` the u half away from the blob."""
    V, U = 16, 48
    cy = kc * 0.3 - uc * XY * math.cos(TH)
    cents = [(cy, uc * XY * math.sin(TH), 8 * XY, 1000.0)]
    co = np.round(100 + raw_blobs((K, V, U), 0.3, cents)).astype(np.int32)
    plan = dr.prepare_route(
        staged(0.3), shape=(K, V, U), omw_frame=frame, device="cpu", **kw
    )
    o = plan(_u16(torch, co)).to(torch.int32).numpy().astype(float)
    sup = o > 0
    lab = o - 100 * sup
    u = plan.grid.z_um() / (XY * math.sin(TH))
    if region == "near_k":
        k = (plan.grid.y_um()[None, :] + u[:, None] * XY * math.cos(TH)) / 0.3
        sel = (k < 2.0)[:, None, :] & sup
    else:
        sel = (np.abs(u - uc) > U / 2)[:, None, None] & sup
    return float(np.abs(lab[sel]).max()), plan.info


def test_route_raw_frame_does_not_wrap(route_case):
    """Zero padding, never periodic content. K = 34 is a multiple of q (0.3 -> 0.136
    um: q = 34), so rounding Kp up adds no zero plane: a blob cut by the far k face
    then reappears on the near face. The default `pad_planes` keeps it off (the lab
    frame, padded for its shear, is the reference). Negative control: `pad_planes=0`.
    u is zero padded to `Uw` as in the lab frame (before the fix the slab-mask
    residue on the far u half was 99, the lab frame's 31)."""
    torch = route_case["torch"]
    psf = raw_blobs(
        (21, 7, 9), 0.1, [(10 * 0.1 - 4 * XY * 0.5, 4 * XY * 0.866, 3 * XY, 1)]
    )
    otf = dict(mask="otf", psf=psf, psf_dz_um=0.1, region="near_k")
    K = 34
    raw, info = _face_blob_residue(torch, K, K - 1.5, 23.5, "raw", **otf)
    lab, _ = _face_blob_residue(torch, K, K - 1.5, 23.5, "lab", **otf)
    leak, info0 = _face_blob_residue(
        torch, K, K - 1.5, 23.5, "raw", pad_planes=0, **otf
    )
    assert info0["Kp"] == K and info["Kp"] - K >= info["pad_planes"] > 0
    assert raw <= lab + 2  # measured 4 and 4
    assert leak > 50  # measured 99
    slab = dict(mask="slab", angle_deg=0.0, region="far_u")
    raw_u, info = _face_blob_residue(torch, 24, 11.5, 46.5, "raw", **slab)
    lab_u, info_lab = _face_blob_residue(torch, 24, 11.5, 46.5, "lab", **slab)
    assert info["Uw"] == info_lab["Uw"] > 48
    assert raw_u <= lab_u + 5  # measured 33 and 31


def _blur_prepare(psf, shape, *, psf_pitch_um, pitch_um, frame, support):
    """Stand-in deconvolution: a [1/4, 1/2, 1/4] blur along every axis, device-only."""
    import torch

    def apply(x):
        for ax in range(3):
            x = 0.25 * torch.roll(x, 1, ax) + 0.5 * x + 0.25 * torch.roll(x, -1, ax)
        return x

    return apply


class _Blur:
    """`_blur_prepare` as an object with `prepare`, recording what the route hands
    it (the recording reads values on the host: CPU tests only)."""

    def __init__(self):
        self.seen = {}

    def prepare(self, psf, shape, *, psf_pitch_um, pitch_um, frame, support):
        self.seen.update(
            psf_shape=tuple(psf.shape),
            psf_dtype=psf.dtype,
            shape=tuple(shape),
            psf_pitch_um=psf_pitch_um,
            pitch_um=pitch_um,
            frame=frame,
            support=support.cpu().numpy(),
            support_dtype=support.dtype,
        )
        blur = _blur_prepare(
            psf,
            shape,
            psf_pitch_um=psf_pitch_um,
            pitch_um=pitch_um,
            frame=frame,
            support=support,
        )

        def apply(x):
            self.seen.update(in_dtype=x.dtype, in_shape=tuple(x.shape))
            self.seen["in_min"] = float(x.min())
            self.seen["zeros_in_support"] = int(((x == 0) & support).sum())
            return blur(x)

        return apply


def _support_edge_mask(support, shape, e):
    """The production-equivalent edge mask from the route's `support` (contract in
    `prepare_route`): `support` broadcast to `shape`, eroded by a `(2e+1)^3` cube,
    everything outside the box counted as outside."""
    from scipy import ndimage as ndi

    s = np.broadcast_to(np.asarray(support, bool), shape)
    return ndi.binary_erosion(s, np.ones((2 * e + 1,) * 3, bool), border_value=0)


@pytest.mark.parametrize("frame", ["raw", "lab"])
def test_route_decon_contract(route_case, frame):
    rc = route_case
    torch = rc["torch"]
    psf = raw_blobs(
        (21, 7, 9), 0.1, [(10 * 0.1 - 4 * XY * 0.5, 4 * XY * 0.866, 3 * XY, 1)]
    )
    blur = _Blur()
    kw = dict(shape=rc["shape"], psf_dz_um=0.1, mask="otf", omw_frame=frame)
    plan = dr.prepare_route(rc["g"], psf, decon=blur, device="cpu", **kw)
    out = plan(_u16(torch, rc["coarse"])).to(torch.int32).numpy()
    s = blur.seen
    assert s["frame"] == frame and s["psf_dtype"] == torch.float32
    assert s["in_dtype"] == torch.float32 and s["in_min"] >= 0.0  # offset-free
    assert s["support_dtype"] == torch.bool
    if frame == "raw":
        assert s["psf_shape"] == psf.shape and s["psf_pitch_um"] == (0.1, XY, XY)
        assert s["shape"] == (plan.info["Kf"], 16, 48) == s["in_shape"]
    else:
        assert s["shape"] == plan.grid.shape == s["in_shape"]
        assert s["psf_pitch_um"] == (XY, XY, XY)
    nodecon = dr.prepare_route(rc["g"], psf, device="cpu", **kw)
    ref = nodecon(_u16(torch, rc["coarse"])).to(torch.int32).numpy()
    sup = ref > 0
    # decon output carries no offset: blurred object only (peak about 900 here)
    assert abs(np.median(out[sup] - (ref[sup] - 100))) <= 2
    assert np.all(out[~sup] == 0)
    # support: the whole box in raw, the raw hull (where the product is defined) in lab
    e = 3
    if frame == "raw":
        assert s["support"].shape == (1, 1, 1) and s["support"].all()
        m = _support_edge_mask(s["support"], s["shape"], e)
        box = np.zeros(s["shape"], bool)  # decon_mask_edge_erosion's full-box branch
        box[e:-e, e:-e, e:-e] = True
        assert np.array_equal(m, box)
    else:
        assert s["support"].shape == (plan.grid.shape[0], 1, plan.grid.shape[2])
        assert np.array_equal(s["support"][:, 0, :], sup.any(axis=1))
    # why the mask must not come from x: x has exact zeros inside the support (the
    # clamped background here), so `x > 0` would not be the full box
    assert s["zeros_in_support"] > 0


def _n_decon_planes(K, dc, o):
    """`ceil(K*dc/o)`: the decon's planes in `prepare_route`'s "raw" frame."""
    p, q = dr.pitch_ratio(dc, o)
    return (K * p + q - 1) // q


def _kept_k(support, K, dc, o, e=3):
    """Where the product is kept along k, in um: the decon's edge mask (a stand-in
    for omw_torch's: `support` eroded by e per axis, outside the box counted as
    outside), read as T37 did: `[first*o, min(last*o, hull)]` (the route zeroes
    everything past the raw hull `(K-1)*dc`)."""
    Kf = _n_decon_planes(K, dc, o)
    m = _support_edge_mask(support, (Kf, 9, 9), e)[:, 4, 4]
    i = np.nonzero(m)[0]
    return i[0] * o, min(i[-1] * o, (K - 1) * dc)


def test_scan_edge_support_cell002_matches_production():
    """D09 on Cell_002's geometry (K 141, dc 0.5, o 0.136, e 3): production keeps k in
    [1.5, 68.5] um (e acquired planes from the hull); with the k support the decon
    keeps the plane nearest each production face, within o/2 of it."""
    K, dc, o, e = 141, 0.5, 0.136, 3
    Kf = _n_decon_planes(K, dc, o)
    sup = dr.scan_edge_support(K, Kf, dc, o, e)
    assert Kf == 519 and sup.shape == (Kf, 1, 1) and sup.dtype == bool
    i = np.nonzero(sup[:, 0, 0])[0]
    assert (i[0], i[-1]) == (8, 507)  # a = round(e*dc/o) - e = 8 at the near face
    lo, hi = _kept_k(sup, K, dc, o, e)
    hull = (K - 1) * dc
    assert lo == pytest.approx(11 * o) and hi == pytest.approx(504 * o)  # 1.496, 68.544
    assert abs(lo - 1.496) <= o and abs(hi - 68.504) <= o  # D09's figures
    assert abs(lo - e * dc) <= o / 2 and abs((hull - hi) - e * dc) <= o / 2
    # negative control: the route's own (1, 1, 1) support, as the lane had it
    lo0, hi0 = _kept_k(np.ones((1, 1, 1), bool), K, dc, o, e)
    assert (round(lo0, 3), round(hi0, 3)) == (0.408, 70.0)  # T37's [0.408, 70.0]
    assert lo - lo0 > 1.0 and hi0 - hi > 1.4


def test_scan_edge_support_coarse_case_is_the_whole_box():
    """o = dc: a = 0, the support is the whole box and the decon's mask is the one
    the route's (1, 1, 1) gives (omw_torch's agreement with PetaKit untouched)."""
    K, dc, e = 141, 0.5, 3
    sup = dr.scan_edge_support(K, K, dc, dc, e)
    assert sup.shape == (K, 1, 1) and sup.all()
    a = _support_edge_mask(sup, (K, 9, 9), e)
    b = _support_edge_mask(np.ones((1, 1, 1), bool), (K, 9, 9), e)
    assert np.array_equal(a, b)
    assert _kept_k(sup, K, dc, dc, e) == (e * dc, (K - 1 - e) * dc)


@pytest.mark.parametrize(("K", "dc"), [(141, 0.5), (60, 0.5), (233, 0.3), (91, 0.3)])
def test_scan_edge_support_keeps_production_faces(K, dc):
    o, e = XY, 3
    Kf = _n_decon_planes(K, dc, o)
    lo, hi = _kept_k(dr.scan_edge_support(K, Kf, dc, o, e), K, dc, o, e)
    hull = (K - 1) * dc
    assert abs(lo - e * dc) <= o / 2 + 1e-9
    assert abs((hull - hi) - e * dc) <= o / 2 + 1e-9
    # e = 0: every plane inside the hull, none past it
    n_in = math.floor(hull / o + 1e-9) + 1
    assert dr.scan_edge_support(K, Kf, dc, o, 0)[:, 0, 0].tolist() == (
        [True] * n_in + [False] * (Kf - n_in)
    )
    with pytest.raises(ValueError):
        dr.scan_edge_support(K, Kf, dc, o, -1)


@pytest.mark.parametrize(("K", "n_out"), [(2, 40), (1, 40), (3, 8), (2, 1)])
def test_scan_edge_support_degenerate_geometry_does_not_wrap(K, n_out):
    """A hull shorter than the two production faces (2*e*dc) keeps nothing: the
    far face lands below the near one, and the support must stay empty instead of
    wrapping the slice from the end (K 2, n_out 40 once gave planes 8..36)."""
    sup = dr.scan_edge_support(K, n_out, 0.5, XY, 3)
    assert sup.shape == (n_out, 1, 1) and not sup.any()


def test_route_argument_errors(route_case):
    rc = route_case
    torch = rc["torch"]
    with pytest.raises(ValueError):
        dr.prepare_route(
            rc["g"],
            shape=rc["shape"],
            mask="slab",
            omw_frame="x",
            angle_deg=0.0,
            device="cpu",
        )
    with pytest.raises(ValueError):
        dr.prepare_route(
            rc["g"],
            shape=rc["shape"],
            mask="slab",
            angle_deg=0.0,
            decon=_Blur(),
            device="cpu",
        )  # decon without psf
    with pytest.raises(ValueError):
        dr.prepare_route(
            rc["g"],
            shape=rc["shape"],
            mask="slab",
            angle_deg=0.0,
            pad_planes=-1,
            device="cpu",
        )
    with pytest.raises(ValueError, match="raw"):
        dr.prepare_route(
            rc["g"],
            shape=rc["shape"],
            mask="slab",
            angle_deg=0.0,
            omw_frame="lab",
            pad_planes=0,
            device="cpu",
        )
    with pytest.raises(ValueError):
        dr.prepare_route(
            staged(0.3, sign=1),
            shape=rc["shape"],
            mask="slab",
            angle_deg=0.0,
            device="cpu",
        )
    plan = dr.prepare_route(
        rc["g"], shape=rc["shape"], mask="slab", angle_deg=0.0, device="cpu"
    )
    with pytest.raises(ValueError):
        plan(_u16(torch, rc["coarse"][:-1]))


# --- GPU -----------------------------------------------------------------------------


def _cuda(torch):
    if not dl._cuda_usable():
        pytest.skip("no usable CUDA device")
    return torch.device("cuda")


#: what the guard's errors say (sync debug mode, or the dispatch mode below)
HOST = "host scalar read|host tensor from|host -> device|synchroniz"


class _NoHost:
    """Guard for `plan(...)`: CUDA sync debug mode "error" (any synchronising call
    raises) plus a dispatch mode that raises on `_local_scalar_dense` (`.item()`,
    `float(t)`), on any op that returns a CPU tensor (`.cpu()`, `.numpy()` paths,
    host-side intermediates), and on any op that takes a host tensor and returns a
    device tensor: a copy (`_to_copy`, `copy_`) of any host tensor, including
    `non_blocking=True` copies of pageable or pinned memory made before the call,
    which the sync debug mode does not see; for other ops a host tensor with at
    least one dimension (0-dim host tensors are Python scalars passed as kernel
    arguments, no copy)."""

    def __init__(self, torch):
        from torch.utils._python_dispatch import TorchDispatchMode
        from torch.utils._pytree import tree_flatten

        aten = torch.ops.aten
        copies = {aten._to_copy.default, aten.copy_.default, aten.copy.default}

        def tensors(tree):
            return [t for t in tree_flatten(tree)[0] if isinstance(t, torch.Tensor)]

        class Mode(TorchDispatchMode):
            def __torch_dispatch__(self, func, types, args=(), kwargs=None):
                if func is aten._local_scalar_dense.default:
                    raise AssertionError(f"host scalar read: {func}")
                kwargs = kwargs or {}
                host_in = [t for t in tensors((args, kwargs)) if t.device.type == "cpu"]
                out = func(*args, **kwargs)
                outs = tensors(out)
                for t in outs:
                    if t.device.type == "cpu":
                        raise AssertionError(f"host tensor from {func}")
                if host_in and outs:
                    if func in copies or any(t.dim() > 0 for t in host_in):
                        raise AssertionError(f"host -> device copy: {func}")
                return out

        self.torch, self.mode = torch, Mode()

    def __enter__(self):
        self.torch.cuda.synchronize()
        self.torch.cuda.set_sync_debug_mode("error")
        self.mode.__enter__()

    def __exit__(self, *exc):
        self.mode.__exit__(*exc)
        self.torch.cuda.set_sync_debug_mode("default")


@pytest.mark.gpu
@pytest.mark.parametrize("frame", ["raw", "lab"])
def test_route_is_device_resident(route_case, frame):
    """Run with `CUDA_VISIBLE_DEVICES=0`. Nothing inside `plan(...)` moves to the
    host. Negative controls: the guard catches a `.cpu()`, an `.item()`, the same
    plan with a deconvolution that reads one value on the host (`_Blur`), and with
    one that copies a host tensor made at prepare time to the device with
    `non_blocking=True` (pageable and pinned; the sync debug mode alone misses
    these)."""
    rc = route_case
    torch = rc["torch"]
    dev = _cuda(torch)
    psf = raw_blobs(
        (21, 7, 9), 0.1, [(10 * 0.1 - 4 * XY * 0.5, 4 * XY * 0.866, 3 * XY, 1)]
    )
    plan = dr.prepare_route(
        rc["g"],
        psf,
        shape=rc["shape"],
        psf_dz_um=0.1,
        mask="otf",
        omw_frame=frame,
        decon=_blur_prepare,
        device=dev,
    )
    x = _u16(torch, rc["coarse"]).to(dev)
    plan(x)  # warm-up (cuFFT plans)
    with _NoHost(torch):
        out = plan(x)
    assert out.device.type == "cuda" and out.dtype == torch.uint16
    assert out.is_contiguous()
    with pytest.raises(Exception, match=HOST):
        with _NoHost(torch):
            out.to(torch.int32).cpu()
    with pytest.raises(Exception, match=HOST):
        with _NoHost(torch):
            out.to(torch.float32).sum().item()

    def h2d(pinned):
        def prepare(psf, shape, **kw):
            host = torch.full((1,), 1.0)
            host = host.pin_memory() if pinned else host

            def apply(t):
                return t * host.to(t.device, non_blocking=True)

            return apply

        return prepare

    for decon in (_Blur(), h2d(False), h2d(True)):
        leaky = dr.prepare_route(
            rc["g"],
            psf,
            shape=rc["shape"],
            psf_dz_um=0.1,
            mask="otf",
            omw_frame=frame,
            decon=decon,
            device=dev,
        )
        leaky(x)
        with pytest.raises(Exception, match=HOST):
            with _NoHost(torch):
                leaky(x)


@pytest.mark.gpu
def test_cuda_matches_numpy(route_case):
    rc = route_case
    torch = rc["torch"]
    dev = _cuda(torch)
    x = np.maximum(rc["coarse"].astype(np.float32) - 100.0, 0.0)
    psf = raw_blobs(
        (21, 7, 9), 0.1, [(10 * 0.1 - 4 * XY * 0.5, 4 * XY * 0.866, 3 * XY, 1)]
    )
    kw = dict(mask="otf", psf=psf, psf_dz_um=0.1)
    a = dr.recover_to_pitch(x, rc["g"], XY, backend="numpy", **kw)
    b = dr.recover_to_pitch(x, rc["g"], XY, backend="torch", **kw)
    assert np.abs(a - b).max() < 1e-4 * np.abs(a).max()
    la = dr.raw_to_lab(a, staged(XY), backend="numpy")
    lb = dr.raw_to_lab(a, staged(XY), backend="torch")
    assert np.abs(la - lb).max() < 1e-4 * np.abs(la).max()
    for frame in ("raw", "lab"):
        kw2 = dict(shape=rc["shape"], mask="slab", angle_deg=0.0, omw_frame=frame)
        cpu = dr.prepare_route(rc["g"], device="cpu", **kw2)
        gpu = dr.prepare_route(rc["g"], device=dev, **kw2)
        u = _u16(torch, rc["coarse"])
        oc = cpu(u).to(torch.int32).numpy()
        og = gpu(u.to(dev)).to(torch.int32).cpu().numpy()
        assert np.abs(oc - og).max() <= 1 and (oc != og).mean() < 1e-3
