"""opym.dealias_lane: raw receiver stores of one acquisition -> one product-layout
store with the once_prod route (torch on CPU, a stand-in deconvolution).

The reference for every comparison is built here from the same library calls the
production writer path uses (`prepare_route` called directly, then
`create_processed_store` + `write_timepoint` + the Z-MIP + `write_progress` +
`timeline.sync_processed`): the lane must produce the same store, byte for byte in the
arrays and equal in the metadata. Then resume (a second run writes nothing; a crash in
the middle of a volume leaves it unrecorded), the refusals (each beside a run that is
allowed), and the edge mask from the first timepoint of channel 0.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest

from opym import dealias_lane as dl
from opym.dealias import OPMGeometry

torch = pytest.importorskip("torch")
zarr = pytest.importorskip("zarr")

XY, TH, DZ = 0.136, math.radians(60.0), 0.5
T, Z, Y, X = 3, 12, 48, 16  # raw (T, Z, Y, X); staged (k, v, u) = (Z, X, Y)
LABELS = ["mNG_488nm", "mScarlet_561nm"]
BASE = "Cell_001"
EPOCH0 = 1.78e9


def _blobs_staged(amp):
    """Two lab Gaussians at the raw sample positions, staged frame (Z, X, Y)."""
    k = np.arange(Z)[:, None, None]
    v = np.arange(X)[None, :, None]
    u = np.arange(Y)[None, None, :]
    y = k * DZ - u * XY * math.cos(TH)
    z = u * XY * math.sin(TH)
    x = v * XY
    kc, uc = (Z - 1) / 2, (Y - 1) / 2
    cy, cz = kc * DZ - uc * XY * math.cos(TH), uc * XY * math.sin(TH)
    out = np.zeros((Z, X, Y))
    for dy, dzz, cx, a in ((0, 0, 8 * XY, 900.0), (0.8, -0.5, 5 * XY, 600.0)):
        out += a * np.exp(
            -((x - cx) ** 2) / (2 * 0.35**2)
            - (y - cy - dy) ** 2 / (2 * 0.3**2)
            - (z - cz - dzz) ** 2 / (2 * 0.6**2)
        )
    return amp * out


def _write_raw(root: Path, *, zero_c0_t0=None, zero_c1_t0=None) -> list[Path]:
    """Two receiver stores (`rawmirror`), 3 timepoints, with acquisition times."""
    from opym.stream import rawmirror

    rng = np.random.default_rng(7)
    stores = []
    for c, label in enumerate(LABELS):
        p = root / f"{BASE}_{label}.ome.zarr"
        arr = rawmirror.create_channel_store(
            p, num_timepoints=T, shape_zyx=(Z, Y, X), dtype="uint16", z_step_um=DZ
        )
        for t in range(T):
            staged = 100 + _blobs_staged(1 + 0.2 * t + 0.5 * c)
            staged += rng.integers(0, 6, staged.shape)
            raw = np.rot90(np.round(staged), -1, axes=(1, 2)).astype(np.uint16)
            zero = zero_c0_t0 if c == 0 else zero_c1_t0
            if t == 0 and zero is not None:
                raw[zero] = 0
            rawmirror.write_timepoint(arr, t, raw)
            rawmirror.write_epoch(p, t, EPOCH0 + 5.0 * t)
        stores.append(p)
    return stores


def _psf(shift=0.0):
    """A small Gaussian PSF in the staged raw frame at 0.1 um."""
    k = np.arange(21)[:, None, None]
    v = np.arange(7)[None, :, None]
    u = np.arange(9)[None, None, :]
    y = (k - 10) * 0.1 - (u - 4) * XY * math.cos(TH)
    z = (u - 4) * XY * math.sin(TH)
    x = (v - 3) * XY
    p = np.exp(-(x**2) / 0.08 - (y - shift) ** 2 / 0.06 - z**2 / 0.3)
    return p.astype(np.float32)


class StandIn:
    """Stand-in deconvolution (the route's contract): a [1/4, 1/2, 1/4] blur along
    k times the support it was given, recording every `prepare`."""

    def __init__(self):
        self.prepared = []

    def prepare(self, psf, shape, *, psf_pitch_um, pitch_um, frame, support):
        self.prepared.append(
            dict(
                shape=tuple(shape),
                frame=frame,
                psf=psf.cpu().numpy().copy(),
                support=support.cpu().numpy().copy(),
            )
        )
        sup = support.to(torch.float32)

        def apply(x):
            y = 0.25 * torch.roll(x, 1, 0) + 0.5 * x + 0.25 * torch.roll(x, -1, 0)
            return y * sup

        return apply


class WithScanSupport:
    """How a script that calls the route directly gets the lane's support (D09):
    AND `scan_edge_support` (K coarse planes at dc, the decon's planes at o) into
    the `support` its decon receives."""

    def __init__(self, inner, K, dc, o):
        self.inner, self.K, self.dc, self.o = inner, K, dc, o

    def prepare(self, psf, shape, *, support, **kw):
        from opym.dealias_route import scan_edge_support

        k = scan_edge_support(self.K, int(shape[0]), self.dc, self.o)
        sup = torch.from_numpy(k).to(support.device) & support
        return self.inner.prepare(psf, shape, support=sup, **kw)


def _geom():
    return OPMGeometry(xy_um=XY, dz_um=DZ, theta_deg=60.0, tilt_axis=2, tilt_sign=-1)


def _reference(raw_stores, out: Path, psfs, decon, tps=range(T)):
    """The same product from the route and the production writer, called directly
    (the decon given the D09 scan-axis support, as a direct script would)."""
    from opym import timeline
    from opym.dealias_route import prepare_route
    from opym.ome_zarr_writer import (
        create_processed_store,
        write_progress,
        write_timepoint,
    )
    from opym.utils import dsr_shape_zyx

    shape = dsr_shape_zyx((Z, Y, X), DZ)
    times = timeline.from_raw_stores(raw_stores)
    create_processed_store(
        out,
        n_t=T,
        n_c=len(raw_stores),
        shape_zyx=shape,
        channel_labels=LABELS,
        time_interval_s=timeline.interval_s(times),
    )
    done = []
    for c, st in enumerate(raw_stores):
        plan = prepare_route(
            _geom(),
            psfs[c],
            shape=(Z, X, Y),
            psf_dz_um=0.1,
            mask="otf",
            floor=1e-2,
            decon=WithScanSupport(decon, Z, DZ, XY),
            omw_frame="raw",
            camera_offset=100.0,
            device="cpu",
        )
        assert plan.grid.shape == shape
        for t in tps:
            raw = np.asarray(zarr.open(str(st / "p0"), mode="r")[t])
            staged = np.ascontiguousarray(np.rot90(raw, 1, axes=(1, 2)))
            vol = plan(torch.from_numpy(staged)).numpy()
            write_timepoint(out, t, c, vol)
            zarr.open(str(out / "1" / "0"), mode="r+")[t, c, 0] = vol.max(axis=0)
            done.append([t, c])
    state = "complete" if len(done) == T * len(raw_stores) else "running"
    write_progress(out, n_t=T, n_c=len(raw_stores), done=done, state=state)
    timeline.sync_processed(out, raw_stores)


def _arrays(store: Path):
    return {
        k: np.asarray(zarr.open(str(store / k), mode="r"))
        for k in ("0/0", "0/1", "0/2", "1/0")
    }


def _attrs(store: Path, rel=""):
    return json.loads((store / rel / ".zattrs").read_text())


def _run(raw, out_root, name=f"{BASE}_dsr.ome.zarr", **kw):
    kw.setdefault("psf", _psf())
    kw.setdefault("decon", StandIn())
    return dl.run_once_prod(raw, name, out_root=out_root, device="cpu", **kw)


@pytest.fixture
def acq(tmp_path):
    raw_root = tmp_path / "acq"
    raw_root.mkdir()
    return _write_raw(raw_root)


@pytest.fixture(scope="module")
def full_run(tmp_path_factory):
    """One complete lane run and its reference, shared by the read-only tests."""
    tmp = tmp_path_factory.mktemp("lane")
    (tmp / "acq").mkdir()
    raw = _write_raw(tmp / "acq")
    res = _run(raw, tmp / "out")
    ref = tmp / "ref" / f"{BASE}_dsr.ome.zarr"
    _reference(raw, ref, [_psf()] * 2, StandIn())
    return dict(raw=raw, res=res, out=res.out_store, ref=ref)


# --- the product -------------------------------------------------------------------


def test_product_equals_the_production_writer(full_run):
    out, ref = full_run["out"], full_run["ref"]
    got, want = _arrays(out), _arrays(ref)
    for k in want:
        assert got[k].dtype == np.uint16 and got[k].shape == want[k].shape
        assert np.array_equal(got[k], want[k]), k
    assert got["0/0"].shape == (T, 2, 37, 16, 64)  # dsr_shape_zyx((12, 48, 16), 0.5)
    assert got["0/0"][:, :, :].max() > 0
    for rel in ("0/0", "0/1", "0/2", "1/0"):
        assert json.loads((out / rel / ".zarray").read_text()) == json.loads(
            (ref / rel / ".zarray").read_text()
        )
    for rel in ("", "0", "1", "OME"):
        assert _attrs(out, rel) == _attrs(ref, rel), rel
    xml = (out / "OME" / "METADATA.ome.xml").read_text()
    assert xml == (ref / "OME" / "METADATA.ome.xml").read_text()


def _product_digest(store: Path) -> str:
    """sha256 of every array's bytes, the root/series attributes and the OME-XML."""
    import hashlib

    h = hashlib.sha256()
    for k, a in sorted(_arrays(store).items()):
        h.update(k.encode() + str(a.shape).encode() + a.tobytes())
    for rel in ("", "0", "1"):
        h.update(json.dumps(_attrs(store, rel), sort_keys=True).encode())
    h.update((store / "OME" / "METADATA.ome.xml").read_bytes())
    return h.hexdigest()


# The zarr path's product as written at f449f04 (before the TIFF input; T61): a
# change here means zarr-raw products changed, which needs a ROUTE_VERSION bump.
ZARR_PRODUCT_SHA256 = "cd43d6966a9738242dd4137a73df41aab85181e85b81ffe34405ca118c004e17"


def test_zarr_product_is_unchanged_since_f449f04(full_run):
    assert dl.ROUTE_VERSION == "once-d09-1"
    assert _product_digest(full_run["out"]) == ZARR_PRODUCT_SHA256


def test_product_metadata_conventions(full_run):
    out, res = full_run["out"], full_run["res"]
    root = _attrs(out)
    assert root["bioformats2raw.layout"] == 3
    chans = root["omero"]["channels"]
    assert [c["label"] for c in chans] == LABELS
    assert [c["color"] for c in chans] == ["00FF00", "FF00FF"]  # ch1 magenta
    scale = _attrs(out, "0")["multiscales"][0]["datasets"][0][
        "coordinateTransformations"
    ]
    assert scale[0]["scale"] == [5.0, 1.0, XY, XY, XY]  # time from the raw stores
    assert root["opym_time"]["times_s"] == [0.0, 5.0, 10.0]
    assert _attrs(out, "0")["multiscales"][0]["name"] == BASE
    prog = json.loads((out / ".opym_live.json").read_text())
    assert prog["state"] == "complete" and len(prog["done"]) == T * 2
    assert res.complete and sorted(res.written) == [
        (t, c) for t in range(T) for c in (0, 1)
    ]
    rec = json.loads((out / dl.MARKER_NAME).read_text())
    assert rec["created_by"] == dl.CREATED_BY and rec["settings"]["mask"] == "otf"
    assert rec["settings"]["omw_frame"] == "raw" and rec["settings"]["floor"] == 1e-2
    assert not list(out.parent.glob(".*creating*"))  # the temporary parent is gone


def test_one_plan_per_psf(full_run, acq, tmp_path):
    assert len(full_run["res"].plans) == 1  # both channels share one PSF
    d = StandIn()
    res = _run(acq, tmp_path / "o2", psf=[_psf(), _psf(0.05)], decon=d, timepoints=[1])
    assert len(res.plans) == 2 and len(d.prepared) == 2
    assert not np.array_equal(d.prepared[0]["psf"], d.prepared[1]["psf"])


# --- resume ------------------------------------------------------------------------


def _chunk_mtimes(store: Path):
    return {
        str(p.relative_to(store)): p.stat().st_mtime_ns
        for p in store.rglob("*")
        if p.is_file() and p.parent.name.isdigit()
    }


def test_second_run_writes_nothing(acq, tmp_path):
    res1 = _run(acq, tmp_path / "out")
    before = _chunk_mtimes(res1.out_store)
    prog = (res1.out_store / ".opym_live.json").read_text()
    d = StandIn()
    res2 = _run(acq, tmp_path / "out", decon=d)
    assert res2.written == [] and len(res2.skipped) == T * 2
    assert d.prepared == []  # nothing to do: no plan built
    assert _chunk_mtimes(res2.out_store) == before
    assert (
        json.loads(prog)["done"]
        == json.loads((res2.out_store / ".opym_live.json").read_text())["done"]
    )


def test_subset_then_the_rest(acq, tmp_path, full_run):
    res = _run(acq, tmp_path / "out", timepoints=[1])
    assert res.written == [(1, 0), (1, 1)] and not res.complete
    prog = json.loads((res.out_store / ".opym_live.json").read_text())
    assert prog["state"] == "running" and prog["done"] == [[1, 0], [1, 1]]
    res2 = _run(acq, tmp_path / "out")
    assert sorted(res2.written) == [(0, 0), (0, 1), (2, 0), (2, 1)]
    assert res2.skipped == [(1, 0), (1, 1)] and res2.complete
    got, want = _arrays(res.out_store), _arrays(full_run["ref"])
    assert all(np.array_equal(got[k], want[k]) for k in want)


def test_crash_inside_a_volume_leaves_it_unrecorded(
    acq, tmp_path, monkeypatch, full_run
):
    real = dl._write_volume

    def crashing(arrays, t, c, levels, mip, threads):
        if (t, c) == (1, 1):  # level 0 lands, then the process "dies"
            arrays["levels"][0][t, c] = levels[0]
            raise OSError("disk went away")
        real(arrays, t, c, levels, mip, threads)

    monkeypatch.setattr(dl, "_write_volume", crashing)
    with pytest.raises(OSError, match="disk went away"):
        _run(acq, tmp_path / "out")
    out = tmp_path / "out" / f"{BASE}_dsr.ome.zarr"
    prog = json.loads((out / ".opym_live.json").read_text())
    assert [1, 1] not in prog["done"] and prog["state"] == "running"
    assert [[0, 0], [0, 1], [1, 0]] == [p for p in prog["done"] if p[0] < 2]
    # negative control: the crash really was mid-volume (level 0 on disk, level 1 not)
    a = _arrays(out)
    assert a["0/0"][1, 1].max() > 0 and a["0/1"][1, 1].max() == 0
    monkeypatch.setattr(dl, "_write_volume", real)
    res = _run(acq, tmp_path / "out")
    assert (1, 1) in res.written and res.complete
    got, want = _arrays(out), _arrays(full_run["ref"])
    assert all(np.array_equal(got[k], want[k]) for k in want)


# --- timepoints that have not arrived ----------------------------------------------


def _take_away(store: Path, t: int, z=None, *, keep: Path):
    """Move timepoint `t` of `p0` (or only its plane `z`) to `keep`, leaving the
    store as the receiver leaves a volume that never arrived (no chunk files, time
    NaN) or arrived in part (some planes missing)."""
    import shutil

    src = store / "p0" / str(t) if z is None else store / "p0" / str(t) / str(z)
    keep.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(src, keep)
    if z is None:
        zarr.open(str(store / "t_epoch_s"), mode="r+")[t] = np.nan
    return lambda: shutil.move(keep, src)


def test_absent_timepoint_is_not_recorded_and_filled_in_later(acq, tmp_path, full_run):
    back = [
        _take_away(p, 2, keep=tmp_path / "held" / f"c{c}") for c, p in enumerate(acq)
    ]
    # zarr reads the absent volume as zeros: nothing in the array says it is missing
    assert np.asarray(zarr.open(str(acq[0] / "p0"), mode="r")[2]).max() == 0
    res = _run(acq, tmp_path / "out")
    prog = json.loads((res.out_store / ".opym_live.json").read_text())
    assert [2, 0] not in prog["done"] and [2, 1] not in prog["done"]
    assert prog["state"] == "running" and not res.complete
    assert sorted(res.written) == [(0, 0), (0, 1), (1, 0), (1, 1)]
    assert res.missing == [2]
    assert _arrays(res.out_store)["0/0"][2].max() == 0  # never written
    # the data arrives; a later run fills it in and completes the store
    for f in back:
        f()
    for c, p in enumerate(acq):
        zarr.open(str(p / "t_epoch_s"), mode="r+")[2] = EPOCH0 + 10.0
    res2 = _run(acq, tmp_path / "out")
    assert sorted(res2.written) == [(2, 0), (2, 1)] and res2.missing == []
    assert res2.complete
    got, want = _arrays(res.out_store), _arrays(full_run["ref"])
    assert all(np.array_equal(got[k], want[k]) for k in want)


def test_incomplete_timepoint_in_one_channel_skips_the_timepoint(acq, tmp_path):
    back = _take_away(acq[1], 1, 5, keep=tmp_path / "held" / "z5")
    res = _run(acq, tmp_path / "out")
    assert sorted(res.written) == [(0, 0), (0, 1), (2, 0), (2, 1)]
    assert res.missing == [1] and not res.complete
    back()
    res2 = _run(acq, tmp_path / "out")
    assert sorted(res2.written) == [(1, 0), (1, 1)] and res2.complete
    # the edge mask needs channel 0's first timepoint: without it nothing runs
    _take_away(acq[0], 0, keep=tmp_path / "held" / "t0")
    with pytest.raises(ValueError, match="first timepoint"):
        _run(acq, tmp_path / "o2")


# --- refusals (each beside an allowed run) -----------------------------------------


def test_refuses_without_out_root(acq, tmp_path):
    with pytest.raises(dl.LaneRefused, match="out_root"):
        dl.run_once_prod(
            acq, tmp_path / "x_dsr.ome.zarr", psf=_psf(), decon=StandIn(), out_root=None
        )
    assert not (tmp_path / "x_dsr.ome.zarr").exists()
    got = dl.check_output_location(tmp_path / "x_dsr.ome.zarr", tmp_path, acq)
    assert got == (tmp_path / "x_dsr.ome.zarr").resolve()  # control


def test_refuses_outside_out_root(acq, tmp_path):
    with pytest.raises(dl.LaneRefused, match="not inside out_root"):
        dl.check_output_location(tmp_path / "a" / "x.ome.zarr", tmp_path / "b", acq)
    with pytest.raises(dl.LaneRefused, match="named"):
        dl.check_output_location("x_dsr", tmp_path, acq)
    assert (
        dl.check_output_location("x.ome.zarr", tmp_path / "b", acq).parent
        == (tmp_path / "b").resolve()
    )


def test_refuses_raw_store_overlap(acq, tmp_path):
    raw0 = acq[0]
    files = sorted(p for p in raw0.rglob("*"))
    with pytest.raises(dl.LaneRefused, match="raw store"):
        _run(acq, raw0, name="inside.ome.zarr")  # out_root is the raw store
    with pytest.raises(dl.LaneRefused, match="raw store"):
        dl.check_output_location(raw0 / "inside.ome.zarr", raw0.parent, acq)
    with pytest.raises(
        dl.LaneRefused, match="raw store"
    ):  # a store holding a raw store
        dl.check_output_location(raw0, raw0.parent, acq)
    outer = tmp_path / "x.ome.zarr"
    with pytest.raises(dl.LaneRefused, match="raw store"):
        dl.check_output_location(outer, tmp_path, [outer / "Cell_1_mNG_488nm.ome.zarr"])
    assert sorted(p for p in raw0.rglob("*")) == files  # nothing written
    # control: next to the raw stores is fine
    assert dl.check_output_location("Cell_001_dsr.ome.zarr", raw0.parent, acq)


def test_refuses_a_product_it_did_not_create(acq, tmp_path):
    from opym.ome_zarr_writer import create_processed_store, write_progress

    prod = tmp_path / "viewer" / f"{BASE}_dsr.ome.zarr"
    create_processed_store(prod, n_t=T, n_c=2, shape_zyx=(37, 16, 64))
    write_progress(prod, n_t=T, n_c=2, done=[[0, 0]], state="complete")
    snap = {p: p.read_bytes() for p in prod.rglob("*") if p.is_file()}
    with pytest.raises(dl.LaneRefused, match="not created by"):
        _run(acq, tmp_path / "viewer")  # the same name: an existing product
    with pytest.raises(dl.LaneRefused, match="inside the zarr store"):
        _run(acq, prod, name="inner.ome.zarr")
    with pytest.raises(dl.LaneRefused, match="not created by"):  # an empty folder too
        (tmp_path / "e" / "x.ome.zarr").mkdir(parents=True)
        _run(acq, tmp_path / "e", name="x.ome.zarr")
    assert {p: p.read_bytes() for p in prod.rglob("*") if p.is_file()} == snap
    assert sorted(p.name for p in (tmp_path / "viewer").iterdir()) == [prod.name]
    # control: a store this function created is resumed (test_second_run_...)
    res = _run(acq, tmp_path / "viewer", name="other_dsr.ome.zarr", timepoints=[0])
    assert res.written == [(0, 0), (0, 1)]


def test_refuses_resume_with_other_inputs(acq, tmp_path):
    _run(acq, tmp_path / "out", timepoints=[0])
    with pytest.raises(dl.LaneRefused, match="psf_sha1"):
        _run(acq, tmp_path / "out", psf=_psf(0.05))
    with pytest.raises(dl.LaneRefused, match="settings"):
        _run(acq, tmp_path / "out", camera_offset=90.0)
    res = _run(acq, tmp_path / "out", timepoints=[1])  # control: same inputs resume
    assert res.written == [(1, 0), (1, 1)]


def test_refuses_dataset_trees(acq, tmp_path, monkeypatch):
    # the real trees: the check only reads the file system
    for p in ("/mmfs1/x/y_dsr.ome.zarr", "/mmfs2/scratch/a/b_dsr.ome.zarr"):
        with pytest.raises(dl.LaneRefused, match="dataset tree"):
            dl.check_output_location(p, Path(p).parent, acq)
    tree = tmp_path / "mmfs9"
    monkeypatch.setattr(dl, "DATASET_ROOTS", (tree,))
    with pytest.raises(dl.LaneRefused, match="dataset tree"):
        _run(acq, tree / "trials", timepoints=[0])
    assert not tree.exists()
    res = _run(acq, tree / "trials", timepoints=[0], allow_dataset_tree=True)
    assert res.written == [(0, 0), (0, 1)]  # control: explicitly allowed
    assert res.out_store.parent == (tree / "trials").resolve()


def test_refuses_production_product_path(tmp_path, monkeypatch):
    tree = tmp_path / "mmfs9"
    sess = tree / "20261029"
    sess.mkdir(parents=True)
    raw = _write_raw(sess)  # <session>/Cell_001_<channel>.ome.zarr
    monkeypatch.setattr(dl, "DATASET_ROOTS", (tree,))
    viewer = sess / BASE / "viewer"
    with pytest.raises(dl.LaneRefused, match="production's product path"):
        _run(raw, viewer, allow_dataset_tree=True, timepoints=[0])
    # the dataset folder's own name, whatever the raw stores are called
    other = sess / "Cell_009" / "viewer"
    with pytest.raises(dl.LaneRefused, match="production's product path"):
        dl.check_output_location(
            "Cell_009_dsr.ome.zarr", other, raw, allow_dataset_tree=True
        )
    assert not (sess / BASE).exists() and not (sess / "Cell_009").exists()
    # controls: another name in viewer/, and production's name outside viewer/
    res = _run(
        raw,
        viewer,
        name=f"{BASE}_once_dsr.ome.zarr",
        allow_dataset_tree=True,
        timepoints=[0],
    )
    assert res.written == [(0, 0), (0, 1)]
    assert dl.check_output_location(
        f"{BASE}_dsr.ome.zarr", sess / "trials", raw, allow_dataset_tree=True
    )


def test_refuses_escapes_and_symlinks(acq, tmp_path):
    out = tmp_path / "out"
    with pytest.raises(dl.LaneRefused, match="not inside out_root"):
        dl.check_output_location("../escape.ome.zarr", out, acq)
    with pytest.raises(dl.LaneRefused, match="named"):
        dl.check_output_location("X.OME.ZARR", out, acq)
    r0 = acq[0]
    (tmp_path / "link_to_raw").symlink_to(r0)
    with pytest.raises(dl.LaneRefused, match="raw store"):  # out_store -> raw store
        dl.check_output_location(tmp_path / "link_to_raw", tmp_path, acq)
    (tmp_path / "lnroot").symlink_to(r0)
    with pytest.raises(dl.LaneRefused, match="raw store"):  # out_root -> raw store
        dl.check_output_location("x.ome.zarr", tmp_path / "lnroot", acq)
    (tmp_path / "acq_link").symlink_to(r0.parent)
    with pytest.raises(dl.LaneRefused, match="raw store"):  # raw via a linked parent
        dl.check_output_location(
            r0 / "in.ome.zarr", tmp_path, [tmp_path / "acq_link" / r0.name]
        )
    tree = tmp_path / "mmfs9"
    tree.mkdir()
    (tmp_path / "into_tree").symlink_to(tree)
    with pytest.raises(dl.LaneRefused, match="dataset tree"):
        dl.check_output_location(
            "x.ome.zarr", tmp_path / "into_tree", acq, dataset_roots=[tree]
        )
    (tmp_path / "tree_alias").symlink_to(tree)
    with pytest.raises(dl.LaneRefused, match="dataset tree"):
        dl.check_output_location(
            tree / "x.ome.zarr", tree, acq, dataset_roots=[tmp_path / "tree_alias"]
        )
    (tmp_path / "o2").mkdir()
    (tmp_path / "o2" / "dang.ome.zarr").symlink_to(tmp_path / "nowhere" / "t.ome.zarr")
    with pytest.raises(dl.LaneRefused, match="not inside out_root"):
        dl.check_output_location("dang.ome.zarr", tmp_path / "o2", acq)
    from opym.ome_zarr_writer import create_processed_store

    prod = tmp_path / "viewer" / f"{BASE}_dsr.ome.zarr"
    create_processed_store(prod, n_t=T, n_c=2, shape_zyx=(37, 16, 64))
    (tmp_path / "viewer" / "alias_dsr.ome.zarr").symlink_to(prod)
    with pytest.raises(dl.LaneRefused, match="not created by"):
        _run(acq, tmp_path / "viewer", name="alias_dsr.ome.zarr", timepoints=[0])
    assert sorted(p.name for p in (tmp_path / "viewer").iterdir()) == [
        prod.name,
        "alias_dsr.ome.zarr",
    ]
    # controls: a trailing slash, `./x` and `sub/../x` resolve inside out_root
    want = (out / "x.ome.zarr").resolve()
    assert dl.check_output_location(str(want) + "/", str(out) + "/", acq) == want
    assert dl.check_output_location("./x.ome.zarr", out, acq) == want
    assert dl.check_output_location(out / "sub" / ".." / "x.ome.zarr", out, acq) == want


# --- the edge mask -----------------------------------------------------------------


def test_recovered_support_mapping():
    from opym.dealias_route import scan_edge_support

    # the coarse -> recovered mapping alone (no erosion: the k support is the hull)
    ok = np.array([True, False, True])[:, None, None]
    got = dl.recovered_support(ok, 5, 1.0, 0.5, 0)  # planes at 0, .5, 1, 1.5, 2
    assert got[:, 0, 0].tolist() == [True, False, False, False, True]
    ok = np.ones((4, 1, 1), bool)
    ok[3] = False
    s = dl.recovered_support(ok, 16, 0.5, 0.136, 0)[:, 0, 0]  # past plane 3 -> 3
    pos = np.arange(16) * 0.136 / 0.5
    assert s.tolist() == (np.ceil(pos - 1e-9) < 3).tolist()
    # an all-True first volume gives the D09 k support alone, (n, 1, 1)
    full = dl.recovered_support(np.ones((12, 2, 2), bool), 45, 0.5, 0.136)
    want = scan_edge_support(12, 45, 0.5, 0.136)
    assert full.shape == (45, 1, 1) and np.array_equal(full, want)
    assert full[:, 0, 0].nonzero()[0][[0, -1]].tolist() == [8, 32]
    # and ANDs it with the mapped zeros of the first volume
    ok = np.ones((12, 2, 2), bool)
    ok[:, 0, 1] = False
    got = dl.recovered_support(ok, 45, 0.5, 0.136)
    assert got.shape == (45, 2, 2) and not got[:, 0, 1].any()
    assert np.array_equal(got[:, 1, 1], want[:, 0, 0])


def test_edge_mask_is_the_full_box_for_real_data(full_run, acq, tmp_path):
    d = StandIn()
    res = _run(acq, tmp_path / "o", decon=d, timepoints=[2])
    from opym.dealias_route import scan_edge_support

    (p,) = d.prepared
    Kf = p["shape"][0]
    assert p["frame"] == "raw" and p["support"].shape == (Kf, 1, 1)
    assert np.array_equal(p["support"], scan_edge_support(Z, Kf, DZ, XY))
    assert res.edge_support == {
        "source": f"{acq[0].name} t=0",
        "full_box": True,
        "zero_voxels": 0,
    }


def test_edge_mask_from_first_timepoint_of_channel0(tmp_path):
    (tmp_path / "acq").mkdir()
    zero_a = (slice(0, 2), slice(None), slice(None))  # ch0 t0: raw z-planes 0, 1
    zero_b = (slice(None), slice(0, 5), slice(None))  # ch1 t0: raw y rows 0..4
    raw = _write_raw(tmp_path / "acq", zero_c0_t0=zero_a, zero_c1_t0=zero_b)
    d = StandIn()
    res = _run(raw, tmp_path / "o", psf=[_psf(), _psf(0.05)], decon=d, timepoints=[1])
    assert len(d.prepared) == 2  # one plan per channel (two PSFs), both prepared
    first = np.asarray(zarr.open(str(raw[0] / "p0"), mode="r")[0])
    ok = np.rot90(first, 1, axes=(1, 2)) > 0
    assert not ok[:2].any() and ok[2:].all()
    for p in d.prepared:
        Kf = p["shape"][0]
        want = dl.recovered_support(ok, Kf, DZ, XY)
        assert p["support"].shape == p["shape"]
        assert np.array_equal(p["support"], want)
        # planes at coarse position < 2 are out (ch0 t0 zero planes), rows all in:
        # ch1's own zero rows and later timepoints play no part
        pos = np.arange(Kf) * XY / DZ
        k_sup = dl.recovered_support(np.ones_like(ok), Kf, DZ, XY)[:, 0, 0]
        assert (
            p["support"][:, 0, 0].tolist()
            == ((np.floor(pos + 1e-9) >= 2) & k_sup).tolist()
        )
        assert p["support"][Kf // 2].all()
    assert res.edge_support["full_box"] is False
    assert res.edge_support["zero_voxels"] == 2 * X * Y
    # it reaches the output: the stand-in multiplies by it, so early planes are dark
    vol = np.asarray(zarr.open(str(res.out_store / "0" / "0"), mode="r")[1, 1])
    assert vol.max() > 0


def test_empty_first_timepoint_is_refused(tmp_path):
    (tmp_path / "acq").mkdir()
    allz = (slice(None), slice(None), slice(None))
    raw = _write_raw(tmp_path / "acq", zero_c0_t0=allz)
    with pytest.raises(ValueError, match="first timepoint is empty"):
        _run(raw, tmp_path / "o", timepoints=[1])


# --- geometry and the command line -------------------------------------------------


def test_geometry_from_the_raw_store(acq):
    g = dl.raw_geometry(acq[0])
    assert (g.dz_um, g.xy_um, g.theta_deg, g.tilt_axis, g.tilt_sign) == (
        DZ,
        XY,
        60.0,
        2,
        -1,
    )
    assert dl.raw_geometry(acq[0], dz_um=0.3).dz_um == 0.3
    assert dl._channel_label(acq[1]) == "mScarlet_561nm"


def test_cli_needs_omw_torch(acq, tmp_path, monkeypatch, capsys):
    monkeypatch.setitem(sys.modules, "omw_torch", None)  # import fails
    with pytest.raises(SystemExit):
        dl.main(
            [
                str(acq[0]),
                "--out",
                "x_dsr.ome.zarr",
                "--out-root",
                str(tmp_path),
                "--psf",
                "nope.tif",
            ]
        )
    assert "omw_torch" in capsys.readouterr().err
    assert not (tmp_path / "x_dsr.ome.zarr").exists()
    assert dl._parse_timepoints("59-61,70") == [59, 60, 61, 70]


def test_library_never_imports_omw_torch(acq, tmp_path, monkeypatch):
    """A fake `omw_torch` first on the path that raises on import: the library path
    runs; the command line, which needs it, hits it."""
    import importlib

    fake = tmp_path / "fake" / "omw_torch"
    fake.mkdir(parents=True)
    (fake / "__init__.py").write_text("raise RuntimeError('opym imported omw_torch')\n")
    monkeypatch.delitem(sys.modules, "omw_torch", raising=False)
    monkeypatch.syspath_prepend(str(fake.parent))
    with pytest.raises(RuntimeError, match="opym imported omw_torch"):
        importlib.import_module("omw_torch")  # control: the fake is what imports
    res = _run(acq, tmp_path / "out", timepoints=[0])
    assert res.written == [(0, 0), (0, 1)] and "omw_torch" not in sys.modules
    with pytest.raises(RuntimeError, match="opym imported omw_torch"):
        dl.main(
            [str(acq[0]), "--out", "y.ome.zarr", "--out-root", str(tmp_path)]
            + ["--psf", "nope.tif"]
        )


# --- the roll API: record, gate, progress, prefix, load_decon -----------------------


def test_record_matches_the_golden_marker_and_reads_back(full_run):
    from opym import store
    from opym.testing import store as golden

    out = full_run["out"]
    rec = json.loads((out / store.ONCE_MARKER).read_text())
    want = golden.golden_once_marker()
    assert list(rec) == list(want)  # the same fields, in the same order
    for k in want:
        assert type(rec[k]) is type(want[k]) or None in (rec[k], want[k]), k
    assert rec["route_version"] == dl.ROUTE_VERSION == want["route_version"]
    assert (rec["n_t"], rec["n_t_used"], rec["n_t_declared"]) == (T, T, T)
    assert rec["provenance"] == {} and rec["decon_params"] is None  # StandIn
    for k in ("created_at", "completed_at"):
        assert len(rec[k]) == 20 and rec[k].endswith("Z"), rec[k]
    assert rec["created_at"] <= rec["completed_at"]
    assert store.once_product(out) == rec
    assert (
        dl.MARKER_NAME == store.ONCE_MARKER and dl.CREATED_BY == store.ONCE_CREATED_BY
    )


def test_gate_stops_cleanly_and_the_run_resumes(acq, tmp_path, full_run):
    from opym import store

    calls = []

    def gate(t):
        calls.append(t)
        return t < 1  # stop before timepoint 1

    res = _run(acq, tmp_path / "out", gate=gate)
    assert calls == [0, 1] and res.stopped and not res.complete
    assert res.written == [(0, 0), (0, 1)]
    prog = store.read_progress(res.out_store)
    assert prog["state"] == "running" and prog["done"] == [[0, 0], [0, 1]]
    assert store.once_product(res.out_store) is None
    rec = json.loads((res.out_store / store.ONCE_MARKER).read_text())
    assert rec["completed_at"] is None
    # stopped before the first timepoint: nothing is prepared or written
    d = StandIn()
    res0 = _run(acq, tmp_path / "out", decon=d, gate=lambda t: False)
    assert res0.stopped and res0.written == [] and d.prepared == []
    # a gate that pauses (blocks), then lets the run go on: resumes and completes
    seen = []

    def pausing(t):
        seen.append(t)
        return True

    res2 = _run(acq, tmp_path / "out", gate=pausing)
    assert seen == [1, 2] and not res2.stopped and res2.complete
    assert sorted(res2.written) == [(t, c) for t in (1, 2) for c in (0, 1)]
    got, want = _arrays(res.out_store), _arrays(full_run["ref"])
    assert all(np.array_equal(got[k], want[k]) for k in want)
    assert store.once_product(res.out_store)["route_version"] == dl.ROUTE_VERSION


def test_on_progress_after_each_timepoint_is_recorded(acq, tmp_path):
    from opym import store

    seen = []

    def watch(root):
        out = root / f"{BASE}_dsr.ome.zarr"

        def on_progress(t):
            done = store.read_progress(out)["done"]
            assert [t, 0] in done and [t, 1] in done  # durably recorded first
            seen.append(t)

        return on_progress

    _run(acq, tmp_path / "out", timepoints=[1], on_progress=watch(tmp_path / "out"))
    assert seen == [1]
    seen.clear()
    res = _run(acq, tmp_path / "out", on_progress=watch(tmp_path / "out"))
    assert seen == [0, 2] and res.complete  # in order; t=1 was already recorded
    # with a gate stop: every timepoint recorded before the stop is reported
    seen.clear()
    res = _run(
        acq, tmp_path / "o2", on_progress=watch(tmp_path / "o2"), gate=lambda t: t < 2
    )
    assert res.stopped and seen == [0, 1]
    assert store.complete_timepoints(store.read_progress(res.out_store)) == [0, 1]


def test_n_timepoints_prefix_completes_and_refuses_another(acq, tmp_path, full_run):
    from opym import store

    # finished short: timepoint 2 never arrived; the product is the 2-volume prefix
    back = [
        _take_away(p, 2, keep=tmp_path / "held" / f"c{c}") for c, p in enumerate(acq)
    ]
    res = _run(acq, tmp_path / "out", n_timepoints=2)
    assert res.complete and res.missing == []
    assert sorted(res.written) == [(t, c) for t in (0, 1) for c in (0, 1)]
    out = res.out_store
    assert store.frame_count(out) == 2 and store.read_progress(out)["n_t"] == 2
    rec = store.once_product(out)
    assert (rec["n_t"], rec["n_t_used"], rec["n_t_declared"]) == (2, 2, T)
    assert rec["raw_shape_tzyx"][0] == T
    times = _attrs(out)["opym_time"]
    assert times["times_s"] == [0.0, 5.0] and times["complete"] is True
    got, want = _arrays(out), _arrays(full_run["ref"])
    assert all(np.array_equal(got[k], want[k][:2]) for k in want)
    for f in back:
        f()
    # a resume with another T is refused, whether given or the default
    for n in (3, None):
        with pytest.raises(dl.LaneRefused, match="n_t"):
            _run(acq, tmp_path / "out", n_timepoints=n)
    assert _run(acq, tmp_path / "out", n_timepoints=2).written == []  # control
    with pytest.raises(ValueError, match="n_timepoints"):
        _run(acq, tmp_path / "o2", n_timepoints=T + 1)
    with pytest.raises(ValueError, match="n_timepoints"):
        _run(acq, tmp_path / "o2", n_timepoints=0)
    with pytest.raises(ValueError, match="timepoints must lie"):
        _run(acq, tmp_path / "o2", n_timepoints=2, timepoints=[2])


def test_n_timepoints_prefix_keeps_the_absent_volume_rule(acq, tmp_path):
    back = _take_away(acq[1], 1, 5, keep=tmp_path / "held" / "z5")
    res = _run(acq, tmp_path / "out", n_timepoints=2)
    assert res.missing == [1] and not res.complete
    assert sorted(res.written) == [(0, 0), (0, 1)]  # t=2 is past the prefix: unread
    back()
    res2 = _run(acq, tmp_path / "out", n_timepoints=2)
    assert sorted(res2.written) == [(1, 0), (1, 1)] and res2.complete


def test_provenance_is_stored_verbatim_and_must_be_plain_json(acq, tmp_path):
    from opym import store

    prov = {
        "opym_commit": "abc1234",
        "opym_dirty": False,
        "omw_torch_commit": "def5678",
        "psf": [{"path": "/p/psf.tif", "sha1": "00"}],
        "decon_preset": "prod",
        "erosion_um": 1.5,
    }
    res = _run(acq, tmp_path / "out", timepoints=[0], provenance=prov)
    rec = json.loads((res.out_store / store.ONCE_MARKER).read_text())
    assert rec["provenance"] == prov and "provenance_resumes" not in rec
    for bad in ({"t": (1, 2)}, {"x": float("nan")}, {"s": {1}}, {1: "int key"}, [1]):
        with pytest.raises(ValueError, match="provenance"):
            _run(acq, tmp_path / "o2", provenance=bad)
    assert not (tmp_path / "o2").exists()  # refused before anything was written
    res2 = _run(acq, tmp_path / "out", provenance=prov)  # same record: no entry
    assert res2.complete
    rec = json.loads((res.out_store / store.ONCE_MARKER).read_text())
    assert rec["provenance"] == prov and "provenance_resumes" not in rec


def test_resume_after_a_commit_change_proceeds_and_is_recorded(acq, tmp_path, full_run):
    from opym import store

    prov = {"opym_commit": "abc1234", "omw_torch_commit": "def5678"}
    new = dict(prov, opym_commit="0000000")
    res = _run(acq, tmp_path / "out", gate=lambda t: t < 1, provenance=prov)
    assert res.stopped and res.written == [(0, 0), (0, 1)]
    m = res.out_store / store.ONCE_MARKER
    # a deploy that only changes commits: the half-written store is finished
    res2 = _run(acq, tmp_path / "out", gate=lambda t: t < 2, provenance=new)
    assert res2.stopped and res2.written == [(1, 0), (1, 1)]
    rec = json.loads(m.read_text())
    assert rec["provenance"] == prov  # the original is kept
    (entry,) = rec["provenance_resumes"]
    assert entry["provenance"] == new and entry["from_t"] == 1
    assert len(entry["at"]) == 20 and entry["at"].endswith("Z")
    assert not list(res.out_store.glob(f".{store.ONCE_MARKER}.tmp-*"))  # atomic
    # the same new provenance again: nothing new to record; then back to the first
    res3 = _run(acq, tmp_path / "out", provenance=new)
    assert res3.complete and res3.written == [(2, 0), (2, 1)]
    rec = store.once_product(res.out_store)
    assert rec["provenance"] == prov and len(rec["provenance_resumes"]) == 1
    assert rec["completed_at"] is not None
    got, want = _arrays(res.out_store), _arrays(full_run["ref"])
    assert all(np.array_equal(got[k], want[k]) for k in want)
    # a resume that writes nothing records nothing
    assert _run(acq, tmp_path / "out", provenance={"x": 1}).written == []
    assert len(json.loads(m.read_text())["provenance_resumes"]) == 1
    # going back to an earlier provenance mid-store is a change too
    res4 = _run(acq, tmp_path / "o2", timepoints=[0], provenance=prov)
    _run(acq, tmp_path / "o2", timepoints=[1], provenance=new)
    _run(acq, tmp_path / "o2", timepoints=[2], provenance=prov)
    rec = json.loads((res4.out_store / store.ONCE_MARKER).read_text())
    assert [(e["provenance"], e["from_t"]) for e in rec["provenance_resumes"]] == [
        (new, 1),
        (prov, 2),
    ]


def test_decon_parameters_are_in_the_record_and_checked(acq, tmp_path):
    class Preset(StandIn):
        def __init__(self, params):
            super().__init__()
            self.params = params

    res = _run(acq, tmp_path / "out", timepoints=[0], decon=Preset({"it": 2}))
    rec = json.loads((res.out_store / dl.MARKER_NAME).read_text())
    assert rec["decon_params"] == {"it": 2}
    with pytest.raises(dl.LaneRefused, match="decon_params"):
        _run(acq, tmp_path / "out", decon=Preset({"it": 3}))
    with pytest.raises(dl.LaneRefused, match="decon_params"):  # new commits too
        _run(acq, tmp_path / "out", decon=Preset({"it": 3}), provenance={"c": "0"})
    assert _run(acq, tmp_path / "out", decon=Preset({"it": 2})).complete  # control


def test_refuses_a_store_from_before_the_route_version(acq, tmp_path):
    res = _run(acq, tmp_path / "out", timepoints=[0])
    m = res.out_store / dl.MARKER_NAME
    rec = json.loads(m.read_text())
    rec.pop("route_version")  # as T35 wrote it
    m.write_text(json.dumps(rec))
    with pytest.raises(dl.LaneRefused, match="route_version"):
        _run(acq, tmp_path / "out")
    # another route version is refused even when only the commits look different
    rec["route_version"] = "once-d09-0"
    m.write_text(json.dumps(rec))
    with pytest.raises(dl.LaneRefused, match="route_version"):
        _run(acq, tmp_path / "out", provenance={"opym_commit": "0000000"})


def test_once_folder_in_the_dataset_tree_gets_production_names(tmp_path, monkeypatch):
    """The roll writes `<dataset>/viewer/.once/<base>_dsr.ome.zarr`: allowed in the
    dataset tree, and every name inside is production's, so the rename into
    `viewer/` leaves the store as the standard one."""
    from opym import store

    tree = tmp_path / "mmfs9"
    sess = tree / "20261029"
    sess.mkdir(parents=True)
    raw = _write_raw(sess)
    monkeypatch.setattr(dl, "DATASET_ROOTS", (tree,))
    viewer = sess / BASE / "viewer"
    with pytest.raises(dl.LaneRefused, match="dataset tree"):  # control: not allowed
        _run(raw, viewer / ".once")
    res = _run(raw, viewer / ".once", allow_dataset_tree=True)
    out = res.out_store
    assert out == (viewer / ".once" / f"{BASE}_dsr.ome.zarr").resolve()
    assert res.complete and sorted(p.name for p in viewer.iterdir()) == [".once"]
    for rel, name in (("", BASE), ("0", BASE), ("1", f"{BASE} Z-MIP")):
        a = _attrs(out, rel)
        assert a["multiscales"][0]["name"] == name, rel
        assert a["omero"]["name"] == name, rel
    xml = (out / "OME" / "METADATA.ome.xml").read_text()
    assert f'Name="{BASE}"' in xml and "once" not in xml
    # the swap's rename: the standard path is then a once product
    std = viewer / f"{BASE}_dsr.ome.zarr"
    out.rename(std)
    assert store.once_product(std)["route_version"] == dl.ROUTE_VERSION


def _fake_omw_torch(root: Path, body: str | None = None) -> Path:
    pkg = root / "omw_torch"
    pkg.mkdir(parents=True)
    if body is None:
        body = "raise RuntimeError('opym imported omw_torch')\n"
    (pkg / "__init__.py").write_text(body)
    return pkg


def test_load_decon_without_omw_torch(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "omw_torch", None)  # not installed
    with pytest.raises(ImportError, match="needs omw_torch"):
        dl.load_decon(tmp_path / "nope.tif")
    # the fake package that raises on import: only load_decon imports it
    monkeypatch.delitem(sys.modules, "omw_torch")
    monkeypatch.syspath_prepend(str(_fake_omw_torch(tmp_path / "fake").parent))
    assert "omw_torch" not in sys.modules  # opym.dealias_lane is imported already
    with pytest.raises(RuntimeError, match="opym imported omw_torch"):
        dl.load_decon(tmp_path / "nope.tif")


def test_load_decon_builds_what_the_cli_builds(tmp_path, monkeypatch):
    tifffile = pytest.importorskip("tifffile")
    body = (
        "def opym_decon(params='prod', *, cache=False, knn_device=None):\n"
        "    return ('decon', params, knn_device)\n"
    )
    pkg = _fake_omw_torch(tmp_path / "fake", body)
    (pkg / "psfgen.py").write_text(
        "def psf_gen_new(psf, dz, dz_psf, cut, method):\n"
        "    CALLS.append((psf.shape, dz, dz_psf, cut, method))\n"
        "    return psf * 2\n"
        "CALLS = []\n"
    )
    for name in ("omw_torch", "omw_torch.psfgen"):  # the fake leaves with the test
        monkeypatch.setitem(sys.modules, name, None)
        monkeypatch.delitem(sys.modules, name)
    monkeypatch.syspath_prepend(str(pkg.parent))
    psf = _psf()
    tifffile.imwrite(tmp_path / "psf.tif", psf)
    got, decon = dl.load_decon(tmp_path / "psf.tif", "prod_mod", "cpu", psf_dz_um=0.2)
    assert decon == ("decon", "prod_mod", "cpu")
    assert got.dtype == np.float32 and np.array_equal(got, 2 * psf)
    from omw_torch import psfgen

    assert psfgen.CALLS == [((7, 9, 21), 0.2, 0.2, 1.5, "masked")]
    raw, _ = dl.load_decon(tmp_path / "psf.tif", clean=False)
    assert np.array_equal(raw, psf) and len(psfgen.CALLS) == 1


# --- GPU ---------------------------------------------------------------------------


@pytest.mark.gpu
def test_cuda_lane_matches_cpu_lane(full_run, tmp_path):
    """The CUDA path (pinned double buffers, device pyramid) writes what the CPU path
    writes, to the route's float32 rounding (<= 1 count, < 0.1% of voxels)."""
    from opym.dealias import _cuda_usable

    if not _cuda_usable():
        pytest.skip("no usable CUDA device")
    res = dl.run_once_prod(
        full_run["raw"],
        f"{BASE}_dsr.ome.zarr",
        psf=_psf(),
        decon=StandIn(),
        out_root=tmp_path,
        device="cuda",
    )
    assert res.complete
    got, want = _arrays(res.out_store), _arrays(full_run["out"])
    for k in want:
        d = np.abs(got[k].astype(np.int32) - want[k].astype(np.int32))
        assert d.max() <= 1 and (d > 0).mean() < 1e-3, k
