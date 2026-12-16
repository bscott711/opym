"""opym.dealias_tiff: an OME-TIFF raw acquisition as the once lane's input.

Synthetic acquisitions are written here with tifffile as OME-TIFF whose pages are in
an IRREGULAR (c, z) order, listed in the OME TiffData map (tifffile cannot write a
Micro-Manager IndexMap; the MMStack path is checked on real data at the end, skipped
where the data is absent). The reader must return the right planes where a page-index
read does not; the crop and channel map follow the crop stage's record (pipeline log
or MATLAB settings); ambiguity is refused; a timepoint with a missing plane is held
back; and TIFF and zarr inputs holding the same pixels give the same product.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

from opym import dealias_lane as dl
from opym import dealias_tiff as dt

torch = pytest.importorskip("torch")
zarr = pytest.importorskip("zarr")
tifffile = pytest.importorskip("tifffile")

XY, DZ = 0.136, 0.5
T, Z, Y, X = 3, 12, 48, 16  # one output channel's raw volume (T, Z, Y_crop, X_crop)
H, W = 128, 48  # the camera frame
TOP = (12, 60, 20, 36)  # y0, y1, x0, x1 (Python)
BOTTOM = (72, 120, 22, 38)
STEM = "Cell_9_MMStack_Pos0"
EPOCH0 = 1.78e9


def _psf():
    k = np.arange(21)[:, None, None]
    v = np.arange(7)[None, :, None]
    u = np.arange(9)[None, None, :]
    th = math.radians(60.0)
    y = (k - 10) * 0.1 - (u - 4) * XY * math.cos(th)
    z = (u - 4) * XY * math.sin(th)
    x = (v - 3) * XY
    return np.exp(-(x**2) / 0.08 - y**2 / 0.06 - z**2 / 0.3).astype(np.float32)


class StandIn:
    """Stand-in deconvolution: a [1/4, 1/2, 1/4] blur along k times the support."""

    def prepare(self, psf, shape, *, psf_pitch_um, pitch_um, frame, support):
        sup = support.to(torch.float32)

        def apply(x):
            y = 0.25 * torch.roll(x, 1, 0) + 0.5 * x + 0.25 * torch.roll(x, -1, 0)
            return y * sup

        return apply


def _frames(n_c: int, seed: int = 3) -> np.ndarray:
    """Raw camera frames `(T, Z, C, H, W)`: offset 100 plus structure that differs
    in every (t, z, c, half), so any swapped plane, channel or half is visible."""
    rng = np.random.default_rng(seed)
    f = 100 + rng.integers(0, 400, size=(T, Z, n_c, H, W))
    zz = np.arange(Z)[None, :, None, None, None]
    tt = np.arange(T)[:, None, None, None, None]
    cc = np.arange(n_c)[None, None, :, None, None]
    f += 37 * zz + 101 * tt + 503 * cc
    return f.astype(np.uint16)


def _ome_xml(n_c, order, *, dz=DZ, missing=()):
    """OME-XML for pages written in `order` (a list of (t, z, c)), with a Plane
    DeltaT for every plane (ms: 5 s per timepoint, 7 ms per plane)."""
    ns = "http://www.openmicroscopy.org/Schemas/OME/2016-06"
    tiffdata = "".join(
        f'<TiffData FirstT="{t}" FirstZ="{z}" FirstC="{c}" IFD="{i}" PlaneCount="1"/>'
        for i, (t, z, c) in enumerate(order)
    )
    planes = "".join(
        f'<Plane TheT="{t}" TheZ="{z}" TheC="{c}" '
        f'DeltaT="{5000.0 * t + 7.0 * (z * n_c + c) + 3.0}" DeltaTUnit="ms"/>'
        for t in range(T)
        for z in range(Z)
        for c in range(n_c)
        if (t, z, c) not in missing
    )
    chans = "".join(
        f'<Channel ID="Channel:0:{c}" SamplesPerPixel="1"/>' for c in range(n_c)
    )
    return (
        f'<?xml version="1.0" encoding="UTF-8"?><OME xmlns="{ns}">'
        '<Image ID="Image:0"><Pixels ID="Pixels:0" DimensionOrder="XYCZT" '
        f'Type="uint16" SizeX="{W}" SizeY="{H}" SizeC="{n_c}" SizeZ="{Z}" '
        f'SizeT="{T}" PhysicalSizeZ="{dz}" PhysicalSizeZUnit="&#181;m">'
        f"{chans}{tiffdata}{planes}</Pixels></Image></OME>"
    )


def _irregular_order(n_c, *, missing=()):
    """Per (t, z), the channels in arrival order: swapped at every z % 3 == 1."""
    out = []
    for t in range(T):
        for z in range(Z):
            cs = list(range(n_c))
            if z % 3 == 1:
                cs.reverse()
            out.extend((t, z, c) for c in cs if (t, z, c) not in missing)
    return out


def _write_ome(path: Path, frames, order, *, xml=None, **kw):
    with tifffile.TiffWriter(str(path)) as tw:
        for i, (t, z, c) in enumerate(order):
            tw.write(
                frames[t, z, c],
                photometric="minisblack",
                description=xml if i == 0 else None,
                metadata=None,
                **kw,
            )


def _crop(frames, t, rc, roi):
    y0, y1, x0, x1 = roi
    return frames[t, :, rc, y0:y1, x0:x1]


def make_acq(
    root: Path,
    *,
    n_c=2,
    out_channels=(0, 1),
    crop="pipeline",
    missing=(),
    acq=True,
    dz=DZ,
    write_kw=None,
    product_grid=True,
):
    """A leaf `root/Cell_9` with the OME-TIFF master, AcqSettings.txt and the crop
    stage's output (log or MATLAB settings, staged t=0 TIFFs, a deskew TIFF of the
    product grid). Returns `(leaf, master, frames)`."""
    from opym.utils import dsr_shape_zyx

    leaf = root / "Cell_9"
    leaf.mkdir(parents=True)
    frames = _frames(n_c)
    order = _irregular_order(n_c, missing=missing)
    master = leaf / f"{STEM}.ome.tif"
    _write_ome(
        master,
        frames,
        order,
        xml=_ome_xml(n_c, order, dz=dz, missing=missing),
        **(write_kw or {}),
    )
    if acq:
        (leaf / "AcqSettings.txt").write_text(
            json.dumps({"stepSizeUm": dz, "numSlices": Z, "numTimepoints": T})
        )
    rois = {"top": TOP, "bottom": BOTTOM}
    if crop == "pipeline":
        cdir = leaf / "processed_tiff_series_split"
        cdir.mkdir()
        (cdir / f"{STEM}_processing_log.json").write_text(
            json.dumps(
                {
                    "channels_exported": list(out_channels),
                    "rotate_90_degrees": True,
                    "source_base_file": str(master),
                    "rois": {
                        "top_roi": [list(TOP[:2]), list(TOP[2:])],
                        "bottom_roi": [list(BOTTOM[:2]), list(BOTTOM[2:])],
                    },
                }
            )
        )
        name = "{stem}_C{o}_T000.tif"
    else:
        cdir = leaf / STEM
        cdir.mkdir()

        def m(r):
            return f"{r[0] + 1}:{r[1]},{r[2] + 1}:{r[3]}"

        (cdir / "petakit_settings.json").write_text(
            json.dumps(
                {
                    "source_file": master.name,
                    "rois": {"top": m(TOP), "bottom": m(BOTTOM)},
                    "channels": [0, 1],
                    "rotate": True,
                }
            )
        )
        name = "{stem}_C{o:02d}_T0000.tif"
    for o in out_channels:
        rc, half = dt.output_channel_source(o)
        staged = np.rot90(_crop(frames, 0, rc, rois[half]), 1, axes=(1, 2))
        tifffile.imwrite(str(cdir / name.format(stem=STEM, o=o)), staged)
    if product_grid:
        (cdir / "Decon" / "DSR_decon").mkdir(parents=True)
        grid = dsr_shape_zyx((Z, Y, X), dz, XY, 60.0)
        tifffile.imwrite(
            str(cdir / "Decon" / "DSR_decon" / f"{STEM}_C0_T000.tif"),
            np.zeros(grid, np.uint16),
        )
    return leaf, master, frames


@pytest.fixture
def tacq(tmp_path):
    return make_acq(tmp_path / "raw")


# --- the reader ----------------------------------------------------------------------


def test_output_channel_source_is_the_crop_stage_map():
    assert [dt.output_channel_source(o) for o in range(8)] == [
        (0, "bottom"),
        (0, "top"),
        (1, "top"),
        (1, "bottom"),
        (2, "bottom"),
        (2, "top"),
        (3, "top"),
        (3, "bottom"),
    ]


def test_reader_returns_the_planes_and_page_order_does_not(tacq):
    leaf, master, frames = tacq
    with dt.open_tiff_raw(master) as src:
        assert src.series_kind == "ome" and src.shape_tzyx == (T, Z, Y, X)
        assert src.out_channels == [0, 1] and src.labels == ["C0", "C1"]
        for t in range(T):
            assert np.array_equal(src.read_volume(t, 0), _crop(frames, t, 0, BOTTOM))
            assert np.array_equal(src.read_volume(t, 1), _crop(frames, t, 0, TOP))
    # negative control: a page-index read (IFD = (t*Z + z)*C + c) gets other planes
    with tifffile.TiffFile(str(master)) as tf:
        naive = np.stack([tf.pages[(1 * Z + z) * 2 + 0].asarray() for z in range(Z)])
    y0, y1, x0, x1 = BOTTOM
    assert not np.array_equal(naive[:, y0:y1, x0:x1], _crop(frames, 1, 0, BOTTOM))


@pytest.mark.parametrize(
    "write_kw",
    [{}, {"rowsperstrip": 7}, {"compression": "zlib"}],
    ids=["one-strip", "strips", "zlib"],
)
def test_rows_pread_equals_tifffile_on_irregular_order(tmp_path, write_kw):
    """The ROI-rows pread and tifffile's own page read give the same bytes; a
    compressed plane goes through tifffile."""
    leaf, master, frames = make_acq(tmp_path, write_kw=write_kw)
    with dt.open_tiff_raw(master) as src:
        fast = all(src._contiguous(src._frame(0, z, 0), H, W) for z in range(Z))
        assert fast == ("compression" not in write_kw)
        for t in range(T):
            for c in (0, 1):
                a = src.read_volume(t, c)
                src._fast = False
                b = src.read_volume(t, c)
                src._fast = True
                assert np.array_equal(a, b)
                half = BOTTOM if c == 0 else TOP
                assert np.array_equal(a, _crop(frames, t, 0, half))


def test_four_channel_map_from_the_pipeline_log(tmp_path):
    leaf, master, frames = make_acq(tmp_path, out_channels=(3, 0, 2, 1))
    with dt.open_tiff_raw(master) as src:
        assert src.out_channels == [0, 1, 2, 3]
        assert src.channel_map == [
            [0, 0, "bottom"],
            [1, 0, "top"],
            [2, 1, "top"],
            [3, 1, "bottom"],
        ]
        assert src.provenance["crop_source"] == dt.CROP_PIPELINE
        want = [(0, BOTTOM), (0, TOP), (1, TOP), (1, BOTTOM)]
        for c, (rc, roi) in enumerate(want):
            assert np.array_equal(src.read_volume(2, c), _crop(frames, 2, rc, roi))


def test_matlab_hand_crop_rois_are_one_based_inclusive(tmp_path):
    leaf, master, frames = make_acq(tmp_path, crop="matlab", out_channels=(0, 1, 2, 3))
    with dt.open_tiff_raw(master) as src:
        assert src.provenance["crop_source"] == dt.CROP_MATLAB
        assert src.rois == {"top": TOP, "bottom": BOTTOM}
        assert src.out_channels == [0, 1, 2, 3]
        assert np.array_equal(src.read_volume(1, 2), _crop(frames, 1, 1, TOP))
        assert np.array_equal(src.read_volume(1, 3), _crop(frames, 1, 1, BOTTOM))
        rec = src.record()
        assert rec["crop_source"] == dt.CROP_MATLAB
        assert rec["crop_file"].endswith("petakit_settings.json")


def test_geometry_and_times_from_the_metadata(tacq):
    leaf, master, _ = tacq
    with dt.open_tiff_raw(leaf) as src:  # the leaf directory finds the master
        assert src.master == master.resolve()
        g = src.geometry()
        assert (g.dz_um, g.xy_um, g.theta_deg) == (DZ, XY, 60.0)
        # DeltaT of (t, z=0, c=0): 5000 t + 3 ms, relative to t=0
        assert src.times_s == [0.0, 5.0, 10.0]


# --- refusals ------------------------------------------------------------------------


def _refused(master, match, **kw):
    with pytest.raises(dt.TiffRefused, match=match):
        dt.open_tiff_raw(master, **kw)


def test_refuses_without_acq_settings_or_step(tmp_path):
    _, master, _ = make_acq(tmp_path / "a", acq=False)
    _refused(master, "AcqSettings")
    (master.parent / "AcqSettings.txt").write_text(json.dumps({"numSlices": Z}))
    _refused(master, "stepSizeUm")
    (master.parent / "AcqSettings.txt").write_text(json.dumps({"stepSizeUm": DZ}))
    dt.open_tiff_raw(master).close()  # allowed beside it


def test_refuses_a_step_other_than_the_ome_one(tmp_path):
    _, master, _ = make_acq(tmp_path)
    (master.parent / "AcqSettings.txt").write_text(json.dumps({"stepSizeUm": 0.3}))
    _refused(master, "PhysicalSizeZ")


def test_refuses_an_ambiguous_crop(tmp_path):
    leaf, master, _ = make_acq(tmp_path)
    cdir = leaf / "processed_tiff_series_split"
    (cdir / "petakit_settings.json").write_text("{}")
    _refused(master, "both a processing log", crop_dir=cdir)
    _refused(master, "both a processing log")  # as production resolves the dir
    (cdir / "petakit_settings.json").unlink()
    log = cdir / f"{STEM}_processing_log.json"
    body = log.read_text()
    log.unlink()
    _refused(master, "neither a processing log", crop_dir=cdir)
    log.write_text(body)
    (cdir / "Other_MMStack_Pos0_processing_log.json").write_text(body)
    _refused(master, "another master", crop_dir=cdir)
    (cdir / "Other_MMStack_Pos0_processing_log.json").unlink()
    dt.open_tiff_raw(master).close()


@pytest.mark.parametrize(
    "edit, match",
    [
        (lambda d: d.update(channels_exported=[0, 1, 2]), "disagree"),
        (lambda d: d.update(rotate_90_degrees=False), "rotated"),
        (lambda d: d.update(source_base_file="/x/Other.ome.tif"), "source_base_file"),
        (lambda d: d["rois"].update(top_roi=None), "needs the top ROI"),
        (lambda d: d["rois"].update(top_roi=[[12, 60], [20, 37]]), "differ in size"),
        (lambda d: d["rois"].update(bottom_roi=[[72, 129], [22, 38]]), "exceeds"),
    ],
    ids=["channels", "rotation", "master", "no-roi", "sizes", "frame"],
)
def test_refuses_a_log_that_does_not_fit(tmp_path, edit, match):
    leaf, master, _ = make_acq(tmp_path)
    log = leaf / "processed_tiff_series_split" / f"{STEM}_processing_log.json"
    d = json.loads(log.read_text())
    edit(d)
    log.write_text(json.dumps(d))
    _refused(master, match)


def test_refuses_staged_tiffs_of_another_shape(tmp_path):
    leaf, master, _ = make_acq(tmp_path)
    f = leaf / "processed_tiff_series_split" / f"{STEM}_C1_T000.tif"
    tifffile.imwrite(str(f), np.zeros((Z, Y, X), np.uint16))  # not rotated
    _refused(master, "staged shape")


def test_refuses_a_matlab_roi_it_cannot_parse(tmp_path):
    leaf, master, _ = make_acq(tmp_path, crop="matlab")
    p = leaf / STEM / "petakit_settings.json"
    d = json.loads(p.read_text())
    d["rois"]["top"] = "13:60,21:2:36"
    p.write_text(json.dumps(d))
    _refused(master, "y0:y1,x0:x1")


def test_product_grid_must_match_the_crop(tmp_path):
    leaf, master, _ = make_acq(tmp_path, product_grid=False)
    _refused(master, "no deskew output")
    dt.open_tiff_raw(master, check_product_grid=False).close()
    d = leaf / "processed_tiff_series_split" / "DSR"
    d.mkdir()
    tifffile.imwrite(str(d / f"{STEM}_C0_T000.tif"), np.zeros((10, 16, 64), np.uint16))
    _refused(master, "not made from this crop")


# --- completeness (F1) ---------------------------------------------------------------


def test_missing_plane_holds_its_timepoint_back(tmp_path):
    leaf, master, _ = make_acq(tmp_path, missing={(1, 3, 0), (2, 5, 1)})
    with dt.open_tiff_raw(master) as src:
        # (2, 5, 1) is raw channel 1, which output channels 0, 1 do not read
        assert [src.present(t) for t in range(T)] == [True, False, True]
        with pytest.raises(ValueError, match="incomplete"):
            src.read_volume(1, 0)
        res = dl.run_once_prod(
            src,
            "Cell_9_dsr.ome.zarr",
            psf=_psf(),
            decon=StandIn(),
            out_root=tmp_path / "out",
            device="cpu",
        )
    assert res.missing == [1] and not res.complete
    assert sorted(res.written) == [(0, 0), (0, 1), (2, 0), (2, 1)]
    prog = json.loads((res.out_store / ".opym_live.json").read_text())
    assert prog["state"] == "running"


# --- through the lane -----------------------------------------------------------------


def _zarr_twin(root: Path, frames) -> list[Path]:
    """Receiver stores holding output channels 0 and 1 of `frames` (raw c0 bottom
    and top), with the same times as the TIFF's DeltaT."""
    from opym.stream import rawmirror

    stores = []
    for c, roi in enumerate((BOTTOM, TOP)):
        p = root / f"Cell_9_C{c}_{488 + 73 * c}nm.ome.zarr"
        arr = rawmirror.create_channel_store(
            p, num_timepoints=T, shape_zyx=(Z, Y, X), dtype="uint16", z_step_um=DZ
        )
        for t in range(T):
            rawmirror.write_timepoint(
                arr, t, np.ascontiguousarray(_crop(frames, t, 0, roi))
            )
            rawmirror.write_epoch(p, t, EPOCH0 + 5.0 * t)
        stores.append(p)
    return stores


def _arrays(store: Path):
    return {
        k: np.asarray(zarr.open(str(store / k), mode="r"))
        for k in ("0/0", "0/1", "0/2", "1/0")
    }


def test_tiff_and_zarr_inputs_give_the_same_product(tacq, tmp_path):
    leaf, master, frames = tacq
    (tmp_path / "z").mkdir()
    stores = _zarr_twin(tmp_path / "z", frames)
    kw = dict(psf=_psf(), decon=StandIn(), device="cpu")
    rz = dl.run_once_prod(stores, "Cell_9_dsr.ome.zarr", out_root=tmp_path / "oz", **kw)
    with dt.open_tiff_raw(master) as src:
        rt = dl.run_once_prod(
            src, "Cell_9_dsr.ome.zarr", out_root=tmp_path / "ot", **kw
        )
    assert rz.complete and rt.complete
    a, b = _arrays(rz.out_store), _arrays(rt.out_store)
    for k in a:
        assert a[k].shape == b[k].shape and np.array_equal(a[k], b[k]), k
    assert a["0/0"].shape == (T, 2, 37, 16, 64) and a["0/0"].max() > 0
    ta = json.loads((rz.out_store / ".zattrs").read_text())["opym_time"]
    tb = json.loads((rt.out_store / ".zattrs").read_text())["opym_time"]
    assert ta["times_s"] == tb["times_s"] == [0.0, 5.0, 10.0]
    assert tb["source"] == f"OME Plane DeltaT of {master.name}"
    labels = json.loads((rt.out_store / ".zattrs").read_text())["omero"]["channels"]
    assert [c["label"] for c in labels] == ["C0", "C1"]
    # negative control: the top and bottom halves swapped give another product
    log = leaf / "processed_tiff_series_split" / f"{STEM}_processing_log.json"
    d = json.loads(log.read_text())
    d["rois"]["top_roi"], d["rois"]["bottom_roi"] = (
        d["rois"]["bottom_roi"],
        d["rois"]["top_roi"],
    )
    log.write_text(json.dumps(d))
    for o, roi in ((0, TOP), (1, BOTTOM)):  # the staged files as such a crop wrote
        staged = np.rot90(_crop(frames, 0, 0, roi), 1, axes=(1, 2))
        tifffile.imwrite(str(log.parent / f"{STEM}_C{o}_T000.tif"), staged)
    with dt.open_tiff_raw(master) as src:
        rs = dl.run_once_prod(
            src, "Cell_9_dsr.ome.zarr", out_root=tmp_path / "os", **kw
        )
    assert not np.array_equal(_arrays(rs.out_store)["0/0"], a["0/0"])


def test_record_resume_and_crop_change(tacq, tmp_path):
    leaf, master, _ = tacq
    kw = dict(psf=_psf(), decon=StandIn(), device="cpu", out_root=tmp_path / "o")
    with dt.open_tiff_raw(master) as src:
        r1 = dl.run_once_prod(src, "Cell_9_dsr.ome.zarr", **kw)
        rec = json.loads((r1.out_store / dl.MARKER_NAME).read_text())
        assert rec["raw_stores"] == [str(master.resolve())]
        assert rec["n_c"] == 2 and rec["channel_labels"] == ["C0", "C1"]
        assert rec["raw_shape_tzyx"] == [T, Z, Y, X]
        assert rec["geometry"] == {"xy_um": XY, "dz_um": DZ, "theta_deg": 60.0}
        ri = rec["raw_input"]
        assert ri["kind"] == "ome-tiff" and ri["master"] == str(master.resolve())
        assert ri["files"] == [str(master.resolve())]
        assert ri["crop_source"] == dt.CROP_PIPELINE
        assert ri["channel_map"] == [[0, 0, "bottom"], [1, 0, "top"]]
        assert ri["rois"] == {"top": list(TOP), "bottom": list(BOTTOM)}
        assert ri["dz_source"] == "AcqSettings.txt stepSizeUm"
        r2 = dl.run_once_prod(src, "Cell_9_dsr.ome.zarr", **kw)
        assert r2.written == [] and len(r2.skipped) == T * 2
    # the same store from another crop record is refused
    log = leaf / "processed_tiff_series_split" / f"{STEM}_processing_log.json"
    d = json.loads(log.read_text())
    d["channels_exported"] = [0]
    log.write_text(json.dumps(d))
    (log.parent / f"{STEM}_C1_T000.tif").unlink()
    with dt.open_tiff_raw(master) as src:
        with pytest.raises(dl.LaneRefused, match="other inputs"):
            dl.run_once_prod(src, "Cell_9_dsr.ome.zarr", **kw)


def test_lane_refuses_a_geometry_with_another_step(tacq, tmp_path):
    from opym.dealias import OPMGeometry

    _, master, _ = tacq
    g = OPMGeometry(xy_um=XY, dz_um=0.4, theta_deg=60.0, tilt_axis=2, tilt_sign=-1)
    with dt.open_tiff_raw(master) as src, pytest.raises(ValueError, match="dz"):
        dl.run_once_prod(
            src,
            "x.ome.zarr",
            psf=_psf(),
            decon=StandIn(),
            out_root=tmp_path,
            geometry=g,
            device="cpu",
        )


def test_output_may_not_overlap_the_tiff_files(tacq):
    leaf, master, _ = tacq
    with dt.open_tiff_raw(master) as src:
        # the product beside the raw files (the leaf's viewer/) is allowed
        out = dl.check_output_location(
            leaf / "viewer" / ".once" / "Cell_9_dsr.ome.zarr",
            leaf / "viewer" / ".once",
            src.paths,
        )
        assert out.parent.name == ".once"


# --- real data (read-only; skipped where absent) -------------------------------------

REAL = Path(
    "/mmfs1/scratch/jacks.local/microscopy/20250917_ND_LatB_CaV-dHL60_D5/"
    "DMSO_D5_S4_LatB"
)


@pytest.mark.skipif(not REAL.is_dir(), reason="real MMStack dataset not mounted")
def test_real_mmstack_equals_the_staged_crop_petakit_read():
    """T60's bit-exact check through this reader: rot90 of the volume read from
    the MMStack series is the staged TIFF PetaKit deskewed (t = 0, all z)."""
    with dt.open_tiff_raw(REAL) as src:
        assert src.series_kind == "mmstack" and src.shape_tzyx == (65, 50, 576, 1152)
        assert src.dz_um == 1.0 and src.channel_map == [[0, 0, "bottom"]]
        v = src.read_volume(0, 0)
        staged = tifffile.imread(
            str(
                REAL
                / "processed_tiff_series_split"
                / "DMSO_D5_S4_LatB_MMStack_Pos0_C0_T000.tif"
            )
        )
        assert np.array_equal(np.rot90(v, 1, axes=(1, 2)), staged)
        assert not np.array_equal(np.rot90(v, -1, axes=(1, 2)), staged)
        assert src.present(0) and src.times_s[:2] == [0.0, 7.571]
