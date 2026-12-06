# Ruff style: Compliant
"""Processing P2s (docs/review/2026-11-review.md PROC-F3, F4, F9, F10, F11, F12).

CPU only: tickets are written to a tmp queue and read back; MATLAB and the GPU
are never involved.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from opym import petakit

# --------------------------------------------------------------------------
# PROC-F3: a ticket is never visible half-written
# --------------------------------------------------------------------------


def test_ticket_is_published_atomically(tmp_path, monkeypatch):
    """The server claims the oldest non-dot `*.json`; at the moment the final
    name appears it must already hold the whole ticket."""
    queue = tmp_path / "queue"
    queue.mkdir()
    seen = {}
    real_replace = os.replace

    def spy(src, dst):
        src, dst = Path(src), Path(dst)
        seen["src_name"] = src.name
        seen["dst_existed"] = dst.exists()
        seen["visible_json"] = [
            p.name for p in queue.glob("*.json") if not p.name.startswith(".")
        ]
        seen["body"] = json.loads(src.read_text())
        real_replace(src, dst)

    monkeypatch.setattr(petakit.os, "replace", spy)
    job = petakit._write_ticket({"jobType": "x", "n": 1}, "name", "LIVE", queue)

    assert seen["src_name"].startswith(".") and seen["src_name"].endswith(".tmp")
    assert not seen["dst_existed"]
    assert seen["visible_json"] == [], "the ticket was claimable before it was whole"
    assert seen["body"]["n"] == 1
    assert json.loads(job.read_text())["jobType"] == "x"
    assert list(queue.iterdir()) == [job], "no temp file left behind"


def test_failed_ticket_write_leaves_no_file(tmp_path):
    queue = tmp_path / "queue"
    queue.mkdir()
    with pytest.raises(TypeError):
        petakit._write_ticket({"bad": object()}, "name", "LIVE", queue)
    assert list(queue.iterdir()) == []


# --------------------------------------------------------------------------
# PROC-F4: the PSF z step is read from the PSF and sent as dz_psf
# --------------------------------------------------------------------------


def _write_psf(path: Path, spacing: float | None) -> Path:
    import numpy as np
    import tifffile

    meta = {"spacing": spacing, "unit": "um"} if spacing is not None else None
    tifffile.imwrite(
        path, np.ones((5, 4, 4), np.float32), imagej=meta is not None, metadata=meta
    )
    return path


def _deskew_params(tmp_path: Path, psf, **kwargs) -> dict:
    data = tmp_path / "data"
    data.mkdir(exist_ok=True)
    (data / "ds_C0_T000.tif").touch()
    return json.loads(
        petakit.submit_remote_deskew_job(
            input_target=data,
            z_step_um=0.5,
            psf_path=psf,
            channel_patterns=["_C0_T"],
            queue_dir=tmp_path / "queue",
            **kwargs,
        ).read_text()
    )["parameters"]


@pytest.mark.parametrize("spacing", [0.1, 0.25])
def test_deskew_ticket_carries_the_psf_spacing(tmp_path, spacing):
    psf = _write_psf(tmp_path / "psf.tif", spacing)
    assert _deskew_params(tmp_path, psf)["dz_psf"] == spacing


def test_explicit_dz_psf_wins_over_the_tag(tmp_path):
    psf = _write_psf(tmp_path / "psf.tif", 0.25)
    assert _deskew_params(tmp_path, psf, dz_psf=0.2)["dz_psf"] == 0.2


def test_untagged_psf_falls_back_to_the_legacy_step_with_a_warning(tmp_path, caplog):
    """No tag: the ticket says 0.1, exactly what MATLAB assumed before."""
    psf = _write_psf(tmp_path / "psf.tif", None)
    with caplog.at_level("WARNING", logger="opym.petakit"):
        assert _deskew_params(tmp_path, psf)["dz_psf"] == petakit.PSF_DZ_DEFAULT_UM
    assert "spacing" in caplog.text


def test_deskew_only_ticket_has_no_dz_psf(tmp_path):
    assert "dz_psf" not in _deskew_params(tmp_path, None)


def test_psfs_that_disagree_on_dz_are_refused(tmp_path):
    a = _write_psf(tmp_path / "a.tif", 0.1)
    b = _write_psf(tmp_path / "b.tif", 0.2)
    with pytest.raises(ValueError, match="disagree"):
        petakit.resolve_psf_dz([a, b])
    assert petakit.resolve_psf_dz([a, _write_psf(tmp_path / "c.tif", 0.1)]) == 0.1


@pytest.mark.parametrize("bad", [0, -0.1, float("nan")])
def test_nonsense_dz_psf_is_refused(bad):
    with pytest.raises(ValueError, match="positive"):
        petakit.resolve_psf_dz([], bad)


def test_live_tickets_carry_dz_psf(tmp_path):
    psf = _write_psf(tmp_path / "psf.tif", 0.25)
    zarr_params = petakit.live_zarr_parameters(
        tmp_path / "raw.zarr",
        0,
        0,
        mask_store=tmp_path / "raw.zarr",
        levels=[tmp_path / "l0"],
        mip=tmp_path / "mip",
        psf_path=psf,
        decon_dir=tmp_path / "decon",
        z_step_um=0.5,
    )
    assert zarr_params["dz_psf"] == 0.25
    ticket = petakit.submit_live_frames_job(
        [tmp_path / "f.tif"],
        tmp_path / "decon",
        tmp_path / "f.tif",
        [psf],
        ["_C0_T"],
        0.5,
        ticket_name="t",
        queue_dir=tmp_path / "q",
    )
    assert json.loads(ticket.read_text())["parameters"]["dz_psf"] == 0.25


# --------------------------------------------------------------------------
# PROC-F12: the full decon fingerprint covers every knob and the PSF
# --------------------------------------------------------------------------


def _current_ticket_params(tmp_path: Path, psf: Path, **override) -> dict:
    from opym.decon_config import deskew_decon_kwargs

    kwargs = deskew_decon_kwargs(psf)
    kwargs.update(override)
    return _deskew_params(tmp_path, psf, **kwargs)


def test_classic_fingerprint_is_unchanged_by_default(tmp_path, monkeypatch):
    """Every recorded registry row and .opym_live.json carries this string;
    the default must not move or the archive looks stale."""
    from opym import decon_config as dc

    monkeypatch.delenv(dc.FULL_FINGERPRINT_ENV, raising=False)
    monkeypatch.delenv("OPYM_DECON_PSF_MAP", raising=False)
    assert dc.decon_params_fingerprint() == "a0.2_o0.9_h0.4-1.0_d2"
    psf = _write_psf(tmp_path / "psf.tif", 0.1)
    params = _current_ticket_params(tmp_path, psf)
    assert dc.ticket_decon_fingerprint(params) == "a0.2_o0.9_h0.4-1.0_d2"
    # Negative control for the map work: unset, nothing is appended and the
    # ticket carries no map field.
    assert not {"psf_ref", "psf_map_sig", "psf_wavelengths_nm"} & set(params)


def test_full_fingerprint_of_a_current_ticket_matches_the_current_settings(
    tmp_path, monkeypatch
):
    from opym import decon_config as dc

    monkeypatch.delenv("OPYM_DECON_PSF_MAP", raising=False)

    psf = _write_psf(tmp_path / "psf.tif", 0.1)
    params = _current_ticket_params(tmp_path, psf)
    now = dc.decon_params_fingerprint(psf, full=True)
    assert dc.ticket_decon_fingerprint(params, full=True) == now
    assert now.startswith("a0.2_o0.9_h0.4-1.0_d2_e3_romw_i2_bx_mlinear_p")


@pytest.mark.parametrize(
    "override",
    [
        {"edge_erosion": 0},
        {"n_iters": 5},
        {"background": 90.0},
        {"interp_method": "cubic"},
        {"rl_method": "simplified"},
    ],
)
def test_each_missing_knob_now_changes_the_full_fingerprint(tmp_path, override):
    from opym import decon_config as dc

    psf = _write_psf(tmp_path / "psf.tif", 0.1)
    now = dc.decon_params_fingerprint(psf, full=True)
    params = _current_ticket_params(tmp_path, psf, **override)
    assert dc.ticket_decon_fingerprint(params, full=True) != now
    # ... and the classic fingerprint is blind to it (the finding).
    assert dc.ticket_decon_fingerprint(params, full=False) == (
        dc.decon_params_fingerprint(full=False)
    )


def test_editing_the_psf_in_place_changes_the_full_fingerprint(tmp_path):
    from opym import decon_config as dc

    psf = _write_psf(tmp_path / "psf.tif", 0.1)
    before = dc.decon_params_fingerprint(psf, full=True)
    _write_psf(psf, 0.1)
    os.utime(psf, (1_000_000_000, 1_000_000_000))
    assert dc.decon_params_fingerprint(psf, full=True) != before
    assert dc.psf_stamp(tmp_path / "missing.tif") == "?"


def test_env_switch_turns_the_full_fingerprint_on(tmp_path, monkeypatch):
    from opym import decon_config as dc

    psf = _write_psf(tmp_path / "psf.tif", 0.1)
    monkeypatch.delenv("OPYM_DECON_PSF_MAP", raising=False)
    monkeypatch.setenv("OPYM_DECON_PSF", str(psf))
    monkeypatch.setenv(dc.FULL_FINGERPRINT_ENV, "1")
    assert dc.decon_params_fingerprint() == dc.decon_params_fingerprint(psf, full=True)
    assert dc.decon_params_fingerprint().endswith(dc.psf_stamp(psf))
    monkeypatch.setenv(dc.FULL_FINGERPRINT_ENV, "0")
    assert dc.decon_params_fingerprint() == "a0.2_o0.9_h0.4-1.0_d2"


def test_old_ticket_without_the_extra_fields_never_matches_the_full_one(tmp_path):
    from opym import decon_config as dc

    legacy = {
        "run_decon": True,
        "psf_path": "/x/psf.tif",
        "wiener_alpha": 0.2,
        "otf_cum_thresh": 0.9,
        "hann_win_bounds": [0.4, 1.0],
        "damp_factor": 2.0,
    }
    assert dc.ticket_decon_fingerprint(legacy, full=False) == "a0.2_o0.9_h0.4-1.0_d2"
    assert "?" in dc.ticket_decon_fingerprint(legacy, full=True)


# --------------------------------------------------------------------------
# Per-channel PSF map (opym.psf_map): tickets and fingerprints
# --------------------------------------------------------------------------

_MAP_FIELDS = {"psf_ref", "psf_map_sig", "psf_wavelengths_nm"}

# `submit_remote_deskew_job` with the map unset, as the code before the map
# wrote it (psf_path and psf_stamp are filled in per test).
_GOLDEN_DESKEW_1CH = {
    "channel_patterns": ["_C0_T"],
    "damp_factor": 2.0,
    "decon_iter": 2,
    "deskew": True,
    "ds_dir_name": "DS",
    "dsr_dir_name": "DSR_decon",
    "dz_psf": 0.1,
    "edge_erosion": 3,
    "gpu_decon": True,
    "hann_win_bounds": [0.4, 1.0],
    "input_axis_order": "yxz",
    "interp_method": "linear",
    "objective_scan": False,
    "otf_cum_thresh": 0.9,
    "output_axis_order": "yxz",
    "reverse": True,
    "rl_method": "omw",
    "rotate": True,
    "run_decon": True,
    "save_mip": False,
    "sheet_angle_deg": 60.0,
    "wiener_alpha": 0.2,
    "xy_pixel_size": 0.136,
    "z_stage_scan": False,
    "z_step_um": 0.5,
    "zarr_input": False,
}


@pytest.fixture
def psf_map_files(tmp_path, monkeypatch):
    """A two-wavelength map (488, 561) on real tiny PSFs; the env var is set."""
    d = tmp_path / "psfs"
    d.mkdir()
    psfs = {
        "488": str(_write_psf(d / "psf_488.tif", 0.1)),
        "561": str(_write_psf(d / "psf_561.tif", 0.1)),
    }
    path = tmp_path / "psf_map.json"
    path.write_text(json.dumps({"version": 1, "key": "excitation_nm", "psfs": psfs}))
    monkeypatch.setenv("OPYM_DECON_PSF_MAP", str(path))
    return {int(k): Path(v) for k, v in psfs.items()}


def _map_deskew_params(tmp_path, labels, ref, **kwargs) -> dict:
    from opym import psf_map
    from opym.decon_config import deskew_decon_kwargs

    data = tmp_path / "data"
    data.mkdir(exist_ok=True)
    (data / "ds_C0_T000.tif").touch()
    return json.loads(
        petakit.submit_remote_deskew_job(
            input_target=data,
            z_step_um=0.5,
            psf_paths=psf_map.resolve_channel_psfs(labels),
            channel_patterns=[f"_C{i}_T" for i in range(len(labels))],
            queue_dir=tmp_path / "queue",
            **deskew_decon_kwargs(ref),
            **psf_map.psf_ticket_fields(labels, ref),
            **kwargs,
        ).read_text()
    )["parameters"]


def test_unset_map_deskew_ticket_equals_todays_golden(tmp_path, monkeypatch):
    monkeypatch.delenv("OPYM_DECON_PSF_MAP", raising=False)
    psf = _write_psf(tmp_path / "psf.tif", 0.1)
    params = _deskew_params(tmp_path, psf, **_current_deskew_kwargs(psf))
    golden = dict(
        _GOLDEN_DESKEW_1CH,
        psf_path=str(psf.resolve()),
        psf_stamp=petakit.psf_stamp(psf.resolve()),
    )
    assert params == golden


def test_unset_map_two_channel_ticket_is_unchanged(tmp_path, monkeypatch):
    monkeypatch.delenv("OPYM_DECON_PSF_MAP", raising=False)
    psf = _write_psf(tmp_path / "psf.tif", 0.1)
    data = tmp_path / "data"
    data.mkdir()
    (data / "ds_C0_T000.tif").touch()
    params = json.loads(
        petakit.submit_remote_deskew_job(
            input_target=data,
            z_step_um=0.5,
            psf_paths=[psf, psf],
            channel_patterns=["_C0_T", "_C1_T"],
            queue_dir=tmp_path / "queue",
            **_current_deskew_kwargs(psf),
        ).read_text()
    )["parameters"]
    assert params["psf_paths"] == [str(psf.resolve())] * 2
    assert not _MAP_FIELDS & set(params)


def _current_deskew_kwargs(psf) -> dict:
    from opym.decon_config import deskew_decon_kwargs

    return deskew_decon_kwargs(psf)


def test_map_fingerprint_has_a_signature_suffix_and_a_ticket_matches_it(
    tmp_path, psf_map_files
):
    from opym import decon_config as dc
    from opym import psf_map

    ref = _write_psf(tmp_path / "default.tif", 0.1)
    # a stamp unlike the mapped PSFs', so the check cannot pass by coincidence
    os.utime(ref, (1_000_000_000, 1_000_000_000))
    params = _map_deskew_params(tmp_path, ["mNG_488nm", "mScarlet_561nm"], ref)
    sig = psf_map.psf_map_signature()
    now = dc.decon_params_fingerprint()
    assert now == f"a0.2_o0.9_h0.4-1.0_d2_s{sig}"
    assert dc.ticket_decon_fingerprint(params) == now
    # full fingerprint: the suffix goes last
    assert dc.decon_params_fingerprint(ref, full=True).endswith(f"_s{sig}")
    assert dc.ticket_decon_fingerprint(params, full=True) == (
        dc.decon_params_fingerprint(ref, full=True)
    )


def test_editing_a_mapped_psf_makes_old_tickets_mismatch(tmp_path, psf_map_files):
    import time

    from opym import decon_config as dc

    ref = _write_psf(tmp_path / "default.tif", 0.1)
    params = _map_deskew_params(tmp_path, ["mNG_488nm", "mScarlet_561nm"], ref)
    assert dc.ticket_decon_fingerprint(params) == dc.decon_params_fingerprint()
    time.sleep(0.05)
    import numpy as np
    import tifffile

    tifffile.imwrite(
        psf_map_files[561],
        np.full((5, 4, 4), 7.0, np.float32),
        imagej=True,
        metadata={"spacing": 0.1, "unit": "um"},
    )
    assert dc.ticket_decon_fingerprint(params) != dc.decon_params_fingerprint()


def test_a_ticket_without_a_map_never_matches_a_map_fingerprint(
    tmp_path, psf_map_files
):
    """The classic ticket renders as before, so with a map on it is stale."""
    from opym import decon_config as dc

    ref = _write_psf(tmp_path / "default.tif", 0.1)
    classic = {
        "run_decon": True,
        "psf_path": str(ref),
        "wiener_alpha": 0.2,
        "otf_cum_thresh": 0.9,
        "hann_win_bounds": [0.4, 1.0],
        "damp_factor": 2.0,
    }
    assert dc.ticket_decon_fingerprint(classic) == "a0.2_o0.9_h0.4-1.0_d2"
    assert dc.ticket_decon_fingerprint(classic) != dc.decon_params_fingerprint()


def test_two_channel_map_ticket_carries_psf_paths_in_channel_order(
    tmp_path, psf_map_files
):
    from opym import psf_map

    ref = _write_psf(tmp_path / "default.tif", 0.1)
    # a channel order that is NOT ascending wavelength
    labels = ["mScarlet_561nm", "mNG_488nm"]
    params = _map_deskew_params(tmp_path, labels, ref)
    assert params["psf_paths"] == [
        str(psf_map_files[561].resolve()),
        str(psf_map_files[488].resolve()),
    ]
    assert params["psf_path"] == params["psf_paths"][0]
    assert params["psf_ref"] == str(ref)
    assert params["psf_map_sig"] == psf_map.psf_map_signature()
    assert params["psf_wavelengths_nm"] == [561, 488]
    assert params["dz_psf"] == 0.1  # one value for the whole ticket
    assert params["channel_patterns"] == ["_C0_T", "_C1_T"]


def test_one_channel_map_ticket_uses_the_mapped_psf(tmp_path, psf_map_files):
    ref = _write_psf(tmp_path / "default.tif", 0.1)
    params = _map_deskew_params(tmp_path, ["mScarlet_561nm"], ref)
    assert params["psf_path"] == str(psf_map_files[561].resolve())
    assert params["psf_paths"] == [params["psf_path"]]
    assert params["psf_wavelengths_nm"] == [561]


def test_unmapped_channel_stops_before_any_ticket(tmp_path, psf_map_files):
    from opym.psf_map import PsfMapError

    ref = _write_psf(tmp_path / "default.tif", 0.1)
    with pytest.raises(PsfMapError, match="CF647_638nm"):
        _map_deskew_params(tmp_path, ["mNG_488nm", "CF647_638nm"], ref)
    assert not (tmp_path / "queue").exists() or not list(
        (tmp_path / "queue").glob("*.json")
    )


def test_live_tickets_record_the_map_fields_only_when_given(tmp_path, psf_map_files):
    ref = _write_psf(tmp_path / "default.tif", 0.1)
    kw = {
        "mask_store": tmp_path / "raw.zarr",
        "levels": [tmp_path / "l0"],
        "mip": tmp_path / "mip",
        "decon_dir": tmp_path / "decon",
        "z_step_um": 0.5,
    }
    plain = petakit.live_zarr_parameters(
        tmp_path / "raw.zarr", 0, 1, psf_path=psf_map_files[561], **kw
    )
    assert not _MAP_FIELDS & set(plain)
    mapped = petakit.live_zarr_parameters(
        tmp_path / "raw.zarr",
        0,
        1,
        psf_path=psf_map_files[561],
        psf_ref=ref,
        psf_map_sig="abcd1234",
        psf_wavelengths_nm=[561],
        **kw,
    )
    assert mapped["psf_ref"] == str(ref) and mapped["psf_map_sig"] == "abcd1234"
    assert mapped["psf_wavelengths_nm"] == [561]


@pytest.mark.parametrize("batch", [False, True])
def test_fused_pipeline_routes_refuse_more_than_one_distinct_psf(tmp_path, batch):
    a = _write_psf(tmp_path / "a.tif", 0.1)
    b = _write_psf(tmp_path / "b.tif", 0.1)
    queue = tmp_path / "queue"
    out = tmp_path / "out.tif"
    if batch:

        def submit(psfs):
            return petakit.submit_pipeline_batch_job(
                [{"shm_path": "/x", "output_file": str(out)}],
                psfs,
                0.5,
                queue_dir=queue,
            )
    else:

        def submit(psfs):
            return petakit.submit_pipeline_job(
                out, tmp_path / "shm", psfs, 0.5, queue_dir=queue
            )

    with pytest.raises(ValueError, match="ONE PSF"):
        submit([a, b])
    # one PSF, alone or repeated per channel, is unchanged
    assert submit([a]).exists()
    assert submit([a, a]).exists()


# --------------------------------------------------------------------------
# PROC-F9: a complete processed store is not wiped by a new session
# --------------------------------------------------------------------------


def _store_kw():
    return {"n_t": 1, "n_c": 1, "shape_zyx": (4, 8, 8)}


def _complete_store(path: Path):
    import numpy as np

    from opym import ome_zarr_writer as w

    arrays = w.create_processed_store(path, **_store_kw())
    w.write_timepoint(path, 0, 0, np.full((4, 8, 8), 7, np.uint16))
    w.write_progress(path, n_t=1, n_c=1, done=[[0, 0]], state="complete")
    return arrays


def test_create_processed_store_refuses_a_complete_store(tmp_path):
    from opym import ome_zarr_writer as w

    store = tmp_path / "Cell_dsr.ome.zarr"
    _complete_store(store)
    with pytest.raises(w.ProcessedStoreComplete):
        w.create_processed_store(store, **_store_kw())
    # nothing was wiped
    assert w.read_progress(store)["state"] == "complete"
    assert (w.image_group(store)["0"][0, 0, 0] == 7).all()


def test_create_processed_store_move_aside_keeps_the_old_one(tmp_path):
    from opym import ome_zarr_writer as w

    store = tmp_path / "Cell_dsr.ome.zarr"
    _complete_store(store)
    w.create_processed_store(store, on_complete="move_aside", **_store_kw())
    assert w.read_progress(store)["state"] == "running"
    (aside,) = tmp_path.glob("Cell_dsr.ome.zarr.superseded-*")
    assert w.read_progress(aside)["state"] == "complete"
    assert (w.image_group(aside)["0"][0, 0, 0] == 7).all()


def test_create_processed_store_overwrite_still_available(tmp_path):
    from opym import ome_zarr_writer as w

    store = tmp_path / "Cell_dsr.ome.zarr"
    _complete_store(store)
    w.create_processed_store(store, on_complete="overwrite", **_store_kw())
    assert w.read_progress(store)["state"] == "running"
    assert not list(tmp_path.glob("*.superseded-*"))


@pytest.mark.parametrize("state", ["running", "failed"])
def test_unfinished_store_is_recreated_as_before(tmp_path, state):
    from opym import ome_zarr_writer as w

    store = tmp_path / "Cell_dsr.ome.zarr"
    w.create_processed_store(store, **_store_kw())
    w.write_progress(store, n_t=1, n_c=1, done=[], state=state)
    w.create_processed_store(store, **_store_kw())
    assert w.read_progress(store)["state"] == "running"


def test_legacy_create_store_is_guarded_too(tmp_path):
    import numpy as np

    from opym import ome_zarr_writer as w

    store = tmp_path / "legacy.ome.zarr"
    kw = {**_store_kw(), "dtype": np.uint16}
    w.create_store(store, **kw)
    w.write_progress(store, n_t=1, n_c=1, done=[[0, 0]], state="complete")
    with pytest.raises(w.ProcessedStoreComplete):
        w.create_store(store, **kw)
    w.create_store(store, on_complete="overwrite", **kw)


def test_bad_on_complete_value_is_rejected(tmp_path):
    from opym import ome_zarr_writer as w

    with pytest.raises(ValueError, match="on_complete"):
        w.create_processed_store(
            tmp_path / "x.ome.zarr", on_complete="x", **_store_kw()
        )


# --------------------------------------------------------------------------
# PROC-F10: the legacy TIFF path can refuse to guess dz
# --------------------------------------------------------------------------


def test_parse_z_step_reads_the_measured_step_either_way(tmp_path):
    from opym.metadata import parse_z_step

    (tmp_path / "AcqSettings.txt").write_text(json.dumps({"stepSizeUm": 0.4}))
    meta = tmp_path / "x_metadata.txt"
    assert parse_z_step(meta) == 0.4
    assert parse_z_step(meta, strict=True) == 0.4


def test_parse_z_step_missing_file_default_is_unchanged(tmp_path):
    from opym.metadata import parse_z_step

    meta = tmp_path / "x_metadata.txt"
    assert parse_z_step(meta, default_z_step=0.3) == 0.3
    assert parse_z_step(meta) == 1.0


def test_parse_z_step_strict_refuses_a_missing_file(tmp_path):
    from opym.metadata import ZStepUnknown, parse_z_step

    with pytest.raises(ZStepUnknown, match="refusing to guess"):
        parse_z_step(tmp_path / "x_metadata.txt", default_z_step=0.3, strict=True)


@pytest.mark.parametrize("body", ["{}", '{"useTimepoints": true}', "not json"])
def test_parse_z_step_strict_refuses_a_file_without_a_step(tmp_path, body):
    from opym.metadata import ZStepUnknown, parse_z_step

    (tmp_path / "AcqSettings.txt").write_text(body)
    assert parse_z_step(tmp_path / "m.txt", default_z_step=0.3) == 0.3
    with pytest.raises(ZStepUnknown):
        parse_z_step(tmp_path / "m.txt", default_z_step=0.3, strict=True)


# --------------------------------------------------------------------------
# PROC-F11: stale DSR output is flagged, and removable on request
# --------------------------------------------------------------------------


def _stale_tree(tmp_path: Path) -> Path:
    data = tmp_path / "data"
    for sub in ("DSR_nodecon", "Decon", "keep"):
        (data / sub).mkdir(parents=True, exist_ok=True)
        (data / sub / "old.tif").write_text("old")
    (data / "ds_C0_T000.tif").touch()
    return data


def _submit_over(tmp_path: Path, data: Path, psf=None, **kwargs):
    return petakit.submit_remote_deskew_job(
        input_target=data,
        z_step_um=0.5,
        dsr_dir_name="DSR_nodecon",
        psf_path=psf,
        channel_patterns=["_C0_T"],
        queue_dir=tmp_path / "queue",
        **kwargs,
    )


def test_default_keeps_stale_output_and_warns(tmp_path, caplog):
    data = _stale_tree(tmp_path)
    with caplog.at_level("WARNING", logger="opym.petakit"):
        _submit_over(tmp_path, data)
    assert (data / "DSR_nodecon" / "old.tif").exists()
    assert "OLD result" in caplog.text


def test_clean_stale_output_removes_dsr_only_without_a_psf(tmp_path):
    data = _stale_tree(tmp_path)
    _submit_over(tmp_path, data, clean_stale_output=True)
    assert not (data / "DSR_nodecon").exists()
    assert (data / "Decon" / "old.tif").exists(), "no decon requested: Decon kept"
    assert (data / "keep" / "old.tif").exists()
    assert (data / "ds_C0_T000.tif").exists()


def test_clean_stale_output_with_a_psf_also_removes_decon(tmp_path):
    data = _stale_tree(tmp_path)
    psf = _write_psf(tmp_path / "psf.tif", 0.1)
    _submit_over(tmp_path, data, psf=psf, clean_stale_output=True)
    assert not (data / "DSR_nodecon").exists() and not (data / "Decon").exists()
    assert (data / "keep" / "old.tif").exists()


def test_clean_stale_output_never_follows_a_dir_name_out_of_the_input(tmp_path):
    data = _stale_tree(tmp_path)
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "x").write_text("x")
    petakit.submit_remote_deskew_job(
        input_target=data,
        z_step_um=0.5,
        dsr_dir_name="../outside",
        channel_patterns=["_C0_T"],
        queue_dir=tmp_path / "queue",
        clean_stale_output=True,
    )
    assert (outside / "x").exists()
