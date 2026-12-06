"""With `OPYM_DECON_PSF_MAP` unset, the decon fingerprint and every decon
ticket are byte-identical to what opym main wrote before the map existed, so
merging the map re-queues nothing and changes no PetaKit input.

The golden values were computed on origin/main 2cccfc4 (before the map) by
running `_build_all` below on that checkout; they are pinned in
`fixtures/golden/psf_map_unset_main_2cccfc4.json` (do not regenerate it on a
branch: it is the before-the-map reference). Paths are
rendered relative to the test's tmp dir (`<TMP>`) and the PSF has a fixed size
and mtime, so its `psf_stamp` is fixed too. `submitterRev` (the git revision)
is the only field dropped. The negative controls set the map and require
these same outputs to move.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest
import zarr

from opym import decon_config as dc
from opym import petakit
from opym.stream import live_zarr
from opym.stream.live import LiveLane
from opym.stream.live_zarr import ZarrLiveLane

PSF_MTIME = 1_700_000_000
RAW_ZYX = (6, 16, 12)
MAP_ENV = "OPYM_DECON_PSF_MAP"


def _psf(tmp_path: Path) -> Path:
    """A non-TIFF PSF (no 'spacing' tag: dz_psf falls back to the default)
    with a fixed size and mtime."""
    p = tmp_path / "psf.tif"
    p.write_bytes(b"psf-bytes-0123456789")
    os.utime(p, (PSF_MTIME, PSF_MTIME))
    return p


def _norm(obj, tmp_path: Path):
    """JSON round trip with the tmp dir replaced by `<TMP>`."""
    text = json.dumps(obj, sort_keys=True)
    for root in {str(tmp_path), str(tmp_path.resolve())}:
        text = text.replace(root, "<TMP>")
    return json.loads(text)


def _read(ticket: Path, tmp_path: Path) -> dict:
    payload = json.loads(ticket.read_text())
    payload.pop("submitterRev", None)
    return _norm(payload, tmp_path)


def _jobs(tmp_path: Path) -> Path:
    jobs = tmp_path / "jobs"
    for d in ("queue_live", "completed", "failed"):
        (jobs / d).mkdir(parents=True, exist_ok=True)
    return jobs


def _queued(jobs: Path, tmp_path: Path) -> list[dict]:
    return [_read(p, tmp_path) for p in sorted((jobs / "queue_live").glob("*.json"))]


def _live_lane_tickets(tmp_path: Path, psf: Path) -> list[dict]:
    jobs = _jobs(tmp_path)
    lane = LiveLane(psf, jobs=jobs)
    stage_leaf = tmp_path / "stage" / "Cell_002"
    frames_dir = stage_leaf / "decon_stage"
    frames_dir.mkdir(parents=True)
    s = lane.start_session(
        "sess",
        base_name="Cell_002",
        num_timepoints=2,
        n_channels=2,
        frames_dir=frames_dir,
        stage_leaf=stage_leaf,
        dest_leaf=tmp_path / "gpfs" / "session_dir" / "Cell_002",
        z_step_um=0.5,
        channel_labels=["GFP 488", "mScarlet 561"],
    )
    for c in range(2):
        s.frame(0, c).write_bytes(b"staged")
        lane.frame_staged(s.session_id, 0, c)
    lane.pump()
    return _queued(jobs, tmp_path)


def _zarr_lane_tickets(tmp_path: Path, psf: Path) -> list[dict]:
    jobs = _jobs(tmp_path)
    lane = ZarrLiveLane(psf, jobs=jobs, qc=False)
    raw = []
    for c in range(2):
        a = zarr.open(
            str(tmp_path / "stage" / f"Cell_030_C{c}.ome.zarr" / "p0"),
            mode="w",
            shape=(1, *RAW_ZYX),
            chunks=(1, 1, *RAW_ZYX[1:]),
            dtype="uint16",
            dimension_separator="/",
        )
        raw.append(Path(a.store.path))
    s = lane.start_session(
        "zsess",
        base_name="Cell_030",
        num_timepoints=1,
        n_channels=2,
        raw_arrays=raw,
        raw_shape_zyx=RAW_ZYX,
        stage_leaf=tmp_path / "stage" / "Cell_030",
        dest_leaf=tmp_path / "gpfs" / "exp" / "Cell_030",
        z_step_um=0.5,
        channel_labels=["GFP 488", "mScarlet 561"],
        time_interval_s=10.0,
    )
    for c in range(2):
        lane.frame_staged(s.session_id, 0, c)
    lane.pump()
    # The PSF cache dir is a hash of the PSF's absolute path (the tmp dir), so
    # it is pinned as "the lane PSF's cache" rather than by its hex name.
    lane_cache = str(
        live_zarr.psf_cache_dir(jobs, psf, 0.5, RAW_ZYX, dc.deskew_decon_kwargs(psf))
    )
    tickets = []
    for ticket in sorted(jobs.joinpath("queue_live").glob("*.json")):
        payload = json.loads(ticket.read_text())
        params = payload["parameters"]
        if params.get("psf_cache_dir") == lane_cache:
            params["psf_cache_dir"] = "<LANE_PSF_CACHE>"
        payload.pop("submitterRev", None)
        tickets.append(_norm(payload, tmp_path))
    return tickets


def _build_all(tmp_path: Path) -> dict:
    """Every decon input the map touches, built with today's settings."""
    psf = _psf(tmp_path)
    kwargs = dc.deskew_decon_kwargs(psf)
    data = tmp_path / "data"
    data.mkdir()
    (data / "ds_C0_T000.tif").touch()
    queue = tmp_path / "queue"
    deskew_1ch = petakit.submit_remote_deskew_job(
        input_target=data,
        z_step_um=0.5,
        psf_path=psf,
        channel_patterns=["_C0_T"],
        queue_dir=queue,
        **kwargs,
    )
    deskew_2ch = petakit.submit_remote_deskew_job(
        input_target=data,
        z_step_um=0.5,
        psf_paths=[psf, psf],
        channel_patterns=["_C0_T", "_C1_T"],
        queue_dir=queue,
        **kwargs,
    )
    frames = petakit.submit_live_frames_job(
        [data / "ds_C0_T000.tif", data / "ds_C1_T000.tif"],
        tmp_path / "decon",
        data / "ds_C0_T000.tif",
        [psf, psf],
        ["_C0_T", "_C1_T"],
        0.5,
        ticket_name="frames",
        queue_dir=queue,
        **kwargs,
    )
    zarr_ticket = petakit.submit_live_zarr_job(
        tmp_path / "raw_C0.ome.zarr" / "p0",
        0,
        0,
        decon_dir=tmp_path / "decon",
        ticket_name="z",
        queue_dir=queue,
        mask_store=tmp_path / "raw_C0.ome.zarr" / "p0",
        levels=[str(tmp_path / "view" / "0")],
        mip=str(tmp_path / "view" / "mip"),
        z_step_um=0.5,
        psf_path=psf,
        **kwargs,
    )
    deskew_params = json.loads(deskew_1ch.read_text())["parameters"]
    return _norm(
        {
            "fingerprint": dc.decon_params_fingerprint(),
            "fingerprint_full": dc.decon_params_fingerprint(psf, full=True),
            "ticket_fingerprint": dc.ticket_decon_fingerprint(deskew_params),
            "ticket_fingerprint_full": dc.ticket_decon_fingerprint(
                deskew_params, full=True
            ),
            "deskew_kwargs": kwargs,
            "deskew_1ch": _read(deskew_1ch, tmp_path),
            "deskew_2ch": _read(deskew_2ch, tmp_path),
            "live_frames": _read(frames, tmp_path),
            "live_zarr": _read(zarr_ticket, tmp_path),
            "live_lane": _live_lane_tickets(tmp_path / "lane", psf),
            "zarr_lane": _zarr_lane_tickets(tmp_path / "zlane", psf),
        },
        tmp_path,
    )


@pytest.fixture
def clean_env(tmp_path, monkeypatch):
    monkeypatch.delenv(MAP_ENV, raising=False)
    monkeypatch.delenv(dc.FULL_FINGERPRINT_ENV, raising=False)
    monkeypatch.delenv("OPYM_DECON_PSF", raising=False)
    monkeypatch.setenv(live_zarr.VIEW_ROOT_ENV_VAR, str(tmp_path / "shm_view"))
    (tmp_path / "lane").mkdir()
    (tmp_path / "zlane").mkdir()


GOLDEN_PATH = (
    Path(__file__).parent / "fixtures" / "golden" / "psf_map_unset_main_2cccfc4.json"
)
GOLDEN = json.loads(GOLDEN_PATH.read_text())


def test_unset_map_outputs_equal_main_golden(tmp_path, clean_env):
    assert _build_all(tmp_path) == GOLDEN


@pytest.mark.parametrize("key", sorted(GOLDEN))
def test_unset_map_each_output_equals_main_golden(tmp_path, clean_env, key):
    """The same check per output, so a failure names what moved."""
    assert _build_all(tmp_path)[key] == GOLDEN[key]


def _set_map(tmp_path: Path, monkeypatch) -> None:
    d = tmp_path / "mapped"
    d.mkdir()
    psfs = {}
    for nm in (488, 561):
        p = d / f"psf_{nm}.tif"
        p.write_bytes(f"psf {nm}".encode())
        psfs[str(nm)] = str(p)
    path = tmp_path / "psf_map.json"
    path.write_text(json.dumps({"version": 1, "key": "excitation_nm", "psfs": psfs}))
    monkeypatch.setenv(MAP_ENV, str(path))


def test_negative_control_setting_the_map_moves_the_fingerprint(
    tmp_path, clean_env, monkeypatch
):
    _set_map(tmp_path, monkeypatch)
    psf = _psf(tmp_path)
    assert dc.decon_params_fingerprint() != GOLDEN["fingerprint"]
    assert dc.decon_params_fingerprint().startswith(GOLDEN["fingerprint"] + "_s")
    assert dc.decon_params_fingerprint(psf, full=True) != GOLDEN["fingerprint_full"]


def test_negative_control_setting_the_map_moves_the_lane_tickets(
    tmp_path, clean_env, monkeypatch
):
    _set_map(tmp_path, monkeypatch)
    psf = _psf(tmp_path)
    live = _live_lane_tickets(tmp_path / "lane", psf)
    zlane = _zarr_lane_tickets(tmp_path / "zlane", psf)
    assert live != GOLDEN["live_lane"]
    assert zlane != GOLDEN["zarr_lane"]
    assert {"psf_map_sig", "psf_ref", "psf_wavelengths_nm"} <= set(
        live[0]["parameters"]
    )
    for ticket in zlane:
        assert "psf_map_sig" in ticket["parameters"]


def test_negative_control_the_golden_check_catches_one_changed_byte(
    tmp_path, clean_env
):
    """The comparison is not vacuous: a one-character edit is caught."""
    built = _build_all(tmp_path)
    built["deskew_1ch"]["parameters"]["dz_psf"] = 0.10000001
    assert built != GOLDEN
