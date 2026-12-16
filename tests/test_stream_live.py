"""Tests for the live lane (opym.stream.live): dispatch, batching, copy-out,
retry, finalize and the .live_status.json hand-off. A fake server stands in
for MATLAB: it moves a ticket to completed/ and writes the DSR + MIP files
run_live_frames.m would."""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

import numpy as np
import pytest
import tifffile

from opym import lanes
from opym.stream import live as live_mod
from opym.stream.live import LIVE_STATUS_NAME, LiveLane, read_live_status


@pytest.fixture
def psf(tmp_path):
    p = tmp_path / "psf.tif"
    p.write_bytes(b"psf")
    return p


def _lane(tmp_path, psf, **kw):
    jobs = tmp_path / "jobs"
    for d in ("queue_live", "completed", "failed"):
        (jobs / d).mkdir(parents=True, exist_ok=True)
    return LiveLane(psf, jobs=jobs, **kw), jobs


def _session(lane, tmp_path, n_t=4, n_c=2, base="Cell_002"):
    stage_leaf = tmp_path / "stage" / base
    frames_dir = stage_leaf / "decon_stage"
    frames_dir.mkdir(parents=True)
    s = lane.start_session(
        "sess",
        base_name=base,
        num_timepoints=n_t,
        n_channels=n_c,
        frames_dir=frames_dir,
        stage_leaf=stage_leaf,
        dest_leaf=tmp_path / "gpfs" / "session_dir" / base,
        z_step_um=0.5,
    )
    return s


def _stage(lane, s, t, c):
    s.frame(t, c).write_bytes(b"staged")
    lane.frame_staged(s.session_id, t, c)


def _tickets(jobs):
    out = []
    for p in sorted((jobs / "queue_live").glob("LIVE_*.json")):
        out.append((p, json.loads(p.read_text())))
    return out


DSR_SHAPE = (6, 8, 10)


def _dsr_volume(stem):
    """A small deterministic DSR volume per frame name."""
    seed = sum(map(ord, stem))
    return np.random.default_rng(seed).integers(0, 4000, DSR_SHAPE, dtype=np.uint16)


def _complete(jobs, s, ticket_path, psf_dir="DSR_decon"):
    """What the MATLAB server + run_live_frames.m leave behind."""
    ticket = json.loads(ticket_path.read_text())
    dsr = s.decon_dir / psf_dir
    (dsr / "MIPs").mkdir(parents=True, exist_ok=True)
    for f in ticket["parameters"]["frames"]:
        stem = os.path.basename(f)[:-4]
        tifffile.imwrite(dsr / f"{stem}.tif", _dsr_volume(stem))
        tifffile.imwrite(dsr / "MIPs" / f"{stem}_MIP_z.tif", _dsr_volume(stem).max(0))
    os.replace(ticket_path, jobs / "completed" / ticket_path.name)


def _pump_until(lane, pred, timeout=5.0):
    deadline = time.time() + timeout
    while time.time() < deadline:
        lane.pump()
        if pred():
            return True
        time.sleep(0.02)
    return pred()


def test_gpfs_leaf_is_created_so_output_resolves_next_to_the_raw_data(tmp_path, psf):
    lane, _ = _lane(tmp_path, psf)
    s = _session(lane, tmp_path)
    dest = tmp_path / "gpfs" / "session_dir" / "Cell_002"
    assert s.dsr_dir == dest / "decon_stage" / "Decon" / "DSR_decon"
    assert read_live_status(s.dsr_dir)["state"] == "running"


def test_only_complete_timepoints_are_dispatched(tmp_path, psf):
    lane, jobs = _lane(tmp_path, psf)
    s = _session(lane, tmp_path)
    _stage(lane, s, 0, 0)
    lane.pump()
    assert _tickets(jobs) == []
    _stage(lane, s, 0, 1)
    lane.pump()
    [(_, ticket)] = _tickets(jobs)
    p = ticket["parameters"]
    assert ticket["jobType"] == "live"
    assert [os.path.basename(f) for f in p["frames"]] == [
        "Cell_002_C0_T000.tif",
        "Cell_002_C1_T000.tif",
    ]
    assert p["channel_patterns"] == ["_C0_T", "_C1_T"]
    assert p["erode_mask_source"].endswith("Cell_002_C0_T000.tif")
    assert p["decon_dir"] == str(s.decon_dir)
    # Same parameters the backfill uses (opym.decon_config).
    assert p["interp_method"] == "linear" and p["wiener_alpha"] == 0.20
    assert p["edge_erosion"] == 3 and p["gpu_decon"] is True
    assert p["z_step_um"] == 0.5


def test_backlog_is_batched_into_the_free_slots(tmp_path, psf):
    lane, jobs = _lane(tmp_path, psf, max_outstanding=2)
    s = _session(lane, tmp_path, n_t=6)
    for t in range(6):
        for c in range(2):
            _stage(lane, s, t, c)
    lane.pump()
    tickets = _tickets(jobs)
    assert len(tickets) == 2
    per_ticket = [len(t["parameters"]["frames"]) // 2 for _, t in tickets]
    assert per_ticket == [3, 3]


def test_completed_ticket_is_copied_to_gpfs_and_freed_from_ram(tmp_path, psf):
    lane, jobs = _lane(tmp_path, psf)
    s = _session(lane, tmp_path)
    for t in (0, 1):
        for c in range(2):
            _stage(lane, s, t, c)
    lane.pump()
    for path, _ in _tickets(jobs):
        _complete(jobs, s, path)
    assert _pump_until(lane, lambda: s.done == {0, 1})

    for t in (0, 1):
        for c in range(2):
            name = f"Cell_002_C{c}_T{t:03d}"
            assert np.array_equal(
                tifffile.imread(s.dsr_dir / f"{name}.tif"), _dsr_volume(name)
            )
            assert (s.dsr_dir / "MIPs" / f"{name}_MIP_z.tif").exists()
            assert not (s.decon_dir / "DSR_decon" / f"{name}.tif").exists()
    # Staged input is freed, except the erosion-mask source (first C0 frame).
    assert s.frame(0, 0).exists()
    assert not s.frame(0, 1).exists() and not s.frame(1, 0).exists()
    assert not list(s.dsr_dir.glob(".*.copying"))
    assert read_live_status(s.dsr_dir)["timepoints_done"] == [0, 1]


def test_failed_ticket_is_retried_once_then_left_to_the_backfill(tmp_path, psf):
    lane, jobs = _lane(tmp_path, psf)
    s = _session(lane, tmp_path, n_t=1)
    for c in range(2):
        _stage(lane, s, 0, c)
    lane.end_session("sess")
    lane.pump()
    for attempt in range(2):
        [(path, _)] = _tickets(jobs)
        os.replace(path, jobs / "failed" / path.name)
        lane.pump()
    assert "sess" not in lane.sessions  # finalized
    status = read_live_status(s.dsr_dir)
    assert status["state"] == "failed" and status["timepoints_failed"] == [0]


def test_session_finalizes_complete_with_provenance(tmp_path, psf):
    lane, jobs = _lane(tmp_path, psf)
    s = _session(lane, tmp_path, n_t=2)
    for t in range(2):
        for c in range(2):
            _stage(lane, s, t, c)
    lane.pump()
    for path, _ in _tickets(jobs):
        _complete(jobs, s, path)
    lane.end_session("sess")
    assert _pump_until(lane, lambda: "sess" not in lane.sessions)

    status = json.loads((s.dsr_dir / LIVE_STATUS_NAME).read_text())
    assert status["state"] == "complete"
    assert status["timepoints_done"] == [0, 1]
    assert status["decon_psf"] == str(psf)
    assert status["decon_params"] == "a0.2_o0.9_h0.4-1.0_d2"
    assert status["interp_method"] == "linear"
    assert not s.work_dir.exists()
    assert not s.frames_dir.exists()
    assert not s.work_dir.parent.exists()  # the RAM stage leaf is gone too
    assert not lane.busy()


def test_partial_last_timepoint_does_not_block_completion(tmp_path, psf):
    """An aborted acquisition can end with only some channels of its last
    timepoint; that timepoint is not processed (the backfill's own
    dataset_timepoints drops it too) and the session still completes."""
    lane, jobs = _lane(tmp_path, psf)
    s = _session(lane, tmp_path, n_t=3)
    for c in range(2):
        _stage(lane, s, 0, c)
    _stage(lane, s, 1, 0)
    lane.pump()
    [(path, _)] = _tickets(jobs)
    _complete(jobs, s, path)
    lane.end_session("sess")
    assert _pump_until(lane, lambda: "sess" not in lane.sessions)
    assert read_live_status(s.dsr_dir)["state"] == "complete"


def test_status_freshness(tmp_path):
    assert live_mod.live_status_is_fresh({"updated_at": time.time()})
    assert not live_mod.live_status_is_fresh({"updated_at": time.time() - 3600})


def test_receiver_hands_time_lapse_sessions_to_the_live_lane(
    tmp_path, monkeypatch, psf
):
    """End to end through the real receiver: a 2T x 2C session with the live
    lane on queues live tickets, holds the lease, and does not drain the
    staged TIFFs the lane consumes."""
    import zmq

    from opym.stream.protocol import MSG_FRAME, MSG_SESSION_START, pack_message
    from opym.stream.receiver import StreamReceiver

    monkeypatch.setenv("OPYM_LIVE_LANE", "1")
    monkeypatch.setenv("OPYM_DECON_PSF", str(psf))
    monkeypatch.setenv("OPYM_STREAM_STAGE_ROOT", str(tmp_path / "stage"))
    recv = StreamReceiver(bind_addr="tcp://127.0.0.1:0", ack_every_n_frames=1)
    try:
        endpoint = recv._socket.getsockopt(zmq.LAST_ENDPOINT).decode()
        sock = zmq.Context.instance().socket(zmq.DEALER)
        sock.setsockopt(zmq.IDENTITY, b"sess-live")
        sock.connect(endpoint)
        header = {
            "base_name": "Cell_009",
            "raw_root": str(tmp_path / "raw"),
            "dtype": "uint16",
            "shape_zyx": [3, 5, 7],
            "num_timepoints": 2,
            "channels": [0, 1],
            "channel_names": ["GFP_488", "mScarlet_561"],
            "z_step_um": 0.5,
        }
        sock.send_multipart(pack_message(MSG_SESSION_START, "sess-live", header))
        recv._run_once()
        sock.recv_multipart()
        assert recv.sessions["sess-live"].live
        import numpy as np

        for i, (t, c) in enumerate([(0, 0), (0, 1)]):
            vol = np.full((3, 5, 7), 7, dtype=np.uint16)
            fh = {
                "t": t,
                "c": c,
                "frame_index": i,
                "timestamp": 0.0,
                "camera_id": 0,
                "shape_zyx": [3, 5, 7],
                "dtype": "uint16",
            }
            sock.send_multipart(pack_message(MSG_FRAME, "sess-live", fh, vol.tobytes()))
            recv._run_once()
            sock.recv_multipart()
        recv._run_once()
        tickets = list(lanes.live_queue_dir().glob("LIVE_Cell_009_*.json"))
        assert len(tickets) == 1
        assert lanes.live_lease_active()
        sock.close(linger=0)
    finally:
        recv.close()


def test_receiver_hands_single_timepoint_sessions_to_the_live_lane_too(
    tmp_path, monkeypatch, psf
):
    """A quick alignment/test snap (1T) is exactly as useful to see live as a
    real time-lapse, and the live lane itself has no T>1 assumption -- only
    the receiver's old guard did."""
    import zmq

    from opym.stream.protocol import MSG_FRAME, MSG_SESSION_START, pack_message
    from opym.stream.receiver import StreamReceiver

    monkeypatch.setenv("OPYM_LIVE_LANE", "1")
    monkeypatch.setenv("OPYM_DECON_PSF", str(psf))
    monkeypatch.setenv("OPYM_STREAM_STAGE_ROOT", str(tmp_path / "stage"))
    recv = StreamReceiver(bind_addr="tcp://127.0.0.1:0", ack_every_n_frames=1)
    try:
        endpoint = recv._socket.getsockopt(zmq.LAST_ENDPOINT).decode()
        sock = zmq.Context.instance().socket(zmq.DEALER)
        sock.setsockopt(zmq.IDENTITY, b"sess-snap")
        sock.connect(endpoint)
        header = {
            "base_name": "AlignTest",
            "raw_root": str(tmp_path / "raw"),
            "dtype": "uint16",
            "shape_zyx": [3, 5, 7],
            "num_timepoints": 1,
            "channels": [0],
            "channel_names": ["GFP_488"],
            "z_step_um": 0.5,
        }
        sock.send_multipart(pack_message(MSG_SESSION_START, "sess-snap", header))
        recv._run_once()
        sock.recv_multipart()
        assert recv.sessions["sess-snap"].live
        import numpy as np

        vol = np.full((3, 5, 7), 7, dtype=np.uint16)
        fh = {
            "t": 0,
            "c": 0,
            "frame_index": 0,
            "timestamp": 0.0,
            "camera_id": 0,
            "shape_zyx": [3, 5, 7],
            "dtype": "uint16",
        }
        sock.send_multipart(pack_message(MSG_FRAME, "sess-snap", fh, vol.tobytes()))
        recv._run_once()
        sock.recv_multipart()
        recv._run_once()
        tickets = list(lanes.live_queue_dir().glob("LIVE_AlignTest_*.json"))
        assert len(tickets) == 1
        # The bug this guards: the receiver used to stage a single-timepoint
        # frame under the batch path's static name (e.g. "sample_GFP_488.tif"),
        # but a live ticket's frame list always names it "_C{c}_T{ttt}.tif"
        # (LiveSession.frame, opym.stream.live) -- so MATLAB's own imfinfo on
        # it failed outright once single-timepoint sessions started going
        # live. Every frame the ticket lists must actually be there.
        ticket = json.loads(tickets[0].read_text())
        for f in ticket["parameters"]["frames"]:
            assert Path(f).name == "AlignTest_C0_T000.tif"
            assert Path(f).exists(), f
        sock.close(linger=0)
    finally:
        recv.close()


def test_viewer_store_grows_as_timepoints_finish(tmp_path, psf):
    """napari's store: the backfill export's path and layout, every finished
    (t, c) written at full resolution, progress recorded as it goes."""
    import zarr

    from opym.ome_zarr_writer import complete_timepoints, read_progress

    lane, jobs = _lane(tmp_path, psf)
    s = lane.start_session(
        "sess",
        base_name="Cell_002",
        num_timepoints=3,
        n_channels=2,
        frames_dir=(tmp_path / "stage" / "Cell_002" / "decon_stage"),
        stage_leaf=tmp_path / "stage" / "Cell_002",
        dest_leaf=tmp_path / "gpfs" / "session_dir" / "Cell_002",
        z_step_um=0.5,
        channel_labels=["GFP 488", "mScarlet 561"],
    )
    s.frames_dir.mkdir(parents=True)
    assert s.zarr_path == (
        tmp_path
        / "gpfs"
        / "session_dir"
        / "Cell_002"
        / "viewer"
        / "Cell_002_dsr.ome.zarr"
    )
    latest = json.loads((jobs / "live_latest.json").read_text())
    assert latest["store"] == str(s.zarr_path)

    for c in range(2):
        _stage(lane, s, 0, c)
    lane.pump()
    [(path, _)] = _tickets(jobs)
    _complete(jobs, s, path)
    assert _pump_until(lane, lambda: s.done == {0})

    root = zarr.open_group(str(s.zarr_path), mode="r")
    assert root["0"].shape == (3, 2) + DSR_SHAPE
    for c in range(2):
        assert np.array_equal(root["0"][0, c], _dsr_volume(f"Cell_002_C{c}_T000"))
    assert not root["0"][1].any()  # not yet written: zeros
    assert [ch["label"] for ch in root.attrs["omero"]["channels"]] == [
        "GFP 488",
        "mScarlet 561",
    ]
    progress = read_progress(s.zarr_path)
    assert progress["state"] == "running" and complete_timepoints(progress) == [0]

    lane.end_session("sess")
    assert _pump_until(lane, lambda: "sess" not in lane.sessions)
    assert read_progress(s.zarr_path)["state"] == "complete"


def _start(lane, tmp_path, sid, base="Cell_004", n_t=4):
    stage_leaf = tmp_path / "stage" / base
    frames_dir = stage_leaf / "decon_stage"
    frames_dir.mkdir(parents=True, exist_ok=True)
    return lane.start_session(
        sid,
        base_name=base,
        num_timepoints=n_t,
        n_channels=2,
        frames_dir=frames_dir,
        stage_leaf=stage_leaf,
        dest_leaf=tmp_path / "gpfs" / "session_dir" / base,
        z_step_um=0.5,
    )


def test_empty_rerun_with_the_same_name_does_not_delete_the_first_runs_frames(
    tmp_path, psf
):
    """2026-09-24 Cell_004: a run streamed 2 timepoints and stopped; an empty
    re-run under the same name started a minute later and, finalizing first,
    deleted the shared staged frames under the first run's queued tickets."""
    lane, jobs = _lane(tmp_path, psf)
    a = _start(lane, tmp_path, "run-a")
    for t in (0, 1):
        for c in range(2):
            _stage(lane, a, t, c)
    lane.pump()
    lane.end_session("run-a")
    assert len(_tickets(jobs)) == 2

    b = _start(lane, tmp_path, "run-b")
    assert a.superseded and a.work_dir != b.work_dir
    lane.end_session("run-b")  # received nothing
    for path, _ in _tickets(jobs):
        _complete(jobs, a, path)
    assert _pump_until(lane, lambda: not lane.sessions)

    # The superseded run's output is discarded, not copied over the re-run's.
    assert not list(b.dsr_dir.glob("Cell_004_C*_T*.tif"))
    assert read_live_status(b.dsr_dir)["session_id"] == "run-b"
    # Its frames were inherited by the re-run and cleaned up at its finalize.
    assert not a.frames_dir.exists()


def test_rerun_with_the_same_name_keeps_its_own_frames_and_completes(tmp_path, psf):
    lane, jobs = _lane(tmp_path, psf)
    a = _start(lane, tmp_path, "run-a")
    for c in range(2):
        _stage(lane, a, 0, c)
    lane.pump()
    [(a_ticket, _)] = _tickets(jobs)
    lane.end_session("run-a")

    b = _start(lane, tmp_path, "run-b", n_t=1)
    for c in range(2):
        _stage(lane, b, 0, c)  # same frame names, the re-run's data
    _complete(jobs, a, a_ticket)
    lane.pump()  # a's completed ticket is dropped; b dispatches its own
    assert b.frame(0, 0).exists(), "superseded run must not delete the re-run's frames"
    [(b_ticket, _)] = _tickets(jobs)
    _complete(jobs, b, b_ticket)
    lane.end_session("run-b")
    assert _pump_until(lane, lambda: not lane.sessions)

    status = read_live_status(b.dsr_dir)
    assert status["session_id"] == "run-b" and status["state"] == "complete"
    assert np.array_equal(
        tifffile.imread(b.dsr_dir / "Cell_004_C0_T000.tif"),
        _dsr_volume("Cell_004_C0_T000"),
    )


# --- per-channel PSF map (opym.psf_map) --------------------------------------


def _start_labelled(lane, tmp_path, labels, base="Cell_002"):
    stage_leaf = tmp_path / "stage" / base
    frames_dir = stage_leaf / "decon_stage"
    frames_dir.mkdir(parents=True, exist_ok=True)
    return lane.start_session(
        "sess",
        base_name=base,
        num_timepoints=2,
        n_channels=len(labels),
        frames_dir=frames_dir,
        stage_leaf=stage_leaf,
        dest_leaf=tmp_path / "gpfs" / "session_dir" / base,
        z_step_um=0.5,
        channel_labels=labels,
    )


@pytest.fixture
def psf_map_env(tmp_path, monkeypatch):
    d = tmp_path / "mapped"
    d.mkdir()
    files = {}
    for nm in (488, 561):
        files[nm] = d / f"psf_{nm}.tif"
        files[nm].write_bytes(f"psf {nm}".encode())
    path = tmp_path / "psf_map.json"
    path.write_text(
        json.dumps(
            {
                "version": 1,
                "key": "excitation_nm",
                "psfs": {str(nm): str(p) for nm, p in files.items()},
            }
        )
    )
    monkeypatch.setenv("OPYM_DECON_PSF_MAP", str(path))
    return files


def test_unset_map_ticket_broadcasts_the_lane_psf(tmp_path, psf, monkeypatch):
    monkeypatch.delenv("OPYM_DECON_PSF_MAP", raising=False)
    lane, jobs = _lane(tmp_path, psf)
    s = _session(lane, tmp_path)
    assert s.channel_psfs is None
    _stage(lane, s, 0, 0)
    _stage(lane, s, 0, 1)
    lane.pump()
    [(_, ticket)] = _tickets(jobs)
    p = ticket["parameters"]
    assert p["psf_paths"] == [str(psf.resolve())] * 2
    assert not {"psf_ref", "psf_map_sig", "psf_wavelengths_nm"} & set(p)


def test_map_ticket_carries_one_psf_per_channel_in_channel_order(
    tmp_path, psf, psf_map_env
):
    lane, jobs = _lane(tmp_path, psf)
    # not ascending wavelength: the ticket follows the session's channel order
    s = _start_labelled(lane, tmp_path, ["mScarlet_561nm", "mNG_488nm"])
    _stage(lane, s, 0, 0)
    _stage(lane, s, 0, 1)
    lane.pump()
    [(_, ticket)] = _tickets(jobs)
    p = ticket["parameters"]
    assert p["psf_paths"] == [
        str(psf_map_env[561].resolve()),
        str(psf_map_env[488].resolve()),
    ]
    assert p["channel_patterns"] == ["_C0_T", "_C1_T"]
    assert p["psf_wavelengths_nm"] == [561, 488]
    assert p["psf_ref"] == str(psf)
    from opym.psf_map import psf_map_signature

    assert p["psf_map_sig"] == psf_map_signature()


def test_unmapped_channel_stops_the_tiff_session_and_logs_the_label(
    tmp_path, psf, psf_map_env, caplog
):
    from opym.psf_map import PsfMapError

    lane, _ = _lane(tmp_path, psf)
    with caplog.at_level("ERROR"), pytest.raises(PsfMapError, match="C1"):
        _start_labelled(lane, tmp_path, ["mNG_488nm", "C1"])
    assert "C1" in caplog.text
    assert lane.sessions == {}
    assert not (tmp_path / "gpfs").exists()
