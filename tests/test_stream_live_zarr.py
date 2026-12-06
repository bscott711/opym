"""Tests for the one-format live lane (opym.stream.live_zarr). A fake GPU
server stands in for MATLAB: for each 'live_zarr' ticket it writes what
run_live_zarr.m would -- the view buffer, then every pyramid level and the
MIP into the processed store -- and moves the ticket to completed/."""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

import numpy as np
import pytest
import zarr

from opym import ome_zarr_writer as w
from opym.stream import live_zarr, trace
from opym.stream.live import read_live_status
from opym.stream.live_zarr import BUFFER_KEEP_T, ZarrLiveLane
from opym.utils import dsr_shape_zyx

RAW_ZYX = (6, 16, 12)  # small, but through the real DSR shape formula


@pytest.fixture
def psf(tmp_path):
    p = tmp_path / "psf.tif"
    p.write_bytes(b"psf")
    return p


@pytest.fixture(autouse=True)
def _view_root(tmp_path, monkeypatch):
    monkeypatch.setenv(live_zarr.VIEW_ROOT_ENV_VAR, str(tmp_path / "shm_view"))


def _lane(tmp_path, psf, **kw):
    jobs = tmp_path / "jobs"
    for d in ("queue_live", "completed", "failed"):
        (jobs / d).mkdir(parents=True, exist_ok=True)
    return ZarrLiveLane(psf, jobs=jobs, qc=False, **kw), jobs


def _raw(tmp_path, n_t, n_c):
    arrays = []
    for c in range(n_c):
        a = zarr.open(
            str(tmp_path / "stage" / f"Cell_030_C{c}.ome.zarr" / "p0"),
            mode="w",
            shape=(n_t, *RAW_ZYX),
            chunks=(1, 1, *RAW_ZYX[1:]),
            dtype="uint16",
            dimension_separator="/",
        )
        arrays.append(Path(a.store.path))
    return arrays


def _session(lane, tmp_path, n_t=4, n_c=2, sid="sess", leaf="Cell_030", **kw):
    """`leaf`: the destination folder. A new session must not reuse the folder
    of a finished one (PROC-F9: the complete archive is not wiped)."""
    return lane.start_session(
        sid,
        base_name=leaf,
        num_timepoints=n_t,
        n_channels=n_c,
        raw_arrays=_raw(tmp_path, n_t, n_c),
        raw_shape_zyx=RAW_ZYX,
        stage_leaf=tmp_path / "stage" / "Cell_030",
        dest_leaf=tmp_path / "gpfs" / "exp" / leaf,
        z_step_um=0.5,
        channel_labels=["GFP 488", "mScarlet 561"][:n_c],
        time_interval_s=10.0,
        **kw,
    )


def _tickets(jobs):
    return [
        (p, json.loads(p.read_text()))
        for p in sorted((jobs / "queue_live").glob("*.json"))
    ]


def _volume(t, c, shape):
    return np.full(shape, 100 * (t + 1) + c, dtype=np.uint16)


def _complete(jobs, path, ticket, shape):
    """What run_live_zarr.m leaves behind for one (t, c)."""
    p = ticket["parameters"]
    t, c = p["t"], p["c"]
    vol = _volume(t, c, shape)
    np.save(p["view_npy"], vol)
    for lvl in p["levels"]:
        arr = zarr.open(lvl, mode="r+")
        arr[t, c] = vol[tuple(slice(0, n) for n in arr.shape[2:])]
        vol = w.downsample2(vol)
    zarr.open(p["mip"], mode="r+")[t, c, 0] = _volume(t, c, shape).max(0)
    os.replace(path, jobs / "completed" / path.name)


def _pump_until(lane, pred, timeout=5.0):
    deadline = time.time() + timeout
    while time.time() < deadline:
        lane.pump()
        if pred():
            return True
        time.sleep(0.02)
    return pred()


def _stage_all(lane, s, n_t, n_c):
    for t in range(n_t):
        for c in range(n_c):
            lane.frame_staged(s.session_id, t, c)


def test_start_creates_both_stores_at_the_dsr_shape(tmp_path, psf):
    lane, jobs = _lane(tmp_path, psf)
    s = _session(lane, tmp_path)
    shape = dsr_shape_zyx(RAW_ZYX, 0.5)
    for store in (s.view_store, s.archive_store):
        assert w.image_group(store)["0"].shape == (4, 2, *shape)
        assert (store / "OME" / "METADATA.ome.xml").exists()
    assert s.view_store.is_relative_to(tmp_path / "shm_view")
    assert (
        s.archive_store == tmp_path / "gpfs/exp/Cell_030/viewer/Cell_030_dsr.ome.zarr"
    )
    latest = json.loads((jobs / "live_latest.json").read_text())
    assert latest["view_store"] == str(s.view_store)
    assert latest["store"] == str(s.archive_store)
    assert read_live_status(s.dsr_dir)["state"] == "running"


def test_nothing_is_dispatched_before_channel_0_timepoint_0(tmp_path, psf):
    lane, jobs = _lane(tmp_path, psf)
    s = _session(lane, tmp_path)
    lane.frame_staged("sess", 0, 1)
    lane.frame_staged("sess", 1, 0)
    lane.pump()
    assert _tickets(jobs) == []
    lane.frame_staged("sess", 0, 0)
    lane.pump()
    got = sorted(
        (tk["parameters"]["t"], tk["parameters"]["c"]) for _, tk in _tickets(jobs)
    )
    assert got == [(0, 0), (0, 1), (1, 0)]
    _, tk = _tickets(jobs)[0]
    p = tk["parameters"]
    assert tk["jobType"] == "live_zarr"
    assert p["raw_store"] == str(s.raw_arrays[p["c"]])
    assert p["mask_store"] == str(s.raw_arrays[0])
    assert p["levels"] == [str(x) for x in s.view_arrays.levels]
    assert p["view_npy"] == str(s.buffer(p["t"], p["c"]))


def test_session_start_writes_the_warm_up_spec(tmp_path, psf):
    """Every GPU server warms up on this before (0, 0) arrives: a (0, 0)
    ticket's parameters, flagged, with the shapes and the buffers dir."""
    lane, jobs = _lane(tmp_path, psf)
    s = _session(lane, tmp_path)
    spec = json.loads((jobs / live_zarr.WARMUP_NAME).read_text())
    assert spec["session_id"] == "sess"
    p = spec["parameters"]
    assert p["warmup"] is True
    assert p["raw_shape_zyx"] == list(RAW_ZYX)
    assert p["dsr_shape_zyx"] == list(dsr_shape_zyx(RAW_ZYX, 0.5))
    assert p["view_dir"] == str(s.buffers_dir)
    assert p["psf_cache_dir"] == str(s.psf_cache)
    assert (p["t"], p["c"], p["raw_store"]) == (0, 0, str(s.raw_arrays[0]))
    # ...and its decon settings are exactly the real tickets'.
    s.staged[0] = {0}
    s.ready.append((0, 0))
    lane.pump()
    ((_, tk),) = _tickets(jobs)
    real = tk["parameters"]
    for k in set(real) - {"view_npy"}:
        assert p[k] == real[k], k
    _session(lane, tmp_path, sid="next")
    assert (
        json.loads((jobs / live_zarr.WARMUP_NAME).read_text())["session_id"] == "next"
    )


def test_prepare_warms_for_the_plan_the_session_will_share(tmp_path, psf):
    """PREPARE (an acquisition being set up) writes a warm-up spec with no
    session: the same PSF cache and decon settings the session will use, no
    view buffer, plus the warm lease."""
    from opym import lanes

    lane, jobs = _lane(tmp_path, psf)
    lane.prepare("prep-1", RAW_ZYX, 0.5, {"num_timepoints": 3})
    spec = json.loads((jobs / live_zarr.WARMUP_NAME).read_text())
    assert spec["session_id"] == "prepare:prep-1"
    p = spec["parameters"]
    assert p["warmup"] is True
    assert "view_dir" not in p
    assert p["raw_shape_zyx"] == list(RAW_ZYX)
    assert p["dsr_shape_zyx"] == list(dsr_shape_zyx(RAW_ZYX, 0.5))
    assert lanes.warm_lease_active(jobs)
    lease = json.loads(lanes.warm_lease_path(jobs).read_text())
    assert (lease["prepare_id"], lease["num_timepoints"]) == ("prep-1", 3)

    s = _session(lane, tmp_path)
    real = json.loads((jobs / live_zarr.WARMUP_NAME).read_text())["parameters"]
    assert p["psf_cache_dir"] == real["psf_cache_dir"] == str(s.psf_cache)
    placeholders = {"raw_store", "mask_store", "levels", "mip", "decon_dir", "view_dir"}
    for k in set(real) - placeholders:
        assert p[k] == real[k], k


def test_a_repeated_prepare_only_renews_the_lease(tmp_path, psf):
    """The GUI sends PREPARE on every plan edit: the servers re-warm only for
    a new shape or z step, or once the spec is old enough that a server
    started since would skip it."""
    from opym import lanes

    clock = {"t": 1000.0}
    lane = ZarrLiveLane(psf, jobs=tmp_path / "jobs", qc=False, clock=lambda: clock["t"])
    spec_path = tmp_path / "jobs" / live_zarr.WARMUP_NAME

    def spec_id():
        return json.loads(spec_path.read_text())["session_id"]

    lane.prepare("a", RAW_ZYX, 0.5, {})
    lease = lanes.warm_lease_path(tmp_path / "jobs")
    os.utime(lease, (1, 1))
    lane.prepare("b", RAW_ZYX, 0.5, {})
    assert spec_id() == "prepare:a"  # same plan: spec untouched...
    assert lanes.warm_lease_active(tmp_path / "jobs")  # ...lease renewed
    lane.prepare("c", RAW_ZYX, 0.3, {})
    assert spec_id() == "prepare:c"  # new z step
    clock["t"] += live_zarr.PREPARE_RESPEC_S
    lane.prepare("d", RAW_ZYX, 0.3, {})
    assert spec_id() == "prepare:d"  # old enough to write again
    _session(lane, tmp_path)
    lane.prepare("e", RAW_ZYX, 0.3, {})
    assert spec_id() == "prepare:e"  # the file held the session's spec


def test_the_psf_cache_is_shared_only_by_what_matches(tmp_path, psf):
    kw = {"wiener_alpha": 0.2, "hann_win_bounds": [0.4, 1.0]}
    jobs = tmp_path / "jobs"
    one = live_zarr.psf_cache_dir(jobs, psf, 0.5, RAW_ZYX, kw)
    assert one.parent == jobs / live_zarr.PSF_CACHE_DIR
    assert live_zarr.psf_cache_dir(jobs, psf, 0.5, list(RAW_ZYX), dict(kw)) == one
    assert live_zarr.psf_cache_dir(jobs, psf, 0.3, RAW_ZYX, kw) != one
    assert live_zarr.psf_cache_dir(jobs, psf, 0.5, (7, 16, 12), kw) != one
    assert (
        live_zarr.psf_cache_dir(jobs, psf, 0.5, RAW_ZYX, {**kw, "wiener_alpha": 0.1})
        != one
    )
    psf.write_bytes(b"a different psf")
    assert live_zarr.psf_cache_dir(jobs, psf, 0.5, RAW_ZYX, kw) != one
    assert (
        live_zarr.psf_cache_dir(jobs, tmp_path / "gone.tif", 0.5, RAW_ZYX, kw) is None
    )


def test_two_sessions_of_one_shape_share_the_psf_cache(tmp_path, psf):
    lane, _ = _lane(tmp_path, psf)
    a = _session(lane, tmp_path, sid="a")
    b = _session(lane, tmp_path, sid="b")
    assert a.psf_cache == b.psf_cache is not None
    assert a.decon_dir != b.decon_dir


def test_one_ticket_per_channel_and_the_in_flight_cap(tmp_path, psf):
    lane, jobs = _lane(tmp_path, psf)
    _session(lane, tmp_path, n_t=4)
    _stage_all(lane, lane.sessions["sess"], 4, 2)
    lane.pump()
    assert len(_tickets(jobs)) == lane.max_outstanding == 4
    got = [(tk["parameters"]["t"], tk["parameters"]["c"]) for _, tk in _tickets(jobs)]
    assert sorted(got) == [(0, 0), (0, 1), (1, 0), (1, 1)]  # oldest first


def test_finished_volumes_are_viewable_then_archived_unchanged(tmp_path, psf):
    lane, jobs = _lane(tmp_path, psf)
    s = _session(lane, tmp_path, n_t=2)
    shape = dsr_shape_zyx(RAW_ZYX, 0.5)
    _stage_all(lane, s, 2, 2)
    lane.pump()
    for path, tk in _tickets(jobs):
        _complete(jobs, path, tk, shape)
    assert _pump_until(lane, lambda: s.done == {0, 1})

    assert w.complete_timepoints(w.read_progress(s.view_store)) == [0, 1]
    assert w.complete_timepoints(w.read_progress(s.archive_store)) == [0, 1]
    view = w.image_group(s.view_store)
    archive = w.image_group(s.archive_store)
    for lvl in ("0", "1", "2"):
        np.testing.assert_array_equal(archive[lvl][:], view[lvl][:])
    np.testing.assert_array_equal(
        w.image_group(s.archive_store, "1")["0"][:],
        w.image_group(s.view_store, "1")["0"][:],
    )
    np.testing.assert_array_equal(archive["0"][1, 1], _volume(1, 1, shape))
    assert not list(s.archive_store.rglob(".*.copying"))
    assert read_live_status(s.dsr_dir)["timepoints_done"] == [0, 1]
    events = [e["ev"] for e in trace.read(jobs=jobs)]
    assert events.count("view_ready") == 2 and events.count("view_buffer") == 4


def test_a_restarted_receiver_resumes_the_session_where_it_was(tmp_path, psf):
    """R3: the receiver died mid-session. A new lane on the same stores keeps
    what was processed, archives what was processed but not yet copied, and
    dispatches only the rest."""
    lane, jobs = _lane(tmp_path, psf)
    s = _session(lane, tmp_path, n_t=3)
    shape = dsr_shape_zyx(RAW_ZYX, 0.5)
    _stage_all(lane, s, 2, 2)
    lane.pump()
    for path, tk in _tickets(jobs):
        if (tk["parameters"]["t"], tk["parameters"]["c"]) != (1, 1):
            _complete(jobs, path, tk, shape)
    assert _pump_until(lane, lambda: s.archived >= {(0, 0), (0, 1), (1, 0)})
    # The crash: (1, 1)'s ticket is lost, and (1, 0) was viewed but its
    # archive copy hadn't been recorded yet.
    for path, _ in _tickets(jobs):
        path.unlink()
    w.write_progress(
        s.archive_store, n_t=3, n_c=2, done=[[0, 0], [0, 1]], state="running"
    )

    again = ZarrLiveLane(psf, jobs=jobs, qc=False)
    r = _session(again, tmp_path, n_t=3, resume=True)
    assert r.viewed == {(0, 0), (0, 1), (1, 0)}
    assert r.done == {0}
    np.testing.assert_array_equal(  # the view store was picked up, not wiped
        w.image_group(r.view_store)["0"][0, 1], _volume(0, 1, shape)
    )
    _stage_all(again, r, 3, 2)  # the receiver re-stages what is on disk
    again.pump()
    todo = sorted(
        (tk["parameters"]["t"], tk["parameters"]["c"]) for _, tk in _tickets(jobs)
    )
    assert todo == [(1, 1), (2, 0), (2, 1)]
    for path, tk in _tickets(jobs):
        _complete(jobs, path, tk, shape)
    assert _pump_until(again, lambda: r.done == {0, 1, 2})
    again.end_session("sess")
    assert _pump_until(again, lambda: "sess" not in again.sessions)
    assert w.complete_timepoints(w.read_progress(r.archive_store)) == [0, 1, 2]
    np.testing.assert_array_equal(
        w.image_group(r.archive_store)["0"][1, 0], _volume(1, 0, shape)
    )
    assert read_live_status(r.dsr_dir)["state"] == "complete"


def test_resume_starts_fresh_when_the_old_stores_are_another_grid(tmp_path, psf):
    lane, jobs = _lane(tmp_path, psf)
    old = _session(lane, tmp_path, n_t=2)
    for store in (old.view_store, old.archive_store):
        w.write_progress(store, n_t=2, n_c=2, done=[[0, 0]], state="running")
    again = ZarrLiveLane(psf, jobs=jobs, qc=False)
    r = _session(again, tmp_path, n_t=3, resume=True)
    assert r.viewed == set() and r.archived == set()
    assert w.image_group(r.view_store)["0"].shape[0] == 3  # re-created


def test_ram_disk_pressure_evicts_only_finished_view_stores(tmp_path, psf):
    """R5: a finished session's RAM-disk view store goes (its GPFS archive
    is complete); a running one, one a restarted receiver may resume, and
    the one naparym-live follows stay."""
    lane, jobs = _lane(tmp_path, psf)
    shape = dsr_shape_zyx(RAW_ZYX, 0.5)
    done = _session(lane, tmp_path, n_t=1, n_c=1, sid="done")
    lane.frame_staged("done", 0, 0)
    lane.pump()
    for path, tk in _tickets(jobs):
        _complete(jobs, path, tk, shape)
    lane.end_session("done")
    assert _pump_until(lane, lambda: "done" not in lane.sessions)
    assert done.view_dir.exists()
    assert live_zarr.evict_finished_views(jobs) == 0  # still the latest
    running = _session(lane, tmp_path, n_t=1, n_c=1, sid="running", leaf="Cell_031")
    assert done.view_dir.exists()  # the newest finished: kept until pressure
    # Left "running" by a receiver that died: it may be resumed.
    stale = live_zarr.view_root() / "stale" / "x_dsr.ome.zarr"
    stale.mkdir(parents=True)
    w.write_progress(stale, n_t=1, n_c=1, done=[], state="running")
    assert lane.evict_finished_views() > 0
    assert not done.view_dir.exists()
    assert stale.exists() and running.view_dir.exists()


def test_evict_views_spares_unfinished_sessions(tmp_path, psf):
    """LIVE-07: a new session's start must not delete the RAM store of an
    unfinished session (a crash's leftover) -- only finished ones go, and the
    newest other one stays regardless."""
    lane, _ = _lane(tmp_path, psf)
    root = live_zarr.view_root()

    def view(name, state, age):
        d = root / name
        store = d / "x_dsr.ome.zarr"
        store.mkdir(parents=True)
        if state is not None:
            w.write_progress(store, n_t=1, n_c=1, done=[], state=state)
        t = time.time() - age
        os.utime(d, (t, t))
        return d

    newest = view("newest", "complete", 10)
    crashed = view("crashed", "running", 200)
    no_state = view("no_state", None, 300)
    finished = view("finished", "complete", 400)
    failed = view("failed", "failed", 500)
    active = view("active", "running", 1)
    lane._evict_views(keep={"active"})
    assert newest.exists()  # the newest other one is kept
    assert crashed.exists() and no_state.exists()  # unfinished: never removed
    assert active.exists()
    assert not finished.exists() and not failed.exists()


def test_only_the_newest_timepoints_keep_uncompressed_buffers(tmp_path, psf):
    lane, jobs = _lane(tmp_path, psf)
    n_t = BUFFER_KEEP_T + 2
    s = _session(lane, tmp_path, n_t=n_t, n_c=1)
    lane.max_outstanding = 99
    shape = dsr_shape_zyx(RAW_ZYX, 0.5)
    _stage_all(lane, s, n_t, 1)
    lane.pump()
    for path, tk in _tickets(jobs):
        _complete(jobs, path, tk, shape)
    assert _pump_until(lane, lambda: len(s.done) == n_t)
    kept = sorted(int(p.name[1:5]) for p in s.buffers_dir.glob("*.npy"))
    assert kept == list(range(n_t - BUFFER_KEEP_T, n_t))


def test_a_failed_ticket_is_retried_once_then_left_to_the_backfill(tmp_path, psf):
    lane, jobs = _lane(tmp_path, psf)
    s = _session(lane, tmp_path, n_t=1, n_c=1)
    lane.frame_staged("sess", 0, 0)
    lane.pump()
    for attempt in (1, 2):
        [(path, _)] = _tickets(jobs)
        os.replace(path, jobs / "failed" / path.name)
        lane.pump()
    assert _tickets(jobs) == [] and s.failed == {0}
    lane.end_session("sess")
    assert _pump_until(lane, lambda: "sess" not in lane.sessions)
    assert read_live_status(s.dsr_dir)["state"] == "failed"


def test_a_session_that_ends_without_0_0_finalizes_as_failed(tmp_path, psf):
    """LIVE-01: (0, 0) never lands, so nothing can be dispatched. The session
    used to stay "running" for good, holding the live lease and the dataset
    off the backfill."""
    lane, jobs = _lane(tmp_path, psf)
    s = _session(lane, tmp_path, n_t=3, n_c=2)
    lane.frame_staged("sess", 1, 0)
    lane.frame_staged("sess", 1, 1)
    lane.pump()
    assert _tickets(jobs) == []
    lane.end_session("sess", {"reason": "no_first_volume"})
    assert _pump_until(lane, lambda: "sess" not in lane.sessions, timeout=1.0)
    status = read_live_status(s.dsr_dir)
    assert status["state"] == "failed"
    assert status["timepoints_failed"] == [1]
    assert status["end"] == {"reason": "no_first_volume"}
    assert w.read_progress(s.archive_store)["state"] == "failed"
    assert _tickets(jobs) == []


def test_a_session_still_waiting_for_0_0_is_not_given_up_before_it_ends(tmp_path, psf):
    lane, jobs = _lane(tmp_path, psf)
    _session(lane, tmp_path, n_t=3, n_c=1)
    lane.frame_staged("sess", 1, 0)
    for _ in range(3):
        lane.pump()
    assert "sess" in lane.sessions
    lane.frame_staged("sess", 0, 0)  # the run is only late
    lane.pump()
    assert len(_tickets(jobs)) == 2


def test_tickets_nothing_claims_after_the_end_are_given_up(tmp_path, psf):
    """LIVE-01, the deadline: a ticket no server ever claims (or finishes)
    must not hold the session open for ever once the run is over. Progress
    resets the clock; the queued ticket is withdrawn so a late server can't
    write into a store that has been finalized."""
    now = [1000.0]
    lane, jobs = _lane(tmp_path, psf, clock=lambda: now[0])
    s = _session(lane, tmp_path, n_t=2, n_c=1)
    shape = dsr_shape_zyx(RAW_ZYX, 0.5)
    lane.frame_staged("sess", 0, 0)
    lane.frame_staged("sess", 1, 0)
    lane.pump()
    assert len(_tickets(jobs)) == 2
    lane.end_session("sess")
    now[0] += live_zarr.POST_END_STALL_S - 1
    lane.pump()
    assert "sess" in lane.sessions  # not yet

    path, tk = _tickets(jobs)[0]  # one finishes: that is progress
    _complete(jobs, path, tk, shape)
    assert _pump_until(lane, lambda: s.done == {tk["parameters"]["t"]})
    now[0] += live_zarr.POST_END_STALL_S - 1
    lane.pump()
    assert "sess" in lane.sessions  # the clock restarted

    now[0] += 2
    lane.pump()
    assert "sess" not in lane.sessions
    assert read_live_status(s.dsr_dir)["state"] == "failed"
    assert _tickets(jobs) == []
    assert 1 - tk["parameters"]["t"] in read_live_status(s.dsr_dir)["timepoints_failed"]


def test_a_superseding_session_stops_the_old_sessions_archive_copies(tmp_path, psf):
    """LIVE-06: a re-run with the same name re-creates the GPFS store while
    the old session's archive copy is still running; the copy used to land
    in the new store, leaving the old run's chunks behind."""
    import threading

    lane, jobs = _lane(tmp_path, psf)
    old = _session(lane, tmp_path, n_t=1, n_c=1)
    shape = dsr_shape_zyx(RAW_ZYX, 0.5)
    gate = threading.Event()
    real_archive = lane._archive

    def slow_archive(session, t, c):
        gate.wait(10)
        real_archive(session, t, c)

    lane._archive = slow_archive
    lane.frame_staged("sess", 0, 0)
    lane.pump()
    [(path, tk)] = _tickets(jobs)
    _complete(jobs, path, tk, shape)
    assert _pump_until(lane, lambda: old.archiving)
    assert (old.view_arrays.levels[0] / "0" / "0").is_dir()  # something to copy

    def let_it_go():  # once the new session has taken over
        while not old.superseded:
            time.sleep(0.01)
        time.sleep(0.3)
        gate.set()

    threading.Thread(target=let_it_go, daemon=True).start()
    new = _session(lane, tmp_path, n_t=1, n_c=1, sid="sess2")
    lane.close()  # every copy has run (or stopped) by now
    level0 = new.archive_store / new.view_arrays.levels[0].relative_to(new.view_store)
    assert (level0 / ".zarray").exists()
    assert not (level0 / "0").exists()  # nothing of t=0 from the old run
    assert not list(new.archive_store.rglob("*.copying"))
    lane.pump()
    assert "sess" not in lane.sessions
    assert w.read_progress(new.archive_store)["done"] == []


def test_a_resumed_session_follows_tickets_already_queued_or_claimed(tmp_path, psf):
    """LIVE-09: after a receiver restart the old tickets are still in the
    queue (or claimed by a server); resume used to queue the same (t, c)
    again, two servers on one view buffer."""
    lane, jobs = _lane(tmp_path, psf)
    _session(lane, tmp_path, n_t=1, n_c=2)
    lane.frame_staged("sess", 0, 0)
    lane.frame_staged("sess", 0, 1)
    lane.pump()
    first = {tk["parameters"]["c"]: p for p, tk in _tickets(jobs)}
    assert set(first) == {0, 1}
    claimed = first[0].with_name(f".active_{first[0].name}")
    os.replace(first[0], claimed)  # a server has taken (0, 0)

    # The receiver restarts: a new lane, the same session resumed.
    lane2, _ = _lane(tmp_path, psf)
    s2 = _session(lane2, tmp_path, n_t=1, n_c=2, resume=True)
    lane2.frame_staged("sess", 0, 0)
    lane2.frame_staged("sess", 0, 1)
    lane2.pump()
    assert sorted(p.name for p in jobs.joinpath("queue_live").glob("*.json")) == sorted(
        [claimed.name, first[1].name]
    )
    assert set(s2.tickets) == {first[0].name, first[1].name}

    shape = dsr_shape_zyx(RAW_ZYX, 0.5)  # and they finish under the new lane
    os.replace(claimed, first[0])
    for p in first.values():
        _complete(jobs, p, json.loads(p.read_text()), shape)
    assert _pump_until(lane2, lambda: s2.viewed == {(0, 0), (0, 1)})


def test_finalize_keeps_the_view_until_a_later_session(tmp_path, psf):
    lane, jobs = _lane(tmp_path, psf)
    s = _session(lane, tmp_path, n_t=1, n_c=1)
    shape = dsr_shape_zyx(RAW_ZYX, 0.5)
    lane.frame_staged("sess", 0, 0)
    lane.pump()
    [(path, tk)] = _tickets(jobs)
    _complete(jobs, path, tk, shape)
    lane.end_session("sess")
    assert _pump_until(lane, lambda: "sess" not in lane.sessions)
    assert read_live_status(s.dsr_dir)["state"] == "complete"
    assert w.read_progress(s.archive_store)["state"] == "complete"
    assert not s.work_dir.exists() and s.view_dir.exists()

    # Two later sessions: the newest finished one's view is kept, older go.
    s2 = _session(lane, tmp_path, n_t=1, n_c=1, sid="sess2", leaf="Cell_031")
    assert s.view_dir.exists()
    lane.sessions.pop("sess2")
    _session(lane, tmp_path, n_t=1, n_c=1, sid="sess3", leaf="Cell_032")
    assert s2.view_dir.exists() and not s.view_dir.exists()


def test_new_session_does_not_wipe_a_complete_archive(tmp_path, psf):
    """PROC-F9: a later session whose folder matches a finished archive is
    refused (the receiver logs it and carries on without a live view); the
    finished store is untouched."""
    lane, jobs = _lane(tmp_path, psf)
    shape = dsr_shape_zyx(RAW_ZYX, 0.5)
    s = _session(lane, tmp_path, n_t=1, n_c=1)
    lane.frame_staged("sess", 0, 0)
    lane.pump()
    for path, tk in _tickets(jobs):
        _complete(jobs, path, tk, shape)
    lane.end_session("sess")
    assert _pump_until(lane, lambda: "sess" not in lane.sessions)
    assert w.read_progress(s.archive_store)["state"] == "complete"
    with pytest.raises(w.ProcessedStoreComplete):
        _session(lane, tmp_path, n_t=1, n_c=1, sid="again")
    assert w.read_progress(s.archive_store)["state"] == "complete"


def test_receiver_uses_the_zarr_lane_and_stages_no_tiff(tmp_path, psf, monkeypatch):
    import zmq

    from opym.stream.protocol import MSG_FRAME, MSG_SESSION_START, pack_message
    from opym.stream.receiver import StreamReceiver

    monkeypatch.setenv("OPYM_LIVE_LANE", "1")
    monkeypatch.setenv("OPYM_LIVE_FORMAT", "zarr")
    monkeypatch.setenv("OPYM_DECON_PSF", str(psf))
    recv = StreamReceiver(bind_addr="tcp://127.0.0.1:0", ack_every_n_frames=1)
    try:
        sock = zmq.Context.instance().socket(zmq.DEALER)
        sock.setsockopt(zmq.IDENTITY, b"sess-rz")
        sock.setsockopt(zmq.LINGER, 0)
        sock.connect(recv._socket.getsockopt(zmq.LAST_ENDPOINT).decode())
        header = {
            "base_name": "Cell_031",
            "raw_root": str(tmp_path / "raw"),
            "dtype": "uint16",
            "shape_zyx": list(RAW_ZYX),
            "num_timepoints": 2,
            "channels": [0, 1],
            "channel_names": ["GFP_488", "mScarlet_561"],
            "z_step_um": 0.5,
            "t_interval_s": 10.0,
        }
        sock.send_multipart(pack_message(MSG_SESSION_START, "sess-rz", header))
        vol = np.ones(RAW_ZYX, np.uint16)
        for fi, c in enumerate((0, 1)):
            frame = {
                "t": 0,
                "c": c,
                "frame_index": fi,
                "timestamp": 0.0,
                "camera_id": 0,
                "shape_zyx": list(RAW_ZYX),
                "dtype": "uint16",
            }
            sock.send_multipart(
                pack_message(MSG_FRAME, "sess-rz", frame, vol.tobytes())
            )
        for _ in range(20):
            recv._run_once()
        assert isinstance(recv._live, ZarrLiveLane)
        s = recv._live.sessions["sess-rz"]
        assert s.staged == {0: {0, 1}}
        assert [p.name for p in s.raw_arrays] == ["p0", "p0"]
        assert s.raw_arrays[0].parent.name == "Cell_031_GFP_488.ome.zarr"
        assert not list((tmp_path / "raw").rglob("*.tif"))  # no decon TIFFs
        tickets = list(recv._live.jobs.joinpath("queue_live").glob("*.json"))
        assert len(tickets) == 2
        sock.close()
    finally:
        recv.close()


# --- per-channel PSF map (opym.psf_map) --------------------------------------

MAP_FIELDS = {"psf_ref", "psf_map_sig", "psf_wavelengths_nm"}


@pytest.fixture
def psf_map_env(tmp_path, monkeypatch):
    """A 488/561 map on two byte-distinct PSF files; the env var is set."""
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


def test_unset_map_tickets_are_what_they_were(tmp_path, psf, monkeypatch):
    monkeypatch.delenv("OPYM_DECON_PSF_MAP", raising=False)
    lane, jobs = _lane(tmp_path, psf)
    s = _session(lane, tmp_path)
    assert s.channel_psfs is None
    _stage_all(lane, s, 1, 2)
    lane.pump()
    tickets = [t["parameters"] for _, t in _tickets(jobs)]
    assert [(p["t"], p["c"]) for p in tickets] == [(0, 0), (0, 1)]
    for p in tickets:
        assert p["psf_path"] == str(psf)
        assert p["psf_cache_dir"] == str(s.psf_cache)
        assert not MAP_FIELDS & set(p)


def test_each_channel_ticket_gets_its_own_psf_and_cache(tmp_path, psf, psf_map_env):
    lane, jobs = _lane(tmp_path, psf)
    s = _session(lane, tmp_path)  # labels "GFP 488", "mScarlet 561"
    assert s.channel_psfs == [psf_map_env[488].resolve(), psf_map_env[561].resolve()]
    _stage_all(lane, s, 1, 2)
    lane.pump()
    by_c = {t["parameters"]["c"]: t["parameters"] for _, t in _tickets(jobs)}
    assert by_c[0]["psf_path"] == str(psf_map_env[488].resolve())
    assert by_c[1]["psf_path"] == str(psf_map_env[561].resolve())
    assert by_c[0]["psf_cache_dir"] != by_c[1]["psf_cache_dir"]
    assert by_c[0]["psf_cache_dir"] == str(
        live_zarr.psf_cache_dir(
            jobs,
            psf_map_env[488].resolve(),
            0.5,
            RAW_ZYX,
            live_zarr.deskew_decon_kwargs(psf),
        )
    )
    assert [by_c[c]["psf_wavelengths_nm"] for c in (0, 1)] == [[488], [561]]
    assert by_c[0]["psf_ref"] == by_c[1]["psf_ref"] == str(psf)
    assert by_c[0]["psf_map_sig"] == by_c[1]["psf_map_sig"]
    assert by_c[0]["dz_psf"] == by_c[1]["dz_psf"]
    # the decon fingerprint of the ticket is the current one
    from opym.decon_config import decon_params_fingerprint, ticket_decon_fingerprint

    assert ticket_decon_fingerprint(by_c[1]) == decon_params_fingerprint()


def test_the_warm_up_spec_uses_channel_0s_psf(tmp_path, psf, psf_map_env):
    lane, jobs = _lane(tmp_path, psf)
    _session(lane, tmp_path)
    spec = json.loads((jobs / live_zarr.WARMUP_NAME).read_text())["parameters"]
    assert spec["psf_path"] == str(psf_map_env[488].resolve())


def test_an_unmapped_channel_stops_the_session_from_starting(
    tmp_path, psf, psf_map_env, caplog
):
    lane, jobs = _lane(tmp_path, psf)
    with caplog.at_level("ERROR"), pytest.raises(Exception, match="CF647_638nm"):
        lane.start_session(
            "sess",
            base_name="Cell_030",
            num_timepoints=2,
            n_channels=2,
            raw_arrays=_raw(tmp_path, 2, 2),
            raw_shape_zyx=RAW_ZYX,
            stage_leaf=tmp_path / "stage" / "Cell_030",
            dest_leaf=tmp_path / "gpfs" / "exp" / "Cell_030",
            z_step_um=0.5,
            channel_labels=["mNG_488nm", "CF647_638nm"],
        )
    assert "CF647_638nm" in caplog.text
    assert any(r.levelname == "ERROR" for r in caplog.records)
    assert lane.sessions == {}
    assert not (tmp_path / "gpfs").exists(), "nothing was created for the session"
    assert not (jobs / live_zarr.WARMUP_NAME).exists()
