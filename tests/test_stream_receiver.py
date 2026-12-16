# Ruff style: Compliant
"""
Tests for the real-time frame-streaming receiver (opym.stream). Drives the
receiver's `StreamReceiver._run_once()` step function directly against a
real ZMQ DEALER client over loopback TCP -- no MATLAB/GPU/PetaKit5D needed:
the receiver writes straight into a raw OME-Zarr mirror store (and,
optionally, decon-stage TIFFs) and submits no processing ticket at all --
see the module docstring in `opym.stream.receiver`.
"""

from __future__ import annotations

import time

import numpy as np
import pytest
import tifffile
import zarr
import zmq

from opym.stream.protocol import (
    MSG_ACK,
    MSG_FRAME,
    MSG_PREPARE,
    MSG_RESUME,
    MSG_SESSION_END,
    MSG_SESSION_START,
    pack_message,
    unpack_message,
)
from opym.stream.receiver import StreamReceiver, _stage_namespace
from opym.utils import orient_zyx_for_decon_tiff

SHAPE_ZYX = (3, 5, 7)


def _session_header(
    raw_root,
    base_name="sample",
    num_timepoints=2,
    channels=(0, 1),
    channel_names=None,
):
    return {
        "base_name": base_name,
        "raw_root": str(raw_root),
        "dtype": "uint16",
        "shape_zyx": list(SHAPE_ZYX),
        "num_timepoints": num_timepoints,
        "channels": list(channels),
        "channel_names": channel_names or [f"C{c}" for c in channels],
        "z_step_um": 0.3,
    }


def _frame(t, c, frame_index):
    vol = np.full(SHAPE_ZYX, fill_value=t * 100 + c * 10, dtype=np.uint16)
    header = {
        "t": t,
        "c": c,
        "frame_index": frame_index,
        "timestamp": 0.0,
        "camera_id": 0,
        "shape_zyx": list(SHAPE_ZYX),
        "dtype": "uint16",
    }
    return header, vol


def _raw_store_path(raw_root, base_name, channel_name):
    return raw_root / f"{base_name}_{channel_name}.ome.zarr"


def _read_raw_timepoint(raw_root, base_name, channel_name, t):
    store = _raw_store_path(raw_root, base_name, channel_name)
    arr = zarr.open(str(store / "p0"), mode="r")
    return np.asarray(arr[t])


@pytest.fixture
def receiver():
    recv = StreamReceiver(
        bind_addr="tcp://127.0.0.1:0",
        ack_every_n_frames=1,
        ack_every_sec=9999,  # deterministic: only the inline per-frame ack fires
        idle_timeout_sec=9999,
    )
    yield recv
    recv.close()


@pytest.fixture
def client(receiver):
    endpoint = receiver._socket.getsockopt(zmq.LAST_ENDPOINT).decode()
    ctx = zmq.Context.instance()

    def _connect(session_id: str) -> zmq.Socket:
        sock = ctx.socket(zmq.DEALER)
        sock.setsockopt(zmq.IDENTITY, session_id.encode("utf-8"))
        sock.connect(endpoint)
        return sock

    yield _connect


def _drive(receiver, n=1):
    for _ in range(n):
        receiver._run_once()


def _recv_ack(sock):
    msg_type, session_id, header, _ = unpack_message(sock.recv_multipart())
    assert msg_type == MSG_ACK
    return session_id, header


def _start_session(sock, session_id, receiver, header):
    sock.send_multipart(pack_message(MSG_SESSION_START, session_id, header))
    _drive(receiver)
    return _recv_ack(sock)


# --- protocol.py round-trip -------------------------------------------


def test_pack_unpack_round_trip_frame_message():
    header, vol = _frame(t=1, c=0, frame_index=5)
    parts = pack_message(MSG_FRAME, "sess-1", header, vol.tobytes())
    msg_type, session_id, decoded_header, payload = unpack_message(parts)
    assert msg_type == MSG_FRAME
    assert session_id == "sess-1"
    assert decoded_header == header
    assert (
        np.frombuffer(payload, dtype=np.uint16).reshape(SHAPE_ZYX).tolist()
        == vol.tolist()
    )


def test_pack_unpack_round_trip_header_only_message():
    parts = pack_message(MSG_SESSION_END, "sess-1", {"reason": "complete"})
    msg_type, session_id, header, payload = unpack_message(parts)
    assert msg_type == MSG_SESSION_END
    assert session_id == "sess-1"
    assert header == {"reason": "complete"}
    assert payload is None


def test_pack_rejects_unknown_message_type():
    with pytest.raises(ValueError):
        pack_message(b"BOGUS", "sess-1", {})


# --- receiver behavior: raw mirror ----------------------------------------


def test_frame_written_to_raw_mirror_unrotated(tmp_path, receiver, client):
    """Raw mirror stores the volume exactly as received -- no
    `orient_zyx_for_dsr` rotation. That rotation is applied downstream by
    the batch backfill path's own deskew-mirror step, not here (see
    `opym.stream.receiver` module docstring)."""
    session_id = "sess-orient"
    raw_root = tmp_path / "raw"
    sock = client(session_id)

    _start_session(sock, session_id, receiver, _session_header(raw_root))

    header, vol = _frame(t=0, c=0, frame_index=0)
    sock.send_multipart(pack_message(MSG_FRAME, session_id, header, vol.tobytes()))
    _drive(receiver)
    _, ack_header = _recv_ack(sock)
    assert ack_header["through_frame_index"] == 0

    got = _read_raw_timepoint(raw_root, "sample", "C0", t=0)
    np.testing.assert_array_equal(got, vol)


def test_frames_use_declared_indices_not_arrival_order(tmp_path, receiver, client):
    session_id = "sess-ooo"
    raw_root = tmp_path / "raw"
    sock = client(session_id)
    _start_session(sock, session_id, receiver, _session_header(raw_root))

    # Send T=1 before T=0.
    for frame_index, (t, c) in enumerate([(1, 0), (0, 0)]):
        header, vol = _frame(t, c, frame_index)
        sock.send_multipart(pack_message(MSG_FRAME, session_id, header, vol.tobytes()))
        _drive(receiver)
        _recv_ack(sock)

    _, vol0 = _frame(0, 0, 0)
    _, vol1 = _frame(1, 0, 0)
    np.testing.assert_array_equal(
        _read_raw_timepoint(raw_root, "sample", "C0", 0), vol0
    )
    np.testing.assert_array_equal(
        _read_raw_timepoint(raw_root, "sample", "C0", 1), vol1
    )


def test_channels_may_have_different_frame_shapes(tmp_path, receiver, client):
    """Per-FRAME `shape_zyx` overrides the SESSION_START default (see
    protocol.py) -- exercises that this actually works end-to-end, for a
    multi-camera/spectral-crop client whose per-region ROIs aren't
    necessarily all the same size.
    """
    session_id = "sess-mixed-shapes"
    raw_root = tmp_path / "raw"
    sock = client(session_id)
    _start_session(
        sock, session_id, receiver, _session_header(raw_root, num_timepoints=1)
    )

    small_shape = (3, 4, 5)
    large_shape = (3, 9, 11)
    vol_small = np.full(small_shape, fill_value=1, dtype=np.uint16)
    vol_large = np.full(large_shape, fill_value=2, dtype=np.uint16)
    header_small = {
        "t": 0,
        "c": 0,
        "frame_index": 0,
        "timestamp": 0.0,
        "camera_id": 0,
        "shape_zyx": list(small_shape),
        "dtype": "uint16",
    }
    header_large = {
        "t": 0,
        "c": 1,
        "frame_index": 1,
        "timestamp": 0.0,
        "camera_id": 1,
        "shape_zyx": list(large_shape),
        "dtype": "uint16",
    }

    for header, vol in [(header_small, vol_small), (header_large, vol_large)]:
        sock.send_multipart(pack_message(MSG_FRAME, session_id, header, vol.tobytes()))
        _drive(receiver)
        _recv_ack(sock)

    got_small = _read_raw_timepoint(raw_root, "sample", "C0", 0)
    got_large = _read_raw_timepoint(raw_root, "sample", "C1", 0)
    np.testing.assert_array_equal(got_small, vol_small)
    np.testing.assert_array_equal(got_large, vol_large)
    assert got_small.shape != got_large.shape


def test_duplicate_frame_is_not_restaged(tmp_path, receiver, client):
    session_id = "sess-dup"
    raw_root = tmp_path / "raw"
    sock = client(session_id)
    _start_session(sock, session_id, receiver, _session_header(raw_root))

    header, vol = _frame(t=0, c=0, frame_index=0)
    for _ in range(2):  # exact resend, same frame_index
        sock.send_multipart(pack_message(MSG_FRAME, session_id, header, vol.tobytes()))
        _drive(receiver)
        _recv_ack(sock)

    assert receiver.sessions[session_id].received_pairs == {(0, 0)}


def test_session_end_cleans_up_session_state(tmp_path, receiver, client):
    session_id = "sess-end"
    raw_root = tmp_path / "raw"
    sock = client(session_id)
    header = _session_header(raw_root, num_timepoints=2, channels=(0, 1))
    _start_session(sock, session_id, receiver, header)

    sock.send_multipart(
        pack_message(MSG_SESSION_END, session_id, {"reason": "complete"})
    )
    _drive(receiver)

    assert session_id not in receiver.sessions


def test_session_end_sends_final_ack(tmp_path, receiver, client):
    """Regression test for a real bug found on the rig: a client's
    `wait_for_all_acked()` (its durability signal) timed out waiting for the
    last batch of frames' ACK, even though the receiver had already durably
    staged everything -- because `_finalize_session` deleted the session
    without ever sending a closing ACK. Reproduce with a batch smaller than
    `ack_every_n_frames` so no periodic inline ACK would have covered it."""
    session_id = "sess-final-ack"
    raw_root = tmp_path / "raw"
    sock = client(session_id)
    _start_session(
        sock, session_id, receiver, _session_header(raw_root, num_timepoints=1)
    )

    header, vol = _frame(t=0, c=0, frame_index=0)
    sock.send_multipart(pack_message(MSG_FRAME, session_id, header, vol.tobytes()))
    _drive(receiver)
    _, frame_ack = _recv_ack(sock)
    assert frame_ack["through_frame_index"] == 0

    sock.send_multipart(
        pack_message(MSG_SESSION_END, session_id, {"reason": "complete"})
    )
    _drive(receiver)

    # Before the fix, no message was ever sent here -- this recv would hang
    # (or, under a poller with a timeout, simply never arrive).
    _, final_ack = _recv_ack(sock)
    assert final_ack["through_frame_index"] == 0


def test_resume_after_reconnect_skips_already_processed_frames(
    tmp_path, receiver, client
):
    session_id = "sess-resume"
    raw_root = tmp_path / "raw"
    sock_a = client(session_id)
    _start_session(sock_a, session_id, receiver, _session_header(raw_root))

    header0, vol0 = _frame(t=0, c=0, frame_index=0)
    sock_a.send_multipart(pack_message(MSG_FRAME, session_id, header0, vol0.tobytes()))
    _drive(receiver)
    _, ack = _recv_ack(sock_a)
    assert ack["through_frame_index"] == 0

    sock_a.close()  # simulated drop

    sock_b = client(session_id)  # reconnect: same identity, new connection
    sock_b.send_multipart(pack_message(MSG_RESUME, session_id, {}))
    _drive(receiver)
    _, resume_ack = _recv_ack(sock_b)
    assert resume_ack["through_frame_index"] == 0

    # Resend frame_index=0 (already processed) -- must not double-process.
    sock_b.send_multipart(pack_message(MSG_FRAME, session_id, header0, vol0.tobytes()))
    _drive(receiver)
    _recv_ack(sock_b)
    assert receiver.sessions[session_id].received_pairs == {(0, 0)}

    # A genuinely new frame after resume proceeds normally.
    header1, vol1 = _frame(t=1, c=0, frame_index=1)
    sock_b.send_multipart(pack_message(MSG_FRAME, session_id, header1, vol1.tobytes()))
    _drive(receiver)
    _, ack2 = _recv_ack(sock_b)
    assert ack2["through_frame_index"] == 1
    np.testing.assert_array_equal(
        _read_raw_timepoint(raw_root, "sample", "C0", 1), vol1
    )


def test_resume_for_unknown_session_acks_minus_one(receiver, client):
    sock = client("sess-never-started")
    sock.send_multipart(pack_message(MSG_RESUME, "sess-never-started", {}))
    _drive(receiver)
    _, header = _recv_ack(sock)
    assert header["through_frame_index"] == -1


def test_malformed_session_start_is_rejected_without_crashing_receiver(
    tmp_path, receiver, client
):
    """A `channel_names` that doesn't match `channels` must not take down
    every other session this receiver process is holding."""
    bad_session_id = "sess-bad"
    good_session_id = "sess-good"
    raw_root = tmp_path / "raw"

    bad_sock = client(bad_session_id)
    bad_header = _session_header(raw_root, channels=(0, 1), channel_names=["only-one"])
    bad_sock.send_multipart(pack_message(MSG_SESSION_START, bad_session_id, bad_header))
    _drive(receiver)
    assert bad_session_id not in receiver.sessions

    good_sock = client(good_session_id)
    _start_session(
        good_sock,
        good_session_id,
        receiver,
        _session_header(raw_root, base_name="ok"),
    )
    assert good_session_id in receiver.sessions


def test_z_coordinate_array_records_z_step(tmp_path, receiver, client):
    session_id = "sess-zstep"
    raw_root = tmp_path / "raw"
    sock = client(session_id)
    _start_session(
        sock, session_id, receiver, _session_header(raw_root, num_timepoints=1)
    )

    header, vol = _frame(t=0, c=0, frame_index=0)
    sock.send_multipart(pack_message(MSG_FRAME, session_id, header, vol.tobytes()))
    _drive(receiver)
    _recv_ack(sock)

    store = _raw_store_path(raw_root, "sample", "C0")
    z = np.asarray(zarr.open(str(store / "z"), mode="r"))
    assert len(z) == SHAPE_ZYX[0]
    np.testing.assert_allclose(np.diff(z), 0.3)


# --- receiver behavior: decon staging --------------------------------------


def test_decon_stage_not_written_when_decon_disabled(
    tmp_path, receiver, client, monkeypatch
):
    monkeypatch.delenv("OPYM_DECON_PSF", raising=False)
    session_id = "sess-nodecon"
    raw_root = tmp_path / "raw"
    sock = client(session_id)
    _start_session(
        sock, session_id, receiver, _session_header(raw_root, num_timepoints=1)
    )

    header, vol = _frame(t=0, c=0, frame_index=0)
    sock.send_multipart(pack_message(MSG_FRAME, session_id, header, vol.tobytes()))
    _drive(receiver)
    _recv_ack(sock)

    assert not (raw_root / "sample" / "decon_stage").exists()


def test_decon_stage_written_with_correct_orientation_when_enabled(
    tmp_path, receiver, client, monkeypatch
):
    monkeypatch.setenv("OPYM_DECON_PSF", "/fake/psf.tif")
    session_id = "sess-decon"
    raw_root = tmp_path / "raw"
    sock = client(session_id)
    _start_session(
        sock,
        session_id,
        receiver,
        _session_header(raw_root, num_timepoints=2, channels=(0,)),
    )

    header, vol = _frame(t=0, c=0, frame_index=0)
    sock.send_multipart(pack_message(MSG_FRAME, session_id, header, vol.tobytes()))
    _drive(receiver)
    _recv_ack(sock)

    staged = raw_root / "sample" / "decon_stage" / "sample_C0_T000.tif"
    assert staged.is_file()
    np.testing.assert_array_equal(
        tifffile.imread(staged), orient_zyx_for_decon_tiff(vol)
    )


def test_single_timepoint_staged_tiff_is_valid_ome(
    tmp_path, receiver, client, monkeypatch
):
    """Rig 2026-09-23: a single-timepoint session stages `<store>.ome.tif`,
    which ChimeraX rejected because it carried tifffile's JSON description
    instead of OME-XML. Pixels (what PetaKit5D's readtiff sees) must not
    change."""
    monkeypatch.setenv("OPYM_DECON_PSF", "/fake/psf.tif")
    session_id = "sess-ome"
    raw_root = tmp_path / "raw"
    sock = client(session_id)
    _start_session(
        sock,
        session_id,
        receiver,
        _session_header(
            raw_root, num_timepoints=1, channels=(0,), channel_names=["GFP_488"]
        ),
    )
    header, vol = _frame(t=0, c=0, frame_index=0)
    sock.send_multipart(pack_message(MSG_FRAME, session_id, header, vol.tobytes()))
    _drive(receiver)
    _recv_ack(sock)

    staged = raw_root / "sample" / "decon_stage" / "sample_GFP_488.ome.tif"
    with tifffile.TiffFile(staged) as tf:
        assert tf.is_ome
        assert tf.pages[0].description.startswith("<?xml")
        assert len(tf.pages) == SHAPE_ZYX[0]
        np.testing.assert_array_equal(tf.asarray(), orient_zyx_for_decon_tiff(vol))


@pytest.mark.parametrize(
    ("requested", "recorded"),
    [
        ("ome-zarr", "ome-zarr"),
        ("tiff", "tiff"),
        ("both", "both"),
        ("bogus", None),
        (None, None),
    ],
)
def test_output_format_recorded_on_raw_store(
    tmp_path, receiver, client, requested, recorded
):
    from opym.stream.rawmirror import read_output_format

    session_id = f"sess-fmt-{requested}"
    raw_root = tmp_path / "raw"
    sock = client(session_id)
    header = _session_header(raw_root, num_timepoints=1, channels=(0,))
    if requested is not None:
        header["output_format"] = requested
    _start_session(sock, session_id, receiver, header)
    frame_header, vol = _frame(t=0, c=0, frame_index=0)
    sock.send_multipart(
        pack_message(MSG_FRAME, session_id, frame_header, vol.tobytes())
    )
    _drive(receiver)
    _recv_ack(sock)

    store = _raw_store_path(raw_root, "sample", "C0")
    assert read_output_format(store) == recorded
    # An unknown format must never cost the acquisition itself.
    np.testing.assert_array_equal(
        _read_raw_timepoint(raw_root, "sample", "C0", t=0), vol
    )


def _wait_until(predicate, timeout=5.0, interval=0.02):
    deadline = time.time() + timeout
    while time.time() < deadline:
        if predicate():
            return True
        time.sleep(interval)
    return predicate()


# --- receiver behavior: RAM-disk staging + background drain ---------------


def test_staging_off_by_default_writes_directly_to_raw_root(
    tmp_path, receiver, client, monkeypatch
):
    """No env var set -- must behave exactly like every test above, with no
    staging root and no drain involved at all."""
    monkeypatch.delenv("OPYM_STREAM_STAGE_ROOT", raising=False)
    session_id = "sess-nostage"
    raw_root = tmp_path / "raw"
    sock = client(session_id)
    _start_session(
        sock, session_id, receiver, _session_header(raw_root, num_timepoints=1)
    )
    assert receiver.sessions[session_id].write_root == raw_root


def test_staging_writes_to_stage_root_then_drains_to_raw_root(
    tmp_path, receiver, client, monkeypatch
):
    stage_root = tmp_path / "stage"
    raw_root = tmp_path / "raw"
    monkeypatch.setenv("OPYM_STREAM_STAGE_ROOT", str(stage_root))
    session_id = "sess-staged"
    sock = client(session_id)
    _start_session(
        sock, session_id, receiver, _session_header(raw_root, num_timepoints=1)
    )
    assert receiver.sessions[session_id].write_root == stage_root / _stage_namespace(
        raw_root
    )

    header, vol = _frame(t=0, c=0, frame_index=0)
    sock.send_multipart(pack_message(MSG_FRAME, session_id, header, vol.tobytes()))
    _drive(receiver)
    _recv_ack(sock)

    # Immediately visible under the STAGE root, not raw_root yet.
    np.testing.assert_array_equal(
        _read_raw_timepoint(
            stage_root / _stage_namespace(raw_root), "sample", "C0", t=0
        ),
        vol,
    )
    assert not (raw_root / "sample_C0.ome.zarr").exists()

    sock.send_multipart(
        pack_message(MSG_SESSION_END, session_id, {"reason": "complete"})
    )
    _drive(receiver)
    _recv_ack(sock)  # the final-ACK fix -- also exercised here

    # The drain runs on a background thread; wait for it to land.
    dest = raw_root / "sample_C0.ome.zarr"
    assert _wait_until(lambda: dest.exists())
    got = _read_raw_timepoint(raw_root, "sample", "C0", t=0)
    np.testing.assert_array_equal(got, vol)


def test_staging_rejects_session_when_insufficient_free_space(
    tmp_path, receiver, client, monkeypatch
):
    stage_root = tmp_path / "stage"
    stage_root.mkdir()
    raw_root = tmp_path / "raw"
    monkeypatch.setenv("OPYM_STREAM_STAGE_ROOT", str(stage_root))

    class _TinyDiskUsage:
        free = 1  # 1 byte free -- nowhere near enough for any real session

    import opym.stream.receiver as receiver_mod

    monkeypatch.setattr(
        receiver_mod.shutil, "disk_usage", lambda _path: _TinyDiskUsage()
    )

    session_id = "sess-nospace"
    sock = client(session_id)
    sock.send_multipart(
        pack_message(
            MSG_SESSION_START, session_id, _session_header(raw_root, num_timepoints=1)
        )
    )
    _drive(receiver)
    _sid, ack = _recv_ack(sock)

    assert session_id not in receiver.sessions
    assert ack["unknown_session"] is True
    assert "need" in ack["rejected"]


def test_decon_stage_cidx_matches_sorted_store_order_not_channel_index(
    tmp_path, receiver, client, monkeypatch
):
    """`bioimaging.backfill.pipeline.build_decon_staging_dir` assigns each
    channel's `_C{cidx}_T` suffix by the channel STORE PATHS' sort order,
    not by the wire protocol's `c` index -- the receiver's pre-staged
    filenames must match that exactly or the batch pass's skip-if-exists
    check silently misses every pre-staged file. `channel_names` is chosen
    so the store-path sort order is the REVERSE of `channels`' order
    (c=0 -> "Zchannel..." sorts last -> cidx 1; c=1 -> "Achannel..." sorts
    first -> cidx 0), and asserts on each staged file's CONTENT (not just
    filename existence, which can't distinguish "used cidx" from "used raw
    c" when there are only two channels) so a bug that used `c` directly
    instead of `channel_cidx` would be caught.
    """
    monkeypatch.setenv("OPYM_DECON_PSF", "/fake/psf.tif")
    session_id = "sess-cidx"
    raw_root = tmp_path / "raw"
    sock = client(session_id)
    header = _session_header(
        raw_root,
        # >1 to exercise the "_C{cidx}_T{t:03d}.tif" naming branch --
        # num_timepoints=1 takes build_decon_staging_dir's other,
        # cidx-independent single-timepoint naming branch instead.
        num_timepoints=2,
        channels=(0, 1),
        channel_names=["Zchannel_999", "Achannel_111"],
    )
    _start_session(sock, session_id, receiver, header)

    for c, frame_index in [(0, 0), (1, 1)]:
        h, vol = _frame(t=0, c=c, frame_index=frame_index)
        sock.send_multipart(pack_message(MSG_FRAME, session_id, h, vol.tobytes()))
        _drive(receiver)
        _recv_ack(sock)

    decon_dir = raw_root / "sample" / "decon_stage"
    _, vol_c0 = _frame(0, 0, 0)
    _, vol_c1 = _frame(0, 1, 0)
    # c=0's data must land in the cidx=1-named file, and c=1's in cidx=0's.
    np.testing.assert_array_equal(
        tifffile.imread(decon_dir / "sample_C1_T000.tif"),
        orient_zyx_for_decon_tiff(vol_c0),
    )
    np.testing.assert_array_equal(
        tifffile.imread(decon_dir / "sample_C0_T000.tif"),
        orient_zyx_for_decon_tiff(vol_c1),
    )


def test_session_end_appends_staging_profile(tmp_path, receiver, client, monkeypatch):
    """Per-session raw/TIFF write timings land in <jobs dir>/profiling so the
    ingest side of the keep-pace budget is measured, not guessed."""
    import json

    monkeypatch.setenv("OPYM_DECON_PSF", "/fake/psf.tif")
    monkeypatch.setenv("PETAKIT_JOBS_DIR", str(tmp_path / "jobs"))
    session_id = "sess-prof"
    sock = client(session_id)
    _start_session(
        sock,
        session_id,
        receiver,
        _session_header(tmp_path / "raw", num_timepoints=2, channels=(0,)),
    )
    for t in range(2):
        header, vol = _frame(t=t, c=0, frame_index=t)
        sock.send_multipart(pack_message(MSG_FRAME, session_id, header, vol.tobytes()))
        _drive(receiver)
        _recv_ack(sock)
    sock.send_multipart(
        pack_message(MSG_SESSION_END, session_id, {"reason": "complete"})
    )
    _drive(receiver)

    lines = (
        (tmp_path / "jobs" / "profiling" / "receiver.jsonl").read_text().splitlines()
    )
    record = json.loads(lines[-1])
    assert record["session_id"] == session_id
    assert record["frames"] == 2
    assert record["decon_staging"] is True
    assert record["raw_write_s"]["p95"] >= 0
    assert record["tiff_write_s"]["max"] >= record["tiff_write_s"]["p50"] >= 0


def test_live_lease_held_only_while_a_session_is_open(
    tmp_path, receiver, client, monkeypatch
):
    from opym import lanes

    monkeypatch.setenv("OPYM_LIVE_LANE", "1")
    session_id = "sess-lease"
    sock = client(session_id)
    _start_session(sock, session_id, receiver, _session_header(tmp_path / "raw"))
    assert lanes.live_lease_active()

    sock.send_multipart(
        pack_message(MSG_SESSION_END, session_id, {"reason": "complete"})
    )
    _drive(receiver)
    assert not lanes.lease_path().exists()


def test_no_live_lease_unless_the_live_lane_is_enabled(
    tmp_path, receiver, client, monkeypatch
):
    from opym import lanes

    monkeypatch.delenv("OPYM_LIVE_LANE", raising=False)
    sock = client("sess-nolease")
    _start_session(sock, "sess-nolease", receiver, _session_header(tmp_path / "raw"))
    assert not lanes.lease_path().exists()


def test_session_start_survives_a_live_lane_that_cannot_start(
    tmp_path, receiver, client, monkeypatch
):
    """A PSF on an unmounted filesystem used to raise out of SESSION_START and
    kill the receiver (and, on every restart, the client's resync did it
    again). The session must still be taken, just without a live view."""
    monkeypatch.setenv("OPYM_LIVE_LANE", "1")
    monkeypatch.setenv("OPYM_DECON_PSF", str(tmp_path / "gone" / "psf.tif"))
    sock = client("sess-nopsf")
    _start_session(sock, "sess-nopsf", receiver, _session_header(tmp_path / "raw"))
    session = receiver.sessions["sess-nopsf"]
    assert not session.live and not session.live_zarr
    assert receiver._live is None


def _prepare(client, receiver, plan, prepare_id="prepare-1"):
    sock = client(prepare_id)
    sock.send_multipart(pack_message(MSG_PREPARE, prepare_id, plan))
    _drive(receiver, 3)  # nothing answers a PREPARE; each pass polls for it
    return sock


@pytest.fixture
def psf_file(tmp_path):
    p = tmp_path / "psf.tif"
    p.write_bytes(b"psf")
    return p


def test_prepare_writes_a_warm_up_spec_and_the_warm_lease(
    receiver, client, monkeypatch, psf_file
):
    import json

    from opym import lanes
    from opym.stream import live_zarr

    monkeypatch.setenv("OPYM_LIVE_LANE", "1")
    monkeypatch.setenv("OPYM_LIVE_FORMAT", "zarr")
    monkeypatch.setenv("OPYM_DECON_PSF", str(psf_file))
    _prepare(client, receiver, {"shape_zyx": [161, 64, 128], "z_step_um": 0.5})
    assert lanes.warm_lease_active()
    assert not lanes.live_lease_active()  # no session was opened
    assert receiver.sessions == {}
    spec = json.loads((lanes.jobs_dir() / live_zarr.WARMUP_NAME).read_text())
    assert spec["session_id"] == "prepare:prepare-1"
    assert spec["parameters"]["raw_shape_zyx"] == [161, 64, 128]


@pytest.mark.parametrize(
    "env, plan",
    [
        ({"OPYM_LIVE_FORMAT": "tiff"}, {"shape_zyx": [161, 64, 128], "z_step_um": 0.5}),
        ({"OPYM_DECON_PSF": ""}, {"shape_zyx": [161, 64, 128], "z_step_um": 0.5}),
        (
            {"OPYM_DECON_PSF": "/fake/psf.tif"},
            {"shape_zyx": [161, 64, 128], "z_step_um": 0.5},
        ),
        ({}, {"shape_zyx": [161, 64], "z_step_um": 0.5}),
        ({}, {"shape_zyx": [161, 64, 128]}),
    ],
    ids=["tiff-lane", "no-psf", "missing-psf", "bad-shape", "no-z-step"],
)
def test_prepare_does_nothing_it_cannot_warm_for(
    tmp_path, receiver, client, monkeypatch, psf_file, env, plan
):
    """...and never breaks the receiver: it still takes a session after."""
    from opym import lanes

    monkeypatch.setenv("OPYM_LIVE_LANE", "1")
    monkeypatch.setenv("OPYM_LIVE_FORMAT", "zarr")
    monkeypatch.setenv("OPYM_DECON_PSF", str(psf_file))
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    _prepare(client, receiver, plan)
    assert not lanes.warm_lease_path().exists()
    monkeypatch.setenv("OPYM_DECON_PSF", "")
    sock = client("sess-after")
    _start_session(sock, "sess-after", receiver, _session_header(tmp_path / "raw"))
    assert "sess-after" in receiver.sessions


# --- receiver behavior: same-named sessions never share storage ------------


def _stream_all(sock, session_id, receiver, num_timepoints, channels=(0, 1)):
    """Sends every (t, c) frame of a session and ends it; returns the last ACK."""
    frame_index = 0
    for t in range(num_timepoints):
        for c in channels:
            header, vol = _frame(t=t, c=c, frame_index=frame_index)
            sock.send_multipart(
                pack_message(MSG_FRAME, session_id, header, vol.tobytes())
            )
            _drive(receiver)
            _recv_ack(sock)
            frame_index += 1
    sock.send_multipart(
        pack_message(MSG_SESSION_END, session_id, {"reason": "complete"})
    )
    _drive(receiver)
    return _recv_ack(sock)


def test_reused_name_moves_the_earlier_run_aside(tmp_path, receiver, client):
    """The microscope reused a name (the 2026-09-24 1-timepoint test, then
    the real Cell_001): the new run keeps the name, gets its own stores
    with every frame, and the earlier run is moved aside, not touched."""
    raw_root = tmp_path / "raw"
    test_sock = client("sess-test")
    _start_session(
        test_sock, "sess-test", receiver, _session_header(raw_root, num_timepoints=1)
    )
    _stream_all(test_sock, "sess-test", receiver, num_timepoints=1)

    real_sock = client("sess-real")
    _start_session(
        real_sock, "sess-real", receiver, _session_header(raw_root, num_timepoints=3)
    )
    assert receiver.sessions["sess-real"].base_name == "sample"
    _, ack = _stream_all(real_sock, "sess-real", receiver, num_timepoints=3)
    assert ack["through_frame_index"] == 5  # all 3T x 2C acked

    for t in range(3):
        got = _read_raw_timepoint(raw_root, "sample", "C1", t=t)
        np.testing.assert_array_equal(got, _frame(t=t, c=1, frame_index=0)[1])
    (aside,) = (raw_root / ".superseded").iterdir()
    assert aside.name.startswith("sample-")
    first = zarr.open(str(aside / "sample_C0.ome.zarr" / "p0"), mode="r")
    assert first.shape[0] == 1


def test_reused_name_of_an_open_session_is_still_suffixed(tmp_path, receiver, client):
    """An earlier session still open under the name is never moved."""
    raw_root = tmp_path / "raw"
    sock_a = client("sess-a")
    _start_session(
        sock_a, "sess-a", receiver, _session_header(raw_root, num_timepoints=2)
    )
    frame_header, vol = _frame(t=0, c=0, frame_index=0)
    sock_a.send_multipart(
        pack_message(MSG_FRAME, "sess-a", frame_header, vol.tobytes())
    )
    _drive(receiver)
    _recv_ack(sock_a)

    sock_b = client("sess-b")
    _start_session(
        sock_b, "sess-b", receiver, _session_header(raw_root, num_timepoints=1)
    )
    assert receiver.sessions["sess-b"].base_name == "sample_001"
    assert not (raw_root / ".superseded").exists()


def _registry_with(path, key, status):
    import sqlite3

    from opym.registry import StatusRegistry

    StatusRegistry(path).close()  # creates the schema
    with sqlite3.connect(path) as conn:
        conn.execute(
            "INSERT INTO datasets (dataset_key, root, leaf_dir, master_file, "
            "discovered_at) VALUES (?, '', '', '', '')",
            (key,),
        )
        conn.execute(
            "INSERT INTO stage_status (dataset_key, stage, status) "
            "VALUES (?, 'mip_encode', ?)",
            (key, status),
        )


@pytest.mark.parametrize(
    ("status", "expected_name"), [("done", "sample"), ("running", "sample_001")]
)
def test_moving_aside_forgets_the_run_in_the_backfill_registry(
    tmp_path, receiver, client, monkeypatch, status, expected_name
):
    """A reused name must not count as already processed -- and a run the
    backfill is processing right now is never moved."""
    import sqlite3

    raw_root = tmp_path / "raw"
    registry = tmp_path / "registry.sqlite3"
    monkeypatch.setenv("OPYM_BACKFILL_REGISTRY_PATH", str(registry))
    sock = client("sess-old")
    _start_session(
        sock, "sess-old", receiver, _session_header(raw_root, num_timepoints=1)
    )
    _stream_all(sock, "sess-old", receiver, num_timepoints=1)
    key = str(raw_root / "sample")
    _registry_with(registry, key, status)

    sock = client("sess-new")
    _start_session(
        sock, "sess-new", receiver, _session_header(raw_root, num_timepoints=1)
    )
    assert receiver.sessions["sess-new"].base_name == expected_name
    with sqlite3.connect(registry) as conn:
        rows = conn.execute(
            "SELECT count(*) FROM stage_status WHERE dataset_key=?", (key,)
        ).fetchone()[0]
    assert rows == (0 if status == "done" else 1)


def test_resent_session_start_keeps_its_resolved_name(tmp_path, receiver, client):
    raw_root = tmp_path / "raw"
    sock_a = client("sess-a")
    _start_session(
        sock_a, "sess-a", receiver, _session_header(raw_root, num_timepoints=1)
    )
    _stream_all(sock_a, "sess-a", receiver, num_timepoints=1)

    sock_b = client("sess-b")
    header = _session_header(raw_root, num_timepoints=2)
    _start_session(sock_b, "sess-b", receiver, header)
    frame_header, vol = _frame(t=0, c=0, frame_index=0)
    sock_b.send_multipart(
        pack_message(MSG_FRAME, "sess-b", frame_header, vol.tobytes())
    )
    _drive(receiver)
    _recv_ack(sock_b)

    # Resent while the session is still known ...
    _start_session(sock_b, "sess-b", receiver, header)
    assert receiver.sessions["sess-b"].base_name == "sample"
    # ... and after a receiver restart forgot it: its stores are tagged, so
    # it keeps them rather than moving its own run aside.
    del receiver.sessions["sess-b"]
    _start_session(sock_b, "sess-b", receiver, header)
    assert receiver.sessions["sess-b"].base_name == "sample"
    assert len(list((raw_root / ".superseded").iterdir())) == 1  # sess-a only


def test_staging_is_namespaced_per_destination(tmp_path, receiver, client, monkeypatch):
    """2026-09-28: a Cell_001 left in the flat staging root by another
    experiment (2026-09-24) renamed every later Cell_001. Each destination
    now stages in its own namespace, so the names don't meet."""
    stage_root = tmp_path / "stage"
    monkeypatch.setenv("OPYM_STREAM_STAGE_ROOT", str(stage_root))

    first_dest = tmp_path / "exp1"
    sock = client("sess-exp1")
    _start_session(
        sock, "sess-exp1", receiver, _session_header(first_dest, num_timepoints=1)
    )
    first_write_root = receiver.sessions["sess-exp1"].write_root
    assert first_write_root.parent == stage_root
    _stream_all(sock, "sess-exp1", receiver, num_timepoints=1)
    assert _wait_until(lambda: (first_dest / "sample_C0.ome.zarr").exists())
    # A leftover the drain doesn't know about, like the 2026-09-24 one.
    (first_write_root / "sample" / "decon_stage").mkdir(parents=True, exist_ok=True)
    (first_write_root / "sample" / "decon_stage" / "x.tif").write_bytes(b"x")

    sock = client("sess-exp2")
    _start_session(
        sock,
        "sess-exp2",
        receiver,
        _session_header(tmp_path / "exp2", num_timepoints=1),
    )
    assert receiver.sessions["sess-exp2"].base_name == "sample"
    assert receiver.sessions["sess-exp2"].write_root != first_write_root


def test_create_channel_store_refuses_another_sessions_shape(tmp_path):
    from opym.stream import rawmirror

    store = tmp_path / "sample_C0.ome.zarr"
    rawmirror.create_channel_store(
        store,
        num_timepoints=1,
        shape_zyx=SHAPE_ZYX,
        dtype="uint16",
        z_step_um=0.3,
        session_id="old",
    )
    assert rawmirror.read_session_id(store) == "old"
    with pytest.raises(ValueError, match="another acquisition's store"):
        rawmirror.create_channel_store(
            store,
            num_timepoints=100,
            shape_zyx=SHAPE_ZYX,
            dtype="uint16",
            z_step_um=0.3,
            session_id="new",
        )
