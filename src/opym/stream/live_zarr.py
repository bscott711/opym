# Ruff style: Compliant
"""One-format live lane: every streamed (t, c) volume goes raw OME-Zarr ->
GPU (decon -> deskew/rotate, in memory) -> processed OME-Zarr, with no
intermediate files and nothing written to GPFS before the viewer has it.

Selected by `OPYM_LIVE_FORMAT=zarr` (read when the receiver creates its
lane); the TIFF lane (opym.stream.live.LiveLane) stays the default until
this one is proven in production. Per session:

- Dispatch. Each (t, c) gets its own 'live_zarr' ticket (run_live_zarr.m)
  the moment its last plane is in the raw store, so both GPUs share one
  timepoint's channels. Nothing is dispatched before (0, 0) is staged: the
  edge-erosion mask is built from channel 0's first timepoint.
- View. The ticket reads the (t, c) straight from the raw store on the RAM
  disk and, before any encoding, drops the full-resolution result into
  `buffers/T<t>_C<c>.npy` (uncompressed, memory-mapped by naparym-live).
  It then writes every pyramid level and the Z-MIP into the processed store
  on the RAM disk (`<view root>/<session>/<base>_dsr.ome.zarr`, bioformats2raw
  layout 3 with OME-XML, see opym.ome_zarr_writer), and the lane records the
  (t, c) in that store's progress file.
- Archive. Each finished (t, c)'s chunk files are then copied, unchanged, to
  the same store on GPFS (`<leaf>/viewer/<base>_dsr.ome.zarr`, where the
  backfill's viewer export puts it): no re-encoding. A timepoint is done
  when every channel is archived; `.live_status.json` (the backfill's
  hand-off, as for the TIFF lane) and the GPFS store's progress follow.
- RAM disk. Only the newest `BUFFER_KEEP_T` timepoints keep their
  uncompressed buffers; older ones are read from the store. A session's
  view directory stays until a later session starts (so the last
  acquisition remains viewable), then goes.

The whole live path, camera to screen, with its timings and design
choices: docs/live-view-pipeline.md.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import shutil
from concurrent.futures import wait
from dataclasses import dataclass, field
from pathlib import Path

from opym import lanes, timeline
from opym.decon_config import XY_PIXEL_SIZE_UM, deskew_decon_kwargs
from opym.ome_zarr_writer import (
    ProcessedArrays,
    create_processed_store,
    processed_arrays,
    read_progress,
    write_progress,
)
from opym.petakit import live_zarr_parameters, submit_live_zarr_job
from opym.psf_map import psf_ticket_fields
from opym.stream import trace
from opym.stream.live import (
    LiveLane,
    live_dsr_dir,
    live_qc_dir,
    live_viewer_store,
    resolve_channel_psfs_or_log,
)
from opym.stream.live_status import (  # noqa: F401
    LIVE_LATEST_NAME,
    buffer_name,
    parse_buffer_name,
)
from opym.utils import dsr_shape_zyx

logger = logging.getLogger(__name__)

LIVE_FORMAT_ENV_VAR = "OPYM_LIVE_FORMAT"
VIEW_ROOT_ENV_VAR = "OPYM_LIVE_VIEW_ROOT"
DEFAULT_VIEW_ROOT = Path("/dev/shm/opym_live_view")
# Newest timepoints whose uncompressed view buffers stay on the RAM disk
# (about 1 GB per channel each at 161 planes).
BUFFER_KEEP_T = 3
# The processed view store on the RAM disk is about as large as the raw store
# it comes from (100 T x 2 C: 45 GB view against 46 GB raw, with the newest
# uncompressed buffers on top): what a SESSION_START must find room for besides
# the raw bytes (LIVE-05).
VIEW_STORE_RAW_RATIO = 0.9
SHEET_ANGLE_DEG = 60.0
# Written at every session start (see `ZarrLiveLane.start_session`): each GPU
# server, when idle, runs one warm-up on it -- the session's PSF cache, a
# decon + DSR of its shape to compile the code paths and plan the FFTs, and
# its next view buffer readied -- so the first timepoint costs what the
# others do.
WARMUP_NAME = "live_warmup.json"
# The view buffers' bit depth (OPYM_LIVE_VIEW_BITS, 8 or 16): 8-bit buffers
# are what naparym-live shows (the square-root encoding it decodes, see
# opym.live_view.DisplayEncoding), half the bytes for the server to write
# and the viewer to map and upload. The stores stay 16-bit either way.
VIEW_BITS_ENV_VAR = "OPYM_LIVE_VIEW_BITS"


def view_bits() -> int:
    try:
        bits = int(os.environ.get(VIEW_BITS_ENV_VAR, "8"))
    except ValueError:
        bits = 8
    return bits if bits in (8, 16) else 8


# A repeated PREPARE for the same plan only renews the warm lease, unless its
# spec is this old: servers skip specs over 10 min old, so one started since
# (idle timeout, crash) would otherwise never warm for it.
PREPARE_RESPEC_S = 300.0
PSF_CACHE_DIR = "psf_cache"
# Once a session has ended, tickets that make no progress at all for this long
# (no server claiming them, a dead GPU) are given up on, so the session can
# finalize as failed and release the live lease and the dataset to the
# backfill (LIVE-01). Any ticket finishing or failing counts as progress.
POST_END_STALL_S = 1800.0
# How long a superseding session waits for the old session's running archive
# copies to notice and stop (each checks between files).
ARCHIVE_STOP_WAIT_S = 60.0


def _view_dir_finished(d: Path) -> bool:
    """True when `d` holds at least one store and every store is "complete"
    or "failed" (the lane closed them, so their GPFS archive is complete). A
    store still "running" may belong to a session a restarted receiver will
    resume."""
    stores = [p for p in d.iterdir() if p.name.endswith(".ome.zarr")]
    states = [(read_progress(st) or {}).get("state") for st in stores]
    return bool(states) and all(st in ("complete", "failed") for st in states)


def evict_finished_views(jobs: Path, running: set[str] = frozenset()) -> int:
    """For RAM-disk pressure: remove the view directory of every session not
    in `running` whose stores are finished (the lane closed them, so their
    GPFS archive is complete), even the newest one the lane otherwise keeps.
    Never the one live_latest.json names: naparym-live may be showing it.
    A store still "running" may belong to a session a restarted receiver
    will resume, so it stays. Returns the bytes freed."""
    root = view_root()
    if not root.is_dir():
        return 0
    try:
        latest_id = json.loads((jobs / LIVE_LATEST_NAME).read_text()).get("session_id")
    except (OSError, ValueError, AttributeError):
        latest_id = None
    freed = 0
    for d in root.iterdir():
        if not d.is_dir() or d.name in running or d.name == latest_id:
            continue
        if not _view_dir_finished(d):
            continue
        size = sum(f.stat().st_size for f in d.rglob("*") if f.is_file())
        shutil.rmtree(d, ignore_errors=True)
        logger.info(
            "RAM disk short: removed finished view store %s (%.1f GB)",
            d.name,
            size / 1e9,
        )
        freed += size
    return freed


def _resumable_pairs(store: Path, n_t: int, n_c: int, shape_zyx) -> set | None:
    """The (t, c) pairs an existing processed store of exactly this grid
    already holds, per its progress file; None when there is no such store
    to pick up (absent, never progressed, or another grid)."""
    progress = read_progress(store)
    if not progress or (progress.get("n_t"), progress.get("n_c")) != (n_t, n_c):
        return None
    try:
        level0 = processed_arrays(store).levels[0] / ".zarray"
        shape = json.loads(level0.read_text())["shape"]
    except (OSError, ValueError, KeyError, TypeError):
        return None
    if list(shape) != [n_t, n_c, *shape_zyx]:
        return None
    return {(int(t), int(c)) for t, c in progress.get("done", [])}


def psf_cache_dir(
    jobs: Path, psf: Path, z_step_um: float, raw_shape_zyx, decon_kwargs: dict
) -> Path | None:
    """Where one PSF's generated PSF and OMW back projector live for every
    acquisition that shares them: keyed on the PSF file itself, every decon
    setting and the raw shape (RLdecon crops a PSF bigger than the data
    before building the back projector, and the file names record neither).
    None if the PSF can't be read."""
    try:
        st = Path(psf).stat()
    except OSError:
        return None
    key = json.dumps(
        {
            "psf": str(Path(psf).resolve()),
            "size": st.st_size,
            "mtime_ns": st.st_mtime_ns,
            "z_step_um": float(z_step_um),
            "raw_shape_zyx": [int(n) for n in raw_shape_zyx],
            "decon": decon_kwargs,
        },
        sort_keys=True,
    )
    return Path(jobs) / PSF_CACHE_DIR / hashlib.sha1(key.encode()).hexdigest()[:16]


def live_format() -> str:
    """ "zarr" for this lane, else "tiff" (the default for now)."""
    return (
        "zarr" if os.environ.get(LIVE_FORMAT_ENV_VAR, "").strip() == "zarr" else "tiff"
    )


def view_root() -> Path:
    return Path(os.environ.get(VIEW_ROOT_ENV_VAR, "").strip() or DEFAULT_VIEW_ROOT)


@dataclass
class _ZTicket:
    name: str
    t: int
    c: int
    attempt: int


@dataclass
class ZarrLiveSession:
    session_id: str
    base_name: str
    num_timepoints: int
    n_channels: int
    z_step_um: float
    channel_labels: list[str]
    raw_arrays: list[Path]  # each channel's raw (T, Z, Y, X) array, by cidx
    work_dir: Path  # <stage leaf>/live/<session>: decon cache (PSF, OMW, mask)
    view_dir: Path  # <view root>/<session> on the RAM disk
    view_store: Path  # processed store the GPU writes; naparym-live reads
    archive_store: Path  # the same store on GPFS
    dsr_dir: Path  # where .live_status.json goes (the backfill's hand-off)
    qc_dir: Path
    view_arrays: ProcessedArrays = None  # type: ignore[assignment]
    psf_cache: Path | None = None
    channel_psfs: list[Path] | None = None
    """One PSF per channel from the PSF map (opym.psf_map), in channel order;
    None without a map: every channel then uses the lane's `psf`."""
    channel_psf_caches: list[Path | None] | None = None
    """`psf_cache_dir` of each channel's PSF (with a map)."""
    staged: dict[int, set[int]] = field(default_factory=dict)  # t -> cidx staged
    ready: list[tuple[int, int]] = field(default_factory=list)
    tickets: dict[str, _ZTicket] = field(default_factory=dict)
    buffered: set[tuple[int, int]] = field(default_factory=set)
    viewed: set[tuple[int, int]] = field(default_factory=set)  # store written
    archiving: dict[tuple[int, int], object] = field(default_factory=dict)
    archived: set[tuple[int, int]] = field(default_factory=set)
    done: set[int] = field(default_factory=set)  # every channel archived
    failed: set[int] = field(default_factory=set)
    ended: bool = False
    end: dict | None = None
    """How the receiver says the session ended (opym.stream.outcome)."""
    superseded: bool = False
    started_at: float = 0.0
    ended_at: float = 0.0
    last_progress_at: float = 0.0
    """When a ticket last finished or failed (see `POST_END_STALL_S`)."""
    first_done_at: float | None = None
    last_status_write: float = 0.0

    @property
    def decon_dir(self) -> Path:
        return self.work_dir / "Decon"

    @property
    def buffers_dir(self) -> Path:
        return self.view_dir / "buffers"

    def buffer(self, t: int, c: int) -> Path:
        return self.buffers_dir / buffer_name(t, c)

    def dispatchable(self) -> bool:
        """The edge-erosion mask comes from (0, 0), so nothing runs without it."""
        return 0 in self.staged.get(0, ())

    def settled(self) -> bool:
        """Every fully staged timepoint is archived or failed, nothing in flight."""
        if self.superseded:
            return not self.tickets and not self.archiving
        full = {t for t, cs in self.staged.items() if len(cs) == self.n_channels}
        return (
            self.ended
            and not self.ready
            and not self.tickets
            and not self.archiving
            and full <= (self.done | self.failed)
        )


class ZarrLiveLane(LiveLane):
    """The one-format lane; the receiver hooks match LiveLane's, except
    start_session, which takes the raw arrays instead of a frames dir."""

    # (psf, raw shape, z step) of the last PREPARE spec written, and when.
    _prepared: tuple | None = None

    def start_session(
        self,
        session_id: str,
        *,
        base_name: str,
        num_timepoints: int,
        n_channels: int,
        raw_arrays: list[Path],
        raw_shape_zyx: tuple[int, int, int],
        stage_leaf: Path,
        dest_leaf: Path,
        z_step_um: float,
        channel_labels: list[str] | None = None,
        time_interval_s: float | None = None,
        resume: bool = False,
    ) -> ZarrLiveSession:
        """Open a session's stores and warm up for it. `resume`: the receiver
        restarted mid-session. Its view and archive stores are picked up
        where they are (see `_resumable_pairs`) instead of re-created, and
        what they already hold is not processed again."""
        labels = list(channel_labels or [f"C{c}" for c in range(n_channels)])
        channel_psfs = resolve_channel_psfs_or_log(labels, session_id, logger)
        dest_leaf = Path(dest_leaf)
        try:
            dest_leaf.mkdir(parents=True, exist_ok=True)  # see live.py's docstring
        except OSError:
            pass
        archive_store = live_viewer_store(dest_leaf)
        view_dir = view_root() / session_id
        session = ZarrLiveSession(
            session_id=session_id,
            base_name=base_name,
            num_timepoints=num_timepoints,
            n_channels=n_channels,
            z_step_um=z_step_um,
            channel_labels=labels,
            raw_arrays=[Path(p) for p in raw_arrays],
            work_dir=Path(stage_leaf) / "live" / session_id,
            view_dir=view_dir,
            view_store=view_dir / archive_store.name,
            archive_store=archive_store,
            dsr_dir=live_dsr_dir(dest_leaf, self.psf),
            qc_dir=live_qc_dir(dest_leaf),
            started_at=self._clock(),
        )
        for other in self.sessions.values():
            if other.dsr_dir == session.dsr_dir and not other.superseded:
                self._supersede(other, by=session_id)
        # Their archive copies write into the GPFS store this session is about
        # to re-create: stop them first, or stale chunks land in the new one.
        self._stop_archives(
            [o for o in self.sessions.values() if o.superseded and o.archiving]
        )
        self._evict_views(keep={session_id, *self.sessions})

        shape = dsr_shape_zyx(
            tuple(raw_shape_zyx), z_step_um, XY_PIXEL_SIZE_UM, SHEET_ANGLE_DEG
        )
        store_kw = {
            "n_t": num_timepoints,
            "n_c": n_channels,
            "shape_zyx": shape,
            "channel_labels": session.channel_labels,
            "time_interval_s": time_interval_s or None,
        }
        session.buffers_dir.mkdir(parents=True, exist_ok=True)
        grid = (num_timepoints, n_channels, shape)
        viewed = _resumable_pairs(session.view_store, *grid) if resume else None
        if viewed is None:
            session.view_arrays = create_processed_store(session.view_store, **store_kw)
        else:
            session.view_arrays = processed_arrays(session.view_store)
            session.viewed = viewed
            session.buffered = set(viewed)
        archived = _resumable_pairs(session.archive_store, *grid) if resume else None
        if archived is None:
            create_processed_store(session.archive_store, **store_kw)
        else:
            session.archived = archived
            session.done = {
                t for t, _ in archived if self._all_channels(session, archived, t)
            }
        session.dsr_dir.mkdir(parents=True, exist_ok=True)
        session.psf_cache = psf_cache_dir(
            self.jobs, self.psf, z_step_um, raw_shape_zyx, deskew_decon_kwargs(self.psf)
        )
        if channel_psfs is not None:
            # One cache per PSF file: each channel builds and reuses its own.
            session.channel_psfs = channel_psfs
            session.channel_psf_caches = [
                psf_cache_dir(
                    self.jobs, p, z_step_um, raw_shape_zyx, deskew_decon_kwargs(p)
                )
                for p in channel_psfs
            ]
            session.psf_cache = session.channel_psf_caches[0]
        self.sessions[session_id] = session
        self._write_status(session, "running")
        self._write_latest(session)
        self._write_warmup(session, raw_shape_zyx, shape)
        for tc in sorted(session.viewed - session.archived):
            session.archiving[tc] = self._pool.submit(self._archive, session, *tc)
        logger.info(
            "Live lane (zarr): session %s (%s) %s -> %s, archived to %s%s",
            session_id,
            base_name,
            "resumed" if resume else "started",
            session.view_store,
            session.archive_store,
            f" ({len(session.viewed)} volume(s) already processed)" if resume else "",
        )
        return session

    def frame_staged(self, session_id: str, t: int, cidx: int, raw=None) -> None:
        """(t, cidx) is complete in the raw store. `raw` is that volume, for QC."""
        session = self.sessions.get(session_id)
        if session is None:
            return
        cs = session.staged.setdefault(t, set())
        if cidx in cs:
            return
        cs.add(cidx)
        if (t, cidx) in session.viewed:
            return  # processed before a receiver restart (resume)
        session.ready.append((t, cidx))
        if self.qc and raw is not None and not session.superseded:
            self._submit_qc(session, t, cidx, raw)

    def end_session(self, session_id: str, end: dict | None = None) -> None:
        session = self.sessions.get(session_id)
        if session is not None and not session.ended:
            session.ended_at = self._clock()
        super().end_session(session_id, end)

    # --- pump steps ---------------------------------------------------------

    def pump(self) -> None:
        super().pump()
        for session in list(self.sessions.values()):
            if self._give_up_unfinishable(session) and session.settled():
                self._finalize(session)

    def _give_up_unfinishable(self, session: ZarrLiveSession) -> bool:
        """After `ended`, fail what can never finish so the session settles
        (LIVE-01): volumes waiting on a (0, 0) that did not arrive can never
        be dispatched, and tickets that nothing has claimed or finished for
        `POST_END_STALL_S` are not coming back. Without this the session
        stayed "running" for good, holding the live lease and the dataset off
        the backfill until the receiver restarted. Returns True if it gave
        something up."""
        if not session.ended or session.superseded:
            return False
        gave_up = False
        if session.ready and not session.dispatchable():
            ts = sorted({t for t, _ in session.ready})
            logger.error(
                "Live lane (zarr): session %s ended without T=0 C=0, so nothing "
                "can be dispatched; T=%s left to the batch backfill",
                session.session_id,
                ts,
            )
            session.failed.update(ts)
            session.ready.clear()
            gave_up = True
        waited = self._clock() - max(session.ended_at, session.last_progress_at)
        if session.tickets and waited >= POST_END_STALL_S:
            ts = sorted({tk.t for tk in session.tickets.values()})
            logger.error(
                "Live lane (zarr): session %s ended %.0f s ago and %d ticket(s) "
                "have made no progress; giving up, T=%s left to the batch backfill",
                session.session_id,
                waited,
                len(session.tickets),
                ts,
            )
            queue_dir = lanes.live_queue_dir(self.jobs)
            for name in session.tickets:  # a server must not claim them later
                (queue_dir / name).unlink(missing_ok=True)
            session.failed.update(ts)
            session.tickets.clear()
            gave_up = True
        return gave_up

    def _dispatch(self, session: ZarrLiveSession) -> None:
        if session.superseded or not session.ready:
            return
        if not session.dispatchable():
            return  # the erosion mask comes from (0, 0)
        free = self.max_outstanding - self._in_flight()
        session.ready.sort()
        while session.ready and free > 0:
            t, c = session.ready.pop(0)
            if any((tk.t, tk.c) == (t, c) for tk in session.tickets.values()):
                continue  # already out (a volume staged twice)
            self._submit(session, t, c, attempt=1)
            free -= 1

    def _ticket_kwargs(self, session: ZarrLiveSession, c: int = 0) -> dict:
        """The ticket parameters shared by every volume of the session, for
        channel `c`: its own PSF and PSF cache under a PSF map (plus the map
        fields), the lane's single PSF otherwise."""
        kwargs = {
            "mask_store": session.raw_arrays[0],
            "levels": session.view_arrays.levels,
            "mip": session.view_arrays.mip,
            "psf_path": self.psf,
            "decon_dir": session.decon_dir,
            "z_step_um": session.z_step_um,
            "psf_cache_dir": session.psf_cache,
            "view_bits": view_bits(),
            **deskew_decon_kwargs(self.psf),
        }
        if session.channel_psfs is not None:
            kwargs["psf_path"] = session.channel_psfs[c]
            kwargs["psf_cache_dir"] = session.channel_psf_caches[c]
            kwargs.update(psf_ticket_fields([session.channel_labels[c]], self.psf))
        return kwargs

    def prepare(
        self, prepare_id: str, raw_shape_zyx, z_step_um: float, info: dict
    ) -> None:
        """An acquisition of this shape is being set up (the client sent
        PREPARE): write the warm-up spec for it, with no session yet, and the
        warm lease (opym.lanes), so a server comes up, builds the PSF cache
        the session will share (keyed on PSF, settings and shape), compiles
        and plans its FFTs before the run starts. The session's own warm-up
        at SESSION_START then only readies its view buffer."""
        raw_shape_zyx = tuple(int(n) for n in raw_shape_zyx)
        lease = {"prepare_id": prepare_id, "raw_shape_zyx": list(raw_shape_zyx), **info}
        try:
            lanes.write_warm_lease(lease, self.jobs)
        except OSError as exc:
            logger.warning("Live lane (zarr): no warm lease written: %s", exc)
        key = (str(self.psf), raw_shape_zyx, float(z_step_um))
        last = self._prepared
        if (
            last is not None
            and last[0] == key
            and self._clock() - last[1] < PREPARE_RESPEC_S
        ):
            return
        work = self.jobs / "prepare"
        placeholder = work / "unused"  # never read by a warm-up
        kwargs = deskew_decon_kwargs(self.psf)
        params = live_zarr_parameters(
            placeholder,
            0,
            0,
            mask_store=placeholder,
            levels=[placeholder],
            mip=placeholder,
            psf_path=self.psf,
            decon_dir=work,
            z_step_um=z_step_um,
            psf_cache_dir=psf_cache_dir(
                self.jobs, self.psf, z_step_um, raw_shape_zyx, kwargs
            ),
            view_bits=view_bits(),
            **kwargs,
        )
        dsr = dsr_shape_zyx(raw_shape_zyx, z_step_um, XY_PIXEL_SIZE_UM, SHEET_ANGLE_DEG)
        params.update(
            warmup=True,
            raw_shape_zyx=list(raw_shape_zyx),
            dsr_shape_zyx=[int(n) for n in dsr],
        )
        try:
            work.mkdir(parents=True, exist_ok=True)
        except OSError:
            pass
        self._write_spec(f"prepare:{prepare_id}", params)
        self._prepared = (key, self._clock())
        logger.info(
            "Live lane (zarr): PREPARE %s: warming for %s at dz %.3g",
            prepare_id,
            raw_shape_zyx,
            z_step_um,
        )

    def _write_warmup(
        self, session: ZarrLiveSession, raw_shape_zyx, dsr_shape_zyx
    ) -> None:
        """The warm-up spec for this session (see WARMUP_NAME): a (0, 0)
        ticket's parameters plus the shapes and the view buffer directory.
        Best effort -- without it the first timepoint is just slower."""
        params = live_zarr_parameters(
            session.raw_arrays[0], 0, 0, **self._ticket_kwargs(session)
        )
        params.update(
            warmup=True,
            raw_shape_zyx=[int(n) for n in raw_shape_zyx],
            dsr_shape_zyx=[int(n) for n in dsr_shape_zyx],
            view_dir=str(session.buffers_dir),
        )
        self._write_spec(session.session_id, params)
        self._prepared = None  # the file now holds this session's spec

    def _write_spec(self, spec_id: str, params: dict) -> None:
        path = self.jobs / WARMUP_NAME
        tmp = path.with_name(f".{WARMUP_NAME}.tmp")
        try:
            tmp.write_text(json.dumps({"session_id": spec_id, "parameters": params}))
            os.replace(tmp, path)
        except OSError as exc:
            logger.warning("Live lane (zarr): no warm-up spec written: %s", exc)

    def _queued_ticket(self, session: ZarrLiveSession, t: int, c: int) -> str | None:
        """The name of a ticket for this very (t, c) that is already queued or
        claimed: one a previous receiver process left behind (LIVE-09). A
        second one would put two servers on the same view buffer and chunks."""
        queue_dir = lanes.live_queue_dir(self.jobs)
        want = (str(session.raw_arrays[c]), str(session.buffer(t, c)))
        try:
            paths = list(queue_dir.glob("*.json"))  # includes `.active_*` claims
        except OSError:
            return None
        for path in sorted(paths):
            try:
                tk = json.loads(path.read_text())
                p = tk["parameters"]
                if tk["jobType"] != "live_zarr" or (p["t"], p["c"]) != (t, c):
                    continue
                if (p["raw_store"], p["view_npy"]) == want:
                    return path.name.removeprefix(".active_")
            except (OSError, ValueError, KeyError, TypeError):
                continue  # not (yet) a readable ticket
        return None

    def _submit(self, session: ZarrLiveSession, t: int, c: int, attempt: int) -> None:
        queued = self._queued_ticket(session, t, c)
        if queued is not None:
            logger.info(
                "Live lane (zarr): T=%d C=%d of %s already has ticket %s; "
                "following it instead of queueing another",
                t,
                c,
                session.base_name,
                queued,
            )
            session.tickets[queued] = _ZTicket(queued, t, c, attempt)
            return
        ticket = submit_live_zarr_job(
            session.raw_arrays[c],
            t,
            c,
            ticket_name=f"{session.base_name}_T{t:04d}_C{c}",
            queue_dir=lanes.live_queue_dir(self.jobs),
            view_npy=session.buffer(t, c),
            **self._ticket_kwargs(session, c),
        )
        session.tickets[ticket.name] = _ZTicket(ticket.name, t, c, attempt)
        trace.record(
            "ticket",
            jobs=self._jobs,
            session_id=session.session_id,
            ticket=ticket.name,
            timepoints=[t],
            c=c,
            attempt=attempt,
        )

    def _reap(self, session: ZarrLiveSession) -> None:
        for name, ticket in list(session.tickets.items()):
            tc = (ticket.t, ticket.c)
            if tc not in session.buffered and session.buffer(*tc).exists():
                session.buffered.add(tc)
                trace.record(
                    "view_buffer",
                    jobs=self._jobs,
                    session_id=session.session_id,
                    t=ticket.t,
                    c=ticket.c,
                )
            if (self.jobs / "completed" / name).exists():
                del session.tickets[name]
                session.last_progress_at = self._clock()
                trace.record(
                    "ticket_done",
                    jobs=self._jobs,
                    session_id=session.session_id,
                    ticket=name,
                    timepoints=[ticket.t],
                    c=ticket.c,
                )
                if session.superseded:
                    continue
                session.buffered.add(tc)
                session.viewed.add(tc)
                self._write_progress(session, session.view_store, session.viewed)
                if self._all_channels(session, session.viewed, ticket.t):
                    trace.record(
                        "view_ready",
                        jobs=self._jobs,
                        session_id=session.session_id,
                        t=ticket.t,
                    )
                session.archiving[tc] = self._pool.submit(self._archive, session, *tc)
            elif (self.jobs / "failed" / name).exists():
                del session.tickets[name]
                session.last_progress_at = self._clock()
                if session.superseded:
                    continue
                if ticket.attempt < 2:
                    logger.warning(
                        "Live zarr ticket %s failed; retrying T=%d C=%d",
                        name,
                        ticket.t,
                        ticket.c,
                    )
                    self._submit(session, ticket.t, ticket.c, ticket.attempt + 1)
                else:
                    logger.error(
                        "Live zarr ticket %s failed twice; T=%d left to the "
                        "batch backfill",
                        name,
                        ticket.t,
                    )
                    session.failed.add(ticket.t)
        self._trim_buffers(session)

    @staticmethod
    def _stop_archives(sessions: list[ZarrLiveSession]) -> None:
        """Cancel the archive copies not started and wait for those running
        (`_archive` stops at its next file once its session is superseded), so
        nothing of these sessions writes to GPFS afterwards (LIVE-06)."""
        futures = [f for s in sessions for f in s.archiving.values()]
        for fut in futures:
            fut.cancel()
        wait([f for f in futures if not f.cancelled()], timeout=ARCHIVE_STOP_WAIT_S)
        for s in sessions:
            for tc, fut in list(s.archiving.items()):
                if fut.cancelled():
                    del s.archiving[tc]

    def _archive(self, session: ZarrLiveSession, t: int, c: int) -> None:
        """Copy (t, c)'s chunk files, unchanged, from the RAM-disk store to
        the GPFS one. Each file lands under a temp name and is renamed into
        place, and its size is checked; the pixels are reproducible from
        the raw store (itself drained byte-for-byte) should that ever
        matter. Runs on the copy pool."""
        arrays = [*session.view_arrays.levels, session.view_arrays.mip]
        for arr in arrays:
            src_dir = arr / str(t) / str(c)
            if not src_dir.is_dir():
                continue  # every chunk was all-zero (never written)
            dst_dir = session.archive_store / arr.relative_to(session.view_store)
            dst_dir = dst_dir / str(t) / str(c)
            for src in src_dir.rglob("*"):
                if session.superseded:
                    return  # a newer session owns the store now (LIVE-06)
                if not src.is_file():
                    continue
                dst = dst_dir / src.relative_to(src_dir)
                dst.parent.mkdir(parents=True, exist_ok=True)
                tmp = dst.with_name(f".{dst.name}.copying")
                shutil.copyfile(src, tmp)
                if tmp.stat().st_size != src.stat().st_size:
                    raise OSError(f"short copy of {src} -> {tmp}")
                os.replace(tmp, dst)

    def _finish_copies(self, session: ZarrLiveSession) -> None:
        changed = False
        for tc, fut in list(session.archiving.items()):
            if not fut.done():
                continue
            del session.archiving[tc]
            try:
                fut.result()
            except Exception:
                logger.exception(
                    "Live lane (zarr): archiving T=%d C=%d of %s to GPFS failed",
                    *tc,
                    session.base_name,
                )
                session.failed.add(tc[0])
                continue
            if session.superseded:
                continue  # its store is the newer session's now
            session.archived.add(tc)
            changed = True
            if self._all_channels(session, session.archived, tc[0]):
                session.done.add(tc[0])
                trace.record(
                    "archived",
                    jobs=self._jobs,
                    session_id=session.session_id,
                    t=tc[0],
                )
                if session.first_done_at is None:
                    session.first_done_at = self._clock()
        if changed:
            self._write_progress(session, session.archive_store, session.archived)
            self._write_status(session, "running")

    def _finalize(self, session: ZarrLiveSession) -> None:
        shutil.rmtree(session.work_dir, ignore_errors=True)
        if session.superseded:
            shutil.rmtree(session.view_dir, ignore_errors=True)
            del self.sessions[session.session_id]
            logger.info(
                "Live lane (zarr): superseded session %s closed", session.session_id
            )
            return
        full = sorted(
            t for t, cs in session.staged.items() if len(cs) == session.n_channels
        )
        state = "complete" if full and not session.failed else "failed"
        self._write_status(session, state)
        self._write_progress(session, session.view_store, session.viewed, state)
        self._write_progress(session, session.archive_store, session.archived, state)
        for d in (session.work_dir.parent, session.work_dir.parent.parent):
            try:
                d.rmdir()  # only if now empty
            except OSError:
                pass
        del self.sessions[session.session_id]
        logger.info(
            "Live lane (zarr): session %s %s, %d/%d timepoint(s) processed live",
            session.session_id,
            state,
            len(session.done),
            len(full),
        )

    # --- helpers ------------------------------------------------------------

    @staticmethod
    def _all_channels(session: ZarrLiveSession, pairs: set, t: int) -> bool:
        return all((t, c) in pairs for c in range(session.n_channels))

    def _write_progress(
        self,
        session: ZarrLiveSession,
        store: Path,
        pairs: set[tuple[int, int]],
        state: str = "running",
    ) -> None:
        try:
            write_progress(
                store,
                n_t=session.num_timepoints,
                n_c=session.n_channels,
                done=[list(tc) for tc in sorted(pairs)],
                state=state,
                end=session.end if state != "running" else None,
            )
        except OSError:
            logger.exception("Live lane (zarr): could not update %s progress", store)
        try:  # the raw stores' real per-volume times, into the store's time axis
            timeline.sync_processed(store, [Path(p).parent for p in session.raw_arrays])
        except Exception:  # noqa: BLE001 - times are metadata: never stop processing
            logger.exception(
                "Live lane (zarr): could not record acquisition times in %s", store
            )

    def _trim_buffers(self, session: ZarrLiveSession) -> None:
        """Keep uncompressed buffers only for the newest BUFFER_KEEP_T
        timepoints, and only once their store copy exists (older timepoints
        are read from the store). Unlinking a buffer naparym-live still has
        mapped is safe: the mapping outlives the name."""
        viewed_t = sorted({t for t, _ in session.viewed})
        keep = set(viewed_t[-BUFFER_KEEP_T:])
        for t, c in list(session.viewed):
            if t not in keep:
                session.buffer(t, c).unlink(missing_ok=True)

    def _evict_views(self, keep: set[str]) -> None:
        """Remove the view directories of sessions this lane isn't running,
        except the newest one (still worth looking at) and any whose stores
        are not finished: after a crash, an unfinished session's RAM store may
        be the only copy until a restarted receiver resumes it."""
        root = view_root()
        if not root.is_dir():
            return
        others = [d for d in root.iterdir() if d.is_dir() and d.name not in keep]
        others.sort(key=lambda d: d.stat().st_mtime, reverse=True)
        for d in others[1:]:
            if not _view_dir_finished(d):
                logger.info("Keeping unfinished view store %s", d.name)
                continue
            shutil.rmtree(d, ignore_errors=True)

    def evict_finished_views(self) -> int:
        """`evict_finished_views` for everything this lane isn't running."""
        return evict_finished_views(self.jobs, running=set(self.sessions))

    def _write_latest(self, session: ZarrLiveSession) -> None:
        """Point naparym-live at the newest session: the RAM-disk store and
        its buffers first, the GPFS store for later."""
        path = self.jobs / LIVE_LATEST_NAME
        tmp = path.with_name(f".{LIVE_LATEST_NAME}.tmp")
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp.write_text(
                json.dumps(
                    {
                        "session_id": session.session_id,
                        "base_name": session.base_name,
                        "store": str(session.archive_store),
                        "view_store": str(session.view_store),
                        "buffers_dir": str(session.buffers_dir),
                        "dsr_dir": str(session.dsr_dir),
                        "started_at": session.started_at,
                        "qc_dir": str(session.qc_dir) if self.qc else None,
                        "num_timepoints": session.num_timepoints,
                        "n_channels": session.n_channels,
                        "channel_labels": session.channel_labels,
                        "z_step_um": session.z_step_um,
                    }
                )
            )
            os.replace(tmp, path)
        except OSError:
            logger.exception("Live lane (zarr): could not write %s", path)
