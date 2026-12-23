# opym/local_gpu_worker.py
"""
Supervisor for the PetaKit job queue: one PetaKit5D MATLAB server
(run_petakit_server.m) per GPU, each kept alive independently.

- A server is launched whenever claimable tickets exist and it isn't
  running. Servers still shut themselves down after PETAKIT_IDLE_TIMEOUT.
- A server that dies (crash, OOM, kill) is relaunched on its own. The
  previous watchdog waited on BOTH servers before doing anything, so one dead
  server silently halved throughput until the other also exited. On
  2026-09-23 server 1 died at 13:29, server 2 hung at 15:47, and nothing ran
  for 43 hours.
- A ticket held by a server that dies goes back in the queue
  (`requeue_claim`), at most MAX_REQUEUES times, then to failed/. For a
  backfill ticket, the partial outputs the dead server left in its dataDir
  are removed first (`sweep_partial_outputs`).
- A claim whose dataDir has had no file written for `hang_after_s` is
  flagged; with `kill_hung`, its server is killed, which requeues the ticket
  and frees the GPU.
- A live claim held longer than `live_deadline_s` (a live ticket takes
  under a second, ~10 s cold) is treated as hung at once: its server is
  killed (SIGKILL after a short grace) and the ticket requeued, so the live
  view loses seconds instead of the hour the dataDir check allows.
- Live work goes first (see opym.lanes). Servers are started as soon as a
  live lease or a warm lease (an acquisition being set up) appears, and if
  a live ticket has waited `preempt_after_s` while a server works on a
  backfill ticket, that server is killed and its
  backfill ticket requeued (not counted against its requeue cap), so the
  GPU switches to live work. One server per cooldown, so a single queued
  live ticket never takes down both. A live or warm lease with every server
  on backfill preempts one right away.

Each server records the ticket it holds in claims/S<id>.json (written by
run_petakit_server.m right after it claims one, removed when that ticket
resolves). Current state for dashboards: supervisor_status.json.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import signal
import subprocess  # nosec B404
import threading
import time
from collections.abc import Callable
from concurrent.futures import Future
from dataclasses import dataclass
from pathlib import Path
from typing import Any, NamedTuple

from opym import lanes, supervisor_status
from opym.consolidate import run_pending_consolidations

# Dynamically locate the opym installation directory
OPYM_DIR = Path(__file__).parent.resolve()

# Matlab is reached through Lmod (`module load`). A non-interactive `bash -c`
# only has the `module` function if BASH_ENV points at Lmod's init, and
# BASH_ENV comes from a login shell. After the 2026-10-01 reboot the systemd
# user manager started without it, so every launch died with
# "module: command not found" (rc 127, 32 failed starts) until opym-serve
# was restarted from a login session on 10-06. The launch command now
# sources the first readable init script itself when `module` or MODULEPATH
# is missing. The profile.d script comes first: it also sets MODULEPATH,
# which Lmod's bare init/bash does not (without it matlab/R2024b is "unknown").
MATLAB_MODULE = "matlab/R2024b"
LMOD_INIT_SCRIPTS: tuple[str, ...] = (
    "/etc/profile.d/modules.sh",
    "/usr/share/lmod/lmod/init/bash",
)
# bash's "command not found": the launch environment, not Matlab, is broken.
LAUNCH_ENV_BROKEN_RC = 127


def matlab_launch_command(
    opym_dir: Path = OPYM_DIR,
    *,
    module: str = MATLAB_MODULE,
    init_scripts: tuple[str, ...] = LMOD_INIT_SCRIPTS,
    matlab_cmd: str | None = None,
) -> str:
    """The bash script that starts one PetaKit5D server: make sure Lmod's
    `module` and MODULEPATH exist (sourcing an init script if the
    environment didn't provide them), load
    Matlab, run the server. Exits 127 with a clear message if `module`
    can't be had at all."""
    if matlab_cmd is None:
        matlab_cmd = f"matlab -nodisplay -sd {opym_dir} -batch run_petakit_server"
    inits = " ".join(f"'{p}'" for p in init_scripts)
    return (
        'if ! type module >/dev/null 2>&1 || [ -z "${MODULEPATH:-}" ]; then '
        f"for f in {inits}; do "
        '[ -r "$f" ] && . "$f" && type module >/dev/null 2>&1 && break; '
        "done; fi; "
        "if ! type module >/dev/null 2>&1; then "
        "echo 'opym-serve: Lmod `module` command unavailable (no BASH_ENV and "
        f"no readable init script); cannot load {module}' >&2; "
        f"exit {LAUNCH_ENV_BROKEN_RC}; fi; "
        f"module load {module} && {matlab_cmd}"
    )


# PETAKIT_JOBS_DIR matches run_petakit_server.m's override, for test servers.
BASE_DIR = lanes.jobs_dir()
QUEUE_DIR = BASE_DIR / "queue"

# If a Matlab server exits nonzero (e.g. a license checkout failure kills
# Matlab before it ever reaches run_petakit_server.m), relaunching it on the
# normal short poll interval would hot-loop re-attempting a license checkout
# until whatever's broken gets fixed. Back off exponentially instead, capped,
# so a stuck license degrades gracefully rather than hammering the license
# server and spamming logs.
FAILURE_BACKOFF_BASE_SEC = 15
FAILURE_BACKOFF_CAP_SEC = 300

# (PETAKIT_SERVER_ID, CUDA_VISIBLE_DEVICES): one server per physical GPU.
DEFAULT_SERVERS: tuple[tuple[str, str], ...] = (("1", "0"), ("2", "1"))
SERVERS_ENV_VAR = "OPYM_SERVE_SERVERS"


def servers_from_env(value: str | None) -> tuple[tuple[str, str], ...]:
    """`OPYM_SERVE_SERVERS` ("id:gpu,id:gpu", e.g. "lv1:0,lv2:1") as
    (server id, CUDA device) pairs; unset means DEFAULT_SERVERS. A test stack
    beside production (its own PETAKIT_JOBS_DIR) names its servers apart."""
    if not value or not value.strip():
        return DEFAULT_SERVERS
    out = []
    for item in value.split(","):
        sid, _, dev = item.strip().partition(":")
        if not sid or not dev:
            raise ValueError(f"{SERVERS_ENV_VAR}: expected id:gpu, got {item!r}")
        out.append((sid, dev))
    return tuple(out)


SERVERS = servers_from_env(os.environ.get(SERVERS_ENV_VAR))

# A ticket that has taken down its server this many times goes to failed/
# instead of back in the queue, so one poisonous dataset can't keep a GPU
# busy failing forever.
MAX_REQUEUES = 2
DEFAULT_HANG_AFTER_S = 60 * 60
HANG_CHECK_EVERY_S = 300.0
ORPHAN_SWEEP_EVERY_S = 60.0
# A `.active_` ticket that no claim record names, seen for this long while a
# server is running, is an orphan: run_petakit_server.m writes the record
# right after the rename, so a gap this long is not a claim in progress.
STRAY_CLAIM_GRACE_S = 120.0
# Ticket types run_petakit_server.m dispatches to a parfeval worker and then
# forgets (claim cleared at once): an in-flight one is never a stray claim.
ASYNC_JOB_TYPES = frozenset({"pipeline", "pipeline_batch"})
DEFAULT_PREEMPT_AFTER_S = 30.0
KILL_GRACE_S = 20.0
# A live ticket runs in ~0.5 s warm and ~10 s cold (PSF cache built, code
# compiled); past this, its server is hung. A stopped or wedged Matlab may
# never act on SIGTERM, so the live deadline escalates to SIGKILL quickly.
DEFAULT_LIVE_DEADLINE_S = 30.0
LIVE_KILL_GRACE_S = 2.0


def _next_backoff_sec(
    consecutive_failures: int,
    base: float = FAILURE_BACKOFF_BASE_SEC,
    cap: float = FAILURE_BACKOFF_CAP_SEC,
) -> float:
    """Seconds to wait before the next launch attempt, given how many
    consecutive attempts have failed (1 = the first failure)."""
    return min(base * (2 ** (consecutive_failures - 1)), cap)


def has_claimable_work(queue_dir: Path) -> bool:
    """True if `queue_dir` holds a ticket a server could claim.

    Path.glob("*.json") also matches dotfiles (".active_*" claims,
    ".requeue_*" in-progress requeues) -- unlike the shell, pathlib doesn't
    hide them. run_petakit_server.m skips anything starting with '.', so
    mirror that: an orphaned claim must not look like new work.
    """
    return any(not p.name.startswith(".") for p in queue_dir.glob("*.json"))


def requeue_claim(
    active_path: Path,
    reason: str,
    max_requeues: int = MAX_REQUEUES,
    count: bool = True,
) -> str:
    """Put a claimed ticket (`<lane>/.active_<name>`) back as `<lane>/<name>`.

    The ticket's `requeueCount` goes up by one each time; once it reaches
    `max_requeues`, the ticket goes to failed/ with a `.log` giving `reason`.
    `count=False` (preemption: the ticket did nothing wrong) records the
    requeue without counting it. An unreadable ticket goes straight to
    failed/. Returns "requeued" or "failed".

    The new ticket is written under a dot-name first and the claim removed
    before the rename, so a server can never claim `<name>` while
    `.active_<name>` still exists (its movefile would collide with it).
    """
    queue_dir = active_path.parent
    failed_dir = queue_dir.parent / "failed"
    name = active_path.name.removeprefix(".active_")
    try:
        ticket = json.loads(active_path.read_text())
    except (OSError, ValueError):
        ticket = None
    n_requeues = (
        int(ticket.get("requeueCount", 0)) if isinstance(ticket, dict) else max_requeues
    )

    if not isinstance(ticket, dict) or (count and n_requeues >= max_requeues):
        failed_dir.mkdir(parents=True, exist_ok=True)
        os.replace(active_path, failed_dir / name)
        (failed_dir / f"{name}.log").write_text(
            "Moved to failed/ by the opym-serve supervisor after "
            f"{n_requeues} requeue(s).\nLast reason: {reason}\n"
        )
        return "failed"

    if count:
        ticket["requeueCount"] = n_requeues + 1
    ticket.setdefault("requeueHistory", []).append(
        {"at": time.time(), "reason": reason, "counted": count}
    )
    staging = queue_dir / f".requeue_{name}"
    staging.write_text(json.dumps(ticket, indent=2))
    active_path.unlink(missing_ok=True)
    os.replace(staging, queue_dir / name)
    return "requeued"


# PetaKit5D writes each output as "<name>_<uuid>.tif" (or .zarr) and renames
# it into place once complete, so a server killed mid-write leaves that file
# behind -- and downstream globs ("*_C0_T*.tif") would read it as one more
# frame. Seen after a preemption (R6, 2026-09-27) and in production output.
_PARTIAL_OUTPUT = re.compile(
    r"_[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}\.(tiff?|zarr)$"
)
PARTIAL_SWEEP_DEPTH = 4


def sweep_partial_outputs(
    data_dir: Path, depth: int = PARTIAL_SWEEP_DEPTH
) -> list[Path]:
    """Remove PetaKit5D's half-written outputs ("<name>_<uuid>.tif" files,
    ".zarr" directories) under `data_dir`, down to `depth` levels (Decon/,
    Decon/DSR_decon/, their MIPs/). Only for a ticket no server is running:
    another server's output in progress looks the same. Returns what went."""
    removed: list[Path] = []
    top = len(data_dir.parts)
    for dirpath, dirs, files in os.walk(data_dir):
        here = Path(dirpath)
        for name in [d for d in dirs if _PARTIAL_OUTPUT.search(d)]:
            shutil.rmtree(here / name, ignore_errors=True)
            removed.append(here / name)
            dirs.remove(name)
        if len(here.parts) - top >= depth:
            dirs[:] = []
        for name in files:
            if _PARTIAL_OUTPUT.search(name):
                try:
                    (here / name).unlink()
                except OSError:
                    continue
                removed.append(here / name)
    return removed


def newest_mtime(root: Path) -> float | None:
    """Newest file mtime anywhere under `root`, or None if it has no files."""
    newest = None
    for dirpath, _dirs, files in os.walk(root):
        for fn in files:
            try:
                m = os.stat(os.path.join(dirpath, fn)).st_mtime
            except OSError:
                continue
            if newest is None or m > newest:
                newest = m
    return newest


def _server_pids(server_id: str, jobs: Path | None = None) -> list[int]:
    """Pids of this user's processes launched for PETAKIT_SERVER_ID=`server_id`
    on the jobs dir `jobs` (default BASE_DIR): the server's bash wrapper,
    MATLAB itself, and its parpool workers, which all inherit both variables.
    A process with no PETAKIT_JOBS_DIR serves the default one, so a test
    supervisor never takes production's servers for its own, nor the other
    way round. Processes we can't read are skipped."""
    marker = f"PETAKIT_SERVER_ID={server_id}".encode()
    want = Path(jobs or BASE_DIR)
    pids = []
    for entry in os.scandir("/proc"):
        if not entry.name.isdigit():
            continue
        try:
            with open(f"/proc/{entry.name}/environ", "rb") as f:
                env = f.read().split(b"\0")
        except OSError:
            continue
        if marker not in env:
            continue
        theirs = next(
            (e.split(b"=", 1)[1] for e in env if e.startswith(b"PETAKIT_JOBS_DIR=")),
            b"",
        )
        if Path(theirs.decode(errors="replace") or lanes.DEFAULT_JOBS_DIR) == want:
            pids.append(int(entry.name))
    return pids


def _any_server_alive() -> bool:
    return any(_server_pids(sid) for sid, _ in SERVERS)


class Claim(NamedTuple):
    """The ticket a server holds, per its claims/S<id>.json record."""

    ticket: str
    claimed_at: float
    lane: str  # the queue directory it was claimed from ("queue_live" / "queue")

    def active_path(self, base_dir: Path) -> Path:
        return base_dir / self.lane / f".active_{self.ticket}"


def oldest_claimable_age(queue_dir: Path, now: float) -> float | None:
    """Seconds the oldest claimable ticket in `queue_dir` has waited."""
    mtimes = []
    for p in queue_dir.glob("*.json"):
        if p.name.startswith("."):
            continue
        try:
            mtimes.append(p.stat().st_mtime)
        except OSError:
            continue
    return now - min(mtimes) if mtimes else None


def spawn_thread(fn: Callable[[], Any]) -> Future:
    """Run `fn` on a daemon thread; the Future carries its result. The slow
    GPFS work of a tick (the hang-check walk, consolidation) goes through
    this, so live deadline, preemption and launches never wait on it."""
    fut: Future = Future()

    def run() -> None:
        try:
            fut.set_result(fn())
        except BaseException as exc:  # noqa: BLE001 - handed to the caller
            fut.set_exception(exc)

    threading.Thread(target=run, name="opym-serve-worker", daemon=True).start()
    return fut


def run_inline(fn: Callable[[], Any]) -> Future:
    """`spawn_thread` without the thread: for tests that need a tick to finish
    its work before they look."""
    fut: Future = Future()
    try:
        fut.set_result(fn())
    except Exception as exc:  # noqa: BLE001
        fut.set_exception(exc)
    return fut


class HangWalk(NamedTuple):
    """A newest-file walk of a claimed ticket's dataDir, running off the tick."""

    future: Future
    claim: Claim
    data_dir: str


@dataclass
class ServerSlot:
    server_id: str
    cuda_device: str
    proc: subprocess.Popen | None = None
    consecutive_failures: int = 0
    next_launch_at: float = 0.0
    last_hang_check: float = 0.0
    idle_s: float | None = None
    hang_flagged_ticket: str | None = None
    preempting: bool = False
    last_exit_code: int | None = None
    hang_walk: HangWalk | None = None


class ServerSupervisor:
    """Drives the servers one `tick()` at a time; `process_queue` loops it.

    `launch(slot) -> Popen`, `clock() -> float`, `any_server_alive()`,
    `lease_active()`, `warm_active()` and `spawn()` (how slow work leaves the
    tick) are injectable for tests.
    """

    def __init__(
        self,
        base_dir: Path,
        *,
        idle_timeout_sec: int = 300,
        hang_after_s: float = DEFAULT_HANG_AFTER_S,
        kill_hung: bool = True,
        launch: Callable[[ServerSlot], subprocess.Popen] | None = None,
        clock: Callable[[], float] = time.time,
        any_server_alive: Callable[[], bool] = _any_server_alive,
        preempt: bool = True,
        preempt_after_s: float = DEFAULT_PREEMPT_AFTER_S,
        lease_active: Callable[[], bool] | None = None,
        warm_active: Callable[[], bool] | None = None,
        live_deadline_s: float | None = DEFAULT_LIVE_DEADLINE_S,
        spawn: Callable[[Callable[[], Any]], Future] = spawn_thread,
    ) -> None:
        self.base_dir = Path(base_dir)
        self.queue_dir = lanes.backfill_queue_dir(self.base_dir)
        self.live_queue_dir = lanes.live_queue_dir(self.base_dir)
        self.claims_dir = self.base_dir / "claims"
        self.preempt = preempt
        self.preempt_after_s = preempt_after_s
        self._lease_active = lease_active or (
            lambda: lanes.live_lease_active(self.base_dir)
        )
        self._warm_active = warm_active or (
            lambda: lanes.warm_lease_active(self.base_dir)
        )
        self._last_preempt = float("-inf")
        self.live_deadline_s = live_deadline_s
        self.idle_timeout_sec = idle_timeout_sec
        self.hang_after_s = hang_after_s
        self.kill_hung = kill_hung
        self.slots = [ServerSlot(sid, dev) for sid, dev in SERVERS]
        self._launch = launch or self._launch_matlab
        self._spawn = spawn
        self._consolidation: Future | None = None
        self._clock = clock
        self._any_server_alive = any_server_alive
        self._clean_exit_pending_consolidation = False
        self._last_orphan_sweep = float("-inf")
        self._stray_seen: dict[Path, float] = {}
        for d in (
            self.queue_dir,
            self.live_queue_dir,
            self.base_dir / "completed",
            self.base_dir / "failed",
            self.claims_dir,
        ):
            d.mkdir(parents=True, exist_ok=True)

    # --- one supervision pass -------------------------------------------------

    def tick(self) -> None:
        now = self._clock()
        for slot in self.slots:
            if slot.proc is not None and slot.proc.poll() is not None:
                self._on_exit(slot, now)

        if now - self._last_orphan_sweep >= ORPHAN_SWEEP_EVERY_S:
            self._last_orphan_sweep = now
            if not any(s.proc is not None for s in self.slots):
                self._reclaim_unowned(now)
            else:
                self._reclaim_strays(now)
        if (
            not any(s.proc is not None for s in self.slots)
            and self._clean_exit_pending_consolidation
            and (self._consolidation is None or self._consolidation.done())
        ):
            # Off the tick: it walks GPFS for minutes, and a live lease
            # appearing meanwhile must still get its servers.
            self._clean_exit_pending_consolidation = False
            self._consolidation = self._spawn(self._run_consolidations)

        # A fresh live or warm lease starts servers before the first ticket
        # lands: Matlab takes ~16 s to come up, then warms for the shape.
        if (
            has_claimable_work(self.live_queue_dir)
            or has_claimable_work(self.queue_dir)
            or self._lease_active()
            or self._warm_active()
        ):
            for slot in self.slots:
                if slot.proc is None and now >= slot.next_launch_at:
                    self._kill_leftovers(slot)
                    print(
                        f"🚀 Launching server {slot.server_id} "
                        f"on GPU {slot.cuda_device}...",
                        flush=True,
                    )
                    slot.proc = self._launch(slot)

        for slot in self.slots:
            if (
                slot.proc is not None
                and now - slot.last_hang_check >= HANG_CHECK_EVERY_S
            ):
                slot.last_hang_check = now
                self._check_hang(slot, now)
            self._collect_hang_walk(slot, now)

        if self.live_deadline_s and self.live_deadline_s > 0:
            self._check_live_deadline(now)

        if self.preempt:
            self._maybe_preempt(now)

        self._write_status(now)

    # --- exits and claims -----------------------------------------------------

    def _on_exit(self, slot: ServerSlot, now: float) -> None:
        rc = slot.proc.returncode
        slot.proc = None
        slot.last_exit_code = rc
        slot.idle_s = None
        slot.hang_flagged_ticket = None
        slot.hang_walk = None
        # Before the ticket goes back (and its partial outputs go): the exit of
        # the `bash -c` wrapper does not mean MATLAB is gone.
        self._kill_leftovers(slot)
        if slot.preempting:
            # Our own kill, to hand the GPU to live work: not a failure, so no
            # backoff, and the backfill ticket's requeue doesn't count.
            slot.preempting = False
            slot.next_launch_at = now
            self._requeue_claim_of(slot, reason="preempted for live work", count=False)
            print(
                f"🔁 Server {slot.server_id} preempted; relaunching for live work.",
                flush=True,
            )
            return
        self._requeue_claim_of(
            slot, reason=f"server {slot.server_id} exited with rc={rc}"
        )
        if rc == 0:
            slot.consecutive_failures = 0
            slot.next_launch_at = now
            self._clean_exit_pending_consolidation = True
            print(
                f"🛑 Server {slot.server_id} spun down after "
                f"{self.idle_timeout_sec}s idle.",
                flush=True,
            )
            return
        # run_petakit_server.m wraps all per-job work in try/catch and exits 0
        # on its idle timeout, so a nonzero exit means Matlab itself died:
        # license/module failure at launch, OOM, a crash, or our own kill.
        slot.consecutive_failures += 1
        backoff = _next_backoff_sec(slot.consecutive_failures)
        slot.next_launch_at = now + backoff
        if rc == LAUNCH_ENV_BROKEN_RC:
            print(
                f"🚨 Server {slot.server_id} could not start: rc=127 means bash "
                "could not find `module` or `matlab`. The launch environment is "
                "broken (Lmod not initialised?), so no GPU work will run until "
                "it is fixed. Check BASH_ENV/MODULEPATH for opym-serve and "
                f"`module load {MATLAB_MODULE}` in a plain `bash -c`.",
                flush=True,
            )
        print(
            f"❌ Server {slot.server_id} exited with rc={rc}. Relaunching it alone in "
            f"{backoff:.0f}s (consecutive failures: {slot.consecutive_failures}); "
            "other servers are unaffected.",
            flush=True,
        )

    def _kill_leftovers(self, slot: ServerSlot) -> None:
        """Kill whatever still carries this slot's PETAKIT_SERVER_ID although
        the server it belongs to is gone (MATLAB or a parpool worker that
        outlived the wrapper). Left running, it would write into a dataDir the
        requeue is about to sweep and fight the next server for the GPU."""
        if slot.proc is not None and slot.proc.poll() is None:
            return
        pids = _server_pids(slot.server_id, self.base_dir)
        if not pids:
            return
        print(
            f"🔪 Server {slot.server_id}: {len(pids)} process(es) outlived it "
            f"(pids {', '.join(map(str, sorted(pids)[:5]))}); killing them.",
            flush=True,
        )
        self._kill(slot)

    def _claim_path(self, slot: ServerSlot) -> Path:
        return self.claims_dir / f"S{slot.server_id}.json"

    def _read_claim(self, slot: ServerSlot) -> Claim | None:
        """The ticket this server holds, or None. Records written before
        lanes existed have no "queue" field and came from the backfill queue."""
        return self._read_claim_file(self._claim_path(slot))

    @staticmethod
    def _read_claim_file(path: Path) -> Claim | None:
        try:
            rec = json.loads(path.read_text())
            lane = str(rec.get("queue") or lanes.BACKFILL_QUEUE_NAME)
            if lane not in (lanes.LIVE_QUEUE_NAME, lanes.BACKFILL_QUEUE_NAME):
                lane = lanes.BACKFILL_QUEUE_NAME
            return Claim(str(rec["ticket"]), path.stat().st_mtime, lane)
        except (OSError, ValueError, KeyError, TypeError, AttributeError):
            return None

    def _requeue_claim_of(
        self, slot: ServerSlot, reason: str, count: bool = True
    ) -> None:
        claim = self._read_claim(slot)
        self._claim_path(slot).unlink(missing_ok=True)
        if claim is None:
            return
        active = claim.active_path(self.base_dir)
        if active.exists():
            if claim.lane == lanes.BACKFILL_QUEUE_NAME:
                self._sweep_partials(active)
            outcome = requeue_claim(active, reason, count=count)
            print(f"♻️  {claim.ticket}: {outcome} ({reason})", flush=True)

    def _sweep_partials(self, active: Path) -> None:
        """The backfill ticket's server is gone: its half-written outputs go
        too. A backfill ticket has its dataDir to itself (live tickets of one
        session share theirs, so they are never swept)."""
        try:
            data_dir = Path(json.loads(active.read_text())["dataDir"])
        except (OSError, ValueError, KeyError, TypeError):
            return
        removed = sweep_partial_outputs(data_dir)
        if removed:
            print(
                f"🧹 Removed {len(removed)} partial output(s) under {data_dir}: "
                + ", ".join(p.name for p in removed[:3])
                + (" ..." if len(removed) > 3 else ""),
                flush=True,
            )

    def _reclaim_unowned(self, now: float | None = None) -> None:
        """With no server process alive at all, nothing can legitimately hold
        a claim, so every `.active_` ticket is an orphan. Also finishes any
        requeue interrupted between its write and its rename. Reclaiming does
        not count against the ticket's requeue cap: the ticket did nothing
        wrong, a supervisor restart is not a failure of it (three restarts
        used to send a ticket to failed/)."""
        if self._any_server_alive():
            # e.g. a server launched by hand outside this supervisor: its
            # tickets have claim records, the rest are strays
            self._reclaim_strays(self._clock() if now is None else now)
            return
        for lane_dir in (self.live_queue_dir, self.queue_dir):
            for staging in lane_dir.glob(".requeue_*.json"):
                os.replace(staging, lane_dir / staging.name.removeprefix(".requeue_"))
            for active in sorted(lane_dir.glob(".active_*.json")):
                if lane_dir == self.queue_dir:
                    # No server runs, so nothing is writing: the killed
                    # server's half-written outputs go before the ticket does
                    # (live tickets share their session's dataDir; not swept).
                    self._sweep_partials(active)
                outcome = requeue_claim(
                    active, "orphaned claim: no server was running", count=False
                )
                print(f"♻️  {active.name}: {outcome} (orphaned claim)", flush=True)
        for rec in self.claims_dir.glob("S*.json"):
            rec.unlink(missing_ok=True)

    def _claimed_tickets(self) -> set[tuple[str, str]]:
        """(lane, ticket) of every claim record, whichever server wrote it."""
        held = set()
        for rec in self.claims_dir.glob("S*.json"):
            claim = self._read_claim_file(rec)
            if claim is not None:
                held.add((claim.lane, claim.ticket))
        return held

    @staticmethod
    def _is_async_ticket(active: Path) -> bool:
        try:
            job_type = json.loads(active.read_text()).get("jobType")
        except (OSError, ValueError, AttributeError):
            return False
        return job_type in ASYNC_JOB_TYPES

    def _reclaim_strays(self, now: float) -> None:
        """Servers are running, but a `.active_` ticket that no claim record
        names (its server died before writing one, or its record was lost) has
        no owner and would sit until the idle timeout, its dataset `running`.
        Seen unowned for STRAY_CLAIM_GRACE_S, it is put back like any
        orphan, per lane, with its partial outputs swept first (backfill).

        Async pipeline tickets (ASYNC_JOB_TYPES) are skipped: the server hands
        them to a parfeval worker and clears its claim record at once, and the
        worker moves `.active_` to completed/ or failed/ when it finishes. An
        in-flight one has no record, so it is neither swept nor requeued here
        (if the whole host dies, the orphan reclaim at the next start takes
        it)."""
        held = self._claimed_tickets()
        unowned: dict[Path, float] = {}
        for lane_dir in (self.live_queue_dir, self.queue_dir):
            for active in sorted(lane_dir.glob(".active_*.json")):
                if (lane_dir.name, active.name.removeprefix(".active_")) in held:
                    continue
                if self._is_async_ticket(active):
                    continue
                first = self._stray_seen.get(active, now)
                unowned[active] = first
                if now - first < STRAY_CLAIM_GRACE_S:
                    continue
                if lane_dir == self.queue_dir:
                    self._sweep_partials(active)
                outcome = requeue_claim(
                    active, "orphaned claim: no server holds it", count=False
                )
                print(f"♻️  {active.name}: {outcome} (stray claim)", flush=True)
                unowned.pop(active)
        self._stray_seen = unowned

    # --- hang detection -------------------------------------------------------

    def _check_hang(self, slot: ServerSlot, now: float) -> None:
        """Start the newest-file walk of the claimed ticket's dataDir. The walk
        covers the whole tree on GPFS, so it runs off the tick;
        `_collect_hang_walk` acts on its result."""
        if slot.hang_walk is not None:
            return  # the last one is still walking
        claim = self._read_claim(slot)
        if claim is None:
            slot.idle_s = None
            return
        try:
            data_dir = json.loads(claim.active_path(self.base_dir).read_text())[
                "dataDir"
            ]
        except (OSError, ValueError, KeyError, TypeError):
            return
        slot.hang_walk = HangWalk(
            self._spawn(lambda: newest_mtime(Path(data_dir))), claim, data_dir
        )

    def _collect_hang_walk(self, slot: ServerSlot, now: float) -> None:
        walk = slot.hang_walk
        if walk is None or not walk.future.done():
            return
        slot.hang_walk = None
        try:
            newest = walk.future.result()
        except Exception:  # noqa: BLE001 - an unreadable tree is not a hang
            return
        current = self._read_claim(slot)
        if current is None or current.ticket != walk.claim.ticket:
            return  # the server moved on while we walked
        ticket, data_dir = walk.claim.ticket, walk.data_dir
        last_write = max(walk.claim.claimed_at, newest or 0.0)
        slot.idle_s = now - last_write
        if slot.idle_s < self.hang_after_s or slot.hang_flagged_ticket == ticket:
            return
        slot.hang_flagged_ticket = ticket
        print(
            f"⚠️  Server {slot.server_id} looks hung on {ticket}: nothing written under "
            f"{data_dir} for {slot.idle_s / 60:.0f} min.",
            flush=True,
        )
        if self.kill_hung:
            print(
                f"🔪 Killing server {slot.server_id} so its GPU comes back; "
                "the ticket is requeued.",
                flush=True,
            )
            self._kill(slot)

    def _check_live_deadline(self, now: float) -> None:
        for slot in self.slots:
            if slot.proc is None or slot.preempting:
                continue
            claim = self._read_claim(slot)
            if claim is None or claim.lane != lanes.LIVE_QUEUE_NAME:
                continue
            held = now - claim.claimed_at
            if held < self.live_deadline_s or slot.hang_flagged_ticket == claim.ticket:
                continue
            slot.hang_flagged_ticket = claim.ticket
            print(
                f"⏰ Server {slot.server_id} has held live ticket {claim.ticket} "
                f"for {held:.0f}s (deadline {self.live_deadline_s:.0f}s): killing "
                "it; the ticket is requeued for the other GPU.",
                flush=True,
            )
            self._kill(slot, grace_s=LIVE_KILL_GRACE_S)

    # --- preemption -----------------------------------------------------------

    def _maybe_preempt(self, now: float) -> None:
        """Kill one server that is working on a backfill ticket, so live work
        gets a GPU, when either

        - there is live work (a live session's lease, a live ticket, or a
          warm lease for one being set up) and no server can take it --
          every one is on backfill. Right away: a
          relaunch plus the session warm-up take ~20 s, about what the first
          volume takes to arrive, while backfill tickets run for minutes; or
        - a live ticket has waited `preempt_after_s` and more are waiting than
          the idle or starting servers can absorb (escalation to a second GPU).

        At most one per `preempt_after_s`."""
        if now - self._last_preempt < self.preempt_after_s:
            return
        waited = oldest_claimable_age(self.live_queue_dir, now)
        live_wanted = waited is not None or self._lease_active() or self._warm_active()
        if live_wanted and not self._live_capacity():
            reason = "Live work with every GPU on backfill"
        elif waited is not None and waited >= self.preempt_after_s:
            # A running server with no claim is idle or still starting and
            # will take a live ticket next; only preempt for live tickets
            # beyond what those can absorb.
            free = sum(
                1
                for slot in self.slots
                if slot.proc is not None
                and not slot.preempting
                and self._read_claim(slot) is None
            )
            waiting = sum(
                1
                for p in self.live_queue_dir.glob("*.json")
                if not p.name.startswith(".")
            )
            if waiting <= free:
                return
            reason = f"Live ticket waiting {waited:.0f}s"
        else:
            return
        for slot in self.slots:
            if slot.proc is None or slot.preempting:
                continue
            claim = self._read_claim(slot)
            if claim is None or claim.lane != lanes.BACKFILL_QUEUE_NAME:
                continue
            print(
                f"⏩ {reason}: preempting server {slot.server_id} "
                f"(backfill {claim.ticket}).",
                flush=True,
            )
            slot.preempting = True
            self._last_preempt = now
            self._kill(slot)
            return

    def _live_capacity(self) -> bool:
        """A server that can take live work: running, and idle, starting, or
        on live work already."""
        for slot in self.slots:
            if slot.proc is None or slot.preempting:
                continue
            claim = self._read_claim(slot)
            if claim is None or claim.lane != lanes.BACKFILL_QUEUE_NAME:
                return True
        return False

    def _kill(self, slot: ServerSlot, grace_s: float = KILL_GRACE_S) -> None:
        """Terminate the server's whole process tree: the bash wrapper,
        Matlab, and its parpool workers (all carry its PETAKIT_SERVER_ID).
        SIGTERM, then SIGKILL for whatever is left after `grace_s`."""
        for sig, wait_s in ((signal.SIGTERM, grace_s), (signal.SIGKILL, 5.0)):
            pids = _server_pids(slot.server_id, self.base_dir)
            if slot.proc is not None and slot.proc.poll() is None:
                pids.append(slot.proc.pid)
            if not pids:
                return
            for pid in set(pids):
                try:
                    os.kill(pid, sig)
                except ProcessLookupError:
                    pass
            deadline = time.time() + wait_s
            while time.time() < deadline and _server_pids(
                slot.server_id, self.base_dir
            ):
                time.sleep(0.5)

    # --- process launch, consolidation, status --------------------------------

    def _launch_matlab(self, slot: ServerSlot) -> subprocess.Popen:
        env = os.environ.copy()
        env["PETAKIT_IDLE_TIMEOUT"] = str(self.idle_timeout_sec)
        env["PETAKIT_SERVER_ID"] = slot.server_id
        # Matlab's gpuDevice index is 1-based within CUDA_VISIBLE_DEVICES,
        # which exposes exactly one physical GPU to each server.
        env["PETAKIT_GPU_ID"] = "1"
        env["CUDA_VISIBLE_DEVICES"] = slot.cuda_device
        env["PETAKIT_CPUS"] = "10"  # Limit workers to prevent GPU OOM
        # Load Matlab through Lmod so licensing works; see matlab_launch_command
        # for why the command initialises Lmod itself.
        cmd_str = matlab_launch_command()
        return subprocess.Popen(["bash", "-c", cmd_str], env=env)  # nosec B603

    def _run_consolidations(self) -> None:
        print("\n🔗 Checking for pending OME-Zarr consolidations...", flush=True)
        try:
            n = run_pending_consolidations(self.base_dir)
            print(
                f"✅ Consolidated {n} dataset(s) into OME-Zarr"
                if n
                else "   No pending consolidations found",
                flush=True,
            )
        except Exception as exc:  # noqa: BLE001 - never let this kill the supervisor
            print(f"⚠️  Consolidation error: {exc}", flush=True)

    def _write_status(self, now: float) -> None:
        servers = []
        for slot in self.slots:
            claim = self._read_claim(slot) if slot.proc is not None else None
            servers.append(
                supervisor_status.ServerStatus(
                    server_id=slot.server_id,
                    cuda_device=slot.cuda_device,
                    running=slot.proc is not None,
                    pid=slot.proc.pid if slot.proc is not None else None,
                    consecutive_failures=slot.consecutive_failures,
                    next_launch_at=slot.next_launch_at,
                    ticket=claim.ticket if claim else None,
                    lane=claim.lane if claim else None,
                    claimed_at=claim.claimed_at if claim else None,
                    idle_s=slot.idle_s,
                    suspected_hang=slot.hang_flagged_ticket is not None,
                    last_exit_code=slot.last_exit_code,
                    launch_env_broken=slot.last_exit_code == LAUNCH_ENV_BROKEN_RC,
                )
            )
        tmp = self.base_dir / ".supervisor_status.json.tmp"
        status = supervisor_status.SupervisorStatus(
            updated_at=now,
            live_lease_active=self._lease_active(),
            warm_lease_active=self._warm_active(),
            live_queued=sum(
                1
                for p in self.live_queue_dir.glob("*.json")
                if not p.name.startswith(".")
            ),
            backfill_queued=sum(
                1 for p in self.queue_dir.glob("*.json") if not p.name.startswith(".")
            ),
            servers=tuple(servers),
        )
        tmp.write_text(json.dumps(status.to_record(), indent=1))
        os.replace(tmp, self.base_dir / supervisor_status.STATUS_NAME)


def process_queue(idle_timeout_sec: int = 300, poll_interval: int = 2):
    """Supervise the servers until interrupted. Hang handling is set by
    OPYM_SERVE_HANG_MIN (default 60), OPYM_SERVE_KILL_HUNG (default 1) and
    OPYM_SERVE_LIVE_DEADLINE_S (default 30, 0 turns it off); live preemption
    by OPYM_LIVE_PREEMPT (default 1) and OPYM_LIVE_PREEMPT_AFTER_S (default
    30)."""
    hang_after_s = (
        float(os.environ.get("OPYM_SERVE_HANG_MIN", DEFAULT_HANG_AFTER_S / 60)) * 60
    )
    kill_hung = os.environ.get("OPYM_SERVE_KILL_HUNG", "1").strip() not in (
        "0",
        "false",
        "",
    )
    preempt = os.environ.get("OPYM_LIVE_PREEMPT", "1").strip() not in ("0", "false", "")
    preempt_after_s = float(
        os.environ.get("OPYM_LIVE_PREEMPT_AFTER_S", DEFAULT_PREEMPT_AFTER_S)
    )
    live_deadline_s = float(
        os.environ.get("OPYM_SERVE_LIVE_DEADLINE_S", DEFAULT_LIVE_DEADLINE_S)
    )
    sup = ServerSupervisor(
        BASE_DIR,
        idle_timeout_sec=idle_timeout_sec,
        hang_after_s=hang_after_s,
        kill_hung=kill_hung,
        preempt=preempt,
        preempt_after_s=preempt_after_s,
        live_deadline_s=live_deadline_s,
    )

    print("=" * 60)
    print(" 🚀 OPYM PetaKit GPU Supervisor Initialized")
    print("=" * 60)
    print(f" 📂 Live Queue:      {sup.live_queue_dir} (claimed first)")
    print(f" 📂 Backfill Queue:  {sup.queue_dir}")
    print(
        " 🖥️  Servers:         "
        + ", ".join(f"{s.server_id}->GPU {s.cuda_device}" for s in sup.slots)
    )
    print(f" ⏱️  Idle Timeout:    {idle_timeout_sec} seconds")
    print(f" 🔍 Polling Rate:    Every {poll_interval} seconds")
    print(
        f" ⚠️  Failure Backoff: {FAILURE_BACKOFF_BASE_SEC}s-{FAILURE_BACKOFF_CAP_SEC}s "
        "(exponential, per server)"
    )
    live_rule = (
        f"live tickets after {live_deadline_s:.0f}s"
        if live_deadline_s > 0
        else "no live deadline"
    )
    print(
        f" 🧊 Hang Handling:   flag after {hang_after_s / 60:.0f} min idle, "
        f"kill={'on' if kill_hung else 'off'}; {live_rule}"
    )
    print(
        f" ⏩ Live Preemption: {'on' if preempt else 'off'}: at once when live "
        f"work has no GPU, a second one after {preempt_after_s:.0f}s"
    )
    print(f" 🔧 Backend Script:  {OPYM_DIR}/run_petakit_server.m")
    print("=" * 60, flush=True)

    try:
        while True:
            sup.tick()
            time.sleep(poll_interval)
    except KeyboardInterrupt:
        print("\n🛑 Supervisor shut down.", flush=True)


def main():
    # 3600 seconds = 1 hour of idle time before a server releases its GPU
    process_queue(idle_timeout_sec=3600)


if __name__ == "__main__":
    main()
