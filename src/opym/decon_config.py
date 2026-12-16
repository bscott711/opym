# Ruff style: Compliant
"""Decon + deskew/rotate settings shared by every path that produces DSR
output: the backfill (bioimaging.backfill.pipeline) and the live lane
(opym.stream.live). Both build their tickets from `deskew_decon_kwargs`, so
live and batch output cannot drift apart. The live path is checked
bit-identical to the batch path on real data (see run_live_frames.m).

Decon settings are fixed here rather than left to PetaKit5D's defaults, all
four of which fail quietly on these volumes:
  * wienerAlpha defaults to 0.005, visibly over-sharpened. 0.02 was the
    decon-order comparison's value; a low-SNR-focused 22-variant then
    20-variant refinement sweep on Cell_005 (bioimaging README, "Decon
    parameter tuning") picked 0.20, paired with the hann/damp changes below.
    Alone, higher alpha only marginally helped.
  * hannWinBounds defaults to [0.8, 1.0]; lowering the lower bound to 0.4
    (more apodization) is one of the three knobs the sweep's winning "super4"
    combination changed together.
  * dampFactor defaults to 1 (off, decon_lucy_omw_function.m); 2 caps a decon
    value's departure from its own input by 2x, the direct remedy for
    isolated over-sharpened voxel spikes.
  * edgeErosion defaults to 0, which leaves a bright ringing stripe along the
    slab boundary: RLdecon.m applies `edgetaper` per z-PLANE, so the axial
    faces are never tapered and the FFT wraps there. Eroding 3 voxels removes
    it, for ~6% of the imaged slab.
Changing any of these changes what the output looks like, so they belong in
the ticket (and therefore the log) rather than in a MATLAB default.
"""

from __future__ import annotations

import os
from pathlib import Path

from opym.psf_map import psf_map_signature

DECON_WIENER_ALPHA = 0.20
DECON_OTF_CUM_THRESH = 0.90  # unchanged from the old default; super4 kept it
DECON_HANN_WIN_BOUNDS = [0.4, 1.0]
DECON_DAMP_FACTOR = 2
DECON_EDGE_EROSION = 3
# The remaining knobs of the decon ticket, as the tickets built from
# `deskew_decon_kwargs` carry them today (no `n_iters`: petakit.py defaults to 2
# for 'omw'; no `background`: PetaKit5D resolves its own 100 counts).
DECON_RL_METHOD = "omw"
DECON_ITERATIONS = 2
DECON_BACKGROUND = None

# PROC-F12. The classic fingerprint (alpha, OTF threshold, hann bounds, damp)
# is what every registry row and `.opym_live.json` already recorded, so
# changing its format would make the whole archive look stale at the next
# backfill pass (hundreds of datasets re-deconvolved on the GPUs). The full
# fingerprint (edge erosion, RL method, iterations, background, interpolation
# method, PSF size and mtime appended) is therefore opt-in: pass `full=True`,
# or set this variable to 1, in the SAME process that writes and the one that
# compares fingerprints. Switching it on makes every existing row mismatch
# once; that migration is a decision for whoever turns it on.
FULL_FINGERPRINT_ENV = "OPYM_FULL_DECON_FINGERPRINT"

# Linear, not cubic (user decision 2026-09-24). Cubic makes PetaKit5D's
# deskewRotateFrame3D fall back to CPU imwarp: 13.6 s per 111-plane frame on
# 48 threads, and MATLAB has no gpuArray cubic. Linear takes its multithreaded
# mex path, 0.07 s per frame, which is what lets the live lane keep pace with
# acquisition. On real Cell_002 data the two agree to corr 0.9997 (median
# |diff| 1 count, peaks ~3% softer). Output made before the switch stays
# cubic; this is deliberately not part of `decon_params_fingerprint`, so it
# does not trigger reprocessing.
DSR_INTERP_METHOD = "linear"

# This microscope's detection-path pixel size. The stores' own NGFF metadata
# carries only placeholder scales, so it is never read from there.
XY_PIXEL_SIZE_UM = 0.136


def resolve_decon_psf() -> Path | None:
    """The PSF deconvolution should run with, or None for deskew-only.

    Read from the `OPYM_DECON_PSF` environment variable rather than threaded
    through as an argument: the backfill fans datasets out across a process
    pool, and the stream receiver is a separate service; an env var reaches
    every one of them without changing any signature. Unset means no decon
    (`DSR_nodecon`).
    """
    raw = os.environ.get("OPYM_DECON_PSF", "").strip()
    if not raw:
        return None
    psf = Path(raw).expanduser()
    if not psf.is_file():
        raise FileNotFoundError(
            f"OPYM_DECON_PSF points at {psf}, which is not a file. Refusing to "
            "fall back to deskew-only silently -- unset it to run without decon."
        )
    return psf.resolve()


def dsr_dir_name_for(psf: Path | None) -> str:
    """Output directory name for a DSR result, keyed on whether decon ran.

    Deconvolved output goes to a different directory than deskew-only output
    so the two can coexist, and enabling decon never overwrites the existing
    no-decon archive. The bare name `DSR` is not used: the PSF-tuning
    harnesses already write unrelated output under it.
    """
    return "DSR_decon" if psf else "DSR_nodecon"


def full_fingerprint_enabled() -> bool:
    """True when `OPYM_FULL_DECON_FINGERPRINT` is set to a truthy value."""
    return os.environ.get(FULL_FINGERPRINT_ENV, "").strip().lower() in (
        "1",
        "true",
        "yes",
        "on",
    )


def psf_stamp(psf: str | Path | None) -> str:
    """``<size>-<mtime seconds>`` of a PSF file, or ``?`` if it cannot be
    stat-ed. A PSF edited in place (same path) changes this; the path alone
    cannot show that."""
    if not psf:
        return "?"
    try:
        st = Path(psf).stat()
    except OSError:
        return "?"
    return f"{st.st_size}-{int(st.st_mtime)}"


def _num_str(value, like: float | int) -> str:
    """Render ``value`` with the type of the constant ``like`` ('?' if None):
    a ticket stores 2.0 where the constant is the int 2."""
    if value is None:
        return "?"
    as_like = type(like)(value)
    return str(as_like) if float(value) == as_like else str(value)


def _full_suffix(
    edge_erosion, rl_method, iterations, background, interp_method, psf_stamp_str
) -> str:
    bg = "x" if background is None else _num_str(background, 100.0)
    return (
        f"_e{_num_str(edge_erosion, DECON_EDGE_EROSION)}"
        f"_r{rl_method if rl_method else '?'}"
        f"_i{_num_str(iterations, DECON_ITERATIONS)}"
        f"_b{bg}"
        f"_m{interp_method if interp_method else '?'}"
        f"_p{psf_stamp_str}"
    )


def decon_params_fingerprint(
    psf: str | Path | None = None, *, full: bool | None = None
) -> str:
    """A short, deterministic fingerprint of the decon knobs in effect,
    recorded per dataset so a parameter retune (not just a PSF swap) is
    visible to the backfill's provenance check.

    Default: the classic four-knob string (see `FULL_FINGERPRINT_ENV` for why
    it is unchanged). ``full=True`` (or the env variable) appends edge
    erosion, RL method, iterations, background, interpolation method and the
    PSF's size and mtime (`psf_stamp` of ``psf``, else of ``OPYM_DECON_PSF``).

    With a per-channel PSF map (`OPYM_DECON_PSF_MAP`, opym.psf_map) the string
    ends in `_s<sig>`, the map's content signature; with no map nothing is
    appended, so the string is exactly what it always was.
    """
    base = (
        f"a{DECON_WIENER_ALPHA}_o{DECON_OTF_CUM_THRESH}_"
        f"h{DECON_HANN_WIN_BOUNDS[0]}-{DECON_HANN_WIN_BOUNDS[1]}_d{DECON_DAMP_FACTOR}"
    )
    if not (full_fingerprint_enabled() if full is None else full):
        return _with_map_suffix(base, psf_map_signature())
    if psf is None:
        try:
            psf = resolve_decon_psf()
        except FileNotFoundError:
            psf = None
    return _with_map_suffix(
        base
        + _full_suffix(
            DECON_EDGE_EROSION,
            DECON_RL_METHOD,
            DECON_ITERATIONS,
            DECON_BACKGROUND,
            DSR_INTERP_METHOD,
            psf_stamp(psf),
        ),
        psf_map_signature(),
    )


def _with_map_suffix(fingerprint: str, sig: str | None) -> str:
    """``fingerprint`` + `_s<sig>` when a PSF map is in effect, else unchanged."""
    return fingerprint if not sig else f"{fingerprint}_s{sig}"


def ticket_decon_fingerprint(params: dict, *, full: bool | None = None) -> str | None:
    """`decon_params_fingerprint`'s format, computed from a submitted ticket's
    `parameters` instead of the current settings -- i.e. what a finished
    ticket's output was actually made with. None for a deskew-only ticket.

    Each value is rendered with the type of its constant above, so a ticket
    made with the current settings fingerprints identically: the ticket
    stores `damp_factor` as 2.0 (`petakit._apply_omw_params` casts to float)
    where the constant is the int 2. A knob the ticket doesn't carry at all
    (tickets from before it was set explicitly) renders as `?`, which can
    never match a real fingerprint.

    With ``full`` (see `decon_params_fingerprint`) the extra knobs come from
    the ticket too; the PSF stamp is the ``psf_stamp`` the ticket recorded at
    submission (the file may have changed since), `?` for older tickets.

    A ticket made under a PSF map carries `psf_map_sig` and renders `_s<sig>`
    last, as `decon_params_fingerprint` does; a ticket without it renders as
    it always did.
    """
    if not params.get("run_decon") and not params.get("psf_path"):
        return None

    hann = params.get("hann_win_bounds")
    lo, hi = DECON_HANN_WIN_BOUNDS
    if hann and len(hann) == 2:
        hann_str = f"{type(lo)(hann[0])}-{type(hi)(hann[1])}"
    else:
        hann_str = "?"
    alpha = _num_str(params.get("wiener_alpha"), DECON_WIENER_ALPHA)
    otf = _num_str(params.get("otf_cum_thresh"), DECON_OTF_CUM_THRESH)
    damp = _num_str(params.get("damp_factor"), DECON_DAMP_FACTOR)
    base = f"a{alpha}_o{otf}_h{hann_str}_d{damp}"
    sig = params.get("psf_map_sig")
    if not (full_fingerprint_enabled() if full is None else full):
        return _with_map_suffix(base, sig)
    return _with_map_suffix(
        base
        + _full_suffix(
            params.get("edge_erosion"),
            params.get("rl_method"),
            params.get("decon_iter"),
            params.get("background"),
            params.get("interp_method"),
            params.get("psf_stamp") or "?",
        ),
        sig,
    )


def deskew_decon_kwargs(psf: Path | None) -> dict:
    """Keyword arguments shared by `opym.petakit.submit_remote_deskew_job` and
    `submit_live_frames_job`. The decon knobs are ignored by a deskew-only
    (`psf=None`) deskew ticket."""
    return {
        "xy_pixel_size": XY_PIXEL_SIZE_UM,
        "dsr_dir_name": dsr_dir_name_for(psf),
        "interp_method": DSR_INTERP_METHOD,
        "wiener_alpha": DECON_WIENER_ALPHA,
        "otf_cum_thresh": DECON_OTF_CUM_THRESH,
        "hann_win_bounds": DECON_HANN_WIN_BOUNDS,
        "damp_factor": DECON_DAMP_FACTOR,
        "edge_erosion": DECON_EDGE_EROSION,
        # Without this the ticket carries gpu_decon:false and PetaKit5D runs the
        # RL iterations on CPU while both cards sit idle.
        "gpu_decon": True,
    }
