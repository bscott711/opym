# Ruff style: Compliant
"""
Handles Micro-Manager metadata parsing and processing log generation.
"""

from __future__ import annotations

import json
import os
import sys
from collections.abc import Mapping, Sequence
from datetime import datetime
from pathlib import Path
from typing import Any, overload

from .utils import DerivedPaths, OutputFormat

# --- Z-step defaults: the one place they are named (microns) ------------------
# Neither value is measured; both are the long-standing defaults, unchanged.
# LEGACY: `parse_z_step`'s default when a legacy OME-TIF acquisition's
# AcqSettings.txt carries no step (and what `batch.py` falls back to).
LEGACY_DEFAULT_Z_STEP_UM = 1.0
# GUESSED: the fallback for zarr-precropped / streamed acquisitions whose store has
# no `z` coordinate array. A guess that is wrong for every dataset in the corpus
# (they are 0.1 or 0.5), so the backfill refuses it unless asked (below).
GUESSED_Z_STEP_UM = 0.3
# The backfill's own override, by name: use this step when a store has no `z` array
# but the real step is known (e.g. from sibling acquisitions in the session).
ZARR_DEFAULT_Z_STEP_ENV = "OPYM_ZARR_DEFAULT_Z_STEP"
# Accept GUESSED_Z_STEP_UM knowingly, rather than defer the dataset.
ZARR_ALLOW_DEFAULT_Z_STEP_ENV = "OPYM_ZARR_ALLOW_DEFAULT_Z_STEP"


def zarr_fallback_z_step(
    environ: Mapping[str, str] | None = None, *, fallback: float | None = None
) -> float | None:
    """The z step to use when a zarr store has no measured one, per the environment.

    Exactly bioimaging's rule: a non-empty ``OPYM_ZARR_DEFAULT_Z_STEP`` wins
    (``float()`` of it; garbage raises ValueError, as it always did); else any
    non-empty ``OPYM_ZARR_ALLOW_DEFAULT_Z_STEP`` (even "0") means
    `GUESSED_Z_STEP_UM`; else ``fallback``. The backfill passes the default
    ``fallback=None`` -- "refuse to guess, defer the dataset"; the stream client
    passes ``fallback=GUESSED_Z_STEP_UM`` because a live session cannot wait.
    """
    env = os.environ if environ is None else environ
    explicit = env.get(ZARR_DEFAULT_Z_STEP_ENV)
    if explicit:
        return float(explicit)
    if env.get(ZARR_ALLOW_DEFAULT_Z_STEP_ENV):
        return GUESSED_Z_STEP_UM
    return fallback


def _get_spim_settings(metadata_file: Path) -> dict[str, Any]:
    """
    Helper to parse the 'AcqSettings.txt' file, which is assumed
    to be a sibling of the metadata file.
    """
    acq_settings_file = metadata_file.parent / "AcqSettings.txt"
    if not acq_settings_file.exists():
        print(
            f"Warning: AcqSettings.txt not found at {acq_settings_file}",
            file=sys.stderr,
        )
        return {}

    try:
        # Open with 'latin-1' encoding to handle special characters
        with acq_settings_file.open("r", encoding="latin-1") as f:
            return json.load(f)
    except Exception as e:
        print(
            f"Warning: Could not parse AcqSettings.txt: {e}",
            file=sys.stderr,
        )
        return {}


class ZStepUnknown(ValueError):
    """The acquisition's z step could not be read and the caller asked not to
    guess (`parse_z_step(strict=True)`; PROC-F10)."""


def parse_z_step(
    metadata_file: Path,
    default_z_step: float = LEGACY_DEFAULT_Z_STEP_UM,
    *,
    strict: bool = False,
) -> float:
    """
    Parses the 'AcqSettings.txt' file to extract the Z-step size.

    Args:
        metadata_file: Path to the '_metadata.txt' file.
        default_z_step: A fallback value if parsing fails.
        strict: Refuse to guess, as the zarr path does (`zarr_fallback_z_step`
            with no fallback defers the dataset): raise `ZStepUnknown` when
            AcqSettings.txt is missing, unreadable, or has no step, instead
            of returning ``default_z_step``. Default False keeps every
            existing caller's behaviour (a silent default; PROC-F10 is the
            legacy TIFF backfill falling back to 0.3 um when the file is
            missing, which a wrong guess turns into a mis-sheared volume).

    Returns:
        The Z-step size in microns.
    """
    print("Parsing Z-step from AcqSettings.txt...")
    try:
        spim_settings = _get_spim_settings(metadata_file)

        # --- FIX: Use 'stepSizeUm' (capital U) from AcqSettings.txt ---
        z_step = spim_settings.get("stepSizeUm", spim_settings.get("zStep_um"))

        if z_step is not None:
            print(f"  Found Z-step: {z_step} µm")
            return float(z_step)

        print(
            "Warning: Could not find 'stepSizeUm' or 'zStep_um' in AcqSettings.txt.",
            file=sys.stderr,
        )
    except Exception as e:
        if strict:
            acq = metadata_file.parent / "AcqSettings.txt"
            raise ZStepUnknown(f"Could not read the z step from {acq}: {e}") from e
        print(
            f"CRITICAL: Error parsing Z-step: {e}. Using default.",
            file=sys.stderr,
        )

    if strict:
        acq = metadata_file.parent / "AcqSettings.txt"
        raise ZStepUnknown(
            f"No z step ('stepSizeUm' or 'zStep_um') in {acq}; refusing to guess "
            "one. Pass the real step, or call parse_z_step without strict=True "
            "to accept a default."
        )
    print(f"  Using default Z-step: {default_z_step} µm")
    return default_z_step


def parse_expected_timepoints(metadata_file: Path, default: int = 1) -> int:
    """Reads the acquisition's *configured* timepoint count from
    AcqSettings.txt (`numTimepoints`, gated by `useTimepoints`) -- compared
    against the raw file's own *actual* timepoint count (from its array
    shape), this flags incomplete/aborted acquisitions (see
    `backfill/pipeline.py`'s triage step in the bioimaging repo).
    """
    spim_settings = _get_spim_settings(metadata_file)
    if not spim_settings.get("useTimepoints", False):
        return 1
    n = spim_settings.get("numTimepoints")
    try:
        return int(n) if n else default
    except (TypeError, ValueError):
        return default


def parse_mda_settings(mda_settings_file: Path) -> dict[str, Any]:
    """Reads a pymmcore/useq-schema `MDA_settings.yaml` sidecar -- the newer
    acquisition writer's counterpart to the legacy `AcqSettings.txt`, sitting
    alongside per-channel pre-cropped `*.ome.zarr` stores instead of a single
    raw OME-TIF (see `opym.discovery.KIND_ZARR_PRECROPPED`).
    """
    # lazy: only this reader needs pyyaml (the [server] extra)
    import yaml  # type: ignore[import-untyped]

    try:
        with mda_settings_file.open("r", encoding="utf-8") as f:
            return yaml.safe_load(f) or {}
    except Exception as e:
        print(f"Warning: Could not parse {mda_settings_file}: {e}", file=sys.stderr)
        return {}


def parse_zarr_z_step(
    mda_settings_file: Path, default_z_step: float = GUESSED_Z_STEP_UM
) -> float:
    """Reads `z_plan.step` (microns) from `MDA_settings.yaml`."""
    z_plan = parse_mda_settings(mda_settings_file).get("z_plan") or {}
    step = z_plan.get("step")
    try:
        return float(step) if step is not None else default_z_step
    except (TypeError, ValueError):
        return default_z_step


def parse_zarr_expected_timepoints(mda_settings_file: Path, default: int = 1) -> int:
    """Reads the configured timepoint count from `MDA_settings.yaml`'s
    `time_plan` block, if present -- mirrors `parse_expected_timepoints`'s
    role for the legacy AcqSettings.txt format. useq-schema's `time_plan`
    key for loop count hasn't been confirmed against a real multi-timepoint
    example yet (every acquisition seen so far is single-timepoint, no
    `time_plan` block at all), so this checks a couple of plausible key
    names defensively and falls back to 1 (no time_plan == single timepoint)
    rather than guessing wrong.
    """
    time_plan = parse_mda_settings(mda_settings_file).get("time_plan")
    if not time_plan:
        return 1
    loops = time_plan.get("loops", time_plan.get("num_timepoints"))
    try:
        return int(loops) if loops else default
    except (TypeError, ValueError):
        return default


# Microns. Real stores measure a spread of ~1e-15 um across their whole z
# range, so anything near this tolerance is a genuinely ragged axis.
_Z_STEP_UNIFORMITY_TOL = 1e-3


def parse_zarr_z_step_from_store(store: Path) -> float | None:
    """Z step (microns) from a pymmcore MDA zarr store's own `z` coordinate
    array -- the only real geometry this acquisition writer records.

    `<store>/z` is a tiny 1-D float64 array of per-plane galvo positions in
    microns (`units: "um"` in its `.zattrs`): e.g. 301 planes spanning
    -15..+15 um -> 0.1 um, or 61 planes over the same range -> 0.5 um. The
    step genuinely differs between acquisitions, so it has to be read per
    dataset rather than defaulted.

    Deliberately NOT taken from the OME-NGFF `coordinateTransformations`
    scale: every store this writer produces carries the placeholder
    `[1, 1, 1, 1]` there (and `pixel_size_um: 0.0` in `frame_meta`), so
    trusting it would silently yield a 1 um step.

    Returns None rather than a guess when the array is missing, too short,
    non-positive or unevenly spaced, so the caller falls back explicitly.
    """
    # Local import: keeps numpy/zarr off the import path of the lightweight
    # metadata callers (CLI, log writers) that never touch a zarr store.
    try:
        import numpy as np
        import zarr
    except ImportError as e:  # pragma: no cover - both are hard deps
        print(f"Warning: cannot read z coordinates from {store}: {e}", file=sys.stderr)
        return None

    try:
        z = np.asarray(zarr.open(str(store), mode="r")["z"])
    except Exception as e:
        print(
            f"Warning: no readable 'z' coordinate array in {store}: {e}",
            file=sys.stderr,
        )
        return None

    if z.ndim != 1 or z.size < 2:
        print(
            f"Warning: 'z' in {store} is not a usable coordinate array "
            f"(shape {z.shape})",
            file=sys.stderr,
        )
        return None

    steps = np.diff(z)
    # Round off float64 accumulation noise (a true 0.1 um step averages to
    # 0.09999999999999964) so the value stays legible in the ticket and in
    # PetaKit5D's parameters.json. 1e-6 um is a picometre -- far below any
    # step a galvo is ever commanded to, so this is lossless in practice.
    step = round(float(steps.mean()), 6)
    if step <= 0:
        print(
            f"Warning: non-positive z step ({step}) from {store}",
            file=sys.stderr,
        )
        return None
    if float(abs(steps - step).max()) > _Z_STEP_UNIFORMITY_TOL:
        print(
            f"Warning: non-uniform z spacing in {store} "
            f"({step:.6f} +/- {float(steps.std()):.6f} um); ignoring",
            file=sys.stderr,
        )
        return None
    return step


def resolve_zarr_z_step(
    stores: Sequence[Path],
    mda_settings_file: Path,
    default_z_step: float | None = GUESSED_Z_STEP_UM,
) -> tuple[float | None, str]:
    """Z step for a zarr-precropped dataset, plus where it came from.

    Ordered by trustworthiness: the store's own `z` coordinate array, then
    the `MDA_settings.yaml` sidecar (which this acquisition writer does not
    currently produce), then `default_z_step`.

    Pass `default_z_step=None` to refuse to guess: the result is then
    `(None, "unmeasured")` and the caller can defer the dataset instead of
    deskewing it at a made-up scale. A silently-defaulted step is exactly
    how every zarr dataset came to be deskewed at 0.3 um when the truth was
    0.1 or 0.5 -- once it reaches the ticket a wrong value is
    indistinguishable from a right one.

    The source is returned so the caller can log it.
    """
    for store in stores:
        step = parse_zarr_z_step_from_store(store)
        if step is not None:
            return step, f"{store.name}/z"

    # -1.0 sentinel: tells "the sidecar really said a value" apart from
    # "the sidecar is absent", which a plain default cannot express.
    from_sidecar = parse_zarr_z_step(mda_settings_file, default_z_step=-1.0)
    if from_sidecar > 0:
        return from_sidecar, mda_settings_file.name

    if default_z_step is None:
        return None, "unmeasured"
    return default_z_step, f"default ({default_z_step} um -- NOT measured)"


def parse_timestamps(metadata_file: Path, num_timepoints: int) -> list[float]:
    """
    Parses the Micro-Manager metadata file to extract the
    elapsed time for the start of each timepoint (Z-stack).
    """
    print(f"Parsing timestamps from {metadata_file.name}...")
    timestamps_sec = []

    # Get timepoint interval from AcqSettings.txt
    spim_settings = _get_spim_settings(metadata_file)
    backup_interval_sec = spim_settings.get("timepointInterval", 6.0)

    try:
        # Open the metadata file for FrameKey data
        with metadata_file.open("r", encoding="latin-1") as f:
            metadata = json.load(f)

        for t in range(num_timepoints):
            # Key is "FrameKey-T-Z-C". We want the start of each
            # Z-stack, so we use Z=0 and C=0.
            frame_key = f"FrameKey-{t}-0-0"
            frame_data = metadata.get(frame_key)

            if frame_data and "ElapsedTime-ms" in frame_data:
                ms = frame_data["ElapsedTime-ms"]
                timestamps_sec.append(ms / 1000.0)
            else:
                # Fallback if key is missing
                print(
                    f"Warning: Could not find metadata for {frame_key}. "
                    "Using calculated time.",
                    file=sys.stderr,
                )
                timestamps_sec.append(t * backup_interval_sec)

        print(f"Successfully parsed {len(timestamps_sec)} timestamps.")

    except Exception as e:
        print(
            f"CRITICAL: Could not parse {metadata_file.name}: {e}. "
            "Using calculated times.",
            file=sys.stderr,
        )
        timestamps_sec = [(t * backup_interval_sec) for t in range(num_timepoints)]

    return timestamps_sec


@overload
def _format_slice(s: slice) -> tuple[int | None, int | None]: ...


@overload
def _format_slice(s: None) -> None: ...


def _format_slice(s: slice | None) -> tuple[int | None, int | None] | None:
    """Helper to format slice objects for JSON serialization."""
    if s is None:
        return None
    return (s.start, s.stop)


def create_processing_log(
    paths: DerivedPaths,
    num_timepoints: int,
    top_roi: tuple[slice, slice] | None,
    bottom_roi: tuple[slice, slice] | None,
    output_format: OutputFormat,
    rotate_90: bool = False,
    channels_to_output: list[int] | None = None,
):
    """Writes a JSON log file with all processing parameters."""

    metadata_available = paths.metadata_file.exists()
    timestamps = parse_timestamps(paths.metadata_file, num_timepoints)

    if channels_to_output is None:
        channels_to_output = [0, 1, 2, 3]  # Default fallback

    notes = (
        f"Cropped {len(channels_to_output)} channels: {channels_to_output}. "
        f"Output format: {output_format.value}"
    )

    log_data = {
        "processing_version": "3.1-selective-channel",
        "processing_date": datetime.now().isoformat(),
        "channels_exported": channels_to_output,
        "timestamps_source": "parsed_metadata"
        if metadata_available
        else "synthesized_no_metadata_file",
        "rotate_90_degrees": rotate_90,
        "source_base_file": str(paths.base_file),
        "source_metadata_file": str(paths.metadata_file),
        "rois": {
            "top_roi": (
                (_format_slice(top_roi[0]), _format_slice(top_roi[1]))
                if top_roi
                else None
            ),
            "bottom_roi": (
                (_format_slice(bottom_roi[0]), _format_slice(bottom_roi[1]))
                if bottom_roi
                else None
            ),
        },
        "notes": notes,
        "timestamps_sec": timestamps,
    }

    try:
        with paths.output_log.open("w") as f:
            json.dump(log_data, f, indent=4)
        print(f"✅ Successfully wrote processing log to {paths.output_log.name}")
    except Exception as e:
        print(f"Error writing log file: {e}", file=sys.stderr)
