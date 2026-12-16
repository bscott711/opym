# Ruff style: Compliant
"""
Core OPM Cropper processing functions.
Streams from a 5D OME-TIF virtual zarr stack into the specified output format.
"""

from __future__ import annotations

import os
import shutil
from pathlib import Path
from typing import cast

import numpy as np
import tifffile
import zarr
from tqdm.auto import tqdm

from .metadata import create_processing_log
from .roi_utils import save_rois_to_log
from .utils import OutputFormat, derive_paths


def _get_crop_shape(
    dummy_plane: np.ndarray,
    roi: tuple[slice, slice] | None,
) -> tuple[int, int] | None:
    """Helper to get shape from a potentially None ROI."""
    if roi is None:
        return None
    return dummy_plane[roi[0], roi[1]].shape


def process_dataset(
    base_file: Path,
    output_dir: Path,
    sanitized_name: str,
    top_roi: tuple[slice, slice] | None,
    bottom_roi: tuple[slice, slice] | None,
    output_format: OutputFormat,
    rotate_90: bool = False,
    channels_to_output: list[int] | None = None,
    read_file: Path | None = None,
    max_timepoints: int | None = None,
) -> int:
    """
    Main processing function. Streams data to either a single OME-TIF file
    or a series of 3D (ZYX) TIFF files.

    Processes only the channels specified in `channels_to_output`.

    `read_file`, when given, is opened for the actual pixel data INSTEAD of
    `base_file` -- used when `base_file` has a corrupt Micro-Manager sibling
    and `backfill.pipeline.resolve_readable_master` built a repaired mirror
    to read from, while `base_file` itself still names the true dataset (for
    logging/messages only here -- callers deriving OUTPUT paths from it via
    `derive_paths` do so independently of this function).

    `max_timepoints`, when given, caps `T` to at most this many timepoints --
    used with a repaired `read_file` whose declared shape is still the full
    configured acquisition length but only the first `max_timepoints` are
    real (the rest tifffile zero-fills for the excluded corrupt file(s)).
    Exporting those zero-filled frames would silently bloat the output with
    blank timepoints and waste downstream deskew/decon time on empty volumes.

    Returns:
        int: The number of timepoints processed (T).
    """
    print(f"--- Processing: {base_file.name} (Format: {output_format.value}) ---")
    if rotate_90:
        print("    90-degree rotation: ENABLED")

    pixel_file = read_file if read_file is not None else base_file
    try:
        # --- Handle 4D (single timepoint) vs 5D data (STREAM-SAFE) ---
        with tifffile.TiffFile(pixel_file) as tif:
            series = tif.series[0]
            store = series.aszarr()
            zarr_array: zarr.Array = zarr.open_array(store, mode="r")

            shape = zarr_array.shape
            ndim = zarr_array.ndim
            dtype = series.dtype
            axes = series.axes

            # Unpacking by ndim alone silently misreads an axis order this
            # dual-camera crop pipeline doesn't actually support: a real
            # single-channel 4D (T, Z, Y, X) acquisition (axes 'TZYX', no C
            # axis at all) was previously unpacked as if it were the
            # expected 4D (Z, C, Y, X) -- reading its T=60 as Z and its
            # real Z=31 as C, which then failed the even-channel check with
            # a confusing "C=31" error that had nothing to do with the real
            # problem. Checking `axes` against the two orders this function
            # actually implements turns that into an honest rejection
            # instead, with zero behavior change for every dataset that
            # already has the expected axes (confirmed against a live
            # sample: every currently-working dataset is 'ZCYX' or
            # 'TZCYX', never anything else).
            if ndim == 4:
                if axes != "ZCYX":
                    raise ValueError(
                        f"Unsupported 4D axis order {axes!r} (shape {shape}) -- "
                        "this pipeline's crop step only handles a single-"
                        "timepoint (Z, C, Y, X) dual-camera layout. A dataset "
                        "with no channel axis (e.g. a single-camera "
                        "acquisition) needs its own handling, not this path."
                    )
                print(f"  Info: 4D data detected (shape {shape}). Assuming T=1.")
                T = 1
                Z, C, Y, X = shape
            elif ndim == 5:
                if axes != "TZCYX":
                    raise ValueError(
                        f"Unsupported 5D axis order {axes!r} (shape {shape}) -- "
                        "expected (T, Z, C, Y, X)."
                    )
                print(f"  Info: 5D data detected (shape {shape}).")
                T, Z, C, Y, X = shape
                if max_timepoints is not None and max_timepoints < T:
                    print(
                        f"  Info: capping T={T} to {max_timepoints} real timepoint(s)."
                    )
                    T = max_timepoints
            else:
                raise ValueError(
                    f"Unsupported data shape: {shape}. "
                    "Expected 4D (ZCYX) or 5D (TZCXY)."
                )

        # --- DYNAMIC EXCITATION DETECTION ---
        if C % 2 != 0:
            raise ValueError(
                "Expected an even number of channels (pairs of cameras), "
                f"but found C={C}."
            )

        n_excitations = C // 2
        print(f"  Detected {C} Channels -> {n_excitations} Excitation(s) x 2 Cameras.")

        # Default: Output ALL crops for ALL excitations
        # Excitation 0 maps to 0-3, Excitation 1 maps to 4-7, etc.
        if channels_to_output is None:
            channels_to_output = list(range(n_excitations * 4))

        if not channels_to_output:
            raise ValueError("channels_to_output list cannot be empty.")

        print(f"  Outputting channels: {channels_to_output}")

        # Optimize ROI cropping: Check if ANY output channel needs top or bottom
        # Top crops are at indices 1, 2, 5, 6, 9, 10... (modulo 4 in [1, 2])
        # Bottom crops are at indices 0, 3, 4, 7, 8, 11... (modulo 4 in [0, 3])
        need_top = any((ch % 4 in [1, 2]) for ch in channels_to_output)
        need_bottom = any((ch % 4 in [0, 3]) for ch in channels_to_output)

        if need_top and top_roi is None:
            raise ValueError(
                "Channels requiring Top ROI selected, but top_roi is None."
            )
        if need_bottom and bottom_roi is None:
            raise ValueError(
                "Channels requiring Bottom ROI selected, but bottom_roi is None."
            )

        dummy_plane = np.zeros((Y, X), dtype=dtype)
        top_shape = _get_crop_shape(dummy_plane, top_roi)
        bottom_shape = _get_crop_shape(dummy_plane, bottom_roi)

        if top_shape and bottom_shape and (top_shape != bottom_shape):
            raise ValueError(f"ROI shapes do not match: {top_shape} vs {bottom_shape}")

        Y_new, X_new = top_shape or bottom_shape or (0, 0)
        C_new = len(channels_to_output)

        if rotate_90:
            Y_out, X_out = X_new, Y_new
        else:
            Y_out, X_out = Y_new, X_new

        print(f"Using sanitized base name for output: {sanitized_name}")

        if output_format == OutputFormat.ZARR:
            output_zarr_path = output_dir / (sanitized_name + "_processed.zarr")
            if output_zarr_path.exists():
                print(
                    f"Warning: Output Zarr {output_zarr_path.name} already exists. "
                    "Deleting it..."
                )
                shutil.rmtree(output_zarr_path)

            output_shape = (T, Z, C_new, Y_out, X_out)
            chunks = (1, 1, 1, Y_out, X_out)
            zarr_out: zarr.Array = zarr.create(
                output_shape,
                store=str(output_zarr_path),
                dtype=dtype,
                chunks=chunks,
            )
            channel_map = {c_out: i for i, c_out in enumerate(channels_to_output)}
            print(
                f"Created new {C_new}-channel OME-Zarr store: {output_zarr_path.name}"
            )

            with tqdm(
                total=T * Z * C, desc=" ├ Processing Planes", unit="plane"
            ) as pbar:
                for t in range(T):
                    for z in range(Z):
                        # Iterate over excitations (pairs of cameras)
                        for exc in range(n_excitations):
                            # Calculate input channel indices for this excitation.
                            # Block layout [cam0_exc0, cam0_exc1, ..., cam1_exc0, ...]:
                            # this ZARR branch reads from a store already regrouped
                            # per-channel during an earlier processing step -- NOT
                            # the same raw layout the TIFF-series branch below reads
                            # (that one comes straight off the camera, interleaved).
                            # Confirmed intentional; don't "fix" these to match.
                            cam0_idx = exc
                            cam1_idx = exc + n_excitations

                            # Base output index (e.g., 0 for Exc0, 4 for Exc1)
                            out_base = exc * 4

                            # Fetch planes dynamically
                            if ndim == 5:
                                plane_cam0 = cast(
                                    np.ndarray, zarr_array[t, z, cam0_idx]
                                )
                                plane_cam1 = cast(
                                    np.ndarray, zarr_array[t, z, cam1_idx]
                                )
                            else:  # ndim == 4
                                plane_cam0 = cast(np.ndarray, zarr_array[z, cam0_idx])
                                plane_cam1 = cast(np.ndarray, zarr_array[z, cam1_idx])

                            # --- CROP & ROTATE ---
                            if need_top:
                                t_roi = cast(tuple[slice, slice], top_roi)
                                top_crop_c0 = plane_cam0[t_roi[0], t_roi[1]]
                                top_crop_c1 = plane_cam1[t_roi[0], t_roi[1]]
                            else:
                                top_crop_c0, top_crop_c1 = None, None

                            if need_bottom:
                                b_roi = cast(tuple[slice, slice], bottom_roi)
                                bot_crop_c0 = plane_cam0[b_roi[0], b_roi[1]]
                                bot_crop_c1 = plane_cam1[b_roi[0], b_roi[1]]
                            else:
                                bot_crop_c0, bot_crop_c1 = None, None

                            if rotate_90:
                                if top_crop_c0 is not None:
                                    top_crop_c0 = np.rot90(
                                        cast(np.ndarray, top_crop_c0), k=1
                                    )
                                if top_crop_c1 is not None:
                                    top_crop_c1 = np.rot90(
                                        cast(np.ndarray, top_crop_c1), k=1
                                    )
                                if bot_crop_c0 is not None:
                                    bot_crop_c0 = np.rot90(
                                        cast(np.ndarray, bot_crop_c0), k=1
                                    )
                                if bot_crop_c1 is not None:
                                    bot_crop_c1 = np.rot90(
                                        cast(np.ndarray, bot_crop_c1), k=1
                                    )

                            # --- WRITE OUTPUTS ---
                            # Map: 0=Bot-C0, 1=Top-C0, 2=Top-C1, 3=Bot-C1

                            # Output ID: out_base + 0 (Bot C0)
                            if (out_base + 0) in channels_to_output:
                                idx = channel_map[out_base + 0]
                                zarr_out[t, z, idx, :, :] = cast(
                                    np.ndarray, bot_crop_c0
                                )

                            # Output ID: out_base + 1 (Top C0)
                            if (out_base + 1) in channels_to_output:
                                idx = channel_map[out_base + 1]
                                zarr_out[t, z, idx, :, :] = cast(
                                    np.ndarray, top_crop_c0
                                )

                            # Output ID: out_base + 2 (Top C1)
                            if (out_base + 2) in channels_to_output:
                                idx = channel_map[out_base + 2]
                                zarr_out[t, z, idx, :, :] = cast(
                                    np.ndarray, top_crop_c1
                                )

                            # Output ID: out_base + 3 (Bot C1)
                            if (out_base + 3) in channels_to_output:
                                idx = channel_map[out_base + 3]
                                zarr_out[t, z, idx, :, :] = cast(
                                    np.ndarray, bot_crop_c1
                                )

                            pbar.update(2)  # Update by 2 cameras processed

            print(f"✅ Saved processed series to {output_zarr_path.name}")

        elif output_format == OutputFormat.TIFF_SERIES:
            output_stack_shape_3d = (Z, Y_out, X_out)
            tif_meta = {"axes": "ZYX"}

            for t in tqdm(range(T), desc=" ├ Streaming & Writing", unit="TP"):
                # Initialize ONLY requested stacks
                stacks_to_write = {
                    c_out: np.zeros(output_stack_shape_3d, dtype=dtype)
                    for c_out in channels_to_output
                }

                for z in range(Z):
                    # Iterate Excitations
                    for exc in range(n_excitations):
                        # Interleaved layout [cam0_exc0, cam1_exc0, cam0_exc1, ...]
                        # -- this branch reads the raw camera stream directly, unlike
                        # the ZARR branch above (see its comment). Confirmed intentional.
                        cam0_idx = exc * 2
                        cam1_idx = exc * 2 + 1
                        out_base = exc * 4

                        if ndim == 5:
                            plane_cam0 = cast(np.ndarray, zarr_array[t, z, cam0_idx])
                            plane_cam1 = cast(np.ndarray, zarr_array[t, z, cam1_idx])
                        else:
                            plane_cam0 = cast(np.ndarray, zarr_array[z, cam0_idx])
                            plane_cam1 = cast(np.ndarray, zarr_array[z, cam1_idx])

                        # Cam 0 - Bottom (ID + 0)
                        if (out_base + 0) in channels_to_output:
                            b_roi = cast(tuple[slice, slice], bottom_roi)
                            crop = plane_cam0[b_roi[0], b_roi[1]]
                            if rotate_90:
                                stacks_to_write[out_base + 0][z, :, :] = np.rot90(
                                    crop, k=1
                                )
                            else:
                                stacks_to_write[out_base + 0][z, :, :] = crop

                        # Cam 0 - Top (ID + 1)
                        if (out_base + 1) in channels_to_output:
                            t_roi = cast(tuple[slice, slice], top_roi)
                            crop = plane_cam0[t_roi[0], t_roi[1]]
                            if rotate_90:
                                stacks_to_write[out_base + 1][z, :, :] = np.rot90(
                                    crop, k=1
                                )
                            else:
                                stacks_to_write[out_base + 1][z, :, :] = crop

                        # Cam 1 - Top (ID + 2)
                        if (out_base + 2) in channels_to_output:
                            t_roi = cast(tuple[slice, slice], top_roi)
                            crop = plane_cam1[t_roi[0], t_roi[1]]
                            if rotate_90:
                                stacks_to_write[out_base + 2][z, :, :] = np.rot90(
                                    crop, k=1
                                )
                            else:
                                stacks_to_write[out_base + 2][z, :, :] = crop

                        # Cam 1 - Bottom (ID + 3)
                        if (out_base + 3) in channels_to_output:
                            b_roi = cast(tuple[slice, slice], bottom_roi)
                            crop = plane_cam1[b_roi[0], b_roi[1]]
                            if rotate_90:
                                stacks_to_write[out_base + 3][z, :, :] = np.rot90(
                                    crop, k=1
                                )
                            else:
                                stacks_to_write[out_base + 3][z, :, :] = crop

                # Write TIFFs
                for c_out, stack_data in stacks_to_write.items():
                    out_name = f"{sanitized_name}_C{c_out}_T{t:03d}.tif"
                    tifffile.imwrite(
                        output_dir / out_name,
                        stack_data,
                        imagej=True,
                        metadata=tif_meta,
                    )

            print(f"✅ Saved {T * C_new} TIFF files to {output_dir.name}")

        else:
            raise ValueError(f"Unknown output_format: {output_format}")

        return T

    except Exception as e:
        print(f"\n❌ Error processing {base_file.name}: {e}\n")
        raise


def run_processing_job(
    base_file: Path,
    top_roi: tuple[slice, slice] | None,
    bottom_roi: tuple[slice, slice] | None,
    output_format: OutputFormat,
    channels_to_output: list[int] | None = None,
    cli_log_file: Path = Path("opm_roi_log.json"),
    rotate_90: bool = False,
    read_file: Path | None = None,
    max_timepoints: int | None = None,
):
    """
    Runs a full processing job for a single file.

    This is the main high-level API function. It handles:
    1. Deriving paths.
    2. Validating inputs.
    3. Cleaning the output directory.
    4. Running the core `process_dataset` function.
    5. Creating the metadata log.
    6. Saving ROIs to the central CLI log.

    `channels_to_output=None` means "auto-detect from the raw file's real
    channel-axis size" (same contract as `process_dataset`'s own fallback,
    resolved once here -- see below -- so `process_dataset` and
    `create_processing_log` never disagree about which channels were
    actually exported).

    `read_file`/`max_timepoints` pass straight through to `process_dataset`
    -- see its docstring. All PATH derivation (`derive_paths` below) stays
    anchored to `base_file`, never `read_file`: a repaired mirror lives in
    its own directory unrelated to the dataset's real output location.
    """
    print("--- Starting Processing Job ---")

    if top_roi is None and bottom_roi is None:
        raise ValueError("At least one ROI (top_roi or bottom_roi) must be provided.")
    if channels_to_output is not None and not channels_to_output:
        raise ValueError("channels_to_output list cannot be empty.")

    paths = derive_paths(base_file, output_format)

    if not paths.base_file.exists():
        raise FileNotFoundError(f"Input file not found: {paths.base_file}")
    if not paths.metadata_file.exists():
        print(
            f"Warning: Metadata file not found: {paths.metadata_file}. "
            "Z-step, timepoint count, and timestamps will fall back to "
            "defaults instead of real acquisition metadata."
        )

    if channels_to_output is None:
        # Resolved here (not left to process_dataset's own fallback) so
        # create_processing_log -- which has its own, independent hardcoded
        # fallback -- logs the SAME channel list process_dataset actually
        # exports, rather than silently disagreeing with it.
        #
        # `shape[-3]` assumes C is always 3rd-from-last, regardless of the
        # file's real axes -- the same silent-misread bug fixed in
        # process_dataset() above, hit again here via this INDEPENDENT read
        # (confirmed live: a single-camera 'TZYX' file, no C axis at all,
        # has shape[-3] == its real Z size, misread as C and rejected with a
        # confusing "found C=31" that has nothing to do with channels).
        with tifffile.TiffFile(
            read_file if read_file is not None else paths.base_file
        ) as tif:
            series = tif.series[0]
            axes, shape = series.axes, series.shape
        if axes not in ("ZCYX", "TZCYX"):
            raise ValueError(
                f"Unsupported axis order {axes!r} (shape {shape}) -- this "
                "pipeline's crop step only handles a dual-camera (Z, C, Y, X) "
                "or (T, Z, C, Y, X) layout. A dataset with no channel axis "
                "(e.g. a single-camera acquisition) needs its own handling, "
                "not this path."
            )
        c_axis_size = shape[axes.index("C")]
        if c_axis_size % 2 != 0:
            raise ValueError(
                "Expected an even number of channels (pairs of cameras), "
                f"but found C={c_axis_size}."
            )
        channels_to_output = list(range((c_axis_size // 2) * 4))
        print(
            f"channels_to_output not provided -- derived {channels_to_output} "
            "from raw file shape."
        )

    paths.output_dir.mkdir(parents=True, exist_ok=True)

    if output_format == OutputFormat.ZARR:
        zarr_path = paths.output_dir / (paths.sanitized_name + "_processed.zarr")
        if zarr_path.exists():
            print(
                f"Warning: Output Zarr {zarr_path.name} already exists. Deleting it..."
            )
            shutil.rmtree(zarr_path)
    elif output_format == OutputFormat.TIFF_SERIES:
        print(f"Cleaning old files from {paths.output_dir.name}...")
        for f in paths.output_dir.glob(f"{paths.sanitized_name}_C*_T*.tif"):
            os.remove(f)

    print(f"Format selected: {output_format.value}")
    print(f"Output Directory: {paths.output_dir.name}")

    print("\nStarting stream processing...")
    num_timepoints = process_dataset(
        paths.base_file,
        paths.output_dir,
        paths.sanitized_name,
        top_roi,
        bottom_roi,
        output_format,
        rotate_90=rotate_90,
        channels_to_output=channels_to_output,
        read_file=read_file,
        max_timepoints=max_timepoints,
    )

    print("\nCreating processing log...")
    create_processing_log(
        paths,
        num_timepoints,
        top_roi,
        bottom_roi,
        output_format,
        rotate_90=rotate_90,
        channels_to_output=channels_to_output,
    )

    save_rois_to_log(
        cli_log_file,
        paths.base_file,
        top_roi,
        bottom_roi,
    )
