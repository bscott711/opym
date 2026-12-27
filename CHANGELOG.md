# Changelog

All notable changes to `opym` are recorded here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project
follows [Semantic Versioning](https://semver.org/) (pre-1.0: minor releases may
change behaviour).

## [Unreleased]

The 2026-11 run that made opym the source of truth for the contracts other repos had copied by hand (PRs #79 to #89). Consumers
now `import opym...` and pin it by SHA; the mirrors are deleted. No version bump and no tag yet.

### Added
- `opym.align` and `opym-align show|export`: the manual channel-alignment tool moved into opym; replaces the channelaligner repository. Sidecar contract (`opym.align.sidecar`), store reader, shift, aligned-copy export, widget state and the napari dock (`opym.align.widget`: `attach`, `show_layers`; needs napari and qtpy in the same environment, see the README) live here; `opym.register` imports the sidecar and store from it and keeps re-exporting its old names. GUI tests run through `tests/run_gui_tests.sh` (private Xvfb, software GL). Known gap, kept visible as a strict `xfail`: opym's estimator gates accept two unrelated sparse-puncta channels. See the README "Channel registration".
- `opym.register` and `opym-register`: automatic camera-to-camera channel registration of a processed store (a (z, y, x) shift per moving channel by 3-D coarse-to-fine phase cross-correlation (the fine level correlates the residual after a whole-voxel pre-shift; one level gets an extra residual pass), the background the median of the nonzero voxels plus 3 robust sd of them (fill-aware: a deskew zero fill does not set it, and a dim pair in a shared fill with a Gaussian background no longer reads 0; not guaranteed for a quantised (MAD 0) or skewed low-count background, see the README Limits), with a reliability gate that includes coarse/fine agreement), written as the channelaligner schema-1 `<stem>.align.json` sidecar (`method: "phase_xcorr"`; a manual sidecar is never overwritten without `--force`); golden sidecar in `opym.testing.align`; both modules are in the light base.
- `opym-register` on a GPU: the estimate runs in torch on CUDA (`opym._register_torch`, the same math, parity-tested against numpy; `--backend auto|numpy|torch`, `--device`, env `OPYM_REGISTER_BACKEND`; `auto` falls back to numpy and says why) and the volume read is chunk-parallel. `--json` prints one strict JSON object (stores, channels, the sidecar `record`, backend, timings, sidecar status) so a service without numpy or torch can run `python -m opym.register STORE --json` as a subprocess; the command picks the GPU with the most free memory through nvidia-smi when `CUDA_VISIBLE_DEVICES` is unset (and uses numpy, with no CUDA context made, when the installed torch has no kernels for that GPU). The GPU footprint is the torch reserved peak (`gpu_peak_mb`, about 44 to 51 bytes per fine-level voxel) plus the CUDA context; a CUDA out-of-memory error redoes the store on numpy. See the README "Channel registration".
- Light base (#80, [ADR 0001](docs/adr/0001-light-base.md)): the install depends on numpy only; extras `stream`, `server`
  (everything the processing server runs, plus the previously undeclared `scipy`), `viewer`, `all`, `dev`. `opym` and
  `opym.stream` import lazily, so `import opym` works without the viewer stack (BF-12) and the contract modules import in
  ChimeraX, pvpython and the rig PC. `tests/test_light_base.py` enforces it in a numpy-only venv.
- Console scripts `opym-backfill-send`, `opym-stream-watch`, `opym-receive`, `opym-receive-backfill`, `opym-serve` and
  `opym-live-trace` are declared here (#83); bioimaging keeps only `opym-backfill` and `opym-storage-triage`.
- `opym.display` (#82): the sqrt 8-bit rule (`to_8bit_sqrt`, `sqrt_decode`, `sqrt_colormap_controls`, `DisplayEncoding`), the
  linear shift ChimeraX uses (`to_8bit_linear`) and the channel palette with the legacy `FF3D3D` red remapped to magenta in
  `normalize_color`, so old stores are read correctly without rewriting them.
- `opym.store` (#82): layout-3 names, zarr-free attrs and progress readers, `voxel_size_um`, `time_interval_s`,
  `channel_colors`; `frame_count` (#84); output path names and helpers `VIEWER_DIR`, `DSR_STORE_SUFFIX`, `MIP_MOVIES_DIR`,
  `ALIGNED_STORE_SUFFIX`, `dsr_store_name`, `viewer_store_path`, `mip_movies_dir`, `aligned_store_name`, `is_aligned_store` (#85); `leaf_for_store`, the inverse of `viewer_store_path`
  (viewer store path back to its dataset leaf, undoing the output mirror), replacing the copies in opym-dashboard and bioimaging.
- `opym.stream.live_status` (#82): the live pointer, status and buffer names and the heartbeat/staleness rule.
- `opym.registry.RegistryReader` and `connect_ro` (#81): the one read-only registry reader (dashboard and viewer logic), with the
  key codec and the status vocabulary; `opym.stream.backfill_runs` run-record readers; `opym.metadata.zarr_fallback_z_step`.
- `opym.stream.protocol` (#83): wire constants, the typed headers the rig used, and `frame_epoch_s`; session-end reason
  constants (#84); `opym.stream.outcome` health record readers and `bfill` settle/lock constants (#84).
- `opym.timeline` (#81, #85): zarr-free time readers, `times_from_arrays`, `record_from_arrays`, `time_record`, `combine_stores`,
  public `known_time` and a `reader=` hook on `read_raw_times` / `from_raw_stores` / `resolve_times`, so a consumer with its own
  array reader (ChimeraX, the rig's blosc-compressed `t`) no longer needs the private `_known`.
- Read-only readers for opym-dashboard: `opym.supervisor_status` (new light module; `read_supervisor_status` returns the queue depths, each server's state and the file's age, or "not reporting" with a reason when `supervisor_status.json` is missing, unreadable, invalid or older than `STALE_S`; the supervisor now writes the file from the same `ServerStatus` / `SupervisorStatus` dataclasses, bytes unchanged) and, in `opym.stream.live_status`, `read_qc_latest`, `read_qc_tail`, `QCVerdict`, `QC_VERDICTS`, `QC_DIR` and `qc_dir_for_leaf` for CORE's live QC output (`qc_latest.json`, `live_qc.jsonl`). QC records carry no wall-clock time, so `QCVerdict.time` is the mtime of `qc_latest.json`.
- `opym.once_roll_status` (new light module): `read_once_roll_status` returns the once roll's counts, volumes, byte totals, workers and file age from bioimaging's `once_roll/status.json` as frozen dataclasses, or "not reporting" with a reason (`missing`, `unreadable`, `invalid`, `stale`). It shares its read and age rules with `opym.supervisor_status` (private `opym._status_file`); both now treat a file dated more than 5 s in the future as `invalid`. It also returns the skipped datasets per label and reason (`skipped_reasons`) and the two counts waiting on a person (`tiff_unlabelled`, `tiff_not_keyed`), None without a usable map.
- `opym.testing` (#81 to #84): golden vectors for the wire, display, store and reader contracts, imported by the consumers' tests.

### Changed
- A store the SSH backfill creates from an uncompressed rig `p0` (3 or more dimensions, no chunks already on Argus) is written with
  `rawmirror.RAW_COMPRESSOR` (Blosc zstd level 1) instead of the rig's `.zarray` verbatim; existing stores, other sender codecs and
  coordinate arrays are unchanged. Restart `opym-receive-backfill` to pick it up.
- The live stream's raw `p0` is compressed with Blosc zstd level 1 and byte shuffle (`rawmirror.RAW_COMPRESSOR`; ratio about 3,
  encode well above the live rate, read by PetaKit's mex unchanged). `t_epoch_s` and `z` are unchanged; a store that already
  exists keeps its codec. The SSH backfill no longer compares the pixel array's compressor (`_meta_apply`: Argus keeps its
  `.zarray`, tagged or marked store alike), so a Blosc stream copy is completed from the rig's uncompressed store instead of
  refused; any other difference is still a conflict, and stores backfill creates stayed uncompressed (see the next entry up). Restart `opym-receive` and
  `opym-receive-backfill` together: an older backfill receiver refuses a compressed stream copy.
- FRAME time (#83, ING-F1): the receiver takes the epoch from `timestamp` when it is epoch seconds, else from `acq_first_s`
  (logged once per session), else records no time and warns once per session; `rawmirror.write_epoch` refuses values outside
  the epoch window. The rig (pymmcore-gui #65) sends `timestamp = acq_first_s`. Existing stores keep relative time only.
- `opym.stream.backfill_client` is now the rig's sender (BF-02 fixed; tunnel and settings behind hooks), the one sender for
  everyone; pymmcore-gui keeps a thin wrapper (#83).
- Receiver hardening (#86): partial slab volumes are discarded at finalize (ING-F2); a catch-all per message and range checks on
  `t`, `c`, `frame_index`, slab bounds (ING-F3); the drain keeps a durable manifest, retries with backoff and reports failures,
  and SESSION_START checks `raw_root` is writable (ING-F4); names, `session_id` and `raw_root` are validated on both endpoints
  (ING-F5); each housekeeping step is guarded (LIVE-02).
- Backfill (#87): orphan reclaim sweeps partial outputs (BF-01); a refused metadata request leaves a finished store marked
  (BF-03); stray claims are reclaimed and restarts do not count as failures (BF-06); leftover MATLAB processes are killed before
  a relaunch (BF-07); the hang check and consolidations run off the supervisor tick (BF-08); a missing timepoint leaves a blank
  frame and the consolidation sidecar is kept while zarrs are missing (BF-09).
- Processing (#88): ticket files are written atomically (PROC-F3); `dz_psf` is read from the PSF and sent to MATLAB (PROC-F4,
  the `.m` files need an `opym-serve` restart); a complete processed store is not overwritten unless asked (PROC-F9);
  `parse_z_step(strict=True)` refuses to guess (PROC-F10); `clean_stale_output` (PROC-F11); a full decon fingerprint is opt-in
  with `OPYM_FULL_DECON_FINGERPRINT=1` (PROC-F12).
- Live lane (#89): a session that cannot dispatch after `ended` finalizes as failed (LIVE-01); drained raw stores are kept while
  live tickets need them (LIVE-04, ING-F8); the room check counts the view store and degrades to receiving without a live view
  (LIVE-05); a superseding session cancels the old archives (LIVE-06); tickets already queued or claimed are adopted after a
  resume (LIVE-09).
- Tests (#79): the conftest redirects `PETAKIT_JOBS_DIR`, `OPYM_LIVE_VIEW_ROOT`, `OPYM_STREAM_STAGE_ROOT` and the registry path
  into a per-session tmp dir and fails the session if one points at production; `_evict_views` keeps unfinished views (LIVE-07).
- Hygiene (this change): root strays removed, `Notebooks/OPM_Interactive_Petakit_Tuner.ipynb` moved to `Notebooks/legacy/`,
  `scripts/live_bench/stack.sh` finds CORE under `science/`, `PSFAverager` and `scripts/generate_synthetic_psfs.py` marked
  legacy, ruff import-order and whitespace findings fixed (E501 and format drift left), ruff `src` set so the pre-commit pin
  agrees with the current ruff.
- PROC-F2: `submit_remote_deskew_job` raises `ValueError` for a PSF (`psf_path`, `psf_paths`, a per-channel map) together with `zarr_input=True`. Decon would have run on the `zxy` y-mirror of the rot90 frame the PSF is measured in and the job still reported done. Stage the zarr as rot90 TIFFs (as the backfill does) or drop the PSF.
- PROC-F5: the fused `pipeline` route (`run_gpu_pipeline.m`) resamples the PSF to the scan step `z_step_um`, as the batch and live routes already did, instead of `z_step_um * sin(SkewAngle)`. Output change for that route (research scripts only): the golden `tests/fixtures/golden/synthetic_golden.npy` needs a refresh on a free GPU. Pinned by `tests/test_psf_resample_step.py`.

## [0.5.0] - 2026-11-05

The headline of this release is the **SSH backfill** (finished acquisitions moved from the acquisition PC to Argus, verified
byte for byte), **real per-volume acquisition times** carried into processed stores, the **sqrt 8-bit live view**, a more robust
stream receiver, and the **2026-11 code review** (`docs/review/2026-11-review.md`, `docs/ROADMAP.md`). Known open item: the rig
sends acquisition times as milliseconds since run start, so processed stores still lack real times (ROADMAP item 1).

### Added
- `opym-add-times` (`opym.add_times`): reads the raw stores' real times and writes them into processed stores that
  already exist (dry run by default; `--apply` first copies each changed `.zattrs` to `.zattrs.before-times`).
- SSH backfill (`opym.stream.bfill`, `backfill_receiver`, `backfill_client`; `docs/SSH_BACKFILL.md`): a separate
  receiver and sender that move finished OME-Zarr acquisitions from the acquisition PC to Argus, resumable, with
  per-volume SHA-256 verified by readback before a store is marked complete (`.opym_complete.json`). Never
  supersedes existing data, never writes into a store something else is writing, and holds writes while a live
  acquisition holds the lease. See the entries below for the later work.
- `decon_sweep_driver.m` (out-of-band decon trials) takes per-variant `psf_paths` (one PSF per channel), `stage_dir`,
  `edge_erosion`, `interp_method` and `pad_z`. `pad_z` mirror-pads the scan axis before decon and crops back before DSR, so the
  FFT does not wrap the slab faces and the DSR input shape equals production's. The production services do not use it.
- `StatusRegistry` counts consecutive failures per stage
  (`stage_status.consecutive_failures`, migrated in place), with
  `gave_up_datasets()` and `clear_gave_up()`, so the backfill can stop
  retrying stages that fail every time.
- SSH backfill, later work (`docs/SSH_BACKFILL.md`): the sender writes a run record before sending (plan, each store's result, a heartbeat every 60 s) and mirrors it to Argus (`<raw root>/.opym_backfill/runs/`, shown in opym-dashboard); `--resume`, a second try for refused stores, and `<run>_pc<N>_<channel>` names when the acquisition software reused a run name (#62). Every copy the live stream or Globus brought in is hashed on the PC and read back on Argus before it earns the completion marker; `--no-verify` skips it; a mismatch is refused and never overwritten (#64). One copy of everything: the stream's partial copies are completed in place and data already elsewhere under the raw roots is not sent again (#57, #60); single volumes the stream wrote as 4-D are checked pixel for pixel (#60, #67); probes compare one plane (`plane_probe`) (#61).
- Receiver heartbeat (`HEARTBEAT`, feature `heartbeat`): a client with a fresh heartbeat keeps its session open up to 60 minutes without new data; a `closed` reply tells a client its session was closed as idle so it stops resyncing; `CLIENT_LOG` (feature `client_log`) appends the rig's own stream log to `OPYM_STREAM_CLIENT_LOG_DIR`; every end carries a worded reason and remedy in `stream_status.json`, `.live_status.json` and `.opym_live.json` (#55).

### Changed
- Orientation is settled (2026-11-05): the canonical processed-store handedness is the rot90 one used by decon, the live lane, the measured PSF and the
  legacy TIFF cropper. `zarr_input=True` (`inputAxisOrder='zxy'`, a pure transpose) is its y-mirror and the backfill no longer uses it: deskew-only zarr
  datasets stage the same rot90 TIFFs as decon (bioimaging #39; docs and test in #76). Existing production output was already decon'd.
- `zarr` is pinned `<3` with a Python-version split (`>=2.18.7` on 3.11+, the 2.18.3 line on 3.10) so the lock does not pair it with numcodecs 0.16 (#54).
- Repositories now live under `~/projects/science/`; unit templates, scripts and docs follow. No behaviour change (#73).
- Docs: added `CLAUDE.md`, `docs/ROADMAP.md` and `docs/review/2026-11-review.md`; README, SSH backfill, protocol and live-view docs brought up to date with the code (2026-11 review).

### Fixed
- Processed stores kept a placeholder 1.0 s time axis (or one nominal interval for the whole run) and dropped the real
  per-volume acquisition times, so viewers could not show real elapsed time. The rig records every volume's time, and the
  stream receiver's raw mirror threw the FRAME `timestamp` away. Now the receiver writes it to the raw store
  (`t_epoch_s`, `rawmirror.write_epoch`), and both live lanes copy the raw stores' per-volume times (the rig's own `t`
  array in ms, or `t_epoch_s`) into the processed store (`opym.timeline`): root `.zattrs["opym_time"]` plus the real
  median interval on the time axis. Gapvd1_Stim_003, for one, runs at 7.50 s with ±0.4 s jitter, not 1.0 s. The legacy
  lane also passes the client's `t_interval_s` instead of 1.0.
- The square-root 8-bit view's ceiling (`vmax`) is fixed per channel and session by the first volume (2^k − 1 ≥ 2× its
  maximum, within [4095, 65535]; `DisplayEncoding.sqrt_for`) instead of 4095: deconvolved data passes 12 bits, and
  Gapvd1_Stim_002 (up to ~8000 counts) had 28% of its projection flattened at the fixed 12-bit ceiling. The server
  publishes the record with `link(2)`, so two servers can never encode by different ceilings, and the contrast slider
  reaches the channel's ceiling.
- naparym-live's 8-bit display no longer saturates. The 8-bit view buffers hold each count by its square root
  (`round(255·√(v/4095))`, `live_view.DisplayEncoding`, written by `run_live_zarr.m` through a LUT in
  `opymWriteLiveOutputs`) and the volume shader decodes them back to linear counts, so nothing below 4095 clips and
  contrast limits are in counts. It replaces a per-session right shift that flattened every count above
  `255 << shift` (7% of WT_Stim_001's projection). The default contrast top is now the 99.9th percentile of the
  Z-MIP rather than of all voxels. Sessions an older server started keep their recorded shift and still display
  correctly. `scripts/live_bench/sqrt8_compare.py` shows before | now | 16-bit side by side.
- `opym-serve` survives a reboot: the Matlab launch sources Lmod
  (`/etc/profile.d/modules.sh`) itself when `module` or `MODULEPATH` is
  missing. After the 2026-10-01 reboot every launch failed with
  "module: command not found" (rc 127) until a manual restart. rc 127 is
  now logged loudly and reported as `last_exit_code` / `launch_env_broken`
  in `supervisor_status.json`.
- Receiver: only new data counts as activity, so a client resending unACKed slabs no longer holds a session (and the live lease, and the backfill) open forever (#52). A live lane that cannot start (for example `OPYM_DECON_PSF` on an unmounted GPFS) no longer kills the receiver; the session continues without a live view (#53). Durations under two minutes read in seconds (#55).
- Discovery keeps walking below a folder that holds zarr stores, so acquisitions landed beside a store were no longer hidden (the dashboard showed nothing after 2026-10-14), and `mNG_488nm`-style channel labels group with their dataset (#51).
- A flat acquisition folder's output (decon_stage, viewer, ...) goes in place next to the raw data instead of the output mirror (#54).
- Backfill receiver: a copy cut off before its pixel array's metadata is finished instead of called a conflict (#65); a repeated metadata or commit request gets the first reply and cannot remove a finished store's marker (#66); a 3-D volume counts as held only when every chunk is on disk (#68); the same zarr JSON written with other spacing, the stream's pre-tag leftovers (`opym` key, `fill_value` 0.0 on `z`), a missing `_ARRAY_DIMENSIONS`, and the stream's zero-based `z` values are no longer conflicts; the acquisition's coordinate values replace the stream's after the pixel readback passes (#69-#72). Inventory finds a store's pixel array without walking its chunks (24 s to 1 ms) and counts chunks in parallel (#58, #59).

## [0.4.0] - 2026-09-30

The headline of this release is the **live lane**: a streamed acquisition is now
received, deconvolved, deskewed and shown in napari one timepoint at a time,
keeping pace with the microscope (about 0.6 s from the last plane of a
timepoint to its painted frame on the test stack). Everything else is the
supporting work: a real-time stream receiver, one processed OME-Zarr format,
a supervised two-GPU server pool, and a batch backfill that the live lane
hands off to.

Numbers in parentheses are pull requests. Work from July to mid-September 2026
predates the pull-request workflow in this repo (it was committed directly to
`main`, or merged in bulk by #5), so it is described by theme.

### Added

**Real-time stream receiver** (`opym.stream`)
- `opym-receive`: a ZeroMQ ROUTER server that takes frames from the
  acquisition PC and writes each channel straight into a raw OME-Zarr mirror
  store, so the backfill discovers a streamed dataset exactly like a transferred
  one. Sessions survive reconnects (DEALER identity plus `RESUME`/`ACK`), accept
  duplicate and out-of-order frames, and are confirmed at the end by a final
  `ended` ACK (#4, #5). Protocol spec: `docs/STREAMING_PROTOCOL.md`.
- `opym-stream-watch` and `opym.stream.client.StreamSender`: a portable
  (pure Python) sender, and a watcher that streams a local pymmcore MDA zarr
  store timepoint by timepoint (#5).
- Wire features an ACK advertises and a client may then use: `slabs` (send a
  volume as z-slabs while it is still being acquired) (#18), `blosc`
  (lz4+bitshuffle payloads, about 2.5x on camera frames) (#20), `links`
  (several parallel connections per session, past the single-SSH-tunnel
  bandwidth cap) and `resume` (re-open a session after a receiver restart)
  (#24).
- `PREPARE` message: the client announces a planned shape while the MDA is being
  set up, and the receiver warms a GPU server for it so the first timepoint
  costs what the others do (#32).
- `QC` message: live quality-control verdicts forwarded to clients that opt in
  (`accepts: ["qc"]`) (#10).
- Optional direct 10 GbE endpoint (`OPYM_STREAM_DIRECT_BIND`), refused unless an
  IP allowlist and a raw-root allowlist are both set (#18).
- Opt-in RAM-disk staging (`OPYM_STREAM_STAGE_ROOT`) with a background drain
  that copies each finished session to its final location and verifies it byte
  for byte before making it visible (#4). A free-space floor
  (`OPYM_STREAM_STAGE_FLOOR_GB`, default 20) evicts drained sessions early and
  holds frames back rather than filling the RAM disk; the receiver asks the
  client to resend as soon as there is room again (#33, #36).
- Paused runs: a client that cannot reach the receiver for longer than its
  buffer holds ends the session as `paused`, and the partial copy is not
  promoted to the final location (#24).
- `python -m opym.stream.linkbench`: a sink for benchmarking the links from the
  acquisition PC (#24).
- End-to-end latency tracing (`opym.stream.trace`) and the `opym-live-trace`
  report: per-hop p50/p95 from last plane acquired to frame painted (#17, #26,
  #34).

**Live lane** (per-timepoint decon + deskew, ahead of the backfill)
- Priority lanes (`opym.lanes`): a `queue_live/` claimed before the backfill
  `queue/`, a live lease that holds the backfill off while an acquisition is
  open, and preemption of a backfill server when live work has no GPU (#6).
- The live lane: each streamed timepoint is deconvolved and deskewed/rotated as
  soon as its frames land, with output bit-identical to the batch path (#7).
  Deconvolution and deskew settings now live in one place
  (`opym.decon_config`) shared by the live and batch paths, and deskew
  interpolation is linear (the CPU cubic path was 13.6 s per frame).
- One-format live pipeline (`OPYM_LIVE_FORMAT=zarr`): one ticket per
  (timepoint, channel) reads the raw OME-Zarr, deconvolves and deskews in memory
  and writes a processed OME-Zarr in bioformats2raw layout 3 (series 0: DSR
  pyramid, series 1: Z-MIP, with OME-XML). No intermediate TIFFs. Adds the
  `ome-types` dependency and MATLAB mex readers/writers for N-D zarr (#19).
- Session warm-up and a shared PSF cache, so the first timepoint is not slower
  than the rest (#20, #32).
- Live QC hooks (`OPYM_LIVE_QC=1`): raw-projection sidecars for the QC
  service, its verdicts forwarded to the client, and drawn in the viewer (#10).
- 8-bit view buffers written by the GPU server (`OPYM_LIVE_VIEW_BITS`, default
  8); the processed stores stay 16-bit (#37).

**`naparym-live` viewer** (`opym.live_view`)
- Follows a live acquisition in napari: a 3-D view that opens immediately,
  waits for a session instead of exiting, follows whichever session is newest,
  and shows single-timepoint snaps too (#9, #11, #12).
- Full resolution, read straight from memory-mapped view buffers on the RAM
  disk, with timepoints prefetched around the time slider and each channel
  shown as it lands (#22, #28, #29). 8-bit display by default (#37).
- Live QC overlay: each timepoint's cell box coloured by verdict (#10).
- Experimental GPU texture cache, off by default (`--vram-gb`) (#30).
- `build_parser()` / `open_viewer()` split so another host can reuse the viewer
  window (#41).

**GPU server pool and batch pipeline**
- A supervisor (`opym-serve`) that keeps each GPU's MATLAB server alive on its
  own: independent relaunch with exponential backoff, a dead server's ticket
  requeued (at most twice, then `failed/`), orphaned claims swept, hung servers
  detected and killed, and per-ticket timings written to `profiling/`. Live
  tickets that are claimed for more than 30 s are treated as hung and the ticket
  is requeued for the other GPU (#5, #33).
- Test stacks that run beside production: `PETAKIT_JOBS_DIR` and
  `OPYM_SERVE_SERVERS` isolate the queues and name the servers, and
  `scripts/live_bench` measures the live view end to end and injects faults
  (#26, #27, #31, #34, #35).
- Bulk backfill building blocks: recursive dataset discovery, a SQLite status
  registry with triage flags and expected/actual timepoint counts, ROI
  auto-detection, pre-cropped per-channel zarr acquisitions, and output
  mirroring when a raw directory is not writable (`OPYM_OUTPUT_MIRROR_ROOT`)
  (#5).
- Decon re-enabled in the deskew/decon job pipeline: OMW (Wiener-Butterworth)
  back-projector with `wiener_alpha`, `otf_cum_thresh`, `hann_win_bounds` and
  damp-factor controls, per-channel PSFs, edge erosion, and a provenance
  fingerprint that records which decon settings produced an output (#5).
- A `pipeline_batch` job type that amortises GPU-lock and dispatch cost across
  frames sharing a PSF, and a golden-reference regression test for the GPU
  pipeline.

### Changed

- Decon runs on FFT-friendly sizes: each axis is padded to a size whose prime
  factors are 2, 3, 5 or 7 (161 to 162 planes), then cropped back. Live and
  batch both pad; differences from unpadded output are at most 14 counts at a
  few voxels (#38).
- Session names: two streamed sessions can never share storage (#8). A name
  reused within one experiment folder now keeps the microscope's name: the
  earlier run is moved, not deleted, to `.superseded/` (which discovery skips)
  and forgotten in the registry, and only falls back to a `_001` suffix while
  that run may still be in use (#42). Staging is namespaced per destination
  folder.
- Session admission: a session is accepted when the RAM disk has room for
  itself plus the floor (previously twice its size), and one that is turned
  down is answered with the reason so the client can retry (#40).
- Channel 2 is magenta, not red, in OME-Zarr metadata (#23).
- Consolidated OME-Zarr stores are physically (T, C, Z, Y, X) on disk, not just
  labelled that way; `scripts/fix_ome_zarr_axes.py` migrates older stores.
- Default `rl_method` for decon jobs is `omw` (was `simple`).
- Live lane polling is tighter: servers poll the live queue every 20 ms while a
  live lease is held, the receiver pumps the lane every 100 ms, and
  `naparym-live` polls every 100 ms (#20).
- New dependencies: `pyzmq`, `msgpack` (stream), `ome-types>=0.6` (OME-XML), and
  a `zarr<3` pin.
- `opym-live-trace` times a timepoint by its last channel on screen and adds
  per-channel rows (#34).
- `docs/live-view-pipeline.md` walks one timepoint from camera to screen with
  measured timings and the reasons behind each choice (#25, #39).

### Fixed

- Deskew geometry for pre-cropped zarr datasets: they were deskewed with
  transposed axes and a default z step while reporting success. The input axis
  order is now `zxy` and the z step is read from each store's own `z`
  coordinate array.
- `rl_method='simple'` matched nothing in PetaKit5D's decon switch and wrote
  empty volumes. It is normalised to `simplified`, and unknown names raise. The
  standalone decon job type also never received its PSF.
- A `rmdirs` shim for a PetaKit5D typo that made decon re-runs fail when an
  eroded-mask directory already existed.
- Stream receiver: a final ACK is sent on `SESSION_END` (#4); reconnects with an
  existing identity were dropped about half the time until `ROUTER_HANDOVER`
  was set; a receiver restart mid-run no longer wedges the client or the live
  view (#24, #33); a single-timepoint live session named its staged file wrongly
  (#13); drained sessions are evicted by exactly one worker (#5).
- Two acquisitions were lost when they reused the name of an earlier test:
  the receiver reopened the test's store, rejected every frame, and the drain
  re-copied the stale test (#8).
- Live lane races and crashes found in the first production sessions: two
  servers building the same erosion mask, and a same-name re-run deleting
  another run's staged frames (#9); `naparym-live` failing on a store that did
  not exist yet (#14), and showing blank or stale data for newly written
  timepoints (#15, #16).
- Tickets are claimed with one `rename(2)`. MATLAB's `movefile` lost the
  winner's claim in 7 of 150 contested claims (#21).
- A killed backfill ticket's half-written outputs are swept before it is
  requeued (#35).
- Backfill and GPU pipeline: stalled workers on large single-timepoint
  reference projections, empty working-directory detection, uncompressed
  (`compressor: null`) zarr reads, discovery that wrongly required
  `MDA_settings.yaml`, a stale master file after re-discovery, a fire-and-forget
  GPFS copy that could truncate output, and the watchdog counting orphaned
  `.active_` tickets as new work. MATLAB launch failures back off instead of
  hot-looping.
- The GPU tests ran the shared PetaKit5D functions instead of opym's `patches/`
  that the servers use; the MATLAB engine now resolves the patched copies (#38).

## Before 0.4.0

`opym` began in September 2025 as a Python package for cropping and
deskewing dual-camera OPM data: interactive ROI selection in a notebook, a
command-line interface for batch cropping, and job tickets for PetaKit5D
(#1). Through mid-2026 it grew PSF extraction and averaging tools, optional
deconvolution, a MATLAB PetaKit5D job server with GPU support, galvo-scan
deskew defaults (60 degree sheet angle), and OME-Zarr consolidation. Version
0.3.0 (July 2026) closed with the unified GPU pipeline decon/DSR fix (#2).
