# OPM Processing Package (`opym`)

`opym` is a Python package for processing dual-camera OPM (Oblique Plane
Microscopy) data. It crops and splits the two camera views, submits deskew /
rotate and (optionally) deconvolution jobs to PetaKit5D running on GPUs, and can
receive an acquisition **as it is being recorded**, process it one timepoint at a
time, and show it live in napari.

It has four parts:

1. **Interactive notebook and CLI:** pick ROIs on a maximum-intensity projection,
   then crop and split one file or a whole directory (`opym`).
2. **GPU job pipeline:** a supervised pool of MATLAB PetaKit5D servers, one per
   GPU, fed from a ticket queue (`opym-serve`). Live work goes ahead of batch work.
3. **Streaming and the live lane:** a receiver for frames streamed from the
   acquisition PC, per-timepoint decon + deskew/rotate, a processed OME-Zarr
   store, and a live viewer (`opym-receive`, `naparym-live`).
4. **SSH backfill:** move finished OME-Zarr acquisitions from the acquisition PC
   to Argus, verified by readback (`opym-backfill-send`, `opym-receive-backfill`).

Release notes are in [CHANGELOG.md](CHANGELOG.md).

## Installation

This package is managed with `uv` and `pyproject.toml`. It needs Python 3.10 or
newer.

1. Clone the repository:

    ```bash
    git clone https://github.com/bscott711/opym.git
    cd opym
    ```

2. Create and activate a virtual environment:

    ```bash
    python -m venv .venv
    source .venv/bin/activate
    ```

3. Install the package in editable mode with the extras you need:

    ```bash
    uv pip install -e ".[server,viewer]"
    ```

The base install depends on numpy only ([ADR 0001](docs/adr/0001-light-base.md)), so the contract modules below import in any
runtime. Everything else is an extra:

| Extra | Adds | For |
|---|---|---|
| `stream` | msgpack, pyzmq, zarr (below 3), numcodecs | stream and backfill clients and senders (the rig) |
| `server` | tifffile, zarr, numcodecs, tqdm, scikit-image, scikit-learn, scipy, PyPetaKit5D, imagecodecs, pyyaml, pyzmq, msgpack, ome-types | what the processing server runs: `opym-receive`, `opym-receive-backfill`, `opym-serve` (installed by bioimaging as `opym[server]`) |
| `viewer` | ipywidgets, matplotlib, ipyfilechooser, ipython | the Jupyter viewers and the ROI notebook |
| `all` | `server` + `viewer` | |
| `dev` | bandit, mypy, pre-commit, pytest, ruff | tests and lint |

A missing heavy dependency fails where it is first used, not at `import opym`. The interactive ROI selector in Workflow 1 also
needs the `ipympl` backend, which no extra installs.

**Using opym from another repo.** Consumers import opym instead of copying its contracts and pin it by commit:

```toml
dependencies = ["opym"]
[tool.uv.sources]
opym = { git = "https://github.com/bscott711/opym", rev = "<sha>" }
```

(`opym @ git+https://github.com/bscott711/opym@<sha>` where the build backend allows direct references.) Runtimes that must
not change their shared numpy (the shared ChimeraX, `pvpython`, the argus-desktop runtime) install it with `--no-deps`, for
example `chimerax -m pip install --no-deps "opym @ git+https://github.com/bscott711/opym@<sha>"`; argus-desktop's runtime
does this as a second step after its hashed sync. bioimaging is the exception: it runs the server, so it keeps the editable
`../opym_local` path and declares `opym[server]`. Changing a contract means a new opym commit and a bump of each consumer's
pin; the list of what a module owns and who imports it is under "Contract modules" below.

The GPU pipeline additionally needs MATLAB with the PetaKit5D source on a machine
with NVIDIA GPUs (the supervisor starts MATLAB with
`module load matlab/R2024b`), and `naparym-live` needs napari with a Qt backend;
neither is installed by this package.

## Command-line tools

| Command | Entry point | What it does |
|---|---|---|
| `opym` | `opym.cli:main` | Crop and split OME-TIFFs (see Workflow 2). |
| `opym-receive` | `opym.stream.receiver:main` | Receive a frame stream from the acquisition PC. |
| `opym-serve` | `opym.local_gpu_worker:main` | Supervise the PetaKit5D GPU servers. |
| `naparym-live` | `opym.live_view:main` | Follow a live acquisition in napari. |
| `opym-live-trace` | `opym.stream.trace_report:main` | Where each timepoint spent its time, per hop. |
| `opym-stream-watch` | `opym.stream.client:main` | Stream a local zarr store (acquisition-PC side). |
| `opym-add-times` | `opym.add_times:main` | Write real per-volume acquisition times into existing processed stores (dry run unless `--apply`). |
| `opym-recompress-raw` | `opym.recompress.cli:main` | Recompress the uncompressed `p0` of existing raw zarr stores in place, verified per chunk (dry run unless `--apply`). See docs/RAW_RECOMPRESS.md. |
| `opym-align` | `opym.align.cli:main` | Manual channel alignment: `show STORE` opens napari with the alignment dock (needs napari and qtpy in the same environment: argus-desktop's napari runtime has them, and `tests/run_gui_tests.sh` builds such an env), `export STORE` writes the aligned copy from the saved sidecar (see "Channel registration"). |
| `opym-register` | `opym.register:main` | Estimate the camera-to-camera shift of a processed store's channels and write it as the `<stem>.align.json` sidecar (dry run unless `--apply`; see "Channel registration"). |
| `opym-receive-backfill` | `opym.stream.backfill_receiver:main` | Receive finished OME-Zarr acquisitions from the acquisition PC over SSH, verified by readback (see [docs/SSH_BACKFILL.md](docs/SSH_BACKFILL.md)). |
| `opym-backfill-send` | `opym.stream.backfill_client:main` | Send finished acquisitions to `opym-receive-backfill`. This is the one sender; the rig runs it through a thin wrapper in pymmcore-gui. |

This package declares all of these commands (`pyproject.toml`, `[project.scripts]`). bioimaging, which installs `opym` as a
dependency, declares only its own `opym-backfill` (the bulk backfill driver) and `opym-storage-triage`. Each command needs the
extra that goes with it: `stream` for the senders and clients, `server` for the receivers and the GPU worker. Every command
can also be run from a plain checkout as `python -m <module>`, for example `python -m opym.stream.receiver`.

In-place recompression of existing raw zarr stores: [docs/RAW_RECOMPRESS.md](docs/RAW_RECOMPRESS.md).

## Contract modules

These modules are the single home of the formats other repos read. Each imports with numpy only (enforced by
`tests/test_light_base.py`; `opym.stream.protocol` and `opym.stream.bfill` need `stream` only to pack or unpack a message).
Golden vectors for them are in `opym.testing`, which the consumers' tests import.

| Module | Owns | Imported by |
|---|---|---|
| `opym.stream.protocol` | wire message types, framing, ports, idle-close text, session-end reasons, typed headers, `frame_epoch_s` | pymmcore-gui (rig sender), opym-dashboard |
| `opym.stream.bfill`, `bfill_run` | backfill wire messages, completion marker, lock and settle constants, run vocabulary | pymmcore-gui, bioimaging |
| `opym.stream.backfill_client` | THE backfill sender | pymmcore-gui (wrapper) |
| `opym.stream.backfill_runs` | backfill run-record readers, action and result vocabulary | opym-dashboard |
| `opym.stream.outcome` | per-session outcome record and `stream_health.json` readers | opym-dashboard |
| `opym.stream.live_status` | live pointer, status and view-buffer names, heartbeat and staleness rule; the live QC output: `QC_DIR`, `qc_dir_for_leaf`, the verdict vocabulary `QC_VERDICTS`, and the read-only readers `read_qc_latest` (latest verdict of `qc_latest.json`) and `read_qc_tail` (last N verdicts of `live_qc.jsonl`, read from the end), both returning the frozen `QCVerdict` (the records are written by CORE's `celldet.liveqc`) | opym-dashboard, CORE |
| `opym.stream.qcproj` | raw-projection sidecar for the live QC | CORE |
| `opym.registry` | the registry schema and writer, `RegistryReader` / `connect_ro`, stage and status vocabulary, key codec | opym-dashboard, opym-viewer, CORE, bioimaging |
| `opym.timeline` | acquisition times: zarr-free readers, relative-time rules, the `opym_time` record, the `reader=` hook | cell-cinema, opym-dashboard, bioimaging |
| `opym.store` | layout-3 names and attrs readers, progress, voxel size, frame count, output path names and helpers, `leaf_for_store` (viewer store path back to its dataset leaf), the once lane's marker `ONCE_MARKER` and `once_product` (a finished once product's record, else None; golden once store in `opym.testing.store`) | opym-dashboard, CORE, bioimaging, argus-desktop, pymmcore-gui |
| `opym.display` | the sqrt 8-bit rule and its decode, the linear shift (ChimeraX), the channel palette and the legacy `FF3D3D` remap | naparym-live, opym-viewer, argus-desktop, chimerax-ngff, cell-cinema |
| `opym.ome_zarr_writer` | the processed-store writer, `downsample2`, `mip_stacks` | CORE, bioimaging, `opym.align.export` (`downsample2`) |
| `opym.metadata` | MDA settings and the one z-step reader (`parse_z_step`, `zarr_fallback_z_step`) | bioimaging |
| `opym.utils` | `resolve_output_base`, rot90 orientation for DSR and decon | opym-dashboard, opym-viewer, bioimaging |
| `opym.lanes` | jobs directory, live lease and backfill admission constants | naparym-live, bioimaging, CORE, opym-dashboard |
| `opym.supervisor_status` | the fields of `supervisor_status.json` (`ServerStatus`, `SupervisorStatus`: the one definition the supervisor in `opym.local_gpu_worker` writes from) and the read-only reader `read_supervisor_status`: queue depths, each server's state, the file's age, or "not reporting" with a reason (`missing`, `unreadable`, `invalid`, `stale`; `STALE_S` = 30 s by default; a file dated in the future is `invalid`) | opym-dashboard |
| `opym.once_roll_status` | read-only reader `read_once_roll_status` of the once roll's `status.json` (written by bioimaging `backfill/once_roll.py`, which owns the format): dataset counts per label and state (`counts`, `counts_by_state`), volumes done, left and per minute, byte totals, the workers and the file's age, or "not reporting" with the same reasons as `opym.supervisor_status` (`STALE_S` = 300 s by default); a number the file does not hold is None; the skipped datasets per label and reason (`skipped_reasons`) and the two counts waiting on a person (`tiff_unlabelled`, `tiff_not_keyed`) are returned, None without a usable map; the per-dataset map is not returned | opym-dashboard |
| `opym.decon_config` | decon parameters, fingerprint, voxel constants | bioimaging, CORE |
| `opym.psf_map` | the per-channel PSF map (`OPYM_DECON_PSF_MAP`): excitation-nm resolution of a channel label to its PSF, load-time checks, the content signature the decon fingerprint appends | bioimaging (via `opym.decon_config`) |
| `opym.dealias_lane`, `dealias_tiff` | the once lane (`run_once_prod`, its record); its read-only OME-TIFF (MMStack) raw input `open_tiff_raw`: the crop and channel map from the directory PetaKit read, the z step from `AcqSettings.txt` only, a timepoint only when all its planes are on disk | bioimaging (once roll) |
| `opym.align`, `opym.register`, `opym.testing.align` | the alignment sidecar `<stem>.align.json` (schema 1: `opym.align.sidecar`), the store reader, shift, export, widget state and the napari dock (`opym.align.*`, `opym-align`), and the automatic estimator behind the sidecar (`opym.register`); golden sidecar in `opym.testing.align` | argus-desktop (sidecar and napari widget), chimerax-ngff, opym-dashboard (read the sidecar) |

Heavier modules (`opym.stream.receiver`, `local_gpu_worker`, `petakit`, `discovery`, `live_view`) need the `server` extra
or, for `live_view`, `stream`; bioimaging imports `petakit`, `discovery` and `stream.live`, and naparym-live and opym-viewer
import `opym.live_view`.

## Workflow 1: Interactive ROI Selection (Jupyter)

This is the recommended starting point for any new dataset. Use the included
notebook to find the correct cropping coordinates.

1. Start Jupyter Lab:

    ```bash
    jupyter lab
    ```

2. Open the `OPM_Cropping_Refactored.ipynb` notebook (in `Notebooks/`). The
   interactive ROI selector needs the `ipympl` Matplotlib backend:
   `uv pip install ipympl`.

3. **Cell 0 & 1:** Select your base OME-TIF file (e.g., `..._Pos0.ome.tif`) and run
   the cells to generate a Max Intensity Projection (MIP).

4. **Cell 2:** Run to open the interactive ROI selector.
    * Draw a box for the **Top ROI (C=0)**.
    * Click-and-drag near the center of the **Bottom ROI (C=1)**. The box size
      will be matched automatically.

5. **Cell 3 & 4:** Run to trigger the auto-alignment, which fine-tunes the Bottom
   ROI position based on phase cross-correlation. The final aligned ROIs will be
   displayed.

6. **Cell 5:** Saves your selected ROIs to the central `opm_roi_log.json` file in
   your project directory. This file is used by the CLI for batch processing.

7. **Cell 6:** Submits the cropping job for this file to the GPU job queue and
   saves a settings sidecar (`petakit_settings.json`) in the output folder. This
   needs `opym-serve` running.

8. **Cell 7:** Submits the deskew and (optionally) deconvolution job.

9. **Cells 8-10:** Load the result and open the single-channel or composite
   viewer.

10. **Cell 11:** Batch-processes other files using the sidecar from an earlier run
    as the "gold standard" settings template.

## Workflow 2: CLI Batch Processing

Once you have saved your ROIs to the `opm_roi_log.json` file, you can use the
`opym` CLI to process all other files in your dataset (e.g., `..._Pos1.ome.tif`,
`..._Pos2.ome.tif`, etc.).

### Examples

**Process all files using the log:**

This is the most common use case. The command finds every `*.ome.tif` file in the
input directory and takes its ROIs from the matching entry (by file name) in
`opm_roi_log.json`. Files with no entry are skipped.

```bash
opym \
    --input-dir /path/to/my/dataset \
    --format ZARR \
    --roi-from-log opm_roi_log.json
```

**Process a single file with explicit ROIs:**

```bash
opym \
    --input-file /path/to/my/dataset/my_file_Pos0.ome.tif \
    --format TIFF_SERIES_SPLIT_C \
    --top-roi "431:708,557:1671" \
    --bottom-roi "1582:1859,531:1645"
```

CLI options:

```text
opym [OPTIONS] [input_pos]

  input_pos                     Positional input file (alternative to --input-file).
  --input-file PATH             A single 5D OME-TIF file to process.
  --input-dir PATH              A directory of 5D OME-TIF files (requires --roi-from-log).
  --top-roi TEXT                Top ROI as "y_start:y_stop,x_start:x_stop".
  --bottom-roi TEXT             Bottom ROI as "y_start:y_stop,x_start:x_stop".
  --roi-from-log PATH           JSON log file containing ROIs (e.g. opm_roi_log.json).
  -f, --format [ZARR|TIFF_SERIES_SPLIT_C]
                                Output format. TIFF_SERIES_SPLIT_C is required for
                                pypetakit5d. [default: TIFF_SERIES_SPLIT_C]
  --rotate                      Rotate the cropped ROIs 90 degrees counter-clockwise.
  -c, --channels CH [CH ...]    Output channels to save. [default: 0 1 2 3]
  --debug                       Enable deep profiling in MATLAB workers.
  -h, --help                    Show this message and exit.
```

Provide one input (`--input-file`/positional file, or `--input-dir`) and ROIs from
either `--roi-from-log` or `--top-roi`/`--bottom-roi`.

## Streaming an acquisition and the live lane

`opym.stream` bridges an acquisition PC to the GPUs. The acquisition-side client
sends each channel's volume over ZeroMQ, in slabs, while the volume is still being
acquired. Volumes are compressed with blosc on the wire, and one session can use
several connections in parallel.

```text
acquisition PC ──ZeroMQ──> opym-receive ──> raw OME-Zarr (one store per channel)
                               │
                               └─ live ticket per (timepoint, channel)
                                        │
                        opym-serve: one MATLAB PetaKit5D server per GPU
                        (live queue first, backfill queue second)
                                        │  decon -> deskew/rotate, in memory
                                        v
                      processed OME-Zarr  ──>  naparym-live
```

What the receiver does:

* Writes each channel into its own raw store, `<base_name>_<ChannelName>_<Wavelength>.ome.zarr`
  (zarr v2, one z-plane per chunk), under the `raw_root` the client declares. The
  bulk backfill then discovers a finished streamed dataset exactly like one that
  arrived by file transfer.
* Acknowledges frames only once they are durably written, so a client that loses
  its connection can reconnect and resume. It also survives a receiver restart
  mid-run.
* With `OPYM_LIVE_LANE=1` and a PSF set, hands every completed (timepoint, channel)
  volume to the **live lane**, which queues a ticket for the GPU servers ahead of
  any backfill work. While an acquisition is open the receiver holds a lease that
  keeps the backfill off the GPUs, and a backfill server is preempted if live work
  has none. With the one-format lane, a `PREPARE` message sent while the acquisition
  is being set up warms a GPU server in advance.
* Keeps the microscope's session name. If an earlier run in the same folder used
  it, that run is moved (not deleted) to `.superseded/` in that folder, which the
  backfill ignores. Only while that earlier run may still be in use does the new
  one get a `_001` suffix instead.
* Can stage everything on a RAM disk (`OPYM_STREAM_STAGE_ROOT`) and copy each
  finished session to its final location in the background, verified byte for
  byte. It keeps a free-space floor, evicts drained sessions early, and asks the
  client to resend anything it had to hold back.

The wire protocol, for anyone writing a client, is in
[docs/STREAMING_PROTOCOL.md](docs/STREAMING_PROTOCOL.md). The live path from
camera to screen, with measured timings, is in
[docs/live-view-pipeline.md](docs/live-view-pipeline.md). On the test stack a
timepoint is on screen about 0.6 s after its last plane is acquired.

A minimal live setup on the processing machine:

```bash
export OPYM_DECON_PSF=/path/to/psf.tif        # decon on; the live lane needs it
export OPYM_LIVE_LANE=1                       # hand streamed volumes to the live lane
export OPYM_LIVE_FORMAT=zarr                  # the one-format lane (see below)
export OPYM_STREAM_STAGE_ROOT=/dev/shm/opym_stream_stage   # optional RAM-disk staging

opym-serve &        # GPU servers
opym-receive        # binds tcp://127.0.0.1:5555
naparym-live        # opens at once and follows the newest session
```

The receiver binds to loopback by default; the acquisition PC reaches it through
an SSH port forward. An optional direct endpoint
(`OPYM_STREAM_DIRECT_BIND`) is refused unless both `OPYM_STREAM_ALLOW_IPS` and
`OPYM_STREAM_RAW_ROOTS` are set.

`opym-stream-watch LEAF_DIR --raw-root DIR [--connect ADDR] [--poll-interval S]`
is a ready-made client for the acquisition PC. It polls a local pymmcore MDA zarr
store and streams each completed timepoint (default `--connect` is
`tcp://127.0.0.1:5555`). Custom clients can reuse
`opym.stream.client.StreamSender`, which needs no MATLAB or GPU dependencies
(the rig GUI has its own sender built on `opym.stream.protocol`; see docs/STREAMING_PROTOCOL.md).

## SSH backfill of finished acquisitions

`opym-backfill-send` (acquisition PC) and `opym-receive-backfill` (Argus, port
5556, loopback) move finished OME-Zarr acquisitions to Argus: resumable, every
volume verified by SHA-256 readback, and a store only counts as complete when
`.opym_complete.json` exists. It never overwrites and holds writes while a live
acquisition holds the lease. See [docs/SSH_BACKFILL.md](docs/SSH_BACKFILL.md).

## Acquisition times

The receiver records each volume's acquisition time in the raw store
(`t_epoch_s`); processed stores carry real times in the root
`.zattrs["opym_time"]` and the real median interval on the time axis.
`opym-add-times PATH...` patches stores that already exist (dry run unless
`--apply`; each changed `.zattrs` is first copied to `.zattrs.before-times`).

**FRAME timestamp rule.** The time of a volume is decided by one function, `opym.stream.protocol.frame_epoch_s(header)`:
`timestamp` is used when it is epoch seconds (between 1e9 and 1e11); otherwise `acq_first_s` (epoch seconds of the first
plane) is used and the fallback is logged once per session; otherwise the volume gets no time and one warning per session.
The rig (pymmcore-gui, since PR #65) sends `timestamp = acq_first_s`; an older rig that sends milliseconds since run start still
gets real times through `acq_first_s`. Deploy the receiver first, then the rig. Stores written before this keep relative
time only. Golden FRAME headers are in `opym.testing.stream`.

## Channel registration

The two cameras of the rig see the same sample with a small offset. `opym-register` measures it on the processed viewer
store and records it; it never changes pixels.

```
opym-register STORE [STORE ...]                       # dry run: shift, confidence, reliable or refused
opym-register --apply STORE [STORE ...]               # write <stem>.align.json beside each store
  [--reference N] [--moving N ...] [--axes zyx] [--timepoints 3] [--level L] [--max-shift-um 5.0] [--force]
  [--backend auto|numpy|torch] [--device cuda:1|cpu] [--json]
```

* **Backends and interpreter.** The estimate runs in numpy (the reference) or in torch on a CUDA GPU (`opym._register_torch`,
  the same math; `import opym.register` never imports torch). `--backend` (default: `OPYM_REGISTER_BACKEND`, else `auto`):
  `auto` uses the GPU when torch can run an FFT there and enough memory is free, else numpy; `numpy`; `torch` is torch on the
  GPU if usable, else torch on the CPU. `--device cuda:1` or `cpu` pins the torch device (an invalid device string is an error of that store, exit code 1).
  Which Python decides whether a GPU is used: GPU = `~/projects/science/bioimaging/.venv-once/bin/python -m opym.register` (torch cu128). `bioimaging/.venv` has a
  cu126 torch with no kernels for the Blackwell GPUs, so there `auto` falls back to numpy (the same numbers at CPU speed) and
  says so in `backend` and `notes`. The result names what ran: `backend` is `numpy`, `torch:cuda:0` or `torch:cpu`.
* **Measured profile.** Store Cell_002 (fine level 209 x 729 x 379, 3 timepoints, 2 channels, all axes), dry run
  `python -m opym.register --json` with no `CUDA_VISIBLE_DEVICES`, a fresh process each, 2026-12-07, on a shared machine (CPU
  timings vary with its load). Seconds; every cell is a field of the run's `--json` output (`timings_s`) or of
  `/usr/bin/time -v`:

  | stage | numpy (`bioimaging/.venv`, CPU) | torch on GPU (`bioimaging/.venv-once`), first run | GPU, repeat run |
  |---|---:|---:|---:|
  | store open | 0.03 | 0.04 | 0.03 |
  | setup (CUDA init and the device-memory check; 0 on numpy) | 0.00 | 0.22 | 0.22 |
  | read (zarr, 12 volumes, chunk-parallel; on GPU overlapped with compute) | 0.01 | 0.00 | 0.00 |
  | preprocess (background, gaussian) | 12.22 | 0.45 | 0.45 |
  | phase correlation (coarse + fine) | 14.53 | 0.21 | 0.22 |
  | NCC gates | 8.11 | 0.03 | 0.03 |
  | estimate total | 34.92 | 0.96 | 0.97 |
  | process wall (interpreter start to exit) | 36.43 | 2.52 | 2.56 |

  - Before this change the CLI took 23 to 44 s per store on the same four stores (numpy/scipy, 93 % of it the fine level). The
    numpy path still gives bit-identical numbers; only its reads got faster. The numpy column used 331 % CPU (114.90 s user +
    5.96 s system in 36.43 s wall, `time -v`): the filters and FFTs use several cores. That run is the `auto` fallback
    of the cu126 venv: the process wall is 1.5 s above the estimate mainly because the check for kernels imports torch first.
  - On the GPU the four stores take 2.38 to 2.56 s process wall (first and repeat runs; the page cache could not be dropped, so
    a truly cold read was not measured) and the estimate itself 0.85 to 0.97 s. The other 1.5 s is interpreter start-up and
    imports, `import torch` alone is 1.2 s, which every new process pays.
  - The GPU result equals the numpy result: store 1 (Cell_002) the shifts are equal at full precision and the confidences differ
    by at most 1.4e-9; stores 2 to 4 (Cell_008, WTcocktail_002, Gapvd1_Stim_003) equal the three printed decimals of the d5887f6 numpy
    run, with the same reliable flags. An exact histogram median was tried and dropped: identical results, slower than the
    sort on the GPU.
  - **GPU memory.** What the GPU loses is torch's RESERVED peak (`gpu_peak_mb`) plus the CUDA context of the process. Reserved
    peak on the four stores: 1966 to 2820 MiB (44 to 51 bytes per voxel of the fine level, 51.2 on Cell_002), of which
    1787 to 2211 MiB is allocated (`gpu_alloc_peak_mb`, 40.2 bytes per voxel); the device's free memory drops by about 20 MiB more
    than the reserved peak (Cell_002: 2842 against 2820). The context is 647 MiB bare and 721 MiB held after a full estimate
    (nvidia-smi). So Cell_002 takes about 3.4 GiB (2820 + 647 to 721 MiB = 3467 to 3541 MiB) of the GPU while it runs, and a store at the 64 Mi-voxel
    limit about 3.9 GiB (52 bytes x 64 Mi + 0.7 GiB). The reserved peak was 3782 MiB before the cached blocks were returned
    after each volume's smoothing (`empty_cache`, 0.04 s per store). Everything is given back at exit.
* **GPU choice and memory.** Only the command line chooses a GPU (never `import`; the library with `auto` uses torch's current
  CUDA device, cuda:0 of the visible ones, with no load check): when `CUDA_VISIBLE_DEVICES` is unset, the backend is not
  `numpy` and `--device` is not given, it sets `CUDA_DEVICE_ORDER=PCI_BUS_ID` (if unset, so nvidia-smi's index is CUDA's; not set when you give
  `CUDA_VISIBLE_DEVICES` yourself, so your index keeps its meaning) and
  asks `nvidia-smi --query-gpu=index,memory.free,utilization.gpu,compute_cap` (5 s limit), then sets `CUDA_VISIBLE_DEVICES`
  to the GPU with the most free memory (tie: lower utilisation) before torch loads. It says so on stderr and in `device_name`.
  A set `CUDA_VISIBLE_DEVICES` is respected; if nvidia-smi is missing or fails nothing is set. If the installed torch has no
  kernels for the picked GPU (`torch.cuda.get_arch_list()` has no `sm_<major><minor-or-lower>` of the GPU's major and no older PTX, as with the cu126 torch on a
  Blackwell GPU, sm_120) `auto` uses numpy without touching CUDA, so no CUDA context is made on the shared GPU, and notes
  "torch build has no kernels for this GPU (sm_120); used numpy". The free-memory check wants 52 bytes x voxels of the fine
  level x 1.25 plus 700 MiB for the context (the reserved peak, measured above); with less free the run uses numpy and notes
  it. A CUDA out-of-memory error during the estimate (another process took the memory) frees the device and redoes that
  store on numpy, with a note. The process holds the GPU only while it runs: it frees it on exit, so a service can run the
  command once per request.
* **JSON for callers without GPU libraries.** `<python> -m opym.register STORE [STORE ...] --json` (a subprocess; the caller
  needs neither numpy, torch nor opym) prints exactly one JSON object on stdout and nothing else (the human report, warnings
  and the GPU choice go to stderr; strict JSON, a non-finite number is `null`). It is a dry run unless `--apply`. A store that
  cannot be read is `ok: false` with `error`, the other stores still run. Exit code: 0 every store estimated, every channel
  reliable and (with `--apply`) written; 1 a channel refused, a store unreadable or a sidecar not replaced; 2 bad arguments.

  | field | meaning |
  |---|---|
  | `schema` | `1` |
  | `tool_version` | `opym <version>` |
  | `stores[]` | one object per STORE, in order |
  | `store` | the path as given |
  | `ok`, `error` | estimated; else the reason (every field below is then `null`, `[]` or `{}`) |
  | `reference`, `reference_label` | the reference channel |
  | `axes`, `shape_zyx`, `voxel_um` | axes searched; level-0 shape and voxel size (um) |
  | `notes` | what ran and why (fallbacks, nothing to register) |
  | `channels[]` | one per moving channel: `channel`, `label`, `shift_um` (z, y, x), `spread_um`, `timepoints_used`, `ncc_before`, `ncc_after`, `reliable`, `reasons`, `shift_vox` (voxels of `level`), `confidence` (= `ncc_after`) |
  | `record` | the schema-1 sidecar of the reliable channels (the dict `--apply` would write), `null` when none is reliable or the store failed; present with or without `--apply` |
  | `backend`, `device_name` | what ran, e.g. `torch:cuda:0` and the GPU name with the nvidia-smi index the command chose; `numpy` and `null` on the CPU |
  | `elapsed_s`, `timings_s` | wall seconds for the store; seconds per stage and total |
  | `gpu_peak_mb`, `gpu_alloc_peak_mb` | peak torch reserved memory (MiB; what the GPU loses besides the CUDA context of about 0.65 to 0.7 GiB) and peak torch allocated memory; `null` off the GPU |
  | `coarse_level`, `level` | pyramid levels used |
  | `sidecar` | `{path, exists, method (of the file there, or null), blocker (why --apply would refuse without --force, or null)}`, describing the file after an `--apply` write |
  | `written`, `write_error` | the path written with `--apply`, else `null`; why it was not written |

* **Result.** For each moving channel a (z, y, x) shift in micrometres, written to `<folder>/<stem>.align.json` for a store
  `<stem>.ome.zarr`. This is the schema-1 sidecar the manual aligner (`opym.align`, below; it replaces channelaligner) writes, with
  `method: "phase_xcorr"`, so a manual and an automatic result are interchangeable: napari, ChimeraX and `opym-align export`
  read either. The golden file
  is `opym.testing.align.GOLDEN_ALIGNMENT`. `opym.register` has `estimate_shift` (two volumes), `estimate_store`,
  `alignment_record`, and re-exports `read_alignment`, `write_alignment` and `sidecar_path` from `opym.align.sidecar`.
* **Sign.** The shift is what you ADD to the moving channel's positions to land it on the reference (a feature at `p` is drawn
  at `p + shift`): `scipy.ndimage.shift` and napari `layer.translate`. Channel 0 is the reference by default.
* **Method.** Per timepoint (three, spread over the series, among those with every channel written): each channel is made
  float32, a background is subtracted (the median of its nonzero voxels plus 3 robust standard deviations of them, 1.4826 x
  MAD; the zero fill outside a deskewed hull is not background, and the margin removes the positive half of the noise that a
  dim pair would share inside the fill; a volume with no nonzero voxel keeps the plain median), it is clipped at 0 and
  smoothed (gaussian, 1 voxel). The two volumes are
  registered by 3-D phase cross-correlation (upsample 20, no window) on a coarse pyramid level (the finest with at most 8 M
  voxels per volume), then on a fine level (the finest with at most 64 M voxels): the fine moving volume is first moved by the
  coarse estimate rounded to whole fine voxels, the residual is correlated (that fine correlation is the residual pass), and
  the total is the whole part plus the residual. An
  axis that is not searched (`--axes`) is max-projected away. The shift is the median over the timepoints and is in
  micrometres, so it does not depend on the level; `--level L` (or a store small enough for one level) uses that one level for both steps, with one extra residual pass at that level. Max projections were
  tried first and rejected: they read 0.5 to 1.4 um high in z on four real stores.
* **Reliable, or refused.** A result is written only when all hold: the 3-D NCC (zero-mean normalised cross-correlation) of the
  two channels after the shift (fine level, interior only) is at least 0.15; on each searched axis the coarse and the fine
  estimate differ by at most 1 coarse voxel; no axis shifts by more than `--max-shift-um` (5 um); the shift varies by at most
  1 um over the timepoints; and, when a shift is 1 fine voxel or more, the NCC rose by at least 0.02 (an already aligned pair
  is not refused). A refused channel is reported with its reasons, never written, and makes the command exit 1. With several
  moving channels the sidecar holds the reliable ones (the others keep no shift) with `confidence` the lowest NCC and
  `spread_um` the largest spread.
* **Never over a hand-made result.** An existing sidecar with `method: "manual"` (or one that cannot be read) is not replaced
  unless `--force`; an earlier automatic one is. The file is written beside the store (atomically); when that folder is not
  writable the command reports it, and does not use the manual aligner's private per-user copy.
* **Limits.** A translation only (no rotation, scale or per-timepoint drift); an offset larger than `--max-shift-um` is refused
  rather than trusted. A pair with no signal above its background (flat, or noise with no tail) is refused as featureless;
  outside a shared fill, noise with a tail is refused by the NCC gate. Channels that image different structures can still share
  the zero fill of a deskewed product, and no gate was shown to catch every such case. The background margin (median plus 3
  robust sd of the nonzero voxels) is what keeps a dim pair in a shared fill from reading about 0, and it holds only when the
  in-hull background has MAD > 0 and is roughly Gaussian: (a) when more than half the nonzero voxels equal the median the MAD
  is 0 and the margin is 0; (b) a skewed low-count background (Poisson, noise clipped at 0) leaves a shared noise tail. In both
  cases a dim pair in a shared zero fill can still read near 0 and be reported reliable (0.05 for a true 4 voxels at confidence
  0.89 in one synthetic case). Inside a fill, noise-only pairs are refused by the coarse/fine and spread gates on the default
  all-axes path; a one-level or axis-subset run can return (0, 0, 0) as reliable. The four real stores have MAD 1 to 4 on both
  channels. Sensitivity cost: content below about 3 robust sd above the nonzero median is discarded, so some dim pairs that
  registered before are now refused (the safe direction). On synthetic pairs (true shift 4 voxels, zero-fill wedge, Gaussian
  noise, pedestal 100 only, content peak / noise sd
  200/10, 60/3, 60/10, 30/10) the result is recovered within 1 voxel or refused, never reliable and near 0; with only the
  nonzero median subtracted, 200/10, 60/3 and 60/10 read 1.3, 1.3 and 0.05 voxel in z and were reported reliable. Nothing in the
  pipeline applies the shift: the lanes still write unshifted pixels. Measured on four real stores (read only, coarse level 2,
  fine level 1):
  * `--axes` with a subset max-projects the axes it does not search, the method rejected above. `--axes z` was off the manual
    z by +0.71 um (3.971 vs 3.264) on store 1, -0.49 (1.414 vs 1.904) and +1.12 (4.107 vs 2.992) on stores 2 and 3, and +0.41
    (2.149 vs chanalign's 1.741) on store 4; it refused stores 2 (z varies by 1.07 um over the timepoints) and 3 (coarse and
    fine levels disagree by 1.27 coarse voxel); use the default all-axes estimate.
  * Accuracy. The all-axes z is within 0.25 um of three manual results (3.509 vs 3.264, 1.958 vs 1.904, 3.019 vs 2.992 um) and
    within 0.11 um of chanalign's own estimate on store 4 (1.850 vs 1.741); all four are reliable. y and x are not validated
    against a manual result (the manual files hold 0; the automatic estimate gives x up to 1.28 um). The estimate is pulled
    toward zero when smooth structure runs off the edge of the data.
  * `confidence` is the NCC after the shift and includes the footprint the two channels share (the zero fill), so a high value
    does not by itself show that the structure matched; the NCC gate (at least 0.15) rejects noise, not a shared footprint.
  * The gain gate is 0.02 from 1 fine voxel here; channelaligner uses 0.05 always. opym can accept a store that channelaligner
    refuses.
  * A sidecar written beside the store is read before a user's private per-user file, so it takes precedence over one.
  * Sparse, unrelated punctate channels can pass the gates: two independent 40-blob volumes (`tests/align_synth.blobs`, seeds 10
    and 11) are judged reliable (shift (-9.45, 11.1, 20.25) voxels, NCC after 0.42), which channelaligner's estimator refused.
    `tests/test_align_widget.py::test_unrelated_sparse_blob_channels_are_not_applied` is a strict `xfail` that keeps the gap
    visible; the gates themselves are unchanged.

### Manual alignment: `opym.align` and `opym-align`

`opym.align` is where everything that lines up the channels of a processed store lives (it replaces the channelaligner
repository; no other repo keeps a copy): `sidecar` (the schema-1 `<stem>.align.json`: locate, read, write, the private per-user
file), `store` (the read-only store reader), `shift` (apply a shift), `export` (write an aligned copy), `model` (the state behind
the dock, no Qt), `widget` (the napari dock) and `cli`. The estimator stays in `opym.register`. All but `widget` are in the light
base; `widget` needs napari and qtpy (argus-desktop's napari runtime already has them, and `tests/run_gui_tests.sh` builds such an env).

```
opym-align show STORE [--level N]            # napari with the "Align channels" dock
opym-align export STORE [--out PATH] [--snap]  # aligned copy from the saved sidecar
```

The dock: pick the reference and the channel to move, nudge X/Y/Z by a step (buttons or arrow keys, PgUp/PgDn; the step is a
voxel, 0.5, 1 or 2 um, or any value), or press Estimate (runs `opym.register.estimate_store` off the GUI thread; "auto" backend,
so numpy in a runtime without torch; a reliable result is applied, an unreliable one waits for "Apply anyway"). Nothing is
written until Save alignment (beside the store, or the private per-user file when that folder is read-only); Export aligned copy
saves first, then writes `<stem>_aligned.ome.zarr` and never changes the source. `opym.align.widget.attach(viewer, store, layers)`
is the entry point other tools call (argus-desktop's napari opener); `show_layers(viewer, store, level)` builds simple layers.
GUI tests need OpenGL: `tests/run_gui_tests.sh` (private Xvfb, software GL, an isolated napari 0.9.2 / zarr 3 environment).

From `chanalign`: `chanalign show STORE` is `opym-align show STORE`; `chanalign export STORE` is `opym-align export STORE`;
`chanalign estimate STORE [--save]` is `opym-register STORE [--apply]` (`--reference`, `--moving`, `--axes yx`, `--timepoints` as before); `import chanalign.sidecar / .store / .shift /
.export / .model / .widget` is `import opym.align.<same name>` (the estimator is `opym.register`; `SidecarError` is now
`opym.align.sidecar.AlignmentError`). Sidecar files, the private per-user folder and the `chanalign` attribute of an exported
store are unchanged, so existing files keep working.

## The processed OME-Zarr store

With `OPYM_LIVE_FORMAT=zarr` the live lane writes one **processed store** per
dataset and nothing else: no intermediate TIFFs. It is an OME-Zarr in
[bioformats2raw](https://github.com/glencoesoftware/bioformats2raw) layout
version 3. It is built on the RAM disk (under `OPYM_LIVE_VIEW_ROOT`) and each
finished timepoint is then copied, unchanged, to
`<dataset>/viewer/<base_name>_dsr.ome.zarr` next to the raw stores:

* Series `0`: the deconvolved, deskewed and rotated image, axes (t, c, z, y, x),
  `uint16`, a three-level pyramid, chunked one timepoint and channel at a time.
* Series `1`: the Z maximum-intensity projection.
* `OME/METADATA.ome.xml`: OME-XML describing both series (written with `ome-types`).
* Channel colours: green for the first channel and magenta for the second, so
  two-colour composites are green/magenta (cyan and yellow for a third and fourth).
* `.opym_live.json`: which (timepoint, channel) pairs are written, so a viewer
  knows what is real and a store is known complete.

Bio-Formats reads the layout and OME-XML directly; readers that do not walk
bioformats2raw series can open the store root, which also carries the
multiscales for series `0`. In Python, `opym.ome_zarr_writer.image_group(store, "0")`
returns the image group of either this layout or the older single-image viewer
store.

Without `OPYM_LIVE_FORMAT=zarr` the receiver uses the earlier TIFF-based live lane.

## Viewing: `naparym-live`

`naparym-live [STORE]` opens napari in 3-D and follows a live acquisition:

* With no argument it opens immediately and follows whichever session is newest,
  switching when a new one starts. With a store path (or a dataset directory) it
  opens that store once. Any finished dataset's `viewer/*_dsr.ome.zarr` works.
* Each channel is shown as soon as it is processed, at full resolution, from
  memory-mapped view buffers written by the GPU server. The display is 8-bit by
  default (square-root encoded and decoded back to counts on the GPU, so contrast
  limits are in counts; `--bits 16` for the stored 16-bit values); the stored data
  is always 16-bit.
* When live QC is running, each timepoint's cell box is drawn coloured by its
  verdict.
* Options: `--no-follow`, `--poll SECONDS`, `--title TEXT`, `--cache-gb GB`
  (RAM for scrubbing, default 100), `--bits {8,16}`, and the experimental
  `--vram-gb` / `--vram-reserve-gb` GPU texture cache (off by default). Press `f`
  to toggle following.

For a run that has already finished, the Jupyter viewers in `opym.viewer` and
`opym.widgets` (installed with the `viewer` extra) are the interactive route.

## Environment variables

Read by opym's Python code (defaults in brackets):

| Variable | Meaning |
|---|---|
| `OPYM_DECON_PSF` | PSF file for deconvolution. Unset means deskew only. An invalid path is an error. |
| `OPYM_DECON_PSF_MAP` | JSON file mapping each channel's excitation wavelength (nm, read from the channel label such as `mNG_488nm`) to its own PSF file, with `tolerance_nm` and an optional `default` (see `opym.psf_map`). Unset means every channel uses `OPYM_DECON_PSF`, exactly as today (same tickets, same fingerprints). Setting it appends `_s<signature>` to the decon fingerprint, so enabling it in production re-fingerprints every dataset and the backfill re-queues the whole archive; do it on purpose. A channel the map cannot serve fails loudly (the live session does not start, the backfill marks `deskew` failed); there is no fallback to `OPYM_DECON_PSF`. `OPYM_DECON_PSF` stays the on-switch for decon. The PSFs must have distinct file names and one common z step. |
| `OPYM_LIVE_LANE` | `1`, `true` or `yes`: the receiver hands streamed volumes to the live lane (needs `OPYM_DECON_PSF`). |
| `OPYM_LIVE_FORMAT` | `zarr`: the one-format lane. Anything else: the TIFF lane. |
| `OPYM_LIVE_VIEW_ROOT` | Where live view stores and buffers live [`/dev/shm/opym_live_view`]. |
| `OPYM_LIVE_VIEW_BITS` | Bit depth of the view buffers, `8` or `16` [`8`]. |
| `OPYM_LIVE_QC` | `1`: write raw-projection sidecars for an external live QC service. |
| `OPYM_REGISTER_BACKEND` | `opym-register` backend when `--backend` is not given: `auto`, `numpy` or `torch` [`auto`]. |
| `OPYM_STREAM_STAGE_ROOT` | RAM-disk staging root. Unset: write straight to the declared `raw_root`. |
| `OPYM_STREAM_STAGE_FLOOR_GB` | Free space the staging RAM disk keeps [`20`]. |
| `OPYM_STREAM_DIRECT_BIND` | Extra direct endpoint, e.g. `tcp://<ip>:5556`. |
| `OPYM_STREAM_ALLOW_IPS` | Comma-separated client IPs allowed on the direct endpoint. |
| `OPYM_STREAM_RAW_ROOTS` | Comma-separated folders the direct endpoint may write under. |
| `OPYM_STREAM_CLIENT_LOG_DIR` | Where the rig's own stream log (`CLIENT_LOG`) is appended, one file per day [`<jobs dir>/client_logs`]. |
| `OPYM_BACKFILL_REGISTRY_PATH` | Backfill status registry (SQLite). A run moved aside by the receiver is forgotten there. |
| `OPYM_BACKFILL_RAW_ROOTS` | Colon-separated folders `opym-receive-backfill` may write under (required). |
| `OPYM_BACKFILL_BIND` | Backfill receiver endpoint [`tcp://127.0.0.1:5556`]. |
| `OPYM_BACKFILL_SETTLE_SECONDS` | A store written to this recently by something else is left alone [`900`]. |
| `OPYM_BACKFILL_RUNS_DIR` | Backfill run records [`<first raw root>/.opym_backfill/runs`]. |
| `OPYM_OUTPUT_MIRROR_ROOT` | Where output is redirected when a raw directory is not writable [`/mmfs2/scratch/SDSMT.LOCAL/bscott/opym_backfill/outputs`]. |
| `OPYM_VIEW_RESIDENT` | `0` turns off the off-screen draw that places cached textures in VRAM [`1`]. |
| `OPYM_SERVE_SERVERS` | GPU servers as `id:gpu,id:gpu` [`1:0,2:1`]. |
| `OPYM_SERVE_HANG_MIN` | Minutes without output before a backfill claim is flagged hung [`60`]. |
| `OPYM_SERVE_KILL_HUNG` | Kill a flagged server and requeue its ticket [`1`]. |
| `OPYM_SERVE_LIVE_DEADLINE_S` | Seconds a live claim may run before its server is killed and the ticket requeued; `0` turns it off [`30`]. |
| `OPYM_LIVE_PREEMPT` | Preempt a backfill server for waiting live work [`1`]. |
| `OPYM_LIVE_PREEMPT_AFTER_S` | Seconds a queued live ticket waits before a busy backfill server is preempted for it [`30`]. When every GPU is on backfill, one is preempted at once. |
| `PETAKIT_JOBS_DIR` | Queue and status directory shared by the receiver, supervisor and servers [`/dev/shm/petakit_jobs`]. Point a test stack at its own. |

Read by the MATLAB PetaKit5D server: `PETAKIT_ROOT` (the PetaKit5D install),
`OPYM_PYTHON` (the Python interpreter MATLAB calls back into; falls back to
`python` on the path), and `PETAKIT_JOBS_DIR`. The supervisor sets the per-server
`PETAKIT_SERVER_ID`, `PETAKIT_GPU_ID` (always 1: the server sees one GPU through
`CUDA_VISIBLE_DEVICES`), `PETAKIT_CPUS` (fixed at 10) and `PETAKIT_IDLE_TIMEOUT`
(3600 s under `opym-serve`). `PETAKIT_MAX_GPU_PIPELINE_JOBS` (default 1) caps
concurrent GPU pipeline jobs per server. The bulk backfill unit in `bioimaging`
also sets `OPYM_ZARR_DEFAULT_Z_STEP` and `OPYM_BACKFILL_MAX_INFLIGHT`.

## Development

```bash
uv pip install -e ".[server,viewer,dev]"
pytest -m "not gpu"     # GPU tests also skip themselves without MATLAB and a GPU
just format             # ruff format + ruff check --fix
```

Run the tests from the repository root only, and never export
`OPYM_STREAM_STAGE_ROOT`, `OPYM_LIVE_VIEW_ROOT` or `PETAKIT_JOBS_DIR` pointing at
production while testing. See [CLAUDE.md](CLAUDE.md) for the gotchas, the
[2026-11 review](docs/review/2026-11-review.md) and the [roadmap](docs/ROADMAP.md).

`Notebooks/` holds the Jupyter notebooks. `OPM_Cropping_Refactored.ipynb` is the one Workflow 1 describes.
`Notebooks/legacy/` holds `OPM_Interactive_Petakit_Tuner.ipynb`, which calls a function that no longer exists, so it does not
run. `OPM_Average_PSF.ipynb` is a small stub beside `Average_PSF.ipynb`. The averager widget behind them (`PSFAverager`) and
`scripts/generate_synthetic_psfs.py` are legacy: decon needs a rot90 PSF, which they do not write; use bioimaging's
`psf_tools/extract_bead_psf.py`.

`scripts/live_bench/` runs an isolated copy of the live stack (its own queues,
port and server names) to measure the live view end to end and to inject faults;
see its README.

## License

MIT. See [LICENSE](LICENSE).
