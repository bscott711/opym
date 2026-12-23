# SSH backfill: finished acquisitions from the acquisition PC to Argus

Lab notebook (before/now, choices with evidence): https://claude.ai/artifact/3KrSf6jB3zKo8Kedk1HTPv

Replaces the post-acquisition Globus web transfer for OME-Zarr acquisitions. The live stream
(`opym-receive`, port 5555, the live lane) is **not touched**: the backfill is a separate receiver process on its
own port and service, and it holds volume writes and commits while a live acquisition holds the lease (inventory and
small-file requests still run).

Why not Globus: Globus lands a store's ~16,000 small chunk files piecemeal at about 12 MB/s, and nothing tells the
pipeline when it has finished. On 2026-10-14 the backfill staged stores mid-copy, read unlanded chunks as zeros
(`fill_value: 0`) and produced all-zero decon output for `Cell_001`..`Cell_011` (bioimaging #20). The backfill here
ends every store with an explicit, verified completion marker instead.

## How it works

```
PC (Windows)                                              Argus (micro001)
opym-backfill-send  --ssh tunnel 127.0.0.1:5556-->  opym-receive-backfill  --> <raw root>/<same relative path>/*.ome.zarr
  scan *.ome.zarr under --map LOCAL                  inventory: absent | partial | marked | busy | conflict
  skip stores written to < --settle seconds ago      small files (.zarray, z coords, .zattrs) copied verbatim
  BF_INVENTORY  -> what do you hold?                 slabs of each missing timepoint written into the store
  BF_META       -> small files verbatim              BF_COMMIT: every volume READ BACK from disk, SHA-256 vs sender
  BF_VOLUME     -> slabs (blosc) + SHA-256 each      only then: root .zattrs, then .opym_complete.json
  BF_COMMIT     -> per-volume SHA-256 manifest
```

Also: an inventory request can carry a `probe` (one plane's SHA-256, feature `plane_probe`) so the receiver can
recognise a copy that is already on Argus without reading a whole volume; `BF_RUN` mirrors the sender's run record to
Argus (feature `run_log`).

Real data (2026-10-15, two stores of `20260928-SVO-.../Cell_005`, 13 timepoints): every one of the 1,104 and 972 files
is **byte-identical** to the source (`diff -rq` finds only the marker; this was a store Argus created from the rig's
files, copied verbatim; since then a store created from an uncompressed `p0` gets Blosc zstd, and a live-stream copy keeps its own `p0/.zarray`, see below), 2.95 GB of volumes crossed as 1.13 GB (blosc),
all 13 volumes verified by readback.

### Guarantees

* **Never supersedes or overwrites pixels.** A store whose pixel array (shape, dtype, chunks, filters,
  order, separator) differs is `conflict`. The pixel array's compressor is not compared: the live stream writes `p0`
  as Blosc zstd and the rig's is uncompressed, so Argus keeps its own `.zarray` (the rig's is never written over it) and
  the volumes are written and read back through zarr. A store backfill creates itself gets the rig's `.zarray`
  with the live stream's codec (Blosc zstd level 1, `rawmirror.RAW_COMPRESSOR`) when the rig's `p0` is uncompressed and
  has at least 3 dimensions, so its volumes are written compressed; any other codec, a coordinate array, and a
  `p0` whose chunks are already on Argus without a `.zarray` are written as the rig sent them. Coordinate arrays are still compared on the compressor too. Small metadata files are compared as parsed JSON: a difference is a refusal,
  except what the live stream is known to have written differently (its `opym` tags, `fill_value` 0.0 on `z`, a missing
  `_ARRAY_DIMENSIONS`, zero-based `z` values), which the acquisition's own files replace. Chunks already present are
  never rewritten; the stream's partial copies are completed in place. Coordinate chunks are replaced only after the
  pixel readback passes. Nothing is moved to `.superseded/`.
* **Never writes into a store something else is writing.** Modified within `OPYM_BACKFILL_SETTLE_SECONDS` (900) and not
  locked by this PC's sender: `busy`. A lock held by a different sender id also blocks.
* **Live has priority.** The server holds every volume write and commit while `LIVE_LEASE.json` or `WARM_LEASE.json`
  (`opym.lanes`) is fresh; the sender also pauses on that flag and on `--pause-file`. The server enforces it even if a
  sender ignores the flag.
* **Complete means verified.** The marker (`.opym_complete.json`: format 1, state complete, written timepoints,
  manifest digest, `verified: readback-sha256`) is written last. Until then the store has no root `.zattrs`, so
  `_zarr_store_is_ready` and discovery treat it as not there yet. `bioimaging.backfill.pipeline` skips its 15 minute
  idle wait for a marked store.
* **Faithful to an aborted acquisition.** A store that declares 150 timepoints but wrote 6 is copied as 150-declared /
  6-written; planes whose chunks are absent on the PC stay absent. The marker records which timepoints exist.
* **Only allowed destinations.** `OPYM_BACKFILL_RAW_ROOTS` is an allowlist; `..`, absolute store paths and bad store
  names are rejected.
* Resumable: rerun after any failure and only missing timepoints are sent; a store that grew after it was marked is topped up.

## Argus

```bash
# deployed on micro001 as a user unit (enabled); to install elsewhere, the unit lives in bioimaging/deploy/
cp ~/projects/science/bioimaging/deploy/opym-receive-backfill.service ~/.config/systemd/user/
systemctl --user daemon-reload && systemctl --user enable --now opym-receive-backfill
tail -f ~/projects/science/bioimaging/logs/opym-receive-backfill.log
```
It binds `OPYM_BACKFILL_BIND` (default `tcp://127.0.0.1:5556`, loopback only), at `Nice=15` / idle I/O class. Edit
`OPYM_BACKFILL_RAW_ROOTS` to change where stores may land.

## Acquisition PC

The command on the acquisition PC is `opym-backfill-send` from the pymmcore-gui install
(`pymmcore_gui._argus_stream.backfill_send`). opym's own `opym.stream.backfill_client` is a reduced, diverged copy used
by the tests and for running a sender on Argus; do not use it from Windows (it sends `\mmfs1\...` remote parents and the
receiver refuses them).

```bat
:: one SSH tunnel (about 33-63 MB/s); add more tunnels on other ports for more throughput
ssh -N -L 5556:127.0.0.1:5556 <user>@argus.sdstate.edu

:: what would be sent (sends nothing)
opym-backfill-send --map D:\acquisitions=/mmfs1/scratch/SDSMT.LOCAL/bscott/DataUpload --dry-run

:: backfill everything missing, newest first, re-scan every 10 minutes
opym-backfill-send --map D:\acquisitions=/mmfs1/scratch/SDSMT.LOCAL/bscott/DataUpload --watch 600
```
The path below `D:\acquisitions` is kept below the remote root, so a session lands exactly where Globus would have put it.
Useful flags: `--settle 900` (skip stores written to recently), `--max-mbps`, `--pause-file C:\pause` (create it to
stop sending), `--order oldest`, repeated `--connect tcp://127.0.0.1:PORT` for several tunnels. Start it as a
Task Scheduler task at logon. It always exits 0 (a failed pass is logged and, with `--watch`, retried on the next
pass) and logs one JSON line per folder.

## Run records (sidecar)

Every run writes its record before it sends anything, then updates it as it goes (2026-10-25; a whole-drive run
had stalled overnight with no trace of what it meant to send or where it stopped):

* **plan**: every store found, with its action (`send`, `complete stream copy`, `complete elsewhere`,
  `send renamed`, `skip`, `report`, `wait`), timepoints, bytes, where it lands;
* **stores**: each store's result as it finishes (`complete`, `refused` + reason, `already on Argus`, ...), and,
  on Argus, what the receiver saw itself (`receiving`, `verified`, `readback mismatch`);
* **current**: the store and timepoint being sent, refreshed every 60 s;
* **state**: `running`, then `complete` or `failed`; the receiver marks a run that has been silent for 10 min
  `interrupted`, keeping the store it was on.

The PC keeps its copy in `%LOCALAPPDATA%\opym-backfill\runs\<run_id>.json` (`--runs-dir`); Argus keeps one in
`<raw root>/.opym_backfill/runs/` (`OPYM_BACKFILL_RUNS_DIR`), which opym-dashboard shows under Transfers.
`--resume` (or `--resume <run_id>`) skips the stores the last real run finished. A store refused during a run is
tried once more at its end. The receiver logs a line per store received and per verified commit, and warns about
any request that takes over 30 s.

**Every copy is checked against the PC.** A store the live stream or Globus brought in whole is not trusted because
its chunk files are all there: unless `--no-verify` is given, the sender hashes every volume on the PC and the receiver
reads its copy back and compares, sending no pixels; only a match earns the completion marker. A copy whose pixels
differ is reported (`refused`, with the timepoints that differ) and never overwritten. A single volume the stream wrote
4-D is checked the same way, its metadata left as the stream wrote it. (2026-10-25: a faithful copy of S:\ is the
point; 118 such stores had only ever been counted.)

**Same name, different run.** The acquisition software has reused run names. When Argus holds a store of the same
name whose volumes have another z/y/x size or pixel type, the run is sent as `<run>_pc<N>_<channel>` (every channel
with the same N; N is the first free one), the marker records `renamed_from`, and a later run finds it again. A
store that differs only in its declared number of timepoints stays a conflict for a person to decide.

## Limits

* OME-Zarr stores only. OME-TIFF acquisitions still use their current route.
* The sender must be able to read the stores while the acquisition software is closed or idle; `--settle` guards writes in progress.
* The receiver handles requests on a worker pool (writes side by side when chunks are one plane each, commit
  readback 8 volumes at a time): 3.7 GB over 4 local links into GPFS took 53.8 s before, 11.3 s after
  (2026-10-25). The SSH tunnels (~33-63 MB/s each) are the ceiling.
* Retire the registry rows of anything you later delete; the registry still lists every discovered copy.
