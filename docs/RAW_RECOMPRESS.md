# Recompressing existing raw zarr stores (`opym-recompress-raw`)

## What it does

`opym-recompress-raw` recompresses the uncompressed `p0` of existing raw zarr stores in place, with
`opym.stream.rawmirror.RAW_COMPRESSOR` (Blosc zstd level 1, byte shuffle; the codec the live stream and the SSH backfill
already write). It is the same store, the same path and the same layout. Only the chunk files of `p0` and the `compressor`
entry of `p0/.zarray` change. The change is lossless, and that is proven per chunk by SHA-256 (see Guarantees).

Code: `src/opym/recompress/` (modules `chunks`, `fsops`, `busy`, `once`, `pause`, `copy`, `verify`, `journal`, `report`,
`reconcile`, `runner`, `cli`).

## Command

```
opym-recompress-raw PATH [PATH ...] [--apply] [--journal DIR] [--once-ledger PATH | --no-once-ledger]
                    [--registry PATH] [--threads N] [--settle-seconds S] [--report FILE]
                    [--limit N] [--retry-failed] [--examples N]
```

Also runnable as `python -m opym.recompress.cli`.

| argument | meaning |
|---|---|
| `paths` | one or more: a `*.ome.zarr` store, or a directory that is walked for raw zarr stores |
| `--apply` | do the work. Without it the run is a dry run |
| `--journal DIR` | directory of the per-store journal records. Required with `--apply`. In a dry run it is read only if it exists and is never created |
| `--once-ledger PATH` | the once roll's ledger (default: environment variable `OPYM_ONCE_LEDGER`) |
| `--no-once-ledger` | read no ledger, even if `OPYM_ONCE_LEDGER` is exported (the variable is then ignored and its file not opened) |
| `--registry PATH` | registry file (default: `opym.registry.registry_path()`) |
| `--threads N` | worker threads for copy and verification, 1 to 16 (default 4) |
| `--settle-seconds S` | a store written more recently than this is skipped (default: `OPYM_BACKFILL_SETTLE_SECONDS`, else the backfill's default) |
| `--report FILE` | write a JSON report |
| `--limit N` | stop after N stores that were not skipped |
| `--retry-failed` | process stores whose journal says `failed` (otherwise they are skipped) |
| `--examples N` | example paths per skip class in the summary (default 3) |

Dry run (the default) reads, plans and prints; it writes nothing but `--report`:

```
opym-recompress-raw /path/to/raw --once-ledger /path/to/ledger.sqlite --report /tmp/recompress-dry.json
```

Apply:

```
opym-recompress-raw /path/to/raw --once-ledger /path/to/ledger.sqlite --apply --journal /path/to/journal --threads 4
```

Exit codes: 0 when no store failed; 1 when a store failed; 2 for a usage error, with nothing done: `--apply` without
`--journal`; neither a ledger (argument or environment) nor `--no-once-ledger`; both `--once-ledger` and
`--no-once-ledger`; a missing ledger file; no store found; `--threads` outside 1 to 16.

## Guarantees

- Exactly the chunk files present are copied. A missing chunk is never created and nothing is zero-filled.
- The old `p0` is removed only after every chunk of the new one was read back from disk, decoded and matched the source by
  SHA-256, and the chunk count matches.
- A failure before the swap leaves the original at its path; the half-built copy is removed.
  Past the swap intent, a failure puts the original back. Once removal has begun nothing is put back: the verified copy stays
  and a rerun finishes the removal.
- Journal states (one record per store, in `--journal`), and what a rerun does in each:
  - `copying`: the copy is resumed (finished chunks are kept) and verification is redone.
  - `verified`: as `copying`; the copy is verified again before the swap.
  - `swapping`: reconciled from the disk (exchange or rename pair, see below), then finished or the original put back.
  - `swapped`: the old directory is checked against the new `p0`, then removed.
  - `removing`: the removal of the old directory is finished (it may already be partly gone).
  - `done`: skipped ("already recompressed (journal)").
  - `failed`: skipped unless `--retry-failed`. A `failed` record always means the original is at its path and no work
    directory remains.
  A disk shape that does not match the journal is "unclear": the store is skipped as failed and nothing is touched.
- The swap is `renameat2(RENAME_EXCHANGE)` of `p0` and the new copy where the filesystem allows. Where it does not, a
  journaled rename pair is used (`p0` to the old name, then the new copy to `p0`). Which one applies is detected at run time,
  at the swap. The one window: between the two renames of the pair the store has no `p0`; the journal says `swapping`
  and the rerun finishes it.
- Every other file in the store is byte-identical.
- Mtimes are kept: chunk files, the directories of `p0`, `p0`, the store and its leaf directory, so a recompressed store does
  not look freshly written to the backfill or the once roll. One exception: the mtime of a store or leaf directory owned
  by another user cannot be set; it keeps its new mtime and the journal's `mtimes_not_restored` names it (`store`, `leaf`).

## What it skips

A skip is a fact of one run and is not journaled; it shows in the report.

- Layout (`chunks`, `runner`): `unexpected layout: ...` (a symlink; `p0` missing; no `p0/.zarray`; a file or directory off
  `<t>/<z>/0/0`; a chunk of the wrong byte size; a format other than zarr v2, C order, `/` separator, 4-D, chunks
  `[1, 1, y, x]`; consolidated metadata `.zmetadata`), `already compressed`, `filters present`, `no chunk files`.
- Journal (`runner`): `already recompressed (journal)`, `failed earlier: <error>`.
- Busy (`busy`): `under a backfill lock (<owner>)`, `stale backfill lock (<owner>)`, `inside the settle window (written <n> s ago)`,
  `registry stage in flight (<stage> <status>)`. A lock left by an earlier run of this tool is taken over once it is stale.
- Once roll (`once`): `not yet seen by the once roll`, `once roll: <state>` for any state other than `done`, `hold_old`,
  `skipped`.
- Late (`runner`): `became busy before the swap: <reason>`; work and journal stay and a rerun resumes.

## When it waits

Before each batch of the copy and of the verification, and between directories of the removal, the tool waits while the
pipeline is busy: a live or warm lease, backfill tickets in flight, live tickets in flight, an open stream session, or a
backfill run in progress. It does not wait while finishing a half-done rename pair. The store lock is refreshed on every
poll of a wait, so a long pause does not let the lock go stale. A stop (SIGINT or SIGTERM) ends the run between whole chunks
or directories; the result is `interrupted`, the journal stays as it is and a rerun continues.

Priority: nice 19 and the idle I/O class (best effort, reported at the start); `--threads` bounds the parallelism.

## Records

- Journal record (JSON, `format` 1): `store`, `state`, `created_at`, `updated_at`, `events` (`at`, `state`, `note`), and
  as the run goes `work_dir`, `n_chunks`, `bytes_before`, `bytes_after`, `digest`, `swap_method` (`exchange` or `pair`),
  `old_at` (`new` or `old`), `mtimes` (`leaf`, `store`, `p0`, ns), `mtimes_not_restored`, `error`.
- `--report` JSON: `mode`, `paths`, `started_at`, `finished_at`, `priority`, `pause_reason`, `stores`, `summary`.
- Summary: stores by action (`would recompress`, `would resume`, `recompressed`, `skipped`, `failed`, `interrupted`),
  bytes before and after, chunk count, skips by class with examples, and failures.

## Limits

- GPFS support for the exchange is not yet known; it is detected at the first swap.
- The once roll's ledger is opened read-only by SQLite, which may update the ledger's `-shm` lock file but writes no data.
- Raw OME-TIFF is not converted.
- A real roll is an operation that needs its own authorization.
- The read-back uses `posix_fadvise(DONTNEED)`, which a GPFS pagepool may not honour, so "from disk" is best effort there.
- A lock left by a killed run blocks a rerun of that store until it is stale (600 s).
- After a failed store the roll stops; a person looks at it first.
- Stores recompressed are never re-read by this tool to "upgrade" another codec.
