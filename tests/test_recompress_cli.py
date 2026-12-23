"""`opym-recompress-raw`: dry run by default, --apply, usage errors, store discovery, module entry."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

import recompress_synth as synth
from opym.recompress import cli
from opym.recompress.journal import Journal
from opym.stream.rawmirror import RAW_COMPRESSOR

OLD = 1_600_000_000
ROOT = Path(__file__).resolve().parents[1]


def _age(root: Path) -> None:
    for dirpath, dirnames, filenames in os.walk(root):
        for n in dirnames + filenames:
            os.utime(os.path.join(dirpath, n), (OLD, OLD), follow_symlinks=False)
    os.utime(root, (OLD, OLD))


def _snapshot(root: Path) -> dict:
    out = {}
    for f in [root, *sorted(root.rglob("*"))]:
        st = f.lstat()
        data = f.read_bytes() if f.is_file() and not f.is_symlink() else None
        out[str(f)] = (st.st_mtime_ns, st.st_size, data)
    return out


@pytest.fixture(autouse=True)
def _isolated(monkeypatch, tmp_path):
    monkeypatch.setenv("OPYM_BACKFILL_RUNS_DIR", str(tmp_path / "runs"))
    monkeypatch.setattr(
        cli.fsops, "set_low_priority", lambda: {"nice": 0, "io_class": "stub"}
    )


@pytest.fixture
def root(tmp_path):
    r = tmp_path / "data"
    leaf = r / "day" / "leaf"
    leaf.mkdir(parents=True)
    synth.make_store(leaf, "cell_001_mNG_488nm.ome.zarr")
    synth.make_store(leaf, "cell_002_mNG_488nm.ome.zarr", compressor=RAW_COMPRESSOR)
    _age(r)
    return r


def _args(tmp_path, *extra):
    return [
        "--no-once-ledger",
        "--settle-seconds",
        "0",
        "--registry",
        str(tmp_path / "none.sqlite3"),
        *extra,
    ]


def _store(root, n=1):
    return next(root.rglob(f"cell_00{n}_mNG_488nm.ome.zarr"))


def test_dry_run_is_default(root, tmp_path, capsys):
    before = _snapshot(root)
    journal = tmp_path / "journal"
    assert cli.main([str(root), *_args(tmp_path, "--journal", str(journal))]) == 0
    out = capsys.readouterr().out
    assert "cell_001_mNG_488nm.ome.zarr" in out and "cell_002_mNG_488nm.ome.zarr" in out
    assert "would recompress: 12 chunk files" in out
    assert "bytes" in out
    assert "skip: already compressed: 1" in out
    assert str(_store(root, 2).resolve()) in out
    assert out.rstrip().splitlines()[-1] == "dry run; --apply to write"
    assert _snapshot(root) == before
    assert not journal.exists()


def test_dry_run_shows_resume(root, tmp_path, capsys):
    store = _store(root).resolve()
    jdir = tmp_path / "journal"
    Journal(jdir).write(store, "copying")
    before = _snapshot(jdir)
    assert cli.main([str(store), *_args(tmp_path, "--journal", str(jdir))]) == 0
    assert "would resume" in capsys.readouterr().out
    assert _snapshot(jdir) == before


def test_apply_recompresses_then_skips(root, tmp_path, capsys):
    store = _store(root).resolve()
    pixels = synth.read_pixels(store)
    jdir = tmp_path / "journal"
    argv = [str(store), *_args(tmp_path, "--apply", "--journal", str(jdir))]
    assert cli.main(argv) == 0
    out = capsys.readouterr().out
    assert "recompressed: 12 chunk files" in out and " -> " in out
    np.testing.assert_array_equal(synth.read_pixels(store), pixels)
    assert Journal(jdir).read(store)["state"] == "done"
    assert cli.main(argv) == 0
    out = capsys.readouterr().out
    assert "skipped" in out and "recompressed: 12" not in out


@pytest.mark.parametrize(
    "extra",
    [
        ["--threads", "0"],
        ["--threads", "17"],
        ["--apply"],
    ],
)
def test_usage_errors_flags(root, tmp_path, extra, capsys):
    before = _snapshot(root)
    assert cli.main([str(root), *_args(tmp_path), *extra]) == 2
    assert "error" in capsys.readouterr().err
    assert _snapshot(root) == before
    assert not (tmp_path / "journal").exists()


def test_usage_error_no_ledger_choice(root, tmp_path, monkeypatch):
    monkeypatch.delenv("OPYM_ONCE_LEDGER", raising=False)
    before = _snapshot(root)
    assert cli.main([str(root)]) == 2
    assert _snapshot(root) == before


def test_usage_error_both_ledger_arguments(root, tmp_path):
    ledger = tmp_path / "ledger.sqlite3"
    ledger.write_bytes(b"")
    assert cli.main([str(root), "--once-ledger", str(ledger), "--no-once-ledger"]) == 2


def test_usage_error_missing_ledger(root, tmp_path):
    assert cli.main([str(root), "--once-ledger", str(tmp_path / "nope.sqlite3")]) == 2


def test_usage_error_no_stores(tmp_path):
    empty = tmp_path / "empty"
    empty.mkdir()
    assert cli.main([str(empty), *_args(tmp_path)]) == 2


def test_find_stores_resolved_and_symlinked(root, tmp_path):
    link = tmp_path / "link"
    link.symlink_to(root)
    direct = cli.find_stores([root])
    assert len(direct) == 2
    assert cli.find_stores([link]) == direct
    assert all(p == p.resolve() for p in direct)


def test_find_stores_direct_path(root):
    store = _store(root)
    assert cli.find_stores([store]) == [store.resolve()]


def test_find_stores_prunes_viewer_and_inner_stores(tmp_path):
    leaf = tmp_path / "leaf"
    leaf.mkdir()
    outer = synth.make_store(leaf, "cell_001_mNG_488nm.ome.zarr")
    (leaf / "viewer").mkdir()
    synth.make_store(leaf / "viewer", "cell_001_mNG_488nm_dsr.ome.zarr")
    synth.make_store(outer, "inner_mNG_488nm.ome.zarr")
    assert cli.find_stores([tmp_path]) == [outer.resolve()]


def test_find_stores_deduplicates(root, tmp_path):
    link = tmp_path / "link"
    link.symlink_to(root)
    store = _store(root)
    found = cli.find_stores([root, link, store, link / store.relative_to(root)])
    assert len(found) == 2 and len(set(found)) == 2


def test_module_entry():
    assert (
        (ROOT / "src/opym/recompress/cli.py")
        .read_text()
        .rstrip()
        .endswith('if __name__ == "__main__":\n    raise SystemExit(main())')
    )
    env = {**os.environ, "PYTHONPATH": str(ROOT / "src")}
    proc = subprocess.run(
        [sys.executable, "-m", "opym.recompress.cli", "--help"],
        env=env,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0
    assert "usage" in proc.stdout and "--apply" in proc.stdout


@pytest.mark.parametrize("apply", [False, True])
def test_low_priority_called_once(root, tmp_path, monkeypatch, apply):
    calls = []
    monkeypatch.setattr(
        cli.fsops,
        "set_low_priority",
        lambda: calls.append(1) or {"nice": 19, "io_class": "stub"},
    )
    extra = ["--apply", "--journal", str(tmp_path / "journal")] if apply else []
    assert cli.main([str(root), *_args(tmp_path, *extra)]) == 0
    assert calls == [1]
