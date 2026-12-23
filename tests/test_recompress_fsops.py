"""Tests for opym.recompress.fsops (tmp_path only)."""

from __future__ import annotations

import errno
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from opym.recompress import fsops


def _fake(err: int):
    def fake(*_args):
        import ctypes

        ctypes.set_errno(err)
        return -1

    return fake


def test_exchange_swaps_directories(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    (a / "sub").mkdir(parents=True)
    b.mkdir()
    (a / "sub" / "f").write_text("A")
    (b / "g").write_text("B")
    try:
        fsops.exchange(a, b)
    except fsops.ExchangeUnsupported:
        pytest.skip("test file system refuses RENAME_EXCHANGE")
    assert (b / "sub" / "f").read_text() == "A"
    assert (a / "g").read_text() == "B"
    assert not (a / "sub").exists()


@pytest.mark.parametrize("err", [errno.EINVAL, errno.ENOSYS, errno.EOPNOTSUPP])
def test_exchange_unsupported_errnos(tmp_path, monkeypatch, err):
    a, b = tmp_path / "a", tmp_path / "b"
    a.mkdir()
    b.mkdir()
    (a / "f").write_text("A")
    monkeypatch.setattr(fsops, "_renameat2", _fake(err))
    with pytest.raises(fsops.ExchangeUnsupported):
        fsops.exchange(a, b)
    assert (a / "f").read_text() == "A"
    assert list(b.iterdir()) == []


def test_exchange_other_errno_is_plain_oserror(tmp_path, monkeypatch):
    a, b = tmp_path / "a", tmp_path / "b"
    a.mkdir()
    b.mkdir()
    monkeypatch.setattr(fsops, "_renameat2", _fake(errno.EACCES))
    with pytest.raises(OSError) as ei:
        fsops.exchange(a, b)
    assert not isinstance(ei.value, fsops.ExchangeUnsupported)
    assert ei.value.errno == errno.EACCES


def test_exchange_missing_symbol(tmp_path, monkeypatch):
    def missing(*_args):
        raise AttributeError("undefined symbol: renameat2")

    monkeypatch.setattr(fsops, "_renameat2", missing)
    with pytest.raises(fsops.ExchangeUnsupported):
        fsops.exchange(tmp_path, tmp_path)


def test_write_durable_content_mtime_no_part(tmp_path):
    p = tmp_path / "x.json"
    fsops.write_durable(p, b"hello", mtime_ns=1_500_000_000_000_000_000)
    assert p.read_bytes() == b"hello"
    assert p.stat().st_mtime_ns == 1_500_000_000_000_000_000
    assert sorted(x.name for x in tmp_path.iterdir()) == ["x.json"]


def test_write_durable_replace_keeps_old_on_failure(tmp_path, monkeypatch):
    p = tmp_path / "x"
    fsops.write_durable(p, b"old")
    fsops.write_durable(p, b"new")
    assert p.read_bytes() == b"new"

    def boom(*_a, **_k):
        raise OSError("fsync failed")

    monkeypatch.setattr(fsops.os, "fsync", boom)
    with pytest.raises(OSError):
        fsops.write_durable(p, b"newer")
    assert p.read_bytes() == b"new"


def test_remove_tree_nested(tmp_path):
    root = tmp_path / "r"
    (root / "a" / "b").mkdir(parents=True)
    (root / "a" / "b" / "f").write_text("x")
    (root / "g").write_text("y")
    assert fsops.remove_tree(root) is True
    assert not root.exists()


def test_remove_tree_unlinks_symlinks_without_following(tmp_path):
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "keep").write_text("k")
    root = tmp_path / "r"
    root.mkdir()
    (root / "link").symlink_to(outside, target_is_directory=True)
    (root / "flink").symlink_to(outside / "keep")
    assert fsops.remove_tree(root) is True
    assert not root.exists()
    assert (outside / "keep").read_text() == "k"


def test_remove_tree_symlinked_root_raises(tmp_path):
    target = tmp_path / "t"
    target.mkdir()
    (target / "f").write_text("x")
    link = tmp_path / "l"
    link.symlink_to(target, target_is_directory=True)
    with pytest.raises(ValueError):
        fsops.remove_tree(link)
    assert (target / "f").exists()
    assert link.is_symlink()


def test_remove_tree_missing_is_true(tmp_path):
    assert fsops.remove_tree(tmp_path / "nope") is True


def test_remove_tree_stop_leaves_rest(tmp_path):
    root = tmp_path / "r"
    for n in ("a", "b", "c"):
        (root / n).mkdir(parents=True)
        (root / n / "f").write_text(n)
    calls = {"n": 0}

    def stop():
        calls["n"] += 1
        return calls["n"] > 1

    assert fsops.remove_tree(root, stop=stop) is False
    assert root.exists()
    remaining = [p for p in root.rglob("f")]
    assert len(remaining) >= 1


def test_set_low_priority_in_child():
    src = str(Path(fsops.__file__).resolve().parents[2])
    code = (
        "import json, os\n"
        "from opym.recompress import fsops\n"
        "r = fsops.set_low_priority()\n"
        "print(json.dumps({'r': r, 'nice': os.getpriority(os.PRIO_PROCESS, 0)}))\n"
    )
    env = dict(os.environ)
    env["PYTHONPATH"] = src
    out = subprocess.run(
        [sys.executable, "-c", code],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    data = json.loads(out.stdout.strip().splitlines()[-1])
    assert isinstance(data["r"], dict)
    assert data["r"]["nice"] == 19
    assert data["nice"] == 19
    assert "io_class" in data["r"]
