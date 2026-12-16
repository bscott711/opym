"""opym-register command line: `--json`, backend / device flags, the GPU pick.

CPU only; the stores are the synthetic ones of test_register.py.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from opym import register
from test_register import make_store

SRC = str(Path(register.__file__).resolve().parent.parent)

TOP_KEYS = {"schema", "tool_version", "stores"}
STORE_KEYS = {
    "store",
    "ok",
    "error",
    "reference",
    "reference_label",
    "axes",
    "shape_zyx",
    "voxel_um",
    "notes",
    "channels",
    "record",
    "backend",
    "elapsed_s",
    "coarse_level",
    "level",
    "device_name",
    "timings_s",
    "gpu_peak_mb",
    "gpu_alloc_peak_mb",
    "sidecar",
    "written",
    "write_error",
}
CHANNEL_KEYS = {
    "channel",
    "label",
    "shift_um",
    "spread_um",
    "timepoints_used",
    "ncc_before",
    "ncc_after",
    "reliable",
    "reasons",
    "shift_vox",
    "confidence",
}


@pytest.fixture
def shifted_store(tmp_path):
    return make_store(tmp_path / "viewer" / "d_dsr.ome.zarr")


@pytest.fixture(autouse=True)
def _numpy_backend(monkeypatch):
    """The CLI tests run on the CPU and never ask nvidia-smi."""
    monkeypatch.setenv(register.BACKEND_ENV, "numpy")
    # `main` sets CUDA_DEVICE_ORDER; set-then-delete makes monkeypatch undo it
    monkeypatch.setenv("CUDA_DEVICE_ORDER", "x")
    monkeypatch.delenv("CUDA_DEVICE_ORDER")
    # `_pick_gpu` sets CUDA_VISIBLE_DEVICES: same trick, teardown restores the true one
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "x")
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES")


def run_json(capsys, *argv):
    rc = register.main(["--json", *map(str, argv)])
    cap = capsys.readouterr()
    return rc, json.loads(cap.out, parse_constant=_strict), cap


def _strict(name):
    raise AssertionError(f"non-strict JSON constant {name}")


def test_json_of_a_shifted_store(shifted_store, capsys):
    rc, doc, _ = run_json(capsys, shifted_store)
    assert rc == 0
    assert set(doc) == TOP_KEYS and doc["schema"] == 1
    assert isinstance(doc["tool_version"], str)
    (st,) = doc["stores"]
    assert set(st) == STORE_KEYS
    assert st["store"] == str(shifted_store) and st["ok"] is True
    assert st["error"] is None
    assert st["reference"] == 0 and st["reference_label"] == "GFP 488"
    assert st["axes"] == ["z", "y", "x"]
    assert st["shape_zyx"] == list(register.estimate_store(shifted_store).shape_zyx)
    assert len(st["voxel_um"]) == 3 and isinstance(st["notes"], list)
    assert st["backend"] == "numpy" and isinstance(st["elapsed_s"], float)
    assert st["written"] is None and st["write_error"] is None
    assert st["gpu_peak_mb"] is None and st["gpu_alloc_peak_mb"] is None
    assert st["device_name"] is None
    assert isinstance(st["timings_s"]["total"], float)
    assert isinstance(st["level"], int) and isinstance(st["coarse_level"], int)
    (ch,) = st["channels"]
    assert set(ch) == CHANNEL_KEYS
    assert ch["channel"] == 1 and ch["label"] == "mScarlet 561"
    assert ch["reliable"] is True and ch["reasons"] == []
    for k in ("shift_um", "spread_um", "shift_vox"):
        assert len(ch[k]) == 3 and all(isinstance(v, float) for v in ch[k])
    assert ch["timepoints_used"] == [0, 1]
    assert ch["confidence"] == ch["ncc_after"] and ch["ncc_after"] > ch["ncc_before"]
    assert st["sidecar"] == {
        "path": str(register.sidecar_path(shifted_store)),
        "exists": False,
        "method": None,
        "blocker": None,
    }
    # the record survives a JSON round trip as a valid sidecar; dry run wrote nothing
    assert not register.sidecar_path(shifted_store).exists()
    out = Path(shifted_store).parent / "from_json.align.json"
    out.write_text(json.dumps(st["record"]))
    rec = register.read_alignment(out)
    assert rec["method"] == "phase_xcorr" and rec["moving"][0]["channel"] == 1
    assert rec["moving"][0]["shift_um"] == pytest.approx(ch["shift_um"], abs=1e-4)


def test_json_stdout_is_only_the_object(shifted_store, capsys):
    register.main(["--json", str(shifted_store)])
    cap = capsys.readouterr()
    assert cap.out.count("\n") == 1 and cap.out.startswith('{"schema": 1')
    assert "reliable" in cap.err  # the human report went to stderr


def test_json_refused_store(tmp_path, capsys):
    path = make_store(tmp_path / "noise_dsr.ome.zarr", kind="noise")
    rc, doc, _ = run_json(capsys, path)
    assert rc == 1
    (st,) = doc["stores"]
    assert st["ok"] is True and st["record"] is None
    (ch,) = st["channels"]
    assert ch["reliable"] is False and ch["reasons"]
    assert not register.sidecar_path(path).exists()


def test_json_unreadable_store_does_not_stop_the_others(
    shifted_store, tmp_path, capsys
):
    bad = tmp_path / "missing_dsr.ome.zarr"
    rc, doc, _ = run_json(capsys, bad, shifted_store)
    assert rc == 1
    first, second = doc["stores"]
    assert first["ok"] is False and first["error"] and first["store"] == str(bad)
    assert set(first) == STORE_KEYS
    assert first["channels"] == [] and first["record"] is None
    assert first["reference"] is None and first["axes"] == []
    assert second["ok"] is True and second["channels"][0]["reliable"] is True


def test_json_manual_sidecar_blocks_apply_until_force(shifted_store, capsys):
    side = register.sidecar_path(shifted_store)
    est = register.estimate_store(shifted_store)
    manual = register.alignment_record(est)
    manual["method"] = "manual"
    side.write_text(json.dumps(manual))
    rc, doc, _ = run_json(capsys, shifted_store)
    assert rc == 0  # a dry run only informs
    sc = doc["stores"][0]["sidecar"]
    assert sc["exists"] is True and sc["method"] == "manual" and sc["blocker"]
    rc, doc, _ = run_json(capsys, shifted_store, "--apply")
    (st,) = doc["stores"]
    assert rc == 1 and st["written"] is None and st["write_error"]
    assert json.loads(side.read_text())["method"] == "manual"
    rc, doc, _ = run_json(capsys, shifted_store, "--apply", "--force")
    (st,) = doc["stores"]
    assert rc == 0 and st["written"] == str(side) and st["write_error"] is None
    assert register.read_alignment(side)["method"] == "phase_xcorr"


def test_json_apply_writes_and_reports_the_path(shifted_store, capsys):
    rc, doc, _ = run_json(capsys, shifted_store, "--apply")
    side = register.sidecar_path(shifted_store)
    assert rc == 0 and doc["stores"][0]["written"] == str(side)
    assert side.exists()


def test_json_non_finite_numbers_become_null(shifted_store, capsys, monkeypatch):
    real = register.estimate_store

    def nan_estimate(*a, **k):
        est = real(*a, **k)
        est.channels[0].ncc_before = float("nan")
        est.channels[0].spread_um = (float("inf"), 0.0, float("-inf"))
        est.timings_s["bogus"] = float("nan")
        return est

    monkeypatch.setattr(register, "estimate_store", nan_estimate)
    rc, doc, _ = run_json(capsys, shifted_store)
    ch = doc["stores"][0]["channels"][0]  # json.loads above rejected NaN / Infinity
    assert ch["ncc_before"] is None and ch["spread_um"] == [None, 0.0, None]
    assert doc["stores"][0]["timings_s"]["bogus"] is None
    assert rc == 0


def test_jsonable_converts_numpy_and_non_finite():
    import numpy as np

    out = register._jsonable(
        {"a": np.float32(1.5), "b": (np.int64(2), np.nan), "c": np.array([1.0, np.inf])}
    )
    assert out == {"a": 1.5, "b": [2, None], "c": [1.0, None]}
    json.dumps(out, allow_nan=False)


def test_real_subprocess_prints_one_json_object(shifted_store):
    env = {**os.environ, "PYTHONPATH": SRC, register.BACKEND_ENV: "numpy"}
    env.pop("CUDA_VISIBLE_DEVICES", None)
    res = subprocess.run(
        [sys.executable, "-m", "opym.register", "--json", str(shifted_store)],
        capture_output=True,
        text=True,
        env=env,
        timeout=300,
    )
    assert res.returncode == 0, res.stderr
    doc = json.loads(res.stdout, parse_constant=_strict)
    assert doc["schema"] == 1 and doc["stores"][0]["backend"] == "numpy"
    assert res.stdout.strip().count("\n") == 0


def test_human_output_names_the_backend(shifted_store, capsys):
    assert register.main([str(shifted_store)]) == 0
    out = capsys.readouterr().out
    assert "  backend numpy, " in out and " s\n" in out


def test_bad_backend_is_exit_2(shifted_store, monkeypatch, capsys):
    monkeypatch.setenv(register.BACKEND_ENV, "cuda")
    assert register.main([str(shifted_store)]) == 2
    with pytest.raises(SystemExit):  # argparse rejects a bad flag
        register.main([str(shifted_store), "--backend", "cuda"])


def test_backend_flag_overrides_the_environment(shifted_store, capsys, monkeypatch):
    seen = {}
    real = register.estimate_store

    def spy(*a, **k):
        seen.update(k)
        return real(*a, **k)

    monkeypatch.setattr(register, "estimate_store", spy)
    monkeypatch.setenv(register.BACKEND_ENV, "auto")
    monkeypatch.setattr(register, "_pick_gpu", lambda info=None: None)
    register.main([str(shifted_store), "--backend", "numpy", "--device", "cpu"])
    assert seen["backend"] == "numpy" and seen["device"] == "cpu"


# --- the GPU pick ----------------------------------------------------------------


def fake_smi(monkeypatch, stdout=None, exc=None):
    calls = []

    def run(cmd, **kw):
        calls.append((cmd, kw))
        if exc is not None:
            raise exc
        return subprocess.CompletedProcess(cmd, 0, stdout=stdout, stderr="")

    monkeypatch.setattr(register.subprocess, "run", run)
    return calls


def test_pick_gpu_takes_most_free_memory_then_lower_utilisation(monkeypatch, capsys):
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    calls = fake_smi(monkeypatch, "0, 1360, 80\n1, 91000, 5\n")
    note = register._pick_gpu()
    assert os.environ["CUDA_VISIBLE_DEVICES"] == "1" and "GPU 1" in note
    assert "using nvidia-smi GPU 1" in capsys.readouterr().err
    cmd, kw = calls[0]
    assert (
        cmd[0] == "nvidia-smi"
        and "--query-gpu=index,memory.free,utilization.gpu,compute_cap" in cmd
    )
    assert "--format=csv,noheader,nounits" in cmd and kw["timeout"] == 5
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES")
    fake_smi(monkeypatch, "0, 5000, 30\n1, 5000, 10\n2, 100, 0\n")
    register._pick_gpu()
    assert os.environ["CUDA_VISIBLE_DEVICES"] == "1"
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES")


def test_pick_gpu_reports_the_compute_capability(monkeypatch):
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    fake_smi(monkeypatch, "0, 1360, 80, 8.6\n1, 91000, 5, 12.0\n")
    info = {}
    register._pick_gpu(info)
    assert os.environ["CUDA_VISIBLE_DEVICES"] == "1" and info["compute_cap"] == "12.0"
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES")
    fake_smi(monkeypatch, "0, 100, 80\n1, 91000, 5\n")  # an old nvidia-smi: 3 columns
    info = {}
    register._pick_gpu(info)
    assert info["compute_cap"] is None
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES")


def test_pick_gpu_respects_a_set_environment(monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    calls = fake_smi(monkeypatch, "0, 1, 1\n1, 99999, 0\n")
    assert register._pick_gpu() is None
    assert os.environ["CUDA_VISIBLE_DEVICES"] == "0" and not calls


@pytest.mark.parametrize(
    "exc",
    [
        FileNotFoundError("nvidia-smi"),
        subprocess.TimeoutExpired("nvidia-smi", 5),
        subprocess.CalledProcessError(9, "nvidia-smi"),
    ],
)
def test_pick_gpu_without_nvidia_smi_leaves_it_unset(monkeypatch, exc):
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    fake_smi(monkeypatch, exc=exc)
    assert register._pick_gpu() is None
    assert "CUDA_VISIBLE_DEVICES" not in os.environ


def test_pick_gpu_with_garbage_output_leaves_it_unset(monkeypatch):
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    fake_smi(monkeypatch, "No devices were found\n")
    assert register._pick_gpu() is None
    assert "CUDA_VISIBLE_DEVICES" not in os.environ


def test_main_picks_only_when_a_gpu_could_be_used(shifted_store, monkeypatch, capsys):
    picks = []
    real = register.estimate_store  # the backend asked for is not run: numpy only
    monkeypatch.setattr(
        register,
        "estimate_store",
        lambda *a, **k: real(*a, **{**k, "backend": "numpy", "device": None}),
    )
    monkeypatch.setattr(register, "_pick_gpu", lambda info=None: picks.append(1))
    register.main([str(shifted_store)])  # env says numpy
    register.main([str(shifted_store), "--backend", "numpy"])
    assert picks == []
    monkeypatch.setenv(register.BACKEND_ENV, "auto")
    register.main([str(shifted_store), "--device", "cpu"])  # a pinned device
    assert picks == []
    register.main([str(shifted_store)])
    assert picks == [1]


def test_the_pick_is_named_in_device_name(shifted_store, monkeypatch, capsys):
    real = register.estimate_store

    def gpu_like(*a, **k):
        est = real(*a, **{**k, "backend": "numpy", "device": None})
        est.backend, est.device_name = "torch:cuda:0", "Fake GPU"
        return est

    monkeypatch.setattr(register, "estimate_store", gpu_like)
    monkeypatch.setattr(
        register, "_pick_gpu", lambda info=None: "nvidia-smi GPU 1 (9 MiB free)"
    )
    monkeypatch.setenv(register.BACKEND_ENV, "auto")
    rc, doc, cap = run_json(capsys, shifted_store)
    st = doc["stores"][0]
    assert st["device_name"] == "Fake GPU, nvidia-smi GPU 1 (9 MiB free)"
    assert "torch:cuda:0 (Fake GPU, nvidia-smi GPU 1" in cap.err


def test_json_stdout_survives_a_noisy_estimate(shifted_store, capsys, monkeypatch):
    real = register.estimate_store

    def noisy(*a, **k):
        print("progress: stray line from the estimate")
        return real(*a, **k)

    monkeypatch.setattr(register, "estimate_store", noisy)
    rc, doc, cap = run_json(capsys, shifted_store)
    assert rc == 0 and doc["schema"] == 1
    assert "stray line" in cap.err


# --- no useless CUDA context ------------------------------------------------------


def _fake_torch_archs(monkeypatch, archs):
    torch = pytest.importorskip("torch")
    monkeypatch.setattr(torch.cuda, "get_arch_list", lambda: list(archs))


def test_torch_lacks_kernels_names_the_missing_architecture(monkeypatch):
    _fake_torch_archs(monkeypatch, ["sm_75", "sm_86", "sm_90"])
    assert register._torch_lacks_kernels("12.0") == "sm_120"
    assert register._torch_lacks_kernels("8.6") is None
    assert register._torch_lacks_kernels(None) is None
    assert register._torch_lacks_kernels("garbage") is None
    _fake_torch_archs(monkeypatch, ["sm_75", "sm_90", "compute_90"])  # PTX can JIT
    assert register._torch_lacks_kernels("12.0") is None
    assert register._torch_lacks_kernels("8.9") == "sm_89"  # PTX 9.0 is newer


def test_torch_lacks_kernels_accepts_sass_of_the_same_major(monkeypatch):
    ampere_hopper = ["sm_75", "sm_80", "sm_86", "sm_90"]
    _fake_torch_archs(monkeypatch, ampere_hopper)
    assert register._torch_lacks_kernels("8.9") is None  # sm_86 runs on 8.9
    assert register._torch_lacks_kernels("8.0") is None
    _fake_torch_archs(monkeypatch, ["sm_86", "sm_90"])
    assert register._torch_lacks_kernels("8.0") == "sm_80"  # older minor: no
    cu126 = ["sm_50", "sm_60", "sm_70", "sm_75", "sm_80", "sm_86", "sm_90"]
    _fake_torch_archs(monkeypatch, cu126)
    assert register._torch_lacks_kernels("12.0") == "sm_120"
    _fake_torch_archs(monkeypatch, [*ampere_hopper, "sm_100", "sm_120"])
    assert register._torch_lacks_kernels("12.0") is None
    _fake_torch_archs(monkeypatch, ["sm_90a", "sm_80"])  # unparsed entry is skipped
    assert register._torch_lacks_kernels("9.0") == "sm_90"


def test_torch_lacks_kernels_does_not_initialise_cuda():
    torch = pytest.importorskip("torch")
    was = torch.cuda.is_initialized()
    register._torch_lacks_kernels("12.0")
    assert torch.cuda.is_initialized() == was


def test_main_uses_numpy_without_probing_cuda_when_torch_has_no_kernels(
    shifted_store, monkeypatch, capsys
):
    from opym import dealias

    _fake_torch_archs(monkeypatch, ["sm_75", "sm_86"])
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    monkeypatch.setenv(register.BACKEND_ENV, "auto")
    fake_smi(monkeypatch, "0, 91000, 0, 12.0\n")

    def probed():
        raise AssertionError("the CUDA probe must not run")

    monkeypatch.setattr(dealias, "_cuda_usable", probed)
    rc, doc, cap = run_json(capsys, shifted_store)
    st = doc["stores"][0]
    assert rc == 0 and st["backend"] == "numpy"
    assert "torch build has no kernels for this GPU (sm_120); used numpy" in st["notes"]
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES")


def test_main_keeps_a_torch_request_when_torch_has_no_kernels(
    shifted_store, monkeypatch, capsys
):
    """Only "auto" is turned to numpy: "torch" asked for torch (CPU here)."""
    _fake_torch_archs(monkeypatch, ["sm_75"])
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    fake_smi(monkeypatch, "0, 91000, 0, 12.0\n")
    seen = {}
    real = register.estimate_store

    def spy(*a, **k):
        seen.update(k)
        return real(*a, **{**k, "backend": "numpy"})

    monkeypatch.setattr(register, "estimate_store", spy)
    run_json(capsys, shifted_store, "--backend", "torch")
    assert seen["backend"] == "torch"
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES")


def test_main_sets_pci_bus_id_order_before_the_pick(shifted_store, monkeypatch, capsys):
    monkeypatch.delenv("CUDA_DEVICE_ORDER", raising=False)
    order = []
    monkeypatch.setattr(
        register,
        "_pick_gpu",
        lambda info=None: order.append(os.environ.get("CUDA_DEVICE_ORDER")),
    )
    monkeypatch.setenv(register.BACKEND_ENV, "auto")
    real = register.estimate_store
    monkeypatch.setattr(
        register,
        "estimate_store",
        lambda *a, **k: real(*a, **{**k, "backend": "numpy"}),
    )
    run_json(capsys, shifted_store)
    assert order == ["PCI_BUS_ID"]
    monkeypatch.setenv("CUDA_DEVICE_ORDER", "FASTEST_FIRST")  # the user's choice wins
    order.clear()
    run_json(capsys, shifted_store)
    assert order == ["FASTEST_FIRST"]


def test_main_leaves_the_device_order_alone_for_a_callers_own_index(
    shifted_store, monkeypatch, capsys
):
    monkeypatch.delenv("CUDA_DEVICE_ORDER", raising=False)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "1")
    monkeypatch.setenv(register.BACKEND_ENV, "auto")
    real = register.estimate_store
    monkeypatch.setattr(
        register,
        "estimate_store",
        lambda *a, **k: real(*a, **{**k, "backend": "numpy"}),
    )
    run_json(capsys, shifted_store)
    assert "CUDA_DEVICE_ORDER" not in os.environ


def test_gpu_env_is_restored_after_the_pick_tests():
    """Run in a fresh process after the GPU-pick tests: the variable is restored."""
    import subprocess
    import sys

    code = (
        "import os, sys, pytest\n"
        "os.environ.pop('CUDA_VISIBLE_DEVICES', None)\n"
        "os.environ.pop('CUDA_DEVICE_ORDER', None)\n"
        "pytest.main(['-q', '-p', 'no:cacheprovider', sys.argv[1], '-k', 'pick_gpu'])\n"
        "print('LEFT', *(v in os.environ for v in ('CUDA_VISIBLE_DEVICES',\n"
        "                                          'CUDA_DEVICE_ORDER')))\n"
    )
    out = subprocess.run(
        [sys.executable, "-c", code, __file__],
        capture_output=True,
        text=True,
        check=False,
    ).stdout
    assert "LEFT False False" in out, out
