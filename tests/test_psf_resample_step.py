# Ruff style: Compliant
"""PROC-F2 and PROC-F5 (docs/review/2026-11-review.md).

CPU only: tickets are written to a tmp queue, and the MATLAB sources are parsed
as text. MATLAB and the GPU are never involved.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

import opym
from opym import petakit

SRC = Path(opym.__file__).resolve().parent

# --------------------------------------------------------------------------
# PROC-F2: a PSF (decon) with zarr_input=True is refused
# --------------------------------------------------------------------------


def _submit(tmp_path: Path, **kwargs):
    data_dir = tmp_path / "data"
    data_dir.mkdir(exist_ok=True)
    return petakit.submit_remote_deskew_job(
        input_target=data_dir,
        z_step_um=0.5,
        queue_dir=tmp_path / "queue",
        **kwargs,
    )


@pytest.mark.parametrize("psf_kw", ["psf_path", "psf_paths"])
def test_psf_with_zarr_input_is_refused(tmp_path, psf_kw):
    psf = tmp_path / "psf.tif"
    psf.touch()
    value = psf if psf_kw == "psf_path" else [psf]
    with pytest.raises(ValueError, match="zarr_input=True"):
        _submit(tmp_path, zarr_input=True, channel_patterns=["CH00"], **{psf_kw: value})
    # Refused before anything was created or written.
    assert not (tmp_path / "queue").exists()


def test_zarr_input_without_psf_and_psf_without_zarr_input_still_work(tmp_path):
    """The guard must not catch the two combinations production uses."""
    psf = tmp_path / "psf.tif"
    psf.touch()
    no_psf = json.loads(_submit(tmp_path, zarr_input=True).read_text())["parameters"]
    assert no_psf["input_axis_order"] == "zxy"
    assert "psf_path" not in no_psf

    with_psf = json.loads(
        _submit(tmp_path, zarr_input=False, psf_path=psf, dz_psf=0.1).read_text()
    )["parameters"]
    assert with_psf["input_axis_order"] == "yxz"
    assert with_psf["psf_path"] == str(psf.resolve())


# --------------------------------------------------------------------------
# PROC-F5: every route resamples the PSF to the data's z step
# --------------------------------------------------------------------------


def _psf_gen_calls(name: str) -> list[list[str]]:
    """Argument lists (split on top-level commas) of each psf_gen_new( call."""
    text = (SRC / name).read_text()
    calls = []
    for m in re.finditer(r"\bpsf_gen_new\(", text):
        depth, args, cur = 1, [], ""
        for ch in text[m.end() :]:
            if ch == "(":
                depth += 1
            elif ch == ")":
                depth -= 1
                if depth == 0:
                    args.append(cur.strip())
                    break
            if ch == "," and depth == 1:
                args.append(cur.strip())
                cur = ""
            else:
                cur += ch
        calls.append(args)
    return calls


# The expression each route passes as psf_gen_new's data z step: the data's own
# z step (the ticket's z_step_um), never scaled by sin(SkewAngle).
ROUTES = {
    "run_gpu_pipeline.m": "pr.z_step_um",
    "run_live_zarr.m": "dz",
    "run_live_frames.m": "dz",
}


@pytest.mark.parametrize("name,expected", sorted(ROUTES.items()))
def test_route_resamples_psf_to_the_data_z_step(name, expected):
    calls = _psf_gen_calls(name)
    assert calls, f"{name}: no psf_gen_new call found"
    for args in calls:
        assert args[2] == expected, f"{name}: psf_gen_new data z step is {args[2]!r}"


def test_live_routes_take_dz_from_the_ticket_z_step():
    for name in ("run_live_zarr.m", "run_live_frames.m"):
        assert re.search(
            r"^dz\s*=\s*getp\(p,\s*'z_step_um'", (SRC / name).read_text(), re.M
        ), name


@pytest.mark.parametrize("name", sorted(ROUTES))
def test_no_route_scales_the_psf_step_by_sine_of_the_angle(name):
    text = re.sub(r"%.*", "", (SRC / name).read_text())  # drop comments
    assert "dz_ratio" not in text
    assert "dz_data_skewed" not in text
