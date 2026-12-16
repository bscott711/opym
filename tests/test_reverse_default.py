"""The deskew ``reverse`` default is True everywhere opym states or falls back to it.

CPU only: signatures are inspected and the MATLAB sources are parsed as text.
MATLAB and the GPU are never involved.
"""

from __future__ import annotations

import inspect
import re
from pathlib import Path

import pytest

import opym
from opym import petakit

SRC = Path(opym.__file__).resolve().parent

BUILDERS = [
    petakit.submit_remote_deskew_job,
    petakit.live_zarr_parameters,
    petakit.submit_live_frames_job,
]

MATLAB_FILES = [
    "run_live_frames.m",
    "run_live_zarr.m",
    "run_petakit_server.m",
]

_FALLBACK = re.compile(
    r"""(?:getp|safelyGetParam)\(\s*p\s*,\s*'reverse'\s*,\s*(\w+)\s*\)"""
)


@pytest.mark.parametrize("builder", BUILDERS, ids=lambda f: f.__name__)
def test_builder_reverse_default_is_true(builder):
    assert inspect.signature(builder).parameters["reverse"].default is True


@pytest.mark.parametrize("name", MATLAB_FILES)
def test_matlab_reverse_fallback_is_true(name):
    text = (SRC / name).read_text(encoding="utf-8")
    matches = _FALLBACK.findall(text)
    assert len(matches) == 1, (
        f"{name}: expected one 'reverse' fallback call, found {len(matches)}"
    )
    assert matches[0] == "true"


def test_submit_remote_deskew_job_docstring_states_true():
    doc = petakit.submit_remote_deskew_job.__doc__
    assert "reverse : bool, default True" in doc
    assert "reverse : bool, default False" not in doc
