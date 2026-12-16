# Ruff style: Compliant
"""opym.psf_map: the per-channel PSF map (OPYM_DECON_PSF_MAP).

CPU only. PSF files are tiny ImageJ TIFFs carrying a z spacing; nothing
touches MATLAB, the GPU or a production path.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

import pytest

from opym import psf_map
from opym.psf_map import PsfMapError


@pytest.fixture(autouse=True)
def _no_map(monkeypatch):
    monkeypatch.delenv(psf_map.PSF_MAP_ENV, raising=False)


def _psf(path: Path, spacing: float | None = 0.1, fill: float = 1.0) -> Path:
    import numpy as np
    import tifffile

    meta = {"spacing": spacing, "unit": "um"} if spacing is not None else None
    tifffile.imwrite(
        path,
        np.full((5, 4, 4), fill, np.float32),
        imagej=meta is not None,
        metadata=meta,
    )
    return path


def _map(tmp_path, monkeypatch, *, psfs=None, name="map.json", **extra) -> Path:
    if psfs is None:
        psfs = {
            "488": str(_psf(tmp_path / "psf_488.tif", fill=1.0)),
            "561": str(_psf(tmp_path / "psf_561.tif", fill=2.0)),
        }
    spec = {"version": 1, "key": "excitation_nm", "psfs": psfs, **extra}
    path = tmp_path / name
    path.write_text(json.dumps(spec))
    monkeypatch.setenv(psf_map.PSF_MAP_ENV, str(path))
    return path


# --- parsing ---------------------------------------------------------------


@pytest.mark.parametrize(
    "label, nm",
    [
        ("mNG_488nm", 488),
        ("mScarlet_561nm", 561),
        ("GFP_488", 488),
        ("GFP 488", 488),
        ("CF647_638nm", 638),  # the laser line, not the 647 of the fluor name
        ("Volume_001_CF647_638nm", 638),
        ("488nm", 488),
        ("C0", None),
        ("GFP", None),
        ("T2000", None),  # no separator: not a wavelength
        # real store names carry their suffix
        ("Cell_002_mNG_488nm.ome.zarr", 488),
        ("cell_003_mScarlet_561.ome.zarr", 561),
        ("Cell_004_Electra_405nm.ome.zarr", 405),
        ("Volume_001_CF647_638nm.zarr", 638),
        ("mNG_488nm.OME.ZARR", 488),
        ("mNG_488nm.ome.tif", 488),
        ("mNG_488nm.ome.tiff", 488),
        ("GFP 488.tif", 488),
        ("GFP_488.TIFF", 488),
        ("C0.ome.zarr", None),
    ],
)
def test_excitation_nm_is_the_last_number_of_the_label(label, nm):
    assert psf_map.parse_excitation_nm(label) == nm


# --- no map ------------------------------------------------------------------


def test_unset_or_empty_env_means_no_map(monkeypatch):
    assert psf_map.load_psf_map() is None
    assert psf_map.resolve_channel_psfs(["mNG_488nm"]) is None
    assert psf_map.psf_map_signature() is None
    assert psf_map.psf_ticket_fields(["mNG_488nm"], "/x/psf.tif") == {}
    monkeypatch.setenv(psf_map.PSF_MAP_ENV, "  ")
    assert psf_map.load_psf_map() is None


def test_light_module_imports_nothing_heavy_at_import():
    import subprocess
    import sys

    code = (
        "import sys; import opym.psf_map; "
        "bad = [m for m in ('numpy', 'tifffile', 'ipywidgets', 'opym.petakit') "
        "if m in sys.modules]; assert not bad, bad"
    )
    subprocess.run([sys.executable, "-c", code], check=True)


# --- resolution --------------------------------------------------------------


def test_each_channel_gets_its_own_psf_in_the_order_given(tmp_path, monkeypatch):
    _map(tmp_path, monkeypatch)
    got = psf_map.resolve_channel_psfs(["mScarlet_561nm", "mNG_488nm"])
    assert [p.name for p in got] == ["psf_561.tif", "psf_488.tif"]
    assert all(p.is_absolute() for p in got)


def test_tolerance_just_in_just_out(tmp_path, monkeypatch):
    _map(tmp_path, monkeypatch, tolerance_nm=5)
    assert psf_map.resolve_channel_psfs(["x_493"])[0].name == "psf_488.tif"
    with pytest.raises(PsfMapError, match="x_494"):
        psf_map.resolve_channel_psfs(["x_494"])


def test_two_keys_within_tolerance_is_an_error(tmp_path, monkeypatch):
    psfs = {
        "488": str(_psf(tmp_path / "a.tif")),
        "500": str(_psf(tmp_path / "b.tif")),
    }
    _map(tmp_path, monkeypatch, psfs=psfs, tolerance_nm=20)
    with pytest.raises(PsfMapError, match="more than one"):
        psf_map.resolve_channel_psfs(["x_494"])
    # even an exact hit is ambiguous while another key is that close
    with pytest.raises(PsfMapError, match="more than one"):
        psf_map.resolve_channel_psfs(["x_488"])


def test_no_match_raises_naming_channel_nm_nearest_key_and_map(tmp_path, monkeypatch):
    path = _map(tmp_path, monkeypatch)
    with pytest.raises(PsfMapError) as exc:
        psf_map.resolve_channel_psfs(["mNG_488nm", "CF647_638nm"])
    msg = str(exc.value)
    assert "CF647_638nm" in msg and "638 nm" in msg
    assert "561 nm" in msg  # nearest key
    assert str(path) in msg
    assert "default" in msg


def test_a_label_without_a_wavelength_is_refused_too(tmp_path, monkeypatch):
    _map(tmp_path, monkeypatch)
    with pytest.raises(PsfMapError, match="C1.*no wavelength"):
        psf_map.resolve_channel_psfs(["C1"])


def test_default_is_used_only_when_listed(tmp_path, monkeypatch):
    fallback = _psf(tmp_path / "fallback.tif", fill=3.0)
    _map(tmp_path, monkeypatch, default=str(fallback))
    got = psf_map.resolve_channel_psfs(["CF647_638nm", "C1", "mNG_488nm"])
    assert [p.name for p in got] == ["fallback.tif", "fallback.tif", "psf_488.tif"]


# --- load-time validation ----------------------------------------------------


def test_missing_map_file_is_refused(tmp_path, monkeypatch):
    monkeypatch.setenv(psf_map.PSF_MAP_ENV, str(tmp_path / "nope.json"))
    with pytest.raises(FileNotFoundError, match="nope.json"):
        psf_map.load_psf_map()


def test_bad_json_is_refused(tmp_path, monkeypatch):
    bad = tmp_path / "bad.json"
    bad.write_text("{not json")
    monkeypatch.setenv(psf_map.PSF_MAP_ENV, str(bad))
    with pytest.raises(PsfMapError, match="JSON"):
        psf_map.load_psf_map()


def test_missing_psf_file_is_refused_at_load(tmp_path, monkeypatch):
    _map(tmp_path, monkeypatch, psfs={"488": str(tmp_path / "gone.tif")})
    with pytest.raises(PsfMapError, match="gone.tif"):
        psf_map.load_psf_map()


def test_duplicate_stems_are_refused(tmp_path, monkeypatch):
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    psfs = {
        "488": str(_psf(tmp_path / "a" / "psf.tif")),
        "561": str(_psf(tmp_path / "b" / "psf.tif")),
    }
    _map(tmp_path, monkeypatch, psfs=psfs)
    with pytest.raises(PsfMapError, match="share the file stem 'psf'"):
        psf_map.load_psf_map()


def test_disagreeing_dz_is_refused_at_load(tmp_path, monkeypatch):
    psfs = {
        "488": str(_psf(tmp_path / "a.tif", spacing=0.1)),
        "561": str(_psf(tmp_path / "b.tif", spacing=0.2)),
    }
    _map(tmp_path, monkeypatch, psfs=psfs)
    with pytest.raises(PsfMapError, match="disagree"):
        psf_map.load_psf_map()


@pytest.mark.parametrize(
    "extra, match",
    [
        ({"version": 2}, "version"),
        ({"key": "emission_nm"}, "excitation_nm"),
        ({"tolerance_nm": -1}, "tolerance"),
        ({"psfs": {}}, "non-empty"),
        ({"psfs": {"green": "x"}}, "not a wavelength"),
    ],
)
def test_invalid_map_fields_are_refused(tmp_path, monkeypatch, extra, match):
    path = tmp_path / "m.json"
    spec = {
        "version": 1,
        "key": "excitation_nm",
        "psfs": {"488": str(_psf(tmp_path / "a.tif"))},
    }
    spec.update(extra)
    path.write_text(json.dumps(spec))
    monkeypatch.setenv(psf_map.PSF_MAP_ENV, str(path))
    with pytest.raises(PsfMapError, match=match):
        psf_map.load_psf_map()


def test_one_common_dz_is_exposed(tmp_path, monkeypatch):
    psfs = {
        "488": str(_psf(tmp_path / "a.tif", spacing=0.25)),
        "561": str(_psf(tmp_path / "b.tif", spacing=0.25)),
    }
    _map(tmp_path, monkeypatch, psfs=psfs)
    assert psf_map.load_psf_map().dz_psf == 0.25


# --- signature ---------------------------------------------------------------


def test_signature_is_stable_and_short(tmp_path, monkeypatch):
    _map(tmp_path, monkeypatch)
    sig = psf_map.psf_map_signature()
    assert len(sig) == 8 and int(sig, 16) >= 0
    assert psf_map.psf_map_signature() == sig


def test_signature_changes_when_a_psf_byte_changes_even_with_the_same_mtime(
    tmp_path, monkeypatch
):
    """Negative control: the signature is over CONTENTS, so an edit that keeps
    size and mtime (a restored timestamp) is still seen."""
    _map(tmp_path, monkeypatch)
    psf = tmp_path / "psf_488.tif"
    before = psf_map.psf_map_signature()
    st = psf.stat()
    time.sleep(0.05)  # past the kernel's timestamp granularity: ctime moves
    data = bytearray(psf.read_bytes())
    data[-1] ^= 0xFF
    psf.write_bytes(bytes(data))
    os.utime(psf, ns=(st.st_atime_ns, st.st_mtime_ns))
    assert psf.stat().st_size == st.st_size and psf.stat().st_mtime_ns == st.st_mtime_ns
    assert psf_map.psf_map_signature() != before


def test_signature_ignores_mtime_alone(tmp_path, monkeypatch):
    _map(tmp_path, monkeypatch)
    before = psf_map.psf_map_signature()
    os.utime(tmp_path / "psf_561.tif", (1_000_000_000, 1_000_000_000))
    assert psf_map.psf_map_signature() == before


def test_signature_changes_when_a_key_or_default_or_tolerance_is_added(
    tmp_path, monkeypatch
):
    base = {
        "488": str(_psf(tmp_path / "psf_488.tif")),
        "561": str(_psf(tmp_path / "psf_561.tif", fill=2.0)),
    }
    _map(tmp_path, monkeypatch, psfs=base)
    sig = psf_map.psf_map_signature()
    more = {**base, "638": str(_psf(tmp_path / "psf_638.tif", fill=3.0))}
    _map(tmp_path, monkeypatch, psfs=more)
    assert psf_map.psf_map_signature() != sig
    default = str(_psf(tmp_path / "psf_default.tif", fill=4.0))
    _map(tmp_path, monkeypatch, psfs=base, default=default)
    assert psf_map.psf_map_signature() not in (sig, None)
    _map(tmp_path, monkeypatch, psfs=base, tolerance_nm=9)
    assert psf_map.psf_map_signature() != sig


def test_a_psf_removed_after_load_is_refused_not_ignored(tmp_path, monkeypatch):
    _map(tmp_path, monkeypatch)
    assert psf_map.psf_map_signature()
    (tmp_path / "psf_561.tif").unlink()
    with pytest.raises(PsfMapError, match="psf_561"):
        psf_map.psf_map_signature()


# --- ticket fields -----------------------------------------------------------


def test_ticket_fields_align_with_the_labels(tmp_path, monkeypatch):
    _map(tmp_path, monkeypatch)
    fields = psf_map.psf_ticket_fields(["mScarlet_561nm", "mNG_488nm"], "/x/psf.tif")
    assert fields == {
        "psf_ref": "/x/psf.tif",
        "psf_map_sig": psf_map.psf_map_signature(),
        "psf_wavelengths_nm": [561, 488],
    }
