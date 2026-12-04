# Ruff style: Compliant
"""Per-channel PSF selection: which PSF file each channel is deconvolved with.

Production carries one PSF (`OPYM_DECON_PSF`). When `OPYM_DECON_PSF_MAP` names
a JSON file, every channel is resolved from ITS OWN label (`mNG_488nm`,
`GFP 488`, `CF647_638nm`) by its excitation wavelength, the only wavelength
the raw stores record (the laser line in the store name). Unset or empty:
`load_psf_map`, `resolve_channel_psfs` and `psf_map_signature` all return
None and every caller keeps today's code path, tickets and fingerprints.

Map file::

    {"version": 1, "key": "excitation_nm", "tolerance_nm": 5,
     "psfs": {"488": "/abs/psf_488.tif", "561": "/abs/psf_561.tif"},
     "default": null}

A channel takes the entry within `tolerance_nm` of its parsed wavelength (two
entries within tolerance is an error); else `default` if the map lists one;
else `PsfMapError` naming the channel, the parsed nm, the nearest key and the
map file. There is no fallback to `OPYM_DECON_PSF` and none to deskew-only.

The whole map is checked when it is loaded, not when the first ticket fails:
every file exists, the PSF file stems are distinct (PetaKit5D names the
generated PSF and back projector after the stem, so two channels with the
same stem would silently share them) and the PSFs agree on one z step (a
batch ticket carries one `dz_psf`).

`psf_map_signature` is part of the decon fingerprint (opym.decon_config): a
short hash of the PSF file CONTENTS, the keys, the tolerance, the default
and the z step, so editing a mapped PSF re-fingerprints every dataset made
with the map.

Light module (stdlib only); `opym.petakit.resolve_psf_dz` is imported inside
the function that needs it.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
from dataclasses import dataclass, field
from pathlib import Path

PSF_MAP_ENV = "OPYM_DECON_PSF_MAP"
SUPPORTED_VERSION = 1
DEFAULT_TOLERANCE_NM = 5.0

# The LAST number of the label: `CF647_638nm` is the 638 nm laser line, not 647.
_NM_RE = re.compile(r"(?:^|[_ ])(\d{3,4})(?:nm)?$", re.IGNORECASE)


# A store or file suffix is not part of the label (`Cell_002_mNG_488nm.ome.zarr`).
_SUFFIX_RE = re.compile(r"\.(?:ome\.zarr|zarr|ome\.tiff?|tiff?)$", re.IGNORECASE)


class PsfMapError(ValueError):
    """The PSF map is invalid, or a channel has no PSF in it."""


def parse_excitation_nm(label: str) -> int | None:
    """The laser line in a channel label, in nm, or None.

    `mNG_488nm`, `GFP_488`, `GFP 488` -> 488; `CF647_638nm` -> 638; `C0` -> None.
    A trailing `.ome.zarr`, `.zarr`, `.ome.tif(f)` or `.tif(f)` is ignored, so
    `Cell_002_mNG_488nm.ome.zarr` -> 488.
    """
    m = _NM_RE.search(_SUFFIX_RE.sub("", str(label).strip()))
    return int(m.group(1)) if m else None


def _fmt_nm(value: float) -> str:
    return str(int(value)) if float(value) == int(value) else str(value)


def _stat_key(path: Path) -> tuple[int, int, int]:
    """Size, mtime and ctime (ns): ctime moves on any write even when mtime
    is put back, so a restored mtime cannot hide an edit."""
    st = path.stat()
    return (st.st_size, st.st_mtime_ns, st.st_ctime_ns)


_HASHES: dict[tuple[str, tuple[int, int, int]], str] = {}


def _content_hash(path: Path) -> str:
    """First 12 hex chars of the sha256 of the file's bytes, cached per
    (path, size, mtime, ctime) so repeated fingerprint calls cost one stat."""
    key = (str(path), _stat_key(path))
    got = _HASHES.get(key)
    if got is None:
        h = hashlib.sha256()
        with open(path, "rb") as fh:
            for block in iter(lambda: fh.read(1 << 20), b""):
                h.update(block)
        got = _HASHES[key] = h.hexdigest()[:12]
    return got


@dataclass
class PsfMap:
    path: Path
    tolerance_nm: float
    psfs: dict[float, Path]  # excitation nm -> resolved PSF file
    default: Path | None
    dz_psf: float
    # (path, stat key) of the map file and every PSF it names at load time
    stats: list[tuple[Path, tuple[int, int, int]]] = field(default_factory=list)

    def files(self) -> list[Path]:
        out = list(self.psfs.values())
        if self.default is not None:
            out.append(self.default)
        return out

    def resolve(self, label: str) -> Path:
        """The PSF for one channel label; `PsfMapError` when it has none."""
        nm = parse_excitation_nm(label)
        nearest = None
        if nm is not None:
            nearest = min(self.psfs, key=lambda k: (abs(k - nm), k))
            within = sorted(k for k in self.psfs if abs(k - nm) <= self.tolerance_nm)
            if len(within) > 1:
                raise PsfMapError(
                    f"channel {label!r} (parsed {nm} nm) is within "
                    f"{_fmt_nm(self.tolerance_nm)} nm of more than one key in "
                    f"{self.path}: {[_fmt_nm(k) for k in within]}. Narrow "
                    "tolerance_nm or space the keys further apart."
                )
            if within:
                return self.psfs[within[0]]
        if self.default is not None:
            return self.default
        parsed = f"{nm} nm" if nm is not None else "no wavelength found"
        near = f"{_fmt_nm(nearest)} nm" if nearest is not None else "none"
        raise PsfMapError(
            f"No PSF for channel {label!r} ({parsed}; nearest key {near}, "
            f"tolerance {_fmt_nm(self.tolerance_nm)} nm) in {self.path} and the "
            "map has no 'default'. Add an entry or a default; there is no "
            "fallback to OPYM_DECON_PSF and no silent deskew-only."
        )

    def signature(self) -> str:
        """8 hex chars over the PSF file contents, keys, tolerance, default
        and z step. Mtimes are not part of it."""
        body = {
            "psfs": [
                [_fmt_nm(k), _content_hash(p)] for k, p in sorted(self.psfs.items())
            ],
            "default": None if self.default is None else _content_hash(self.default),
            "tolerance_nm": self.tolerance_nm,
            "dz_psf": self.dz_psf,
        }
        text = json.dumps(body, sort_keys=True, separators=(",", ":"))
        return hashlib.sha1(text.encode()).hexdigest()[:8]


_LOADED: dict[str, PsfMap] = {}


def _fresh(pm: PsfMap) -> bool:
    try:
        return all(_stat_key(p) == k for p, k in pm.stats)
    except OSError:
        return False


def _parse(path: Path) -> PsfMap:
    try:
        spec = json.loads(path.read_text())
    except (OSError, ValueError) as exc:
        raise PsfMapError(f"{PSF_MAP_ENV}={path}: cannot read as JSON: {exc}") from exc
    if not isinstance(spec, dict):
        raise PsfMapError(f"{path}: the top level must be a JSON object")
    if spec.get("version") != SUPPORTED_VERSION:
        got = spec.get("version")
        raise PsfMapError(f"{path}: 'version' must be {SUPPORTED_VERSION}, got {got!r}")
    if spec.get("key", "excitation_nm") != "excitation_nm":
        raise PsfMapError(
            f"{path}: 'key' must be 'excitation_nm', got {spec.get('key')!r} "
            "(emission wavelength is not recorded in a raw store)"
        )
    try:
        tolerance = float(spec.get("tolerance_nm", DEFAULT_TOLERANCE_NM))
    except (TypeError, ValueError):
        raise PsfMapError(f"{path}: 'tolerance_nm' must be a number") from None
    if tolerance < 0:
        raise PsfMapError(f"{path}: 'tolerance_nm' must be >= 0")
    raw_psfs = spec.get("psfs")
    if not isinstance(raw_psfs, dict) or not raw_psfs:
        raise PsfMapError(f"{path}: 'psfs' must be a non-empty object of nm -> file")

    def as_file(value, what: str) -> Path:
        if not isinstance(value, str) or not value.strip():
            raise PsfMapError(f"{path}: {what} must be a file path string")
        p = Path(value).expanduser()
        if not p.is_absolute():
            p = path.parent / p
        if not p.is_file():
            raise PsfMapError(f"{path}: {what} points at {p}, which is not a file")
        return p.resolve()

    psfs: dict[float, Path] = {}
    for key, value in raw_psfs.items():
        try:
            nm = float(key)
        except (TypeError, ValueError):
            raise PsfMapError(
                f"{path}: key {key!r} is not a wavelength in nm"
            ) from None
        if nm in psfs:
            raise PsfMapError(f"{path}: wavelength {key!r} is listed twice")
        psfs[nm] = as_file(value, f"the PSF for {key} nm")
    default = None
    if spec.get("default") is not None:
        default = as_file(spec["default"], "'default'")

    files = [*psfs.values(), *([default] if default is not None else [])]
    stems: dict[str, Path] = {}
    for f in files:
        if f.stem in stems:
            raise PsfMapError(
                f"{path}: {stems[f.stem]} and {f} share the file stem {f.stem!r}; "
                "PetaKit5D names the generated PSF and back projector after the "
                "stem, so they would silently share one. Give each PSF its own name."
            )
        stems[f.stem] = f

    from opym.petakit import resolve_psf_dz  # heavy; only when a map is set

    try:
        dz = resolve_psf_dz(files)
    except ValueError as exc:
        raise PsfMapError(f"{path}: {exc}") from exc

    return PsfMap(
        path=path,
        tolerance_nm=tolerance,
        psfs=psfs,
        default=default,
        dz_psf=dz,
        stats=[(path, _stat_key(path)), *((f, _stat_key(f)) for f in files)],
    )


def load_psf_map() -> PsfMap | None:
    """The map `OPYM_DECON_PSF_MAP` names, validated, or None when it is
    unset or empty. A missing or invalid map raises (`FileNotFoundError`,
    `PsfMapError`). Cached until the map file or any PSF it names changes."""
    raw = os.environ.get(PSF_MAP_ENV, "").strip()
    if not raw:
        return None
    path = Path(raw).expanduser()
    if not path.is_file():
        raise FileNotFoundError(
            f"{PSF_MAP_ENV} points at {path}, which is not a file. Refusing to "
            f"fall back to the single PSF silently -- unset it to run without a map."
        )
    path = path.resolve()
    cached = _LOADED.get(str(path))
    if cached is not None and _fresh(cached):
        return cached
    pm = _LOADED[str(path)] = _parse(path)
    return pm


def resolve_channel_psfs(labels: list[str]) -> list[Path] | None:
    """One PSF per channel label, in the order given (the order the ticket
    will use), or None when no map is set (callers then use `OPYM_DECON_PSF`
    unchanged). Raises `PsfMapError` naming the first channel without a PSF."""
    pm = load_psf_map()
    if pm is None:
        return None
    return [pm.resolve(label) for label in labels]


def psf_map_signature() -> str | None:
    """None when no map is set, else the 8-hex content signature that the
    decon fingerprint appends as `_s<sig>`."""
    pm = load_psf_map()
    return None if pm is None else pm.signature()


def psf_ticket_fields(labels: list[str], psf_ref: str | Path | None) -> dict:
    """The extra ticket parameters of a map-active run, aligned with
    `labels`: `psf_ref` (the `OPYM_DECON_PSF` file the registry and
    `.opym_live.json` name), `psf_map_sig` and `psf_wavelengths_nm`. Empty
    when no map is set, so a ticket made without a map is unchanged."""
    sig = psf_map_signature()
    if sig is None:
        return {}
    return {
        "psf_ref": None if psf_ref is None else str(psf_ref),
        "psf_map_sig": sig,
        "psf_wavelengths_nm": [parse_excitation_nm(label) for label in labels],
    }
