# Ruff style: Compliant
"""Channel alignment: the sidecar contract, the store reader, shifting and exporting.

One place for everything that lines up the channels of a processed store, so no
other repository keeps a copy:

- `opym.align.sidecar`: the schema-1 `<stem>.align.json` (read, locate, write).
- `opym.align.store`: the read-only reader of a processed OME-Zarr store.
- `opym.align.shift`: apply a (z, y, x) shift to a volume.
- `opym.align.export`: write an aligned copy of a store.
- `opym.align.model`: the state behind the aligner widget (no Qt).
- `opym.align.cli`: `opym-align show|export`.
- `opym.align.widget`: the napari dock (needs napari and qtpy; not a light module).

The estimator stays in `opym.register`. Shift convention, used everywhere (sidecar,
widget, viewers, export): a channel's shift is the displacement, in (z, y, x), to ADD
to that channel's positions so it lands on the reference. A feature at position p in
the moving channel is drawn at p + shift; `scipy.ndimage.shift` and napari's
`layer.translate` already mean exactly this.

This package imports no submodule: import the one you need.
"""
