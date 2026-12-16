# Ruff style: Compliant
"""`opym-align`: show a store in napari with the alignment widget, and export the
aligned copy. The automatic estimate is `opym-register` (no `estimate` here).

    opym-align show STORE [--level N]      napari with the alignment dock
    opym-align export STORE [--out PATH] [--snap]

Exit 0 on success, 1 on an error (message on stderr).
"""

from __future__ import annotations

import argparse
import sys

from . import sidecar
from .store import NotAStore, Store


def _cmd_export(args) -> int:
    from .export import ExportError, default_out_path, export_aligned

    store = Store.open(args.store)
    record = sidecar.load_for_store(args.store)
    if record is None:
        print(
            "opym-align: this store has no saved alignment "
            "(run `opym-register --apply` or use `opym-align show`)",
            file=sys.stderr,
        )
        return 1
    out = args.out or default_out_path(store)
    try:
        path = export_aligned(
            store,
            record,
            out,
            snap=args.snap,
            progress=lambda d, n: print(f"{d}/{n}", file=sys.stderr),
        )
    except ExportError as e:
        print(f"opym-align: {e}", file=sys.stderr)
        return 1
    print("wrote", path)
    return 0


def _cmd_show(args) -> int:
    try:
        import napari

        from .widget import attach, show_layers
    except ImportError as e:
        print(
            "opym-align: show needs napari and qtpy "
            f"(argus-desktop's napari runtime has them): {e}",
            file=sys.stderr,
        )
        return 1
    store = Store.open(args.store)
    viewer = napari.Viewer(title=f"opym-align: {store.name}")
    attach(viewer, store, show_layers(viewer, store, args.level))
    napari.run()
    return 0


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="opym-align", description=__doc__.split("\n\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    x = sub.add_parser(
        "export", help="write an aligned copy of the store from its saved alignment"
    )
    x.add_argument("store")
    x.add_argument(
        "--out",
        default=None,
        help="default: <name>_aligned.ome.zarr beside the sidecar",
    )
    x.add_argument(
        "--snap",
        action="store_true",
        help="round the shift to whole voxels (no interpolation)",
    )
    x.set_defaults(fn=_cmd_export)
    s = sub.add_parser(
        "show", help="open the store in napari with the alignment widget"
    )
    s.add_argument("store")
    s.add_argument("--level", type=int, default=None)
    s.set_defaults(fn=_cmd_show)
    return p


def main(argv=None) -> int:
    args = _build_parser().parse_args(argv)
    try:
        return args.fn(args)
    except (NotAStore, sidecar.AlignmentError) as err:
        print(f"opym-align: {err}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
