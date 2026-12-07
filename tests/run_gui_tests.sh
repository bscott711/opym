#!/bin/sh
# Run the pytest GUI tests (napari needs OpenGL) on a private Xvfb with software GL (Mesa llvmpipe).
#
#   tests/run_gui_tests.sh [pytest args...]        default: tests/test_align_widget.py
#
# Environment:
#   OPYM_TEST_DISPLAY  X display number (default: the first free one from 96).
#   OPYM_UV_ARGS       the `uv run` arguments. Default: an isolated environment that matches the napari
#                      runtime argus-desktop ships (Python 3.12, napari 0.9.2 on Qt 6, zarr 3), so it never
#                      touches this repo's own .venv. For a zarr 2 stack (what bioimaging runs), e.g.
#                        OPYM_UV_ARGS="--isolated --no-project --python 3.12 --with napari[pyqt6]==0.9.2 \
#                          --with zarr<3 --with numcodecs<0.16 --with scipy --with scikit-image --with dask \
#                          --with pytest --with pytest-qt" tests/run_gui_tests.sh
#   NGFF_SYSROOT       sysroot that holds Xvfb (there is no system Xvfb on Argus); default the naparym-live one.
# The package is taken from this checkout through PYTHONPATH=<repo>/src.
set -eu
repo=$(cd "$(dirname "$0")/.." && pwd)
sysroot=${NGFF_SYSROOT:-/home/SDSMT.LOCAL/bscott/opt/naparym-live/current/sysroot}
work=$(mktemp -d "${TMPDIR:-/tmp}/opym-gui-test.XXXXXX")
trap '[ -z "${xvfb:-}" ] || kill "$xvfb" 2>/dev/null; rm -rf "$work"' EXIT INT TERM
num=${OPYM_TEST_DISPLAY:-}
if [ -z "$num" ]; then
    num=96
    while [ -e "/tmp/.X11-unix/X$num" ] || [ -e "/tmp/.X$num-lock" ]; do num=$((num + 1)); done
fi
auth=$work/xauth
touch "$auth"
xauth -f "$auth" add ":$num" . "$(od -An -N16 -tx1 /dev/urandom | tr -d ' \n')"
"$sysroot/usr/bin/Xvfb" ":$num" -screen 0 1700x1000x24 -auth "$auth" -nolisten tcp -noreset >"$work/xvfb.log" 2>&1 &
xvfb=$!
sleep 1
[ $# -gt 0 ] || set -- tests/test_align_widget.py
cd "$repo"
default_args="--isolated --no-project --python 3.12 --with napari[pyqt6]==0.9.2 --with zarr>=3 --with scipy --with scikit-image --with dask --with pytest --with pytest-qt"
# shellcheck disable=SC2086  # the uv arguments are meant to split on spaces
env -u QT_QPA_PLATFORM DISPLAY=:$num XAUTHORITY=$auth LIBGL_ALWAYS_SOFTWARE=1 PYTHONPATH="$repo/src" \
    uv run ${OPYM_UV_ARGS:-$default_args} pytest -q -p no:cacheprovider "$@"
