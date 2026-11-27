#!/usr/bin/env bash
# Build gemmi as a WebAssembly wheel for the Pyodide release pinned in web/build.py.
#
# gemmi is not in the Pyodide distribution and publishes no wasm wheel on PyPI, so the site carries
# its own (web/wheels/). This reproduces it: ~25 s of compilation after a one-off ~1 GB Emscripten
# install. Needs uv (or swap in python -m venv / pip), cmake and ninja.
#
#   web/tools/build_gemmi.sh            # writes web/wheels/gemmi-<ver>-cp314-...-wasm32.whl
#
# Bump GEMMI / PYODIDE together with PYODIDE_VERSION in web/build.py; the wheel's ABI tag must
# match the runtime.
set -euo pipefail

GEMMI=0.7.5
PYODIDE=314.0.8
PYTHON=3.14

here=$(cd "$(dirname "$0")/.." && pwd)
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
cd "$work"

uv venv -q --python "$PYTHON" venv
uv pip install -q --python venv/bin/python pyodide-build
export PATH="$work/venv/bin:$PATH"
pyodide xbuildenv install "$PYODIDE"
pyodide xbuildenv install-emscripten | tee emsdk.log
# shellcheck disable=SC1090
source "$(tr -d '\n' < emsdk.log | grep -o '/[^ `]*emsdk_env.sh' | tail -1)"

url=$(python - "$GEMMI" <<'PY'
import json, sys, urllib.request
meta = json.load(urllib.request.urlopen(f"https://pypi.org/pypi/gemmi/{sys.argv[1]}/json"))
print(next(u["url"] for u in meta["urls"] if u["packagetype"] == "sdist"))
PY
)
curl -sL "$url" | tar xz
cd "gemmi-$GEMMI"

# Three things stand between the sdist and Emscripten:
#  - its CMake asks for nanobind 2.x, and an unpinned build environment now resolves 3.x;
sed -i 's/"nanobind *>=2.4"/"nanobind>=2.4,<3"/' pyproject.toml
#  - Emscripten's <fenv.h> defines no floating-point exception flags, which third_party/half.hpp
#    (half-float map I/O, unused here) names; give them the values half.hpp itself falls back to;
export CXXFLAGS="-DFE_INVALID=0x10 -DFE_DIVBYZERO=0x08 -DFE_OVERFLOW=0x04 -DFE_UNDERFLOW=0x02 -DFE_INEXACT=0x01"
#  - the command-line program and the stub generator cannot be linked/run as wasm side modules.
export SKBUILD_CMAKE_DEFINE="USE_PYTHON=ON;BUILD_GEMMI_PROGRAM=OFF;GENERATE_STUBS=OFF;INSTALL_DEV_FILES=OFF;BUILD_SHARED_LIBS=OFF"

pyodide build . -o "$here/wheels"
ls -l "$here/wheels"
