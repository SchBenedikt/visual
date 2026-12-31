#!/bin/sh
# Native setup in the checkout (same setup/start/doctor convention as Face).
set -eu
cd "$(dirname "$0")/.."
PYTHON="${VISUAL_PYTHON:-python3}"
"$PYTHON" -c 'import sys; assert (3,11) <= sys.version_info[:2] < (3,14), "Python 3.11–3.13 required"'
"$PYTHON" -m venv .venv
.venv/bin/python -m pip install --upgrade 'setuptools>=84.1' pip
.venv/bin/python -m pip install -e '.[inference,ann,web,dev]'
.venv/bin/visual download-models "$@"
.venv/bin/visual verify-models "$@"
.venv/bin/visual doctor
