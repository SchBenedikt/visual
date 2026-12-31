#!/bin/sh
# Native setup in the checkout (same setup/start/doctor convention as Face).
set -eu
cd "$(dirname "$0")/.."
PYTHON="${VISUAL_PYTHON:-python3}"
"$PYTHON" -c 'import sys; assert (3,11) <= sys.version_info[:2] < (3,14), "Python 3.11–3.13 required"'
"$PYTHON" -m venv .venv
.venv/bin/python -m pip install --upgrade 'setuptools>=84.1' pip
if [ "$(uname -s)" = Linux ]; then
  .venv/bin/python -m pip install torch==2.16.0 torchvision==0.29.2 --index-url https://download.pytorch.org/whl/cpu
  .venv/bin/python -m pip install -c constraints-linux-cpu.txt -e '.[inference,ann,web,dev]'
else
  .venv/bin/python -m pip install -e '.[inference,ann,web,dev]'
fi
.venv/bin/visual ensure-models "$@"
.venv/bin/visual verify-models "$@"
.venv/bin/visual doctor
