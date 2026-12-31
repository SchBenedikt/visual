#!/bin/sh
# Start either local backend or frontend in this terminal. No token disclosure.
set -eu
cd "$(dirname "$0")/.."
case "${1:-service}" in
  service)
    shift || true
    exec .venv/bin/visual serve "$@"
    ;;
  web)
    shift
    exec .venv/bin/python -m streamlit run visual_web/app.py --server.address=127.0.0.1 "$@"
    ;;
  doctor)
    exec .venv/bin/visual doctor
    ;;
  *) echo "Usage: scripts/start.sh [service|web|doctor]" >&2; exit 2 ;;
esac
