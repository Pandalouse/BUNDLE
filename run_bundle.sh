#!/usr/bin/env bash
# Start the SAXS/WAXS BUNDLE launcher (Linux / macOS).
# Uses $PYTHON if set (e.g. PYTHON=~/venvs/saxs/bin/python ./run_bundle.sh), else python3.
cd "$(dirname "$0")"
PY="${PYTHON:-python3}"
if ! "$PY" -c "import tkinter" 2>/dev/null; then
    echo "tkinter is missing. Install it, e.g.:  sudo apt install python3-tk"
    exit 1
fi
exec "$PY" saxs_bundle.py "$@"
