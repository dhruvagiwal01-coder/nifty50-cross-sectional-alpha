#!/bin/bash
# ==============================================================================
# Quick Status / Dashboard Viewer
# Shows current portfolio value, real-time gain/loss, and benchmark comparison
# ==============================================================================

# Canonicalize script directory by resolving any symlinks
SOURCE="${BASH_SOURCE[0]}"
while [ -h "$SOURCE" ]; do
  DIR="$( cd -P "$( dirname "$SOURCE" )" >/dev/null 2>&1 && pwd )"
  SOURCE="$(readlink "$SOURCE")"
  [[ $SOURCE != /* ]] && SOURCE="$DIR/$SOURCE"
done
SCRIPT_DIR="$( cd -P "$( dirname "$SOURCE" )" >/dev/null 2>&1 && pwd )"
REPO_DIR="$( cd -P "$SCRIPT_DIR/.." >/dev/null 2>&1 && pwd )"
PROJECTS_DIR="$( cd -P "$SCRIPT_DIR/../.." >/dev/null 2>&1 && pwd )"

export MPLCONFIGDIR="/tmp/matplotlib"
export MPLBACKEND="Agg"

# Use repo or parent virtualenv if available
if [ -x "$REPO_DIR/.venv/bin/python3" ]; then
    PYTHON_BIN="$REPO_DIR/.venv/bin/python3"
elif [ -x "$PROJECTS_DIR/.venv/bin/python3" ]; then
    PYTHON_BIN="$PROJECTS_DIR/.venv/bin/python3"
elif command -v python3 >/dev/null 2>&1; then
    PYTHON_BIN="$(command -v python3)"
else
    PYTHON_BIN="/opt/homebrew/bin/python3"
fi

"$PYTHON_BIN" "$SCRIPT_DIR/dashboard.py" "$@"
