#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

if [ -x "$HOME/.venvs/firesense/bin/python" ]; then
    PYTHON_BIN="$HOME/.venvs/firesense/bin/python"
elif [ -x "$SCRIPT_DIR/.venv/bin/python" ]; then
    PYTHON_BIN="$SCRIPT_DIR/.venv/bin/python"
else
    PYTHON_BIN="python3"
fi

PORT="${PORT:-7860}"
echo "Starting FireSense Local API on http://localhost:${PORT}"
echo "Python: ${PYTHON_BIN}"
exec "$PYTHON_BIN" -m uvicorn main:app --host 0.0.0.0 --port "$PORT"
