#!/usr/bin/env bash
# Create a training venv. The system Python here is 3.14, which is too new for
# torch/vllm — pin to 3.11. Uses `uv` if available (fast), else falls back to pyenv.
set -euo pipefail
cd "$(dirname "$0")/.."

PYVER=3.11

if command -v uv >/dev/null 2>&1; then
  uv venv --python "$PYVER" .venv
  # shellcheck disable=SC1091
  source .venv/bin/activate
  uv pip install -r requirements.txt
else
  echo "uv not found; trying python$PYVER directly"
  if ! command -v "python$PYVER" >/dev/null 2>&1; then
    echo "python$PYVER not installed. Install uv (https://docs.astral.sh/uv/) or pyenv first." >&2
    exit 1
  fi
  "python$PYVER" -m venv .venv
  # shellcheck disable=SC1091
  source .venv/bin/activate
  pip install --upgrade pip
  pip install -r requirements.txt
fi

echo "done. activate with: source .venv/bin/activate"
