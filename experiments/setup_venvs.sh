#!/usr/bin/env bash
# Create pinned Transformers-release virtual environments under ignored .runtime/.
# Requires network access for the initial package download (~3 x torch CPU + transformers).
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
mkdir -p "$ROOT/.runtime/venvs"
for VER in 5.3.0 5.15.1 5.27.1; do
  VENV="$ROOT/.runtime/venvs/tf-$VER"
  if [ ! -x "$VENV/bin/python" ]; then
    uv venv --python 3.12 "$VENV"
  fi
  uv pip install --python "$VENV/bin/python" \
    --index-url https://download.pytorch.org/whl/cpu \
    --extra-index-url https://pypi.org/simple \
    "torch==2.9.1" "transformers==$VER"
done
echo "pinned venvs ready under $ROOT/.runtime/venvs"
