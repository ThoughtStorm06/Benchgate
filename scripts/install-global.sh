#!/usr/bin/env bash
set -euo pipefail

# Idempotent global installer for BenchGate on Linux, macOS, and WSL2.
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_ROOT}"

echo "[benchgate] Installing from ${REPO_ROOT}"

if command -v uv >/dev/null 2>&1; then
  if [[ ! -d ".venv" ]]; then
    echo "[benchgate] Creating .venv with uv..."
    uv venv --python 3.12 .venv || uv venv .venv
  fi
  echo "[benchgate] Installing BenchGate editable package with uv..."
  uv pip install --python .venv/bin/python -e .
elif command -v python3 >/dev/null 2>&1; then
  if [[ ! -d ".venv" ]]; then
    echo "[benchgate] Creating .venv with python3 -m venv..."
    python3 -m venv .venv
  fi
  echo "[benchgate] Installing BenchGate editable package with pip..."
  .venv/bin/pip install --upgrade pip
  .venv/bin/pip install -e .
else
  echo "[benchgate] ERROR: Neither 'uv' nor 'python3' was found on PATH." >&2
  exit 1
fi

echo "[benchgate] Installing global launcher..."
.venv/bin/benchgate install-global "$@"

echo "[benchgate] Running environment doctor..."
.venv/bin/benchgate doctor
