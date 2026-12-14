#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RAG_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
VENV_DIR="$(cd "$RAG_DIR/.." && pwd)/.venv"

export PYTHONPATH="$RAG_DIR"
HOST="${APP_HOST:-127.0.0.1}"
PORT="${APP_PORT:-8000}"

exec "$VENV_DIR/bin/uvicorn" app.main:app --host "$HOST" --port "$PORT"
