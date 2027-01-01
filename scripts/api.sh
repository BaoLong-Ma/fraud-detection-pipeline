#!/usr/bin/env bash
set -e
cd "$(dirname "$0")/.."

HOST="0.0.0.0"
PORT="8000"

echo "Starting the API FastAPI on http://${HOST}:${PORT} ..."
uv run uvicorn src.api.main:app --host "$HOST" --port "$PORT" --reload

