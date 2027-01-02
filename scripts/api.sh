#!/usr/bin/env bash
set -e
cd "$(dirname "$0")/.."

if [ -f .env ]; then
  set -a
  source .env
  set +a
fi

HOST="${API_HOST:-0.0.0.0}"
PORT="${API_PORT:-8000}"

echo "Starting the API FastAPI on http://${HOST}:${PORT} ..."
uv run uvicorn src.api.main:app --host "$HOST" --port "$PORT" --reload

