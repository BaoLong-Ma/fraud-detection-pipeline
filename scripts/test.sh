#!/usr/bin/env bash
set -e
cd "$(dirname "$0")/.."

if [ -f .env ]; then
  set -a
  source .env
  set +a
fi

echo "Starting the tests..."
uv run pytest -v
echo "TESTS OK !"