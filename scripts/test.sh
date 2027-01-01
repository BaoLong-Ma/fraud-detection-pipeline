#!/usr/bin/env bash
set -e
cd "$(dirname "$0")/.."

echo "Starting the tests..."
uv run pytest -v
echo "TESTS OK !"