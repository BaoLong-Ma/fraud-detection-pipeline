#!/usr/bin/env bash
set -e
cd "$(dirname "$0")/.."

echo "Starting the model training ..."
uv run python -m src.training.train
echo "Training finished !"
