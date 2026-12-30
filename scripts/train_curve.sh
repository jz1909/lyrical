#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

for size in 1 5 all; do
  if [ "$size" = all ]; then hours=""; else hours="--hours $size"; fi
  PYTHONPATH=evals:train uv run python train/train.py data/runs/$size $hours
  PYTHONPATH=evals:train uv run python evals/run.py data/datasets/m4singer/m4singer \
    --checkpoint data/runs/$size/last.pt -o data/eval/ft-$size.json
done