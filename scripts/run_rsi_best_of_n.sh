#!/usr/bin/env bash

set -euo pipefail

run_id=$(date +%Y%m%d-%H%M%S)
for n in 1 3; do
  .venv/bin/python scripts/run_rsi_experiment.py \
    --dataset datasets/mini-dataset \
    --agent-config configs/agents/mini_swe_v2.yaml \
    --model-config configs/models/local_qwen35-9b.yaml \
    --experiment-config "configs/experiments/rsi_v2_best_of_${n}.yaml" \
    --workers 5 \
    --output "results/rsi-debugging-qwen9b-best-of-${n}-${run_id}" \
    || break
done