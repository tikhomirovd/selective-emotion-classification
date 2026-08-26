#!/usr/bin/env bash
# Train DeBERTa-v3-base on GoEmotions Ekman-7 across 3 seeds and run the
# AutoMAS-lite selective-routing search on top. Outputs land in
# experiments/multiseed_deberta/seed{42,43,44}/ so the existing aggregation
# script can be re-pointed without modifying the RoBERTa results.
#
# Idempotent: per-seed steps are skipped if their checkpoint or best_config
# already exist (matching run_automaslite_multiseed.py's resumable behaviour).
#
# Wall-clock estimate: ~30-60 min training per seed on Apple-Silicon MPS,
# plus ~5 min for the NSGA-II search. Total ~2-3 h.

set -euo pipefail

MODEL_NAME="microsoft/deberta-v3-base"
ROOT="experiments/multiseed_deberta"
SEEDS=(42 43 44)

mkdir -p "${ROOT}"

for SEED in "${SEEDS[@]}"; do
    echo "============================================================"
    echo "[$(date '+%H:%M:%S')] seed=${SEED}: training + search (${MODEL_NAME})"
    echo "============================================================"
    uv run python scripts/run_automaslite_multiseed.py \
        --seed "${SEED}" \
        --root "${ROOT}" \
        --model-name "${MODEL_NAME}"
done

# Aggregate into CSVs with the same shape as the RoBERTa run but with a
# `_deberta` suffix on the output filenames so they don't overwrite the
# main results.
echo "============================================================"
echo "[$(date '+%H:%M:%S')] aggregating multi-seed DeBERTa results"
echo "============================================================"
uv run python scripts/aggregate_automaslite_multiseed.py \
    --root "${ROOT}" \
    --root "data/cache/runs/multiseed_deberta" \
    --suffix "_deberta"

echo "[$(date '+%H:%M:%S')] DeBERTa addendum complete."
echo "Outputs:"
echo "  - data/results/selective_routing_summary_deberta.csv"
echo "  - data/results/selective_routing_per_seed_deberta.csv"
echo "  - data/results/selective_routing_aggregate_deberta.json"
