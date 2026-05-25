#!/usr/bin/env bash
# End-to-end reproduction of all paper artifacts from a clean checkout.
#
# Three pipelines, each step idempotent (skips if its target file exists):
#
#   0. Baseline encoder (RoBERTa-base on GoEmotions, seed 42 — used by the
#      conformal evaluation as well as Table 1's "RoBERTa-base" row).
#
#   A. Multi-seed AutoMAS-lite (seeds 43, 44; seed 42 is the same RoBERTa
#      baseline plus an NSGA-II search). For each seed:
#        1. Train RoBERTa-base on GoEmotions   (~30-45 min on M4 Max MPS)
#        2. NSGA-II search on cached logits    (~2-3 min)
#      Aggregated into data/results/automaslite_summary.csv.
#
#   B. Multi-seed conformal eval (seeds 42, 43 × {ge, ed, cedr}).
#      Aggregated into data/results/conformal_summary.csv.
#
# Total ETA when nothing is precomputed:
#   - 0: ~30 min (RoBERTa-base + XLM-R for CEDR)
#   - A: 2 × (~35 min train + ~3 min search) ≈ 1.3 h
#   - B: 2 seeds × {ge, ed, cedr} × ~30 s inference ≈ 5 min
#   Grand total ≈ 2 h plus dataset-download time on first run.
#
# Per-job logs:
#   experiments/multiseed/seed{S}/run.log
#   experiments/e13/logs/{seed{S}}__{ds}.log
#
# Usage:
#   caffeinate -dim nohup bash scripts/run_paper_overnight.sh \
#     > /tmp/paper_overnight.out 2>&1 &
#
# Stop (resumable on next run):
#   pkill -f run_paper_overnight.sh
#   pkill -f run_automaslite_multiseed.py
#   pkill -f exp13_conformal_eval.py
#   pkill -f train_baseline

set -euo pipefail

cd "$(dirname "$0")/.."

AUTOMASLITE_SEEDS=(43 44)
CONFORMAL_SEEDS=(42 43)
CONFORMAL_DATASETS=(ge ed cedr)

mkdir -p experiments/multiseed experiments/e13/logs data/results

stamp() { date "+%Y-%m-%dT%H:%M:%S"; }
echo "=== [$(stamp)] paper overnight runner started ==="

run_or_skip() {
  # $1: human-readable label, $2: target sentinel path, $3+: command
  local label="$1" target="$2"
  shift 2
  if [ -f "$target" ]; then
    echo "=== [$(stamp)] SKIP ${label} — already exists: ${target} ==="
    return 0
  fi
  echo "=== [$(stamp)] START ${label} ==="
  "$@"
  echo "=== [$(stamp)] DONE  ${label} ==="
}

# -- Pipeline 0: baseline encoder (seed 42) --------------------------------
ckpt42=$(ls -d experiments/single_model_roberta/checkpoint-* 2>/dev/null | head -1 || true)
if [ -z "$ckpt42" ]; then
  echo "=== [$(stamp)] START baseline RoBERTa-base (seed 42) ==="
  uv run python scripts/train_baseline.py
  echo "=== [$(stamp)] DONE  baseline RoBERTa-base ==="
else
  echo "=== [$(stamp)] SKIP baseline RoBERTa-base — checkpoint exists ==="
fi

# -- Pipeline A: multi-seed AutoMAS-lite -----------------------------------
for seed in "${AUTOMASLITE_SEEDS[@]}"; do
  seed_dir="experiments/multiseed/seed${seed}"
  target="${seed_dir}/best_automaslite_config.json"
  log_file="${seed_dir}/run.log"
  mkdir -p "${seed_dir}"
  run_or_skip "AutoMAS-lite seed=${seed}" "${target}" \
    bash -c "uv run python scripts/run_automaslite_multiseed.py --seed ${seed} > '${log_file}' 2>&1"
done

echo "[$(stamp)] aggregating AutoMAS-lite multi-seed artifacts..."
uv run python scripts/aggregate_automaslite_multiseed.py --include-seed42 || true

# -- Pipeline B: multi-seed conformal --------------------------------------
for seed in "${CONFORMAL_SEEDS[@]}"; do
  for ds in "${CONFORMAL_DATASETS[@]}"; do
    out_dir="experiments/e13/seed${seed}"
    mkdir -p "${out_dir}"
    target="${out_dir}/coverage_risk_${ds}.csv"
    log_file="experiments/e13/logs/seed${seed}__${ds}.log"
    if [ -f "$target" ]; then
      echo "=== [$(stamp)] SKIP conformal seed=${seed} ${ds} — exists: ${target} ==="
      continue
    fi
    echo "=== [$(stamp)] START conformal seed=${seed} ${ds} ==="
    uv run python scripts/exp13_conformal_eval.py \
      --datasets "${ds}" --seed "${seed}" > "${log_file}" 2>&1
    # exp13 writes flat files into experiments/e13/; move into per-seed dir.
    for ext in csv json; do
      for kind in coverage_risk per_class_coverage set_size_dist calibration_meta; do
        src="experiments/e13/${kind}_${ds}.${ext}"
        if [ -f "${src}" ]; then
          mv "${src}" "${out_dir}/${kind}_${ds}.${ext}"
        fi
      done
    done
    echo "=== [$(stamp)] DONE  conformal seed=${seed} ${ds} ==="
  done
done

echo "[$(stamp)] aggregating conformal multi-seed artifacts..."
uv run python scripts/aggregate_conformal_multiseed.py || true

echo "[$(stamp)] regenerating paper figures..."
uv run python scripts/make_paper_figures.py || true

echo "=== [$(stamp)] paper overnight runner finished cleanly ==="
