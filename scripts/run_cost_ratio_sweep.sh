#!/bin/bash
# Cost-ratio sensitivity sweep (A3).
#
# Runs the NSGA-II search at multiple LLM-call cost ratios on the existing
# seed-42 checkpoint and aggregates the Pareto-front composition.
#
# Uses --eval-only so the encoder is not retrained between runs.
#
# Output: experiments/multiseed/seed42_cost{R}/best_automaslite_config.json
#         data/results/llm_verifier_cost_ratio_sweep.json
#
# Usage:
#     bash scripts/run_cost_ratio_sweep.sh

set -euo pipefail

SEED=42
RATIOS=(2 5 10 20 50)
VERIFIERS=(llm_zs llm_lora llm_vote_k3 llm_self_consistency_k5 llm_mas_esc llm_heterogeneous_k3)

VERIFIER_FLAGS=""
for v in "${VERIFIERS[@]}"; do
  VERIFIER_FLAGS+=" --allow-llm-verifier $v"
done

mkdir -p logs
RATIO_JSON_TMP=$(mktemp)
echo '{"ratios": [' > "$RATIO_JSON_TMP"

first=1
for r in "${RATIOS[@]}"; do
  echo "=== cost ratio = ${r} ==="
  uv run python scripts/run_automaslite_multiseed.py \
    --seed "$SEED" \
    --eval-only \
    --out-suffix "_cost${r}" \
    --llm-cost-ratio "$r" \
    --overwrite \
    $VERIFIER_FLAGS \
    2>&1 | tee "logs/seed${SEED}_cost${r}.log"

  # Aggregate this single ratio's run
  uv run python scripts/aggregate_llm_verifier_search.py \
    --suffix-pattern "_cost${r}" \
    --out-suffix "_cost${r}" \
    >/dev/null

  # Compute LLM-slot share on the Pareto front for this ratio
  share=$(python3 - <<PY
import json
d = json.load(open("data/results/llm_verifier_search_aggregate_cost${r}.json"))
rows = d.get("per_pareto_row", [])
if not rows:
    print(0.0)
else:
    llm = sum(1 for r in rows if (r["verifier_type"] or "").startswith("llm"))
    print(round(llm / len(rows), 4))
PY
)
  if [ "$first" -eq 0 ]; then echo "," >> "$RATIO_JSON_TMP"; fi
  printf '  {"cost_ratio": %s, "llm_share_on_pareto": %s}' "$r" "$share" >> "$RATIO_JSON_TMP"
  first=0
done

printf '\n]}\n' >> "$RATIO_JSON_TMP"
mv "$RATIO_JSON_TMP" data/results/llm_verifier_cost_ratio_sweep.json
echo "Wrote data/results/llm_verifier_cost_ratio_sweep.json"
cat data/results/llm_verifier_cost_ratio_sweep.json
