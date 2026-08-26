"""
Paired statistical tests on the rejected slice (GoEmotions).

The central claim in the paper is that LoRA-Qwen accuracy on the rejected
slice (0.584) is statistically identical to the encoder's own accuracy on
that slice (0.583), at 10x cost. This script makes that claim testable:

  - per (seed, verifier): paired McNemar test on the rejected slice
    (encoder correct vs verifier correct), and a paired-bootstrap 95% CI
    for the accuracy difference (verifier - encoder).
  - aggregated across seeds 42/43/44 via Stouffer's z combination of the
    per-seed McNemar p-values and the mean of the per-seed accuracy deltas.

Inputs (read-only):
  - multiseed/seed{42,43,44}_llm_all/test_per_sample.json
      provides encoder preds, gold labels, accepted_mask per seed (from a local
      experiments/ run if present, else the committed data/cache/runs/ snapshot)
  - cached verifier predictions via selective_routing.agents.cached_verifier
      (deterministic temp=0 LLM outputs, seed-independent)

Output:
  - data/results/rejected_slice_stats.csv  (one row per seed x verifier and
    one aggregated row per verifier)
  - data/results/rejected_slice_stats.json (same content, machine-readable)

Usage:
    uv run python scripts/rejected_slice_stats.py
"""

from __future__ import annotations

import csv
import json
from typing import Dict, List

import numpy as np

from selective_routing.agents.cached_verifier import load_all_cached_verifiers
from selective_routing.paths import REPO_ROOT as REPO
from selective_routing.runs import per_seed_rejected
from selective_routing.stats import (
    BOOTSTRAP_SEED,
    exact_mcnemar,
    paired_bootstrap_ci,
    stouffer_combine,
)
from selective_routing.stats import (
    DEFAULT_ALPHA as ALPHA,
)
from selective_routing.stats import (
    DEFAULT_N_BOOT as N_BOOT,
)

# One generator threaded through every bootstrap call, not one per call: the
# committed CI bounds were produced by a single continuing stream, and
# restarting it per verifier shifts them in the third decimal.
RNG = np.random.default_rng(BOOTSTRAP_SEED)
OUT_CSV = REPO / "data/results/rejected_slice_stats.csv"
OUT_JSON = REPO / "data/results/rejected_slice_stats.json"


def main() -> None:
    verifiers = load_all_cached_verifiers("goemotions")
    print(f"loaded verifiers: {sorted(verifiers)}")

    all_rows: List[Dict] = []
    agg: Dict[str, Dict] = {}

    for vt, cv in sorted(verifiers.items()):
        ver_pred = cv.pred_idx
        per_seed: List[Dict] = []
        deltas: List[float] = []
        pvals: List[float] = []
        for seed in (42, 43, 44):
            enc_correct, gold_rej, rej_mask = per_seed_rejected(seed)
            ver_pred_rej = ver_pred[rej_mask]
            if len(ver_pred_rej) != len(gold_rej):
                raise RuntimeError(
                    f"verifier preds and rejected slice have mismatched lengths"
                    f" for seed {seed} ({len(ver_pred_rej)} vs {len(gold_rej)})"
                )
            ver_correct = (ver_pred_rej == gold_rej).astype(int)
            # McNemar discordants
            b = int(((enc_correct == 1) & (ver_correct == 0)).sum())
            c = int(((enc_correct == 0) & (ver_correct == 1)).sum())
            p_mc = exact_mcnemar(b, c)
            delta, lo, hi = paired_bootstrap_ci(enc_correct, ver_correct, rng=RNG)
            per_seed.append(
                {
                    "verifier": vt,
                    "seed": seed,
                    "n_rejected": int(rej_mask.sum()),
                    "enc_acc": round(float(enc_correct.mean()), 4),
                    "ver_acc": round(float(ver_correct.mean()), 4),
                    "delta_ver_minus_enc": round(delta, 4),
                    "ci95_lo": round(lo, 4),
                    "ci95_hi": round(hi, 4),
                    "mcnemar_b_enc_only_correct": b,
                    "mcnemar_c_ver_only_correct": c,
                    "mcnemar_p_exact": round(p_mc, 4),
                }
            )
            deltas.append(delta)
            pvals.append(p_mc)

        # Aggregate across seeds: mean delta, std delta, Stouffer combined p.
        mean_delta = float(np.mean(deltas))
        std_delta = float(np.std(deltas, ddof=1))
        comb_p = stouffer_combine(pvals)
        agg[vt] = {
            "n_seeds": 3,
            "mean_delta_ver_minus_enc": round(mean_delta, 4),
            "std_delta_ver_minus_enc": round(std_delta, 4),
            "per_seed_deltas": [round(d, 4) for d in deltas],
            "per_seed_mcnemar_p": [round(p, 4) for p in pvals],
            "stouffer_combined_p_two_sided": round(comb_p, 4),
            "significant_at_alpha_0.05": bool(comb_p < 0.05),
        }
        all_rows.extend(per_seed)

    # Write JSON
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(
        json.dumps(
            {
                "per_seed_rows": all_rows,
                "aggregated_per_verifier": agg,
                "config": {
                    "n_bootstrap": N_BOOT,
                    "alpha": ALPHA,
                    "seeds": [42, 43, 44],
                },
            },
            indent=2,
        )
    )

    # Write CSV (per-seed rows + aggregated rows side by side)
    fieldnames = [
        "verifier",
        "seed",
        "n_rejected",
        "enc_acc",
        "ver_acc",
        "delta_ver_minus_enc",
        "ci95_lo",
        "ci95_hi",
        "mcnemar_b_enc_only_correct",
        "mcnemar_c_ver_only_correct",
        "mcnemar_p_exact",
    ]
    with OUT_CSV.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, lineterminator="\n")
        w.writeheader()
        for row in all_rows:
            w.writerow(row)

    print(f"\nwrote {OUT_CSV}")
    print(f"wrote {OUT_JSON}")
    print("\n=== Aggregated per verifier (mean delta over 3 seeds; Stouffer p) ===")
    for vt, a in sorted(agg.items()):
        sig = "*" if a["significant_at_alpha_0.05"] else " "
        print(
            f"  {vt:28s}  delta={a['mean_delta_ver_minus_enc']:+.4f}"
            f" ±{a['std_delta_ver_minus_enc']:.4f}  "
            f"Stouffer p={a['stouffer_combined_p_two_sided']:.4f} {sig}"
        )


if __name__ == "__main__":
    main()
