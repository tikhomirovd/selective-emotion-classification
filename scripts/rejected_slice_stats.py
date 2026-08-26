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
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from scipy.stats import binomtest, norm  # type: ignore

from selective_routing.agents.cached_verifier import load_all_cached_verifiers
from selective_routing.paths import REPO_ROOT as REPO
from selective_routing.paths import run_artifact

SEED_PATHS = {
    s: run_artifact(f"multiseed/seed{s}_llm_all/test_per_sample.json")
    for s in (42, 43, 44)
}
OUT_CSV = REPO / "data/results/rejected_slice_stats.csv"
OUT_JSON = REPO / "data/results/rejected_slice_stats.json"

N_BOOT = 10_000
ALPHA = 0.05
RNG = np.random.default_rng(20260525)


def _exact_mcnemar(b: int, c: int) -> float:
    """Exact two-sided McNemar p-value via binomial on the discordant pairs.

    b: # of pairs where encoder correct, verifier wrong
    c: # of pairs where verifier correct, encoder wrong
    """
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    # Two-sided exact binomial test, p=0.5 null.
    res = binomtest(k, n=n, p=0.5, alternative="two-sided")
    return float(res.pvalue)


def _paired_bootstrap_ci(
    enc_correct: np.ndarray, ver_correct: np.ndarray, n_boot: int = N_BOOT
) -> Tuple[float, float, float]:
    """Paired bootstrap 95% CI for accuracy_diff = mean(ver) - mean(enc)."""
    n = len(enc_correct)
    diffs = np.empty(n_boot, dtype=float)
    idx_pool = np.arange(n)
    for b in range(n_boot):
        idx = RNG.choice(idx_pool, size=n, replace=True)
        diffs[b] = float(ver_correct[idx].mean() - enc_correct[idx].mean())
    delta_hat = float(ver_correct.mean() - enc_correct.mean())
    lo = float(np.quantile(diffs, ALPHA / 2))
    hi = float(np.quantile(diffs, 1 - ALPHA / 2))
    return delta_hat, lo, hi


def _stouffer_combine(pvalues: List[float]) -> float:
    """Combine independent two-sided p-values via Stouffer's z method.

    Returns a two-sided combined p-value. With only 3 per-seed tests, this
    is a coarse aggregation; we report it alongside the per-seed values."""
    zs = np.array([norm.isf(p / 2) for p in pvalues], dtype=float)
    z_comb = float(zs.sum() / np.sqrt(len(zs)))
    # Two-sided combined p-value.
    return float(2 * norm.sf(abs(z_comb)))


def _per_seed_rejected(
    seed: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (encoder_correct_on_rejected, gold_on_rejected, rejected_mask)."""
    d = json.loads(SEED_PATHS[seed].read_text())
    preds = np.asarray(d["preds"], dtype=int)
    labels = np.asarray(d["labels"], dtype=int)
    accepted = np.asarray(d["accepted_mask"], dtype=bool)
    rejected = ~accepted
    enc_correct = (preds == labels)[rejected].astype(int)
    gold_rej = labels[rejected]
    return enc_correct, gold_rej, rejected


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
            enc_correct, gold_rej, rej_mask = _per_seed_rejected(seed)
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
            p_mc = _exact_mcnemar(b, c)
            delta, lo, hi = _paired_bootstrap_ci(enc_correct, ver_correct)
            per_seed.append({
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
            })
            deltas.append(delta)
            pvals.append(p_mc)

        # Aggregate across seeds: mean delta, std delta, Stouffer combined p.
        mean_delta = float(np.mean(deltas))
        std_delta = float(np.std(deltas, ddof=1))
        comb_p = _stouffer_combine(pvals)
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
    OUT_JSON.write_text(json.dumps({
        "per_seed_rows": all_rows,
        "aggregated_per_verifier": agg,
        "config": {
            "n_bootstrap": N_BOOT,
            "alpha": ALPHA,
            "seeds": [42, 43, 44],
        },
    }, indent=2))

    # Write CSV (per-seed rows + aggregated rows side by side)
    fieldnames = [
        "verifier", "seed", "n_rejected",
        "enc_acc", "ver_acc",
        "delta_ver_minus_enc", "ci95_lo", "ci95_hi",
        "mcnemar_b_enc_only_correct", "mcnemar_c_ver_only_correct",
        "mcnemar_p_exact",
    ]
    with OUT_CSV.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for row in all_rows:
            w.writerow(row)

    print(f"\nwrote {OUT_CSV}")
    print(f"wrote {OUT_JSON}")
    print("\n=== Aggregated per verifier (mean delta over 3 seeds; Stouffer p) ===")
    for vt, a in sorted(agg.items()):
        sig = "*" if a["significant_at_alpha_0.05"] else " "
        print(f"  {vt:28s}  delta={a['mean_delta_ver_minus_enc']:+.4f}"
              f" ±{a['std_delta_ver_minus_enc']:.4f}  "
              f"Stouffer p={a['stouffer_combined_p_two_sided']:.4f} {sig}")


if __name__ == "__main__":
    main()
