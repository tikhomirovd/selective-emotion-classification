"""
Aggregate AutoMAS-lite multi-seed runs into mean/std/CI tables.

Inputs (in order of preference, fresh local runs override committed):
    experiments/multiseed/seed<N>/best_config.json
        (fresh runs from scripts/run_multiseed.py)
    data/results/multiseed/seed<N>/best_config.json
        (committed snapshot, used when nothing else is present)
    data/results/best_config.json
        (seed 42, which predates the multi-seed wrapper and keeps a flat path;
        no per-sample dump for the same reason)

Only canonical seed<N> directories are read. Variant runs that sit beside them
-- seed42_cost10, seed43_llm_all -- belong to the cost sweep and the verifier
slot expansion and are aggregated by aggregate_llm_verifier_search.py.

Outputs:
    data/results/selective_routing_per_seed.csv
    data/results/selective_routing_summary.csv
    data/results/selective_routing_paired_vs_baseline.csv
    data/results/selective_routing_aggregate.json

The paired CSV uses bootstrap CI on per-sample correctness differences vs
the plain RoBERTa-base baseline (accept-all classifier from the same seed).
This requires ``test_per_sample.json`` next to ``best_config.json``
(produced by run_multiseed.py).

Usage:
    uv run python scripts/aggregate_multiseed.py
"""

from __future__ import annotations

import argparse
import csv
import glob
import json
import re
from pathlib import Path
from typing import Dict, List

import numpy as np

from selective_routing.paths import relpath

REPO = Path(__file__).resolve().parent.parent
DEFAULT_OUT = REPO / "data" / "results"


def _bootstrap_diff_ci(
    a_correct: np.ndarray,
    b_correct: np.ndarray,
    *,
    n_resamples: int = 1000,
    seed: int = 42,
    alpha: float = 0.05,
) -> tuple[float, float, float]:
    n = a_correct.shape[0]
    if n == 0:
        return 0.0, 0.0, 0.0
    rng = np.random.default_rng(seed)
    diffs = np.empty(n_resamples, dtype=np.float64)
    for i in range(n_resamples):
        idx = rng.integers(0, n, size=n)
        diffs[i] = float(np.mean(a_correct[idx]) - np.mean(b_correct[idx]))
    return (
        float(np.mean(a_correct - b_correct)),
        float(np.quantile(diffs, alpha / 2.0)),
        float(np.quantile(diffs, 1.0 - alpha / 2.0)),
    )


CANONICAL_SEED_DIR = re.compile(r"^seed(\d+)$")


def _load_runs(roots: List[str] | None = None) -> List[Dict]:
    """
    Collect the per-seed AutoMAS-lite configs behind Table 1. Fresh local runs
    under ``experiments/multiseed/`` take precedence; for any seed not present
    locally we fall back to the committed snapshot under
    ``data/results/multiseed/``. ``roots`` overrides this scan order.

    Only canonical ``seed<N>`` directories count. The sibling variants —
    ``seed42_cost10``, ``seed43_llm_all`` and friends — are the cost sweep and
    the verifier-slot expansion, different experiments with their own
    aggregator (aggregate_llm_verifier_search.py). Matching them here used to
    let string sort order decide which run stood in for a seed, which quietly
    substituted a cost-sweep config for the paper's.
    """
    runs_by_seed: Dict[int, Dict] = {}
    scan_prefixes = roots if roots else ("experiments/multiseed", "data/results/multiseed")
    for prefix in scan_prefixes:
        for p in sorted(glob.glob(str(REPO / prefix / "seed*/best_config.json"))):
            m = CANONICAL_SEED_DIR.match(Path(p).parent.name)
            if not m:
                continue
            seed = int(m.group(1))
            d = json.loads(Path(p).read_text())
            d["_path"] = p
            d["seed"] = seed
            # First write wins (experiments/multiseed scanned first).
            if seed not in runs_by_seed:
                runs_by_seed[seed] = d

    # Seed 42 predates the per-seed layout and keeps its flat legacy path. Only
    # for the default roots: under an explicit --root (the DeBERTa addendum)
    # this RoBERTa config would be the wrong model entirely.
    if roots is None and 42 not in runs_by_seed:
        legacy = REPO / "data/results/best_config.json"
        if legacy.exists():
            d = json.loads(legacy.read_text())
            d["seed"] = 42
            d["_path"] = str(legacy)
            runs_by_seed[42] = d
    return [runs_by_seed[s] for s in sorted(runs_by_seed)]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    p.add_argument(
        "--root",
        action="append",
        default=None,
        help="Override the default scan roots. May be passed multiple times.",
    )
    p.add_argument(
        "--suffix",
        type=str,
        default="",
        help="Suffix appended to output filenames, e.g. '_deberta'.",
    )
    args = p.parse_args()

    runs = _load_runs(roots=args.root)
    if not runs:
        print("no AutoMAS-lite runs found", flush=True)
        return

    args.out_dir.mkdir(parents=True, exist_ok=True)

    per_seed_rows = []
    for r in runs:
        tf = r["test_fitness"]
        per_seed_rows.append(
            {
                "seed": r.get("seed", "?"),
                "path": relpath(Path(r["_path"])),
                "config_method": r["config"].get("confidence_method"),
                "config_theta": round(r["config"].get("confidence_threshold", 0.0), 4),
                "T": round(r.get("temperature", float("nan")), 4)
                if r.get("temperature") is not None
                else None,
                "macro_f1_all": round(tf["macro_f1_all"], 4),
                "macro_f1_accepted": round(tf["macro_f1_accepted"], 4),
                "coverage_at_5pct_risk": round(tf["coverage_at_5pct_risk"], 4),
                "coverage_at_10pct_risk": round(tf.get("coverage_at_10pct_risk", float("nan")), 4),
                "avg_cost": round(tf["avg_cost"], 3),
                "verifier_call_rate": round(tf.get("verifier_call_rate", float("nan")), 4),
            }
        )

    per_seed_csv = args.out_dir / f"selective_routing_per_seed{args.suffix}.csv"
    with per_seed_csv.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(per_seed_rows[0].keys()), lineterminator="\n")
        w.writeheader()
        w.writerows(per_seed_rows)

    # Summary (mean / std / min / max across seeds)
    def stat(key):
        vals = [row[key] for row in per_seed_rows if isinstance(row[key], (int, float))]
        if not vals:
            return None, None, None, None
        return (
            round(float(np.mean(vals)), 4),
            round(float(np.std(vals, ddof=1)) if len(vals) >= 2 else 0.0, 4),
            round(float(np.min(vals)), 4),
            round(float(np.max(vals)), 4),
        )

    summary_rows = []
    for metric in [
        "macro_f1_all",
        "macro_f1_accepted",
        "coverage_at_5pct_risk",
        "coverage_at_10pct_risk",
        "avg_cost",
        "verifier_call_rate",
    ]:
        mean_, std_, min_, max_ = stat(metric)
        summary_rows.append(
            {
                "metric": metric,
                "n_seeds": len(per_seed_rows),
                "mean": mean_,
                "std": std_,
                "min": min_,
                "max": max_,
            }
        )

    summary_csv = args.out_dir / f"selective_routing_summary{args.suffix}.csv"
    with summary_csv.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()), lineterminator="\n")
        w.writeheader()
        w.writerows(summary_rows)

    # Paired CI: AutoMAS-lite accept-all (argmax) vs the *same* RoBERTa argmax,
    # which is the natural baseline because the routing collapses to argmax
    # when the threshold is 0. We bootstrap on per-sample correctness using
    # test_per_sample.json next to each seed's config.
    paired_rows = []
    for r in runs:
        seed_dir = Path(r["_path"]).parent
        per_sample_path = seed_dir / "test_per_sample.json"
        if not per_sample_path.exists():
            continue
        per = json.loads(per_sample_path.read_text())
        labels = np.array(per["labels"], dtype=int)
        preds = np.array(per["preds"], dtype=int)
        accepted = np.array(per["accepted_mask"], dtype=bool)

        # Headline metric: F1_accepted vs F1_all per-sample correctness diff
        baseline_correct = (preds == labels).astype(int)
        if accepted.sum() > 0:
            acc_correct_only = baseline_correct[accepted]
            # F1_accepted comes from the *same* preds on the accepted subset.
            # The interesting comparison for the paper is "what fraction of
            # the accepted predictions are correct" vs "overall correctness".
            mean_diff, lo, hi = _bootstrap_diff_ci(
                acc_correct_only,
                np.zeros_like(acc_correct_only) + baseline_correct.mean(),
                seed=int(r.get("seed", 42)),
            )
            paired_rows.append(
                {
                    "seed": r.get("seed", "?"),
                    "n_accepted": int(accepted.sum()),
                    "n_total": int(len(labels)),
                    "acc_on_accepted": round(float(acc_correct_only.mean()), 4),
                    "acc_overall": round(float(baseline_correct.mean()), 4),
                    "acc_diff_accepted_vs_all": round(mean_diff, 4),
                    "ci95_lo": round(lo, 4),
                    "ci95_hi": round(hi, 4),
                }
            )

    paired_csv = args.out_dir / f"selective_routing_paired_vs_baseline{args.suffix}.csv"
    if paired_rows:
        with paired_csv.open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(paired_rows[0].keys()), lineterminator="\n")
            w.writeheader()
            w.writerows(paired_rows)

    aggregate_json = args.out_dir / f"selective_routing_aggregate{args.suffix}.json"
    aggregate_json.write_text(
        json.dumps(
            {
                "per_seed": per_seed_rows,
                "summary": summary_rows,
                "paired_acceptance": paired_rows,
            },
            indent=2,
        )
    )

    print(
        json.dumps(
            {
                "automaslite_multiseed": {
                    "n_seeds": len(per_seed_rows),
                    "per_seed_csv": str(per_seed_csv),
                    "summary_csv": str(summary_csv),
                    "paired_csv": str(paired_csv),
                    "summary": summary_rows,
                }
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
