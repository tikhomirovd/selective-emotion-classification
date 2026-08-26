"""
Aggregate multi-seed conformal results into per-(dataset, method, alpha)
mean ± std summaries.

Reads from BOTH (fresh local runs override committed snapshot for same seed):
    experiments/e13/seed*/coverage_risk_*.csv
    data/results/conformal/seed*/coverage_risk_*.csv

Output:
    data/results/conformal_summary.csv
"""

from __future__ import annotations

import csv
import glob
import re
from collections import defaultdict
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
OUT_DIR = REPO / "data" / "results"
# Searched in order; the first hit for a (dataset, method, alpha, seed) wins, so
# a local experiments/ run shadows the committed snapshots. Seeds 42 and 43 are
# published under data/results/conformal/ as paper artifacts; seed 44 is carried
# in data/cache/ alongside the other run outputs. All three are required — the
# paper reports 3-seed means for GE and ED.
PATTERNS = [
    str(REPO / "experiments" / "e13" / "seed*" / "coverage_risk_*.csv"),
    str(REPO / "data" / "results" / "conformal" / "seed*" / "coverage_risk_*.csv"),
    str(REPO / "data" / "cache" / "runs" / "e13" / "seed*" / "coverage_risk_*.csv"),
]
SEED_RE = re.compile(r"seed(\d+)")


def main() -> None:
    # (dataset, method, alpha, seed) -> row
    seen: dict[tuple[str, str, float, int], dict] = {}
    for pattern in PATTERNS:
        for path in sorted(glob.glob(pattern)):
            path_obj = Path(path)
            m = SEED_RE.search(path_obj.parent.name)
            if not m:
                continue
            seed = int(m.group(1))
            ds = path_obj.stem.replace("coverage_risk_", "")
            with path_obj.open() as f:
                for row in csv.DictReader(f):
                    key = (ds, row["method"], float(row["alpha"]), seed)
                    if key not in seen:
                        row["seed"] = seed
                        seen[key] = row

    rows_by_key: dict[tuple[str, str, float], list[dict]] = defaultdict(list)
    for (ds, method, alpha, _seed), row in seen.items():
        rows_by_key[(ds, method, alpha)].append(row)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out = OUT_DIR / "conformal_summary.csv"
    with out.open("w", newline="") as f:
        w = csv.DictWriter(
            f,
            fieldnames=[
                "dataset",
                "method",
                "alpha",
                "n_seeds",
                "cov_mean",
                "cov_std",
                "acc_mean",
                "acc_std",
                "f1_acc_mean",
                "f1_acc_std",
                "avg_set_size_mean",
                "avg_set_size_std",
            ],
            lineterminator="\n",
        )
        w.writeheader()
        for (ds, method, alpha), runs in sorted(rows_by_key.items()):
            covs = [float(r["empirical_coverage"]) for r in runs]
            accs = [float(r["acceptance_rate"]) for r in runs]
            f1s = [float(r["f1_accepted"]) for r in runs]
            sizes = [float(r["avg_set_size"]) for r in runs]
            n = len(runs)
            w.writerow(
                {
                    "dataset": ds,
                    "method": method,
                    "alpha": alpha,
                    "n_seeds": n,
                    "cov_mean": round(float(np.mean(covs)), 4),
                    "cov_std": round(float(np.std(covs, ddof=1)) if n > 1 else 0.0, 4),
                    "acc_mean": round(float(np.mean(accs)), 4),
                    "acc_std": round(float(np.std(accs, ddof=1)) if n > 1 else 0.0, 4),
                    "f1_acc_mean": round(float(np.mean(f1s)), 4),
                    "f1_acc_std": round(float(np.std(f1s, ddof=1)) if n > 1 else 0.0, 4),
                    "avg_set_size_mean": round(float(np.mean(sizes)), 3),
                    "avg_set_size_std": round(float(np.std(sizes, ddof=1)) if n > 1 else 0.0, 3),
                }
            )
    print(f"wrote {out}")
    # Echo summary to stdout for inspection
    print(out.read_text())


if __name__ == "__main__":
    main()
