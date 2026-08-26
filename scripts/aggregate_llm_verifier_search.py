"""
Aggregate the LLM-verifier-in-search runs into reviewer-facing tables.

This script consumes per-seed `best_config.json` produced by
`run_multiseed.py` with `--allow-llm-verifier ...`. Unlike
`aggregate_multiseed.py`, it inspects the full Pareto front
(not only the scalar-best configuration) and reports:

  - which verifier slots survive Pareto selection across seeds,
  - the F1 / cost trade-off of each surviving slot,
  - the encoder-only baseline alongside each LLM configuration,
  - per-verifier statistics on the rejected-sample slice (the only place
    a verifier ever runs in this routing topology).

Outputs:
    data/results/llm_verifier_search_pareto.csv     (per-config rows)
    data/results/llm_verifier_search_summary.csv    (per-verifier-type rows)
    data/results/llm_verifier_search_rejected.csv   (per-verifier slice stats)
    data/results/llm_verifier_search_aggregate.json (machine-readable)

Usage:
    uv run python scripts/aggregate_llm_verifier_search.py
    uv run python scripts/aggregate_llm_verifier_search.py --suffix _cost50
"""

from __future__ import annotations

import argparse
import csv
import glob
import json
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
from sklearn.metrics import f1_score

from selective_routing.agents.cached_verifier import load_all_cached_verifiers
from selective_routing.paths import CACHE_ROOT, EXPERIMENTS_ROOT, run_artifact
from selective_routing.paths import REPO_ROOT as REPO

DEFAULT_OUT = REPO / "data" / "results"

# Per-seed DeBERTa-v3-base per-sample predictions on the GE test split. These
# play the role of the "second_encoder" verifier: an alternative encoder whose
# argmax is loaded from disk (no inference at search time, same as the cached
# LLM verifiers).
SECOND_ENCODER_PREDS = "multiseed_deberta/seed{seed}/test_per_sample.json"

# A local experiments/ run wins over the committed snapshot; see selective_routing.paths.
RUN_ROOTS = (EXPERIMENTS_ROOT / "multiseed", CACHE_ROOT / "runs" / "multiseed")


def _load_runs(suffix_pattern: str = "_llm_all") -> List[Dict]:
    """Load all seed*<pattern> runs, preferring a local experiments/ tree."""
    runs = []
    seen: set[str] = set()
    for root in RUN_ROOTS:
        pattern = str(root / f"seed*{suffix_pattern}" / "best_config.json")
        for p in sorted(glob.glob(pattern)):
            stem = Path(p).parent.name
            if stem in seen:
                continue
            seen.add(stem)
            d = json.loads(Path(p).read_text())
            d["_path"] = p
            if "seed" not in d:
                # Infer from "seed42_llm_all" -> 42
                digits = "".join(
                    ch for ch in stem.replace("seed", "").split("_")[0] if ch.isdigit()
                )
                d["seed"] = int(digits) if digits else 0
            runs.append(d)
    return sorted(runs, key=lambda d: d["seed"])


def _load_second_encoder_preds(seed: int) -> Optional[Dict[str, np.ndarray]]:
    """Load DeBERTa-v3-base per-sample preds + labels for the given seed,
    if present. Returns a dict {pred_idx, gold_idx, macro_f1_standalone} or
    None if the file is missing."""
    p = run_artifact(SECOND_ENCODER_PREDS.format(seed=seed))
    if not p.exists():
        return None
    d = json.loads(p.read_text())
    preds = np.array(d["preds"], dtype=int)
    labels = np.array(d["labels"], dtype=int)
    standalone = float(f1_score(labels, preds, average="macro", zero_division=0))
    return {
        "pred_idx": preds,
        "gold_idx": labels,
        "macro_f1_standalone": standalone,
    }


def _verifier_slice_stats(
    run_dir: Path,
    cached_verifiers,
    second_encoder: Optional[Dict[str, np.ndarray]] = None,
) -> Dict[str, Dict]:
    """For each verifier, compute its accuracy on the rejected slice of the
    best config in this seed, plus the encoder's accuracy on the same slice."""
    per_sample_path = run_dir / "test_per_sample.json"
    if not per_sample_path.exists():
        return {}
    per = json.loads(per_sample_path.read_text())
    labels = np.array(per["labels"], dtype=int)
    accepted = np.array(per["accepted_mask"], dtype=bool)
    encoder_preds = np.array(per["preds"], dtype=int)
    # The dumped preds already have the verifier swapped in on rejected
    # samples for the *best* config. To reconstruct the pure encoder
    # predictions on the rejected slice, we'd need raw probs. We can still
    # report verifier accuracy on the rejected slice directly from cache.
    rejected = ~accepted
    n_rej = int(rejected.sum())
    if n_rej == 0:
        return {}
    out: Dict[str, Dict] = {}
    for vt, ver in cached_verifiers.items():
        ver_preds_rej = ver.pred_idx[rejected]
        acc = float((ver_preds_rej == labels[rejected]).mean())
        f1_rej = float(f1_score(labels[rejected], ver_preds_rej, average="macro", zero_division=0))
        out[vt] = {
            "verifier_type": vt,
            "rejected_n": n_rej,
            "verifier_acc_on_rejected": round(acc, 4),
            "verifier_macro_f1_on_rejected": round(f1_rej, 4),
            "verifier_macro_f1_standalone": round(ver.macro_f1_standalone, 4),
        }
    if second_encoder is not None:
        se_preds = second_encoder["pred_idx"]
        if len(se_preds) == len(labels) and np.array_equal(second_encoder["gold_idx"], labels):
            se_preds_rej = se_preds[rejected]
            acc = float((se_preds_rej == labels[rejected]).mean())
            f1_rej = float(
                f1_score(labels[rejected], se_preds_rej, average="macro", zero_division=0)
            )
            out["second_encoder"] = {
                "verifier_type": "second_encoder",
                "rejected_n": n_rej,
                "verifier_acc_on_rejected": round(acc, 4),
                "verifier_macro_f1_on_rejected": round(f1_rej, 4),
                "verifier_macro_f1_standalone": round(second_encoder["macro_f1_standalone"], 4),
            }
    # Also compute the encoder's own accuracy on the rejected slice, so the
    # "verifier helps?" comparison is anchored. The dumped preds already have
    # verifier-swapped values on rejected samples for the *best* config; but
    # since that best config has verifier_type=None across the runs we ship,
    # this is exactly the encoder argmax on rejected.
    enc_acc = float((encoder_preds[rejected] == labels[rejected]).mean())
    enc_f1 = float(
        f1_score(labels[rejected], encoder_preds[rejected], average="macro", zero_division=0)
    )
    out["__encoder_on_rejected__"] = {
        "verifier_type": "__encoder_on_rejected__",
        "rejected_n": n_rej,
        "verifier_acc_on_rejected": round(enc_acc, 4),
        "verifier_macro_f1_on_rejected": round(enc_f1, 4),
        "verifier_macro_f1_standalone": None,
    }
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--suffix-pattern",
        type=str,
        default="_llm_all",
        help="Glob pattern after 'seed*' for selecting runs (default: _llm_all).",
    )
    p.add_argument(
        "--out-suffix", type=str, default="", help="Suffix appended to output filenames."
    )
    p.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    args = p.parse_args()

    runs = _load_runs(args.suffix_pattern)
    if not runs:
        print(f"no runs matching seed*{args.suffix_pattern}", flush=True)
        return

    args.out_dir.mkdir(parents=True, exist_ok=True)
    cached_verifiers = load_all_cached_verifiers("goemotions")

    # --- Per-Pareto-config rows ---
    pareto_rows: List[Dict] = []
    for r in runs:
        seed = r["seed"]
        for ind in r.get("pareto_front", []):
            cfg = ind["config"]
            fit = ind["val_fitness"]
            pareto_rows.append(
                {
                    "seed": seed,
                    "classifier_model": cfg["classifier_model"],
                    "confidence_method": cfg["confidence_method"],
                    "confidence_threshold": round(cfg["confidence_threshold"], 4),
                    "verifier_type": cfg["verifier_type"] or "none",
                    "use_temperature_scaling": cfg["use_temperature_scaling"],
                    "macro_f1_all": round(fit["macro_f1_all"], 4),
                    "macro_f1_accepted": round(fit["macro_f1_accepted"], 4),
                    "coverage_at_5pct_risk": round(fit["coverage_at_5pct_risk"], 4),
                    "coverage_at_10pct_risk": round(fit["coverage_at_10pct_risk"], 4),
                    "avg_cost": round(fit["avg_cost"], 4),
                    "verifier_call_rate": round(fit["verifier_call_rate"], 4),
                    "scalar": round(fit["scalar"], 4),
                }
            )

    pareto_csv = args.out_dir / f"llm_verifier_search_pareto{args.out_suffix}.csv"
    if pareto_rows:
        with pareto_csv.open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(pareto_rows[0].keys()), lineterminator="\n")
            w.writeheader()
            w.writerows(pareto_rows)

    # --- Per-verifier-type summary across seeds ---
    by_vt: Dict[str, List[Dict]] = defaultdict(list)
    for row in pareto_rows:
        by_vt[row["verifier_type"]].append(row)

    summary_rows = []
    for vt, rows in by_vt.items():
        n_seeds = len({r["seed"] for r in rows})
        summary_rows.append(
            {
                "verifier_type": vt,
                "n_pareto_appearances": len(rows),
                "n_seeds_present": n_seeds,
                "pareto_share": round(len(rows) / max(1, len(pareto_rows)), 4),
                "mean_macro_f1_all": round(float(np.mean([r["macro_f1_all"] for r in rows])), 4),
                "mean_macro_f1_accepted": round(
                    float(np.mean([r["macro_f1_accepted"] for r in rows])), 4
                ),
                "mean_avg_cost": round(float(np.mean([r["avg_cost"] for r in rows])), 4),
                "mean_verifier_call_rate": round(
                    float(np.mean([r["verifier_call_rate"] for r in rows])), 4
                ),
            }
        )
    summary_rows.sort(key=lambda r: r["mean_macro_f1_all"], reverse=True)

    summary_csv = args.out_dir / f"llm_verifier_search_summary{args.out_suffix}.csv"
    if summary_rows:
        with summary_csv.open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()), lineterminator="\n")
            w.writeheader()
            w.writerows(summary_rows)

    # --- Per-verifier rejected-slice diagnostics ---
    rejected_rows: List[Dict] = []
    for r in runs:
        seed = r["seed"]
        se = _load_second_encoder_preds(seed)
        stats = _verifier_slice_stats(Path(r["_path"]).parent, cached_verifiers, second_encoder=se)
        for st in stats.values():
            rejected_rows.append({"seed": seed, **st})

    # Average rejected-slice acc per verifier across seeds
    rej_summary_rows = []
    by_vt_rej = defaultdict(list)
    for row in rejected_rows:
        by_vt_rej[row["verifier_type"]].append(row)
    for vt, rows in by_vt_rej.items():
        # The encoder-on-rejected reference row has no standalone F1.
        standalone = rows[0]["verifier_macro_f1_standalone"]
        rej_summary_rows.append(
            {
                "verifier_type": vt,
                "n_seeds": len(rows),
                "mean_verifier_acc_on_rejected": round(
                    float(np.mean([r["verifier_acc_on_rejected"] for r in rows])), 4
                ),
                "mean_verifier_macro_f1_on_rejected": round(
                    float(np.mean([r["verifier_macro_f1_on_rejected"] for r in rows])), 4
                ),
                "verifier_macro_f1_standalone": standalone,
            }
        )
    rej_summary_rows.sort(key=lambda r: r["mean_verifier_macro_f1_on_rejected"], reverse=True)

    rejected_csv = args.out_dir / f"llm_verifier_search_rejected{args.out_suffix}.csv"
    if rej_summary_rows:
        with rejected_csv.open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rej_summary_rows[0].keys()), lineterminator="\n")
            w.writeheader()
            w.writerows(rej_summary_rows)

    aggregate_json = args.out_dir / f"llm_verifier_search_aggregate{args.out_suffix}.json"
    aggregate_json.write_text(
        json.dumps(
            {
                "n_runs": len(runs),
                "seeds": sorted({r["seed"] for r in runs}),
                "per_pareto_row": pareto_rows,
                "per_verifier_summary": summary_rows,
                "per_verifier_rejected_slice": rej_summary_rows,
            },
            indent=2,
        )
    )

    print(
        json.dumps(
            {
                "n_runs": len(runs),
                "n_pareto_rows": len(pareto_rows),
                "verifier_summary": summary_rows,
                "rejected_slice_summary": rej_summary_rows,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
