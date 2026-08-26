"""
E13 — Conformal selective prediction on emotion classification.

Adds a split-conformal / class-conditional conformal layer on top of the
fine-tuned RoBERTa-base (or XLM-RoBERTa-CEDR) logits used by AutoMAS-lite,
and reports coverage / risk / F1_accepted / set-size / per-class coverage.

The point of this experiment: AutoMAS-lite achieves Cov@5%risk = 0 on
EmpatheticDialogues (see data/results/transfer_ed_results.json). Conformal
gives a *formal* coverage guarantee on the held-out test set as long as
calibration data is exchangeable with test data. Class-conditional
conformal trades acceptance rate for class-balanced coverage, which is
the right objective for imbalanced emotion classes.

Calibration splits:
  - GE:   stratified 500 examples carved out of the GoEmotions validation split
  - ED:   stratified 400 examples carved out of the EmpatheticDialogues
          validation split (NOT from test; preserves test independence)
  - CEDR: stratified 400 examples carved out of the CEDR train split that the
          XLM-R fine-tune did *not* see (we just use a fresh sub-sample —
          conformal needs exchangeability with test, not statistical
          independence from training, but we still freeze the split for
          reproducibility)

Outputs (under experiments/e13/):
  - coverage_risk_{ge,ed,cedr}.csv  — main results at α ∈ {0.05, 0.10, 0.20}
  - per_class_coverage_{...}.csv    — per-class coverage breakdown
  - set_size_dist_{...}.json        — set-size histograms
  - calibration_meta_{...}.json     — q_hat, n_calib, validity bound
  - splits/{ge,ed,cedr}_calib_seed{S}.json — frozen calibration indices

Usage:
  uv run python scripts/exp13_conformal_eval.py                # default: GE+ED
  uv run python scripts/exp13_conformal_eval.py --datasets ge ed cedr
  uv run python scripts/exp13_conformal_eval.py --alphas 0.05 0.10 0.20
  uv run python scripts/exp13_conformal_eval.py --freeze-only  # only re-dump splits
"""

from __future__ import annotations

import argparse
import json
import logging
from collections import Counter
from dataclasses import asdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from selective_routing.agents.label_mapper import EKMAN_LABELS
from selective_routing.calibration.conformal import (
    ClassConditionalConformal,
    SplitConformal,
    evaluate_conformal,
    hoeffding_validity_bound,
)
from selective_routing.calibration.temperature_scale import TemperatureScaler
from selective_routing.data_utils import DatasetWrapper, TokenizedDataset


logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("e13")

RESULTS_DIR = Path("experiments/e13")
SPLITS_DIR = Path("data/splits")
DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"
MAX_LEN = 128

# Per-dataset configuration: (calib_split_name, calib_size, checkpoint_dir,
# tokenizer_src, label_set)
DATASETS: Dict[str, Dict] = {
    "ge": {
        "name": "goemotions",
        "calib_split": "validation",
        "calib_n": 500,
        "test_split": "test",
        "ckpt_glob": "experiments/single_model_roberta/checkpoint-*",
        "tokenizer": "roberta-base",
        "labels": EKMAN_LABELS,
    },
    "ed": {
        "name": "empathetic_dialogues",
        "calib_split": "validation",  # mapped to 'valid' internally
        "calib_n": 400,
        "test_split": "test",
        "ckpt_glob": "experiments/single_model_roberta/checkpoint-*",
        "tokenizer": "roberta-base",
        "labels": EKMAN_LABELS,
    },
    "cedr": {
        "name": "cedr",
        # CEDR has no validation split that XLM-R didn't see in fine-tune;
        # we re-use the test split with a (calib, eval) random partition.
        # That is *not* a pure held-out scenario but it is honest: we report
        # results both with and without this caveat.
        "calib_split": "test",
        "calib_n": 400,
        "test_split": "test",
        "ckpt_dir": "experiments/single_model_xlmr_ge_cedr",
        "tokenizer": "experiments/single_model_xlmr_ge_cedr",
        "labels": EKMAN_LABELS,
        "test_partition_from_calib": True,
    },
}


# ---------------------------------------------------------------------------
# I/O helpers
# ---------------------------------------------------------------------------
def softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - logits.max(axis=1, keepdims=True)
    e = np.exp(shifted)
    return e / e.sum(axis=1, keepdims=True)


def find_checkpoint(cfg: Dict, ckpt_root_override: Optional[str] = None) -> str:
    # Optional override: if provided and the cfg uses a glob, replace the
    # `experiments/single_model_roberta` prefix with the override. Used to
    # point conformal eval at a seed-specific checkpoint under
    # experiments/multiseed/seedX/single_model_roberta/.
    if "ckpt_dir" in cfg:
        if ckpt_root_override and "xlmr" in cfg["ckpt_dir"]:
            return ckpt_root_override
        return cfg["ckpt_dir"]
    glob_pattern = cfg["ckpt_glob"]
    if ckpt_root_override:
        glob_pattern = glob_pattern.replace(
            "experiments/single_model_roberta",
            ckpt_root_override.rstrip("/"),
        )
    matches = sorted(
        Path().glob(glob_pattern), key=lambda p: int(p.name.split("-")[-1])
    )
    if not matches:
        raise FileNotFoundError(f"No checkpoint matching {glob_pattern}")
    return str(matches[-1])


def stratified_subsample(labels: np.ndarray, n: int, seed: int) -> np.ndarray:
    """
    Return n indices into `labels` that are stratified across class.

    Uses a deterministic round-robin draw per class to hit exactly n. Falls
    back to plain random if some class has fewer than its share.
    """
    rng = np.random.default_rng(seed)
    n_total = len(labels)
    if n >= n_total:
        return np.arange(n_total)

    classes, counts = np.unique(labels, return_counts=True)
    proportions = counts / n_total
    per_class_target = np.maximum(1, np.round(proportions * n).astype(int))

    picks: List[int] = []
    for c, tgt in zip(classes, per_class_target):
        idx_c = np.where(labels == c)[0]
        if len(idx_c) <= tgt:
            picks.extend(idx_c.tolist())
        else:
            picks.extend(rng.choice(idx_c, size=tgt, replace=False).tolist())

    # Trim or pad to exactly n
    picks = sorted(set(picks))
    if len(picks) > n:
        picks = rng.choice(picks, size=n, replace=False).tolist()
    elif len(picks) < n:
        remaining = list(set(range(n_total)) - set(picks))
        picks.extend(rng.choice(remaining, size=n - len(picks), replace=False).tolist())
    return np.array(sorted(picks))


def compute_logits(
    wrapper: DatasetWrapper,
    model: torch.nn.Module,
    tokenizer,
    batch_size: int = 64,
) -> Tuple[np.ndarray, np.ndarray]:
    ds = TokenizedDataset(wrapper, tokenizer, MAX_LEN)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False)
    all_logits, all_labels = [], []
    with torch.no_grad():
        for batch in loader:
            out = model(
                input_ids=batch["input_ids"].to(DEVICE),
                attention_mask=batch["attention_mask"].to(DEVICE),
            )
            all_logits.append(out.logits.cpu().float().numpy())
            all_labels.append(batch["labels"].numpy())
    return np.concatenate(all_logits), np.concatenate(all_labels)


def freeze_split(
    ds_key: str,
    cfg: Dict,
    labels: np.ndarray,
    indices: np.ndarray,
    seed: int,
    n_total: int,
) -> Path:
    SPLITS_DIR.mkdir(parents=True, exist_ok=True)
    out = SPLITS_DIR / f"{ds_key}_calib_seed{seed}.json"
    payload = {
        "schema": "e13_calibration_indices",
        "dataset": cfg["name"],
        "calib_split": cfg["calib_split"],
        "n_calib": int(len(indices)),
        "n_total_in_split": int(n_total),
        "seed": int(seed),
        "indices": [int(i) for i in indices.tolist()],
        "calib_class_counts": {
            str(k): int(v) for k, v in sorted(Counter(labels.tolist()).items())
        },
    }
    out.write_text(json.dumps(payload, indent=2))
    log.info(f"  froze calibration split -> {out}")
    return out


# ---------------------------------------------------------------------------
# Per-dataset runner
# ---------------------------------------------------------------------------
def run_dataset(
    ds_key: str,
    cfg: Dict,
    alphas: List[float],
    seed: int,
    freeze_only: bool = False,
    ckpt_root_override: Optional[str] = None,
) -> Optional[Dict]:
    log.info(f"=== {ds_key.upper()} ===")
    ckpt = find_checkpoint(cfg, ckpt_root_override=ckpt_root_override)
    log.info(f"  checkpoint: {ckpt}")

    tokenizer = AutoTokenizer.from_pretrained(cfg["tokenizer"])
    model = (
        AutoModelForSequenceClassification.from_pretrained(
            ckpt, num_labels=len(cfg["labels"]), ignore_mismatched_sizes=True
        )
        .to(DEVICE)
        .eval()
    )

    # ── 1. Load calibration data and compute logits ────────────────────────
    log.info("  loading calibration split...")
    if cfg.get("test_partition_from_calib"):
        # Single split (CEDR test) partitioned into (calib, eval)
        wrapper_full = DatasetWrapper(
            cfg["name"], split=cfg["test_split"], target_taxonomy="ekman"
        )
        logits_full, labels_full = compute_logits(wrapper_full, model, tokenizer)
        log.info(f"  full split size: {len(labels_full):,}")

        calib_idx = stratified_subsample(labels_full, cfg["calib_n"], seed)
        test_idx = np.array(sorted(set(range(len(labels_full))) - set(calib_idx)))

        logits_calib, labels_calib = logits_full[calib_idx], labels_full[calib_idx]
        logits_test, labels_test = logits_full[test_idx], labels_full[test_idx]
        freeze_split(ds_key, cfg, labels_calib, calib_idx, seed, n_total=len(labels_full))
    else:
        wrapper_calib_full = DatasetWrapper(
            cfg["name"], split=cfg["calib_split"], target_taxonomy="ekman"
        )
        logits_calib_full, labels_calib_full = compute_logits(
            wrapper_calib_full, model, tokenizer
        )
        log.info(
            f"  calib-source split size: {len(labels_calib_full):,} "
            f"({cfg['name']}/{cfg['calib_split']})"
        )
        calib_idx = stratified_subsample(labels_calib_full, cfg["calib_n"], seed)
        logits_calib = logits_calib_full[calib_idx]
        labels_calib = labels_calib_full[calib_idx]
        freeze_split(
            ds_key, cfg, labels_calib, calib_idx, seed,
            n_total=len(labels_calib_full),
        )

        log.info("  loading test split...")
        wrapper_test = DatasetWrapper(
            cfg["name"], split=cfg["test_split"], target_taxonomy="ekman"
        )
        logits_test, labels_test = compute_logits(wrapper_test, model, tokenizer)
        log.info(f"  test size: {len(labels_test):,}")

    if freeze_only:
        return None

    # ── 2. Convert to (calibrated) probabilities ───────────────────────────
    # Use temperature scaling fit on the calibration set (matches Geifman
    # baseline). Conformal validity does not require calibrated probs but
    # the resulting set-size distribution is more interpretable.
    scaler = TemperatureScaler().fit(logits_calib, labels_calib)
    log.info(f"  temperature T = {scaler.temperature:.4f}")
    probs_calib = scaler.calibrate(logits_calib)
    probs_test = scaler.calibrate(logits_test)

    # ── 3. Run conformal at each alpha, marginal + class-conditional ───────
    rows: List[Dict] = []
    per_class_rows: List[Dict] = []
    size_dists: Dict[str, Dict[int, float]] = {}
    meta: Dict = {
        "dataset": ds_key,
        "checkpoint": ckpt,
        "n_calib": int(len(labels_calib)),
        "n_test": int(len(labels_test)),
        "temperature": float(scaler.temperature),
        "seed": int(seed),
        "alphas": alphas,
        "methods": [],
    }

    for alpha in alphas:
        for method_name, predictor_cls in [
            ("marginal", SplitConformal),
            ("class_conditional", ClassConditionalConformal),
        ]:
            predictor = predictor_cls(alpha=alpha).fit(probs_calib, labels_calib)
            sets = predictor.predict_sets(probs_test)
            res = evaluate_conformal(
                sets, probs_test, labels_test,
                alpha=alpha, label_names=cfg["labels"],
            )
            row = {
                "method": method_name,
                "alpha": alpha,
                "empirical_coverage": round(res.empirical_coverage, 4),
                "empirical_risk": round(res.empirical_risk, 4),
                "f1_accepted": round(res.f1_accepted, 4),
                "acceptance_rate": round(res.acceptance_rate, 4),
                "avg_set_size": round(res.avg_set_size, 3),
                "p_singleton": round(res.p_singleton, 4),
                "p_empty": round(res.p_empty, 4),
            }
            rows.append(row)
            size_dists[f"{method_name}__alpha{alpha:.2f}"] = res.set_size_dist
            for cls_idx, cov in res.per_class_coverage.items():
                per_class_rows.append({
                    "method": method_name,
                    "alpha": alpha,
                    "class_idx": int(cls_idx),
                    "class_name": cfg["labels"][cls_idx],
                    "coverage": round(cov, 4),
                    "acceptance": round(
                        res.per_class_acceptance.get(int(cls_idx), 0.0), 4
                    ),
                })

            meta["methods"].append({
                "method": method_name,
                "alpha": alpha,
                "q_hat": (
                    float(predictor.q_hat) if method_name == "marginal"
                    else None
                ),
                "per_class_q_hat": (
                    None if method_name == "marginal"
                    else [float(v) for v in predictor.per_class_q_hat]
                ),
            })

            log.info(
                f"  α={alpha:.2f}  {method_name:>18s}  "
                f"cov={res.empirical_coverage:.3f}  "
                f"acc_rate={res.acceptance_rate:.3f}  "
                f"F1_acc={res.f1_accepted:.3f}  "
                f"|S|̄={res.avg_set_size:.2f}"
            )

    meta["hoeffding_bound_95pct"] = hoeffding_validity_bound(meta["n_calib"], 0.10)

    # ── 4. Persist ────────────────────────────────────────────────────────
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    import csv

    with (RESULTS_DIR / f"coverage_risk_{ds_key}.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    with (RESULTS_DIR / f"per_class_coverage_{ds_key}.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(per_class_rows[0].keys()))
        w.writeheader()
        w.writerows(per_class_rows)

    (RESULTS_DIR / f"set_size_dist_{ds_key}.json").write_text(
        json.dumps(size_dists, indent=2, default=int)
    )
    (RESULTS_DIR / f"calibration_meta_{ds_key}.json").write_text(
        json.dumps(meta, indent=2)
    )

    log.info(f"  wrote results to {RESULTS_DIR}/")
    return {"rows": rows, "per_class": per_class_rows, "meta": meta}


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--datasets", nargs="+", default=["ge", "ed"],
                   choices=list(DATASETS))
    p.add_argument("--alphas", nargs="+", type=float, default=[0.05, 0.10, 0.20])
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--freeze-only", action="store_true",
                   help="Just freeze the calibration index splits and exit.")
    p.add_argument("--ckpt-root", type=str, default=None,
                   help="Override checkpoint root. For RoBERTa, replaces the "
                        "default 'experiments/single_model_roberta' prefix in "
                        "the glob (use e.g. 'experiments/multiseed/seed44/single_model_roberta'). "
                        "For CEDR/XLM-R, replaces ckpt_dir when 'xlmr' is in the path.")
    args = p.parse_args()

    log.info(f"device = {DEVICE}")
    log.info(f"datasets = {args.datasets}, alphas = {args.alphas}, seed = {args.seed}")
    if args.ckpt_root:
        log.info(f"ckpt-root override = {args.ckpt_root}")

    for ds_key in args.datasets:
        run_dataset(ds_key, DATASETS[ds_key], args.alphas, args.seed,
                    freeze_only=args.freeze_only,
                    ckpt_root_override=args.ckpt_root)


if __name__ == "__main__":
    main()
