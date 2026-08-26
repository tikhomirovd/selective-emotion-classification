"""
Train Baseline A: RoBERTa-base on GoEmotions (Ekman-7), then evaluate transfer
to EmpatheticDialogues and CEDR.

Run (from repo root):
    uv run python scripts/train_baseline.py
"""

import json
import logging
import os

import matplotlib

matplotlib.use("Agg")

import numpy as np
from matplotlib import pyplot as plt

from selective_routing.baselines.single_model import SingleModelBaseline
from selective_routing.calibration.metrics import calibration_summary, plot_reliability_diagram
from selective_routing.data_utils import DatasetWrapper
from selective_routing.evaluation.metrics import comparison_table, compute_eval_result

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger(__name__)

# ── Config ────────────────────────────────────────────────────────────────────
MODEL_NAME = "roberta-base"
N_EPOCHS = 3
BATCH_SIZE = 32
LR = 2e-5
MAX_LEN = 128
OUTPUT_DIR = "experiments/single_model_roberta"
RESULTS_DIR = "data/results"


def main() -> None:
    os.makedirs(RESULTS_DIR, exist_ok=True)

    # ── Load data ─────────────────────────────────────────────────────────────────
    log.info("Loading GoEmotions...")
    ge_train = DatasetWrapper("goemotions", split="train", target_taxonomy="ekman")
    ge_val = DatasetWrapper("goemotions", split="validation", target_taxonomy="ekman")
    ge_test = DatasetWrapper("goemotions", split="test", target_taxonomy="ekman")
    log.info(f"  train={len(ge_train):,}  val={len(ge_val):,}  test={len(ge_test):,}")
    log.info(f"  labels ({ge_train.num_classes}): {ge_train.label_names}")

    # ── Train ─────────────────────────────────────────────────────────────────────
    log.info(f"Training {MODEL_NAME} for {N_EPOCHS} epochs on MPS...")
    baseline = SingleModelBaseline(
        model_name=MODEL_NAME,
        label_names=ge_train.label_names,
        mode="encoder",
        max_length=MAX_LEN,
        device="mps",
    )
    baseline.train(
        train_wrapper=ge_train,
        val_wrapper=ge_val,
        output_dir=OUTPUT_DIR,
        n_epochs=N_EPOCHS,
        batch_size=BATCH_SIZE,
        lr=LR,
        calibrate=True,
    )
    T = baseline.scaler.temperature if baseline.scaler else None
    log.info(f"Training done. Temperature T = {T:.4f}" if T else "Training done.")

    # ── Evaluate on GoEmotions test ───────────────────────────────────────────────
    log.info("Evaluating on GoEmotions test...")
    result_ge = baseline.evaluate(ge_test)
    log.info(f"  macro-F1 : {result_ge.macro_f1:.4f}")
    log.info(f"  Accuracy : {result_ge.accuracy:.4f}")
    log.info(f"  ECE      : {result_ge.calibration['ece']:.4f}")
    log.info(f"  Brier    : {result_ge.calibration['brier']:.4f}")
    for lbl, f1 in result_ge.per_class_f1.items():
        log.info(f"    {lbl:12s} F1={f1:.4f}")

    # ── Calibration before/after ──────────────────────────────────────────────────
    log.info("Computing calibration curves...")
    logits_val, labels_val = baseline._get_logits(ge_val)

    shifted = logits_val - logits_val.max(axis=1, keepdims=True)
    probs_raw = np.exp(shifted) / np.exp(shifted).sum(axis=1, keepdims=True)
    probs_cal = baseline.scaler.calibrate(logits_val)

    calib_raw = calibration_summary(probs_raw, labels_val, prefix="uncal")
    calib_cal = calibration_summary(probs_cal, labels_val, prefix="cal")
    log.info(
        f"  Before scaling — ECE: {calib_raw['uncal_ece']:.4f}  Brier: {calib_raw['uncal_brier']:.4f}"
    )
    log.info(
        f"  After  scaling — ECE: {calib_cal['cal_ece']:.4f}  Brier: {calib_cal['cal_brier']:.4f}"
    )

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    plot_reliability_diagram(probs_raw, labels_val, ax=axes[0], title="Before temperature scaling")
    plot_reliability_diagram(probs_cal, labels_val, ax=axes[1], title="After temperature scaling")
    plt.tight_layout()
    path_cal = f"{RESULTS_DIR}/calibration_roberta_ge.png"
    plt.savefig(path_cal, dpi=150)
    log.info(f"  Saved: {path_cal}")

    # ── Transfer: EmpatheticDialogues ─────────────────────────────────────────────
    log.info("Loading EmpatheticDialogues test...")
    ed_test = DatasetWrapper("empathetic_dialogues", split="test", target_taxonomy="ekman")
    log.info(f"  test={len(ed_test):,}")
    log.info("Evaluating transfer on EmpatheticDialogues...")
    result_ed = baseline.evaluate(ed_test)
    log.info(f"  macro-F1 (transfer): {result_ed.macro_f1:.4f}")
    log.info(f"  Accuracy            : {result_ed.accuracy:.4f}")

    # ── Transfer: CEDR ────────────────────────────────────────────────────────────
    result_cedr = None
    try:
        cedr_test = DatasetWrapper(
            "cedr", split="test", target_taxonomy="ekman", cedr_data_dir="data/cedr"
        )
        log.info(f"CEDR test={len(cedr_test):,}")
        result_cedr = baseline.evaluate(cedr_test)
        log.info(f"  macro-F1 (RU transfer): {result_cedr.macro_f1:.4f}")
    except FileNotFoundError:
        log.warning("CEDR not downloaded — skipping. Place files in data/cedr/")

    # ── Comparison table ──────────────────────────────────────────────────────────
    results = [
        compute_eval_result(
            system_name="Baseline A (RoBERTa-base)",
            dataset_name="GoEmotions",
            preds=result_ge.preds,
            labels=result_ge.labels,
            probs=result_ge.probs,
        ),
        compute_eval_result(
            system_name="Baseline A (RoBERTa-base)",
            dataset_name="EmpatheticDialogues (transfer)",
            preds=result_ed.preds,
            labels=result_ed.labels,
            probs=result_ed.probs,
        ),
    ]
    if result_cedr is not None:
        results.append(
            compute_eval_result(
                system_name="Baseline A (RoBERTa-base)",
                dataset_name="CEDR (transfer)",
                preds=result_cedr.preds,
                labels=result_cedr.labels,
                probs=result_cedr.probs,
            )
        )

    df = comparison_table(results)
    path_csv = f"{RESULTS_DIR}/baseline_results.csv"
    df.to_csv(path_csv, index=False)

    print("\n" + "=" * 70)
    print("RESULTS")
    print("=" * 70)
    print(df.to_string(index=False))
    print(f"\nSaved to {path_csv}")

    # Save calibration numbers as JSON for later
    calib_info = {
        "temperature": float(T) if T else None,
        "ece_before": calib_raw["uncal_ece"],
        "ece_after": calib_cal["cal_ece"],
        "brier_before": calib_raw["uncal_brier"],
        "brier_after": calib_cal["cal_brier"],
    }
    path_calib_json = f"{RESULTS_DIR}/calibration_info.json"
    with open(path_calib_json, "w") as f:
        json.dump(calib_info, f, indent=2)

    log.info("All done.")


if __name__ == "__main__":
    main()
