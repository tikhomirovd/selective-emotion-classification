"""
AutoMAS-lite: evolutionary search on GoEmotions.

Requires:
  - experiments/single_model_roberta/  (run scripts/train_baseline.py first)

Produces:
  - data/results/best_config.json  (committed snapshot updated)
  - data/results/pareto_front.csv
  - data/results/pareto_front.png
  - data/results/search_convergence.png
  - experiments/search_logs/                   (gitignored, fresh per-run)
  - data/results/llm_verifier_results.json     (requires Ollama, optional)

Usage:
  uv run python scripts/run_search.py
  uv run python scripts/run_search.py --skip-llm   # skip LLM verifier eval
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # headless
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import f1_score as sk_f1
from torch.utils.data import DataLoader
from tqdm.auto import tqdm
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from selective_routing.agents.label_mapper import EKMAN_LABELS
from selective_routing.agents.verifier import LLMVerifier
from selective_routing.calibration.temperature_scale import TemperatureScaler
from selective_routing.data_utils import DatasetWrapper, TokenizedDataset
from selective_routing.search.config_space import COST_MODEL, ConfigSpace, GraphConfig
from selective_routing.search.evolutionary import EvolutionarySearch
from selective_routing.search.fitness import FitnessResult, _coverage_at_risk

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger(__name__)

# ── Constants ──────────────────────────────────────────────────────────────────
RESULTS_DIR = Path("data/results")
RAW_LOGS_DIR = Path("experiments")
CKPT_DIR = Path("experiments/single_model_roberta")
MODEL_NAME = "roberta-base"
MAX_LEN = 128
DEVICE = "mps"
LABEL_NAMES = EKMAN_LABELS

LLM_MODEL = "qwen3.5:4b"
LLM_API_BASE = "http://localhost:11434/v1"
LLM_N_SAMPLE = 500

plt.rcParams.update({"axes.grid": True, "grid.alpha": 0.3, "grid.linestyle": ":"})


# ── Helpers ────────────────────────────────────────────────────────────────────
def softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - logits.max(axis=1, keepdims=True)
    e = np.exp(shifted)
    return e / e.sum(axis=1, keepdims=True)


def get_logits(
    wrapper: DatasetWrapper,
    model: torch.nn.Module,
    tokenizer,
    batch_size: int = 64,
) -> tuple[np.ndarray, np.ndarray]:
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


def make_eval_fn(probs_raw, probs_cal, labels, scaler):
    def _conf_scores(probs, method):
        if method == "max_prob":
            return probs.max(axis=1)
        elif method == "entropy":
            ent = -np.sum(probs * np.log(probs + 1e-9), axis=1)
            return 1.0 - ent / np.log(probs.shape[1])
        else:  # margin
            s = np.sort(probs, axis=1)
            return s[:, -1] - s[:, -2]

    def eval_fn(config: GraphConfig) -> FitnessResult:
        probs = probs_cal if config.use_temperature_scaling else probs_raw
        confs = _conf_scores(probs, config.confidence_method)
        preds = probs.argmax(axis=1)
        errors = (preds != labels).astype(float)

        θ = config.confidence_threshold
        fast_mask = confs >= θ

        f1_accepted = (
            float(sk_f1(labels[fast_mask], preds[fast_mask], average="macro", zero_division=0))
            if fast_mask.sum() > 0
            else 0.0
        )
        f1_all = float(sk_f1(labels, preds, average="macro", zero_division=0))

        _, cov5, _ = _coverage_at_risk(confs, errors, 0.05)
        _, cov10, _ = _coverage_at_risk(confs, errors, 0.10)

        ver_rate = float((~fast_mask).mean())
        base_cost = COST_MODEL.get(config.classifier_model, 1.0)
        est_cost = COST_MODEL["estimator"]
        ver_cost = 0.0
        if config.verifier_type is not None:
            ver_cost = COST_MODEL.get(f"verifier_{config.verifier_type}", 3.0) * ver_rate
        avg_cost = base_cost + est_cost + ver_cost

        scalar = 0.5 * f1_accepted + 0.3 * cov5 - 0.2 * (avg_cost / 10.0)
        return FitnessResult(
            macro_f1_all=f1_all,
            macro_f1_accepted=f1_accepted,
            coverage_at_5pct_risk=cov5,
            coverage_at_10pct_risk=cov10,
            avg_cost=avg_cost,
            verifier_call_rate=ver_rate,
            scalar=float(scalar),
        )

    return eval_fn


# ── Main ───────────────────────────────────────────────────────────────────────
def main(skip_llm: bool = False) -> None:
    RESULTS_DIR.mkdir(exist_ok=True)

    # ── Load checkpoint ────────────────────────────────────────────────────────
    checkpoints = sorted(CKPT_DIR.glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[-1]))
    if not checkpoints:
        raise FileNotFoundError(
            f"No checkpoint found in {CKPT_DIR}. Run train_baseline_a.py first."
        )
    best_ckpt = str(checkpoints[-1])
    log.info(f"Loading checkpoint: {best_ckpt}")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = (
        AutoModelForSequenceClassification.from_pretrained(
            best_ckpt, num_labels=len(LABEL_NAMES), ignore_mismatched_sizes=True
        )
        .to(DEVICE)
        .eval()
    )

    # ── Load datasets & compute logits ────────────────────────────────────────
    log.info("Loading GoEmotions...")
    ge_val = DatasetWrapper("goemotions", split="validation", target_taxonomy="ekman")
    ge_test = DatasetWrapper("goemotions", split="test", target_taxonomy="ekman")
    log.info(f"  val={len(ge_val):,}  test={len(ge_test):,}")

    log.info("Computing validation logits...")
    logits_val, labels_val = get_logits(ge_val, model, tokenizer)
    log.info("Computing test logits...")
    logits_test, labels_test = get_logits(ge_test, model, tokenizer)

    # ── Temperature scaling ────────────────────────────────────────────────────
    scaler = TemperatureScaler().fit(logits_val, labels_val)
    log.info(f"Temperature T = {scaler.temperature:.4f}")

    probs_val_raw = softmax(logits_val)
    probs_val_cal = scaler.calibrate(logits_val)
    probs_test_raw = softmax(logits_test)
    probs_test_cal = scaler.calibrate(logits_test)

    # ── Evolutionary search ────────────────────────────────────────────────────
    eval_fn = make_eval_fn(probs_val_raw, probs_val_cal, labels_val, scaler)

    space = ConfigSpace(allow_llm_verifier=False, classifier_models=["roberta-base"])
    seed_configs = [
        GraphConfig(
            confidence_threshold=0.7,
            confidence_method="max_prob",
            verifier_type="second_encoder",
            use_temperature_scaling=True,
        ),
        GraphConfig(
            confidence_threshold=0.8,
            confidence_method="entropy",
            verifier_type=None,
            use_temperature_scaling=True,
        ),
        GraphConfig(
            confidence_threshold=0.9,
            confidence_method="margin",
            verifier_type="second_encoder",
            use_temperature_scaling=True,
        ),
    ]

    search = EvolutionarySearch(
        config_space=space,
        eval_fn=eval_fn,
        population_size=20,
        n_generations=15,
        mutation_rate=0.8,
        crossover_rate=0.3,
        seed_configs=seed_configs,
        log_dir=str(RAW_LOGS_DIR / "search_logs"),
        use_pareto=True,
        random_seed=42,
    )
    log.info(f"Search budget: {search.pop_size * search.n_generations} evaluations")
    result = search.run()
    log.info(f"Done! Evaluated {len(result.all_individuals)} configs.")
    log.info(f"Pareto front size: {len(result.pareto_front)}")
    log.info(f"Best scalar:  {result.best_scalar.fitness.scalar:.4f}")
    log.info(f"Best config:  {result.best_scalar.config.to_dict()}")

    # ── Pareto front plots ─────────────────────────────────────────────────────
    all_inds = result.all_individuals
    f1s = [i.fitness.macro_f1_accepted for i in all_inds]
    costs = [i.fitness.avg_cost for i in all_inds]
    cov5s = [i.fitness.coverage_at_5pct_risk for i in all_inds]
    pf1s = [i.fitness.macro_f1_accepted for i in result.pareto_front]
    pcosts = [i.fitness.avg_cost for i in result.pareto_front]
    pcov5s = [i.fitness.coverage_at_5pct_risk for i in result.pareto_front]

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    axes[0].scatter(costs, f1s, alpha=0.4, s=30, label="All configs", color="steelblue")
    axes[0].scatter(
        pcosts,
        pf1s,
        s=80,
        color="red",
        label=f"Pareto front (n={len(result.pareto_front)})",
        zorder=5,
    )
    axes[0].scatter(
        [result.best_scalar.fitness.avg_cost],
        [result.best_scalar.fitness.macro_f1_accepted],
        s=150,
        color="gold",
        marker="*",
        label="Best scalar",
        zorder=6,
    )
    axes[0].set_xlabel("Avg cost per sample")
    axes[0].set_ylabel("macro-F1 (accepted)")
    axes[0].set_title("Pareto front: Quality vs Cost")
    axes[0].legend()

    axes[1].scatter(costs, cov5s, alpha=0.4, s=30, color="steelblue")
    axes[1].scatter(pcosts, pcov5s, s=80, color="red", zorder=5)
    axes[1].scatter(
        [result.best_scalar.fitness.avg_cost],
        [result.best_scalar.fitness.coverage_at_5pct_risk],
        s=150,
        color="gold",
        marker="*",
        zorder=6,
    )
    axes[1].set_xlabel("Avg cost per sample")
    axes[1].set_ylabel("Coverage @ 5% risk")
    axes[1].set_title("Pareto front: Coverage vs Cost")

    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "pareto_front.png", dpi=150)
    log.info("Saved pareto_front.png")

    # Search convergence
    gens = [h["generation"] for h in result.history]
    bests = [h["best_scalar"] for h in result.history]
    plt.figure(figsize=(8, 4))
    plt.plot(gens, bests, marker="o")
    plt.xlabel("Generation")
    plt.ylabel("Best scalar fitness")
    plt.title("Search convergence")
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "search_convergence.png", dpi=150)
    log.info("Saved search_convergence.png")

    # Pareto table CSV
    rows = []
    for ind in sorted(result.pareto_front, key=lambda i: i.fitness.macro_f1_accepted, reverse=True):
        c, f = ind.config, ind.fitness
        rows.append(
            {
                "method": c.confidence_method,
                "threshold": f"{c.confidence_threshold:.2f}",
                "verifier": str(c.verifier_type),
                "temp_scale": c.use_temperature_scaling,
                "F1_acc": f"{f.macro_f1_accepted:.4f}",
                "cov@5%": f"{f.coverage_at_5pct_risk:.4f}",
                "cost": f"{f.avg_cost:.2f}",
                "scalar": f"{f.scalar:.4f}",
            }
        )
    import pandas as pd

    pd.DataFrame(rows).to_csv(RESULTS_DIR / "pareto_front.csv", index=False)
    log.info("Saved pareto_front.csv")

    # ── Evaluate best config on test set ──────────────────────────────────────
    best_cfg = result.best_scalar.config
    test_eval_fn = make_eval_fn(probs_test_raw, probs_test_cal, labels_test, scaler)
    fit_test = test_eval_fn(best_cfg)

    log.info("Test set results (best AutoMAS-lite config):")
    log.info(f"  macro-F1 (all):      {fit_test.macro_f1_all:.4f}")
    log.info(f"  macro-F1 (accepted): {fit_test.macro_f1_accepted:.4f}")
    log.info(f"  Coverage @ 5% risk:  {fit_test.coverage_at_5pct_risk:.4f}")
    log.info(f"  Avg cost:            {fit_test.avg_cost:.2f}")
    log.info(f"  Verifier call rate:  {fit_test.verifier_call_rate:.2%}")

    # Save best config
    best_cfg_path = RESULTS_DIR / "best_config.json"
    with open(best_cfg_path, "w") as fh:
        json.dump(
            {
                "config": best_cfg.to_dict(),
                "val_fitness": {
                    "macro_f1_accepted": result.best_scalar.fitness.macro_f1_accepted,
                    "coverage_at_5pct_risk": result.best_scalar.fitness.coverage_at_5pct_risk,
                    "avg_cost": result.best_scalar.fitness.avg_cost,
                    "scalar": result.best_scalar.fitness.scalar,
                },
                "test_fitness": {
                    "macro_f1_all": fit_test.macro_f1_all,
                    "macro_f1_accepted": fit_test.macro_f1_accepted,
                    "coverage_at_5pct_risk": fit_test.coverage_at_5pct_risk,
                    "avg_cost": fit_test.avg_cost,
                    "verifier_call_rate": fit_test.verifier_call_rate,
                },
            },
            fh,
            indent=2,
        )
    log.info(f"Saved {best_cfg_path}")

    # ── LLM verifier eval (optional) ──────────────────────────────────────────
    if skip_llm:
        log.info("Skipping LLM verifier eval (--skip-llm)")
        return

    log.info(f"LLM verifier eval ({LLM_MODEL} via Ollama)...")
    margin_confs = np.sort(probs_test_raw, axis=1)[:, -1] - np.sort(probs_test_raw, axis=1)[:, -2]
    θ = best_cfg.confidence_threshold
    rejected_mask = margin_confs < θ
    rejected_idxs = np.where(rejected_mask)[0]

    log.info(f"  Rejected: {rejected_mask.sum():,} ({rejected_mask.mean():.1%})")
    log.info(f"  Sampling {LLM_N_SAMPLE} for LLM eval...")

    rng = np.random.default_rng(42)
    sample_idxs = rng.choice(
        rejected_idxs, size=min(LLM_N_SAMPLE, len(rejected_idxs)), replace=False
    )
    sample_texts = [ge_test[int(i)].text for i in sample_idxs]
    sample_labels = labels_test[sample_idxs]
    roberta_preds = probs_test_raw[sample_idxs].argmax(axis=1)

    f1_roberta = sk_f1(sample_labels, roberta_preds, average="macro", zero_division=0)
    log.info(f"  RoBERTa-only F1 on rejected: {f1_roberta:.4f}")

    few_shot = [
        {"text": "I'm so happy today, everything went perfectly!", "label": "joy"},
        {"text": "This is absolutely disgusting, I can't believe it happened.", "label": "disgust"},
        {"text": "I don't know what to think about this.", "label": "neutral"},
    ]
    verifier = LLMVerifier(
        label_names=EKMAN_LABELS,
        model=LLM_MODEL,
        api_base=LLM_API_BASE,
        few_shot_examples=few_shot,
        temperature=0.0,
        max_tokens=10,
    )

    llm_preds = []
    t0 = time.time()
    for text in tqdm(sample_texts, desc="LLM verifier"):
        out = verifier.predict(text)
        llm_preds.append(out.pred_label_idx)
    elapsed = time.time() - t0

    llm_preds = np.array(llm_preds)
    f1_llm = sk_f1(sample_labels, llm_preds, average="macro", zero_division=0)
    log.info(f"  LLM verifier F1: {f1_llm:.4f}  (Δ={f1_llm - f1_roberta:+.4f})")
    log.info(f"  Elapsed: {elapsed:.1f}s  ({elapsed / len(sample_texts):.2f}s/sample)")

    save_path = RESULTS_DIR / "llm_verifier_results.json"
    with open(save_path, "w") as fh:
        json.dump(
            {
                "model": LLM_MODEL,
                "n_sampled": int(len(sample_texts)),
                "theta": float(θ),
                "f1_roberta_on_rejected": float(f1_roberta),
                "f1_llm_on_rejected": float(f1_llm),
                "delta_f1": float(f1_llm - f1_roberta),
                "elapsed_s": float(elapsed),
                "s_per_sample": float(elapsed / len(sample_texts)),
            },
            fh,
            indent=2,
        )
    log.info(f"Saved {save_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--skip-llm", action="store_true", help="Skip LLM verifier evaluation (no Ollama needed)"
    )
    args = parser.parse_args()
    main(skip_llm=args.skip_llm)
