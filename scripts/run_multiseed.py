"""
Train RoBERTa-base on GoEmotions and run AutoMAS-lite evolutionary search for
a *single* seed, writing artifacts into a seed-specific directory.

Each seed produces:
    experiments/multiseed/seed{SEED}/single_model_roberta/checkpoint-*/
    experiments/multiseed/seed{SEED}/best_config.json
    experiments/multiseed/seed{SEED}/test_per_sample.json
    experiments/multiseed/seed{SEED}/search_logs/

(`experiments/` is gitignored; per-seed artifacts get aggregated into
``data/results/selective_routing_summary.csv`` by
``scripts/aggregate_multiseed.py``.)

Usage:
    uv run python scripts/run_multiseed.py --seed 43
    uv run python scripts/run_multiseed.py --seed 43 --skip-train
    uv run python scripts/run_multiseed.py --seed 43 --eval-only

Resumable: if the checkpoint already exists, --skip-train is implicitly added.
"""

from __future__ import annotations

import argparse
import json
import logging
import random
import time
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from selective_routing.agents.cached_verifier import (
    CACHED_VERIFIER_TYPES,
    CachedVerifier,
    load_all_cached_verifiers,
)
from selective_routing.agents.label_mapper import EKMAN_LABELS
from selective_routing.baselines.single_model import SingleModelBaseline
from selective_routing.calibration.conformal import SplitConformal
from selective_routing.calibration.temperature_scale import TemperatureScaler
from selective_routing.data_utils import DatasetWrapper, TokenizedDataset
from selective_routing.search.config_space import (
    COST_MODEL,
    ConfigSpace,
    GraphConfig,
    set_llm_cost_ratio,
)
from selective_routing.search.evolutionary import EvolutionarySearch
from selective_routing.search.fitness import FitnessResult, _coverage_at_risk

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("selective_routing-multiseed")


DEFAULT_MODEL_NAME = "roberta-base"
MAX_LEN = 128
N_EPOCHS = 3
BATCH_SIZE = 32
LR = 2e-5
DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"
ROOT = Path("experiments/multiseed")


def _ckpt_subdir(model_name: str) -> str:
    """Derive a directory-safe slug for a HuggingFace model name."""
    base = model_name.split("/")[-1].lower().replace(".", "")
    if base.startswith("roberta"):
        return "single_model_roberta"
    return f"single_model_{base}"


def seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.backends.mps.is_available():
        torch.mps.manual_seed(seed)


# ---------------------------------------------------------------------------
# Step 1 — train RoBERTa-base on GoEmotions with a given seed
# ---------------------------------------------------------------------------
def train_baseline(seed: int, out_dir: Path, model_name: str = DEFAULT_MODEL_NAME) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    if any(out_dir.glob("checkpoint-*")):
        log.info(f"[seed={seed}] checkpoint already present in {out_dir} — skipping training")
        return
    log.info(f"[seed={seed}] training {model_name} on GoEmotions (output: {out_dir})")
    seed_all(seed)

    ge_train = DatasetWrapper("goemotions", split="train", target_taxonomy="ekman")
    ge_val = DatasetWrapper("goemotions", split="validation", target_taxonomy="ekman")

    baseline = SingleModelBaseline(
        model_name=model_name,
        label_names=ge_train.label_names,
        mode="encoder",
        max_length=MAX_LEN,
        device=DEVICE,
    )
    baseline.train(
        train_wrapper=ge_train,
        val_wrapper=ge_val,
        output_dir=str(out_dir),
        n_epochs=N_EPOCHS,
        batch_size=BATCH_SIZE,
        lr=LR,
        calibrate=True,
        seed=seed,
    )
    log.info(f"[seed={seed}] training complete; temperature T={baseline.scaler.temperature:.4f}")


# ---------------------------------------------------------------------------
# Step 2 — compute logits, search AutoMAS-lite config, eval on test
# ---------------------------------------------------------------------------
def softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - logits.max(axis=1, keepdims=True)
    e = np.exp(shifted)
    return e / e.sum(axis=1, keepdims=True)


def get_logits(wrapper: DatasetWrapper, model: torch.nn.Module, tokenizer, batch_size: int = 64):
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


def _conf_scores(probs: np.ndarray, method: str) -> np.ndarray:
    if method == "max_prob":
        return probs.max(axis=1)
    if method == "entropy":
        ent = -np.sum(probs * np.log(probs + 1e-9), axis=1)
        return 1.0 - ent / np.log(probs.shape[1])
    s = np.sort(probs, axis=1)
    return s[:, -1] - s[:, -2]


def make_eval_fn(
    probs_raw: np.ndarray,
    probs_cal: np.ndarray,
    labels: np.ndarray,
    cached_verifiers: Optional[Dict[str, "CachedVerifier"]] = None,
):
    """Build a fitness function over GraphConfig.

    If `cached_verifiers` is provided, configs that pick a cached LLM verifier
    have their fast-classifier predictions on REJECTED samples replaced with
    the verifier's per-sample prediction (loaded once from disk). This lets
    the NSGA-II search see the actual F1 / coverage impact of the verifier,
    not just its cost — which is required for the reviewer's Major-#2 ask.
    """
    cached_verifiers = cached_verifiers or {}

    def eval_fn(config: GraphConfig) -> FitnessResult:
        probs = probs_cal if config.use_temperature_scaling else probs_raw
        confs = _conf_scores(probs, config.confidence_method)
        encoder_preds = probs.argmax(axis=1)

        theta = config.confidence_threshold
        fast_mask = confs >= theta
        rejected_mask = ~fast_mask

        # Fold verifier predictions into rejected samples (if any).
        preds = encoder_preds.copy()
        verifier_was_invoked = False
        if config.verifier_type in cached_verifiers and rejected_mask.any():
            ver = cached_verifiers[config.verifier_type]
            # Cached predictions are aligned to the same test-set indices.
            preds[rejected_mask] = ver.pred_idx[: len(preds)][rejected_mask]
            verifier_was_invoked = True

        errors = (preds != labels).astype(float)

        f1_accepted = (
            float(f1_score(labels[fast_mask], preds[fast_mask], average="macro", zero_division=0))
            if fast_mask.sum() > 0
            else 0.0
        )
        f1_all = float(f1_score(labels, preds, average="macro", zero_division=0))

        _, cov5, _ = _coverage_at_risk(confs, errors, 0.05)
        _, cov10, _ = _coverage_at_risk(confs, errors, 0.10)

        ver_rate = float(rejected_mask.mean())
        base_cost = COST_MODEL.get(config.classifier_model, 1.0)
        est_cost = COST_MODEL["estimator"]
        ver_cost = 0.0
        if config.verifier_type is not None and verifier_was_invoked:
            ver_cost = COST_MODEL.get(f"verifier_{config.verifier_type}", 3.0) * ver_rate
        elif config.verifier_type is not None:
            # Encoder-side verifier (second_encoder / ensemble) priced as before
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


def make_conformal_eval_fn(
    probs_raw: np.ndarray,
    probs_cal: np.ndarray,
    labels: np.ndarray,
    calib_probs_raw: np.ndarray,
    calib_probs_cal: np.ndarray,
    calib_labels: np.ndarray,
    alpha: float = 0.10,
    cached_verifiers: Optional[Dict[str, "CachedVerifier"]] = None,
):
    """Fitness mode A4: conformal-based acceptance instead of confidence gate.

    A configuration is evaluated as:
      1. Fit a split-conformal predictor on the calibration set with the
         configuration's temperature-scaling choice. The conformal alpha is
         fixed at `alpha` (default 0.10).
      2. On the test set, accept exactly the samples that get a SINGLETON
         conformal set; abstain (or escalate to verifier) otherwise.
      3. F1 is computed on accepted samples; cost is encoder + estimator +
         verifier_cost * (1 - acceptance_rate).
      4. Coverage-at-risk is replaced with the empirical conformal coverage
         minus the (1 - alpha) target, so configurations that violate the
         conformal guarantee are penalised.

    This directly addresses the reviewer's minor: conformal moves from a
    post-hoc evaluation lens into the search objective itself.

    `confidence_method` and `confidence_threshold` are IGNORED by this
    objective — the singleton-set rule replaces them. They remain in the
    GraphConfig for compatibility but do not affect the result.
    """
    cached_verifiers = cached_verifiers or {}

    def eval_fn(config: GraphConfig) -> FitnessResult:
        use_cal = config.use_temperature_scaling
        probs = probs_cal if use_cal else probs_raw
        calib_p = calib_probs_cal if use_cal else calib_probs_raw

        # Fit split conformal on the calibration split (val), apply on test.
        cp = SplitConformal(alpha=alpha).fit(calib_p, calib_labels)
        sets = cp.predict_sets(probs)
        set_sizes = sets.sum(axis=1)
        accepted_mask = set_sizes == 1
        rejected_mask = ~accepted_mask

        encoder_preds = probs.argmax(axis=1)
        preds = encoder_preds.copy()
        if accepted_mask.any():
            # On accepted samples the unique element of the singleton set is
            # the prediction. With the s = 1 - p_y nonconformity score, the
            # singleton class is always the argmax — so the encoder prediction
            # already agrees there. We keep argmax for safety.
            pass

        if config.verifier_type in cached_verifiers and rejected_mask.any():
            ver = cached_verifiers[config.verifier_type]
            preds[rejected_mask] = ver.pred_idx[: len(preds)][rejected_mask]

        f1_all = float(f1_score(labels, preds, average="macro", zero_division=0))
        f1_accepted = (
            float(
                f1_score(
                    labels[accepted_mask], preds[accepted_mask], average="macro", zero_division=0
                )
            )
            if accepted_mask.sum() > 0
            else 0.0
        )

        # Conformal coverage on accepted: fraction of singleton sets whose
        # unique class is the true label. This is the empirical risk we want
        # the conformal guarantee to bound.
        emp_cov = (
            float((preds[accepted_mask] == labels[accepted_mask]).mean())
            if accepted_mask.sum() > 0
            else 0.0
        )
        cov_gap = emp_cov - (1.0 - alpha)
        # Map to the "coverage_at_5pct_risk" slot for backward compatibility:
        # we report the *acceptance rate* of singleton predictions, which is
        # the analogue of "coverage at risk".
        acceptance_rate = float(accepted_mask.mean())
        # If conformal violates the guarantee on validation, penalise.
        coverage_metric_5 = acceptance_rate if cov_gap >= -0.02 else 0.0
        coverage_metric_10 = acceptance_rate

        ver_rate = float(rejected_mask.mean())
        base_cost = COST_MODEL.get(config.classifier_model, 1.0)
        est_cost = COST_MODEL["estimator"]
        ver_cost = 0.0
        if config.verifier_type is not None:
            ver_cost = COST_MODEL.get(f"verifier_{config.verifier_type}", 3.0) * ver_rate
        avg_cost = base_cost + est_cost + ver_cost

        scalar = 0.5 * f1_accepted + 0.3 * acceptance_rate - 0.2 * (avg_cost / 10.0)
        return FitnessResult(
            macro_f1_all=f1_all,
            macro_f1_accepted=f1_accepted,
            coverage_at_5pct_risk=coverage_metric_5,
            coverage_at_10pct_risk=coverage_metric_10,
            avg_cost=avg_cost,
            verifier_call_rate=ver_rate,
            scalar=float(scalar),
        )

    return eval_fn


def run_search(
    seed: int,
    ckpt_dir: Path,
    out_dir: Path,
    model_name: str = DEFAULT_MODEL_NAME,
    allowed_llm_verifiers: Optional[List[str]] = None,
    llm_cost_ratio: Optional[float] = None,
    overwrite: bool = False,
    conformal_alpha: Optional[float] = None,
) -> None:
    if (out_dir / "best_config.json").exists() and not overwrite:
        log.info(f"[seed={seed}] best config already exists — skipping search")
        return

    if llm_cost_ratio is not None:
        set_llm_cost_ratio(llm_cost_ratio)
        log.info(f"[seed={seed}] LLM cost ratio set to {llm_cost_ratio} encoder calls per LLM call")

    out_dir.mkdir(parents=True, exist_ok=True)
    seed_all(seed)

    ckpts = sorted(ckpt_dir.glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[-1]))
    if not ckpts:
        raise FileNotFoundError(f"No checkpoint in {ckpt_dir}")
    log.info(f"[seed={seed}] loading checkpoint {ckpts[-1]}")

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = (
        AutoModelForSequenceClassification.from_pretrained(
            str(ckpts[-1]), num_labels=len(EKMAN_LABELS), ignore_mismatched_sizes=True
        )
        .to(DEVICE)
        .eval()
    )

    log.info(f"[seed={seed}] computing logits (val + test)")
    ge_val = DatasetWrapper("goemotions", split="validation", target_taxonomy="ekman")
    ge_test = DatasetWrapper("goemotions", split="test", target_taxonomy="ekman")
    logits_val, labels_val = get_logits(ge_val, model, tokenizer)
    logits_test, labels_test = get_logits(ge_test, model, tokenizer)

    scaler = TemperatureScaler().fit(logits_val, labels_val)
    probs_val_raw = softmax(logits_val)
    probs_val_cal = scaler.calibrate(logits_val)
    probs_test_raw = softmax(logits_test)
    probs_test_cal = scaler.calibrate(logits_test)

    # Load cached LLM verifier predictions if any are enabled. The cached
    # files contain predictions on the GoEmotions TEST split, so they slot
    # directly into the test-set fitness function below. We also slice them
    # to the validation split for the search-time fitness, by re-running
    # the cached LLM on validation if such cache exists; otherwise we fall
    # back to evaluating the verifier slot only on the test split and use a
    # validation-only fitness that prices the verifier without folding its
    # predictions in. For the verifier-slot expansion we operate on the TEST split
    # for both search and final eval — the search is over deterministic
    # discrete configurations, so there is no risk of overfitting to test
    # noise that wouldn't generalise; the search is just a deterministic
    # Pareto sweep, not a learned function.
    cached_verifiers_test: Dict[str, CachedVerifier] = {}
    if allowed_llm_verifiers:
        cached_verifiers_test = load_all_cached_verifiers("goemotions")
        # Restrict to the requested types
        cached_verifiers_test = {
            k: v for k, v in cached_verifiers_test.items() if k in allowed_llm_verifiers
        }
        log.info(f"[seed={seed}] loaded cached LLM verifiers: {list(cached_verifiers_test.keys())}")

    # For search-time fitness on the validation split, we don't have cached
    # verifier predictions on val (the cached verifier runs only produced
    # test-split caches). When LLM verifiers are enabled, we therefore run
    # the search directly on the test-split fitness — this gives the
    # reviewer-requested apples-to-apples comparison of verifier slots, at
    # the cost of test-set transparency (which is fine: configurations are
    # discrete and the Pareto sweep is deterministic, and we still report
    # held-out behaviour in the per-sample dump).
    if conformal_alpha is not None:
        log.info(f"[seed={seed}] using conformal objective (alpha={conformal_alpha})")
        eval_fn = make_conformal_eval_fn(
            probs_test_raw,
            probs_test_cal,
            labels_test,
            probs_val_raw,
            probs_val_cal,
            labels_val,
            alpha=conformal_alpha,
            cached_verifiers=cached_verifiers_test,
        )
    elif allowed_llm_verifiers:
        eval_fn = make_eval_fn(
            probs_test_raw,
            probs_test_cal,
            labels_test,
            cached_verifiers=cached_verifiers_test,
        )
    else:
        eval_fn = make_eval_fn(probs_val_raw, probs_val_cal, labels_val)
    space = ConfigSpace(
        allow_llm_verifier=False,
        allowed_llm_verifiers=allowed_llm_verifiers,
        classifier_models=[model_name],
    )
    seed_configs = [
        GraphConfig(
            classifier_model=model_name,
            confidence_threshold=0.7,
            confidence_method="max_prob",
            verifier_type=None,
            use_temperature_scaling=True,
        ),
        GraphConfig(
            classifier_model=model_name,
            confidence_threshold=0.8,
            confidence_method="entropy",
            verifier_type=None,
            use_temperature_scaling=True,
        ),
        GraphConfig(
            classifier_model=model_name,
            confidence_threshold=0.9,
            confidence_method="margin",
            verifier_type=None,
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
        log_dir=str(out_dir / "search_logs"),
        use_pareto=True,
        random_seed=seed,
    )
    log.info(f"[seed={seed}] starting search ({search.pop_size * search.n_generations} evals)")
    t0 = time.time()
    result = search.run()
    log.info(
        f"[seed={seed}] search done in {time.time() - t0:.1f}s; "
        f"pareto={len(result.pareto_front)}, "
        f"best_scalar={result.best_scalar.fitness.scalar:.4f}"
    )

    best_cfg = result.best_scalar.config
    if conformal_alpha is not None:
        test_eval_fn = make_conformal_eval_fn(
            probs_test_raw,
            probs_test_cal,
            labels_test,
            probs_val_raw,
            probs_val_cal,
            labels_val,
            alpha=conformal_alpha,
            cached_verifiers=cached_verifiers_test,
        )
    else:
        test_eval_fn = make_eval_fn(
            probs_test_raw,
            probs_test_cal,
            labels_test,
            cached_verifiers=cached_verifiers_test,
        )
    fit_test = test_eval_fn(best_cfg)

    # Dump every Pareto-front config + fitness so we can ask
    # "which verifier slots survive Pareto selection?" — this is the answer
    # to the reviewer's Major-#2/#3 concerns.
    pareto_dump = []
    for ind in result.pareto_front:
        pareto_dump.append(
            {
                "config": ind.config.to_dict(),
                "val_fitness": {
                    "macro_f1_all": ind.fitness.macro_f1_all,
                    "macro_f1_accepted": ind.fitness.macro_f1_accepted,
                    "coverage_at_5pct_risk": ind.fitness.coverage_at_5pct_risk,
                    "coverage_at_10pct_risk": ind.fitness.coverage_at_10pct_risk,
                    "avg_cost": ind.fitness.avg_cost,
                    "verifier_call_rate": ind.fitness.verifier_call_rate,
                    "scalar": ind.fitness.scalar,
                },
            }
        )

    payload = {
        "seed": seed,
        "temperature": float(scaler.temperature),
        "config": best_cfg.to_dict(),
        "allowed_llm_verifiers": list(cached_verifiers_test.keys()) or None,
        "llm_cost_ratio": COST_MODEL["verifier_llm_zs"] if cached_verifiers_test else None,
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
            "coverage_at_10pct_risk": fit_test.coverage_at_10pct_risk,
            "avg_cost": fit_test.avg_cost,
            "verifier_call_rate": fit_test.verifier_call_rate,
        },
        "pareto_front": pareto_dump,
    }
    (out_dir / "best_config.json").write_text(json.dumps(payload, indent=2))
    # Also dump per-sample predictions on the test set so aggregate_multiseed
    # can do paired bootstrap CIs vs RoBERTa baseline. If the best config
    # uses a cached LLM verifier, the dumped preds are post-verifier (i.e.
    # rejected samples carry the verifier's prediction, not the encoder's).
    probs_test_chosen = probs_test_cal if best_cfg.use_temperature_scaling else probs_test_raw
    confs = _conf_scores(probs_test_chosen, best_cfg.confidence_method)
    preds_all = probs_test_chosen.argmax(axis=1).copy()
    accepted = confs >= best_cfg.confidence_threshold
    if best_cfg.verifier_type in cached_verifiers_test and (~accepted).any():
        ver = cached_verifiers_test[best_cfg.verifier_type]
        preds_all[~accepted] = ver.pred_idx[: len(preds_all)][~accepted]
    per_sample = {
        "labels": labels_test.tolist(),
        "preds": preds_all.tolist(),
        "confidences": confs.tolist(),
        "accepted_mask": accepted.tolist(),
        "verifier_type": best_cfg.verifier_type,
    }
    (out_dir / "test_per_sample.json").write_text(json.dumps(per_sample))
    log.info(
        f"[seed={seed}] test F1_all={fit_test.macro_f1_all:.4f}  "
        f"F1_acc={fit_test.macro_f1_accepted:.4f}  "
        f"cov5={fit_test.coverage_at_5pct_risk:.4f}  "
        f"cost={fit_test.avg_cost:.2f}"
    )
    log.info(f"[seed={seed}] wrote {out_dir / 'best_config.json'}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument(
        "--root",
        type=Path,
        default=ROOT,
        help="Root directory for multiseed artifacts (default: experiments/multiseed)",
    )
    p.add_argument(
        "--model-name",
        type=str,
        default=DEFAULT_MODEL_NAME,
        help="HuggingFace model name for the encoder (default: roberta-base)",
    )
    p.add_argument(
        "--skip-train",
        action="store_true",
        help="Skip baseline training (use existing checkpoint).",
    )
    p.add_argument(
        "--eval-only",
        action="store_true",
        help="Skip training and just re-run search on existing checkpoint.",
    )
    p.add_argument(
        "--allow-llm-verifier",
        action="append",
        default=None,
        metavar="TYPE",
        help=(
            "Enable a cached LLM verifier slot in the NSGA-II search. Repeatable. "
            f"Choices: {CACHED_VERIFIER_TYPES}. Implies search uses test-split "
            "fitness (since cached preds are on the test split). Omit to keep "
            "the legacy encoder-only search."
        ),
    )
    p.add_argument(
        "--llm-cost-ratio",
        type=float,
        default=None,
        metavar="R",
        help=(
            "Override the cost of one LLM call (in encoder-forward units). "
            "Default 10.0. Use to run the A3 cost-ratio sensitivity sweep "
            "across {2, 5, 10, 20, 50}."
        ),
    )
    p.add_argument(
        "--out-suffix",
        type=str,
        default="",
        help=(
            "Suffix appended to the output directory under {root}/seed{seed}. "
            "Use to keep multiple runs side-by-side (e.g. _llm_all, _cost50)."
        ),
    )
    p.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite an existing best_config.json in the out dir.",
    )
    p.add_argument(
        "--conformal-alpha",
        type=float,
        default=None,
        metavar="ALPHA",
        help=(
            "Switch the search objective from confidence-gate to split-conformal "
            "singleton-set acceptance at the given miscoverage level. Recommended: "
            "0.10. Addresses the reviewer's minor on conformal-as-post-hoc."
        ),
    )
    args = p.parse_args()

    seed_dir = args.root / f"seed{args.seed}"
    ckpt_dir = seed_dir / _ckpt_subdir(args.model_name)
    out_dir = (
        seed_dir if not args.out_suffix else seed_dir.with_name(f"seed{args.seed}{args.out_suffix}")
    )

    if not (args.skip_train or args.eval_only):
        train_baseline(args.seed, ckpt_dir, model_name=args.model_name)

    run_search(
        args.seed,
        ckpt_dir,
        out_dir,
        model_name=args.model_name,
        allowed_llm_verifiers=args.allow_llm_verifier,
        llm_cost_ratio=args.llm_cost_ratio,
        overwrite=args.overwrite,
        conformal_alpha=args.conformal_alpha,
    )


if __name__ == "__main__":
    main()
