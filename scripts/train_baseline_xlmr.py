"""
Train XLM-RoBERTa-base on GoEmotions and/or CEDR for E24 (multilingual transfer).

Two intended runs:
  A.  --train-dataset goemotions
      Pure cross-lingual transfer baseline (analogue to RoBERTa-base GE→ED).

  B.  --init-from experiments/single_model_xlmr_ge --train-dataset cedr
      Continued fine-tune of A on CEDR train (multilingual upper bound).

Usage:
  uv run python scripts/train_baseline_xlmr.py --train-dataset goemotions \\
      --output-dir experiments/single_model_xlmr_ge \\
      --log-file experiments/e24/logs/train_xlmr_ge.log

  uv run python scripts/train_baseline_xlmr.py --train-dataset cedr \\
      --init-from experiments/single_model_xlmr_ge \\
      --output-dir experiments/single_model_xlmr_ge_cedr \\
      --log-file experiments/e24/logs/train_xlmr_ge_cedr.log
"""

from __future__ import annotations

import argparse
import json
import logging
import subprocess
import sys
import time
from argparse import ArgumentTypeError
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    Trainer,
    TrainingArguments,
)

from selective_routing.agents.label_mapper import EKMAN_LABELS
from selective_routing.data_utils import DatasetWrapper, TokenizedDataset

LOGGER_NAME = "e24_train"


# ---------------------------------------------------------------------------
# Minimal index-based subset of a DatasetWrapper (no upstream changes)
# ---------------------------------------------------------------------------
class _SubsetWrapper:
    """Acts like a DatasetWrapper for ``TokenizedDataset`` but exposes only
    a fixed subset of indices into the parent. Required because
    ``DatasetWrapper`` does not ship with a built-in ``.subset()`` method."""

    def __init__(self, parent: DatasetWrapper, indices: list[int]) -> None:
        self.parent = parent
        self.indices = list(indices)

    def __len__(self) -> int:
        return len(self.indices)

    def __iter__(self):
        for i in self.indices:
            yield self.parent[i]

    def __getitem__(self, idx: int):
        return self.parent[self.indices[idx]]

    @property
    def label_names(self):
        return self.parent.label_names

    @property
    def num_classes(self):
        return self.parent.num_classes


def _parse_log_level(name: str) -> int:
    m = {
        "DEBUG": logging.DEBUG,
        "INFO": logging.INFO,
        "WARNING": logging.WARNING,
        "ERROR": logging.ERROR,
    }
    u = name.upper().strip()
    if u not in m:
        raise ArgumentTypeError("use DEBUG, INFO, WARNING, or ERROR")
    return m[u]


def setup_e24_train_logging(log_file: Path | None, level: int = logging.INFO) -> logging.Logger:
    log = logging.getLogger(LOGGER_NAME)
    log.handlers.clear()
    log.setLevel(level)
    log.propagate = False
    fmt = logging.Formatter(
        fmt="%(asctime)s | %(levelname)-7s | %(message)s",
        datefmt="%Y-%m-%dT%H:%M:%SZ",
    )
    fmt.converter = time.gmtime
    sh = logging.StreamHandler(sys.stdout)
    sh.setLevel(level)
    sh.setFormatter(fmt)
    log.addHandler(sh)
    if log_file is not None:
        log_file.parent.mkdir(parents=True, exist_ok=True)
        fh = logging.FileHandler(log_file, encoding="utf-8", mode="a")
        fh.setLevel(level)
        fh.setFormatter(fmt)
        log.addHandler(fh)
    return log


def _try_git_sha() -> str | None:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=Path(__file__).resolve().parent.parent,
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return None


def _pick_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


# ---------------------------------------------------------------------------
# Dataset assembly
# ---------------------------------------------------------------------------
def _build_train_val(
    name: str,
    *,
    cedr_val_frac: float,
    seed: int,
    log: logging.Logger,
) -> tuple[DatasetWrapper, DatasetWrapper, dict[str, list[int]]]:
    """Return (train_wrapper, val_wrapper, split_meta).

    For "goemotions": uses HF train/validation splits as-is.
    For "cedr":       stratified split CEDR train into train/val (no native val).
    For "goemotions+cedr": concatenation is *not* supported here; the canonical
                           E24 protocol is continued training (A→B) which trains
                           one dataset at a time via --init-from. If you really
                           want a single mixed run, write your own combined wrapper.
    """
    if name == "goemotions":
        train = DatasetWrapper("goemotions", split="train", target_taxonomy="ekman")
        val = DatasetWrapper("goemotions", split="validation", target_taxonomy="ekman")
        log.info("GoEmotions: train=%d val=%d", len(train), len(val))
        return train, val, {}

    if name == "cedr":
        full = DatasetWrapper("cedr", split="train", target_taxonomy="ekman")
        labels_arr = np.array([s.label_idx for s in full], dtype=np.int64)
        n = len(labels_arr)
        rng = np.random.default_rng(seed)
        # Stratified split per Ekman class
        all_idx = np.arange(n)
        val_idx_list: list[int] = []
        train_idx_list: list[int] = []
        for cls in np.unique(labels_arr):
            cls_idx = all_idx[labels_arr == cls]
            rng.shuffle(cls_idx)
            n_val = max(1, int(round(len(cls_idx) * cedr_val_frac)))
            val_idx_list.extend(cls_idx[:n_val].tolist())
            train_idx_list.extend(cls_idx[n_val:].tolist())
        val_idx = np.array(sorted(val_idx_list), dtype=np.int64)
        train_idx = np.array(sorted(train_idx_list), dtype=np.int64)
        log.info(
            "CEDR stratified split (val_frac=%.2f, seed=%d): train=%d val=%d",
            cedr_val_frac,
            seed,
            len(train_idx),
            len(val_idx),
        )
        train_w = _SubsetWrapper(full, train_idx.tolist())
        val_w = _SubsetWrapper(full, val_idx.tolist())
        return (
            train_w,
            val_w,
            {
                "cedr_train_indices": train_idx.tolist(),
                "cedr_val_indices": val_idx.tolist(),
            },
        )

    raise ValueError(f"Unsupported --train-dataset: {name!r}")


# ---------------------------------------------------------------------------
# Compute eval metrics for HF Trainer
# ---------------------------------------------------------------------------
def _compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=1)
    return {
        "macro_f1": float(f1_score(labels, preds, average="macro", zero_division=0)),
        "accuracy": float(accuracy_score(labels, preds)),
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main() -> None:
    p = argparse.ArgumentParser(description="E24 — train XLM-R on GE / CEDR / continued")
    p.add_argument(
        "--model",
        default="xlm-roberta-base",
        help="HF model name when --init-from is not given (default: xlm-roberta-base).",
    )
    p.add_argument(
        "--init-from",
        type=Path,
        default=None,
        help="Optional path to a local checkpoint dir for continued training. "
        "When set, model weights are loaded from this path; tokenizer is "
        "still loaded from --tokenizer (default: --model).",
    )
    p.add_argument(
        "--tokenizer",
        default=None,
        help="Tokenizer to use (HF name or local path). Defaults to --model "
        "(or xlm-roberta-base when --init-from is set without --tokenizer).",
    )
    p.add_argument(
        "--train-dataset",
        choices=["goemotions", "cedr"],
        required=True,
        help="Which dataset to train on. Use repeated runs with --init-from for A→B.",
    )
    p.add_argument(
        "--cedr-val-frac",
        type=float,
        default=0.1,
        help="Fraction of CEDR train to hold out as validation (stratified, seed=--seed).",
    )
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--epochs", type=float, default=3.0)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--max-length", type=int, default=128)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--save-strategy", choices=["epoch", "steps", "no"], default="epoch")
    p.add_argument("--save-steps", type=int, default=500)
    p.add_argument("--logging-steps", type=int, default=50)
    p.add_argument("--device", default=None, help="cuda | mps | cpu (default: auto).")
    p.add_argument("--log-file", type=Path, default=None)
    p.add_argument("--log-level", type=_parse_log_level, default=logging.INFO)
    args = p.parse_args()

    log = setup_e24_train_logging(args.log_file, args.log_level)
    device = args.device or _pick_device()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    tokenizer_src = args.tokenizer or (args.model if args.init_from is None else "xlm-roberta-base")
    model_src = str(args.init_from) if args.init_from is not None else args.model

    log.info(
        "E24 train start | dataset=%s | model_src=%s | tokenizer_src=%s | "
        "epochs=%s | batch=%d | lr=%g | max_len=%d | device=%s | seed=%d | output=%s",
        args.train_dataset,
        model_src,
        tokenizer_src,
        args.epochs,
        args.batch_size,
        args.lr,
        args.max_length,
        device,
        args.seed,
        args.output_dir,
    )

    # ── 1. Data ───────────────────────────────────────────────────────────
    train_w, val_w, split_meta = _build_train_val(
        args.train_dataset,
        cedr_val_frac=args.cedr_val_frac,
        seed=args.seed,
        log=log,
    )
    if list(train_w.label_names) != list(EKMAN_LABELS):
        log.warning(
            "DatasetWrapper label order differs from EKMAN_LABELS — sanity-check mapping. "
            "wrapper=%s ekman=%s",
            train_w.label_names,
            EKMAN_LABELS,
        )

    # ── 2. Tokenizer + model ─────────────────────────────────────────────
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_src)
    model = AutoModelForSequenceClassification.from_pretrained(
        model_src,
        num_labels=len(EKMAN_LABELS),
        ignore_mismatched_sizes=True,
    )
    model.to(device)
    n_params = sum(p.numel() for p in model.parameters())
    log.info("Model loaded: params=%.2fM", n_params / 1e6)

    train_ds = TokenizedDataset(train_w, tokenizer, args.max_length)
    val_ds = TokenizedDataset(val_w, tokenizer, args.max_length)

    # ── 3. Trainer ────────────────────────────────────────────────────────
    use_fp16 = device == "cuda"
    use_bf16 = device == "cuda" and torch.cuda.is_bf16_supported()
    if use_bf16:
        use_fp16 = False
    targs = TrainingArguments(
        output_dir=str(args.output_dir),
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        learning_rate=args.lr,
        eval_strategy="epoch",
        save_strategy=args.save_strategy,
        save_steps=args.save_steps,
        load_best_model_at_end=(args.save_strategy == "epoch"),
        metric_for_best_model="macro_f1",
        greater_is_better=True,
        logging_steps=args.logging_steps,
        report_to="none",
        seed=args.seed,
        fp16=use_fp16,
        bf16=use_bf16,
    )

    trainer = Trainer(
        model=model,
        args=targs,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        compute_metrics=_compute_metrics,
    )

    t0 = time.perf_counter()
    trainer.train()
    dt = time.perf_counter() - t0
    log.info("Train finished in %.1fs (%.2f h)", dt, dt / 3600.0)

    eval_out = trainer.evaluate()
    log.info(
        "Eval on val: macro_f1=%.4f acc=%.4f loss=%.4f",
        eval_out.get("eval_macro_f1", float("nan")),
        eval_out.get("eval_accuracy", float("nan")),
        eval_out.get("eval_loss", float("nan")),
    )

    # Persist tokenizer alongside the final model so downstream scripts can
    # load it from the output dir directly.
    tokenizer.save_pretrained(str(args.output_dir))
    trainer.save_model(str(args.output_dir))
    log.info("Saved final model + tokenizer to %s", args.output_dir)

    # Summary
    summary = {
        "experiment": "E24_train",
        "config": {
            "train_dataset": args.train_dataset,
            "model_src": model_src,
            "tokenizer_src": tokenizer_src,
            "init_from": str(args.init_from) if args.init_from is not None else None,
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "lr": args.lr,
            "max_length": args.max_length,
            "seed": args.seed,
            "device": device,
            "fp16": use_fp16,
            "bf16": use_bf16,
            "git_sha": _try_git_sha(),
            "output_dir": str(args.output_dir),
            "cedr_val_frac": args.cedr_val_frac if args.train_dataset == "cedr" else None,
        },
        "train_runtime_s": round(dt, 2),
        "n_params": n_params,
        "n_train_samples": len(train_ds),
        "n_val_samples": len(val_ds),
        "best_metrics": {
            "eval_macro_f1": float(eval_out.get("eval_macro_f1", 0.0)),
            "eval_accuracy": float(eval_out.get("eval_accuracy", 0.0)),
            "eval_loss": float(eval_out.get("eval_loss", 0.0)),
        },
        "split_meta": split_meta,
    }
    out_path = args.output_dir / "train_summary.json"
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    log.info("Saved %s", out_path)


if __name__ == "__main__":
    main()
