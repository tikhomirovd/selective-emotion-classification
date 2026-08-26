"""
Baseline A — Single Model (no multi-agent pipeline).

Trains or loads a single encoder classifier and evaluates it on a dataset.
This is the reference point against which the multi-agent system is compared.

Supports two modes:
  1. Fine-tuned encoder (RoBERTa / XLM-R) — trained on the target dataset
  2. Qwen1.5 few-shot prompt via OpenAI-compatible API — "out of the box" LLM

Usage:
    # Encoder baseline
    baseline = SingleModelBaseline(
        model_name="roberta-base",
        label_names=ekman_labels,
        mode="encoder",
    )
    baseline.train(train_wrapper, val_wrapper)
    results = baseline.evaluate(test_wrapper)

    # LLM baseline
    baseline = SingleModelBaseline(
        model_name="Qwen/Qwen1.5-7B-Chat",
        label_names=ekman_labels,
        mode="llm",
        api_base="http://localhost:8000/v1",
    )
    results = baseline.evaluate(test_wrapper)
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Dict, List, Optional

import numpy as np
import torch
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    Trainer,
    TrainingArguments,
)

from selective_routing.calibration.metrics import calibration_summary
from selective_routing.calibration.temperature_scale import TemperatureScaler
from selective_routing.data_utils import DatasetWrapper, TokenizedDataset

logger = logging.getLogger(__name__)


@dataclass
class BaselineResult:
    macro_f1: float
    accuracy: float
    per_class_f1: Dict[str, float]
    calibration: Dict[str, float]  # ECE, MCE, Brier
    probs: np.ndarray  # (N, C) — for calibration plots
    preds: np.ndarray  # (N,)
    labels: np.ndarray  # (N,)
    mode: str


class SingleModelBaseline:
    """
    Baseline A: single model without any multi-agent routing.

    Args:
        model_name: HuggingFace model name or local checkpoint
        label_names: target class labels
        mode: "encoder" (fine-tuned) or "llm" (few-shot prompt)
        api_base: LLM API base URL (mode="llm" only)
        api_key: LLM API key
        max_length: tokenizer max sequence length
        device: training/inference device
    """

    def __init__(
        self,
        model_name: str,
        label_names: List[str],
        mode: str = "encoder",
        api_base: str = "http://localhost:8000/v1",
        api_key: str = "EMPTY",
        max_length: int = 128,
        device: Optional[str] = None,
    ):
        self.model_name = model_name
        self.label_names = label_names
        self.num_labels = len(label_names)
        self.mode = mode
        self.api_base = api_base
        self.api_key = api_key
        self.max_length = max_length

        if device is None:
            device = (
                "cuda"
                if torch.cuda.is_available()
                else ("mps" if torch.backends.mps.is_available() else "cpu")
            )
        self.device = device
        self.scaler: Optional[TemperatureScaler] = None

    # ------------------------------------------------------------------
    def train(
        self,
        train_wrapper: DatasetWrapper,
        val_wrapper: DatasetWrapper,
        output_dir: str = "experiments/single_model",
        n_epochs: int = 3,
        batch_size: int = 32,
        lr: float = 2e-5,
        calibrate: bool = True,
        seed: int = 42,
    ) -> "SingleModelBaseline":
        """Fine-tune the encoder on training data (mode='encoder' only)."""
        if self.mode != "encoder":
            raise ValueError("train() is only for mode='encoder'")

        tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        train_ds = TokenizedDataset(train_wrapper, tokenizer, self.max_length)
        val_ds = TokenizedDataset(val_wrapper, tokenizer, self.max_length)

        model = AutoModelForSequenceClassification.from_pretrained(
            self.model_name,
            num_labels=self.num_labels,
            ignore_mismatched_sizes=True,
        )

        args = TrainingArguments(
            output_dir=output_dir,
            num_train_epochs=n_epochs,
            per_device_train_batch_size=batch_size,
            per_device_eval_batch_size=batch_size,
            learning_rate=lr,
            eval_strategy="epoch",
            save_strategy="epoch",
            load_best_model_at_end=True,
            metric_for_best_model="eval_loss",
            logging_steps=50,
            report_to="none",
            seed=seed,
            data_seed=seed,
        )

        trainer = Trainer(
            model=model,
            args=args,
            train_dataset=train_ds,
            eval_dataset=val_ds,
        )
        trainer.train()

        self._model = model
        self._tokenizer = tokenizer

        # Calibrate on validation set
        if calibrate:
            val_logits, val_labels = self._get_logits(val_wrapper)
            self.scaler = TemperatureScaler().fit(val_logits, val_labels)
            logger.info(f"Calibration T = {self.scaler.temperature:.4f}")

        return self

    # ------------------------------------------------------------------
    def evaluate(self, test_wrapper: DatasetWrapper) -> BaselineResult:
        """Evaluate on a test split. Works for both encoder and llm modes."""
        if self.mode == "encoder":
            return self._evaluate_encoder(test_wrapper)
        else:
            return self._evaluate_llm(test_wrapper)

    # ------------------------------------------------------------------
    def _evaluate_encoder(self, wrapper: DatasetWrapper) -> BaselineResult:
        logits, labels = self._get_logits(wrapper)
        if self.scaler is not None:
            probs = self.scaler.calibrate(logits)
        else:
            # Plain softmax
            shifted = logits - logits.max(axis=1, keepdims=True)
            exp_l = np.exp(shifted)
            probs = exp_l / exp_l.sum(axis=1, keepdims=True)

        preds = probs.argmax(axis=1)
        macro_f1 = float(f1_score(labels, preds, average="macro", zero_division=0))
        accuracy = float((preds == labels).mean())
        per_class_f1 = {
            lbl: float(f1_score(labels == i, preds == i, zero_division=0))
            for i, lbl in enumerate(self.label_names)
        }
        calib = calibration_summary(probs, labels)

        return BaselineResult(
            macro_f1=macro_f1,
            accuracy=accuracy,
            per_class_f1=per_class_f1,
            calibration=calib,
            probs=probs,
            preds=preds,
            labels=labels,
            mode="encoder",
        )

    # ------------------------------------------------------------------
    def _evaluate_llm(self, wrapper: DatasetWrapper) -> BaselineResult:
        from selective_routing.agents.verifier import LLMVerifier

        verifier = LLMVerifier(
            label_names=self.label_names,
            model=self.model_name,
            api_base=self.api_base,
            api_key=self.api_key,
        )
        preds, labels_list, probs_list = [], [], []
        for sample in wrapper:
            out = verifier.predict(sample.text)
            preds.append(out.pred_label_idx)
            labels_list.append(sample.label_idx)
            probs_list.append(out.probs)

        preds = np.array(preds)
        labels = np.array(labels_list)
        probs = np.stack(probs_list, axis=0)

        macro_f1 = float(f1_score(labels, preds, average="macro", zero_division=0))
        accuracy = float((preds == labels).mean())
        per_class_f1 = {
            lbl: float(f1_score(labels == i, preds == i, zero_division=0))
            for i, lbl in enumerate(self.label_names)
        }
        calib = calibration_summary(probs, labels)

        return BaselineResult(
            macro_f1=macro_f1,
            accuracy=accuracy,
            per_class_f1=per_class_f1,
            calibration=calib,
            probs=probs,
            preds=preds,
            labels=labels,
            mode="llm",
        )

    # ------------------------------------------------------------------
    def _get_logits(self, wrapper: DatasetWrapper) -> tuple[np.ndarray, np.ndarray]:
        """Run encoder inference and return (logits, labels)."""
        tokenizer = getattr(self, "_tokenizer", None) or AutoTokenizer.from_pretrained(
            self.model_name
        )
        model = getattr(self, "_model", None)
        if model is None:
            raise RuntimeError("Call .train() or load a checkpoint first.")

        model.eval()
        model.to(self.device)
        ds = TokenizedDataset(wrapper, tokenizer, self.max_length)
        loader = DataLoader(ds, batch_size=64, shuffle=False)

        all_logits, all_labels = [], []
        with torch.no_grad():
            for batch in loader:
                input_ids = batch["input_ids"].to(self.device)
                attention_mask = batch["attention_mask"].to(self.device)
                out = model(input_ids=input_ids, attention_mask=attention_mask)
                all_logits.append(out.logits.cpu().float().numpy())
                all_labels.append(batch["labels"].numpy())

        return (
            np.concatenate(all_logits, axis=0),
            np.concatenate(all_labels, axis=0),
        )
