"""
Agent A — Fast Classifier.

Wraps a fine-tuned encoder model (RoBERTa / XLM-R) for multi-class
emotion classification. Returns raw logits + softmax probabilities.
Cost: one encoder forward pass per call.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional

import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer


@dataclass
class ClassifierOutput:
    logits: np.ndarray  # shape (C,)
    probs: np.ndarray  # shape (C,) — softmax
    pred_label_idx: int
    pred_label: str
    label_names: List[str]
    cost: float = 1.0  # normalised cost (1.0 = one encoder pass)


class FastClassifier:
    """
    Encoder-based emotion classifier (Agent A).

    Args:
        model_name_or_path: HuggingFace model name or local path
            e.g. "roberta-base", "xlm-roberta-base",
                 "cardiffnlp/twitter-roberta-base-emotion"
        label_names: ordered list of target class names
        max_length: tokenizer max sequence length
        device: "cpu", "cuda", or "mps"
        batch_size: batch size for batch inference

    Example:
        clf = FastClassifier("roberta-base", label_names=["joy","sadness",...])
        clf.load()
        out = clf.predict("I feel so happy today!")
        print(out.pred_label, out.probs)
    """

    def __init__(
        self,
        model_name_or_path: str,
        label_names: List[str],
        max_length: int = 128,
        device: Optional[str] = None,
        batch_size: int = 32,
    ):
        self.model_name_or_path = model_name_or_path
        self.label_names = label_names
        self.num_labels = len(label_names)
        self.max_length = max_length
        self.batch_size = batch_size

        if device is None:
            if torch.cuda.is_available():
                device = "cuda"
            elif torch.backends.mps.is_available():
                device = "mps"
            else:
                device = "cpu"
        self.device = torch.device(device)

        self.model: Optional[AutoModelForSequenceClassification] = None
        self.tokenizer: Optional[AutoTokenizer] = None

    # ------------------------------------------------------------------
    def load(self) -> "FastClassifier":
        """Load tokenizer and model weights."""
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name_or_path)
        self.model = AutoModelForSequenceClassification.from_pretrained(
            self.model_name_or_path,
            num_labels=self.num_labels,
            ignore_mismatched_sizes=True,
        )
        self.model.to(self.device)
        self.model.eval()
        return self

    # ------------------------------------------------------------------
    def predict(self, text: str) -> ClassifierOutput:
        """Predict emotion label for a single text string."""
        return self.predict_batch([text])[0]

    # ------------------------------------------------------------------
    def predict_batch(self, texts: List[str]) -> List[ClassifierOutput]:
        """Predict emotion labels for a list of texts."""
        if self.model is None or self.tokenizer is None:
            raise RuntimeError("Call .load() before calling .predict()")

        outputs: List[ClassifierOutput] = []

        for i in range(0, len(texts), self.batch_size):
            batch_texts = texts[i : i + self.batch_size]
            enc = self.tokenizer(
                batch_texts,
                max_length=self.max_length,
                padding=True,
                truncation=True,
                return_tensors="pt",
            ).to(self.device)

            with torch.no_grad():
                raw = self.model(**enc)
            logits_batch = raw.logits.cpu().float().numpy()  # (B, C)

            for logits in logits_batch:
                # Stable softmax
                shifted = logits - logits.max()
                exp_l = np.exp(shifted)
                probs = exp_l / exp_l.sum()
                idx = int(probs.argmax())
                outputs.append(
                    ClassifierOutput(
                        logits=logits,
                        probs=probs,
                        pred_label_idx=idx,
                        pred_label=self.label_names[idx],
                        label_names=self.label_names,
                    )
                )

        return outputs

    # ------------------------------------------------------------------
    def get_logits_batch(self, texts: List[str]) -> np.ndarray:
        """Return raw logits matrix of shape (N, C) for a list of texts."""
        return np.stack([o.logits for o in self.predict_batch(texts)], axis=0)

    # ------------------------------------------------------------------
    def __repr__(self) -> str:
        return (
            f"FastClassifier(model={self.model_name_or_path!r}, "
            f"num_labels={self.num_labels}, device={self.device})"
        )
