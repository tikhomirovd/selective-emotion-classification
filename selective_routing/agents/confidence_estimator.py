"""
Agent B — Confidence Estimator.

Receives logits/probs from Agent A, estimates uncertainty, and decides
whether to accept the fast prediction or route to the verifier (Agent C).

Implements the selective prediction / reject-option logic:
  - if confidence > threshold θ → accept (fast path)
  - otherwise → reject (route to Agent C)

Reference: Geifman & El-Yaniv (2017) "Selective Classification for Deep
Neural Networks" (NeurIPS).
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Optional

import numpy as np

from selective_routing.calibration.temperature_scale import TemperatureScaler


class UncertaintyMethod(str, Enum):
    MAX_PROB = "max_prob"       # confidence = max softmax probability
    ENTROPY = "entropy"         # confidence = 1 - normalised Shannon entropy
    MARGIN = "margin"           # confidence = p1 - p2 (top-two margin)


@dataclass
class ConfidenceOutput:
    label_idx: int
    label: str
    confidence: float           # in [0, 1]
    accept: bool                # True → fast path; False → escalate to verifier
    method: str
    cost: float = 0.1           # cheap compared to a full LLM call


class ConfidenceEstimator:
    """
    Agent B: wraps a calibrated confidence score and a threshold gate.

    Args:
        threshold: θ — accept if confidence > θ (tunable by search)
        method: how to compute confidence from probs
        scaler: an optional fitted TemperatureScaler; if provided, logits
                are scaled before computing confidence
        label_names: list of class labels (for output)

    Example:
        est = ConfidenceEstimator(threshold=0.7, label_names=ekman_labels)
        out = est.estimate(probs=np.array([0.1, 0.05, 0.8, ...]))
        if out.accept:
            # use out.label directly
        else:
            # call Agent C
    """

    def __init__(
        self,
        threshold: float = 0.7,
        method: UncertaintyMethod = UncertaintyMethod.MAX_PROB,
        scaler: Optional[TemperatureScaler] = None,
        label_names: Optional[list] = None,
    ):
        self.threshold = threshold
        self.method = UncertaintyMethod(method)
        self.scaler = scaler
        self.label_names = label_names or []

    # ------------------------------------------------------------------
    def estimate(
        self,
        probs: Optional[np.ndarray] = None,
        logits: Optional[np.ndarray] = None,
    ) -> ConfidenceOutput:
        """
        Compute confidence for a single sample.

        Provide either `probs` (shape (C,)) or `logits` (shape (C,)).
        If `logits` is given and a scaler is attached, temperature scaling
        is applied first.
        """
        if probs is None and logits is None:
            raise ValueError("Provide either probs or logits.")

        if probs is None:
            # Apply temperature scaling if available
            if self.scaler is not None:
                scaled_logits = logits / self.scaler.temperature
            else:
                scaled_logits = logits
            shifted = scaled_logits - scaled_logits.max()
            exp_l = np.exp(shifted)
            probs = exp_l / exp_l.sum()

        confidence = self._compute_confidence(probs)
        label_idx = int(probs.argmax())
        label = self.label_names[label_idx] if self.label_names else str(label_idx)

        return ConfidenceOutput(
            label_idx=label_idx,
            label=label,
            confidence=float(confidence),
            accept=float(confidence) > self.threshold,
            method=self.method.value,
        )

    # ------------------------------------------------------------------
    def estimate_batch(
        self,
        probs: Optional[np.ndarray] = None,
        logits: Optional[np.ndarray] = None,
    ) -> list[ConfidenceOutput]:
        """Batch version: (N, C) → list of ConfidenceOutput."""
        if probs is None and logits is None:
            raise ValueError("Provide either probs or logits.")
        if probs is None:
            if self.scaler is not None:
                logits = logits / self.scaler.temperature
            shifted = logits - logits.max(axis=1, keepdims=True)
            exp_l = np.exp(shifted)
            probs = exp_l / exp_l.sum(axis=1, keepdims=True)

        return [self.estimate(probs=p) for p in probs]

    # ------------------------------------------------------------------
    def _compute_confidence(self, probs: np.ndarray) -> float:
        if self.method == UncertaintyMethod.MAX_PROB:
            return float(probs.max())

        elif self.method == UncertaintyMethod.ENTROPY:
            # Normalised entropy: H / log(C) → in [0, 1]; confidence = 1 - H_norm
            eps = 1e-12
            H = -np.sum(probs * np.log(probs + eps))
            H_max = np.log(len(probs))
            return float(1.0 - H / (H_max + eps))

        elif self.method == UncertaintyMethod.MARGIN:
            sorted_p = np.sort(probs)[::-1]
            return float(sorted_p[0] - sorted_p[1])

        raise ValueError(f"Unknown method: {self.method}")

    # ------------------------------------------------------------------
    def coverage_risk_curve(
        self,
        probs: np.ndarray,
        labels: np.ndarray,
        n_points: int = 100,
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Compute the coverage-risk curve for a batch.

        For each threshold τ in [0, 1]:
          - coverage(τ) = fraction of samples with confidence > τ
          - risk(τ) = error rate among accepted samples

        Returns:
            (coverages, risks) arrays of shape (n_points,)
        """
        confs = np.array([self._compute_confidence(p) for p in probs])
        preds = probs.argmax(axis=1)
        errors = (preds != labels).astype(float)

        thresholds = np.linspace(0.0, 1.0, n_points)
        coverages = np.zeros(n_points)
        risks = np.zeros(n_points)

        for i, tau in enumerate(thresholds):
            accepted = confs > tau
            coverages[i] = accepted.mean()
            if accepted.sum() > 0:
                risks[i] = errors[accepted].mean()
            else:
                risks[i] = 0.0

        return coverages, risks

    def __repr__(self) -> str:
        return (f"ConfidenceEstimator(threshold={self.threshold}, "
                f"method={self.method.value})")
