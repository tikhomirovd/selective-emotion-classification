"""
Router — confidence-based gating and coverage-risk analysis utilities.

The router encapsulates the selective prediction logic:
  - Given a batch of confidence scores and a threshold θ,
    partition samples into ACCEPTED (fast path) and REJECTED (verifier path).
  - Compute coverage-risk tradeoff over a range of thresholds.
  - Find the optimal threshold that achieves a target coverage or risk.
"""

from __future__ import annotations

from typing import List, Optional, Tuple

import numpy as np


class Router:
    """
    Stateless helper that implements the gate logic used in MASGraph.

    Args:
        threshold: default θ; can be overridden per call

    Example:
        router = Router(threshold=0.75)
        accept_mask = router.gate(confidences)  # bool array
        coverage, risk = router.coverage_at_risk(confs, errors, target_risk=0.05)
    """

    def __init__(self, threshold: float = 0.7):
        self.threshold = threshold

    # ------------------------------------------------------------------
    def gate(
        self,
        confidences: np.ndarray,
        threshold: Optional[float] = None,
    ) -> np.ndarray:
        """
        Return a boolean mask: True = accepted (fast path).

        Args:
            confidences: shape (N,) confidence scores in [0, 1]
            threshold: override self.threshold if provided
        """
        τ = threshold if threshold is not None else self.threshold
        return confidences > τ

    # ------------------------------------------------------------------
    def coverage_risk_curve(
        self,
        confidences: np.ndarray,
        errors: np.ndarray,
        n_points: int = 200,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Compute coverage-risk curve by varying threshold from 0 to 1.

        Args:
            confidences: (N,) confidence scores
            errors: (N,) binary array — 1 if prediction is wrong, else 0
            n_points: number of threshold values to evaluate

        Returns:
            (thresholds, coverages, risks) each of shape (n_points,)
        """
        thresholds = np.linspace(0.0, 1.0, n_points)
        coverages = np.zeros(n_points)
        risks = np.zeros(n_points)

        for i, τ in enumerate(thresholds):
            accepted = confidences > τ
            coverages[i] = accepted.mean()
            if accepted.sum() > 0:
                risks[i] = errors[accepted].mean()
            else:
                risks[i] = 0.0

        return thresholds, coverages, risks

    # ------------------------------------------------------------------
    def coverage_at_risk(
        self,
        confidences: np.ndarray,
        errors: np.ndarray,
        target_risk: float = 0.05,
        n_points: int = 1000,
    ) -> Tuple[float, float]:
        """
        Find the maximum coverage achievable at most `target_risk` error rate.

        Returns:
            (coverage, threshold) at the operating point
        """
        thresholds, coverages, risks = self.coverage_risk_curve(
            confidences, errors, n_points
        )
        # Among thresholds with risk ≤ target_risk, take the one with max coverage
        feasible = risks <= target_risk
        if not feasible.any():
            return 0.0, 1.0  # no feasible threshold
        best_idx = np.argmax(coverages[feasible])
        feasible_indices = np.where(feasible)[0]
        idx = feasible_indices[best_idx]
        return float(coverages[idx]), float(thresholds[idx])

    # ------------------------------------------------------------------
    def risk_at_coverage(
        self,
        confidences: np.ndarray,
        errors: np.ndarray,
        target_coverage: float = 0.9,
        n_points: int = 1000,
    ) -> Tuple[float, float]:
        """
        Find the risk when accepting exactly `target_coverage` fraction of samples.

        Returns:
            (risk, threshold) at the operating point
        """
        thresholds, coverages, risks = self.coverage_risk_curve(
            confidences, errors, n_points
        )
        # Find the threshold closest to target_coverage
        idx = int(np.argmin(np.abs(coverages - target_coverage)))
        return float(risks[idx]), float(thresholds[idx])

    # ------------------------------------------------------------------
    def partition(
        self,
        texts: List[str],
        confidences: np.ndarray,
        threshold: Optional[float] = None,
    ) -> Tuple[List[str], List[int], List[str], List[int]]:
        """
        Split texts into accepted and rejected groups.

        Returns:
            (accepted_texts, accepted_indices, rejected_texts, rejected_indices)
        """
        mask = self.gate(confidences, threshold)
        accepted_idx = list(np.where(mask)[0])
        rejected_idx = list(np.where(~mask)[0])
        return (
            [texts[i] for i in accepted_idx], accepted_idx,
            [texts[i] for i in rejected_idx], rejected_idx,
        )

    def __repr__(self) -> str:
        return f"Router(threshold={self.threshold})"
