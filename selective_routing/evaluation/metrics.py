"""
Evaluation metrics for the full comparison table.

Computes and formats all metrics needed for the thesis comparison:
  - macro-F1 (all, accepted, verifier subsets)
  - Accuracy
  - Coverage @ k% risk  (selective prediction quality)
  - Average cost per sample
  - Verifier call rate
  - ECE / Brier (calibration quality)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Dict, List, Optional

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    f1_score,
)

from selective_routing.calibration.metrics import calibration_summary

if TYPE_CHECKING:
    import pandas as pd


@dataclass
class EvalResult:
    """Aggregated evaluation result for one system on one dataset."""
    system_name: str
    dataset_name: str

    # Classification quality
    macro_f1: float
    accuracy: float
    macro_f1_accepted: Optional[float] = None     # fast-path subset
    macro_f1_verifier: Optional[float] = None     # verifier subset

    # Selective prediction
    coverage_at_5pct_risk: Optional[float] = None
    coverage_at_10pct_risk: Optional[float] = None
    verifier_call_rate: Optional[float] = None

    # Cost
    avg_cost: Optional[float] = None

    # Calibration
    ece: Optional[float] = None
    brier: Optional[float] = None

    # Raw data (for plotting)
    probs: Optional[np.ndarray] = None
    preds: Optional[np.ndarray] = None
    labels: Optional[np.ndarray] = None

    def to_row(self) -> Dict[str, str]:
        """Format as a dict of strings for DataFrame / LaTeX table."""
        def fmt(v, decimals=4):
            return f"{v:.{decimals}f}" if v is not None else "—"

        return {
            "System": self.system_name,
            "Dataset": self.dataset_name,
            "macro-F1": fmt(self.macro_f1),
            "Accuracy": fmt(self.accuracy),
            "macro-F1 (accepted)": fmt(self.macro_f1_accepted),
            "Coverage@5%": fmt(self.coverage_at_5pct_risk),
            "Coverage@10%": fmt(self.coverage_at_10pct_risk),
            "Verifier rate": fmt(self.verifier_call_rate),
            "Avg cost": fmt(self.avg_cost, decimals=2),
            "ECE": fmt(self.ece),
            "Brier": fmt(self.brier),
        }


def compute_eval_result(
    system_name: str,
    dataset_name: str,
    preds: np.ndarray,
    labels: np.ndarray,
    probs: Optional[np.ndarray] = None,
    confidences: Optional[np.ndarray] = None,
    costs: Optional[np.ndarray] = None,
    used_verifier: Optional[np.ndarray] = None,
    confidence_threshold: Optional[float] = None,
) -> EvalResult:
    """
    Compute a full EvalResult from raw predictions.

    Args:
        preds: (N,) predicted class indices
        labels: (N,) ground-truth class indices
        probs: (N, C) softmax probabilities (optional, for calibration)
        confidences: (N,) confidence scores (optional, for coverage-risk)
        costs: (N,) per-sample costs (optional)
        used_verifier: (N,) bool — which samples went to verifier
        confidence_threshold: threshold used for gating (to split accepted/verifier)
    """
    macro_f1 = float(f1_score(labels, preds, average="macro", zero_division=0))
    accuracy = float(accuracy_score(labels, preds))

    # Calibration
    ece, brier = None, None
    if probs is not None:
        calib = calibration_summary(probs, labels)
        ece = calib["ece"]
        brier = calib["brier"]

    # Subset F1
    macro_f1_accepted, macro_f1_verifier = None, None
    if used_verifier is not None:
        fast_mask = ~used_verifier.astype(bool)
        ver_mask = used_verifier.astype(bool)
        if fast_mask.sum() > 0:
            macro_f1_accepted = float(
                f1_score(labels[fast_mask], preds[fast_mask],
                         average="macro", zero_division=0)
            )
        if ver_mask.sum() > 0:
            macro_f1_verifier = float(
                f1_score(labels[ver_mask], preds[ver_mask],
                         average="macro", zero_division=0)
            )
    elif confidences is not None and confidence_threshold is not None:
        fast_mask = confidences >= confidence_threshold
        if fast_mask.sum() > 0:
            macro_f1_accepted = float(
                f1_score(labels[fast_mask], preds[fast_mask],
                         average="macro", zero_division=0)
            )

    # Coverage-risk
    cov5, cov10 = None, None
    if confidences is not None:
        errors = (preds != labels).astype(float)
        cov5 = _coverage_at_risk(confidences, errors, 0.05)
        cov10 = _coverage_at_risk(confidences, errors, 0.10)

    avg_cost = float(costs.mean()) if costs is not None else None
    ver_rate = float(used_verifier.mean()) if used_verifier is not None else None

    return EvalResult(
        system_name=system_name,
        dataset_name=dataset_name,
        macro_f1=macro_f1,
        accuracy=accuracy,
        macro_f1_accepted=macro_f1_accepted,
        macro_f1_verifier=macro_f1_verifier,
        coverage_at_5pct_risk=cov5,
        coverage_at_10pct_risk=cov10,
        verifier_call_rate=ver_rate,
        avg_cost=avg_cost,
        ece=ece,
        brier=brier,
        probs=probs,
        preds=preds,
        labels=labels,
    )


def _coverage_at_risk(confs, errors, target_risk, n_points=500):
    thresholds = np.linspace(0.0, 1.0, n_points)
    best_cov = 0.0
    for τ in thresholds:
        accepted = confs > τ
        if accepted.sum() == 0:
            continue
        risk = float(errors[accepted].mean())
        cov = float(accepted.mean())
        if risk <= target_risk and cov > best_cov:
            best_cov = cov
    return best_cov


def comparison_table(results: List[EvalResult]) -> "pd.DataFrame":
    """Build a pandas DataFrame comparison table from a list of EvalResult.

    pandas is imported lazily: this is the only place in the package that
    needs it, and it is not on the path of any analysis that runs offline.
    """
    import pandas as pd

    rows = [r.to_row() for r in results]
    return pd.DataFrame(rows)
