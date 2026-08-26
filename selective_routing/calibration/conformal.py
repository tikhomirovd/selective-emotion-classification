"""
Split-conformal predictors for selective classification.

Two variants are provided:
  - SplitConformal:           one global threshold (marginal coverage)
  - ClassConditionalConformal: one threshold per ground-truth class
                               (conditional coverage; mitigates class imbalance)

Both use the classic Lei et al. (2018) / Angelopoulos & Bates (2023) split
construction with the standard nonconformity score s = 1 - p_y. At test time
the predictor returns a prediction set; a singleton set is treated as an
"accepted" prediction for selective-prediction analysis, while a multi-class
set or empty set is treated as an abstention.

References:
    - Lei, G'Sell, Rinaldo, Tibshirani, Wasserman (2018). "Distribution-Free
      Predictive Inference for Regression." JASA.
    - Angelopoulos & Bates (2023). "A Gentle Introduction to Conformal
      Prediction and Distribution-Free Uncertainty Quantification."
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np


__all__ = [
    "SplitConformal",
    "ClassConditionalConformal",
    "evaluate_conformal",
]


def _finite_sample_quantile_level(n: int, alpha: float) -> float:
    """
    Finite-sample-corrected quantile level for split conformal.

    Returns the empirical quantile q at which to threshold calibration
    scores so that test coverage is >= 1 - alpha (Angelopoulos & Bates,
    eq. 2.1).
    """
    return float(np.ceil((n + 1) * (1.0 - alpha)) / n)


@dataclass
class SplitConformal:
    """
    Marginal split conformal classifier.

    Calibration: collect nonconformity scores s_i = 1 - p_{y_i} on the
    calibration set and take the (1 - alpha)(1 + 1/n)-quantile q_hat.

    Prediction: include class c iff 1 - p_c <= q_hat, i.e.  p_c >= 1 - q_hat.

    Attributes set after .fit():
        alpha:           miscoverage level
        q_hat:           calibration threshold on the nonconformity score
        n_calib:         calibration size (for diagnostics / Hoeffding bound)
    """

    alpha: float = 0.10
    q_hat: float = float("nan")
    n_calib: int = 0

    # ------------------------------------------------------------------
    def fit(self, probs_calib: np.ndarray, labels_calib: np.ndarray) -> "SplitConformal":
        if probs_calib.ndim != 2:
            raise ValueError("probs_calib must be (N, C)")
        labels_calib = np.asarray(labels_calib, dtype=int)
        scores = 1.0 - probs_calib[np.arange(len(labels_calib)), labels_calib]
        self.n_calib = len(scores)
        level = min(_finite_sample_quantile_level(self.n_calib, self.alpha), 1.0)
        self.q_hat = float(np.quantile(scores, level, method="higher"))
        return self

    # ------------------------------------------------------------------
    def predict_sets(self, probs: np.ndarray) -> np.ndarray:
        """
        Returns a boolean mask of shape (N, C). entry [i, c] is True iff
        class c is included in the prediction set for example i.
        """
        if np.isnan(self.q_hat):
            raise RuntimeError("SplitConformal not fitted; call .fit(...) first.")
        return probs >= (1.0 - self.q_hat)


@dataclass
class ClassConditionalConformal:
    """
    Class-conditional split conformal classifier.

    Calibrates a separate threshold q_hat_y per ground-truth class y.
    This gives conditional coverage: P(y in S(X) | Y = y) >= 1 - alpha
    for every class y with sufficient calibration mass.

    Useful when the marginal predictor over-covers easy classes and
    completely abstains on hard classes (typical for emotion data where
    surprise/disgust are rare and confidently wrong).

    Attributes set after .fit():
        alpha:                miscoverage level
        per_class_q_hat:      array of shape (C,); NaN for unseen classes
        per_class_n_calib:    array of shape (C,) with per-class calib sizes
    """

    alpha: float = 0.10
    per_class_q_hat: Optional[np.ndarray] = None
    per_class_n_calib: Optional[np.ndarray] = None
    fallback_q_hat: float = float("nan")  # marginal threshold for classes with n=0

    # ------------------------------------------------------------------
    def fit(self, probs_calib: np.ndarray, labels_calib: np.ndarray) -> "ClassConditionalConformal":
        if probs_calib.ndim != 2:
            raise ValueError("probs_calib must be (N, C)")
        labels_calib = np.asarray(labels_calib, dtype=int)
        n, c = probs_calib.shape

        scores_all = 1.0 - probs_calib[np.arange(len(labels_calib)), labels_calib]
        self.per_class_q_hat = np.full(c, np.nan, dtype=float)
        self.per_class_n_calib = np.zeros(c, dtype=int)

        # Marginal fallback for classes with too few samples
        level_marginal = min(_finite_sample_quantile_level(n, self.alpha), 1.0)
        self.fallback_q_hat = float(np.quantile(scores_all, level_marginal, method="higher"))

        for y in range(c):
            mask = labels_calib == y
            n_y = int(mask.sum())
            self.per_class_n_calib[y] = n_y
            if n_y == 0:
                # No calibration data for this class -> use marginal as fallback
                self.per_class_q_hat[y] = self.fallback_q_hat
                continue
            level = min(_finite_sample_quantile_level(n_y, self.alpha), 1.0)
            self.per_class_q_hat[y] = float(np.quantile(scores_all[mask], level, method="higher"))
        return self

    # ------------------------------------------------------------------
    def predict_sets(self, probs: np.ndarray) -> np.ndarray:
        """
        Class-conditional thresholding: include class c iff
        p_c >= 1 - q_hat_c.
        """
        if self.per_class_q_hat is None:
            raise RuntimeError("ClassConditionalConformal not fitted; call .fit(...) first.")
        thresholds = 1.0 - self.per_class_q_hat  # (C,)
        return probs >= thresholds[None, :]


# ---------------------------------------------------------------------------
# Evaluation helpers
# ---------------------------------------------------------------------------

@dataclass
class ConformalEvalResult:
    """
    Summary metrics for a conformal predictor on a test set.

    "Accepted" examples = those with a singleton prediction set; the predicted
    class is taken to be the unique element of the set.

    Empty sets count as abstentions but are also flagged separately for
    diagnosis (they signal that no class met the threshold).
    """
    alpha: float
    empirical_coverage: float      # P(y in S(X))
    empirical_risk: float          # 1 - empirical_coverage
    avg_set_size: float
    set_size_dist: Dict[int, float]  # size -> fraction of test examples
    p_singleton: float             # fraction of singleton sets
    p_empty: float                 # fraction of empty sets
    f1_accepted: float             # macro-F1 over singletons (argmax of set)
    acceptance_rate: float         # fraction with |S(X)| == 1
    per_class_coverage: Dict[int, float]
    per_class_acceptance: Dict[int, float]


def evaluate_conformal(
    sets: np.ndarray,
    probs: np.ndarray,
    labels: np.ndarray,
    alpha: float,
    label_names: Optional[List[str]] = None,
) -> ConformalEvalResult:
    """
    Compute coverage / risk / set-size / F1_accepted from a (N, C) boolean
    inclusion matrix.

    For "accepted" predictions we take the unique class when |S(X)| == 1.
    """
    from sklearn.metrics import f1_score

    n, c = sets.shape
    labels = np.asarray(labels, dtype=int)
    set_sizes = sets.sum(axis=1)
    in_set = sets[np.arange(n), labels]
    empirical_coverage = float(in_set.mean())

    # Set-size distribution
    size_counts = np.bincount(set_sizes, minlength=c + 1)
    size_dist = {int(k): float(v) / n for k, v in enumerate(size_counts) if v > 0}

    singleton_mask = set_sizes == 1
    empty_mask = set_sizes == 0
    p_singleton = float(singleton_mask.mean())
    p_empty = float(empty_mask.mean())

    # F1 over accepted (singleton) examples; predicted class is unique element
    if singleton_mask.sum() > 0:
        accepted_preds = sets[singleton_mask].argmax(axis=1)
        accepted_labels = labels[singleton_mask]
        f1_acc = float(
            f1_score(
                accepted_labels,
                accepted_preds,
                labels=list(range(c)),
                average="macro",
                zero_division=0,
            )
        )
    else:
        f1_acc = 0.0

    # Per-class coverage and acceptance
    per_class_cov: Dict[int, float] = {}
    per_class_acc: Dict[int, float] = {}
    for y in range(c):
        mask = labels == y
        if mask.sum() == 0:
            continue
        per_class_cov[y] = float(in_set[mask].mean())
        per_class_acc[y] = float(singleton_mask[mask].mean())

    return ConformalEvalResult(
        alpha=alpha,
        empirical_coverage=empirical_coverage,
        empirical_risk=1.0 - empirical_coverage,
        avg_set_size=float(set_sizes.mean()),
        set_size_dist=size_dist,
        p_singleton=p_singleton,
        p_empty=p_empty,
        f1_accepted=f1_acc,
        acceptance_rate=p_singleton,
        per_class_coverage=per_class_cov,
        per_class_acceptance=per_class_acc,
    )


def hoeffding_validity_bound(n_calib: int, alpha: float, delta: float = 0.05) -> float:
    """
    Two-sided Hoeffding bound on the empirical coverage gap at level 1-delta.

    Useful as a sanity check: with probability 1 - delta over the calibration
    split, |empirical_coverage_test - (1 - alpha)| <= bound (asymptotically
    valid for any bounded score).
    """
    return float(np.sqrt(np.log(2.0 / delta) / (2.0 * n_calib)))
