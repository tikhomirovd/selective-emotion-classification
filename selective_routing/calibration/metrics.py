"""
Calibration metrics: ECE, MCE, Brier score, reliability diagram data.

Reference: Guo et al. (2017) "On Calibration of Modern Neural Networks"
"""

from __future__ import annotations

from typing import Dict, Tuple

import numpy as np


def expected_calibration_error(
    probs: np.ndarray,
    labels: np.ndarray,
    n_bins: int = 15,
) -> float:
    """
    Expected Calibration Error (ECE).

    Bins predictions by max confidence, computes |confidence - accuracy|
    per bin weighted by fraction of samples in each bin.

    Args:
        probs: (N, C) softmax probabilities
        labels: (N,) integer ground-truth class indices
        n_bins: number of confidence bins

    Returns:
        ECE in [0, 1]
    """
    confidences = probs.max(axis=1)
    predictions = probs.argmax(axis=1)
    accuracies = (predictions == labels).astype(float)

    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for lo, hi in zip(bin_edges[:-1], bin_edges[1:]):
        mask = (confidences > lo) & (confidences <= hi)
        if mask.sum() == 0:
            continue
        bin_acc = accuracies[mask].mean()
        bin_conf = confidences[mask].mean()
        ece += mask.mean() * abs(bin_acc - bin_conf)
    return float(ece)


def maximum_calibration_error(
    probs: np.ndarray,
    labels: np.ndarray,
    n_bins: int = 15,
) -> float:
    """Maximum Calibration Error (MCE) — worst-case bin."""
    confidences = probs.max(axis=1)
    predictions = probs.argmax(axis=1)
    accuracies = (predictions == labels).astype(float)

    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    mce = 0.0
    for lo, hi in zip(bin_edges[:-1], bin_edges[1:]):
        mask = (confidences > lo) & (confidences <= hi)
        if mask.sum() == 0:
            continue
        bin_acc = accuracies[mask].mean()
        bin_conf = confidences[mask].mean()
        mce = max(mce, abs(bin_acc - bin_conf))
    return float(mce)


def brier_score(probs: np.ndarray, labels: np.ndarray) -> float:
    """
    Multiclass Brier score.

    Lower is better (0 = perfect, 2 = worst).
    """
    n_classes = probs.shape[1]
    one_hot = np.eye(n_classes)[labels.astype(int)]
    return float(np.mean(np.sum((probs - one_hot) ** 2, axis=1)))


def reliability_diagram_data(
    probs: np.ndarray,
    labels: np.ndarray,
    n_bins: int = 15,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Compute data for a reliability diagram.

    Returns:
        bin_midpoints: centre of each confidence bin
        bin_accuracies: mean accuracy per bin (NaN if empty)
        bin_counts: number of samples per bin
    """
    confidences = probs.max(axis=1)
    predictions = probs.argmax(axis=1)
    accuracies = (predictions == labels).astype(float)

    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    midpoints = (bin_edges[:-1] + bin_edges[1:]) / 2
    bin_accs = np.full(n_bins, np.nan)
    bin_counts = np.zeros(n_bins, dtype=int)

    for i, (lo, hi) in enumerate(zip(bin_edges[:-1], bin_edges[1:])):
        mask = (confidences > lo) & (confidences <= hi)
        bin_counts[i] = mask.sum()
        if mask.sum() > 0:
            bin_accs[i] = accuracies[mask].mean()

    return midpoints, bin_accs, bin_counts


def calibration_summary(
    probs: np.ndarray,
    labels: np.ndarray,
    n_bins: int = 15,
    prefix: str = "",
) -> Dict[str, float]:
    """
    Return a dict with ECE, MCE, and Brier score (optionally prefixed).
    """
    ece = expected_calibration_error(probs, labels, n_bins)
    mce = maximum_calibration_error(probs, labels, n_bins)
    brier = brier_score(probs, labels)
    p = f"{prefix}_" if prefix else ""
    return {f"{p}ece": ece, f"{p}mce": mce, f"{p}brier": brier}


# ---------------------------------------------------------------------------
# Optional: plot reliability diagram  (requires matplotlib)
# ---------------------------------------------------------------------------
def plot_reliability_diagram(
    probs: np.ndarray,
    labels: np.ndarray,
    n_bins: int = 15,
    title: str = "Reliability Diagram",
    ax=None,
):
    """
    Plot a reliability diagram using matplotlib.

    Args:
        ax: existing matplotlib Axes (creates a new figure if None)

    Returns:
        (fig, ax)
    """
    import matplotlib.pyplot as plt

    mids, accs, counts = reliability_diagram_data(probs, labels, n_bins)
    ece = expected_calibration_error(probs, labels, n_bins)

    if ax is None:
        fig, ax = plt.subplots(figsize=(5, 5))
    else:
        fig = ax.get_figure()

    # Perfect calibration line
    ax.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Perfect calibration")
    # Gap (miscalibration)
    valid = ~np.isnan(accs)
    ax.bar(
        mids[valid],
        accs[valid],
        width=1.0 / n_bins,
        alpha=0.4,
        label="Actual",
        color="steelblue",
        align="center",
    )
    ax.bar(
        mids[valid],
        mids[valid],
        width=1.0 / n_bins,
        alpha=0.2,
        label="Gap",
        color="red",
        align="center",
    )

    ax.set_xlabel("Confidence")
    ax.set_ylabel("Accuracy")
    ax.set_title(f"{title}\nECE = {ece:.4f}")
    ax.legend(loc="upper left")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    return fig, ax
