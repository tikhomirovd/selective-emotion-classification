"""
Multi-objective fitness function for AutoMAS-lite.

Objectives (all to be maximised after sign flips):
  1. macro-F1 on accepted samples (quality)
  2. Coverage @ 5% risk  (reliability)
  3. -avg_cost_per_sample (efficiency)

The Pareto front over these three objectives is used for selection in the
evolutionary search. A weighted scalarisation is also provided for simpler
single-objective ablations.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np
from sklearn.metrics import f1_score

from selective_routing.graph.router import Router
from selective_routing.search.config_space import GraphConfig


@dataclass
class FitnessResult:
    """Fitness values for a single graph configuration."""
    macro_f1_all: float          # macro-F1 on all samples
    macro_f1_accepted: float     # macro-F1 on accepted samples only
    coverage_at_5pct_risk: float # fraction accepted when error ≤ 5%
    coverage_at_10pct_risk: float
    avg_cost: float              # average cost per sample
    verifier_call_rate: float    # fraction of samples routed to verifier
    # Scalar for easy comparison (higher = better overall)
    scalar: float = 0.0

    def objectives(self) -> Tuple[float, float, float]:
        """Return (quality, reliability, -cost) for Pareto dominance check."""
        return self.macro_f1_accepted, self.coverage_at_5pct_risk, -self.avg_cost

    def dominates(self, other: "FitnessResult") -> bool:
        """True if self Pareto-dominates other (better on all objectives)."""
        s = self.objectives()
        o = other.objectives()
        return all(si >= oi for si, oi in zip(s, o)) and any(si > oi for si, oi in zip(s, o))


def evaluate_graph(
    graph_results,          # list of GraphResult from MASGraph.run_batch
    true_labels: np.ndarray,
    config: GraphConfig,
    router: Optional[Router] = None,
) -> FitnessResult:
    """
    Compute fitness from a batch of GraphResult objects.

    Args:
        graph_results: list of GraphResult (from MASGraph.run_batch)
        true_labels: (N,) integer ground-truth labels
        config: the GraphConfig whose cost model to use
        router: optional Router for coverage-risk analysis

    Returns:
        FitnessResult
    """
    N = len(graph_results)
    preds = np.array([r.pred_label_idx for r in graph_results])
    confs = np.array([r.confidence for r in graph_results])
    costs = np.array([r.total_cost for r in graph_results])
    used_ver = np.array([r.used_verifier for r in graph_results])

    errors = (preds != true_labels).astype(float)

    # --- Quality on all samples ---
    macro_f1_all = float(f1_score(true_labels, preds, average="macro", zero_division=0))

    # --- Quality on accepted samples ---
    # Reconstruct from confidence: accepted = conf > threshold (strict, consistent with Router/ConfidenceEstimator)
    fast_accepted = confs > config.confidence_threshold
    if fast_accepted.sum() > 0:
        macro_f1_accepted = float(
            f1_score(true_labels[fast_accepted], preds[fast_accepted],
                     average="macro", zero_division=0)
        )
    else:
        macro_f1_accepted = 0.0

    # --- Coverage-risk ---
    if router is None:
        router = Router(threshold=config.confidence_threshold)

    _, coverages_5, _ = _coverage_at_risk(confs, errors, target_risk=0.05)
    _, coverages_10, _ = _coverage_at_risk(confs, errors, target_risk=0.10)

    # --- Cost ---
    avg_cost = float(costs.mean())
    verifier_call_rate = float(used_ver.mean())

    # --- Weighted scalar (used for logging / ablations) ---
    scalar = (
        0.5 * macro_f1_accepted
        + 0.3 * coverages_5
        - 0.2 * (avg_cost / 10.0)   # normalise cost to [0, 1]
    )

    return FitnessResult(
        macro_f1_all=macro_f1_all,
        macro_f1_accepted=macro_f1_accepted,
        coverage_at_5pct_risk=coverages_5,
        coverage_at_10pct_risk=coverages_10,
        avg_cost=avg_cost,
        verifier_call_rate=verifier_call_rate,
        scalar=float(scalar),
    )


def _coverage_at_risk(
    confidences: np.ndarray,
    errors: np.ndarray,
    target_risk: float,
    n_points: int = 500,
) -> Tuple[float, float, float]:
    """Helper: return (threshold, coverage, risk) at target_risk."""
    thresholds = np.linspace(0.0, 1.0, n_points)
    best_cov, best_tau, best_risk = 0.0, 1.0, 0.0
    for τ in thresholds:
        accepted = confidences > τ
        if accepted.sum() == 0:
            continue
        risk = float(errors[accepted].mean())
        cov = float(accepted.mean())
        if risk <= target_risk and cov > best_cov:
            best_cov, best_tau, best_risk = cov, float(τ), risk
    return best_tau, best_cov, best_risk


# ---------------------------------------------------------------------------
# Pareto non-domination sorting  (for NSGA-II style selection)
# ---------------------------------------------------------------------------

def non_dominated_sort(fitness_list: List[FitnessResult]) -> List[List[int]]:
    """
    Fast non-dominated sort. Returns fronts as lists of indices.

    front[0] = Pareto front (best); front[1] = second front, etc.
    """
    n = len(fitness_list)
    domination_count = [0] * n
    dominated_by: List[List[int]] = [[] for _ in range(n)]
    fronts: List[List[int]] = [[]]

    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            if fitness_list[i].dominates(fitness_list[j]):
                dominated_by[i].append(j)
            elif fitness_list[j].dominates(fitness_list[i]):
                domination_count[i] += 1
        if domination_count[i] == 0:
            fronts[0].append(i)

    current_front = 0
    while fronts[current_front]:
        next_front: List[int] = []
        for i in fronts[current_front]:
            for j in dominated_by[i]:
                domination_count[j] -= 1
                if domination_count[j] == 0:
                    next_front.append(j)
        current_front += 1
        fronts.append(next_front)

    return [f for f in fronts if f]
