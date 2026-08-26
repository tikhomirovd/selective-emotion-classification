"""
Cost Tracker — counts and records LLM/encoder calls during evaluation.

Wraps graph execution to record per-sample costs and aggregate statistics.
Useful for comparing systems on the efficiency axis of the thesis.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List

import numpy as np


@dataclass
class CallRecord:
    sample_idx: int
    path: List[str]  # e.g. ["A", "B"] or ["A", "B", "C"]
    total_cost: float
    used_verifier: bool


@dataclass
class CostSummary:
    n_samples: int
    avg_cost: float
    median_cost: float
    p95_cost: float
    verifier_call_rate: float
    total_cost: float
    fast_path_rate: float  # fraction handled by fast path only (A+B)
    cost_breakdown: Dict[str, float]  # cost attributed to each path type

    def report(self) -> str:
        lines = [
            f"Samples:            {self.n_samples}",
            f"Avg cost/sample:    {self.avg_cost:.3f}",
            f"Median cost:        {self.median_cost:.3f}",
            f"P95 cost:           {self.p95_cost:.3f}",
            f"Total cost:         {self.total_cost:.1f}",
            f"Fast path rate:     {self.fast_path_rate:.1%}",
            f"Verifier call rate: {self.verifier_call_rate:.1%}",
            "Cost breakdown:",
        ]
        for path, cost in self.cost_breakdown.items():
            lines.append(f"  {path}: {cost:.3f}")
        return "\n".join(lines)


class CostTracker:
    """
    Records the execution cost of each sample processed by a MASGraph.

    Example:
        tracker = CostTracker()
        for text, label in test_set:
            result = graph.run(text)
            tracker.record(sample_idx=i, result=result)
        summary = tracker.summarise()
        print(summary.report())
    """

    def __init__(self):
        self._records: List[CallRecord] = []

    def record(self, sample_idx: int, result) -> None:
        """Record a GraphResult."""
        self._records.append(
            CallRecord(
                sample_idx=sample_idx,
                path=list(result.path),
                total_cost=result.total_cost,
                used_verifier=result.used_verifier,
            )
        )

    def record_batch(self, results: List) -> None:
        for i, r in enumerate(results):
            self.record(i, r)

    def summarise(self) -> CostSummary:
        if not self._records:
            raise ValueError("No records to summarise.")
        n = len(self._records)
        costs = np.array([r.total_cost for r in self._records])
        ver_calls = sum(1 for r in self._records if r.used_verifier)

        # Path breakdown
        path_costs: Dict[str, List[float]] = {}
        for r in self._records:
            key = "→".join(r.path)
            path_costs.setdefault(key, []).append(r.total_cost)

        cost_breakdown = {k: float(np.mean(v)) for k, v in path_costs.items()}

        return CostSummary(
            n_samples=n,
            avg_cost=float(costs.mean()),
            median_cost=float(np.median(costs)),
            p95_cost=float(np.percentile(costs, 95)),
            verifier_call_rate=ver_calls / n,
            total_cost=float(costs.sum()),
            fast_path_rate=1.0 - ver_calls / n,
            cost_breakdown=cost_breakdown,
        )

    def reset(self) -> None:
        self._records.clear()

    def __len__(self) -> int:
        return len(self._records)
