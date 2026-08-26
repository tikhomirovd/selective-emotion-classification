"""Selective-prediction metrics and per-call cost accounting."""

from selective_routing.evaluation.cost_tracker import CallRecord, CostSummary, CostTracker
from selective_routing.evaluation.metrics import (
    EvalResult,
    comparison_table,
    compute_eval_result,
)

__all__ = [
    "CallRecord",
    "CostSummary",
    "CostTracker",
    "EvalResult",
    "comparison_table",
    "compute_eval_result",
]
