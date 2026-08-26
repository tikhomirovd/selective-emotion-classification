"""Confidence calibration and split-conformal selective prediction."""

from selective_routing.calibration.conformal import (
    ClassConditionalConformal,
    ConformalEvalResult,
    SplitConformal,
    evaluate_conformal,
)
from selective_routing.calibration.metrics import (
    brier_score,
    calibration_summary,
    expected_calibration_error,
    maximum_calibration_error,
    reliability_diagram_data,
)
from selective_routing.calibration.temperature_scale import TemperatureScaler

__all__ = [
    "ClassConditionalConformal",
    "ConformalEvalResult",
    "SplitConformal",
    "TemperatureScaler",
    "brier_score",
    "calibration_summary",
    "evaluate_conformal",
    "expected_calibration_error",
    "maximum_calibration_error",
    "reliability_diagram_data",
]
