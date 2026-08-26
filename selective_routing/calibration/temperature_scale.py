"""
Post-hoc temperature scaling for probability calibration.

Reference: Guo et al. (2017) "On Calibration of Modern Neural Networks"
https://arxiv.org/abs/1706.04599

Temperature scaling finds a single scalar T > 0 that divides all logits
before the softmax, minimizing NLL on a held-out calibration set.
This is the simplest and most reliable post-hoc calibration method.

Usage:
    scaler = TemperatureScaler()
    scaler.fit(logits_val, labels_val)      # find T on validation set
    probs = scaler.calibrate(logits_test)   # apply to test logits
    T = scaler.temperature                  # inspect learned temperature
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
from scipy.optimize import minimize_scalar
from typing import Optional


class TemperatureScaler(nn.Module):
    """
    Finds a scalar temperature T by minimising cross-entropy on validation
    logits. Works with both numpy arrays and torch tensors.

    Attributes:
        temperature (float): learned temperature (>1 = softer, <1 = sharper)
    """

    def __init__(self, init_temp: float = 1.0):
        super().__init__()
        self.temperature: float = init_temp

    # ------------------------------------------------------------------
    def fit(
        self,
        logits: np.ndarray | torch.Tensor,
        labels: np.ndarray | torch.Tensor,
    ) -> "TemperatureScaler":
        """
        Optimise temperature on (logits, labels).

        Args:
            logits: shape (N, C) — raw pre-softmax scores
            labels: shape (N,)  — integer class indices

        Returns:
            self (for chaining)
        """
        logits_np = self._to_numpy(logits)
        labels_np = self._to_numpy(labels).astype(int)

        def nll(t: float) -> float:
            scaled = logits_np / max(t, 1e-8)
            # log-sum-exp trick for numerical stability
            log_sum = np.log(np.sum(np.exp(scaled - scaled.max(axis=1, keepdims=True)),
                                    axis=1)) + scaled.max(axis=1)
            correct_log_probs = scaled[np.arange(len(labels_np)), labels_np] - log_sum
            return -correct_log_probs.mean()

        result = minimize_scalar(nll, bounds=(0.01, 10.0), method="bounded")
        self.temperature = float(result.x)
        return self

    # ------------------------------------------------------------------
    def calibrate(
        self,
        logits: np.ndarray | torch.Tensor,
        return_numpy: bool = True,
    ) -> np.ndarray | torch.Tensor:
        """
        Apply temperature scaling and return calibrated probabilities.

        Args:
            logits: shape (N, C) raw logits
            return_numpy: if True, returns np.ndarray; else torch.Tensor

        Returns:
            Softmax probabilities with shape (N, C)
        """
        logits_np = self._to_numpy(logits)
        scaled = logits_np / self.temperature
        # Stable softmax
        shifted = scaled - scaled.max(axis=1, keepdims=True)
        exp_s = np.exp(shifted)
        probs = exp_s / exp_s.sum(axis=1, keepdims=True)
        if return_numpy:
            return probs
        return torch.from_numpy(probs)

    # ------------------------------------------------------------------
    def forward(self, logits: torch.Tensor) -> torch.Tensor:
        """nn.Module forward: returns calibrated log-probabilities."""
        return torch.log_softmax(logits / self.temperature, dim=-1)

    # ------------------------------------------------------------------
    @staticmethod
    def _to_numpy(x) -> np.ndarray:
        if isinstance(x, torch.Tensor):
            return x.detach().cpu().float().numpy()
        return np.asarray(x, dtype=np.float32)

    def __repr__(self) -> str:
        return f"TemperatureScaler(T={self.temperature:.4f})"
