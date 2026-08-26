"""Paired significance tests for comparing two systems on the same examples.

The central claim of the paper is a *non*-difference: on the slice the encoder
forwards, a LoRA-tuned verifier is statistically indistinguishable from the
encoder it was supposed to correct. Supporting that needs paired tests — the
two systems see identical examples, so treating their scores as independent
samples would throw away most of the power — and it needs them to be exact,
because the discordant-pair counts on a single seed's rejected slice are small
enough that a normal approximation is not safe.

Every appendix that compares a verifier against the encoder uses these, so
they live here rather than in whichever script happened to need them first.
"""

from __future__ import annotations

from typing import Dict, Sequence, Tuple

import numpy as np
from scipy.stats import binomtest, norm  # type: ignore

__all__ = [
    "DEFAULT_ALPHA",
    "DEFAULT_N_BOOT",
    "exact_mcnemar",
    "paired_bootstrap_ci",
    "stouffer_combine",
    "rejected_slice_masks",
]

DEFAULT_N_BOOT = 10_000
DEFAULT_ALPHA = 0.05
# Fixed so the bootstrap intervals in the committed tables are reproducible.
BOOTSTRAP_SEED = 20260525


def exact_mcnemar(b: int, c: int) -> float:
    """Exact two-sided McNemar p-value via a binomial on the discordant pairs.

    Args:
        b: pairs where the encoder is correct and the verifier is wrong.
        c: pairs where the verifier is correct and the encoder is wrong.

    Concordant pairs carry no information about which system is better and
    drop out, which is the whole point of the test.
    """
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    res = binomtest(k, n=n, p=0.5, alternative="two-sided")
    return float(res.pvalue)


def paired_bootstrap_ci(
    enc_correct: np.ndarray,
    ver_correct: np.ndarray,
    n_boot: int = DEFAULT_N_BOOT,
    alpha: float = DEFAULT_ALPHA,
    rng: np.random.Generator | None = None,
) -> Tuple[float, float, float]:
    """Paired bootstrap CI for ``mean(ver) - mean(enc)``.

    Resamples examples, not systems: each draw takes the same index from both
    correctness vectors, so the interval reflects uncertainty about the
    example population rather than about two independent evaluations.

    Returns ``(delta_hat, lo, hi)``.
    """
    if rng is None:
        rng = np.random.default_rng(BOOTSTRAP_SEED)
    n = len(enc_correct)
    diffs = np.empty(n_boot, dtype=float)
    idx_pool = np.arange(n)
    for b in range(n_boot):
        idx = rng.choice(idx_pool, size=n, replace=True)
        diffs[b] = float(ver_correct[idx].mean() - enc_correct[idx].mean())
    delta_hat = float(ver_correct.mean() - enc_correct.mean())
    return delta_hat, float(np.quantile(diffs, alpha / 2)), float(np.quantile(diffs, 1 - alpha / 2))


def stouffer_combine(pvalues: Sequence[float]) -> float:
    """Combine independent two-sided p-values by Stouffer's z method.

    Each p is mapped to ``z = isf(p / 2)``, which is always positive, so the
    *direction* of the individual tests is discarded and every one is treated
    as pointing the same way. That is anti-conservative in general -- three
    p=0.5 results combine to 0.24, not to 0.5 -- and it is safe here only
    because it is used one verifier at a time, where the per-seed deltas do
    share a sign. It also means the method cannot manufacture the paper's
    conclusion: the central claim is a *failure* to reject (LoRA-Qwen,
    combined p=0.68), and an anti-conservative combiner that still fails to
    reject makes that non-difference more credible, not less.

    With only three per-seed tests this is a coarse aggregation either way, so
    the per-seed values are always reported next to it rather than replaced.
    """
    zs = np.array([norm.isf(p / 2) for p in pvalues], dtype=float)
    z_comb = float(zs.sum() / np.sqrt(len(zs)))
    return float(2 * norm.sf(abs(z_comb)))


def rejected_slice_masks(
    per_sample: Dict | str,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Split one seed's per-sample dump into the slice the router forwarded.

    Accepts the parsed ``test_per_sample.json`` payload (or a JSON string) and
    returns ``(encoder_correct_on_rejected, gold_on_rejected, rejected_mask)``.
    """
    if isinstance(per_sample, str):
        import json

        per_sample = json.loads(per_sample)
    preds = np.asarray(per_sample["preds"], dtype=int)
    labels = np.asarray(per_sample["labels"], dtype=int)
    rejected = ~np.asarray(per_sample["accepted_mask"], dtype=bool)
    enc_correct = (preds == labels)[rejected].astype(int)
    return enc_correct, labels[rejected], rejected
