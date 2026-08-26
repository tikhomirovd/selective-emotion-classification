"""Reading back what one seed's routing run produced.

A run leaves two kinds of trace. ``test_per_sample.json`` records, per test
example, the encoder prediction, the gold label, the confidence score and
whether the gate accepted it — enough to reconstruct any slice statistic
without re-running a model. The heavier encoder cache adds the full logit and
CLS-embedding arrays, which the representation-space gates need and which are
distributed separately because they are 94 MB.

Both used to be loaded by whichever script needed them first, with the others
importing across ``sys.path``; they live here so every analysis reads a run the
same way.
"""

from __future__ import annotations

import json
from typing import Dict, Tuple

import numpy as np

from selective_routing.paths import encoder_cache, run_artifact
from selective_routing.stats import rejected_slice_masks

__all__ = ["softmax", "per_sample", "per_seed_rejected", "SeedData"]

_MISSING_ENCODER_CACHE = (
    "encoder cache for seed {seed} not found at {path}.\n"
    "The logit and embedding dumps are 94 MB and ship as a release asset "
    "rather than in the repository. Fetch them with:\n"
    "    uv run python scripts/fetch_encoder_cache.py"
)


def softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - logits.max(axis=1, keepdims=True)
    e = np.exp(shifted)
    return e / e.sum(axis=1, keepdims=True)


def per_sample(seed: int, run: str = "multiseed/seed{seed}_llm_all") -> Dict:
    """Load one run's per-example dump, local run preferred over the snapshot."""
    return json.loads(run_artifact(f"{run.format(seed=seed)}/test_per_sample.json").read_text())


def per_seed_rejected(seed: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``(encoder_correct_on_rejected, gold_on_rejected, rejected_mask)`` for one seed."""
    return rejected_slice_masks(per_sample(seed))


class SeedData:
    """Everything one encoder seed contributes to the gate comparisons.

    Logits and embeddings come from the encoder cache; the accepted mask comes
    from the run that produced the paper's operating point; the DeBERTa
    predictions come from the second-encoder run and stand in for the
    cross-architecture disagreement gate.

    The two assertions are the alignment contract between those three sources:
    they are separate files written by separate scripts, and every downstream
    statistic silently assumes they are indexed the same way.
    """

    def __init__(self, seed: int):
        d = encoder_cache(f"seed{seed}")
        if not d.is_dir():
            raise SystemExit(_MISSING_ENCODER_CACHE.format(seed=seed, path=d))
        meta = json.loads((d / "meta.json").read_text())
        self.seed = seed
        self.T = meta["temperature"]
        self.test_logits = np.load(d / "test_logits.npy")
        self.test_labels = np.load(d / "test_labels.npy")
        self.val_logits = np.load(d / "val_logits.npy")
        self.val_labels = np.load(d / "val_labels.npy")
        self.test_embeds = np.load(d / "test_embeds.npy").astype(np.float32)
        self.train_embeds = np.load(d / "train10k_embeds.npy").astype(np.float32)
        self.train_labels = np.load(d / "train10k_labels.npy")

        self.probs_test = softmax(self.test_logits / self.T)
        self.probs_val = softmax(self.val_logits / self.T)
        self.enc_pred = self.probs_test.argmax(axis=1)
        self.enc_correct = (self.enc_pred == self.test_labels).astype(np.int8)
        s = np.sort(self.probs_test, axis=1)
        self.margin = s[:, -1] - s[:, -2]

        dump = per_sample(seed)
        self.paper_rejected = ~np.asarray(dump["accepted_mask"], dtype=bool)
        assert (np.asarray(dump["preds"]) == self.enc_pred).all(), (
            f"seed {seed}: encoder cache and per-sample dump disagree on predictions"
        )

        deb = per_sample(seed, run="multiseed_deberta/seed{seed}")
        self.deberta_pred = np.asarray(deb["preds"], dtype=int)
        assert len(self.deberta_pred) == len(self.enc_pred), (
            f"seed {seed}: DeBERTa dump has {len(self.deberta_pred)} rows, "
            f"encoder cache has {len(self.enc_pred)}"
        )

    @property
    def n(self) -> int:
        return len(self.test_labels)
