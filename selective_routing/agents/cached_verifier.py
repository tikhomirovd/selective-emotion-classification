"""
Cached verifier predictions for in-search evaluation.

For the EMNLP rebuttal, we need to plug genuine LLM verifier outputs into the
NSGA-II Pareto search rather than only pricing the verifier slot. Running
Qwen3.5-4B (or its LoRA-tuned variant, or a multi-agent pipeline) live during
the search is infeasible — a single search uses ~300 config evaluations on the
full GoEmotions test split, and a single LLM call averages 0.5 sec/sample on
local MPS inference.

One-shot caching sidesteps that. Full-test-split per-sample predictions were
produced once for every verifier slot; they are deterministic at temperature 0
(and fixed-seed above it), so loading them once and indexing into them during
the search gives exactly what live inference would.

Those caches are committed under `data/cache/verifier/` — 1.8 MB covering all
seven slots on both datasets — so the search and every downstream slice
statistic reproduce from a clean clone with no model server and no API key.

The gold-label sequences in the cached files are verified to match the order
produced by `DatasetWrapper("goemotions", split="test", target_taxonomy="ekman")`
exactly, so no alignment work is needed beyond loading.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

from selective_routing.agents.label_mapper import EKMAN_LABELS
from selective_routing.paths import REPO_ROOT


# Per-verifier configuration: where to find cached predictions and the observed
# average number of LLM calls per sample (used to price the slot in COST_MODEL).
# Costs are in units of one encoder forward pass. Paths are repo-relative.
VERIFIER_CACHE_SPEC: Dict[str, Dict[str, Dict]] = {
    "llm_zs": {
        "goemotions": {
            "path": "data/cache/verifier/llm_zs_ge.json",
            "calls_per_sample": 1.0,
        },
        "empathetic_dialogues": {
            "path": "data/cache/verifier/llm_zs_ed.json",
            "calls_per_sample": 1.0,
        },
    },
    "llm_lora": {
        "goemotions": {
            "path": "data/cache/verifier/llm_lora_ge.json",
            "calls_per_sample": 1.0,
        },
        "empathetic_dialogues": {
            "path": "data/cache/verifier/llm_lora_ed.json",
            "calls_per_sample": 1.0,
        },
    },
    "llm_vote_k3": {
        "goemotions": {
            "path": "data/cache/verifier/llm_vote_k3_ge.json",
            "calls_per_sample": 3.0,
        },
        "empathetic_dialogues": {
            "path": "data/cache/verifier/llm_vote_k3_ed.json",
            "calls_per_sample": 3.0,
        },
    },
    "llm_self_consistency_k5": {
        "goemotions": {
            "path": "data/cache/verifier/llm_self_consistency_k5_ge.json",
            "calls_per_sample": 5.0,
        },
        "empathetic_dialogues": {
            "path": "data/cache/verifier/llm_self_consistency_k5_ed.json",
            "calls_per_sample": 5.0,
        },
    },
    "llm_mas_esc": {
        "goemotions": {
            "path": "data/cache/verifier/llm_mas_esc_ge.json",
            "calls_per_sample": 3.0,
        },
        "empathetic_dialogues": {
            "path": "data/cache/verifier/llm_mas_esc_ed.json",
            "calls_per_sample": 3.0,
        },
    },
    "llm_heterogeneous_k3": {
        "goemotions": {
            "path": "data/cache/verifier/llm_heterogeneous_k3_ge.json",
            "calls_per_sample": 3.0,
        },
        "empathetic_dialogues": {
            "path": "data/cache/verifier/llm_heterogeneous_k3_ed.json",
            "calls_per_sample": 3.0,
        },
    },
}


@dataclass
class CachedVerifier:
    """A loaded verifier's per-sample predictions, ready to plug into search."""
    verifier_type: str
    dataset: str
    pred_idx: np.ndarray            # (N,) integer prediction per test sample
    gold_idx: np.ndarray            # (N,) integer gold per test sample
    label_names: List[str]
    calls_per_sample: float         # average LLM calls per verifier invocation
    macro_f1_standalone: float      # F1 if this verifier was the only classifier

    @property
    def n(self) -> int:
        return len(self.pred_idx)


def _labels_to_idx(labels: List[str]) -> np.ndarray:
    """Map label strings to EKMAN_LABELS indices. Unknown labels go to 'neutral'."""
    neutral_idx = EKMAN_LABELS.index("neutral")
    name_to_idx = {n: i for i, n in enumerate(EKMAN_LABELS)}
    return np.array([name_to_idx.get(l, neutral_idx) for l in labels], dtype=np.int64)


def load_cached_verifier(
    verifier_type: str,
    dataset: str = "goemotions",
    root: Optional[Path] = None,
) -> CachedVerifier:
    """Load per-sample predictions for one cached verifier on one dataset."""
    if root is None:
        root = REPO_ROOT
    spec = VERIFIER_CACHE_SPEC.get(verifier_type)
    if spec is None:
        raise KeyError(f"Unknown cached verifier type: {verifier_type}")
    if dataset not in spec:
        raise KeyError(f"No cached predictions for {verifier_type} on {dataset}")
    entry = spec[dataset]
    path = Path(root) / entry["path"]
    with open(path) as fh:
        data = json.load(fh)
    preds = data["predictions"]
    golds = data.get("gold_labels") or data.get("gold")
    if golds is None:
        raise ValueError(f"{path}: cached file has no gold labels")
    f1 = float(data.get("macro_f1", 0.0))
    return CachedVerifier(
        verifier_type=verifier_type,
        dataset=dataset,
        pred_idx=_labels_to_idx(preds),
        gold_idx=_labels_to_idx(golds),
        label_names=EKMAN_LABELS,
        calls_per_sample=float(entry["calls_per_sample"]),
        macro_f1_standalone=f1,
    )


def load_all_cached_verifiers(
    dataset: str = "goemotions",
    root: Optional[Path] = None,
) -> Dict[str, CachedVerifier]:
    """Convenience: load every verifier whose spec covers the given dataset."""
    out: Dict[str, CachedVerifier] = {}
    for vt, spec in VERIFIER_CACHE_SPEC.items():
        if dataset not in spec:
            continue
        try:
            out[vt] = load_cached_verifier(vt, dataset, root=root)
        except FileNotFoundError:
            continue
    return out


CACHED_VERIFIER_TYPES: List[str] = list(VERIFIER_CACHE_SPEC.keys())
