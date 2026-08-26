"""
Search Space definition for AutoMAS-lite.

A graph configuration is a plain dict (JSON-serialisable) that fully
specifies a MASGraph instance. The search algorithm samples, mutates, and
evaluates configurations within this space.

Constraints:
  - Max nodes: 4 (A + B + optional C + optional D)
  - Linear pipeline only: A → B → [gate] → C
  - Confidence threshold θ ∈ [0.3, 0.99]
  - Classifier: one of the registered encoder variants
  - Verifier: None | ensemble | second_encoder | llm
"""

from __future__ import annotations

import copy
import random
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


# ---------------------------------------------------------------------------
# Registered model variants (expand as you add fine-tuned checkpoints)
# ---------------------------------------------------------------------------
CLASSIFIER_MODELS = [
    "roberta-base",
    "roberta-large",
    "xlm-roberta-base",
    "cardiffnlp/twitter-roberta-base-emotion",
    "microsoft/deberta-v3-base",
]

CONFIDENCE_METHODS = ["max_prob", "entropy", "margin"]

# Cached LLM verifier slots load per-sample predictions from
# `selective_routing.agents.cached_verifier`. They contribute *real* predictions
# (and therefore real F1 changes on rejected samples), not just cost.
CACHED_LLM_VERIFIER_TYPES = [
    "llm",                     # legacy alias for llm_zs (kept for back-compat)
    "llm_zs",                  # zero-shot Qwen3.5-4B (best verbalizer)
    "llm_lora",                # LoRA-finetuned Qwen3.5-4B
    "llm_vote_k3",             # homogeneous voting committee, k=3
    "llm_self_consistency_k5", # self-consistency, k=5
    "llm_mas_esc",             # MultiAgentESC 3-stage pipeline
    "llm_heterogeneous_k3",    # heterogeneous-prompt voting, k=3
]

VERIFIER_TYPES = [
    None, "second_encoder", "ensemble",
    *CACHED_LLM_VERIFIER_TYPES,
]

# Cost weights (used in fitness function). LLM-slot costs are expressed in
# encoder-forward-pass units. The base LLM cost is set by COST_MODEL_LLM_BASE
# (overrideable for the cost-ratio sensitivity sweep, addressing the
# reviewer's Minor on cost-model fragility).
COST_MODEL_LLM_BASE = 10.0  # default; live-set via set_llm_cost_ratio()

COST_MODEL = {
    "roberta-base": 1.0,
    "roberta-large": 3.0,
    "xlm-roberta-base": 1.5,
    "cardiffnlp/twitter-roberta-base-emotion": 1.0,
    "microsoft/deberta-v3-base": 1.2,
    "verifier_second_encoder": 3.0,
    "verifier_ensemble": 5.0,
    # One LLM call per verifier invocation
    "verifier_llm": COST_MODEL_LLM_BASE,
    "verifier_llm_zs": COST_MODEL_LLM_BASE,
    "verifier_llm_lora": COST_MODEL_LLM_BASE,
    # Multi-call verifiers: k LLM calls per invocation
    "verifier_llm_vote_k3": 3 * COST_MODEL_LLM_BASE,
    "verifier_llm_self_consistency_k5": 5 * COST_MODEL_LLM_BASE,
    "verifier_llm_mas_esc": 3 * COST_MODEL_LLM_BASE,
    "verifier_llm_heterogeneous_k3": 3 * COST_MODEL_LLM_BASE,
    "estimator": 0.1,
}


def set_llm_cost_ratio(ratio: float) -> None:
    """Reset all LLM-slot costs so that one LLM call equals `ratio` encoder calls.

    Used by the A3 cost-ratio sensitivity sweep. Multi-call verifier costs
    are recomputed as k * ratio.
    """
    global COST_MODEL_LLM_BASE
    COST_MODEL_LLM_BASE = float(ratio)
    COST_MODEL["verifier_llm"] = ratio
    COST_MODEL["verifier_llm_zs"] = ratio
    COST_MODEL["verifier_llm_lora"] = ratio
    COST_MODEL["verifier_llm_vote_k3"] = 3 * ratio
    COST_MODEL["verifier_llm_self_consistency_k5"] = 5 * ratio
    COST_MODEL["verifier_llm_mas_esc"] = 3 * ratio
    COST_MODEL["verifier_llm_heterogeneous_k3"] = 3 * ratio


# ---------------------------------------------------------------------------
# Config dataclass
# ---------------------------------------------------------------------------
@dataclass
class GraphConfig:
    """A single point in the search space."""
    classifier_model: str = "roberta-base"
    classifier_max_length: int = 128
    confidence_method: str = "max_prob"
    confidence_threshold: float = 0.7
    verifier_type: Optional[str] = None   # None = no verifier (all accepted)
    use_temperature_scaling: bool = True

    def to_dict(self) -> Dict[str, Any]:
        return {
            "classifier_model": self.classifier_model,
            "classifier_max_length": self.classifier_max_length,
            "confidence_method": self.confidence_method,
            "confidence_threshold": self.confidence_threshold,
            "verifier_type": self.verifier_type,
            "use_temperature_scaling": self.use_temperature_scaling,
        }

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "GraphConfig":
        return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})

    def expected_cost(self, verifier_call_rate: float = 0.3) -> float:
        """
        Estimate average cost per sample.

        verifier_call_rate: fraction of samples expected to reach verifier.
        This is a rough prior; the actual rate depends on the threshold.
        """
        base = COST_MODEL.get(self.classifier_model, 1.0)
        est_cost = COST_MODEL["estimator"]
        ver_cost = 0.0
        if self.verifier_type is not None:
            key = f"verifier_{self.verifier_type}"
            ver_cost = COST_MODEL.get(key, 3.0) * verifier_call_rate
        return base + est_cost + ver_cost

    def num_nodes(self) -> int:
        """Number of active agent nodes in this config."""
        # A (classifier) + B (estimator) always present; C optional; D not counted separately
        return 2 + (1 if self.verifier_type is not None else 0)


# ---------------------------------------------------------------------------
# Search space sampler and mutation operators
# ---------------------------------------------------------------------------
class ConfigSpace:
    """
    Defines the valid search space and provides sampling / mutation utilities.

    Args:
        max_nodes: hard constraint on number of agent nodes (default 4)
        allow_llm_verifier: whether to include LLM verifier in search
            (disable if no LLM endpoint is available)
    """

    def __init__(
        self,
        max_nodes: int = 4,
        allow_llm_verifier: bool = False,
        classifier_models: Optional[List[str]] = None,
        allowed_llm_verifiers: Optional[List[str]] = None,
    ):
        """
        Args:
            max_nodes: hard cap on agent nodes (default 4).
            allow_llm_verifier: legacy flag. If True and `allowed_llm_verifiers`
                is None, enables the single "llm" verifier slot (backwards-
                compatible with previous experiments).
            allowed_llm_verifiers: explicit list of cached LLM verifier types
                to include in the search (e.g. ["llm_zs", "llm_lora",
                "llm_vote_k3", "llm_mas_esc"]). Supersedes allow_llm_verifier.
                Names must come from CACHED_LLM_VERIFIER_TYPES.
        """
        self.max_nodes = max_nodes
        self.classifier_models = classifier_models or CLASSIFIER_MODELS

        if allowed_llm_verifiers is None:
            allowed_llm_set = {"llm"} if allow_llm_verifier else set()
        else:
            for v in allowed_llm_verifiers:
                if v not in CACHED_LLM_VERIFIER_TYPES:
                    raise ValueError(
                        f"Unknown cached LLM verifier '{v}'. "
                        f"Choose from {CACHED_LLM_VERIFIER_TYPES}."
                    )
            allowed_llm_set = set(allowed_llm_verifiers)

        self.verifier_types = [
            v for v in VERIFIER_TYPES
            if v not in CACHED_LLM_VERIFIER_TYPES or v in allowed_llm_set
        ]

    # ------------------------------------------------------------------
    def sample(self) -> GraphConfig:
        """Sample a random valid configuration."""
        cfg = GraphConfig(
            classifier_model=random.choice(self.classifier_models),
            classifier_max_length=random.choice([64, 128, 256]),
            confidence_method=random.choice(CONFIDENCE_METHODS),
            confidence_threshold=round(random.uniform(0.3, 0.95), 2),
            verifier_type=random.choice(self.verifier_types),
            use_temperature_scaling=random.choice([True, False]),
        )
        # Enforce max_nodes constraint
        if cfg.num_nodes() > self.max_nodes:
            cfg.verifier_type = None
        return cfg

    # ------------------------------------------------------------------
    def mutate(self, config: GraphConfig, n_mutations: int = 1) -> GraphConfig:
        """
        Return a mutated copy of the given config.
        Each mutation changes one hyperparameter.
        """
        cfg = copy.deepcopy(config)
        mutation_fns = [
            self._mutate_classifier,
            self._mutate_threshold,
            self._mutate_method,
            self._mutate_verifier,
            self._mutate_temperature_scaling,
            self._mutate_max_length,
        ]
        for _ in range(n_mutations):
            fn = random.choice(mutation_fns)
            cfg = fn(cfg)
        # Re-enforce constraint
        if cfg.num_nodes() > self.max_nodes:
            cfg.verifier_type = None
        return cfg

    def _mutate_classifier(self, cfg: GraphConfig) -> GraphConfig:
        cfg.classifier_model = random.choice(self.classifier_models)
        return cfg

    def _mutate_threshold(self, cfg: GraphConfig) -> GraphConfig:
        delta = random.gauss(0, 0.1)
        cfg.confidence_threshold = float(
            np.clip(cfg.confidence_threshold + delta, 0.3, 0.99)
        )
        return cfg

    def _mutate_method(self, cfg: GraphConfig) -> GraphConfig:
        cfg.confidence_method = random.choice(CONFIDENCE_METHODS)
        return cfg

    def _mutate_verifier(self, cfg: GraphConfig) -> GraphConfig:
        cfg.verifier_type = random.choice(self.verifier_types)
        return cfg

    def _mutate_temperature_scaling(self, cfg: GraphConfig) -> GraphConfig:
        cfg.use_temperature_scaling = not cfg.use_temperature_scaling
        return cfg

    def _mutate_max_length(self, cfg: GraphConfig) -> GraphConfig:
        cfg.classifier_max_length = random.choice([64, 128, 256])
        return cfg

    # ------------------------------------------------------------------
    def crossover(self, cfg1: GraphConfig, cfg2: GraphConfig) -> GraphConfig:
        """
        Single-point crossover: randomly pick each field from one of the parents.
        """
        child = GraphConfig()
        fields = list(GraphConfig.__dataclass_fields__.keys())
        for f in fields:
            source = cfg1 if random.random() < 0.5 else cfg2
            setattr(child, f, copy.deepcopy(getattr(source, f)))
        if child.num_nodes() > self.max_nodes:
            child.verifier_type = None
        return child

    # ------------------------------------------------------------------
    def is_valid(self, config: GraphConfig) -> bool:
        return (
            config.classifier_model in self.classifier_models
            and config.confidence_method in CONFIDENCE_METHODS
            and 0.0 < config.confidence_threshold < 1.0
            and (config.verifier_type in self.verifier_types)
            and config.num_nodes() <= self.max_nodes
        )


# numpy needed for clip in _mutate_threshold
import numpy as np  # noqa: E402 (placed after class to keep top clean)
