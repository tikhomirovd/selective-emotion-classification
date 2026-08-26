"""
MAS Graph — directed graph representation and executor for the agent pipeline.

The graph is a simple linear DAG:
  FastClassifier (A) → ConfidenceEstimator (B) → [gate] → Verifier (C)

The executor runs nodes in topological order, passes the shared state
between nodes, and tracks total cost per execution.

Graph configurations are serialisable as plain dicts (JSON-compatible)
so the search algorithm can store and mutate them easily.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Union

import numpy as np

from selective_routing.agents.confidence_estimator import ConfidenceEstimator, ConfidenceOutput
from selective_routing.agents.fast_classifier import ClassifierOutput, FastClassifier
from selective_routing.agents.verifier import EnsembleVerifier, LLMVerifier, SecondEncoderVerifier

VerifierType = Union[EnsembleVerifier, LLMVerifier, SecondEncoderVerifier]


# ---------------------------------------------------------------------------
# Execution state
# ---------------------------------------------------------------------------
@dataclass
class GraphState:
    """Mutable state passed between agent nodes during a single execution."""
    text: str
    fast_output: Optional[ClassifierOutput] = None
    confidence_output: Optional[ConfidenceOutput] = None
    verifier_output: Any = None       # VerifierOutput or None
    total_cost: float = 0.0
    path_taken: List[str] = field(default_factory=list)  # e.g. ["A", "B", "C"]


@dataclass
class GraphResult:
    """Final result returned after the full graph execution."""
    pred_label_idx: int
    pred_label: str
    confidence: float
    total_cost: float
    path: List[str]
    used_verifier: bool


# ---------------------------------------------------------------------------
# MAS Graph executor
# ---------------------------------------------------------------------------
class MASGraph:
    """
    Executes the A → B → [gate] → C pipeline.

    Args:
        classifier: Agent A (FastClassifier)
        estimator: Agent B (ConfidenceEstimator)
        verifier: Agent C (any verifier); if None, gating is disabled
        label_names: list of class names (used for fallback labels)

    Usage:
        graph = MASGraph(classifier=clf, estimator=est, verifier=ver)
        result = graph.run("I feel so anxious today")
        print(result.pred_label, result.confidence, result.total_cost)
    """

    def __init__(
        self,
        classifier: FastClassifier,
        estimator: ConfidenceEstimator,
        verifier: Optional[VerifierType] = None,
        label_names: Optional[List[str]] = None,
    ):
        self.classifier = classifier
        self.estimator = estimator
        self.verifier = verifier
        self.label_names = label_names or classifier.label_names

    # ------------------------------------------------------------------
    def run(self, text: str) -> GraphResult:
        """Execute the graph for a single text input."""
        state = GraphState(text=text)

        # Node A: fast classification
        fast_out = self.classifier.predict(text)
        state.fast_output = fast_out
        state.total_cost += fast_out.cost
        state.path_taken.append("A")

        # Node B: confidence estimation
        conf_out = self.estimator.estimate(probs=fast_out.probs)
        state.confidence_output = conf_out
        state.total_cost += conf_out.cost
        state.path_taken.append("B")

        # Gate: if uncertain and verifier is available → call C
        used_verifier = False
        final_label_idx = conf_out.label_idx
        final_label = conf_out.label
        final_confidence = conf_out.confidence

        if not conf_out.accept and self.verifier is not None:
            ver_out = self.verifier.predict(text)
            state.verifier_output = ver_out
            state.total_cost += ver_out.cost
            state.path_taken.append("C")
            final_label_idx = ver_out.pred_label_idx
            final_label = ver_out.pred_label
            # Confidence from verifier probs (max prob as proxy)
            final_confidence = float(ver_out.probs.max())
            used_verifier = True

        return GraphResult(
            pred_label_idx=final_label_idx,
            pred_label=final_label,
            confidence=final_confidence,
            total_cost=state.total_cost,
            path=list(state.path_taken),
            used_verifier=used_verifier,
        )

    # ------------------------------------------------------------------
    def run_batch(self, texts: List[str]) -> List[GraphResult]:
        """Run the graph over a list of texts."""
        return [self.run(t) for t in texts]

    # ------------------------------------------------------------------
    def to_config(self) -> Dict[str, Any]:
        """
        Serialise graph configuration as a JSON-compatible dict.
        Used by the search algorithm.
        """
        verifier_type = None
        if self.verifier is not None:
            verifier_type = type(self.verifier).__name__

        return {
            "classifier_model": self.classifier.model_name_or_path,
            "classifier_max_length": self.classifier.max_length,
            "confidence_threshold": self.estimator.threshold,
            "confidence_method": self.estimator.method.value,
            "verifier_type": verifier_type,
            "num_labels": len(self.label_names),
        }

    @classmethod
    def from_config(
        cls,
        config: Dict[str, Any],
        label_names: List[str],
        verifier: Optional[VerifierType] = None,
        device: Optional[str] = None,
    ) -> "MASGraph":
        """Reconstruct a MASGraph from a config dict."""
        from selective_routing.agents.confidence_estimator import UncertaintyMethod

        clf = FastClassifier(
            model_name_or_path=config["classifier_model"],
            label_names=label_names,
            max_length=config.get("classifier_max_length", 128),
            device=device,
        ).load()

        est = ConfidenceEstimator(
            threshold=config.get("confidence_threshold", 0.7),
            method=UncertaintyMethod(config.get("confidence_method", "max_prob")),
            label_names=label_names,
        )

        return cls(classifier=clf, estimator=est, verifier=verifier,
                   label_names=label_names)

    def __repr__(self) -> str:
        return (f"MASGraph(A={self.classifier.model_name_or_path!r}, "
                f"θ={self.estimator.threshold}, "
                f"C={'None' if self.verifier is None else type(self.verifier).__name__})")
