"""
Agent C — Verifier.

Called only when Agent B (ConfidenceEstimator) rejects the fast prediction.
Provides a more expensive but more reliable second opinion.

Verifier variants:
  1. EnsembleVerifier   — majority vote among N independently initialised encoders
  2. LLMVerifier        — few-shot prompt to a Qwen1.5 / OpenAI-compatible LLM
  3. SecondEncoderVerifier — a single alternative encoder (e.g. different size)

Each verifier returns a ClassifierOutput-compatible result with a higher cost.
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Dict, List, Optional

import numpy as np

from selective_routing.agents.fast_classifier import ClassifierOutput, FastClassifier


# ---------------------------------------------------------------------------
# Shared output dataclass (mirrors ClassifierOutput but with source tag)
# ---------------------------------------------------------------------------
@dataclass
class VerifierOutput:
    logits: np.ndarray
    probs: np.ndarray
    pred_label_idx: int
    pred_label: str
    label_names: List[str]
    verifier_type: str
    cost: float                 # normalised (>1.0 since this is the expensive path)


# ---------------------------------------------------------------------------
# 1. Ensemble Verifier
# ---------------------------------------------------------------------------
class EnsembleVerifier:
    """
    Majority vote (averaged probabilities) over N encoder checkpoints.

    In practice, you train the same architecture with different seeds and
    pass each checkpoint as a separate FastClassifier.

    Args:
        classifiers: list of loaded FastClassifier instances
    """

    def __init__(self, classifiers: List[FastClassifier]):
        if len(classifiers) < 2:
            raise ValueError("EnsembleVerifier requires at least 2 classifiers.")
        self.classifiers = classifiers
        self.label_names = classifiers[0].label_names
        self.cost_per_member = 1.0  # one forward pass per member

    def predict(self, text: str) -> VerifierOutput:
        member_probs = np.stack(
            [clf.predict(text).probs for clf in self.classifiers], axis=0
        )  # (M, C)
        avg_probs = member_probs.mean(axis=0)
        idx = int(avg_probs.argmax())

        return VerifierOutput(
            logits=np.log(avg_probs + 1e-12),
            probs=avg_probs,
            pred_label_idx=idx,
            pred_label=self.label_names[idx],
            label_names=self.label_names,
            verifier_type="ensemble",
            cost=float(len(self.classifiers)),
        )

    def predict_batch(self, texts: List[str]) -> List[VerifierOutput]:
        return [self.predict(t) for t in texts]


# ---------------------------------------------------------------------------
# 2. LLM Verifier (Qwen1.5 / OpenAI-compatible)
# ---------------------------------------------------------------------------
SYSTEM_PROMPT = (
    "/no_think "
    "You are an expert emotion classifier. "
    "Given a text, classify its primary emotion into exactly one of the "
    "provided categories. Respond with ONLY the emotion label, nothing else."
)

FEW_SHOT_TEMPLATE = """Categories: {categories}

Examples:
{examples}

Text: {text}
Emotion:"""


class LLMVerifier:
    """
    Few-shot LLM-based verifier using an OpenAI-compatible API.
    Works with Qwen1.5 served locally (vLLM/Ollama) or a remote endpoint.

    Args:
        label_names: ordered list of class names
        model: model identifier (e.g. "Qwen/Qwen1.5-7B-Chat")
        api_base: base URL of the OpenAI-compatible endpoint
        api_key: API key (can be "EMPTY" for local servers)
        few_shot_examples: list of {"text": ..., "label": ...} dicts
        temperature: generation temperature (use 0 for deterministic output)
        max_tokens: max tokens to generate (keep small — we want a single label)
    """

    def __init__(
        self,
        label_names: List[str],
        model: str = "qwen3.5:4b",
        api_base: str = "http://localhost:11434/v1",
        api_key: str = "ollama",
        few_shot_examples: Optional[List[Dict]] = None,
        temperature: float = 0.0,
        max_tokens: int = 10,
    ):
        self.label_names = label_names
        self.model = model
        self.api_base = api_base
        self.api_key = api_key
        self.few_shot_examples = few_shot_examples or []
        self.temperature = temperature
        self.max_tokens = max_tokens
        self._client = None

    def _get_client(self):
        if self._client is None:
            try:
                from openai import OpenAI
            except ImportError:
                raise ImportError("pip install openai to use LLMVerifier")
            import os
            os.environ.setdefault("NO_PROXY", "localhost,127.0.0.1")
            self._client = OpenAI(api_key=self.api_key, base_url=self.api_base)
        return self._client

    def _build_prompt(self, text: str) -> str:
        examples_str = "\n".join(
            f'Text: {ex["text"]}\nEmotion: {ex["label"]}'
            for ex in self.few_shot_examples
        )
        return FEW_SHOT_TEMPLATE.format(
            categories=", ".join(self.label_names),
            examples=examples_str,
            text=text,
        )

    def _parse_response(self, response_text: str) -> str:
        """Match response to the nearest valid label."""
        import re
        # Strip thinking blocks <think>...</think> (Qwen3/3.5 thinking mode)
        text = re.sub(r"<think>.*?</think>", "", response_text, flags=re.DOTALL)
        cleaned = text.strip().lower()
        for lbl in self.label_names:
            if cleaned == lbl.lower():
                return lbl
        # Fuzzy fallback: pick label that appears in response
        for lbl in self.label_names:
            if lbl.lower() in cleaned:
                return lbl
        return self.label_names[0]  # default to first label

    def predict(self, text: str) -> VerifierOutput:
        client = self._get_client()
        prompt = self._build_prompt(text)

        response = client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
            ],
            temperature=self.temperature,
            max_tokens=self.max_tokens,
        )
        raw = response.choices[0].message.content or ""
        label = self._parse_response(raw)
        idx = self.label_names.index(label) if label in self.label_names else 0

        # Construct a one-hot-ish probability vector (LLM gives hard prediction)
        probs = np.zeros(len(self.label_names))
        probs[idx] = 1.0

        return VerifierOutput(
            logits=np.log(probs + 1e-12),
            probs=probs,
            pred_label_idx=idx,
            pred_label=label,
            label_names=self.label_names,
            verifier_type="llm",
            cost=10.0,  # LLM call is ~10× more expensive than encoder pass
        )

    def predict_batch(self, texts: List[str]) -> List[VerifierOutput]:
        return [self.predict(t) for t in texts]


# ---------------------------------------------------------------------------
# 3. Second Encoder Verifier (wraps a different FastClassifier)
# ---------------------------------------------------------------------------
class SecondEncoderVerifier:
    """
    A second fine-tuned encoder (e.g. larger model or different architecture).
    Simple wrapper around FastClassifier that tags outputs as "second_encoder".
    """

    def __init__(self, classifier: FastClassifier, cost_multiplier: float = 3.0):
        self.classifier = classifier
        self.label_names = classifier.label_names
        self.cost = cost_multiplier  # e.g. large model is 3× more expensive

    def predict(self, text: str) -> VerifierOutput:
        out = self.classifier.predict(text)
        return VerifierOutput(
            logits=out.logits,
            probs=out.probs,
            pred_label_idx=out.pred_label_idx,
            pred_label=out.pred_label,
            label_names=out.label_names,
            verifier_type="second_encoder",
            cost=self.cost,
        )

    def predict_batch(self, texts: List[str]) -> List[VerifierOutput]:
        return [self.predict(t) for t in texts]
