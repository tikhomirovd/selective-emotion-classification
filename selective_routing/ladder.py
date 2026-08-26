"""The verifier size ladder: which models it contains and how each is addressed.

Two registries and the protocol glue between them. ``TASKS`` says how to load
each dataset and how to talk to a model about it; ``LADDER`` says which model
sits on each rung, what it costs, how it is served, and where its cached
predictions live.

Both are data, deliberately separated from the runner in
``scripts/size_ladder.py`` that spends money against them and from the
diagnostics in ``scripts/ladder_diagnostics.py`` that read them back. The
paper's scale claim rests on every rung sharing one protocol, so the prompt,
the decoding settings and the parser come from
:mod:`selective_routing.prompts` rather than being restated per rung.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from selective_routing.agents.label_mapper import EKMAN_LABELS, GOEMOTIONS_TO_EKMAN
from selective_routing.data_utils import DatasetWrapper
from selective_routing.paths import (
    CACHE_ROOT,
    EXPERIMENTS_ROOT,
    REPO_ROOT,
    agnews_artifact,
    ladder_cache,
)
from selective_routing.prompts import (
    AG_CATEGORIES_LINE,
    AG_LABELS,
    AG_SYSTEM_PROMPT,
    build_ekman_prompt,
    parse_ekman_response,
    parse_topic_response,
)
from selective_routing.prompts import EKMAN_SYSTEM_PROMPT as SYSTEM_PROMPT_E01

__all__ = [
    "TASKS",
    "TaskSpec",
    "LADDER",
    "LADDER_ORDER",
    "LEGACY_4B_CACHE",
    "REGRESSION_4B",
    "RungSpec",
    "CAVEATS",
    "N_TEST",
    "DECODE_SEED",
    "MAX_TOKENS",
    "TEMPERATURE",
    "SEEDS",
    "build_taxonomy_prompt",
]

SPLITS_DIR = REPO_ROOT / "data/splits"
# Live ladder runs write their resume journals here; reads go through
# ladder_cache(), which falls back to the committed snapshot.
CACHE_WRITE_ROOT = EXPERIMENTS_ROOT / "rebuttal_cache"

SEEDS = (42, 43, 44)
N_TEST = 5427
MAX_TOKENS = 32
TEMPERATURE = 0.0
DECODE_SEED = 42


# --------------------------------------------------------------------------
# Tasks
# --------------------------------------------------------------------------
# The GoEmotions Ekman grouping, spelled out. This is the official mapping the
# dataset authors released and the one the paper prints in the Label Mappings
# appendix; it is read from LabelMapper so it cannot drift from the mapping the
# encoder was trained against.
def _ekman_groups() -> Dict[str, List[str]]:
    groups: Dict[str, List[str]] = {lbl: [] for lbl in EKMAN_LABELS}
    for src, tgt in GOEMOTIONS_TO_EKMAN.items():
        if src != tgt:
            groups[tgt].append(src)
    return groups


def build_taxonomy_prompt(text: str) -> str:
    """v6 skeleton, but with the dataset's own label grouping made explicit.

    Diagnostic only: it tells the model which fine-grained GoEmotions emotions
    the coarse Ekman classes absorb, which is exactly the convention a zero-shot
    model cannot guess and a fine-tuned one learns from data.
    """
    groups = _ekman_groups()
    emoji = dict(
        zip(
            EKMAN_LABELS,
            [
                "\U0001f620",
                "\U0001f922",
                "\U0001f628",
                "\U0001f60a",
                "\U0001f622",
                "\U0001f632",
                "\U0001f610",
            ],
        )
    )
    parts = []
    for lbl in EKMAN_LABELS:
        extra = groups.get(lbl) or []
        parts.append(f"{lbl} {emoji[lbl]}" + (f" (also: {', '.join(extra)})" if extra else ""))
    return "Categories: " + " | ".join(parts) + f"\n\nText: {text}\nEmotion:"


def build_agnews_prompt(text: str) -> str:
    return f"Categories: {AG_CATEGORIES_LINE}\n\nText: {text}\nTopic:"


def _parse_ekman(raw: str) -> str:
    return parse_ekman_response(raw)


def _parse_agnews(raw: str) -> str:
    return parse_topic_response(raw)[0]


@dataclass
class TaskSpec:
    """One dataset under one prompt: how to load it and how to talk to a model."""

    name: str
    labels: List[str]
    system_prompt: str
    n_expected: Optional[int]
    fallback_label: str

    def build_user(self, text: str, variant: str) -> str:
        if self.name == "agnews":
            return build_agnews_prompt(text)
        if variant == "taxonomy":
            return build_taxonomy_prompt(text)
        return build_ekman_prompt(text)

    def parse(self, raw: str) -> str:
        return _parse_agnews(raw) if self.name == "agnews" else _parse_ekman(raw)

    def load(self) -> Tuple[List[str], List[str]]:
        if self.name == "agnews":
            from datasets import load_dataset

            split = json.loads((SPLITS_DIR / "agnews_seed42.json").read_text())
            ds = load_dataset("fancyzhx/ag_news")["test"]
            idx = split["test"]
            texts = [ds[int(i)]["text"] for i in idx]
            golds = [AG_LABELS[int(ds[int(i)]["label"])] for i in idx]
            return texts, golds
        hf = {"goemotions": "goemotions", "ed": "empathetic_dialogues", "cedr": "cedr"}
        w = DatasetWrapper(hf[self.name], split="test", target_taxonomy="ekman")
        return [s.text for s in w], [w.label_names[s.label_idx] for s in w]


TASKS: Dict[str, TaskSpec] = {
    "goemotions": TaskSpec("goemotions", EKMAN_LABELS, SYSTEM_PROMPT_E01, 5427, "neutral"),
    "ed": TaskSpec("ed", EKMAN_LABELS, SYSTEM_PROMPT_E01, 2542, "neutral"),
    # CEDR gold covers only 5 Ekman classes (no disgust, no separate neutral),
    # but the prompt keeps all 7 so the protocol matches the 7-way encoder.
    "cedr": TaskSpec("cedr", EKMAN_LABELS, SYSTEM_PROMPT_E01, None, "neutral"),
    "agnews": TaskSpec("agnews", AG_LABELS, AG_SYSTEM_PROMPT, 2000, "world"),
}

# Known-good numbers used as a pre-spend regression test of the runner itself.
REGRESSION_4B = {
    ("goemotions", "v6"): 0.429081,
    ("ed", "v6"): 0.563584,
    ("agnews", "v6"): 0.812282,
}


@dataclass
class RungSpec:
    """One step of the ladder."""

    slug: str
    label: str
    source: str  # "existing_cache" | "api"
    model_id: str
    params_total_b: Optional[float]  # None = undisclosed
    params_active_b: Optional[float]
    arch: str  # "dense" | "moe" | "undisclosed"
    open_weights: bool
    backend: str = "openai"
    provider_order: List[str] = field(default_factory=list)
    # model_id is the human-readable identifier recorded in caches and tables;
    # for local rungs it carries the quantization, which Ollama would reject as
    # a model name, so the wire name lives separately.
    run_model_id: Optional[str] = None
    verifier_key: Optional[str] = None  # for cached_verifier lookups
    cache_path: Optional[Path] = None
    in_price_per_m: float = 0.0
    out_price_per_m: float = 0.0
    on_ladder: bool = True  # False = reference row, not a rung

    @property
    def wire_model(self) -> str:
        """The name actually sent to the backend."""
        return self.run_model_id or self.model_id

    def resolved_cache_path(self, task: str = "goemotions", variant: str = "v6") -> Path:
        if self.cache_path is not None and task == "goemotions" and variant == "v6":
            return self.cache_path
        # GoEmotions/v6 keeps its original naming so the ladder already computed
        # under it stays addressable; every other combination is namespaced.
        if task == "goemotions" and variant == "v6":
            return ladder_cache(f"{self.slug}_ge_v6_n{N_TEST}_s{DECODE_SEED}.json")
        return ladder_cache(f"{self.slug}_{task}_{variant}_s{DECODE_SEED}.json")

    def jsonl_path(self, task: str = "goemotions", variant: str = "v6") -> Path:
        if task == "goemotions" and variant == "v6":
            return CACHE_WRITE_ROOT / f"{self.slug}_ge_v6_raw.jsonl"
        return CACHE_WRITE_ROOT / f"{self.slug}_{task}_{variant}_raw.jsonl"


# Ladder as of 2026-08-16 (OpenRouter catalogue verified live on that date).
# Provider pinning rule: the first-party Alibaba endpoint where one exists,
# otherwise the cheapest bf16 endpoint that supports `seed`. This matters for
# 122B-A10B in particular, where DeepInfra serves fp4.
LADDER: Dict[str, RungSpec] = {
    "qwen3.5-4b": RungSpec(
        slug="qwen3.5-4b",
        label="Qwen3.5-4B",
        source="existing_cache",
        model_id="qwen3.5:4b (Ollama, Q4_K_M)",
        run_model_id="qwen3.5:4b",
        params_total_b=4.0,
        params_active_b=4.0,
        arch="dense",
        open_weights=True,
        backend="ollama",
        verifier_key="llm_zs",
    ),
    "gemma3-4b": RungSpec(
        slug="gemma3-4b",
        label="Gemma3-4B",
        source="existing_cache",
        model_id="gemma3:4b (Ollama, Q4_K_M)",
        run_model_id="gemma3:4b",
        params_total_b=4.3,
        params_active_b=4.3,
        arch="dense",
        open_weights=True,
        backend="ollama",
        cache_path=ladder_cache("gemma3_4b_ge_v6_n5427_s42.json"),
        on_ladder=False,  # second family, not a Qwen size rung
    ),
    "qwen3.5-9b": RungSpec(
        slug="qwen3.5-9b",
        label="Qwen3.5-9B",
        source="api",
        model_id="qwen/qwen3.5-9b",
        params_total_b=9.0,
        params_active_b=9.0,
        arch="dense",
        open_weights=True,
        provider_order=["DeepInfra"],
        in_price_per_m=0.10,
        out_price_per_m=0.15,
    ),
    "qwen3.5-27b": RungSpec(
        slug="qwen3.5-27b",
        label="Qwen3.5-27B",
        source="api",
        model_id="qwen/qwen3.5-27b",
        params_total_b=27.0,
        params_active_b=27.0,
        arch="dense",
        open_weights=True,
        provider_order=["Alibaba"],
        in_price_per_m=0.195,
        out_price_per_m=1.56,
    ),
    "qwen3.5-122b-a10b": RungSpec(
        slug="qwen3.5-122b-a10b",
        label="Qwen3.5-122B-A10B",
        source="api",
        model_id="qwen/qwen3.5-122b-a10b",
        params_total_b=122.0,
        params_active_b=10.0,
        arch="moe",
        open_weights=True,
        provider_order=["Alibaba"],
        in_price_per_m=0.26,
        out_price_per_m=2.08,
    ),
    "qwen3.5-397b-a17b": RungSpec(
        slug="qwen3.5-397b-a17b",
        label="Qwen3.5-397B-A17B",
        source="api",
        model_id="qwen/qwen3.5-397b-a17b",
        params_total_b=397.0,
        params_active_b=17.0,
        arch="moe",
        open_weights=True,
        provider_order=["Alibaba"],
        in_price_per_m=0.39,
        out_price_per_m=2.34,
    ),
    # Top rung is Qwen3.7-Max, not the newer Qwen3.8-Max: the 3.8 endpoint
    # rejects the run with "Reasoning is mandatory for this endpoint and cannot
    # be disabled" (HTTP 400), so it cannot be evaluated under the frozen
    # zero-shot protocol at all. Qwen3.7-Max is the newest Qwen flagship that
    # runs it.
    "qwen3.7-max": RungSpec(
        slug="qwen3.7-max",
        label="Qwen3.7-Max",
        source="api",
        model_id="qwen/qwen3.7-max",
        params_total_b=None,
        params_active_b=None,
        arch="undisclosed",
        open_weights=False,
        provider_order=["Alibaba"],
        in_price_per_m=1.475,
        out_price_per_m=4.425,
    ),
}

LADDER_ORDER = [
    "qwen3.5-4b",
    "qwen3.5-9b",
    "qwen3.5-27b",
    "qwen3.5-122b-a10b",
    "qwen3.5-397b-a17b",
    "qwen3.7-max",
]

CAVEATS = [
    "Rung 0 (Qwen3.5-4B) and the Gemma3-4B reference row are local Ollama runs at "
    "Q4_K_M; API rungs are served by the provider at bf16/fp8. Serving precision "
    "therefore varies along the ladder.",
    "Qwen3.5 9B and 27B are dense; 122B-A10B and 397B-A17B are mixture-of-experts, "
    "so both total and active parameter counts are reported.",
    "Qwen3.7-Max is closed-weights and its size is undisclosed; it is an upper bound "
    "from what is available, not a point on the open-weight scaling curve.",
    "The newer Qwen3.8-Max was probed and excluded: its endpoint returns HTTP 400 "
    "'Reasoning is mandatory for this endpoint and cannot be disabled', so it cannot "
    "be run under the frozen zero-shot protocol. Forcing reasoning on would change "
    "two variables at once (scale and decoding regime) and would raise the per-call "
    "cost by orders of magnitude, which cuts against the cheap-escalation premise "
    "rather than for it.",
    "API latency is not comparable to the local measurements in the latency table "
    "(network and third-party batching dominate); call counts are the comparable "
    "quantity. Every API cache carries latency_comparable=false.",
    "Models behind an API can change silently, so exact model ids, the serving "
    "provider and the run date are recorded in each cache's api_meta block.",
]


# --------------------------------------------------------------------------
# Pre-existing 4B caches that are the regression anchors for each task. They
# were produced by the original scripts, not by this one.
LEGACY_4B_CACHE = {
    "goemotions": CACHE_ROOT / "ladder/legacy_4b/goemotions_v6_s42.json",
    "ed": CACHE_ROOT / "ladder/legacy_4b/ed_v6_s42.json",
    "agnews": agnews_artifact("llm_zs_agnews_qwen35-4b_n2000_s42.json"),
}
