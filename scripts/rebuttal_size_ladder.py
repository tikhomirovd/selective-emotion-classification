"""
Rebuttal E6 - verifier size ladder (positive control for the word "compact").

The paper's largest verifier is 4B, so nothing in it shows that the boundary runs
along model *size* rather than along the idea of verification behind an
uncertainty gate. This script walks one ladder of Qwen models under the identical
e01 zero-shot protocol, changing only scale, and reports the rejected-slice delta
at every rung.

Protocol is imported, not copied, from rebuttal_gemma_verifier.py, so the prompt,
the decoding settings and the parser are provably the same as for the 4B rungs.

Outputs:
  experiments/rebuttal_cache/<slug>_ge_v6_n5427_s42.json  (e01 schema + api_meta)
  experiments/rebuttal_cache/<slug>_ge_v6_raw.jsonl       (resumable line dump)
  data/results/rebuttal_size_ladder.{json,csv}            (ladder summary)

Usage:
    uv run python scripts/rebuttal_size_ladder.py run --model qwen3.5-9b --limit 50
    uv run python scripts/rebuttal_size_ladder.py run --model qwen3.5-9b
    uv run python scripts/rebuttal_size_ladder.py analyze --model qwen3.5-4b --model gemma3-4b
    uv run python scripts/rebuttal_size_ladder.py analyze --all
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from sklearn.metrics import accuracy_score, f1_score

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from selective_routing.agents.cached_verifier import load_cached_verifier
from selective_routing.agents.label_mapper import EKMAN_LABELS, GOEMOTIONS_TO_EKMAN
from selective_routing.data_utils import DatasetWrapper
from selective_routing.paths import (
    CACHE_ROOT,
    EXPERIMENTS_ROOT,
    agnews_artifact,
    ladder_cache,
    relpath,
)

# The protocol itself. Imported so that it cannot drift from the 4B runs.
from rebuttal_gemma_verifier import (
    SYSTEM_PROMPT_E01,
    build_user_prompt,
    parse_ekman_response,
)
from rebuttal_new_task import (
    AG_LABELS,
    CATEGORIES_LINE as AG_CATEGORIES_LINE,
    SYSTEM_PROMPT as AG_SYSTEM_PROMPT,
    parse_topic_response,
)
from rebuttal_alt_gates import SeedData
from rejected_slice_stats import _exact_mcnemar, _per_seed_rejected, _stouffer_combine

# Live runs write here; reads go through ladder_cache(), which prefers a local
# experiments/ run and falls back to the committed data/cache/ladder/ snapshot.
CACHE_WRITE_ROOT = EXPERIMENTS_ROOT / "rebuttal_cache"
OUT_JSON = REPO / "data/results/rebuttal_size_ladder.json"
OUT_CSV = REPO / "data/results/rebuttal_size_ladder.csv"
SPLITS_DIR = REPO / "data/splits"
TAXONOMY_PROBE_SPLIT = SPLITS_DIR / "ge_taxonomy_probe_2000.json"
TAXONOMY_PROBE_N = 2000
TAXONOMY_PROBE_SEED = 20260816

SEEDS = (42, 43, 44)
N_TEST = 5427
MAX_TOKENS = 32
TEMPERATURE = 0.0
DECODE_SEED = 42
N_BOOT = 5000
BOOT_SALT = 20260816
DEFAULT_BASE_URL = "https://openrouter.ai/api/v1"

# Encoder-only reference on the *_llm_all caches (see paper appendix H footnote);
# Table 1 quotes 0.623+-0.005 from the search runs instead.
ENCODER_FULL_F1 = {42: 0.6137, 43: 0.6219, 44: 0.6187}
# Best 4B verifier, for the figure's reference line: supervision, not scale.
LORA_4B_SLICE_DELTA = -0.002


# --------------------------------------------------------------------------
# Tasks
# --------------------------------------------------------------------------
# The GoEmotions Ekman grouping, spelled out. This is the official mapping the
# dataset authors released and the one the paper prints in the Label Mappings
# appendix; it is read from LabelMapper so it cannot drift from the mapping the
# encoder was trained against.
def _ekman_groups() -> Dict[str, List[str]]:
    groups: Dict[str, List[str]] = {l: [] for l in EKMAN_LABELS}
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
    emoji = dict(zip(EKMAN_LABELS, ["\U0001F620", "\U0001F922", "\U0001F628",
                                    "\U0001F60A", "\U0001F622", "\U0001F632",
                                    "\U0001F610"]))
    parts = []
    for lbl in EKMAN_LABELS:
        extra = groups.get(lbl) or []
        parts.append(
            f"{lbl} {emoji[lbl]}" + (f" (also: {', '.join(extra)})" if extra else "")
        )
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
        return build_user_prompt(text)

    def parse(self, raw: str) -> str:
        return _parse_agnews(raw) if self.name == "agnews" else _parse_ekman(raw)

    def load(self) -> Tuple[List[str], List[str]]:
        if self.name == "agnews":
            from datasets import load_dataset

            split = json.loads((SPLITS_DIR / "agnews_rebuttal_seed42.json").read_text())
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

    def resolved_cache_path(
        self, task: str = "goemotions", variant: str = "v6"
    ) -> Path:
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
# API key / transport
# --------------------------------------------------------------------------
def load_api_key() -> str:
    """Read OPENROUTER_API_KEY from the environment or the repo .env.

    The .env in this repo spells the name with hyphens (OPENROUTER-API-KEY),
    which is not a valid shell variable name, so both spellings are accepted.
    """
    names = ("OPENROUTER_API_KEY", "OPENROUTER-API-KEY")
    for name in names:
        val = os.environ.get(name)
        if val:
            return val.strip()

    env_path = REPO / ".env"
    if env_path.exists():
        for line in env_path.read_text().splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, _, val = line.partition("=")
            if key.strip() in names:
                return val.strip().strip('"').strip("'")

    raise SystemExit(
        "No OpenRouter API key. Put OPENROUTER_API_KEY=... in the repo .env "
        "(already gitignored) or export it in the shell."
    )


class SpendGuard:
    """Aborts the run once accumulated API cost crosses a ceiling."""

    def __init__(self, limit_usd: Optional[float]) -> None:
        self.limit = limit_usd
        self.total = 0.0
        self._lock = threading.Lock()
        self.tripped = False

    def add(self, cost: float) -> None:
        with self._lock:
            self.total += cost
            if self.limit is not None and self.total > self.limit:
                self.tripped = True

    def check(self) -> None:
        if self.tripped:
            raise RuntimeError(
                f"spend guard tripped: ${self.total:.4f} > ${self.limit:.4f}. "
                "Progress is saved in the jsonl; re-run with a higher "
                "--max-spend-usd to continue."
            )


class FatalAPIError(RuntimeError):
    """Non-retryable: out of credits, bad key, bad request."""


def build_payload(
    spec: RungSpec, text: str, task: TaskSpec, variant: str = "v6"
) -> Dict:
    """OpenAI-compatible chat body with reasoning disabled and provider pinned."""
    return {
        "model": spec.wire_model,
        "messages": [
            {"role": "system", "content": task.system_prompt},
            {"role": "user", "content": task.build_user(text, variant)},
        ],
        "temperature": TEMPERATURE,
        "max_tokens": MAX_TOKENS,
        "seed": DECODE_SEED,
        # Critical: with thinking on, max_tokens=32 truncates mid-reasoning and
        # the parser falls back to a junk "neutral".
        "reasoning": {"enabled": False},
        "provider": {
            "order": spec.provider_order,
            "allow_fallbacks": False,
            "require_parameters": True,
        },
        "usage": {"include": True},
    }


def openai_chat(
    spec: RungSpec,
    api_key: str,
    base_url: str,
    text: str,
    task: TaskSpec,
    variant: str = "v6",
    timeout: float = 120.0,
) -> Dict:
    """One chat completion. Returns the parsed response body."""
    req = urllib.request.Request(
        f"{base_url.rstrip('/')}/chat/completions",
        data=json.dumps(build_payload(spec, text, task, variant)).encode(),
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
            "HTTP-Referer": "https://github.com/anonymous/selective-emotion-classification",
            "X-Title": "selective-emotion-classification size ladder",
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            body = json.loads(r.read())
    except urllib.error.HTTPError as e:
        detail = e.read().decode(errors="replace")[:400]
        if e.code in (400, 401, 402, 403, 404):
            raise FatalAPIError(f"HTTP {e.code}: {detail}") from e
        raise  # 429 / 5xx stay retryable

    # OpenRouter can return HTTP 200 with an error object in the body.
    if isinstance(body, dict) and body.get("error"):
        err = body["error"]
        code = err.get("code") if isinstance(err, dict) else None
        msg = err.get("message") if isinstance(err, dict) else str(err)
        if code in (400, 401, 402, 403, 404):
            raise FatalAPIError(f"body error {code}: {msg}")
        raise RuntimeError(f"body error {code}: {msg}")
    return body


def ollama_chat(
    spec: RungSpec,
    text: str,
    task: TaskSpec,
    variant: str = "v6",
    timeout: float = 120.0,
) -> Dict:
    """Local Ollama path, kept so a rung can be re-verified without the API."""
    host = os.environ.get("OLLAMA_HOST", "http://localhost:11434").rstrip("/")
    payload = {
        "model": spec.wire_model,
        "stream": False,
        "options": {"temperature": TEMPERATURE, "num_predict": MAX_TOKENS},
        "messages": [
            {"role": "system", "content": task.system_prompt},
            {"role": "user", "content": task.build_user(text, variant)},
        ],
    }
    if "qwen" in spec.wire_model.lower():
        payload["think"] = False
    req = urllib.request.Request(
        f"{host}/api/chat",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def extract_openai(body: Dict) -> Dict:
    """Pull content, reasoning and usage out of an OpenAI-compatible response."""
    choice = (body.get("choices") or [{}])[0]
    msg = choice.get("message") or {}
    usage = body.get("usage") or {}
    details = usage.get("completion_tokens_details") or {}
    return {
        "raw": msg.get("content") or "",
        "reasoning": msg.get("reasoning") or "",
        "prompt_tokens": int(usage.get("prompt_tokens") or 0),
        "completion_tokens": int(usage.get("completion_tokens") or 0),
        "reasoning_tokens": int(details.get("reasoning_tokens") or 0),
        "cost": float(usage.get("cost") or 0.0),
        "provider": body.get("provider") or "",
        "gen_id": body.get("id") or "",
        "finish_reason": choice.get("finish_reason") or "",
    }


def classify_one(
    spec: RungSpec,
    api_key: str,
    base_url: str,
    guard: SpendGuard,
    idx: int,
    text: str,
    task: TaskSpec,
    variant: str = "v6",
) -> Dict:
    t0 = time.time()
    last_err: Optional[Exception] = None
    for attempt in range(5):
        guard.check()
        try:
            if spec.backend == "ollama":
                body = ollama_chat(spec, text, task, variant)
                out = {
                    "raw": (body.get("message", {}) or {}).get("content", "") or "",
                    "reasoning": "",
                    "prompt_tokens": int(body.get("prompt_eval_count") or 0),
                    "completion_tokens": int(body.get("eval_count") or 0),
                    "reasoning_tokens": 0,
                    "cost": 0.0,
                    "provider": "ollama",
                    "gen_id": "",
                    "finish_reason": body.get("done_reason") or "",
                }
            else:
                out = extract_openai(
                    openai_chat(spec, api_key, base_url, text, task, variant)
                )
                guard.add(out["cost"])

            if not out["raw"].strip() and out["reasoning"].strip():
                raise FatalAPIError(
                    f"idx {idx}: empty content but non-empty reasoning -- thinking "
                    "was not disabled for this model/provider. Fix the reasoning "
                    "flag before spending on a full run."
                )

            out.update(
                {
                    "idx": idx,
                    "pred": task.parse(out["raw"]),
                    "elapsed_s": time.time() - t0,
                }
            )
            return out
        except FatalAPIError:
            raise
        except (urllib.error.URLError, OSError, TimeoutError, RuntimeError) as e:
            last_err = e
            time.sleep(min(2.0 * (2**attempt), 30.0))
    raise RuntimeError(f"idx {idx}: failed after 5 attempts: {last_err}")


# --------------------------------------------------------------------------
# run stage
# --------------------------------------------------------------------------
def taxonomy_probe_indices(n_total: int) -> List[int]:
    """Frozen random subsample of GE test used by the taxonomy-prompt probe.

    Both arms of that comparison must score the same examples, so the index list
    is written once and reused; the v6 arm is a free subset of the full caches.
    """
    if TAXONOMY_PROBE_SPLIT.exists():
        return json.loads(TAXONOMY_PROBE_SPLIT.read_text())["indices"]
    rng = np.random.default_rng(TAXONOMY_PROBE_SEED)
    idx = sorted(
        int(i)
        for i in rng.choice(n_total, size=TAXONOMY_PROBE_N, replace=False)
    )
    SPLITS_DIR.mkdir(parents=True, exist_ok=True)
    TAXONOMY_PROBE_SPLIT.write_text(
        json.dumps(
            {
                "schema": "ge_taxonomy_probe_indices",
                "dataset": "goemotions",
                "split": "test",
                "n_total": n_total,
                "seed": TAXONOMY_PROBE_SEED,
                "indices": idx,
            }
        )
    )
    print(f"froze taxonomy probe subsample -> {TAXONOMY_PROBE_SPLIT} (n={len(idx)})")
    return idx


def load_task_data(
    task: TaskSpec, variant: str
) -> Tuple[List[str], List[str], Optional[List[int]]]:
    """Return (texts, golds, source_indices). Indices are None for full splits."""
    texts, golds = task.load()
    if task.n_expected is not None:
        assert len(texts) == task.n_expected, (
            f"{task.name}: expected {task.n_expected} test examples, got {len(texts)}"
        )
    assert len(texts) == len(golds)
    if task.name == "goemotions" and variant == "taxonomy":
        idx = taxonomy_probe_indices(len(texts))
        return [texts[i] for i in idx], [golds[i] for i in idx], idx
    return texts, golds, None


def run_rung(
    slug: str,
    limit: Optional[int],
    concurrency: int,
    base_url: str,
    max_spend: Optional[float],
    dry_run: bool,
    task_name: str = "goemotions",
    variant: str = "v6",
) -> None:
    spec = LADDER[slug]
    task = TASKS[task_name]
    if variant == "taxonomy" and task_name != "goemotions":
        raise SystemExit("--prompt-variant taxonomy is defined for goemotions only")
    if spec.source == "existing_cache" and task_name == "goemotions" and variant == "v6":
        raise SystemExit(
            f"{slug} already has cached predictions "
            f"({spec.resolved_cache_path()}); nothing to run. Use `analyze`."
        )

    texts, golds, src_idx = load_task_data(task, variant)
    n = len(texts) if limit is None else min(limit, len(texts))

    if dry_run:
        sample = build_payload(spec, texts[0], task, variant)
        approx_tok = len(json.dumps(sample["messages"])) / 3.6  # ~chars per token
        est_in = approx_tok * n / 1000
        est_out = 0.004 * n
        print(json.dumps(sample, ensure_ascii=False, indent=2))
        print(
            f"\n{slug} / {task_name} / {variant}: n={n}, "
            f"est. {est_in:.0f}k in / {est_out:.0f}k out tokens, est. $"
            f"{est_in * spec.in_price_per_m / 1000 + est_out * spec.out_price_per_m / 1000:.3f}"
        )
        return

    api_key = load_api_key() if spec.backend == "openai" else ""
    guard = SpendGuard(max_spend)
    jsonl_path = spec.jsonl_path(task_name, variant)

    done: Dict[int, Dict] = {}
    if jsonl_path.exists():
        for line in jsonl_path.read_text().splitlines():
            if line.strip():
                rec = json.loads(line)
                done[rec["idx"]] = rec
        print(f"resuming: {len(done)} examples already done")

    todo = [i for i in range(n) if i not in done]
    print(f"{slug} ({spec.model_id}): {len(todo)} to do out of {n}")
    t_start = time.time()
    jsonl_path.parent.mkdir(parents=True, exist_ok=True)
    write_lock = threading.Lock()

    if todo:
        with jsonl_path.open("a") as fh, ThreadPoolExecutor(
            max_workers=concurrency
        ) as ex:
            futures = {
                ex.submit(
                    classify_one, spec, api_key, base_url, guard, i, texts[i],
                    task, variant,
                ): i
                for i in todo
            }
            n_done = 0
            try:
                for fut in as_completed(futures):
                    rec = fut.result()
                    done[rec["idx"]] = rec
                    with write_lock:
                        fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                        fh.flush()
                    n_done += 1
                    if n_done % 200 == 0:
                        rate = n_done / (time.time() - t_start)
                        eta = (len(todo) - n_done) / max(rate, 1e-9) / 60
                        print(
                            f"  {n_done}/{len(todo)} ({rate:.1f} ex/s, "
                            f"ETA {eta:.0f} min, ${guard.total:.3f})",
                            flush=True,
                        )
            except (FatalAPIError, RuntimeError) as e:
                for f in futures:
                    f.cancel()
                print(f"\nABORT: {e}", file=sys.stderr)
                print(f"partial progress saved to {jsonl_path}", file=sys.stderr)
                raise SystemExit(1) from e

    total_wall = time.time() - t_start
    missing = [i for i in range(n) if i not in done]
    if missing:
        raise SystemExit(f"{len(missing)} examples missing, e.g. {missing[:5]}")

    recs = [done[i] for i in range(n)]
    preds = [r["pred"] for r in recs]
    gold_n = golds[:n]
    parse_failures = sum(
        1
        for r in recs
        if r["pred"] == task.fallback_label
        and task.fallback_label not in r["raw"].strip().lower()
    )
    # CEDR gold covers only 5 of the 7 Ekman classes, so macro-F1 must average
    # over the classes actually present or two empty classes drag it to zero.
    scored = [l for l in task.labels if l in set(gold_n)]
    macro_f1 = f1_score(gold_n, preds, labels=scored, average="macro")
    acc = accuracy_score(gold_n, preds)
    per_class = f1_score(gold_n, preds, labels=scored, average=None)

    reasoning_total = sum(r.get("reasoning_tokens", 0) for r in recs)
    payload = {
        "config": {
            "dataset": task_name,
            "verbalizer": variant,
            "n_samples": n,
            "n_shot": 0,
            "seed": DECODE_SEED,
            "model": spec.model_id,
            "concurrency": concurrency,
            "scored_labels": scored,
            "source_indices": src_idx,
            "note": "rebuttal E6: verifier size ladder, e01 protocol replica",
        },
        "predictions": preds,
        "gold_labels": gold_n,
        "macro_f1": round(float(macro_f1), 6),
        "accuracy": round(float(acc), 6),
        "per_class_f1": {l: round(float(v), 4) for l, v in zip(scored, per_class)},
        "parse_failure_rate": round(parse_failures / n, 4),
        "avg_time_per_sample_s": round(
            float(np.mean([r["elapsed_s"] for r in recs])), 4
        ),
        "wall_s_per_sample": round(total_wall / max(len(todo), 1), 4),
        "total_time_s": round(total_wall, 1),
        "latency_comparable": spec.backend != "openai",
        "api_meta": {
            "slug": spec.slug,
            "model_id": spec.model_id,
            "backend": spec.backend,
            "provider_requested": spec.provider_order,
            "provider_served": sorted(
                {r.get("provider", "") for r in recs if r.get("provider")}
            ),
            "run_date": date.today().isoformat(),
            "reasoning_disabled": reasoning_total == 0,
            "reasoning_tokens_total": reasoning_total,
            "prompt_tokens_total": sum(r.get("prompt_tokens", 0) for r in recs),
            "completion_tokens_total": sum(r.get("completion_tokens", 0) for r in recs),
            "mean_completion_tokens": round(
                float(np.mean([r.get("completion_tokens", 0) for r in recs])), 2
            ),
            "cost_usd": round(sum(r.get("cost", 0.0) for r in recs), 6),
            "truncated_responses": sum(
                1 for r in recs if r.get("finish_reason") == "length"
            ),
            "sample_generation_ids": [r.get("gen_id", "") for r in recs[:5]],
            "decoding": {
                "temperature": TEMPERATURE,
                "max_tokens": MAX_TOKENS,
                "seed": DECODE_SEED,
            },
        },
    }
    out_path = spec.resolved_cache_path(task_name, variant)
    out_path.write_text(json.dumps(payload, ensure_ascii=False))
    print(f"wrote {out_path}")
    ref = REGRESSION_4B.get((task_name, variant))
    if ref is not None and slug == "qwen3.5-4b" and limit is None:
        ok = abs(float(macro_f1) - ref) < 5e-4
        print(f"  regression vs published 4B {ref}: {'OK' if ok else 'MISMATCH'}")
    print(
        f"macro_f1={macro_f1:.4f} acc={acc:.4f} "
        f"parse_failure_rate={parse_failures / n:.4f} "
        f"reasoning_tokens={reasoning_total} "
        f"mean_completion_tokens={payload['api_meta']['mean_completion_tokens']} "
        f"provider={payload['api_meta']['provider_served']} "
        f"cost=${payload['api_meta']['cost_usd']:.4f}"
    )
    if limit is not None:
        print("\n--- smoke sample (first 10 raw responses) ---")
        for r in recs[:10]:
            print(f"  [{r['idx']}] pred={r['pred']:9} raw={r['raw']!r}")
        if reasoning_total:
            print(
                "\nWARNING: reasoning tokens were billed -- thinking is NOT off. "
                "Do not start the full run.",
                file=sys.stderr,
            )


# --------------------------------------------------------------------------
# analyze stage
# --------------------------------------------------------------------------
def load_rung_predictions(spec: RungSpec) -> Tuple[np.ndarray, Dict]:
    """Return (verifier predictions as Ekman indices, standalone stat dict)."""
    name_to_idx = {l: i for i, l in enumerate(EKMAN_LABELS)}

    if spec.verifier_key is not None:
        cv = load_cached_verifier(spec.verifier_key, "goemotions")
        pred_idx = np.asarray(cv.pred_idx, dtype=int)
        gold_idx = np.asarray(cv.gold_idx, dtype=int)
        stats = {
            "standalone_macro_f1": round(float(cv.macro_f1_standalone), 6),
            "standalone_accuracy": round(
                float((pred_idx == gold_idx).mean()), 6
            ),
            "parse_failure_rate": None,
            "avg_time_per_sample_s": None,
            "api_meta": None,
        }
        return pred_idx, stats

    path = spec.resolved_cache_path()
    if not path.exists():
        raise FileNotFoundError(f"{spec.slug}: no cache at {path} -- run it first")
    data = json.loads(path.read_text())
    pred_idx = np.asarray(
        [name_to_idx.get(p, name_to_idx["neutral"]) for p in data["predictions"]],
        dtype=int,
    )
    stats = {
        "standalone_macro_f1": data["macro_f1"],
        "standalone_accuracy": data["accuracy"],
        "parse_failure_rate": data.get("parse_failure_rate"),
        "avg_time_per_sample_s": data.get("avg_time_per_sample_s"),
        "api_meta": data.get("api_meta"),
    }
    return pred_idx, stats


def paired_bootstrap_ci(
    enc_correct: np.ndarray, ver_correct: np.ndarray, rng: np.random.Generator
) -> Tuple[float, float, float]:
    """Paired bootstrap CI, vectorized as in rebuttal_alt_gates.

    Encoder and verifier share the resample indices, which is what makes the
    interval paired. Unlike rejected_slice_stats._paired_bootstrap_ci this takes
    an explicit generator, so a rung's CI does not depend on how many other rungs
    were analysed in the same process -- we add rungs one at a time.
    """
    n = len(enc_correct)
    idx = rng.integers(0, n, size=(N_BOOT, n), dtype=np.int32)
    d_boot = ver_correct[idx].mean(axis=1) - enc_correct[idx].mean(axis=1)
    delta = float(ver_correct.mean() - enc_correct.mean())
    lo, hi = np.quantile(d_boot, [0.025, 0.975])
    return delta, float(lo), float(hi)


def analyze(slugs: List[str]) -> None:
    seed_data = {s: SeedData(s) for s in SEEDS}
    per_seed_rows: List[Dict] = []
    per_rung: List[Dict] = []

    for slug in slugs:
        spec = LADDER[slug]
        rung_idx = LADDER_ORDER.index(slug) if slug in LADDER_ORDER else 99
        ver_pred, stats = load_rung_predictions(spec)
        if len(ver_pred) != N_TEST:
            raise SystemExit(
                f"{slug}: cache has n={len(ver_pred)}, need the full {N_TEST} "
                "test split for the rejected-slice and hybrid statistics"
            )

        deltas, pvals, rows = [], [], []
        for seed in SEEDS:
            sd = seed_data[seed]
            enc_correct, gold_rej, rej_mask = _per_seed_rejected(seed)
            assert len(rej_mask) == N_TEST
            ver_rej = ver_pred[rej_mask]
            assert len(ver_rej) == len(gold_rej) == len(enc_correct)
            ver_correct = (ver_rej == gold_rej).astype(int)

            b = int(((enc_correct == 1) & (ver_correct == 0)).sum())
            c = int(((enc_correct == 0) & (ver_correct == 1)).sum())
            p_mc = _exact_mcnemar(b, c)
            rng = np.random.default_rng([BOOT_SALT, rung_idx, seed])
            delta, lo, hi = paired_bootstrap_ci(
                enc_correct.astype(np.float32), ver_correct.astype(np.float32), rng
            )

            # End-to-end hybrid macro-F1 on the full split: encoder everywhere,
            # verifier on the forwarded prefix of the margin ranking.
            ranking = np.argsort(sd.margin, kind="stable")
            hybrids = {}
            for budget in ("0.20", "paper"):
                frac = (
                    float(sd.paper_rejected.mean())
                    if budget == "paper"
                    else float(budget)
                )
                n_fwd = int(round(frac * N_TEST))
                fwd_idx = ranking[:n_fwd]
                hybrid = sd.enc_pred.copy()
                hybrid[fwd_idx] = ver_pred[fwd_idx]
                hybrids[budget] = round(
                    float(f1_score(sd.test_labels, hybrid, average="macro")), 4
                )

            row = {
                "slug": slug,
                "label": spec.label,
                "params_total_b": spec.params_total_b,
                "params_active_b": spec.params_active_b,
                "arch": spec.arch,
                "seed": seed,
                "n_rejected": int(rej_mask.sum()),
                "enc_acc": round(float(enc_correct.mean()), 4),
                "ver_acc": round(float(ver_correct.mean()), 4),
                "delta_ver_minus_enc": round(delta, 4),
                "ci95_lo": round(lo, 4),
                "ci95_hi": round(hi, 4),
                "mcnemar_b": b,
                "mcnemar_c": c,
                "mcnemar_p_exact": p_mc,
                "hybrid_full_macro_f1_budget20": hybrids["0.20"],
                "hybrid_full_macro_f1_budget_paper": hybrids["paper"],
                "encoder_full_macro_f1": ENCODER_FULL_F1[seed],
            }
            rows.append(row)
            per_seed_rows.append(row)
            deltas.append(delta)
            pvals.append(max(p_mc, 1e-300))

        mean_delta = float(np.mean(deltas))
        stouffer = _stouffer_combine(pvals)
        h20 = [r["hybrid_full_macro_f1_budget20"] for r in rows]
        hp = [r["hybrid_full_macro_f1_budget_paper"] for r in rows]
        enc_f1 = [ENCODER_FULL_F1[s] for s in SEEDS]
        # Success criterion, fixed before the runs: significant positive delta on
        # the slice AND hybrid F1 above encoder-only beyond seed noise.
        wins = bool(
            mean_delta > 0
            and stouffer < 0.05
            and float(np.mean(hp)) > float(np.mean(enc_f1)) + float(np.std(enc_f1, ddof=1))
        )
        per_rung.append(
            {
                "slug": slug,
                "label": spec.label,
                "on_ladder": spec.on_ladder,
                "model_id": spec.model_id,
                "params_total_b": spec.params_total_b,
                "params_active_b": spec.params_active_b,
                "arch": spec.arch,
                "open_weights": spec.open_weights,
                **stats,
                "mean_ver_acc_on_slice": round(
                    float(np.mean([r["ver_acc"] for r in rows])), 4
                ),
                "mean_enc_acc_on_slice": round(
                    float(np.mean([r["enc_acc"] for r in rows])), 4
                ),
                "mean_delta": round(mean_delta, 4),
                "std_delta": round(float(np.std(deltas, ddof=1)), 4),
                "mean_ci95_lo": round(float(np.mean([r["ci95_lo"] for r in rows])), 4),
                "mean_ci95_hi": round(float(np.mean([r["ci95_hi"] for r in rows])), 4),
                "stouffer_p_two_sided": stouffer,
                "mean_hybrid_f1_budget20": round(float(np.mean(h20)), 4),
                "std_hybrid_f1_budget20": round(float(np.std(h20, ddof=1)), 4),
                "mean_hybrid_f1_budget_paper": round(float(np.mean(hp)), 4),
                "std_hybrid_f1_budget_paper": round(float(np.std(hp, ddof=1)), 4),
                "encoder_only_mean_f1": round(float(np.mean(enc_f1)), 4),
                "wins_by_preregistered_criterion": wins,
            }
        )
        print(
            f"{spec.label:20} standalone_F1={stats['standalone_macro_f1']:.4f}  "
            f"slice_acc={per_rung[-1]['mean_ver_acc_on_slice']:.4f}  "
            f"delta={mean_delta:+.4f}+-{per_rung[-1]['std_delta']:.4f}  "
            f"p={stouffer:.3g}  "
            f"hybrid@paper={per_rung[-1]['mean_hybrid_f1_budget_paper']:.4f}  "
            f"{'WIN' if wins else ''}"
        )

    # Merge with anything analysed earlier so incremental runs accumulate.
    existing_rungs, existing_rows = [], []
    if OUT_JSON.exists():
        old = json.loads(OUT_JSON.read_text())
        fresh = {r["slug"] for r in per_rung}
        existing_rungs = [r for r in old.get("per_rung", []) if r["slug"] not in fresh]
        existing_rows = [r for r in old.get("per_seed_rows", []) if r["slug"] not in fresh]

    all_rungs = existing_rungs + per_rung
    all_rows = existing_rows + per_seed_rows
    order = {s: i for i, s in enumerate(LADDER_ORDER)}
    all_rungs.sort(key=lambda r: (order.get(r["slug"], 99), r["slug"]))
    all_rows.sort(key=lambda r: (order.get(r["slug"], 99), r["slug"], r["seed"]))

    total_cost = sum(
        (r.get("api_meta") or {}).get("cost_usd", 0.0) or 0.0 for r in all_rungs
    )
    out = {
        "per_rung": all_rungs,
        "per_seed_rows": all_rows,
        "cost": {
            "total_usd": round(total_cost, 4),
            "per_rung_usd": {
                r["slug"]: (r.get("api_meta") or {}).get("cost_usd", 0.0)
                for r in all_rungs
                if r.get("api_meta")
            },
        },
        "config": {
            "seeds": list(SEEDS),
            "n_test": N_TEST,
            "n_boot": N_BOOT,
            "budgets": ["0.20", "paper"],
            "decoding": {
                "temperature": TEMPERATURE,
                "max_tokens": MAX_TOKENS,
                "seed": DECODE_SEED,
            },
            "encoder_full_macro_f1_per_seed": ENCODER_FULL_F1,
            "bootstrap_note": (
                "Paired bootstrap uses a deterministic per-(rung, seed) generator "
                "np.random.default_rng([20260816, rung_index, seed]) instead of the "
                "shared module RNG in rejected_slice_stats, so a rung's CI is "
                "independent of how many rungs were analysed together. Point "
                "estimates of delta are unaffected."
            ),
            "success_criterion": (
                "A rung wins iff mean slice delta > 0 with Stouffer p < 0.05 across "
                "3 encoder seeds AND end-to-end hybrid macro-F1 at the paper budget "
                "exceeds encoder-only (0.618) by more than the seed std."
            ),
        },
        "caveats": CAVEATS,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(out, indent=2))
    with OUT_CSV.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(all_rows[0].keys()))
        w.writeheader()
        w.writerows(all_rows)
    print(f"\nwrote {OUT_JSON}\nwrote {OUT_CSV}")


# --------------------------------------------------------------------------
# Pre-existing 4B caches that are the regression anchors for each task. They
# were produced by the original scripts, not by this one.
LEGACY_4B_CACHE = {
    "goemotions": CACHE_ROOT / "ladder/legacy_4b/goemotions_v6_s42.json",
    "ed": CACHE_ROOT / "ladder/legacy_4b/ed_v6_s42.json",
    "agnews": agnews_artifact("llm_zs_agnews_qwen35-4b_n2000_s42.json"),
}


def standalone_report(task_name: str, variant: str) -> None:
    """Standalone metrics per rung for one task, plus the 4B regression anchor."""
    task = TASKS[task_name]
    rows: List[Dict] = []
    for slug in LADDER_ORDER:
        spec = LADDER[slug]
        path = spec.resolved_cache_path(task_name, variant)
        if slug == "qwen3.5-4b" and not path.exists():
            legacy = LEGACY_4B_CACHE.get(task_name)
            if legacy and legacy.exists() and variant == "v6":
                path = legacy
        if not path.exists():
            continue
        d = json.loads(path.read_text())
        preds, gold = d["predictions"], d["gold_labels"]
        scored = [l for l in task.labels if l in set(gold)]
        dist = {
            l: round(sum(p == l for p in preds) / len(preds), 4) for l in task.labels
        }
        gdist = {
            l: round(sum(g == l for g in gold) / len(gold), 4) for l in task.labels
        }
        rows.append(
            {
                "slug": slug,
                "label": spec.label,
                "params_total_b": spec.params_total_b,
                "n": len(preds),
                "macro_f1": round(
                    float(f1_score(gold, preds, labels=scored, average="macro")), 6
                ),
                "accuracy": round(float(accuracy_score(gold, preds)), 6),
                "per_class_f1": {
                    l: round(float(v), 4)
                    for l, v in zip(
                        scored, f1_score(gold, preds, labels=scored, average=None)
                    )
                },
                "pred_distribution": dist,
                "gold_distribution": gdist,
                "off_taxonomy_pred_rate": round(
                    sum(p not in set(gold) for p in preds) / len(preds), 4
                ),
                "parse_failure_rate": d.get("parse_failure_rate"),
                "cost_usd": (d.get("api_meta") or {}).get("cost_usd"),
                "source": relpath(path),
            }
        )
    if not rows:
        raise SystemExit(f"no cached rungs for task={task_name} variant={variant}")

    ref = REGRESSION_4B.get((task_name, variant))
    print(f"\n=== {task_name} / {variant} ===")
    for r in rows:
        flag = ""
        if ref is not None and r["slug"] == "qwen3.5-4b":
            flag = " REGRESSION-OK" if abs(r["macro_f1"] - ref) < 5e-4 else " MISMATCH"
        print(
            f"{r['label']:20} n={r['n']:5} macroF1={r['macro_f1']:.4f} "
            f"acc={r['accuracy']:.4f} off_taxonomy={r['off_taxonomy_pred_rate']:.3f}{flag}"
        )

    out = REPO / f"data/results/rebuttal_ladder_{task_name}_{variant}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        json.dumps(
            {
                "task": task_name,
                "prompt_variant": variant,
                "regression_anchor_4b": ref,
                "per_rung": rows,
                "caveats": CAVEATS,
            },
            indent=2,
        )
    )
    print(f"wrote {out}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="stage", required=True)

    pr = sub.add_parser("run", help="query one rung over one task's test split")
    pr.add_argument("--model", required=True, choices=sorted(LADDER))
    pr.add_argument("--task", default="goemotions", choices=sorted(TASKS))
    pr.add_argument("--prompt-variant", default="v6", choices=("v6", "taxonomy"))
    pr.add_argument("--limit", type=int, default=None, help="smoke test on N examples")
    pr.add_argument("--concurrency", type=int, default=8)
    pr.add_argument("--base-url", default=DEFAULT_BASE_URL)
    pr.add_argument("--max-spend-usd", type=float, default=None)
    pr.add_argument("--dry-run", action="store_true")

    pa = sub.add_parser(
        "analyze", help="GoEmotions slice stats + hybrid F1 for cached rungs"
    )
    pa.add_argument("--model", action="append", default=[], choices=sorted(LADDER))
    pa.add_argument("--all", action="store_true")

    ps = sub.add_parser(
        "standalone", help="standalone metrics for one task (no gate needed)"
    )
    ps.add_argument("--task", required=True, choices=sorted(TASKS))
    ps.add_argument("--prompt-variant", default="v6", choices=("v6", "taxonomy"))

    args = p.parse_args()
    if args.stage == "run":
        run_rung(
            args.model,
            args.limit,
            args.concurrency,
            args.base_url,
            args.max_spend_usd,
            args.dry_run,
            args.task,
            args.prompt_variant,
        )
    elif args.stage == "standalone":
        standalone_report(args.task, args.prompt_variant)
    else:
        slugs = list(LADDER) if args.all else args.model
        if not slugs:
            raise SystemExit("pass --model SLUG (repeatable) or --all")
        slugs = [s for s in LADDER_ORDER + ["gemma3-4b"] if s in set(slugs)]
        available = [
            s
            for s in slugs
            if LADDER[s].verifier_key is not None
            or LADDER[s].resolved_cache_path().exists()
        ]
        skipped = sorted(set(slugs) - set(available))
        if skipped:
            print(f"skipping (not run yet): {', '.join(skipped)}")
        if not available:
            raise SystemExit("no cached rungs to analyse")
        analyze(available)


if __name__ == "__main__":
    main()
