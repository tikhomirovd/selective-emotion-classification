"""
Measured wall-clock latency for every system in Table 1.
Produces the paper's "Measured Deployment Latency" appendix.

The search optimises an abstract cost proxy — encoder-forward equivalents.
This script replaces the proxy with measurements taken on the same machine
that produced the paper results (Apple Silicon, MPS for encoders, Ollama for
LLMs):

NOTE: unlike every other analysis here, this one times a live model and so
its numbers depend on the hardware it runs on. It is deliberately excluded
from the offline reproduction set; re-running it on different hardware will
and should produce different absolute latencies.

  - encoder: fresh timing of RoBERTa-base forward passes (bs=1 median and
    bs=32 amortized) over 500 GoEmotions test examples;
  - LLM verifiers: per-sample timing recorded in the cached diploma_agents
    run files at generation time.

Unit note: the e01/e25/e26/e27/e28 runners recorded avg_time_per_sample_s in
*milliseconds* despite the field name (e01: 739.79 for a ~0.74 s qwen call);
the e05 LoRA eval recorded genuine seconds. We normalise with an explicit
rule (value > 100 -> divide by 1000) and record which rule fired per file.

Output: data/results/measured_latency.{json,csv}

Usage:
    uv run python scripts/measured_latency.py
"""

from __future__ import annotations

import csv
import json
import time
from typing import Dict, List

import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from selective_routing.agents.cached_verifier import VERIFIER_CACHE_SPEC
from selective_routing.data_utils import DatasetWrapper
from selective_routing.paths import REPO_ROOT, ladder_cache, relpath
from selective_routing.paths import REPO_ROOT as REPO

DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"
MAX_LEN = 128
N_TIMING = 500
OUT_JSON = REPO / "data/results/measured_latency.json"
OUT_CSV = REPO / "data/results/measured_latency.csv"


def _normalise_seconds(value: float) -> tuple[float, str]:
    """Return (seconds, rule). Values > 100 are ms mislabelled as seconds."""
    if value > 100:
        return value / 1000.0, "divided_by_1000 (field was ms)"
    return value, "taken_as_seconds"


def collect_llm_timings() -> List[Dict]:
    rows: List[Dict] = []
    for vt, spec in VERIFIER_CACHE_SPEC.items():
        entry = spec.get("goemotions")
        if entry is None:
            continue
        path = REPO_ROOT / entry["path"]
        data = json.loads(path.read_text())
        n = len(data["predictions"])
        raw_avg = float(data.get("avg_time_per_sample_s", 0.0))
        avg_s, rule = _normalise_seconds(raw_avg)
        raw_total = data.get("total_time_s")
        wall_s = None
        if raw_total is not None:
            total_s, _ = _normalise_seconds(float(raw_total) / max(n, 1))
            wall_s = total_s
        rows.append(
            {
                "system": vt,
                "latency_s_per_sample": round(avg_s, 4),
                "wall_s_per_sample": round(wall_s, 4) if wall_s is not None else None,
                "calls_per_sample": entry["calls_per_sample"],
                "n_samples": n,
                "source": relpath(path),
                "unit_rule": rule,
                "raw_avg_time_field": raw_avg,
            }
        )
    # Second LLM family (Gemma), if its cache is present
    gemma = ladder_cache("gemma3_4b_ge_v6_n5427_s42.json")
    if gemma.exists():
        data = json.loads(gemma.read_text())
        rows.append(
            {
                "system": "llm_zs_gemma3_4b",
                "latency_s_per_sample": data["avg_time_per_sample_s"],
                "wall_s_per_sample": data.get("wall_s_per_sample"),
                "calls_per_sample": 1.0,
                "n_samples": data["config"]["n_samples"],
                "source": relpath(gemma),
                "unit_rule": "taken_as_seconds",
                "raw_avg_time_field": data["avg_time_per_sample_s"],
            }
        )
    return rows


def time_encoder() -> Dict:
    ckpt_dir = REPO / "experiments/multiseed/seed42/single_model_roberta"
    ckpt = sorted(ckpt_dir.glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[-1]))[-1]
    tokenizer = AutoTokenizer.from_pretrained("roberta-base")
    model = (
        AutoModelForSequenceClassification.from_pretrained(
            str(ckpt), num_labels=7, ignore_mismatched_sizes=True
        )
        .to(DEVICE)
        .eval()
    )
    wrapper = DatasetWrapper("goemotions", split="test", target_taxonomy="ekman")
    texts = [wrapper[i].text for i in range(N_TIMING)]

    def sync():
        if DEVICE == "mps":
            torch.mps.synchronize()

    # warm-up
    with torch.no_grad():
        for t in texts[:20]:
            enc = tokenizer(
                t, max_length=MAX_LEN, padding="max_length", truncation=True, return_tensors="pt"
            )
            model(
                input_ids=enc["input_ids"].to(DEVICE),
                attention_mask=enc["attention_mask"].to(DEVICE),
            )
        sync()

    # bs=1
    per_call = []
    with torch.no_grad():
        for t in texts:
            enc = tokenizer(
                t, max_length=MAX_LEN, padding="max_length", truncation=True, return_tensors="pt"
            )
            sync()
            t0 = time.perf_counter()
            model(
                input_ids=enc["input_ids"].to(DEVICE),
                attention_mask=enc["attention_mask"].to(DEVICE),
            )
            sync()
            per_call.append(time.perf_counter() - t0)

    # bs=32 amortized
    bs = 32
    sync()
    t0 = time.perf_counter()
    with torch.no_grad():
        for i in range(0, N_TIMING, bs):
            chunk = texts[i : i + bs]
            enc = tokenizer(
                chunk,
                max_length=MAX_LEN,
                padding="max_length",
                truncation=True,
                return_tensors="pt",
            )
            model(
                input_ids=enc["input_ids"].to(DEVICE),
                attention_mask=enc["attention_mask"].to(DEVICE),
            )
    sync()
    batched_total = time.perf_counter() - t0

    return {
        "system": "encoder_roberta_base",
        "device": DEVICE,
        "n_timed": N_TIMING,
        "bs1_median_s": round(float(np.median(per_call)), 5),
        "bs1_mean_s": round(float(np.mean(per_call)), 5),
        "bs32_amortized_s_per_sample": round(batched_total / N_TIMING, 5),
        "checkpoint": str(ckpt.relative_to(REPO)),
    }


def main() -> None:
    enc = time_encoder()
    print(json.dumps(enc, indent=2))
    llm_rows = collect_llm_timings()

    ref = enc["bs1_median_s"]
    table: List[Dict] = [
        {
            "system": "encoder_roberta_base (bs=1)",
            "latency_s_per_sample": enc["bs1_median_s"],
            "wall_s_per_sample": enc["bs32_amortized_s_per_sample"],
            "calls_per_sample": 1.0,
            "ratio_to_encoder_bs1": 1.0,
            "source": "measured now",
        }
    ]
    for r in llm_rows:
        table.append(
            {
                "system": r["system"],
                "latency_s_per_sample": r["latency_s_per_sample"],
                "wall_s_per_sample": r["wall_s_per_sample"],
                "calls_per_sample": r["calls_per_sample"],
                "ratio_to_encoder_bs1": round(r["latency_s_per_sample"] / ref, 1),
                "source": r["source"],
            }
        )

    OUT_JSON.write_text(
        json.dumps(
            {
                "encoder_timing": enc,
                "llm_timings_raw": llm_rows,
                "table": table,
            },
            indent=2,
        )
    )
    with OUT_CSV.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(table[0].keys()), lineterminator="\n")
        w.writeheader()
        w.writerows(table)
    print(f"\nwrote {OUT_JSON}\nwrote {OUT_CSV}\n")
    for row in table:
        print(
            f"  {row['system']:32s} {row['latency_s_per_sample']!s:>10} s/ex "
            f"ratio={row['ratio_to_encoder_bs1']}"
        )


if __name__ == "__main__":
    main()
