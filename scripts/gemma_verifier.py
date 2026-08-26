"""
A second LLM family (Gemma3-4B) as zero-shot verifier on GoEmotions.
Feeds the paper's "Verifier Family and Scale" appendix.

Rules out the reading that the result is a Qwen quirk. Replicates the same
zero-shot protocol that produced the cached Qwen3.5-4B predictions —
verbalizer v6, greedy decoding — with google/gemma3-4b via a local Ollama
server. The prompt and the label parser live in selective_routing.prompts and
are shared with every other rung, so the protocol cannot drift between
families.

Outputs:
  experiments/rebuttal_cache/gemma3_4b_ge_v6_n5427_s42.json  (e01 schema,
      loadable by selective_routing.agents.cached_verifier.load_cached_verifier
      via a root override)
  data/results/gemma_zs.json  (standalone F1 + per-seed
      rejected-slice delta / McNemar / Stouffer vs the encoder)

Usage:
    uv run python scripts/gemma_verifier.py                # full test
    uv run python scripts/gemma_verifier.py --limit 50    # smoke test
    uv run python scripts/gemma_verifier.py --analyze-only
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List

import numpy as np
from sklearn.metrics import accuracy_score, f1_score

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from selective_routing.agents.label_mapper import EKMAN_LABELS
from selective_routing.data_utils import DatasetWrapper
from selective_routing.paths import EXPERIMENTS_ROOT, ladder_cache
from rejected_slice_stats import (
    _exact_mcnemar,
    _paired_bootstrap_ci,
    _per_seed_rejected,
    _stouffer_combine,
)

MODEL = "gemma3:4b"
CACHE_NAME = "gemma3_4b_ge_v6_n5427_s42.json"
CACHE_PATH = ladder_cache(CACHE_NAME)          # read: experiments/ then data/cache/
WRITE_PATH = EXPERIMENTS_ROOT / "rebuttal_cache" / CACHE_NAME
JSONL_PATH = EXPERIMENTS_ROOT / "rebuttal_cache" / "gemma3_4b_ge_v6_raw.jsonl"
OUT_JSON = REPO / "data/results/gemma_zs.json"

# --- copied from diploma_agents/src/prompts/verbalizers.py (v6, n_shot=0) ---
SYSTEM_PROMPT_E01 = (
    "You are an expert emotion classifier. "
    "Classify the speaker or writer’s primary emotion into exactly one of the provided categories. "
    "Respond with ONLY the canonical English emotion label token "
    f"({', '.join(EKMAN_LABELS)}), nothing else — no explanation, no punctuation, no extra words."
)
V6_CATEGORIES = " | ".join([
    "anger \U0001F620", "disgust \U0001F922", "fear \U0001F628",
    "joy \U0001F60A", "sadness \U0001F622", "surprise \U0001F632",
    "neutral \U0001F610",
])


def build_user_prompt(text: str) -> str:
    return f"Categories: {V6_CATEGORIES}\n\nText: {text}\nEmotion:"


# --- copied from diploma_agents/src/llm/emotion_llm.py (ge mode, no RU hints
#     needed for GE but kept for parity) --------------------------------------
def parse_ekman_response(response_text: str) -> str:
    text = re.sub(r"<think>.*?</think>", "", response_text, flags=re.DOTALL)
    cleaned = text.strip().lower()
    first_tok = cleaned.split()[0] if cleaned else ""
    for lbl in EKMAN_LABELS:
        if cleaned == lbl or first_tok == lbl:
            return lbl
    for lbl in EKMAN_LABELS:
        if lbl in cleaned:
            return lbl
    return "neutral"


def ollama_chat(
    model: str,
    system: str,
    user: str,
    *,
    temperature: float = 0.0,
    num_predict: int = 32,
    timeout: float = 120.0,
) -> str:
    """Single-turn chat via Ollama native /api/chat.

    Unlike the qwen runs, the payload carries no "think" key — gemma3
    rejects thinking options.
    """
    host = os.environ.get("OLLAMA_HOST", "http://localhost:11434").rstrip("/")
    url = f"{host}/api/chat"
    payload = json.dumps({
        "model": model,
        "stream": False,
        "options": {"temperature": temperature, "num_predict": num_predict},
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
    }).encode()
    req = urllib.request.Request(
        url, data=payload, headers={"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        data = json.loads(r.read())
    return (data.get("message", {}) or {}).get("content", "") or ""


def classify_one(idx: int, text: str) -> Dict:
    t0 = time.time()
    last_err = None
    for attempt in range(3):
        try:
            raw = ollama_chat(MODEL, SYSTEM_PROMPT_E01, build_user_prompt(text))
            return {
                "idx": idx,
                "raw": raw,
                "pred": parse_ekman_response(raw),
                "elapsed_s": time.time() - t0,
            }
        except (urllib.error.URLError, OSError, TimeoutError) as e:
            last_err = e
            time.sleep(2.0 * (attempt + 1))
    raise RuntimeError(f"idx {idx}: Ollama failed after 3 attempts: {last_err}")


def run_inference(limit: int | None, concurrency: int) -> None:
    wrapper = DatasetWrapper("goemotions", split="test", target_taxonomy="ekman")
    texts = [s.text for s in wrapper]
    golds = [wrapper.label_names[s.label_idx] for s in wrapper]
    n = len(texts) if limit is None else min(limit, len(texts))

    done: Dict[int, Dict] = {}
    if JSONL_PATH.exists():
        for line in JSONL_PATH.read_text().splitlines():
            if line.strip():
                rec = json.loads(line)
                done[rec["idx"]] = rec
        print(f"resuming: {len(done)} examples already done")

    todo = [i for i in range(n) if i not in done]
    t_start = time.time()
    JSONL_PATH.parent.mkdir(parents=True, exist_ok=True)
    with JSONL_PATH.open("a") as fh, ThreadPoolExecutor(max_workers=concurrency) as ex:
        futures = {ex.submit(classify_one, i, texts[i]): i for i in todo}
        n_done = 0
        for fut in as_completed(futures):
            rec = fut.result()
            done[rec["idx"]] = rec
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            n_done += 1
            if n_done % 200 == 0:
                rate = n_done / (time.time() - t_start)
                eta_min = (len(todo) - n_done) / max(rate, 1e-9) / 60
                print(f"  {n_done}/{len(todo)} new "
                      f"({rate:.1f} ex/s, ETA {eta_min:.0f} min)", flush=True)

    total_wall = time.time() - t_start
    preds = [done[i]["pred"] for i in range(n)]
    elapsed = [done[i]["elapsed_s"] for i in range(n)]
    parse_failures = sum(
        1 for i in range(n)
        if done[i]["pred"] == "neutral"
        and "neutral" not in done[i]["raw"].strip().lower()
    )

    gold_n = golds[:n]
    macro_f1 = f1_score(gold_n, preds, labels=EKMAN_LABELS, average="macro")
    acc = accuracy_score(gold_n, preds)
    per_class = f1_score(gold_n, preds, labels=EKMAN_LABELS, average=None)

    payload = {
        "config": {
            "dataset": "goemotions",
            "verbalizer": "v6",
            "n_samples": n,
            "n_shot": 0,
            "seed": 42,
            "model": MODEL,
            "concurrency": concurrency,
            "note": "second LLM family, zero-shot protocol replica",
        },
        "predictions": preds,
        "gold_labels": gold_n,
        "macro_f1": round(float(macro_f1), 6),
        "accuracy": round(float(acc), 6),
        "per_class_f1": {l: round(float(v), 4) for l, v in zip(EKMAN_LABELS, per_class)},
        "parse_failure_rate": round(parse_failures / n, 4),
        "avg_time_per_sample_s": round(float(np.mean(elapsed)), 4),
        "wall_s_per_sample": round(total_wall / max(len(todo), 1), 4),
        "total_time_s": round(total_wall, 1),
    }
    WRITE_PATH.parent.mkdir(parents=True, exist_ok=True)
    WRITE_PATH.write_text(json.dumps(payload, ensure_ascii=False))
    print(f"wrote {WRITE_PATH}")
    print(f"macro_f1={macro_f1:.4f} acc={acc:.4f} "
          f"parse_failure_rate={parse_failures / n:.4f}")


def analyze() -> None:
    data = json.loads(CACHE_PATH.read_text())
    name_to_idx = {l: i for i, l in enumerate(EKMAN_LABELS)}
    ver_pred = np.array([name_to_idx.get(p, name_to_idx["neutral"])
                         for p in data["predictions"]], dtype=int)
    gold = np.array([name_to_idx[g] for g in data["gold_labels"]], dtype=int)
    n = len(ver_pred)
    if n != 5427:
        print(f"WARNING: cache has n={n} (not the full test split); "
              "rejected-slice stats use the first n examples only")

    per_seed_rows: List[Dict] = []
    deltas, pvals = [], []
    for seed in (42, 43, 44):
        enc_correct, gold_rej, rej_mask = _per_seed_rejected(seed)
        rej_mask = rej_mask[:n]
        enc_correct = enc_correct[: int(rej_mask.sum())]
        ver_rej = ver_pred[rej_mask]
        gold_rej = gold_rej[: len(ver_rej)]
        ver_correct = (ver_rej == gold_rej).astype(int)
        b = int(((enc_correct == 1) & (ver_correct == 0)).sum())
        c = int(((enc_correct == 0) & (ver_correct == 1)).sum())
        p_mc = _exact_mcnemar(b, c)
        delta, lo, hi = _paired_bootstrap_ci(enc_correct, ver_correct)
        per_seed_rows.append({
            "seed": seed,
            "n_rejected": int(rej_mask.sum()),
            "enc_acc": round(float(enc_correct.mean()), 4),
            "ver_acc": round(float(ver_correct.mean()), 4),
            "delta_ver_minus_enc": round(delta, 4),
            "ci95_lo": round(lo, 4), "ci95_hi": round(hi, 4),
            "mcnemar_b": b, "mcnemar_c": c,
            "mcnemar_p_exact": round(p_mc, 6),
        })
        deltas.append(delta)
        pvals.append(p_mc)

    out = {
        "model": data["config"]["model"],
        "standalone_macro_f1": data["macro_f1"],
        "standalone_accuracy": data["accuracy"],
        "parse_failure_rate": data.get("parse_failure_rate"),
        "avg_time_per_sample_s": data.get("avg_time_per_sample_s"),
        "per_seed_rejected_slice": per_seed_rows,
        "mean_delta_ver_minus_enc": round(float(np.mean(deltas)), 4),
        "std_delta": round(float(np.std(deltas, ddof=1)), 4),
        "stouffer_combined_p_two_sided": round(_stouffer_combine(pvals), 6),
    }
    OUT_JSON.write_text(json.dumps(out, indent=2))
    print(f"wrote {OUT_JSON}")
    print(json.dumps(out, indent=2)[:800])


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--concurrency", type=int, default=8)
    p.add_argument("--analyze-only", action="store_true")
    args = p.parse_args()
    if not args.analyze_only:
        run_inference(args.limit, args.concurrency)
    if args.limit is None or args.analyze_only:
        analyze()


if __name__ == "__main__":
    main()
