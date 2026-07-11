"""
Rebuttal E4 — the selection effect on a non-emotion closed-label task (AG News).

Reviewer gF8J: "Demonstrating similar behaviour in another closed-label
classification task would strengthen the argument that the phenomenon is
methodological rather than domain-specific."

Protocol mirrors the paper's GoEmotions pipeline on AG News (4-class news
topic classification):
  1. fine-tune roberta-base on a stratified 20k train subsample
     (2 epochs, bs=32, lr=2e-5, seed 42 — same recipe as the paper);
  2. temperature-scale on a held-out 2k validation subsample;
  3. run zero-shot Qwen3.5-4B (Ollama, greedy, e01-style prompt) on a
     stratified 2k test subsample;
  4. margin-gate budget sweep: encoder vs LLM accuracy on the forwarded
     slice, exact McNemar, hybrid full-test macro-F1.

All indices are frozen in data/splits/agnews_rebuttal_seed42.json; encoder
logits and LLM predictions are cached so the analysis re-runs offline.

Outputs:
  experiments/rebuttal_agnews/   (checkpoints, logits, LLM cache)
  data/results/rebuttal_new_task_agnews.{json,csv}

Usage:
    uv run python scripts/rebuttal_new_task.py --stage train
    uv run python scripts/rebuttal_new_task.py --stage llm [--limit 20]
    uv run python scripts/rebuttal_new_task.py --stage analyze
    uv run python scripts/rebuttal_new_task.py            # all stages
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List

import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from exp13_conformal_eval import stratified_subsample
from rejected_slice_stats import _exact_mcnemar

SEED = 42
N_TRAIN, N_VAL, N_TEST = 20_000, 2_000, 2_000
MAX_LEN = 128
MODEL_LLM = "qwen3.5:4b"
AG_LABELS = ["world", "sports", "business", "sci_tech"]

WORK = REPO / "experiments/rebuttal_agnews"
SPLIT_PATH = REPO / "data/splits/agnews_rebuttal_seed42.json"
LLM_CACHE = WORK / f"llm_zs_agnews_{MODEL_LLM.replace(':', '-').replace('.', '')}_n{N_TEST}_s{SEED}.json"
LLM_JSONL = WORK / "llm_zs_agnews_raw.jsonl"
OUT_JSON = REPO / "data/results/rebuttal_new_task_agnews.json"
OUT_CSV = REPO / "data/results/rebuttal_new_task_agnews.csv"
BUDGETS = (0.05, 0.10, 0.20, 0.30, 0.50)

SYSTEM_PROMPT = (
    "You are an expert news topic classifier. "
    "Classify the news article into exactly one of the provided categories. "
    "Respond with ONLY the canonical English category token "
    f"({', '.join(AG_LABELS)}), nothing else — no explanation, no punctuation, "
    "no extra words."
)
CATEGORIES_LINE = " | ".join(AG_LABELS)

# free-form output recovery, checked in order after exact/first-token match
SUBSTRING_HINTS = [
    ("sci_tech", "sci_tech"), ("sci/tech", "sci_tech"), ("sci-tech", "sci_tech"),
    ("science", "sci_tech"), ("technolog", "sci_tech"), ("tech", "sci_tech"),
    ("sport", "sports"), ("business", "business"), ("financ", "business"),
    ("econom", "business"), ("world", "world"), ("politic", "world"),
    ("internation", "world"),
]


def softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - logits.max(axis=1, keepdims=True)
    e = np.exp(shifted)
    return e / e.sum(axis=1, keepdims=True)


# ---------------------------------------------------------------------------
# data
# ---------------------------------------------------------------------------
def load_split() -> Dict[str, List[int]]:
    from datasets import load_dataset

    if SPLIT_PATH.exists():
        return json.loads(SPLIT_PATH.read_text())

    ds = load_dataset("fancyzhx/ag_news")
    train_labels = np.array(ds["train"]["label"])
    test_labels = np.array(ds["test"]["label"])

    rng_idx = stratified_subsample(train_labels, N_TRAIN + N_VAL, SEED)
    # carve val out of the joint subsample, stratified
    sub_labels = train_labels[rng_idx]
    val_local = stratified_subsample(sub_labels, N_VAL, SEED + 1)
    val_idx = rng_idx[val_local]
    train_idx = np.array(sorted(set(rng_idx.tolist()) - set(val_idx.tolist())))
    test_idx = stratified_subsample(test_labels, N_TEST, SEED)

    payload = {
        "schema": "agnews_rebuttal_indices",
        "dataset": "fancyzhx/ag_news",
        "seed": SEED,
        "train": [int(i) for i in train_idx],
        "val": [int(i) for i in val_idx],
        "test": [int(i) for i in test_idx],
    }
    SPLIT_PATH.write_text(json.dumps(payload))
    print(f"froze split -> {SPLIT_PATH} "
          f"(train={len(train_idx)}, val={len(val_idx)}, test={len(test_idx)})")
    return payload


class ListWrapper:
    """Minimal DatasetWrapper stand-in for TokenizedDataset/SingleModelBaseline."""

    def __init__(self, texts: List[str], label_idxs: List[int]):
        from automaslite.data_utils import EmotionSample

        self._samples = [
            EmotionSample(text=t, label=AG_LABELS[li], label_idx=int(li),
                          dataset="agnews")
            for t, li in zip(texts, label_idxs)
        ]

    def __len__(self):
        return len(self._samples)

    def __getitem__(self, idx):
        return self._samples[idx]

    def __iter__(self):
        return iter(self._samples)

    @property
    def label_names(self):
        return AG_LABELS


def make_wrappers(split: Dict) -> Dict[str, "ListWrapper"]:
    from datasets import load_dataset

    ds = load_dataset("fancyzhx/ag_news")
    out = {}
    for name, hf_split in (("train", "train"), ("val", "train"), ("test", "test")):
        idx = split[name]
        rows = ds[hf_split].select(idx)
        out[name] = ListWrapper(rows["text"], rows["label"])
    return out


# ---------------------------------------------------------------------------
# stage: train
# ---------------------------------------------------------------------------
def stage_train() -> None:
    import torch
    from automaslite.baselines.single_model import SingleModelBaseline
    from automaslite.calibration.temperature_scale import TemperatureScaler

    if (WORK / "test_logits.npy").exists():
        print("encoder outputs already cached — skipping train stage")
        return

    split = load_split()
    wr = make_wrappers(split)
    WORK.mkdir(parents=True, exist_ok=True)

    device = "mps" if torch.backends.mps.is_available() else "cpu"
    baseline = SingleModelBaseline(
        model_name="roberta-base",
        label_names=AG_LABELS,
        mode="encoder",
        max_length=MAX_LEN,
        device=device,
    )
    t0 = time.time()
    baseline.train(
        train_wrapper=wr["train"],
        val_wrapper=wr["val"],
        output_dir=str(WORK / "seed42"),
        n_epochs=2,
        batch_size=32,
        lr=2e-5,
        calibrate=False,
        seed=SEED,
    )
    print(f"training took {(time.time() - t0) / 60:.1f} min")

    val_logits, val_labels = baseline._get_logits(wr["val"])
    test_logits, test_labels = baseline._get_logits(wr["test"])
    scaler = TemperatureScaler().fit(val_logits, val_labels)
    print(f"temperature T = {scaler.temperature:.4f}")

    np.save(WORK / "val_logits.npy", val_logits)
    np.save(WORK / "val_labels.npy", val_labels)
    np.save(WORK / "test_logits.npy", test_logits)
    np.save(WORK / "test_labels.npy", test_labels)
    (WORK / "meta.json").write_text(json.dumps({
        "temperature": float(scaler.temperature),
        "train_minutes": round((time.time() - t0) / 60, 1),
        "n_train": len(wr["train"]), "n_val": len(wr["val"]),
        "n_test": len(wr["test"]), "seed": SEED,
        "model": "roberta-base", "epochs": 2, "batch_size": 32, "lr": 2e-5,
    }, indent=2))


# ---------------------------------------------------------------------------
# stage: llm
# ---------------------------------------------------------------------------
def parse_topic_response(response_text: str) -> tuple[str, bool]:
    """Return (label, parse_ok)."""
    text = re.sub(r"<think>.*?</think>", "", response_text, flags=re.DOTALL)
    cleaned = text.strip().lower()
    first_tok = cleaned.split()[0] if cleaned else ""
    for lbl in AG_LABELS:
        if cleaned == lbl or first_tok == lbl:
            return lbl, True
    for hint, lbl in SUBSTRING_HINTS:
        if hint in cleaned:
            return lbl, True
    return "world", False


def ollama_chat(model: str, system: str, user: str, *, timeout: float = 120.0) -> str:
    host = os.environ.get("OLLAMA_HOST", "http://localhost:11434").rstrip("/")
    payload = json.dumps({
        "model": model,
        "think": False,
        "stream": False,
        "options": {"temperature": 0.0, "num_predict": 32},
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
    }).encode()
    req = urllib.request.Request(
        f"{host}/api/chat", data=payload,
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        data = json.loads(r.read())
    return (data.get("message", {}) or {}).get("content", "") or ""


def classify_one(idx: int, text: str) -> Dict:
    t0 = time.time()
    user = f"Categories: {CATEGORIES_LINE}\n\nText: {text}\nTopic:"
    last = None
    for attempt in range(3):
        try:
            raw = ollama_chat(MODEL_LLM, SYSTEM_PROMPT, user)
            pred, ok = parse_topic_response(raw)
            return {"idx": idx, "raw": raw, "pred": pred, "parse_ok": ok,
                    "elapsed_s": time.time() - t0}
        except Exception as e:  # noqa: BLE001 — retry any transport error
            last = e
            time.sleep(2.0 * (attempt + 1))
    raise RuntimeError(f"idx {idx}: {last}")


def stage_llm(limit: int | None, concurrency: int) -> None:
    from sklearn.metrics import accuracy_score, f1_score

    split = load_split()
    wr = make_wrappers(split)
    texts = [s.text for s in wr["test"]]
    golds = [s.label for s in wr["test"]]
    n = len(texts) if limit is None else min(limit, len(texts))

    done: Dict[int, Dict] = {}
    if LLM_JSONL.exists():
        for line in LLM_JSONL.read_text().splitlines():
            if line.strip():
                rec = json.loads(line)
                done[rec["idx"]] = rec
        print(f"resuming: {len(done)} already done")

    todo = [i for i in range(n) if i not in done]
    t0 = time.time()
    WORK.mkdir(parents=True, exist_ok=True)
    with LLM_JSONL.open("a") as fh, ThreadPoolExecutor(max_workers=concurrency) as ex:
        futures = {ex.submit(classify_one, i, texts[i]): i for i in todo}
        n_done = 0
        for fut in as_completed(futures):
            rec = fut.result()
            done[rec["idx"]] = rec
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            n_done += 1
            if n_done % 200 == 0:
                rate = n_done / (time.time() - t0)
                print(f"  {n_done}/{len(todo)} ({rate:.1f} ex/s)", flush=True)

    preds = [done[i]["pred"] for i in range(n)]
    gold_n = golds[:n]
    macro = f1_score(gold_n, preds, labels=AG_LABELS, average="macro")
    acc = accuracy_score(gold_n, preds)
    fail = 1 - float(np.mean([done[i]["parse_ok"] for i in range(n)]))
    payload = {
        "config": {"dataset": "ag_news", "n_samples": n, "n_shot": 0,
                   "seed": SEED, "model": MODEL_LLM, "concurrency": concurrency},
        "predictions": preds,
        "gold_labels": gold_n,
        "macro_f1": round(float(macro), 6),
        "accuracy": round(float(acc), 6),
        "parse_failure_rate": round(fail, 4),
        "avg_time_per_sample_s": round(
            float(np.mean([done[i]["elapsed_s"] for i in range(n)])), 4),
        "total_time_s": round(time.time() - t0, 1),
    }
    LLM_CACHE.write_text(json.dumps(payload, ensure_ascii=False))
    print(f"wrote {LLM_CACHE}")
    print(f"LLM macro_f1={macro:.4f} acc={acc:.4f} parse_failure={fail:.4f}")


# ---------------------------------------------------------------------------
# stage: analyze
# ---------------------------------------------------------------------------
def stage_analyze() -> None:
    from sklearn.metrics import f1_score

    meta = json.loads((WORK / "meta.json").read_text())
    T = meta["temperature"]
    test_logits = np.load(WORK / "test_logits.npy")
    test_labels = np.load(WORK / "test_labels.npy")
    probs = softmax(test_logits / T)
    enc_pred = probs.argmax(axis=1)
    enc_correct = (enc_pred == test_labels).astype(int)
    s = np.sort(probs, axis=1)
    margin = s[:, -1] - s[:, -2]

    llm = json.loads(LLM_CACHE.read_text())
    name_to_idx = {l: i for i, l in enumerate(AG_LABELS)}
    llm_pred = np.array([name_to_idx[p] for p in llm["predictions"]], dtype=int)
    n = len(llm_pred)
    assert n == len(test_labels), f"LLM cache n={n} != test n={len(test_labels)}"
    gold_llm = np.array([name_to_idx[g] for g in llm["gold_labels"]], dtype=int)
    assert (gold_llm == test_labels).all(), "gold labels misaligned"
    llm_correct = (llm_pred == test_labels).astype(int)

    enc_f1 = f1_score(test_labels, enc_pred, average="macro")
    llm_f1 = llm["macro_f1"]
    order = np.argsort(margin, kind="stable")

    rows: List[Dict] = []
    for b in BUDGETS:
        n_fwd = int(round(b * n))
        fwd = order[:n_fwd]
        e = enc_correct[fwd]
        v = llm_correct[fwd]
        b_disc = int(((e == 1) & (v == 0)).sum())
        c_disc = int(((e == 0) & (v == 1)).sum())
        hybrid = enc_pred.copy()
        hybrid[fwd] = llm_pred[fwd]
        rows.append({
            "budget": b,
            "n_fwd": n_fwd,
            "enc_acc_on_slice": round(float(e.mean()), 4),
            "llm_acc_on_slice": round(float(v.mean()), 4),
            "delta": round(float(v.mean() - e.mean()), 4),
            "mcnemar_b": b_disc,
            "mcnemar_c": c_disc,
            "p_exact": float(_exact_mcnemar(b_disc, c_disc)),
            "hybrid_full_macro_f1": round(
                float(f1_score(test_labels, hybrid, average="macro")), 4),
        })

    out = {
        "dataset": "ag_news",
        "n_test": int(n),
        "encoder": {
            "model": "roberta-base (20k subsample, 2 epochs, seed 42)",
            "full_macro_f1": round(float(enc_f1), 4),
            "full_accuracy": round(float(enc_correct.mean()), 4),
            "temperature": T,
        },
        "llm": {
            "model": llm["config"]["model"],
            "full_macro_f1": llm_f1,
            "full_accuracy": llm["accuracy"],
            "parse_failure_rate": llm.get("parse_failure_rate"),
            "avg_time_per_sample_s": llm.get("avg_time_per_sample_s"),
        },
        "margin_gate_sweep": rows,
    }
    OUT_JSON.write_text(json.dumps(out, indent=2))
    with OUT_CSV.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {OUT_JSON}\nwrote {OUT_CSV}")
    print(f"\nencoder full macro-F1 = {enc_f1:.4f}, LLM full macro-F1 = {llm_f1:.4f}")
    for r in rows:
        print(f"  B={r['budget']:.2f} enc={r['enc_acc_on_slice']:.3f} "
              f"llm={r['llm_acc_on_slice']:.3f} d={r['delta']:+.4f} "
              f"p={r['p_exact']:.4g} hybridF1={r['hybrid_full_macro_f1']:.4f}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--stage", choices=["train", "llm", "analyze", "all"],
                   default="all")
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--concurrency", type=int, default=8)
    args = p.parse_args()
    if args.stage in ("train", "all"):
        stage_train()
    if args.stage in ("llm", "all"):
        stage_llm(args.limit, args.concurrency)
    if args.stage in ("analyze", "all") and args.limit is None:
        stage_analyze()


if __name__ == "__main__":
    main()
