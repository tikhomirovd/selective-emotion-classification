"""
The selection effect on a non-emotion closed-label task (AG News).
Produces the paper's "A Non-Affective Closed-Label Task" appendix.

If the same behaviour appears on another closed-label task, the phenomenon is
methodological rather than a quirk of affect annotation. AG News is the
control: four unambiguous topic classes, no annotator-disagreement problem.

Protocol mirrors the paper's GoEmotions pipeline on AG News (4-class news
topic classification):
  1. fine-tune roberta-base on a stratified 20k train subsample
     (2 epochs, bs=32, lr=2e-5, seeds 42/43/44 — same recipe as the paper);
  2. temperature-scale on a held-out 2k validation subsample;
  3. run zero-shot Qwen3.5-4B (Ollama, greedy, e01-style prompt) on a
     stratified 2k test subsample;
  4. margin-gate budget sweep: encoder vs LLM accuracy on the forwarded
     slice, exact McNemar, hybrid full-test macro-F1.

Splits are frozen once (data/splits/agnews_seed42.json) and shared by
all encoder seeds, so only the fine-tuning randomness varies — exactly the
three-seed protocol used on GoEmotions — and the cached LLM predictions on the
frozen test subsample are reused across seeds. Encoder logits are cached, so
the analysis stage re-runs offline.

Outputs:
  experiments/rebuttal_agnews/            (seed-42 logits, LLM cache)
  experiments/rebuttal_agnews/enc_seed*/  (logits of the additional seeds)
  data/results/agnews_transfer.{json,csv}

Usage:
    uv run python scripts/agnews_transfer.py --stage train --seed 43
    uv run python scripts/agnews_transfer.py --stage llm [--limit 20]
    uv run python scripts/agnews_transfer.py --stage analyze
    uv run python scripts/agnews_transfer.py            # all stages, 3 seeds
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

from selective_routing.paths import EXPERIMENTS_ROOT, agnews_artifact
from conformal_eval import stratified_subsample
from rejected_slice_stats import _exact_mcnemar

SEED = 42                      # split seed: frozen indices and the LLM cache
TRAIN_SEEDS = (42, 43, 44)     # encoder fine-tuning seeds, as on GoEmotions
N_TRAIN, N_VAL, N_TEST = 20_000, 2_000, 2_000
MAX_LEN = 128
MODEL_LLM = "qwen3.5:4b"
AG_LABELS = ["world", "sports", "business", "sci_tech"]

# Live runs write into experiments/; reads fall back to the committed snapshot
# under data/cache/agnews/ so the analysis stage works from a clean clone.
WORK = EXPERIMENTS_ROOT / "rebuttal_agnews"
SPLIT_PATH = REPO / "data/splits/agnews_seed42.json"
LLM_CACHE_NAME = f"llm_zs_agnews_{MODEL_LLM.replace(':', '-').replace('.', '')}_n{N_TEST}_s{SEED}.json"
LLM_CACHE = agnews_artifact(LLM_CACHE_NAME)
LLM_JSONL = WORK / "llm_zs_agnews_raw.jsonl"
OUT_JSON = REPO / "data/results/agnews_transfer.json"
OUT_CSV = REPO / "data/results/agnews_transfer.csv"
BUDGETS = (0.05, 0.10, 0.20, 0.30, 0.50)


def encoder_dir(seed: int) -> Path:
    """Where the logits/temperature of one encoder seed live.

    Seed 42 was produced before the script was made multi-seed and keeps its
    flat layout so its numbers stay byte-identical to the published artifact.
    """
    legacy = agnews_artifact("meta.json")
    if seed == SEED and legacy.exists():
        return legacy.parent
    return agnews_artifact(f"enc_seed{seed}")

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
        "schema": "agnews_split_indices",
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
        from selective_routing.data_utils import EmotionSample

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
def stage_train(seed: int = SEED, keep_checkpoints: bool = False) -> None:
    import shutil

    import torch
    from selective_routing.baselines.single_model import SingleModelBaseline
    from selective_routing.calibration.temperature_scale import TemperatureScaler

    out_dir = encoder_dir(seed)
    if (out_dir / "test_logits.npy").exists():
        print(f"seed {seed}: encoder outputs already cached — skipping train stage")
        return

    split = load_split()
    wr = make_wrappers(split)
    out_dir.mkdir(parents=True, exist_ok=True)

    device = "mps" if torch.backends.mps.is_available() else "cpu"
    baseline = SingleModelBaseline(
        model_name="roberta-base",
        label_names=AG_LABELS,
        mode="encoder",
        max_length=MAX_LEN,
        device=device,
    )
    ckpt_dir = out_dir / f"ckpt_seed{seed}"
    t0 = time.time()
    baseline.train(
        train_wrapper=wr["train"],
        val_wrapper=wr["val"],
        output_dir=str(ckpt_dir),
        n_epochs=2,
        batch_size=32,
        lr=2e-5,
        calibrate=False,
        seed=seed,
    )
    print(f"seed {seed}: training took {(time.time() - t0) / 60:.1f} min")

    val_logits, val_labels = baseline._get_logits(wr["val"])
    test_logits, test_labels = baseline._get_logits(wr["test"])
    scaler = TemperatureScaler().fit(val_logits, val_labels)
    print(f"seed {seed}: temperature T = {scaler.temperature:.4f}")

    np.save(out_dir / "val_logits.npy", val_logits)
    np.save(out_dir / "val_labels.npy", val_labels)
    np.save(out_dir / "test_logits.npy", test_logits)
    np.save(out_dir / "test_labels.npy", test_labels)
    (out_dir / "meta.json").write_text(json.dumps({
        "temperature": float(scaler.temperature),
        "train_minutes": round((time.time() - t0) / 60, 1),
        "n_train": len(wr["train"]), "n_val": len(wr["val"]),
        "n_test": len(wr["test"]), "seed": seed, "split_seed": SEED,
        "model": "roberta-base", "epochs": 2, "batch_size": 32, "lr": 2e-5,
    }, indent=2))

    # HF checkpoints are ~1.4 GB per epoch and are not needed once the logits
    # on the frozen splits are cached.
    if not keep_checkpoints and ckpt_dir.exists():
        shutil.rmtree(ckpt_dir)
        print(f"seed {seed}: removed {ckpt_dir}")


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
    (WORK / LLM_CACHE_NAME).write_text(json.dumps(payload, ensure_ascii=False))
    print(f"wrote {WORK / LLM_CACHE_NAME}")
    print(f"LLM macro_f1={macro:.4f} acc={acc:.4f} parse_failure={fail:.4f}")


# ---------------------------------------------------------------------------
# stage: analyze
# ---------------------------------------------------------------------------
def _load_llm_predictions(test_labels: np.ndarray) -> tuple[np.ndarray, Dict]:
    """Cached zero-shot predictions on the frozen test subsample (seed-independent)."""
    llm = json.loads(agnews_artifact(LLM_CACHE_NAME).read_text())
    name_to_idx = {l: i for i, l in enumerate(AG_LABELS)}
    llm_pred = np.array([name_to_idx[p] for p in llm["predictions"]], dtype=int)
    assert len(llm_pred) == len(test_labels), \
        f"LLM cache n={len(llm_pred)} != test n={len(test_labels)}"
    gold_llm = np.array([name_to_idx[g] for g in llm["gold_labels"]], dtype=int)
    assert (gold_llm == test_labels).all(), "gold labels misaligned"
    return llm_pred, llm


def _analyze_seed(seed: int, llm_pred: np.ndarray | None = None) -> Dict:
    """Margin-gate budget sweep for one encoder seed."""
    from sklearn.metrics import f1_score

    out_dir = encoder_dir(seed)
    T = json.loads((out_dir / "meta.json").read_text())["temperature"]
    test_logits = np.load(out_dir / "test_logits.npy")
    test_labels = np.load(out_dir / "test_labels.npy")
    probs = softmax(test_logits / T)
    enc_pred = probs.argmax(axis=1)
    enc_correct = (enc_pred == test_labels).astype(int)
    s = np.sort(probs, axis=1)
    margin = s[:, -1] - s[:, -2]

    if llm_pred is None:
        llm_pred, _ = _load_llm_predictions(test_labels)
    llm_correct = (llm_pred == test_labels).astype(int)

    n = len(test_labels)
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
            "seed": seed,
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
    return {
        "seed": seed,
        "temperature": T,
        "encoder_full_macro_f1": round(
            float(f1_score(test_labels, enc_pred, average="macro")), 4),
        "encoder_full_accuracy": round(float(enc_correct.mean()), 4),
        "margin_gate_sweep": rows,
    }


def stage_analyze(seeds: tuple[int, ...] = TRAIN_SEEDS) -> None:
    available = [s for s in seeds if (encoder_dir(s) / "test_logits.npy").exists()]
    missing = [s for s in seeds if s not in available]
    if missing:
        print(f"warning: no cached encoder for seeds {missing} — analyzing {available}")
    assert available, "no encoder seeds available; run --stage train first"

    test_labels = np.load(encoder_dir(available[0]) / "test_labels.npy")
    llm_pred, llm = _load_llm_predictions(test_labels)
    per_seed = [_analyze_seed(s, llm_pred) for s in available]

    def agg(values: List[float]) -> Dict[str, float]:
        arr = np.asarray(values, dtype=float)
        return {"mean": round(float(arr.mean()), 4),
                "std": round(float(arr.std(ddof=1)) if len(arr) > 1 else 0.0, 4)}

    aggregated: List[Dict] = []
    for i, b in enumerate(BUDGETS):
        cell = [d["margin_gate_sweep"][i] for d in per_seed]
        aggregated.append({
            "budget": b,
            "n_fwd": cell[0]["n_fwd"],
            "n_seeds": len(cell),
            "enc_acc_on_slice": agg([r["enc_acc_on_slice"] for r in cell]),
            "llm_acc_on_slice": agg([r["llm_acc_on_slice"] for r in cell]),
            "delta": agg([r["delta"] for r in cell]),
            "max_p_exact": max(r["p_exact"] for r in cell),
            "hybrid_full_macro_f1": agg([r["hybrid_full_macro_f1"] for r in cell]),
        })

    seed42 = next((d for d in per_seed if d["seed"] == SEED), per_seed[0])
    out = {
        "dataset": "ag_news",
        "n_test": int(len(test_labels)),
        "seeds": [d["seed"] for d in per_seed],
        "encoder": {
            "model": f"roberta-base (20k subsample, 2 epochs, seeds {available})",
            "full_macro_f1": agg([d["encoder_full_macro_f1"] for d in per_seed]),
            "full_accuracy": agg([d["encoder_full_accuracy"] for d in per_seed]),
            "temperature": agg([d["temperature"] for d in per_seed]),
        },
        "llm": {
            "model": llm["config"]["model"],
            "full_macro_f1": llm["macro_f1"],
            "full_accuracy": llm["accuracy"],
            "parse_failure_rate": llm.get("parse_failure_rate"),
            "avg_time_per_sample_s": llm.get("avg_time_per_sample_s"),
        },
        "aggregated": aggregated,
        "per_seed": per_seed,
        # kept for continuity with the first released version, which reported seed 42
        "margin_gate_sweep": [
            {k: v for k, v in r.items() if k != "seed"}
            for r in seed42["margin_gate_sweep"]
        ],
    }
    OUT_JSON.write_text(json.dumps(out, indent=2))

    csv_rows = [r for d in per_seed for r in d["margin_gate_sweep"]]
    with OUT_CSV.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
        w.writeheader()
        w.writerows(csv_rows)
    print(f"wrote {OUT_JSON}\nwrote {OUT_CSV}")

    enc = out["encoder"]["full_macro_f1"]
    print(f"\nencoder full macro-F1 = {enc['mean']:.4f}+-{enc['std']:.4f} "
          f"({len(per_seed)} seeds), LLM full macro-F1 = {llm['macro_f1']:.4f}")
    for r in aggregated:
        print(f"  B={r['budget']:.2f} enc={r['enc_acc_on_slice']['mean']:.3f} "
              f"llm={r['llm_acc_on_slice']['mean']:.3f} "
              f"d={r['delta']['mean']:+.4f}+-{r['delta']['std']:.4f} "
              f"max_p={r['max_p_exact']:.4g} "
              f"hybridF1={r['hybrid_full_macro_f1']['mean']:.4f}"
              f"+-{r['hybrid_full_macro_f1']['std']:.4f}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--stage", choices=["train", "llm", "analyze", "all"],
                   default="all")
    p.add_argument("--seed", type=int, action="append", default=None,
                   help="encoder seed(s); repeatable. Default: 42 43 44")
    p.add_argument("--keep-checkpoints", action="store_true",
                   help="do not delete HF checkpoints after caching logits")
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--concurrency", type=int, default=8)
    args = p.parse_args()
    seeds = tuple(args.seed) if args.seed else TRAIN_SEEDS
    if args.stage in ("train", "all"):
        for s in seeds:
            stage_train(s, keep_checkpoints=args.keep_checkpoints)
    if args.stage in ("llm", "all"):
        stage_llm(args.limit, args.concurrency)
    if args.stage in ("analyze", "all") and args.limit is None:
        stage_analyze(seeds)


if __name__ == "__main__":
    main()
