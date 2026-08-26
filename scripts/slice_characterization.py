"""
What characterizes the forwarded (rejected) slice?
Produces the paper's "Characterizing the Forwarded Slice" appendix.

The selection-effect explanation stays plausible rather than demonstrated
until we can say what the forwarded examples actually are: ambiguous
emotions, annotation noise, minority classes, or distributional outliers.

We join the GoEmotions test split to the *raw* GoEmotions release (multiple
raters per example, joined on the example `id`) and measure, per example:

  n_raters          number of raters
  gold_support      fraction of raters whose Ekman-mapped label set contains
                    the (simplified) gold Ekman label
  plurality_frac    largest fraction of raters agreeing on one Ekman label
  full_agreement    plurality_frac == 1.0
  any_very_unclear  >= 1 rater flagged "example very unclear"

and compares the paper's rejected vs accepted slices on annotator agreement
(ambiguity), minority-class share, and embedding-space novelty (kNN distance
from Step 0 caches). Accuracy of encoder / LoRA-Qwen / zero-shot Qwen is
broken down by annotator-agreement bucket — showing whether encoder and
verifier fail on the same genuinely ambiguous examples.

Inputs: HF go_emotions raw + simplified, Step 0 caches, test_per_sample.json,
cached verifier predictions. Output:
  data/results/slice_characterization.{json,csv}

Usage:
    uv run python scripts/slice_characterization.py
"""

from __future__ import annotations

import csv
import json
from collections import defaultdict
from typing import Dict, List

import numpy as np
from scipy.stats import mannwhitneyu
from sklearn.neighbors import NearestNeighbors

from selective_routing.agents.cached_verifier import load_all_cached_verifiers
from selective_routing.agents.label_mapper import EKMAN_LABELS, GOEMOTIONS_TO_EKMAN
from selective_routing.paths import REPO_ROOT as REPO
from selective_routing.paths import encoder_cache, run_artifact

SEEDS = (42, 43, 44)
KNN_K = 10
OUT_JSON = REPO / "data/results/slice_characterization.json"
OUT_CSV = REPO / "data/results/slice_characterization.csv"

GE_EMOTIONS = list(GOEMOTIONS_TO_EKMAN.keys())  # 28 fine-grained columns
MINORITY_EKMAN = {"anger", "disgust", "fear", "sadness", "surprise"}  # non-{joy,neutral}

AGREEMENT_BUCKETS = [
    ("<=0.50", lambda p: p <= 0.50),
    ("0.50-0.75", lambda p: 0.50 < p <= 0.75),
    ("0.75-1.00", lambda p: 0.75 < p < 1.0),
    ("1.00", lambda p: p == 1.0),
]


def build_rater_stats() -> Dict[str, Dict]:
    """id -> {n_raters, plurality_frac, per-label rater-inclusion fractions,
    any_very_unclear} over Ekman-mapped rater label sets."""
    from datasets import load_dataset

    raw = load_dataset("google-research-datasets/go_emotions", "raw")["train"]
    per_id: Dict[str, Dict] = {}
    cols = {c: raw[c] for c in GE_EMOTIONS}
    ids = raw["id"]
    unclear = raw["example_very_unclear"]

    n = len(ids)
    acc: Dict[str, Dict] = defaultdict(
        lambda: {"n_raters": 0, "label_counts": defaultdict(int), "any_unclear": False}
    )
    for i in range(n):
        rec = acc[ids[i]]
        rec["n_raters"] += 1
        if unclear[i]:
            rec["any_unclear"] = True
        ekman_set = {GOEMOTIONS_TO_EKMAN[e] for e in GE_EMOTIONS if cols[e][i] == 1}
        for lbl in ekman_set:
            rec["label_counts"][lbl] += 1

    for id_, rec in acc.items():
        counts = rec["label_counts"]
        n_r = rec["n_raters"]
        plur = max(counts.values()) / n_r if counts else 0.0
        per_id[id_] = {
            "n_raters": n_r,
            "plurality_frac": plur,
            "label_fracs": {k: v / n_r for k, v in counts.items()},
            "any_unclear": rec["any_unclear"],
        }
    return per_id


def load_test_ids() -> List[str]:
    """Replicate DatasetWrapper's parse filter to align ids with test order."""
    from datasets import load_dataset

    simp = load_dataset("google-research-datasets/go_emotions", "simplified")["test"]
    ids = []
    for row in simp:
        if not row["labels"]:
            continue
        ids.append(row["id"])
    return ids


def main() -> None:
    print("building per-example rater stats from raw config...")
    rater = build_rater_stats()
    test_ids = load_test_ids()
    n = len(test_ids)
    assert n == 5427, f"expected 5427 test examples, got {n}"
    joined = sum(1 for i in test_ids if i in rater)
    print(f"join coverage: {joined}/{n}")

    labels = np.load(encoder_cache("seed42/test_labels.npy"))
    gold_names = [EKMAN_LABELS[i] for i in labels]

    gold_support = np.full(n, np.nan)
    plurality = np.full(n, np.nan)
    n_raters = np.full(n, np.nan)
    any_unclear = np.zeros(n, dtype=bool)
    for i, id_ in enumerate(test_ids):
        r = rater.get(id_)
        if r is None:
            continue
        plurality[i] = r["plurality_frac"]
        n_raters[i] = r["n_raters"]
        any_unclear[i] = r["any_unclear"]
        gold_support[i] = r["label_fracs"].get(gold_names[i], 0.0)

    # kNN novelty (seed 42 embeddings; gate scores are near-identical across seeds)
    tr = np.load(encoder_cache("seed42/train10k_embeds.npy")).astype(np.float32)
    te = np.load(encoder_cache("seed42/test_embeds.npy")).astype(np.float32)
    tr /= np.linalg.norm(tr, axis=1, keepdims=True)
    te /= np.linalg.norm(te, axis=1, keepdims=True)
    dist, _ = NearestNeighbors(n_neighbors=KNN_K).fit(tr).kneighbors(te)
    knn_score = dist.mean(axis=1)

    verifiers = load_all_cached_verifiers("goemotions")
    lora_pred = verifiers["llm_lora"].pred_idx
    zs_pred = verifiers["llm_zs"].pred_idx

    per_seed: List[Dict] = []
    bucket_rows: List[Dict] = []
    for seed in SEEDS:
        dump = json.loads(
            run_artifact(f"multiseed/seed{seed}_llm_all/test_per_sample.json").read_text()
        )
        preds = np.asarray(dump["preds"], dtype=int)
        rejected = ~np.asarray(dump["accepted_mask"], dtype=bool)
        accepted = ~rejected
        valid = ~np.isnan(plurality)

        def slice_stats(mask: np.ndarray, valid: np.ndarray = valid) -> Dict:
            m = mask & valid
            gold_m = labels[mask]
            return {
                "n": int(mask.sum()),
                "mean_plurality_frac": round(float(plurality[m].mean()), 4),
                "full_agreement_rate": round(float((plurality[m] == 1.0).mean()), 4),
                "mean_gold_support": round(float(gold_support[m].mean()), 4),
                "any_very_unclear_rate": round(float(any_unclear[m].mean()), 4),
                "minority_class_share": round(
                    float(np.isin(gold_m, [EKMAN_LABELS.index(c) for c in MINORITY_EKMAN]).mean()),
                    4,
                ),
                "mean_knn_novelty": round(float(knn_score[mask].mean()), 4),
            }

        rej_stats = slice_stats(rejected)
        acc_stats = slice_stats(accepted)
        u_plur = mannwhitneyu(plurality[rejected & valid], plurality[accepted & valid])
        u_knn = mannwhitneyu(knn_score[rejected], knn_score[accepted])
        per_seed.append(
            {
                "seed": seed,
                "rejected": rej_stats,
                "accepted": acc_stats,
                "mannwhitney_p_plurality": float(u_plur.pvalue),
                "mannwhitney_p_knn": float(u_knn.pvalue),
            }
        )

        # agreement buckets on the REJECTED slice: encoder vs verifiers
        enc_correct = (preds == labels).astype(int)
        lora_correct = (lora_pred == labels).astype(int)
        zs_correct = (zs_pred == labels).astype(int)
        for bname, cond in AGREEMENT_BUCKETS:
            m = rejected & valid & np.array([cond(p) for p in plurality])
            if m.sum() == 0:
                continue
            bucket_rows.append(
                {
                    "seed": seed,
                    "bucket_plurality": bname,
                    "n": int(m.sum()),
                    "share_of_rejected": round(float(m.sum() / rejected.sum()), 4),
                    "enc_acc": round(float(enc_correct[m].mean()), 4),
                    "lora_acc": round(float(lora_correct[m].mean()), 4),
                    "zs_acc": round(float(zs_correct[m].mean()), 4),
                    "mean_gold_support": round(float(gold_support[m].mean()), 4),
                }
            )

    out = {
        "join_coverage": {"joined": joined, "n_test": n},
        "per_seed_slice_comparison": per_seed,
        "agreement_buckets_on_rejected": bucket_rows,
        "config": {
            "knn_k": KNN_K,
            "minority_classes": sorted(MINORITY_EKMAN),
            "raw_config": "google-research-datasets/go_emotions:raw",
        },
    }
    OUT_JSON.write_text(json.dumps(out, indent=2))
    with OUT_CSV.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(bucket_rows[0].keys()), lineterminator="\n")
        w.writeheader()
        w.writerows(bucket_rows)
    print(f"wrote {OUT_JSON}\nwrote {OUT_CSV}")

    s = per_seed[0]
    print("\nseed 42: rejected vs accepted")
    for k in (
        "mean_plurality_frac",
        "full_agreement_rate",
        "mean_gold_support",
        "any_very_unclear_rate",
        "minority_class_share",
        "mean_knn_novelty",
    ):
        print(f"  {k:24s} {s['rejected'][k]:.4f} vs {s['accepted'][k]:.4f}")
    print("\nagreement buckets (seed 42, rejected slice):")
    for r in bucket_rows:
        if r["seed"] == 42:
            print(
                f"  plurality {r['bucket_plurality']:>9s} n={r['n']:4d} "
                f"enc={r['enc_acc']:.3f} lora={r['lora_acc']:.3f} zs={r['zs_acc']:.3f}"
            )


if __name__ == "__main__":
    main()
