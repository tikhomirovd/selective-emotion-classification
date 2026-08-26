"""
Alternative escalation gates for the selective router.
Produces the paper's "Alternative Escalation Gates" appendix.

Confidence is one way to decide what to forward, and a sceptical reading of
the main result is that it is simply the wrong one: disagreement estimation,
representation-space novelty or a learned router might forward a genuinely
different subset, one where the verifier does help.

This script re-scores every cached compact-LLM verifier under SIX gates on
the GoEmotions test split, at matched forwarding budgets, with zero new LLM
calls (cached verifier predictions cover the full test split):

  margin            paper's reference gate (temperature-scaled margin)
  ensemble_disagree 3-seed RoBERTa argmax disagreement (tie-break: margin)
  xarch_disagree    RoBERTa-vs-DeBERTa argmax disagreement (tie-break: margin)
  learned_router    logistic regression on validation confidence features
                    predicting encoder error, applied to test
  knn_novelty       mean L2 distance to k=10 nearest train embeddings
  mahalanobis       Mahalanobis distance to nearest class centroid
                    (Ledoit-Wolf covariance on 10k train embeddings)
  oracle            forwards exactly the encoder's errors — the upper bound
                    for ANY escalation strategy

For each (gate, budget, seed, verifier): encoder accuracy on the forwarded
slice, verifier accuracy, delta, paired-bootstrap CI, exact McNemar p;
aggregated across encoder seeds 42/43/44 via Stouffer. Jaccard overlap with
the margin gate's forwarded set shows the subsets genuinely differ.

Inputs: cached encoder logits and embeddings per seed (93 MB, fetched by
scripts/fetch_encoder_cache.py), per-seed test_per_sample.json dumps, the
committed verifier prediction caches, and the Gemma cache when present.

Output: data/results/escalation_gates.{json,csv}

Usage:
    uv run python scripts/escalation_gates.py
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np
from scipy.stats import norm
from sklearn.covariance import LedoitWolf
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.neighbors import NearestNeighbors

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from selective_routing.agents.cached_verifier import load_all_cached_verifiers
from selective_routing.agents.label_mapper import EKMAN_LABELS
from selective_routing.paths import encoder_cache, ladder_cache, run_artifact
from rejected_slice_stats import _exact_mcnemar, _stouffer_combine

SEEDS = (42, 43, 44)
BUDGETS = (0.20, 0.40, 0.60, "paper", 0.80)
KNN_K = 10
N_BOOT = 5000
RNG = np.random.default_rng(20260709)
GEMMA_CACHE = ladder_cache("gemma3_4b_ge_v6_n5427_s42.json")
OUT_JSON = REPO / "data/results/escalation_gates.json"
OUT_CSV = REPO / "data/results/escalation_gates.csv"


def softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - logits.max(axis=1, keepdims=True)
    e = np.exp(shifted)
    return e / e.sum(axis=1, keepdims=True)


def conf_features(probs: np.ndarray) -> np.ndarray:
    """[max_prob, margin, entropy_conf, one-hot argmax] -> (N, 10)."""
    s = np.sort(probs, axis=1)
    maxp = s[:, -1]
    margin = s[:, -1] - s[:, -2]
    ent = -np.sum(probs * np.log(probs + 1e-9), axis=1)
    ent_conf = 1.0 - ent / np.log(probs.shape[1])
    onehot = np.eye(probs.shape[1])[probs.argmax(axis=1)]
    return np.column_stack([maxp, margin, ent_conf, onehot])


class SeedData:
    def __init__(self, seed: int):
        d = encoder_cache(f"seed{seed}")
        if not d.is_dir():
            raise SystemExit(
                f"encoder cache for seed {seed} not found at {d}.\n"
                "These logit and embedding dumps are 93 MB and ship as a release "
                "asset rather than in the repository. Fetch them with:\n"
                "    uv run python scripts/fetch_encoder_cache.py"
            )
        meta = json.loads((d / "meta.json").read_text())
        self.seed = seed
        self.T = meta["temperature"]
        self.test_logits = np.load(d / "test_logits.npy")
        self.test_labels = np.load(d / "test_labels.npy")
        self.val_logits = np.load(d / "val_logits.npy")
        self.val_labels = np.load(d / "val_labels.npy")
        self.test_embeds = np.load(d / "test_embeds.npy").astype(np.float32)
        self.train_embeds = np.load(d / "train10k_embeds.npy").astype(np.float32)
        self.train_labels = np.load(d / "train10k_labels.npy")

        self.probs_test = softmax(self.test_logits / self.T)
        self.probs_val = softmax(self.val_logits / self.T)
        self.enc_pred = self.probs_test.argmax(axis=1)
        self.enc_correct = (self.enc_pred == self.test_labels).astype(np.int8)
        s = np.sort(self.probs_test, axis=1)
        self.margin = s[:, -1] - s[:, -2]

        dump = json.loads(
            run_artifact(f"multiseed/seed{seed}_llm_all/test_per_sample.json").read_text()
        )
        self.paper_rejected = ~np.asarray(dump["accepted_mask"], dtype=bool)
        assert (np.asarray(dump["preds"]) == self.enc_pred).all()

        deb = json.loads(
            run_artifact(f"multiseed_deberta/seed{seed}/test_per_sample.json").read_text()
        )
        self.deberta_pred = np.asarray(deb["preds"], dtype=int)
        assert len(self.deberta_pred) == len(self.enc_pred)

    @property
    def n(self) -> int:
        return len(self.test_labels)


def build_rankings(sd: SeedData, all_seed_preds: np.ndarray, gate_meta: Dict) -> Dict[str, np.ndarray]:
    """Return gate -> array of example indices, highest forwarding priority first."""
    n = sd.n
    rankings: Dict[str, np.ndarray] = {}

    rankings["margin"] = np.argsort(sd.margin, kind="stable")

    # 3-seed ensemble disagreement level: 0 = unanimous, 1 = 2-1, 2 = all differ
    votes = all_seed_preds  # (3, N)
    agree_max = np.array([
        np.bincount(votes[:, i], minlength=len(EKMAN_LABELS)).max()
        for i in range(n)
    ])
    level = votes.shape[0] - agree_max
    rankings["ensemble_disagree"] = np.lexsort((sd.margin, -level))
    gate_meta.setdefault("ensemble_disagree_natural_rate", round(float((level > 0).mean()), 4))

    xlevel = (sd.enc_pred != sd.deberta_pred).astype(int)
    rankings["xarch_disagree"] = np.lexsort((sd.margin, -xlevel))
    gate_meta.setdefault(f"xarch_disagree_natural_rate_seed{sd.seed}", round(float(xlevel.mean()), 4))

    # learned router
    Xv = conf_features(sd.probs_val)
    yv = (sd.probs_val.argmax(axis=1) != sd.val_labels).astype(int)
    lr = LogisticRegression(max_iter=1000, class_weight="balanced").fit(Xv, yv)
    p_err = lr.predict_proba(conf_features(sd.probs_test))[:, 1]
    rankings["learned_router"] = np.argsort(-p_err, kind="stable")
    gate_meta.setdefault("learned_router_auc", {})[str(sd.seed)] = {
        "val_auc": round(float(roc_auc_score(yv, lr.predict_proba(Xv)[:, 1])), 4),
        "test_auc": round(float(roc_auc_score(1 - sd.enc_correct, p_err)), 4),
    }

    # kNN novelty in embedding space
    tr = sd.train_embeds / np.linalg.norm(sd.train_embeds, axis=1, keepdims=True)
    te = sd.test_embeds / np.linalg.norm(sd.test_embeds, axis=1, keepdims=True)
    nn = NearestNeighbors(n_neighbors=KNN_K).fit(tr)
    dist, _ = nn.kneighbors(te)
    knn_score = dist.mean(axis=1)
    rankings["knn_novelty"] = np.argsort(-knn_score, kind="stable")
    sd.knn_score = knn_score  # reused by E2

    # Mahalanobis to nearest class centroid
    lw = LedoitWolf().fit(sd.train_embeds)
    prec = lw.precision_
    md = np.full(n, np.inf)
    for c in range(len(EKMAN_LABELS)):
        mask = sd.train_labels == c
        if mask.sum() == 0:
            continue
        mu = sd.train_embeds[mask].mean(axis=0)
        diff = sd.test_embeds - mu
        d2 = np.einsum("ij,jk,ik->i", diff, prec, diff)
        md = np.minimum(md, d2)
    rankings["mahalanobis"] = np.argsort(-md, kind="stable")

    # oracle: encoder errors first (lowest margin among errors first)
    err = 1 - sd.enc_correct
    rankings["oracle"] = np.lexsort((sd.margin, -err))

    return rankings


def load_gemma_verifier():
    if not GEMMA_CACHE.exists():
        return None
    data = json.loads(GEMMA_CACHE.read_text())
    if data["config"]["n_samples"] != 5427:
        print(f"gemma cache incomplete (n={data['config']['n_samples']}) — skipping")
        return None
    name_to_idx = {l: i for i, l in enumerate(EKMAN_LABELS)}
    pred_idx = np.array(
        [name_to_idx.get(p, name_to_idx["neutral"]) for p in data["predictions"]],
        dtype=np.int64,
    )
    return pred_idx


def main() -> None:
    verifiers = load_all_cached_verifiers("goemotions")
    ver_preds: Dict[str, np.ndarray] = {vt: cv.pred_idx for vt, cv in verifiers.items()}
    gemma = load_gemma_verifier()
    if gemma is not None:
        ver_preds["llm_zs_gemma3_4b"] = gemma
    print(f"verifiers: {sorted(ver_preds)}")

    seed_data = {s: SeedData(s) for s in SEEDS}
    all_seed_preds = np.stack([seed_data[s].enc_pred for s in SEEDS])

    # sanity: verifier gold == our gold
    labels42 = seed_data[42].test_labels
    for vt, cv in verifiers.items():
        assert (cv.gold_idx == labels42).all(), f"{vt}: gold mismatch"

    gate_meta: Dict = {"knn_k": KNN_K, "n_boot": N_BOOT}
    gate_meta["encoder_full_macro_f1_per_seed"] = {
        str(s): round(float(f1_score(
            seed_data[s].test_labels, seed_data[s].enc_pred, average="macro")), 4)
        for s in SEEDS
    }
    rankings = {
        s: build_rankings(seed_data[s], all_seed_preds, gate_meta) for s in SEEDS
    }
    gates = list(rankings[42].keys())

    rows: List[Dict] = []
    for seed in SEEDS:
        sd = seed_data[seed]
        n = sd.n
        r_paper = float(sd.paper_rejected.mean())
        for budget in BUDGETS:
            b_frac = r_paper if budget == "paper" else float(budget)
            b_label = "paper" if budget == "paper" else f"{budget:.2f}"
            n_fwd = int(round(b_frac * n))
            margin_set = set(rankings[seed]["margin"][:n_fwd].tolist())

            for gate in gates:
                fwd_idx = rankings[seed][gate][:n_fwd]
                fwd_set = set(fwd_idx.tolist())
                jac_margin = len(fwd_set & margin_set) / len(fwd_set | margin_set)
                jac_paper = None
                if budget == "paper":
                    paper_set = set(np.where(sd.paper_rejected)[0].tolist())
                    jac_paper = round(
                        len(fwd_set & paper_set) / len(fwd_set | paper_set), 4
                    )

                enc_c = sd.enc_correct[fwd_idx].astype(np.float32)
                boot_idx = RNG.integers(0, n_fwd, size=(N_BOOT, n_fwd), dtype=np.int32)
                enc_boot = enc_c[boot_idx].mean(axis=1)

                # per-seed second-encoder verifier (DeBERTa-v3-base, ~1.2x cost)
                seed_ver_preds = dict(ver_preds)
                seed_ver_preds["second_encoder_deberta"] = sd.deberta_pred

                for vt, vp in sorted(seed_ver_preds.items()):
                    ver_c = (vp[fwd_idx] == sd.test_labels[fwd_idx]).astype(np.float32)
                    delta = float(ver_c.mean() - enc_c.mean())
                    d_boot = ver_c[boot_idx].mean(axis=1) - enc_boot
                    lo, hi = np.quantile(d_boot, [0.025, 0.975])
                    b_disc = int(((enc_c == 1) & (ver_c == 0)).sum())
                    c_disc = int(((enc_c == 0) & (ver_c == 1)).sum())
                    hybrid = sd.enc_pred.copy()
                    hybrid[fwd_idx] = vp[fwd_idx]
                    hybrid_f1 = f1_score(sd.test_labels, hybrid, average="macro")
                    rows.append({
                        "gate": gate,
                        "budget": b_label,
                        "budget_frac": round(b_frac, 4),
                        "seed": seed,
                        "n_fwd": n_fwd,
                        "jaccard_vs_margin": round(jac_margin, 4),
                        "jaccard_vs_paper_mask": jac_paper,
                        "verifier": vt,
                        "enc_acc": round(float(enc_c.mean()), 4),
                        "ver_acc": round(float(ver_c.mean()), 4),
                        "delta": round(delta, 4),
                        "ci95_lo": round(float(lo), 4),
                        "ci95_hi": round(float(hi), 4),
                        "mcnemar_b": b_disc,
                        "mcnemar_c": c_disc,
                        "p_exact": float(_exact_mcnemar(b_disc, c_disc)),
                        "hybrid_full_macro_f1": round(float(hybrid_f1), 4),
                    })
        print(f"seed {seed} done")

    # aggregate across seeds
    all_ver_names = sorted(set(ver_preds) | {"second_encoder_deberta"})
    agg: List[Dict] = []
    for gate in gates:
        for budget in BUDGETS:
            b_label = "paper" if budget == "paper" else f"{budget:.2f}"
            for vt in all_ver_names:
                cell = [r for r in rows
                        if r["gate"] == gate and r["budget"] == b_label
                        and r["verifier"] == vt]
                deltas = [r["delta"] for r in cell]
                pvals = [max(r["p_exact"], 1e-300) for r in cell]
                agg.append({
                    "gate": gate,
                    "budget": b_label,
                    "verifier": vt,
                    "mean_enc_acc": round(float(np.mean([r["enc_acc"] for r in cell])), 4),
                    "mean_ver_acc": round(float(np.mean([r["ver_acc"] for r in cell])), 4),
                    "mean_delta": round(float(np.mean(deltas)), 4),
                    "std_delta": round(float(np.std(deltas, ddof=1)), 4),
                    "mean_jaccard_vs_margin": round(
                        float(np.mean([r["jaccard_vs_margin"] for r in cell])), 4),
                    "stouffer_p": float(_stouffer_combine(pvals)),
                    "mean_hybrid_full_f1": round(
                        float(np.mean([r["hybrid_full_macro_f1"] for r in cell])), 4),
                })

    # headline summary at the paper budget
    summary: List[Dict] = []
    for gate in gates:
        cell = [a for a in agg if a["gate"] == gate and a["budget"] == "paper"]
        best = max(cell, key=lambda a: a["mean_delta"])
        lora = next(a for a in cell if a["verifier"] == "llm_lora")
        zs = next(a for a in cell if a["verifier"] == "llm_zs")
        summary.append({
            "gate": gate,
            "mean_jaccard_vs_margin": cell[0]["mean_jaccard_vs_margin"],
            "mean_enc_acc_on_slice": cell[0]["mean_enc_acc"],
            "lora_delta": lora["mean_delta"], "lora_p": round(lora["stouffer_p"], 4),
            "lora_hybrid_full_f1": lora["mean_hybrid_full_f1"],
            "zs_delta": zs["mean_delta"], "zs_p": round(zs["stouffer_p"], 4),
            "best_verifier": best["verifier"],
            "best_delta": best["mean_delta"],
            "best_p": round(best["stouffer_p"], 4),
        })

    OUT_JSON.write_text(json.dumps({
        "per_cell_rows": rows,
        "aggregated": agg,
        "summary_at_paper_budget": summary,
        "gate_meta": gate_meta,
        "config": {"seeds": list(SEEDS), "budgets": [str(b) for b in BUDGETS],
                   "n_boot": N_BOOT, "knn_k": KNN_K},
    }, indent=2))
    with OUT_CSV.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {OUT_JSON}\nwrote {OUT_CSV}")

    print("\n=== Summary at paper budget (mean over 3 seeds) ===")
    for s in summary:
        print(f"  {s['gate']:18s} J={s['mean_jaccard_vs_margin']:.2f} "
              f"enc={s['mean_enc_acc_on_slice']:.3f} "
              f"lora d={s['lora_delta']:+.4f} (p={s['lora_p']}) "
              f"best={s['best_verifier']} d={s['best_delta']:+.4f} (p={s['best_p']})")


if __name__ == "__main__":
    main()
