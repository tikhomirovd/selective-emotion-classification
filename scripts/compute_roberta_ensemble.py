"""
Compute RoBERTa-base ensemble baselines on GoEmotions test from committed
per-sample predictions across seeds 42, 43, 44. Reports both:

  - k=2 consensus subset (seeds 43, 44) -- legacy result, kept for back-compat
  - k=3 majority vote (seeds 42, 43, 44) -- proper ensemble baseline against
    LLM voting/self-consistency at matching k.

Inputs (read-only):
    multiseed/seed{42,43,44}_llm_all/test_per_sample.json
    (encoder-only argmax predictions; verifier_type is None in all three),
    taken from a local experiments/ run if one exists and from the committed
    data/cache/runs/ snapshot otherwise

Output:
    data/results/roberta_ensemble_k2.json   (legacy)
    data/results/roberta_ensemble_k3.json   (new)

k=3 rule: per-example majority vote over three seed argmaxes. Ties (all three
disagree, possible on a 7-class label space) are broken by the lowest seed
prediction (seed-42), a deterministic convention matching prior choices in
this codebase.

Usage:
    uv run python scripts/compute_roberta_ensemble.py
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import numpy as np
from sklearn.metrics import f1_score

from selective_routing.paths import REPO_ROOT as REPO
from selective_routing.paths import run_artifact

K3_SEED_PATHS = {
    seed: run_artifact(f"multiseed/seed{seed}_llm_all/test_per_sample.json")
    for seed in (42, 43, 44)
}
K2_SEED_PATHS = {
    43: REPO / "data/results/multiseed/seed43/test_per_sample.json",
    44: REPO / "data/results/multiseed/seed44/test_per_sample.json",
}
OUT_K2 = REPO / "data/results/roberta_ensemble_k2.json"
OUT_K3 = REPO / "data/results/roberta_ensemble_k3.json"


def _load_preds(paths: dict[int, Path]) -> tuple[dict[int, np.ndarray], np.ndarray]:
    per_seed: dict[int, np.ndarray] = {}
    labels_ref: np.ndarray | None = None
    for s, p in paths.items():
        d = json.loads(p.read_text())
        preds = np.asarray(d["preds"], dtype=int)
        labels = np.asarray(d["labels"], dtype=int)
        if labels_ref is None:
            labels_ref = labels
        elif not np.array_equal(labels_ref, labels):
            raise RuntimeError(f"label mismatch at seed{s}")
        per_seed[s] = preds
        f1 = f1_score(labels, preds, average="macro")
        print(f"  seed{s}: n={len(preds)} macro-F1={f1:.4f}")
    assert labels_ref is not None
    return per_seed, labels_ref


def _majority_vote_k3(
    p42: np.ndarray, p43: np.ndarray, p44: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Per-example majority vote; tie -> seed-42 prediction (deterministic).
    Returns (ensemble_preds, three_way_tie_mask)."""
    n = len(p42)
    out = np.empty(n, dtype=int)
    tie_mask = np.zeros(n, dtype=bool)
    for i in range(n):
        votes = Counter([int(p42[i]), int(p43[i]), int(p44[i])])
        top_label, top_count = votes.most_common(1)[0]
        if top_count >= 2:
            out[i] = top_label
        else:
            # three-way disagreement: deterministic tie-break to seed-42
            out[i] = int(p42[i])
            tie_mask[i] = True
    return out, tie_mask


def _k2_legacy(labels: np.ndarray, p43: np.ndarray, p44: np.ndarray) -> dict:
    agree = p43 == p44
    f1_43 = f1_score(labels, p43, average="macro")
    f1_44 = f1_score(labels, p44, average="macro")
    consensus_f1 = (
        f1_score(labels[agree], p43[agree], average="macro")
        if agree.sum() > 0
        else float("nan")
    )
    return {
        "n": int(len(labels)),
        "n_seeds": 2,
        "seeds": [43, 44],
        "macro_f1_seed43": round(float(f1_43), 4),
        "macro_f1_seed44": round(float(f1_44), 4),
        "macro_f1_mean": round(float((f1_43 + f1_44) / 2), 4),
        "consensus_agreement_rate": round(float(agree.mean()), 4),
        "macro_f1_on_consensus": round(float(consensus_f1), 4),
        "note": (
            "k=2 cannot perform majority vote without arbitrary tie-breaking; "
            "we report (a) per-seed macro-F1 mean and (b) macro-F1 on the "
            "consensus subset where both seeds agree. See roberta_ensemble_k3.json "
            "for the proper majority-vote ensemble."
        ),
    }


def _k3_ensemble(
    labels: np.ndarray, p42: np.ndarray, p43: np.ndarray, p44: np.ndarray
) -> dict:
    ensemble, ties = _majority_vote_k3(p42, p43, p44)
    f1_ens = f1_score(labels, ensemble, average="macro")
    f1_per = {
        42: f1_score(labels, p42, average="macro"),
        43: f1_score(labels, p43, average="macro"),
        44: f1_score(labels, p44, average="macro"),
    }
    f1_vals = list(f1_per.values())
    f1_mean = float(np.mean(f1_vals))
    f1_std = float(np.std(f1_vals, ddof=1))
    # Pairwise agreement rate (any two seeds match) -- a coarse diversity proxy.
    pair_agree = np.mean(
        ((p42 == p43) | (p42 == p44) | (p43 == p44)).astype(float)
    )
    # All-three agreement (unanimous predictions).
    all_agree = np.mean(((p42 == p43) & (p43 == p44)).astype(float))
    # F1 on the unanimous subset (selective-accept variant: "ensemble accepts
    # only when all three seeds agree").
    unan_mask = (p42 == p43) & (p43 == p44)
    if unan_mask.sum() > 0:
        f1_unan = f1_score(labels[unan_mask], p42[unan_mask], average="macro")
    else:
        f1_unan = float("nan")

    return {
        "n": int(len(labels)),
        "n_seeds": 3,
        "seeds": [42, 43, 44],
        "macro_f1_per_seed": {str(s): round(float(v), 4) for s, v in f1_per.items()},
        "macro_f1_mean": round(f1_mean, 4),
        "macro_f1_std": round(f1_std, 4),
        "macro_f1_ensemble_majority_vote": round(float(f1_ens), 4),
        "three_way_tie_rate": round(float(ties.mean()), 4),
        "all_three_agreement_rate": round(float(all_agree), 4),
        "any_pair_agreement_rate": round(float(pair_agree), 4),
        "macro_f1_on_unanimous_subset": round(float(f1_unan), 4),
        "unanimous_coverage": round(float(unan_mask.mean()), 4),
        "note": (
            "k=3 majority vote with deterministic tie-break to seed-42 on "
            "three-way disagreement. macro_f1_on_unanimous_subset reports the "
            "selective-accept variant: accept only when all three seeds agree."
        ),
    }


def main() -> None:
    print("=== k=3 ensemble (seeds 42, 43, 44 from multiseed/*_llm_all/) ===")
    per_seed_k3, labels_k3 = _load_preds(K3_SEED_PATHS)
    out_k3 = _k3_ensemble(labels_k3, per_seed_k3[42], per_seed_k3[43], per_seed_k3[44])
    OUT_K3.parent.mkdir(parents=True, exist_ok=True)
    OUT_K3.write_text(json.dumps(out_k3, indent=2))
    print(f"wrote {OUT_K3}")
    print(json.dumps(out_k3, indent=2))

    print("\n=== k=2 legacy (seeds 43, 44 from data/results/multiseed/...) ===")
    per_seed_k2, labels_k2 = _load_preds(K2_SEED_PATHS)
    out_k2 = _k2_legacy(labels_k2, per_seed_k2[43], per_seed_k2[44])
    OUT_K2.write_text(json.dumps(out_k2, indent=2))
    print(f"wrote {OUT_K2}")
    print(json.dumps(out_k2, indent=2))


if __name__ == "__main__":
    main()
