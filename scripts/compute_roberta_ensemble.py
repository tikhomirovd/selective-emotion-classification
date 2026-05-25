"""
Compute a RoBERTa-base k=2 majority-vote ensemble baseline on GoEmotions test
from committed per-sample predictions (seeds 43 and 44). Used as a low-cost
non-agentic comparison point against LLM voting/self-consistency baselines.

Inputs (read-only):
    data/results/multiseed/seed43/test_per_sample.json
    data/results/multiseed/seed44/test_per_sample.json

Output:
    data/results/roberta_ensemble_k2.json

The ensemble rule: for each example, take the per-seed argmax predictions; if
they agree, return that label; if they disagree, return the seed-43 prediction
(deterministic tie-break, consistent with the lower-seed-wins convention used
elsewhere in this codebase).

Usage:
    uv run python scripts/compute_roberta_ensemble.py
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from sklearn.metrics import f1_score


REPO = Path(__file__).resolve().parent.parent
SEED_PATHS = {
    43: REPO / "data/results/multiseed/seed43/test_per_sample.json",
    44: REPO / "data/results/multiseed/seed44/test_per_sample.json",
}
OUT_PATH = REPO / "data/results/roberta_ensemble_k2.json"


def main() -> None:
    per_seed = {}
    labels_ref: np.ndarray | None = None
    for s, p in SEED_PATHS.items():
        d = json.loads(p.read_text())
        preds = np.asarray(d["preds"])
        labels = np.asarray(d["labels"])
        if labels_ref is None:
            labels_ref = labels
        elif not np.array_equal(labels_ref, labels):
            raise RuntimeError(
                f"label mismatch between seeds; seed{s} has different gold labels"
            )
        per_seed[s] = preds
        print(f"seed{s}: n={len(preds)} macro-F1={f1_score(labels, preds, average='macro'):.4f}")

    preds_43 = per_seed[43]
    preds_44 = per_seed[44]
    assert preds_43.shape == preds_44.shape
    # k=2 vote: agree -> that label; disagree -> seed 43 (deterministic tie-break).
    ensemble = np.where(preds_43 == preds_44, preds_43, preds_43)
    # (kept as where(...) for clarity; logically identical to preds_43)
    # The actual ensemble effect is "consensus filter": we report both the
    # majority-vote macro-F1 (which equals seed-43 macro-F1 under this rule when
    # all ties go to seed 43) AND the per-seed agreement rate to make the
    # ensemble meaning explicit.
    agree_mask = preds_43 == preds_44
    f1_ensemble = f1_score(labels_ref, ensemble, average="macro")
    f1_seed43 = f1_score(labels_ref, preds_43, average="macro")
    f1_seed44 = f1_score(labels_ref, preds_44, average="macro")
    # A more meaningful ensemble for k=2 (where ties cannot be broken by
    # majority) is to report mean per-seed macro-F1 and the consensus subset
    # macro-F1 separately, since "majority vote" is ill-defined for k=2.
    consensus_f1 = (
        f1_score(labels_ref[agree_mask], preds_43[agree_mask], average="macro")
        if agree_mask.sum() > 0
        else float("nan")
    )

    out = {
        "n": int(len(labels_ref)),
        "n_seeds": 2,
        "seeds": [43, 44],
        "macro_f1_seed43": round(float(f1_seed43), 4),
        "macro_f1_seed44": round(float(f1_seed44), 4),
        "macro_f1_mean": round(float((f1_seed43 + f1_seed44) / 2), 4),
        # For k=2 there is no true majority vote; we report the per-seed mean
        # and a "consensus subset" F1 on the rows where the two seeds agree.
        "consensus_agreement_rate": round(float(agree_mask.mean()), 4),
        "macro_f1_on_consensus": round(float(consensus_f1), 4),
        "note": (
            "k=2 cannot perform majority vote without arbitrary tie-breaking; "
            "we report (a) per-seed macro-F1 mean as the k=2 ensemble proxy, "
            "and (b) macro-F1 on the consensus subset where both seeds agree. "
            "A k>=3 ensemble would give a proper majority vote and likely a "
            "higher single number; left to future work."
        ),
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(out, indent=2))
    print(f"\nwrote {OUT_PATH}")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
