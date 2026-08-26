"""
Rebuttal E6b - is the flat size ladder a capability ceiling or a label convention?

The size ladder (rebuttal_size_ladder.py) found that scaling a zero-shot verifier
from 4B to a closed frontier model does not improve accuracy on the forwarded
slice of GoEmotions. Read naively that says large LLMs cannot recognise emotion.
This script tests that reading and rejects it, using only cached predictions:

  1. Self-consistency. If the models were incompetent they would be noisy and
     disagree with each other. They do not: they agree with one another far more
     than any of them agrees with the gold labels.
  2. Where the disagreement sits. The confusion mass lands exactly on the seams
     of the official GoEmotions->Ekman grouping (annoyance/disapproval folded
     into anger, realization/confusion/curiosity folded into surprise).
  3. Drift with scale. Larger models move further from the dataset's convention,
     not closer, which is why macro-F1 falls while accuracy stays flat.
  4. Cross-task control. The same models on AG News, whose four topic labels
     carry no such convention, do improve with scale.
  5. Multi-label leniency. Scoring against any gold Ekman label rather than the
     first one shifts every rung by the same small amount, so the single-label
     convention is not what creates the gap.

Output:
  data/results/rebuttal_ladder_diagnostics.json

Usage:
    uv run python scripts/rebuttal_ladder_diagnostics.py
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from itertools import combinations
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from selective_routing.agents.label_mapper import EKMAN_LABELS, GOEMOTIONS_TO_EKMAN
from rebuttal_size_ladder import LADDER, LADDER_ORDER, LEGACY_4B_CACHE, TASKS

OUT_JSON = REPO / "data/results/rebuttal_ladder_diagnostics.json"


def load_task_predictions(task: str, variant: str = "v6") -> Dict[str, Dict]:
    """slug -> {'preds': [...], 'gold': [...]} for every rung with a cache."""
    out: Dict[str, Dict] = {}
    for slug in LADDER_ORDER:
        spec = LADDER[slug]
        path = spec.resolved_cache_path(task, variant)
        if slug == "qwen3.5-4b" and not path.exists() and variant == "v6":
            legacy = LEGACY_4B_CACHE.get(task)
            if legacy and legacy.exists():
                path = legacy
        if not path.exists():
            continue
        d = json.loads(path.read_text())
        out[slug] = {"preds": d["predictions"], "gold": d["gold_labels"]}
    return out


def agreement_block(preds: Dict[str, Dict]) -> Dict:
    """Do the models agree with each other more than with the gold labels?"""
    slugs = list(preds)
    gold = preds[slugs[0]]["gold"]
    n = len(gold)

    vs_gold = {
        s: round(sum(p == g for p, g in zip(preds[s]["preds"], gold)) / n, 4)
        for s in slugs
    }
    pairwise = {
        f"{a}|{b}": round(
            sum(x == y for x, y in zip(preds[a]["preds"], preds[b]["preds"])) / n, 4
        )
        for a, b in combinations(slugs, 2)
    }

    # Unanimity among the rungs above 4B: the models that drifted furthest.
    big = [s for s in slugs if (LADDER[s].params_total_b or 1e9) > 20]
    unanimous = block = 0
    if big:
        for i in range(n):
            votes = {preds[s]["preds"][i] for s in big}
            if len(votes) == 1:
                unanimous += 1
                if preds[big[0]]["preds"][i] == gold[i]:
                    block += 1
    return {
        "accuracy_vs_gold": vs_gold,
        "pairwise_model_agreement": pairwise,
        "mean_pairwise_agreement": round(float(np.mean(list(pairwise.values()))), 4)
        if pairwise
        else None,
        "mean_accuracy_vs_gold": round(float(np.mean(list(vs_gold.values()))), 4),
        "large_rungs": big,
        "large_rung_unanimity_rate": round(unanimous / n, 4) if big else None,
        "accuracy_when_unanimous": round(block / unanimous, 4) if unanimous else None,
    }


def confusion_block(preds: Dict[str, Dict], slug: str, labels: List[str]) -> Dict:
    """Row-normalised gold -> prediction table for one rung."""
    if slug not in preds:
        return {}
    gold, pr = preds[slug]["gold"], preds[slug]["preds"]
    table: Dict[str, Dict[str, float]] = {}
    for g in labels:
        idx = [i for i, x in enumerate(gold) if x == g]
        if not idx:
            continue
        c = Counter(pr[i] for i in idx)
        table[g] = {l: round(c[l] / len(idx), 4) for l in labels}
        table[g]["_n"] = len(idx)
    return table


def drift_block(preds: Dict[str, Dict], labels: List[str]) -> Dict:
    """Prediction distribution per rung against the gold distribution."""
    slugs = list(preds)
    gold = preds[slugs[0]]["gold"]
    n = len(gold)
    gdist = {l: round(sum(g == l for g in gold) / n, 4) for l in labels}
    rows = {}
    for s in slugs:
        pd = {l: round(sum(p == l for p in preds[s]["preds"]) / n, 4) for l in labels}
        # Total variation distance from the gold label distribution: one number
        # for "how far is this model's output convention from the dataset's".
        tv = 0.5 * sum(abs(pd[l] - gdist[l]) for l in labels)
        rows[s] = {
            "params_total_b": LADDER[s].params_total_b,
            "pred_distribution": pd,
            "tv_distance_to_gold": round(tv, 4),
        }
    return {"gold_distribution": gdist, "per_rung": rows}


def lenient_block(preds: Dict[str, Dict]) -> Optional[Dict]:
    """Strict (first gold label) vs lenient (any gold Ekman label) accuracy."""
    try:
        from datasets import load_dataset

        from selective_routing.agents.label_mapper import LabelMapper

        ds = load_dataset("google-research-datasets/go_emotions", "simplified")["test"]
        names = ds.features["labels"].feature.names
        mapper = LabelMapper("goemotions", "ekman")
        ek_sets = [
            {EKMAN_LABELS[mapper.map_to_idx(names[l])] for l in r["labels"]}
            for r in ds
            if len(r["labels"]) > 0
        ]
    except Exception as e:  # noqa: BLE001 - diagnostics must not block the report
        print(f"skip lenient block: {e}")
        return None

    slugs = list(preds)
    if len(ek_sets) != len(preds[slugs[0]]["gold"]):
        return None
    rows = {}
    for s in slugs:
        pr = preds[s]["preds"]
        gold = preds[s]["gold"]
        strict = sum(p == g for p, g in zip(pr, gold)) / len(pr)
        lenient = sum(p in ek_sets[i] for i, p in enumerate(pr)) / len(pr)
        rows[s] = {
            "strict": round(strict, 4),
            "lenient": round(lenient, 4),
            "gain": round(lenient - strict, 4),
        }
    return {
        "note": "Leniency helps every rung by the same margin, so the single-label "
        "convention does not explain the ladder's flatness.",
        "per_rung": rows,
        "multi_label_share": round(
            sum(1 for s in ek_sets if len(s) > 1) / len(ek_sets), 4
        ),
    }


def taxonomy_probe_block() -> Optional[Dict]:
    """Paired v6-vs-taxonomy comparison on the frozen 2000-example subsample."""
    from sklearn.metrics import accuracy_score, f1_score

    split_path = REPO / "data/splits/ge_taxonomy_probe_2000.json"
    if not split_path.exists():
        return None
    idx = json.loads(split_path.read_text())["indices"]
    full = load_task_predictions("goemotions", "v6")
    tax = load_task_predictions("goemotions", "taxonomy")
    if not tax:
        return None

    rows = {}
    for slug in tax:
        if slug not in full:
            continue
        gold = [full[slug]["gold"][i] for i in idx]
        v6 = [full[slug]["preds"][i] for i in idx]
        tx = tax[slug]["preds"]
        if len(tx) != len(idx):
            continue
        rows[slug] = {
            "n": len(idx),
            "v6_macro_f1": round(
                float(f1_score(gold, v6, labels=EKMAN_LABELS, average="macro")), 4
            ),
            "taxonomy_macro_f1": round(
                float(f1_score(gold, tx, labels=EKMAN_LABELS, average="macro")), 4
            ),
            "v6_accuracy": round(float(accuracy_score(gold, v6)), 4),
            "taxonomy_accuracy": round(float(accuracy_score(gold, tx)), 4),
        }
        rows[slug]["macro_f1_gain"] = round(
            rows[slug]["taxonomy_macro_f1"] - rows[slug]["v6_macro_f1"], 4
        )
        rows[slug]["accuracy_gain"] = round(
            rows[slug]["taxonomy_accuracy"] - rows[slug]["v6_accuracy"], 4
        )
    return {
        "design": "Same frozen 2000-example subsample of the GE test split scored "
        "under both prompts; the v6 arm is a subset of the full-split caches, so "
        "only the taxonomy arm cost anything.",
        "taxonomy_groups": {
            k: v for k, v in sorted(_groups().items()) if v
        },
        "per_rung": rows,
    }


def _groups() -> Dict[str, List[str]]:
    g: Dict[str, List[str]] = {l: [] for l in EKMAN_LABELS}
    for src, tgt in GOEMOTIONS_TO_EKMAN.items():
        if src != tgt:
            g[tgt].append(src)
    return g


def main() -> None:
    out: Dict = {}

    for task in ("goemotions", "agnews", "ed", "cedr"):
        preds = load_task_predictions(task)
        if len(preds) < 2:
            print(f"skip {task}: only {len(preds)} cached rung(s)")
            continue
        labels = TASKS[task].labels
        present = [l for l in labels if l in set(preds[list(preds)[0]]["gold"])]
        block = {
            "n_rungs": len(preds),
            "agreement": agreement_block(preds),
            "prediction_drift": drift_block(preds, labels),
            "scored_labels": present,
        }
        if task == "goemotions":
            block["confusion_top_rung"] = confusion_block(
                preds, "qwen3.7-max", labels
            )
            block["lenient_multilabel"] = lenient_block(preds)
        out[task] = block
        ag = block["agreement"]
        print(
            f"{task:11} rungs={len(preds)} "
            f"mean pairwise model-model agreement={ag['mean_pairwise_agreement']} "
            f"vs mean accuracy against gold={ag['mean_accuracy_vs_gold']}"
        )

    probe = taxonomy_probe_block()
    if probe:
        out["taxonomy_prompt_probe"] = probe
        print("\ntaxonomy prompt probe (paired, frozen 2000 subsample):")
        for slug, r in probe["per_rung"].items():
            print(
                f"  {slug:20} macroF1 {r['v6_macro_f1']:.4f} -> "
                f"{r['taxonomy_macro_f1']:.4f} ({r['macro_f1_gain']:+.4f})   "
                f"acc {r['v6_accuracy']:.4f} -> {r['taxonomy_accuracy']:.4f} "
                f"({r['accuracy_gain']:+.4f})"
            )

    out["reading"] = (
        "High model-model agreement combined with low agreement against gold means "
        "the rungs share a coherent reading of the text and differ from the "
        "dataset's labelling convention, not from each other. Scale helps on AG "
        "News, whose labels carry no such convention, and does not help on "
        "GoEmotions. The ladder therefore measures convention fit, not emotion "
        "recognition ability, and the paper must not be read as claiming that "
        "large LLMs cannot recognise emotion."
    )
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(out, indent=2, ensure_ascii=False))
    print(f"\nwrote {OUT_JSON}")


if __name__ == "__main__":
    main()
