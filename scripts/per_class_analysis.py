"""Per-class error analysis on the rejected slice.
Produces the paper's "Per-Class Analysis" appendix.

Produces:
  1. Class distribution on accepted vs rejected slices
  2. Per-class rejection rates
  3. Per-class encoder/verifier accuracy on rejected slice
  4. Top confusion pairs on rejected slice
  5. Per-class corrections/corruptions the verifier applies to the encoder

Usage:
    uv run python scripts/per_class_analysis.py
"""

from __future__ import annotations

import json

import numpy as np

from selective_routing.agents.cached_verifier import load_all_cached_verifiers
from selective_routing.agents.label_mapper import EKMAN_LABELS
from selective_routing.paths import REPO_ROOT as REPO
from selective_routing.paths import run_artifact

SEED_PATHS = {
    s: run_artifact(f"multiseed/seed{s}_llm_all/test_per_sample.json") for s in (42, 43, 44)
}

LABEL_NAMES = EKMAN_LABELS


def analyze_seed(seed: int) -> dict[str, object]:
    """Analyze one seed's rejected/accepted class distribution."""
    d = json.loads(SEED_PATHS[seed].read_text())
    labels = np.asarray(d["labels"], dtype=int)
    preds = np.asarray(d["preds"], dtype=int)
    confidences = np.asarray(d["confidences"], dtype=float)
    accepted = np.asarray(d["accepted_mask"], dtype=bool)
    rejected = ~accepted

    n_total = len(labels)
    n_rej = int(rejected.sum())
    n_acc = int(accepted.sum())

    full_dist: dict[str, int] = {}
    acc_dist: dict[str, int] = {}
    rej_dist: dict[str, int] = {}
    rej_rate: dict[str, float] = {}
    enc_acc_per_class_rej: dict[str, float] = {}
    enc_acc_per_class_full: dict[str, float] = {}

    for i, name in enumerate(LABEL_NAMES):
        mask_class = labels == i
        full_count = int(mask_class.sum())
        acc_count = int((mask_class & accepted).sum())
        rej_count = int((mask_class & rejected).sum())

        full_dist[name] = full_count
        acc_dist[name] = acc_count
        rej_dist[name] = rej_count
        rej_rate[name] = round(rej_count / full_count, 4) if full_count > 0 else 0.0

        mask_rej_class = mask_class & rejected
        if mask_rej_class.sum() > 0:
            enc_acc_per_class_rej[name] = round(
                float((preds[mask_rej_class] == labels[mask_rej_class]).mean()), 4
            )
        else:
            enc_acc_per_class_rej[name] = float("nan")

        if full_count > 0:
            enc_acc_per_class_full[name] = round(
                float((preds[mask_class] == labels[mask_class]).mean()), 4
            )
        else:
            enc_acc_per_class_full[name] = float("nan")

    # Confusion matrix on rejected slice
    rej_labels = labels[rejected]
    rej_preds = preds[rejected]
    n_classes = len(LABEL_NAMES)
    conf_matrix = np.zeros((n_classes, n_classes), dtype=int)
    for true_l, pred_l in zip(rej_labels, rej_preds):
        conf_matrix[true_l, pred_l] += 1

    confusions: list[dict[str, str | int | float]] = []
    for i in range(n_classes):
        for j in range(n_classes):
            if i != j and conf_matrix[i, j] > 0:
                total_errors = int(conf_matrix[i].sum()) - int(conf_matrix[i, i])
                confusions.append(
                    {
                        "true": LABEL_NAMES[i],
                        "predicted": LABEL_NAMES[j],
                        "count": int(conf_matrix[i, j]),
                        "pct_of_class_errors": round(
                            conf_matrix[i, j] / max(1, total_errors) * 100, 1
                        ),
                    }
                )
    confusions.sort(key=lambda x: x["count"], reverse=True)  # type: ignore[arg-type]

    mean_conf: dict[str, float] = {}
    for i, name in enumerate(LABEL_NAMES):
        mask_class = labels == i
        if mask_class.sum() > 0:
            mean_conf[name] = round(float(confidences[mask_class].mean()), 4)
        else:
            mean_conf[name] = float("nan")

    return {
        "seed": seed,
        "n_total": n_total,
        "n_rejected": n_rej,
        "n_accepted": n_acc,
        "full_distribution": full_dist,
        "accepted_distribution": acc_dist,
        "rejected_distribution": rej_dist,
        "rejection_rate_per_class": rej_rate,
        "encoder_acc_per_class_rejected": enc_acc_per_class_rej,
        "encoder_acc_per_class_full": enc_acc_per_class_full,
        "mean_confidence_per_class": mean_conf,
        "top_confusions_on_rejected": confusions[:20],
    }


def analyze_verifiers_per_class(seed: int) -> dict[str, dict[str, float]]:
    """Per-class accuracy of each verifier on the rejected slice."""
    d = json.loads(SEED_PATHS[seed].read_text())
    labels = np.asarray(d["labels"], dtype=int)
    accepted = np.asarray(d["accepted_mask"], dtype=bool)
    rejected = ~accepted

    verifiers = load_all_cached_verifiers("goemotions")
    result: dict[str, dict[str, float]] = {}

    for vt, cv in sorted(verifiers.items()):
        ver_pred = cv.pred_idx
        per_class: dict[str, float] = {}
        for i, name in enumerate(LABEL_NAMES):
            mask = (labels == i) & rejected
            if mask.sum() > 0:
                per_class[name] = round(float((ver_pred[mask] == labels[mask]).mean()), 4)
            else:
                per_class[name] = float("nan")
        result[vt] = per_class

    return result


def analyze_corrections_per_class(
    seed: int,
    verifier_types: tuple[str, ...] = ("llm_lora", "llm_zs"),
) -> dict[str, dict[str, dict[str, int]]]:
    """How each verifier changes the encoder's answer, per gold class.

    On the rejected slice, an example is *corrected* when the encoder is wrong
    and the verifier is right, and *corrupted* in the opposite case; `net` is
    their difference. This is the per-class decomposition of the aggregate tie
    reported in the rejected-slice table.
    """
    d = json.loads(SEED_PATHS[seed].read_text())
    labels = np.asarray(d["labels"], dtype=int)
    preds = np.asarray(d["preds"], dtype=int)
    rejected = ~np.asarray(d["accepted_mask"], dtype=bool)

    verifiers = load_all_cached_verifiers("goemotions")
    result: dict[str, dict[str, dict[str, int]]] = {}

    for vt in verifier_types:
        if vt not in verifiers:
            continue
        ver_pred = verifiers[vt].pred_idx
        enc_ok = preds == labels
        ver_ok = ver_pred == labels
        per_class: dict[str, dict[str, int]] = {}
        for i, name in enumerate(LABEL_NAMES):
            mask = (labels == i) & rejected
            corrected = int((mask & ~enc_ok & ver_ok).sum())
            corrupted = int((mask & enc_ok & ~ver_ok).sum())
            per_class[name] = {
                "n": int(mask.sum()),
                "corrected": corrected,
                "corrupted": corrupted,
                "net": corrected - corrupted,
            }
        per_class["TOTAL"] = {
            k: sum(v[k] for n, v in per_class.items() if n != "TOTAL")
            for k in ("n", "corrected", "corrupted", "net")
        }
        result[vt] = per_class

    return result


def main() -> None:
    print("=" * 70)
    print("PER-CLASS ERROR ANALYSIS ON REJECTED SLICE (GoEmotions)")
    print("=" * 70)

    all_seeds: list[dict[str, object]] = []
    for seed in (42, 43, 44):
        result = analyze_seed(seed)
        all_seeds.append(result)

    print("\n--- CLASS DISTRIBUTION (averaged over 3 seeds) ---")
    print(
        f"{'Class':<12} {'Full %':>8} {'Rej %':>8} {'Rej rate':>10} {'Enc acc(full)':>14} {'Enc acc(rej)':>13} {'Mean conf':>10}"
    )
    for name in LABEL_NAMES:
        full_pcts = [
            s["full_distribution"][name] / s["n_total"] * 100  # type: ignore[index]
            for s in all_seeds
        ]
        rej_pcts = [
            s["rejected_distribution"][name] / s["n_rejected"] * 100  # type: ignore[index]
            for s in all_seeds
        ]
        rej_rates = [s["rejection_rate_per_class"][name] for s in all_seeds]  # type: ignore[index]
        enc_acc_full = [s["encoder_acc_per_class_full"][name] for s in all_seeds]  # type: ignore[index]
        enc_acc_rej = [s["encoder_acc_per_class_rejected"][name] for s in all_seeds]  # type: ignore[index]
        mean_confs = [s["mean_confidence_per_class"][name] for s in all_seeds]  # type: ignore[index]

        print(
            f"{name:<12} "
            f"{np.mean(full_pcts):>7.1f}% "
            f"{np.mean(rej_pcts):>7.1f}% "
            f"{np.mean(rej_rates):>9.1%} "
            f"{np.mean(enc_acc_full):>13.3f} "
            f"{np.mean(enc_acc_rej):>12.3f} "
            f"{np.mean(mean_confs):>9.4f}"
        )

    print("\n--- TOP 15 CONFUSION PAIRS ON REJECTED SLICE (seed 42) ---")
    seed42 = all_seeds[0]
    confusions = seed42["top_confusions_on_rejected"]
    assert isinstance(confusions, list)
    print(f"{'True':<12} {'Predicted':<12} {'Count':>6} {'% of class errors':>18}")
    for c in confusions[:15]:
        print(
            f"{c['true']:<12} {c['predicted']:<12} {c['count']:>6} {c['pct_of_class_errors']:>17.1f}%"
        )

    print("\n--- VERIFIER PER-CLASS ACCURACY ON REJECTED SLICE (seed 42) ---")
    ver_data = analyze_verifiers_per_class(42)
    header = f"{'Verifier':<28}"
    for name in LABEL_NAMES:
        header += f" {name[:7]:>7}"
    print(header)
    print("-" * len(header))
    for vt, per_class in ver_data.items():
        row = f"{vt:<28}"
        for name in LABEL_NAMES:
            val = per_class.get(name, float("nan"))
            row += f" {val:>7.3f}"
        print(row)

    corrections = {seed: analyze_corrections_per_class(seed) for seed in (42, 43, 44)}
    for vt in ("llm_lora", "llm_zs"):
        print(f"\n--- WHAT {vt.upper()} CHANGES ON THE REJECTED SLICE (seed 42) ---")
        print(f"{'Gold class':<12} {'n':>6} {'corrected':>10} {'corrupted':>10} {'net':>6}")
        for name in LABEL_NAMES + ["TOTAL"]:
            c = corrections[42][vt][name]
            print(
                f"{name:<12} {c['n']:>6} {c['corrected']:>10} {c['corrupted']:>10} {c['net']:>+6}"
            )

    out_path = REPO / "data" / "results" / "per_class_analysis.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    def _convert(obj: object) -> object:
        if isinstance(obj, np.integer):
            return int(obj)
        if isinstance(obj, np.floating):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        return obj

    payload = {
        "per_seed": all_seeds,
        "verifier_acc_per_class_rejected": {
            str(seed): analyze_verifiers_per_class(seed) for seed in (42, 43, 44)
        },
        "per_class_corrections": {str(k): v for k, v in corrections.items()},
    }
    with open(out_path, "w") as f:
        json.dump(payload, f, indent=2, default=_convert)
    print(f"\nSaved to {out_path}")


if __name__ == "__main__":
    main()
