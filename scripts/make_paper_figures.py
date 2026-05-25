"""
Render the two main figures for the CIKM short paper.

Outputs (PDF, vector, ~5" wide):
    paper/figures/pareto.pdf            — cost vs quality across all baselines
    paper/figures/coverage_risk.pdf     — F1_accepted vs acceptance, per dataset

Inputs (read-only):
    data/results/best_automaslite_config.json
    data/results/baseline_results.csv
    data/results/automaslite_summary.csv (multi-seed mean/std)
    data/results/conformal_summary.csv (multi-seed conformal mean/std)
    data/results/conformal/seed42/coverage_risk_{ge,ed,cedr}.csv (per-seed fallback)
    data/baselines/phase0_autoagents_qwen3.5-4b_*_partial.json
    data/baselines/phase0_evoagent_qwen3.5-4b_*_partial.json
    data/baselines/multiseed_aggregate.csv  (voting baselines)

Usage:
    uv run python scripts/make_paper_figures.py
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


REPO = Path(__file__).resolve().parent.parent
FIG_DIR = REPO / "paper" / "figures"


# ---------------------------------------------------------------------------
# Pareto chart
# ---------------------------------------------------------------------------
def _load_pareto_points() -> list[dict]:
    points: list[dict] = []

    # Baseline A: RoBERTa-base (and XLM-R)
    baseline_csv = REPO / "data/results/baseline_results.csv"
    if baseline_csv.exists():
        with baseline_csv.open() as f:
            for row in csv.DictReader(f):
                if "GoEmotions" in row["Dataset"] and "RoBERTa" in row["System"]:
                    points.append({
                        "label": "RoBERTa-base (GE)", "cost": 1.0,
                        "f1": float(row["macro-F1"]), "dataset": "GE",
                        "kind": "encoder",
                    })

    # AutoMAS-lite: prefer multi-seed summary if it exists
    summary_csv = REPO / "data/results/automaslite_summary.csv"
    if summary_csv.exists():
        rows = {r["metric"]: r for r in csv.DictReader(summary_csv.open())}
        f1_mean = float(rows["macro_f1_all"]["mean"])
        f1_std = float(rows["macro_f1_all"]["std"])
        cost = float(rows["avg_cost"]["mean"])
        n_seeds = rows["macro_f1_all"]["n_seeds"]
        points.append({
            "label": f"AutoMAS-lite (GE, n={n_seeds} seeds)",
            "cost": cost, "f1": f1_mean, "f1_std": f1_std,
            "dataset": "GE", "kind": "ours",
        })
    else:
        best_path = REPO / "data/results/best_automaslite_config.json"
        if best_path.exists():
            d = json.loads(best_path.read_text())
            tf = d["test_fitness"]
            points.append({
                "label": "AutoMAS-lite (GE)", "cost": float(tf["avg_cost"]),
                "f1": float(tf["macro_f1_all"]), "f1_accepted": float(tf["macro_f1_accepted"]),
                "dataset": "GE", "kind": "ours",
            })

    # Phase 0 (preliminary): AutoAgents / EvoAgent on GE+ED
    phase0_files = [
        ("AutoAgents (Qwen3.5-4B, GE, prelim)", 5.0,
         "data/baselines/phase0_autoagents_qwen3.5-4b_ge_partial.json", "GE", "mas"),
        ("EvoAgent (Qwen3.5-4B, GE, prelim)", 9.0,
         "data/baselines/phase0_evoagent_qwen3.5-4b_ge_partial.json", "GE", "mas"),
    ]
    for lbl, cost, p, ds, kind in phase0_files:
        full = REPO / p
        if full.exists():
            d = json.loads(full.read_text())
            points.append({
                "label": lbl, "cost": cost, "f1": float(d["macro_f1"]),
                "dataset": ds, "kind": kind,
            })

    # Voting / MAS baselines (multi-seed mean)
    per_method = REPO / "data/baselines/multiseed_aggregate.csv"
    cost_for_method = {
        "E25": 3.0, "E26": 5.0, "E27": 3.0, "E28": 3.0,
        "E22": 1.0,  # zero-shot LLM (single call); cost vs encoder dominated by latency
    }
    if per_method.exists():
        with per_method.open() as f:
            for row in csv.DictReader(f):
                exp, ds = row["experiment"], row["dataset"]
                if ds != "ge":
                    continue
                if row["mean_macro_f1"] in ("", None):
                    continue
                f1 = float(row["mean_macro_f1"])
                cost = cost_for_method.get(exp, 1.0)
                pretty = {
                    "E22": "Qwen 7-shot J2",
                    "E25": "Vote k=3",
                    "E26": "Self-cons. k=5",
                    "E27": "MultiAgentESC",
                    "E28": "Hetero voting k=3",
                }.get(exp, exp)
                points.append({
                    "label": f"{pretty} (GE)", "cost": cost, "f1": f1,
                    "dataset": "GE", "kind": "mas",
                })

    return points


def render_pareto(points: list[dict], out: Path) -> None:
    ge_pts = [p for p in points if p["dataset"] == "GE"]

    fig, ax = plt.subplots(figsize=(5.2, 3.5))
    style = {
        "encoder": ("o", "#1f77b4"),
        "ours":    ("*", "#d62728"),
        "mas":     ("s", "#7f7f7f"),
    }
    for p in ge_pts:
        marker, color = style.get(p["kind"], ("x", "black"))
        size = 220 if p["kind"] == "ours" else 70
        z = 5 if p["kind"] == "ours" else 2
        ax.scatter(p["cost"], p["f1"], marker=marker, c=color, s=size,
                   edgecolors="black" if p["kind"] == "ours" else None,
                   linewidths=0.7, zorder=z)
        # Error bar for AutoMAS-lite (multi-seed std)
        if "f1_std" in p and p["f1_std"] > 0:
            ax.errorbar(p["cost"], p["f1"], yerr=p["f1_std"],
                        fmt="none", ecolor=color, capsize=3, zorder=z - 1, alpha=0.7)
        # Labels: place to the right unless near the right edge
        short_label = p["label"].replace(" (GE)", "")
        short_label = short_label.split(",")[0]  # drop "(GE, n=3 seeds)" suffix
        ax.annotate(
            short_label,
            (p["cost"], p["f1"]),
            xytext=(6, 3), textcoords="offset points",
            fontsize=7, alpha=0.85,
        )

    ax.set_xscale("log")
    ax.set_xlim(0.85, 12)
    ax.set_xlabel("Per-sample cost (encoder-forwards eq., log)")
    ax.set_ylabel("Macro-F1 (GoEmotions test)")
    ax.set_title("Quality–cost Pareto on GoEmotions (Ekman-7)")
    ax.grid(True, alpha=0.3, linestyle=":")

    out.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {out}")


# ---------------------------------------------------------------------------
# Coverage-risk curves (one panel per dataset)
# ---------------------------------------------------------------------------
def _load_coverage_csv(ds: str) -> dict | None:
    """
    Load conformal results for `ds`. Prefer the multi-seed aggregate
    (mean+std across seeds) if it exists; fall back to seed-42 raw csv.
    """
    aggregate = REPO / "data/results/conformal_summary.csv"
    if aggregate.exists():
        rows = [r for r in csv.DictReader(aggregate.open()) if r["dataset"] == ds]
        if rows:
            # Normalise to the same column names as the per-seed file
            def _norm(r):
                return {
                    "method": r["method"], "alpha": float(r["alpha"]),
                    "acceptance_rate": r["acc_mean"], "acc_std": r["acc_std"],
                    "f1_accepted": r["f1_acc_mean"], "f1_std": r["f1_acc_std"],
                    "empirical_coverage": r["cov_mean"],
                }
            normalised = [_norm(r) for r in rows]
            return {
                "marginal": [r for r in normalised if r["method"] == "marginal"],
                "class_conditional": [r for r in normalised if r["method"] == "class_conditional"],
            }

    f = REPO / f"data/results/conformal/seed42/coverage_risk_{ds}.csv"
    if not f.exists():
        return None
    rows = list(csv.DictReader(f.open()))
    return {
        "marginal": [r for r in rows if r["method"] == "marginal"],
        "class_conditional": [r for r in rows if r["method"] == "class_conditional"],
    }


def _automaslite_point(ds: str) -> tuple[float, float] | None:
    """Return (acceptance_rate, F1_accepted) for the seed-42 AutoMAS-lite."""
    if ds == "ge":
        f = REPO / "data/results/best_automaslite_config.json"
        if f.exists():
            d = json.loads(f.read_text())
            tf = d["test_fitness"]
            # acceptance_rate ≈ 1 - verifier_call_rate (the rest are fast-path accept)
            acc = 1.0 - float(tf.get("verifier_call_rate", 0.0))
            return acc, float(tf["macro_f1_accepted"])
    elif ds == "ed":
        f = REPO / "data/results/transfer_ed_results.json"
        if f.exists():
            d = json.loads(f.read_text())
            tf = d.get("ed_optimized_config", {})
            if tf:
                acc = 1.0 - float(tf.get("verifier_call_rate", 0.0))
                return acc, float(tf["f1_accepted"])
    elif ds == "cedr":
        f = REPO / "data/results/transfer_cedr_xlmr_ge_cedr.json"
        if f.exists():
            d = json.loads(f.read_text())
            tf = d.get("cedr_optimized_config", {})
            if tf:
                acc = 1.0 - float(tf.get("verifier_call_rate", 0.0))
                return acc, float(tf["f1_accepted"])
    return None


def render_coverage_risk(out: Path) -> None:
    datasets = [
        ("ge", "GoEmotions (in-domain)"),
        ("ed", "EmpatheticDialogues (transfer)"),
        ("cedr", "CEDR (cross-lingual)"),
    ]
    fig, axes = plt.subplots(3, 1, figsize=(3.6, 6.5), sharey=False)

    for ax, (ds, title) in zip(axes, datasets):
        data = _load_coverage_csv(ds)
        if data is None:
            ax.set_visible(False)
            continue

        for method, marker, color, label in [
            ("marginal", "o", "#d62728", "Conformal (marginal)"),
            ("class_conditional", "s", "#7f7f7f", "Conformal (class-cond.)"),
        ]:
            rows = data[method]
            x = [float(r["acceptance_rate"]) for r in rows]
            y = [float(r["f1_accepted"]) for r in rows]
            xerr = [float(r.get("acc_std", 0) or 0) for r in rows]
            yerr = [float(r.get("f1_std", 0) or 0) for r in rows]
            ax.errorbar(x, y, xerr=xerr, yerr=yerr,
                        fmt="-" + marker, color=color, alpha=0.85,
                        markersize=5, linewidth=1.2, capsize=2, label=label)
            for r in rows:
                ax.annotate(
                    f"α={float(r['alpha']):.2f}",
                    (float(r["acceptance_rate"]), float(r["f1_accepted"])),
                    xytext=(4, -8), textcoords="offset points",
                    fontsize=6.5, alpha=0.7,
                )

        # AutoMAS-lite point for comparison
        ml = _automaslite_point(ds)
        if ml is not None:
            ax.scatter([ml[0]], [ml[1]], marker="*", s=180, c="#1f77b4",
                       edgecolors="black", linewidths=0.7, zorder=5,
                       label="AutoMAS-lite (heuristic θ)")

        ax.set_xlim(0, 1.0)
        ax.set_ylim(0, 1.0)
        ax.set_title(title, fontsize=9)
        ax.grid(True, alpha=0.3, linestyle=":")
        ax.set_ylabel("F1 (accepted)", fontsize=8)
        ax.tick_params(labelsize=7)

    axes[-1].set_xlabel("Acceptance rate", fontsize=8)
    axes[0].legend(loc="lower right", fontsize=6.5, frameon=True)

    out.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {out}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def render_aurc_curve(out: Path) -> None:
    """Risk-coverage curve on GoEmotions from per-sample test outputs.

    Sweeps the confidence threshold over the actually-deployed score and plots
    accepted error rate vs. acceptance rate. Marks both the deployed
    validation-selected operating point and the (retroactive) test-side
    5%-risk point so the reader can see the validation/test gap. Uses seed 44
    (margin, committed snapshot under data/results/multiseed/) as the
    per-sample source.
    """
    seed = 44
    per_sample_path = REPO / f"data/results/multiseed/seed{seed}/test_per_sample.json"
    best_cfg_path = REPO / f"data/results/multiseed/seed{seed}/best_automaslite_config.json"
    if not per_sample_path.exists() or not best_cfg_path.exists():
        print(f"missing per-sample data at {per_sample_path}; skipping AURC")
        return

    d = json.loads(per_sample_path.read_text())
    cfg = json.loads(best_cfg_path.read_text())
    labels = np.asarray(d["labels"])
    preds = np.asarray(d["preds"])
    confs = np.asarray(d["confidences"], dtype=float)
    errors = (preds != labels).astype(float)
    method = cfg["config"]["confidence_method"]
    theta_op = float(cfg["config"]["confidence_threshold"])

    # Dense threshold sweep
    sorted_confs = np.sort(confs)
    thresholds = np.unique(np.concatenate([
        np.linspace(sorted_confs.min(), sorted_confs.max(), 200),
        [theta_op],
    ]))
    acc_rates, err_rates = [], []
    for theta in thresholds:
        mask = confs >= theta
        if mask.sum() == 0:
            continue
        acc_rates.append(float(mask.mean()))
        err_rates.append(float(errors[mask].mean()))
    acc_rates = np.asarray(acc_rates)
    err_rates = np.asarray(err_rates)
    order = np.argsort(acc_rates)
    acc_rates = acc_rates[order]
    err_rates = err_rates[order]

    # validation-selected deployed operating point
    op_mask = confs >= theta_op
    op_acc = float(op_mask.mean())
    op_err = float(errors[op_mask].mean()) if op_mask.sum() > 0 else 0.0

    # retroactive test-side 5%-risk point: largest acceptance with err <= 0.05
    valid = err_rates <= 0.05
    if valid.any():
        idx = np.argmax(acc_rates * valid)  # largest acc among valid
        risk5_acc = float(acc_rates[idx])
        risk5_err = float(err_rates[idx])
    else:
        risk5_acc = risk5_err = None

    fig, ax = plt.subplots(figsize=(4.8, 3.2))
    ax.plot(acc_rates, err_rates, color="#1f77b4", linewidth=1.6,
            label=f"RoBERTa-base, {method} confidence")
    ax.axhline(0.05, color="gray", linestyle="--", linewidth=0.8,
               label="5% accepted-risk budget")
    ax.scatter([op_acc], [op_err], marker="*", color="#d62728", s=140,
               zorder=5, label=fr"Deployed gate ($\theta{{=}}{theta_op:.2f}$)")
    if risk5_acc is not None:
        ax.scatter([risk5_acc], [risk5_err], marker="o", color="#2ca02c", s=70,
                   zorder=5, label=fr"Test-side 5%-risk point ($\mathrm{{Cov}}_{{5\%}}{{=}}{risk5_acc:.2f}$)")

    # Optional: overlay a DeBERTa curve if any seed has completed
    deberta_root = REPO / "experiments/multiseed_deberta"
    if deberta_root.exists():
        for d_seed in (44, 43, 42):
            d_per = deberta_root / f"seed{d_seed}" / "test_per_sample.json"
            if not d_per.exists():
                continue
            dd = json.loads(d_per.read_text())
            d_labels = np.asarray(dd["labels"])
            d_preds = np.asarray(dd["preds"])
            d_confs = np.asarray(dd["confidences"], dtype=float)
            d_errors = (d_preds != d_labels).astype(float)
            d_thresh = np.linspace(d_confs.min(), d_confs.max(), 200)
            d_acc, d_err = [], []
            for theta in d_thresh:
                m = d_confs >= theta
                if m.sum() == 0:
                    continue
                d_acc.append(float(m.mean()))
                d_err.append(float(d_errors[m].mean()))
            d_acc = np.asarray(d_acc); d_err = np.asarray(d_err)
            o = np.argsort(d_acc)
            ax.plot(d_acc[o], d_err[o], color="#9467bd", linewidth=1.6, linestyle="-",
                    label=f"DeBERTa-v3-base (seed {d_seed})")
            break  # one DeBERTa overlay is enough
    ax.set_xlabel("Acceptance rate")
    ax.set_ylabel("Error rate on accepted subset")
    ax.set_title(f"Risk--coverage curve, GoEmotions test (seed {seed})")
    ax.set_xlim(0, 1.0)
    ax.set_ylim(0, max(0.4, float(err_rates.max()) * 1.05))
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper left", fontsize=8, framealpha=0.9)
    fig.tight_layout()
    fig.savefig(out, format="pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {out} ({len(thresholds)} thresholds; deployed op acc={op_acc:.3f} err={op_err:.3f}; "
          f"test-side 5%-risk acc={risk5_acc})")


def main() -> None:
    points = _load_pareto_points()
    render_pareto(points, FIG_DIR / "pareto.pdf")
    render_coverage_risk(FIG_DIR / "coverage_risk.pdf")
    render_aurc_curve(FIG_DIR / "risk_coverage_curve.pdf")


if __name__ == "__main__":
    main()
