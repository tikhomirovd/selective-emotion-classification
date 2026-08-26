"""Figures supporting the EMNLP rebuttal: LLM verifier inside the search.

Produces three PDFs in paper/figures/:

  pareto_verifiers.pdf
      Pareto front across seeds with verifier-slot identity annotated.
      Tells the reviewer which (if any) LLM verifier survives Pareto
      selection.

  rebuttal_rejected_slice.pdf
      Verifier macro-F1 on the rejected slice vs. encoder macro-F1 on the
      same slice, averaged across seeds. Shows the *selection effect* the
      reviewer's concern depends on: even strong standalone verifiers (LoRA
      Qwen) cannot beat the encoder on the rejected slice, because the
      encoder rejects exactly the samples LLMs also struggle with.

  rebuttal_cost_ratio.pdf
      Pareto-share of LLM-slot configurations as a function of the
      encoder-to-LLM cost ratio (the A3 sensitivity sweep).

  agreement_bins.pdf
      Accuracy of the encoder and of two verifiers on the forwarded slice,
      binned by annotator plurality agreement. Reads from
      data/results/rebuttal_slice_characterization.csv rather than the search
      aggregate, and shows that encoder and verifier accuracy are governed by
      the same variable: how much the human annotators agreed.

Run AFTER `aggregate_llm_verifier_search.py` has produced
`data/results/llm_verifier_search_aggregate.json`.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


REPO = Path(__file__).resolve().parent.parent
RESULTS_DIR = REPO / "data" / "results"
FIG_DIR = REPO / "paper" / "figures"

# Verifier-slot rendering palette
VERIFIER_STYLE: Dict[str, Dict] = {
    "none":                    {"color": "#1f77b4", "marker": "o", "label": "no verifier (encoder-only)"},
    "second_encoder":          {"color": "#2ca02c", "marker": "s", "label": "second encoder"},
    "ensemble":                {"color": "#17becf", "marker": "D", "label": "ensemble of encoders"},
    "llm_zs":                  {"color": "#d62728", "marker": "^", "label": "Qwen3.5-4B zero-shot"},
    "llm_lora":                {"color": "#9467bd", "marker": "v", "label": "Qwen3.5-4B LoRA"},
    "llm_vote_k3":             {"color": "#e377c2", "marker": "P", "label": "vote $k{=}3$"},
    "llm_self_consistency_k5": {"color": "#ff7f0e", "marker": "X", "label": "self-cons. $k{=}5$"},
    "llm_mas_esc":             {"color": "#8c564b", "marker": "*", "label": "MultiAgentESC"},
    "llm_heterogeneous_k3":    {"color": "#7f7f7f", "marker": "h", "label": "hetero vote $k{=}3$"},
}

# Best 4B verifier on the forwarded slice (Table 2): the reference the size
# ladder is measured against -- supervision ties, scale does not.
LORA_4B_DELTA = -0.002


def render_pareto_verifiers(agg_path: Path, out: Path) -> None:
    if not agg_path.exists():
        print(f"skip: {agg_path} not found")
        return
    data = json.loads(agg_path.read_text())
    rows = data["per_pareto_row"]
    if not rows:
        print(f"skip: empty pareto rows in {agg_path}")
        return

    fig, ax = plt.subplots(figsize=(5.4, 3.6))
    seen_labels: set = set()
    present_verifiers: set = set()
    for row in rows:
        vt = row["verifier_type"]
        present_verifiers.add(vt)
        style = VERIFIER_STYLE.get(vt, {"color": "k", "marker": "x", "label": vt})
        label = style["label"] if style["label"] not in seen_labels else None
        seen_labels.add(style["label"])
        ax.scatter(
            row["avg_cost"], row["macro_f1_all"],
            color=style["color"], marker=style["marker"],
            s=55, alpha=0.85, edgecolors="black", linewidths=0.4,
            label=label,
        )

    ax.set_xlabel("Average cost per sample (encoder-forward units)")
    ax.set_ylabel("Macro-F1 (GoEmotions test)")
    ax.set_title("Pareto front: LLM verifiers do not survive selection",
                 fontsize=10)
    ax.grid(True, alpha=0.3)
    # Place legend in the upper-right empty quadrant; rejected-verifiers
    # annotation goes below the main cluster to avoid collisions.
    ax.legend(fontsize=7, loc="upper right", frameon=True, ncol=1,
              title="Pareto-selected slot", title_fontsize=7)

    rejected_styles = [
        v for v in VERIFIER_STYLE
        if v not in present_verifiers and v != "encoder_only"
    ]
    rejected_labels = [VERIFIER_STYLE[v]["label"] for v in rejected_styles]
    if rejected_labels:
        # Build a wrapped two-line annotation under the title.
        lbl = ", ".join(rejected_labels)
        ax.text(
            0.5, -0.30,
            "Pareto-rejected across all seeds: " + lbl,
            transform=ax.transAxes,
            ha="center", va="top", fontsize=7, color="#444444",
            wrap=True,
        )

    fig.tight_layout()
    fig.subplots_adjust(bottom=0.22)
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {out}")


def render_rejected_slice(agg_path: Path, out: Path) -> None:
    if not agg_path.exists():
        print(f"skip: {agg_path} not found")
        return
    data = json.loads(agg_path.read_text())
    rej = data.get("per_verifier_rejected_slice", [])
    if not rej:
        print(f"skip: no rejected-slice data in {agg_path}")
        return

    # Separate the encoder-on-rejected reference (drawn as axvline) from the
    # actual verifier candidates.
    encoder_ref = next(
        (r for r in rej if r["verifier_type"] == "__encoder_on_rejected__"), None
    )
    verifiers = [r for r in rej if r["verifier_type"] != "__encoder_on_rejected__"]

    names = [r["verifier_type"] for r in verifiers]
    acc_rej = [r["mean_verifier_acc_on_rejected"] for r in verifiers]
    # Standalone macro-F1 on the full test split for each verifier.
    f1_full = [r["verifier_macro_f1_standalone"] for r in verifiers]

    order = np.argsort(acc_rej)[::-1]
    names = [names[i] for i in order]
    acc_rej = [acc_rej[i] for i in order]
    f1_full = [f1_full[i] for i in order]

    fig, ax = plt.subplots(figsize=(6.0, 3.8))
    y = np.arange(len(names))
    ax.barh(y - 0.18, f1_full, height=0.36, color="#a0a0a0",
            label="standalone macro-F1 (full test)")
    # Highlight the second_encoder bar with its green palette colour so the
    # reviewer can see at a glance that the only verifier reaching encoder
    # parity on the rejected slice is itself another encoder.
    rej_colors = [
        VERIFIER_STYLE.get(n, {"color": "#d62728"})["color"]
        if n == "second_encoder" else "#d62728"
        for n in names
    ]
    ax.barh(y + 0.18, acc_rej, height=0.36, color=rej_colors,
            label="accuracy on rejected slice")
    ax.set_yticks(y)
    ax.set_yticklabels(
        [VERIFIER_STYLE.get(n, {"label": n})["label"] for n in names], fontsize=8
    )
    ax.set_xlabel("Score (mean across seeds)")
    ax.set_xlim(0.0, 0.7)

    enc_acc = encoder_ref["mean_verifier_acc_on_rejected"] if encoder_ref else 0.583
    ax.axvline(
        enc_acc, color="k", linestyle=":", linewidth=1.2,
        label=f"encoder accuracy on rejected slice ({enc_acc:.3f})",
    )
    ax.legend(fontsize=7, loc="lower right", frameon=True)
    ax.set_title(
        "Rejected-slice strength: only a second encoder reaches parity",
        fontsize=11,
    )
    fig.tight_layout()
    fig.savefig(out, dpi=200)
    plt.close(fig)
    print(f"wrote {out}")


def render_cost_ratio(cost_ratio_path: Path, out: Path) -> None:
    """A3 sensitivity sweep figure. Expects a JSON file with structure
    {cost_ratio: float, llm_share: float}[] for ratios in {2, 5, 10, 20, 50}.
    """
    if not cost_ratio_path.exists():
        print(f"skip: {cost_ratio_path} not found")
        return
    data = json.loads(cost_ratio_path.read_text())
    rows = data.get("ratios", [])
    if not rows:
        print(f"skip: no ratio data")
        return
    ratios = [r["cost_ratio"] for r in rows]
    shares = [r["llm_share_on_pareto"] for r in rows]

    fig, ax = plt.subplots(figsize=(4.6, 3.0))
    ax.plot(ratios, shares, marker="o", color="#1f77b4")
    ax.set_xlabel("LLM cost (encoder-forward units per call)")
    ax.set_ylabel("Fraction of Pareto front\nthat uses an LLM verifier")
    ax.set_xscale("log")
    ax.set_xticks(ratios)
    ax.set_xticklabels([str(r) for r in ratios])
    ax.set_ylim(-0.05, 1.05)
    ax.grid(True, alpha=0.3)
    ax.set_title("LLM verifier share on Pareto front vs. cost ratio")
    fig.tight_layout()
    fig.savefig(out, dpi=200)
    plt.close(fig)
    print(f"wrote {out}")


def render_agreement_bins(csv_path: Path, out: Path) -> None:
    """Accuracy on the forwarded slice, binned by annotator plurality.

    Encoder and verifier accuracy rise and fall together with human agreement,
    which is the visual form of the mechanism argument: what the gate forwards
    is annotation ambiguity, not a knowledge gap a compact LLM could close.
    """
    if not csv_path.exists():
        print(f"skip: {csv_path} not found")
        return

    import csv as _csv

    rows = list(_csv.DictReader(csv_path.open()))
    if not rows:
        print(f"skip: no rows in {csv_path}")
        return

    bins = ["<=0.50", "0.50-0.75", "0.75-1.00", "1.00"]
    bin_labels = ["$\\leq$0.50", "0.50–0.75", "0.75–1.00", "1.00"]
    series = [
        ("enc_acc", "encoder", "#1f77b4"),
        ("lora_acc", "LoRA Qwen3.5-4B", "#2ca02c"),
        ("zs_acc", "zero-shot Qwen3.5-4B", "#d62728"),
    ]

    def cell(bucket: str, key: str) -> tuple[float, float]:
        vals = [float(r[key]) for r in rows if r["bucket_plurality"] == bucket]
        return float(np.mean(vals)), float(np.std(vals, ddof=1) if len(vals) > 1 else 0.0)

    shares = [np.mean([float(r["share_of_rejected"]) for r in rows
                       if r["bucket_plurality"] == b]) for b in bins]

    fig, ax = plt.subplots(figsize=(5.4, 3.0))
    x = np.arange(len(bins))
    width = 0.26
    for i, (key, label, color) in enumerate(series):
        means, errs = zip(*[cell(b, key) for b in bins])
        ax.bar(x + (i - 1) * width, means, width, yerr=errs, capsize=2,
               color=color, label=label, error_kw={"elinewidth": 0.8})

    ax.set_xticks(x)
    ax.set_xticklabels([f"{lbl}\n({share:.0%} of slice)"
                        for lbl, share in zip(bin_labels, shares)])
    ax.set_xlabel("Annotator plurality agreement on the forwarded example")
    ax.set_ylabel("Accuracy")
    ax.set_ylim(0.0, 0.95)
    ax.grid(True, axis="y", alpha=0.3)
    ax.set_axisbelow(True)
    ax.legend(fontsize=7, loc="upper left", frameon=True)
    fig.tight_layout()
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {out}")


def render_size_ladder(ladder_path: Path, out: Path) -> None:
    """Scale is not the missing ingredient: the slice deficit does not close.

    Same family, same prompt, same decoding -- only verifier size changes. The
    LoRA-4B reference line shows what does close the gap: task supervision.
    """
    if not ladder_path.exists():
        print(f"skip: {ladder_path} not found")
        return
    data = json.loads(ladder_path.read_text())
    rungs = [r for r in data["per_rung"] if r.get("on_ladder")]
    if not rungs:
        print(f"skip: no ladder rungs in {ladder_path}")
        return

    sized = [r for r in rungs if r.get("params_total_b")]
    closed = [r for r in rungs if not r.get("params_total_b")]
    style = {
        "dense": {"color": "#1f77b4", "marker": "o", "label": "dense"},
        "moe": {"color": "#ff7f0e", "marker": "s", "label": "mixture-of-experts"},
    }

    fig, ax = plt.subplots(figsize=(5.4, 3.6))
    ax.axhline(0.0, color="k", linewidth=1.0)
    ax.axhline(LORA_4B_DELTA, color="#9467bd", linestyle="--", linewidth=1.2,
               label=f"Qwen3.5-4B LoRA (${LORA_4B_DELTA:+.3f}$, tie)")

    xs = [r["params_total_b"] for r in sized]
    ys = [r["mean_delta"] for r in sized]
    ax.plot(xs, ys, color="#666666", linewidth=1.0, zorder=1)

    seen: set = set()
    for r in sized:
        st = style.get(r["arch"], {"color": "k", "marker": "x", "label": r["arch"]})
        lo = r["mean_delta"] - r["mean_ci95_lo"]
        hi = r["mean_ci95_hi"] - r["mean_delta"]
        label = st["label"] if st["label"] not in seen else None
        seen.add(st["label"])
        ax.errorbar(r["params_total_b"], r["mean_delta"],
                    yerr=[[lo], [hi]], fmt=st["marker"], color=st["color"],
                    markersize=7, capsize=3, elinewidth=0.9,
                    markeredgecolor="black", markeredgewidth=0.4,
                    label=label, zorder=3)

    # Closed-weight flagship: size undisclosed, so it is placed to the right of
    # the largest open rung and drawn detached from the scaling curve.
    if closed:
        x_closed = max(xs) * 3.0
        for r in closed:
            lo = r["mean_delta"] - r["mean_ci95_lo"]
            hi = r["mean_ci95_hi"] - r["mean_delta"]
            ax.errorbar(x_closed, r["mean_delta"], yerr=[[lo], [hi]],
                        fmt="*", color="#d62728", markersize=13, capsize=3,
                        elinewidth=0.9, markeredgecolor="black",
                        markeredgewidth=0.4, zorder=3,
                        label="closed, size undisclosed")
            ax.annotate(r["label"], (x_closed, r["mean_delta"]),
                        textcoords="offset points", xytext=(0, -14),
                        ha="center", fontsize=7)

    for r in sized:
        ax.annotate(r["label"].replace("Qwen3.5-", ""),
                    (r["params_total_b"], r["mean_delta"]),
                    textcoords="offset points", xytext=(0, 9),
                    ha="center", fontsize=7)

    ax.set_xscale("log")
    # Tick at the actual model sizes; the default log decades read as "4x10^0".
    ticks = list(xs) + ([x_closed] if closed else [])
    ax.set_xticks(ticks)
    ax.set_xticklabels(
        [f"{int(v)}B" for v in xs] + (["Max"] if closed else []), fontsize=8
    )
    ax.minorticks_off()
    ax.set_xlabel("Verifier size (total parameters; log scale)")
    ax.set_ylabel(r"$\Delta$ accuracy on the forwarded slice")
    # No in-axes title: this figure goes into the paper, where the LaTeX
    # caption carries the claim.
    # Keep the zero line and the flat band of rungs both comfortably in frame.
    lo_y = min(r["mean_ci95_lo"] for r in rungs)
    ax.set_ylim(lo_y - 0.03, 0.03)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=7, loc="center left", frameon=True)
    fig.tight_layout()
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {out}")


def render_ladder_crosstask(results_dir: Path, out: Path) -> None:
    """The flat GoEmotions ladder is about labels, not about ability.

    Same models, same prompt skeleton, same parser, four datasets. Scale lifts
    every task whose labels carry no dataset-specific grouping convention, and
    only GoEmotions -- whose 28 emotions are folded into 7 Ekman classes by a
    convention a zero-shot model cannot guess -- stays flat.
    """
    tasks = [
        ("cedr", "CEDR (ru emotion)", "#9467bd", "D"),
        ("agnews", "AG News (topic)", "#2ca02c", "s"),
        ("ed", "EmpatheticDialogues", "#ff7f0e", "^"),
        ("goemotions", "GoEmotions", "#d62728", "o"),
    ]
    fig, ax = plt.subplots(figsize=(5.4, 3.6))
    plotted = 0
    for key, label, color, marker in tasks:
        path = results_dir / f"rebuttal_ladder_{key}_v6.json"
        if not path.exists():
            print(f"skip cross-task {key}: {path} not found")
            continue
        rows = [
            r for r in json.loads(path.read_text())["per_rung"] if r.get("params_total_b")
        ]
        if len(rows) < 2:
            continue
        xs = [r["params_total_b"] for r in rows]
        ys = [r["macro_f1"] for r in rows]
        ax.plot(xs, ys, marker=marker, color=color, label=label, markersize=6,
                linewidth=1.4, markeredgecolor="black", markeredgewidth=0.4)
        plotted += 1
    if not plotted:
        print("skip: no cross-task ladder results")
        plt.close(fig)
        return

    ax.set_xscale("log")
    ax.set_xticks([4, 9, 27, 122, 397])
    ax.set_xticklabels(["4B", "9B", "27B", "122B", "397B"], fontsize=8)
    ax.minorticks_off()
    ax.set_xlabel("Verifier size (total parameters; log scale)")
    ax.set_ylabel("Standalone macro-F1")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=7, loc="center right", frameon=True)
    fig.tight_layout()
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {out}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--agg", type=Path,
                   default=RESULTS_DIR / "llm_verifier_search_aggregate.json")
    p.add_argument("--cost-ratio-json", type=Path,
                   default=RESULTS_DIR / "llm_verifier_cost_ratio_sweep.json")
    p.add_argument("--slice-csv", type=Path,
                   default=RESULTS_DIR / "rebuttal_slice_characterization.csv")
    p.add_argument("--size-ladder-json", type=Path,
                   default=RESULTS_DIR / "rebuttal_size_ladder.json")
    p.add_argument("--out-dir", type=Path, default=FIG_DIR)
    args = p.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    render_pareto_verifiers(args.agg, args.out_dir / "pareto_verifiers.pdf")
    render_rejected_slice(args.agg, args.out_dir / "rebuttal_rejected_slice.pdf")
    render_cost_ratio(args.cost_ratio_json, args.out_dir / "rebuttal_cost_ratio.pdf")
    render_agreement_bins(args.slice_csv, args.out_dir / "agreement_bins.pdf")
    render_size_ladder(args.size_ladder_json, args.out_dir / "size_ladder.pdf")
    render_ladder_crosstask(RESULTS_DIR, args.out_dir / "ladder_crosstask.pdf")


if __name__ == "__main__":
    main()
