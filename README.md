# selective-emotion-classification

Cost-aware selective prediction for closed-label emotion classification:
encoder-first routing with a split-conformal wrapper, evaluated against
LLM verifier slots (LoRA-fine-tuned Qwen3.5-4B, voting, self-consistency,
MultiAgentESC, heterogeneous voting, a second encoder), under six escalation
gates plus an error oracle, and across a verifier size ladder from 4B local
inference to a closed frontier model.

This is the code for the **EMNLP 2026** paper *The Selection Effect: Why
Compact LLM Verifiers for Emotion Classification Fail Behind Encoder Confidence
Gates* (Dmitry Tikhomirov, Andrey Savchenko). The compiled manuscript is in
[paper/main.pdf](paper/main.pdf).

Headline results on Ekman-7 GoEmotions (3 seeds, RoBERTa-base):
- Encoder-first selective router keeps the encoder's full-test macro-F1 (**0.623 ± 0.005**, it abstains and never overrides) and reaches macro-F1 = **0.828 ± 0.003** on the 22.6 ± 0.4% of the test split it accepts, at 1× encoder cost and no LLM calls.
- Split-conformal at α=0.10: 36.6 ± 2.3% singleton acceptance with macro-F1 = **0.817 ± 0.005** and empirical marginal coverage 0.905 ± 0.008 (target ≥ 0.90).
- NSGA-II Pareto search over seven verifier candidates **rejects every LLM-based verifier** on every seed. The strongest one (LoRA-fine-tuned Qwen) only ties the encoder on the forwarded slice (0.584 ± 0.012 vs. 0.586 ± 0.014, Δ = −0.002, p = 0.68); the rest lose 0.16–0.27 accuracy there.
- The tie survives all six escalation gates we tried (confidence, ensemble and cross-architecture disagreement, a learned router, kNN and Mahalanobis novelty) and an **error oracle** that forwards exactly the encoder's mistakes (Δ = +0.003, p = 0.38).
- **Scale does not rescue the verifier.** Holding the protocol fixed from 4B to 397B-A17B open weights and up to a closed frontier model, the slice deficit stays flat (Δ ∈ [−0.221, −0.181]) and end-to-end hybrid macro-F1 *falls* (0.600 → 0.566 at a 20% budget, against 0.618 ± 0.004 encoder-only). The same ladder rises on AG News (0.812 → 0.885), ED (0.564 → 0.650) and Russian CEDR (0.746 → 0.827) — the bottleneck is GoEmotions' labelling convention, not model capability.
- Measured cost: one compact-LLM call is 70–102× an encoder forward, a multi-call committee 735–1232×.
- The pattern is not affect-specific: on AG News the encoder scores 0.936 ± 0.003 against zero-shot Qwen's 0.812, and escalation degrades end-to-end quality monotonically (0.936 → 0.829 at a 50% budget).
- DeBERTa-v3-base robustness check reproduces verifier rejection: F1-full = **0.614 ± 0.005**, F1-accepted = **0.760 ± 0.012**.

(Full setup is described in [paper/main.pdf](paper/main.pdf); README is just a
quick-start.)

## Reproducing the paper from committed numbers (no GPU, ~30 s)

```bash
uv sync
uv run python scripts/aggregate_automaslite_multiseed.py
uv run python scripts/aggregate_conformal_multiseed.py
uv run python scripts/aggregate_llm_verifier_search.py
uv run python scripts/compute_roberta_ensemble.py
uv run python scripts/make_paper_figures.py
uv run python scripts/make_rebuttal_figures.py
cd paper && latexmk -pdf main.tex
```

Outputs `paper/main.pdf`, byte-close to the committed copy. All input CSVs
and JSONs live under [data/results/](data/results/) and are commit-tracked.

## Reproducing from scratch (M-series Mac with MPS, ~2–3 h)

```bash
uv sync

# Stage 1: encoders + AutoMAS-lite + conformal (~2 h)
bash scripts/run_paper_overnight.sh

# Stage 2: verifier-slot expansion across seeds (~30 min with Qwen3.5-4B cached)
#          produces data/results/llm_verifier_search_*.{json,csv}
#          and the LoRA rejected-slice numbers
bash scripts/run_cost_ratio_sweep.sh

# Stage 3: DeBERTa-v3-base robustness check (~45 min)
bash scripts/run_deberta_addendum.sh
```

Each stage is idempotent — every step skips if its target file already
exists, so partial runs resume cleanly. Stage 2 requires a local Ollama
serving `qwen2.5:4b` (or compatible) and a LoRA adapter on the same backbone;
see [scripts/run_cost_ratio_sweep.sh](scripts/run_cost_ratio_sweep.sh) for
exact endpoints.

## Appendix analyses

Each appendix analysis has one script and one cached artifact under
[data/results/](data/results/), so every appendix table recomputes offline
without re-running a model:

| Appendix | Script |
| --- | --- |
| Measured deployment latency | `scripts/rebuttal_measured_latency.py` |
| Characterizing the forwarded slice | `scripts/rebuttal_slice_characterization.py` |
| Per-class analysis | `scripts/rebuttal_per_class_analysis.py` |
| Alternative escalation gates | `scripts/rebuttal_alt_gates.py` |
| Verifier family and scale | `scripts/rebuttal_gemma_verifier.py`, `scripts/rebuttal_size_ladder.py`, `scripts/rebuttal_ladder_diagnostics.py` |
| A non-affective closed-label task (AG News) | `scripts/rebuttal_new_task.py` |

The size ladder above 4B runs through a third-party inference API; every
prediction is cached together with its model identifier, serving provider and
run date, so the analysis stage needs no API key.

## Repository layout

```
selective_routing/        # Python package (data loaders, agents, calibration, search)
  agents/           # Encoder, Qwen, voting, MAS, cached_verifier wrappers
  search/           # NSGA-II config space + objective evaluators
scripts/            # CLI entry points (train, search, conformal, aggregate, figures)
data/
  splits/           # Frozen calibration index files (commit-tracked)
  results/          # Per-seed and aggregate result tables (commit-tracked)
    conformal/        # Split-conformal per-seed outputs
    multiseed/        # RoBERTa baselines, selective_routing outputs
    llm_verifier_search_*  # Verifier-slot expansion + cost-ratio sweep
    rebuttal_*        # Appendix analyses: gates, slice, per-class, latency,
                      #   AG News, second LLM family, size ladder
  baselines/        # Multi-agent baseline numbers from prior thesis work
paper/              # LaTeX source, bibliography, figures, compiled PDF
  rebuttal.md          # Reviewer response notes
  rebuttal_2026may/    # ARR May 2026 responses and the revision change-log
```

Model checkpoints are intentionally not committed; the training scripts above
will create them under `experiments/` (gitignored). LoRA adapters for Qwen
are likewise regenerated locally — see the *LoRA Fine-Tuning Details* appendix
of the paper for hyper-parameters.

## Datasets

- [GoEmotions](https://huggingface.co/datasets/google-research-datasets/go_emotions) (English, Ekman-7 mapping)
- [EmpatheticDialogues](https://huggingface.co/datasets/bdotloh/empathetic-dialogues-contexts) (English, mapped to Ekman-7)
- [CEDR](https://huggingface.co/datasets/sagteam/cedr_v1) (Russian, Ekman-7)

All three are loaded automatically by `selective_routing.data_utils.DatasetWrapper`.

## Citation

```bibtex
@inproceedings{tikhomirov2026selection,
  title={The Selection Effect: Why Compact LLM Verifiers for Emotion
         Classification Fail Behind Encoder Confidence Gates},
  author={Tikhomirov, Dmitry and Savchenko, Andrey},
  booktitle={Proceedings of the 2026 Conference on Empirical Methods in
             Natural Language Processing (EMNLP)},
  year={2026}
}
```

## License

MIT — see [LICENSE](LICENSE).
