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
uv run python scripts/aggregate_multiseed.py
uv run python scripts/aggregate_conformal_multiseed.py
uv run python scripts/aggregate_llm_verifier_search.py
uv run python scripts/compute_roberta_ensemble.py
uv run python scripts/rejected_slice_stats.py
uv run python scripts/make_figures.py
cd paper && latexmk -pdf main.tex
```

Every table and figure regenerates byte-identically from the committed inputs:
the result tables in [data/results/](data/results/) and the per-example model
predictions in [data/cache/](data/cache/). No GPU, no model server, no API key.

Two analyses stand outside this. The alternative escalation gates
(`escalation_gates.py`) score examples in representation space and need the
94 MB encoder cache, which ships as a release asset:

```bash
uv run python scripts/fetch_encoder_cache.py
```

And `measured_latency.py` times a live model, so it is hardware-dependent by
construction — re-running it on a different machine will and should give
different absolute latencies than the ones in the paper's latency table.

## Reproducing from scratch (M-series Mac with MPS, ~2–3 h)

```bash
uv sync

# Stage 1: encoders + selective router + conformal (~2 h)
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

| Appendix | Script | Artifact |
| --- | --- | --- |
| Measured deployment latency | `measured_latency.py` | `measured_latency.{csv,json}` |
| Characterizing the forwarded slice | `slice_characterization.py` | `slice_characterization.{csv,json}` |
| Per-class analysis | `per_class_analysis.py` | `per_class_analysis.json` |
| Alternative escalation gates | `escalation_gates.py` | `escalation_gates.{csv,json}` |
| Verifier family and scale | `gemma_verifier.py`, `size_ladder.py`, `ladder_diagnostics.py` | `gemma_zs.json`, `size_ladder.{csv,json}`, `ladder_diagnostics.json` |
| A non-affective closed-label task (AG News) | `agnews_transfer.py` | `agnews_transfer.{csv,json}` |
| Rejected-slice statistical testing | `rejected_slice_stats.py` | `rejected_slice_stats.{csv,json}` |

The size ladder above 4B runs through a third-party inference API; every
prediction is cached together with its model identifier, serving provider and
run date, so the analysis stage needs no API key.

## Repository layout

```
selective_routing/    # the package
  agents/             # encoder, confidence estimator, verifier slots
  graph/              # the confidence gate and the classify-then-verify graph
  calibration/        # temperature scaling, split-conformal wrappers
  search/             # NSGA-II config space and objective evaluators
  evaluation/         # selective-prediction metrics, cost accounting
  ladder.py           # which models are on the size ladder, and how to address them
  prompts.py          # the zero-shot protocol, shared by every rung and task
  stats.py            # paired McNemar / bootstrap / Stouffer
  paths.py            # where cached predictions live, and in what order to look
scripts/              # entry points: train, search, aggregate, the appendix analyses
data/
  splits/             # frozen calibration and subsample indices
  results/            # the tables the paper prints
  cache/              # per-example model predictions (see data/cache/README.md)
  baselines/          # multi-agent baseline numbers from earlier work
paper/                # LaTeX source, bibliography, figures, compiled PDF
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
