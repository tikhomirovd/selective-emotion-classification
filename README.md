# selective-emotion-classification

Cost-aware selective prediction for closed-label emotion classification:
encoder-first routing with a split-conformal wrapper, evaluated against
compact-LLM verifier slots (including LoRA-fine-tuned Qwen3.5-4B, voting,
self-consistency, MultiAgentESC, heterogeneous voting) in a 3–4B
local-inference regime.

> Paper: *When the Compact LLM Verifier Slot Does Not Pay Off:
> Encoder-First Selective Routing for Closed-Label Emotion Classification* —
> preprint in [paper/main.pdf](paper/main.pdf).

Headline results on Ekman-7 GoEmotions (3 seeds, RoBERTa-base):
- Encoder-first selective router preserves full-test macro-F1: **0.623 ± 0.005** vs. 0.625 baseline, at 1× encoder cost (no LLM calls).
- Accepted subset: macro-F1 = **0.828 ± 0.003** on 22.6 ± 0.4% of the test split.
- Split-conformal at α=0.10: 37% acceptance with macro-F1 = **0.816 ± 0.007** and empirical marginal coverage 0.903 (target ≥ 0.90).
- NSGA-II Pareto search over seven verifier candidates **rejects every LLM-based verifier** on every seed. The strongest LLM verifier (LoRA-fine-tuned Qwen) drops to encoder parity on the rejected slice (0.584 vs. 0.583 accuracy), making its 10× cost ineffective.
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

## Repository layout

```
automaslite/        # Python package (data loaders, agents, calibration, search)
  agents/           # Encoder, Qwen, voting, MAS, cached_verifier wrappers
  search/           # NSGA-II config space + objective evaluators
scripts/            # CLI entry points (train, search, conformal, aggregate, figures)
data/
  splits/           # Frozen calibration index files (commit-tracked)
  results/          # Per-seed and aggregate result tables (commit-tracked)
    conformal/        # Split-conformal per-seed outputs
    multiseed/        # RoBERTa baselines, automaslite outputs
    llm_verifier_search_*  # Verifier-slot expansion + cost-ratio sweep
  baselines/        # Multi-agent baseline numbers from prior thesis work
paper/              # LaTeX source, bibliography, figures, compiled PDF
  rebuttal.md       # Reviewer response notes
```

Model checkpoints are intentionally not committed; the training scripts above
will create them under `experiments/` (gitignored). LoRA adapters for Qwen
are likewise regenerated locally — see Appendix C of the paper for hyper-parameters.

## Datasets

- [GoEmotions](https://huggingface.co/datasets/google-research-datasets/go_emotions) (English, Ekman-7 mapping)
- [EmpatheticDialogues](https://huggingface.co/datasets/bdotloh/empathetic-dialogues-contexts) (English, mapped to Ekman-7)
- [CEDR](https://huggingface.co/datasets/sagteam/cedr_v1) (Russian, Ekman-7)

All three are loaded automatically by `automaslite.data_utils.DatasetWrapper`.

## Citation

```bibtex
@inproceedings{tikhomirov2026selective,
  title={When the Compact LLM Verifier Slot Does Not Pay Off:
         Encoder-First Selective Routing for Closed-Label Emotion Classification},
  author={Tikhomirov, Dmitry and Savchenko, Andrey},
  booktitle={Submitted, 2026},
  year={2026}
}
```

## Acknowledgements

This work originated as part of a Master's thesis at HSE University. The full
thesis includes additional experiments (LoRA fine-tuning, hidden-state probing,
verbalizer sweeps, multi-backbone audits) that are deliberately not included
in this paper-focused repository.

## License

MIT — see [LICENSE](LICENSE).
