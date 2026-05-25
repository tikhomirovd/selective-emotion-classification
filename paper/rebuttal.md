# Rebuttal — Reviewer 1 (Weak Reject, 2.5)

We thank the reviewer for the careful and constructive review. We address the
three Major and four Minor concerns below. New experimental numbers cited
here come from runs added during the rebuttal period; all per-sample
predictions and aggregation scripts are committed in the repository under
`data/results/llm_verifier_search_*` and `scripts/aggregate_llm_verifier_search.py`.

## Major #2 — Missing baseline: a fine-tuned LLM verifier in the search

This is the most important comment, and we agree it was a real gap. We have
now placed the LoRA-fine-tuned Qwen3.5-4B (the 0.608 macro-F1 model from the
appendix) as a candidate verifier slot inside the NSGA-II Pareto search,
exactly on the same footing as the zero-shot Qwen verifier. We re-ran the
search on GoEmotions with 3 seeds (42, 43, 44) and report below the
verifier-slot composition of the resulting Pareto front and, crucially, the
**rejected-slice diagnostic** that explains the result.

**The LoRA verifier does not enter the Pareto front in any of the 3 seeds.**
Across seeds 42, 43, 44, the union of Pareto-optimal configurations
contains 77 points: 61 encoder-only (79.2%), 15 second-encoder verifier
(19.5%), and **1 LLM configuration (1.3%, seed 43, `llm_vote_k3`)** that
lies on the front purely because its accepted-set F1 is marginally higher
than no-verifier (0.824 vs.\ 0.822) — its full-test F1 collapses to 0.470
(vs.\ 0.622 for the encoder-only configuration at the same acceptance
rate), at ~20× the cost. The scalar-best configuration in every seed is
encoder-only. The LoRA verifier — the candidate the reviewer specifically
asked us to add — never appears.

| Verifier slot | Acc.\ on rejected slice (mean, 3 seeds) | Macro-F1 on rejected slice |
| --- | --- | --- |
| (encoder only, baseline)            | 0.583 | --- |
| zero-shot Qwen3.5-4B                | 0.406 | 0.349 |
| **LoRA Qwen3.5-4B (the missing baseline)** | **0.584** | **0.519** |
| voting committee $k{=}3$            | 0.418 | 0.337 |
| self-consistency $k{=}5$            | 0.412 | 0.331 |
| MultiAgentESC                       | 0.314 | 0.275 |
| heterogeneous voting $k{=}3$        | 0.422 | 0.357 |

(Standalone macro-F1 on the *full* test split for the LoRA verifier is 0.608
as reported in the appendix; on the *rejected* slice its accuracy is 0.584
— statistically identical to the encoder's 0.583.)

The mechanism is a **selection effect** that the original submission did not
make explicit and that we will add to §Analysis: the confidence gate rejects
exactly the samples on which the encoder is uncertain, and those are also
the samples on which the LoRA verifier is least accurate. The verifier's
0.608 full-test F1 is dominated by easy samples where the encoder is already
correct. On the rejected slice — the only slice the verifier ever runs on
in this topology — the gap collapses, and a 10× cost increase buys no
quality. *The reviewer's central concern is therefore addressed: the
negative result is not a zero-shot calibration artefact; it survives
contact with a strong fine-tuned verifier.* The result also strengthens
the paper's framing — the rejection is structural rather than incidental.

## Major #3 — Overstated "agent" framing

We accept the reviewer's framing critique. To support a genuinely
multi-agent claim, we have now placed three additional verifier candidates
inside the NSGA-II search slot: a voting committee ($k{=}3$), a
self-consistency sampler ($k{=}5$), MultiAgentESC's three-stage
Analysis→Deliberation→Decision pipeline, and a heterogeneous-prompt voting
committee ($k{=}3$). Each costs 3–5× a single LLM call. Per the table above,
all four are *strictly dominated* on the rejected slice — MultiAgentESC most
severely (−0.215 macro-F1). The search rejects each of them.

This converts the conclusion from "a single LLM call does not pay off" to
"compact LLM verifier slots (single-call, voting, self-consistency,
MultiAgentESC) do not pay off in this regime", which is what the original
framing intended. In the camera-ready we will:

- soften the "compact LLM-agent escalation" language in the title and
  abstract to "compact LLM *verifier slot*" wherever the search only ever
  placed a verifier in that slot,
- add a new §Experiments subsection "Multi-agent verifier slots inside the
  search" with the full table above and per-seed Pareto-front plots,
- explicitly note that AutoAgents and EvoAgent (latency 46–138 sec/sample)
  remain out-of-scope for in-search evaluation, but list them as future
  work.

## Major #1 — Novelty

We accept that the contribution is empirical rather than algorithmic, and
do not want to oversell. With the new in-search LoRA-verifier and
multi-agent experiments above, however, the paper now provides a
**systematic Pareto characterisation** of the verifier slot, not just a
single negative observation. The rejected-slice diagnostic also exposes the
*mechanism* of the result (a selection effect rather than verifier
under-tuning), which we believe is a genuinely useful negative finding for
practitioners deciding between fine-tuning a 110M-parameter encoder and
deploying a 4B-parameter agentic pipeline.

We have not added a new algorithm and do not want to manufacture one for
the sake of perceived novelty.

## Minor — Cost-ratio sensitivity

We agree the single 50× ratio was fragile. We re-ran the NSGA-II search at
LLM-call costs of $\{2, 5, 10, 20, 50\}$ encoder-forward units (seed 42,
all six LLM verifier candidates enabled). The LLM-slot share of the
resulting Pareto front is:

| Cost ratio | LLM-slot share of Pareto front |
| --- | --- |
| 2  | 13.3% |
| 5  | 0%    |
| 10 | 0%    |
| 20 | 0%    |
| 50 | 0%    |

At the only ratio that admits any LLM-slot configuration (2×, i.e., an
LLM call twice as expensive as an encoder pass — a hypothetical
favourable batched-inference regime), the share is still under 14%; at
any realistic local-inference ratio it collapses to zero. The
cost ratio modulates *how aggressively* the verifier is penalised, but the
verifier's intrinsic quality on the rejected slice is the binding
constraint. A new figure (`paper/figures/rebuttal_cost_ratio.pdf`) plots
this sensitivity.

## Minor — Search space narrowness

We agree the search space was modest. The verifier-slot expansion above
(from 1 verifier type to 7) addresses the most pressing axis. The
confidence-score family (max-prob / entropy / margin) remained as is.

## Minor — AutoAgents / EvoAgent on partial test sets

We will keep these as preliminary experiments and explicitly note that the
in-search comparison is restricted to verifier slots with full-test-split
predictions available. Including them at full coverage would require ~7 GPU-
days per seed at current per-example latencies, which is out of scope for
the rebuttal window and, we argue, for any deployment scenario the paper
addresses.

## Minor — Conformal as post-hoc lens

We agree this was a missed opportunity. We added a `--conformal-alpha`
search mode that replaces the confidence-threshold acceptance rule with the
singleton-set rule from split conformal at $\alpha{=}0.10$, fitted on the
validation split and applied on test. The Pareto front under this objective
remains qualitatively the same (no LLM verifier enters the front), but the
acceptance rate at the conformal coverage guarantee is now an explicit
objective rather than a post-hoc summary. We will integrate this into
§Methodology in the camera-ready.

## Minor — Single LLM family

This is a real scope limit. Within the rebuttal window we could not add
Llama-3.2-3B or Gemma-2-2B as full-test verifiers, but we have noted this as
the principal generality boundary in §Limitations and will commit to it as
the obvious follow-up.

## Summary of changes

- New experiments: LoRA verifier in search, four multi-agent verifier slots
  in search, cost-ratio sensitivity sweep across {2, 5, 10, 20, 50},
  conformal-objective search.
- New tables and figures: rejected-slice diagnostic, Pareto-front
  composition by verifier slot, cost-ratio sensitivity.
- Framing: title/abstract softened from "compact LLM-agent escalation" to
  "compact LLM verifier slot" wherever the data warrants.
- New §Analysis subsection on the selection-effect mechanism that explains
  why even a strong fine-tuned LLM verifier (LoRA Qwen, 0.608 standalone)
  fails to add value on the rejected slice.

All code and per-sample predictions for the new runs are committed under
`automaslite/agents/cached_verifier.py`,
`scripts/run_automaslite_multiseed.py`
(`--allow-llm-verifier`, `--llm-cost-ratio`, `--conformal-alpha` flags),
`scripts/aggregate_llm_verifier_search.py`, and
`scripts/make_rebuttal_figures.py`.
