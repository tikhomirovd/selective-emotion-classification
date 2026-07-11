# Response to Reviewer gF8J (Overall 3.5)

**Comment:**

We thank the reviewer for the thoughtful and constructive review. We ran new experiments for every concern raised; all scripts and per-example outputs are committed to the anonymized repository (`scripts/rebuttal_*.py`, `data/results/rebuttal_*`).

---

## gF8J-1 — Other escalation strategies may generate different forwarded subsets

> Other escalation strategies—disagreement estimation, uncertainty decomposition, representation-space novelty, or learned routing—may generate substantially different forwarded subsets. [...] the experiments demonstrate that confidence-based routing exhibits this phenomenon, but not necessarily that the phenomenon is inherent to inference-time verification.

We tested this directly, implementing five escalation strategies from the reviewer's list plus an oracle upper bound: (a) 3-seed ensemble disagreement; (b) cross-architecture RoBERTa-vs-DeBERTa disagreement; (c) a learned router (logistic regression on calibrated confidence features, fit on validation; test AUC 0.76); (d) kNN novelty in encoder embedding space (k=10); (e) Mahalanobis distance to the nearest class centroid; (f) an **oracle** forwarding exactly the encoder's errors — the upper bound for *any* escalation strategy. All seven cached verifiers were re-scored under each gate at matched budgets (3 encoder seeds, paired McNemar + Stouffer as in Appendix C).

The forwarded subsets genuinely differ (Jaccard vs the confidence gate down to 0.20), yet the selection effect persists under every gate. At the paper's operating budget (~67% forwarded), mean over 3 seeds:

| Escalation gate | Best verifier (LoRA-Qwen) Δ | p | All other LLM verifiers Δ |
| --- | --- | --- | --- |
| confidence (paper) | −0.002 | 0.64 | −0.165 … −0.272, all p<10⁻³ |
| ensemble disagreement | −0.002 | 0.65 | −0.165 … −0.272 |
| cross-arch. disagreement | −0.002 | 0.62 | −0.165 … −0.272 |
| learned router | −0.004 | 0.49 | −0.167 … −0.265 |
| kNN novelty | −0.005 | 0.35 | −0.176 … −0.292 |
| Mahalanobis | −0.002 | 0.69 | −0.173 … −0.286 |
| **oracle (perfect router)** | **+0.003** | **0.38** | −0.141 … −0.242 |

The oracle row is the strongest evidence: even a router that forwards *exactly* the encoder's errors extracts no significant gain from the best compact-LLM verifier. The bottleneck is not the trigger but the verifier's conditional accuracy on hard examples. For transparency: at a small 20% budget, disagreement/learned gates do give LoRA small significant slice gains (+0.030…+0.044), but end-to-end macro-F1 (0.616–0.624) stays within seed noise of encoder-only (0.618) and of the k=3 ensemble (0.622 at 3× cost, vs ≈15× measured for the LLM hybrid) — the frontier conclusion is unchanged. We will add this table as an appendix.

Script/data: `rebuttal_alt_gates.py`, `rebuttal_alt_gates.{json,csv}`.

---

## gF8J-2 — Characterize the forwarded examples

> [...] are these primarily ambiguous emotions, annotation errors, minority classes, or distributional outliers? Without such analysis, the mechanism remains plausible rather than demonstrated.

We joined the test split to the **raw multi-rater GoEmotions release** (per-example annotator votes, join coverage 5427/5427). The forwarded slice is simultaneously more ambiguous, more minority-heavy, and more novel (mean over 3 seeds):

| Property | Forwarded | Accepted | Significance |
| --- | --- | --- | --- |
| annotator plurality agreement | 0.713 | 0.882 | Mann–Whitney p<10⁻¹⁶⁹ |
| full annotator agreement rate | 24.8% | 64.4% | — |
| raters supporting the gold label | 0.706 | 0.878 | — |
| minority-class share (not joy/neutral) | 40.1% | 16.4% | — |
| embedding novelty (mean kNN dist.) | 0.535 | 0.347 | p≈0 |

Binning the forwarded slice by annotator agreement shows *why* no same-taxonomy verifier helps — encoder and verifier accuracy rise and fall together with human agreement:

| Annotator plurality | share | Encoder | LoRA-Qwen | zero-shot Qwen |
| --- | --- | --- | --- | --- |
| ≤0.50 | 14% | 0.400 | 0.419 | 0.362 |
| 0.50–0.75 | 56% | 0.549 | 0.560 | 0.391 |
| 0.75–1.00 | 5% | 0.727 | 0.677 | 0.473 |
| 1.00 | 25% | 0.746 | 0.713 | 0.449 |

70% of the slice has plurality ≤0.75: the dominant failure source is irreducible label ambiguity, not a knowledge gap a compact LLM could fill. We will add both tables to the paper.

Script/data: `rebuttal_slice_characterization.py`, `rebuttal_slice_characterization.{json,csv}`.

---

## gF8J-3 — Measured deployment costs instead of the abstract proxy

> [...] reporting actual latency or energy measurements would make the conclusions substantially more convincing.

Agreed — we now report measurements from the same machine that produced all paper results (Apple Silicon; MPS encoders, Ollama LLMs):

| System | s/example | ratio to encoder |
| --- | --- | --- |
| RoBERTa-base (bs=1 / bs=32) | 0.0072 / 0.0051 | 1× |
| zero-shot Qwen3.5-4B | 0.74 | 102× |
| LoRA Qwen3.5-4B | 0.50 | 70× |
| zero-shot Gemma3-4B | 1.53 | 212× |
| voting k=3 | 5.34 | 738× |
| self-consistency k=5 | 8.91 | 1232× |
| MultiAgentESC | 7.12 | 984× |
| heterogeneous voting k=3 | 5.32 | 735× |

The 10× proxy inside the search *understates* the measured gap by 1–2 orders of magnitude, i.e., the search was biased **in favor of** LLM verifiers, so the negative result holds a fortiori (the cost-ratio sweep {2–50} in §4.2 covers the transition). More fundamentally, Table 2 makes the result cost-independent: on the forwarded slice no compact LLM beats the encoder even at zero cost. We lack energy instrumentation, but on fixed hardware wall-clock and call counts are monotone proxies. This table will be added next to the proxy definition.

Script/data: `rebuttal_measured_latency.py`, `rebuttal_measured_latency.{json,csv}`.

---

## gF8J-4 — Another closed-label task

> Demonstrating similar behaviour in another closed-label classification task would strengthen the argument that the phenomenon is methodological rather than domain-specific.

We ran the full pipeline on **AG News** (4-class topic classification; non-affective, encoder-strong): RoBERTa-base fine-tuned with the paper's recipe (stratified 20k train), zero-shot Qwen3.5-4B on a stratified 2k test subsample, margin-gate budget sweep. Standalone both are competent — encoder macro-F1 **0.934**, Qwen **0.812** (parse failures 0.0) — but behind the gate the LLM is worse on the forwarded slice at every budget, and escalation monotonically degrades the frontier:

| Budget | n | Enc. acc. | Qwen acc. | Δ | McNemar p | Hybrid full F1 |
| --- | --- | --- | --- | --- | --- | --- |
| 5% | 100 | 0.500 | 0.400 | −0.100 | 0.20 | 0.929 |
| 10% | 200 | 0.625 | 0.450 | −0.175 | 7·10⁻⁴ | 0.917 |
| 20% | 400 | 0.748 | 0.463 | −0.285 | 10⁻¹⁶ | 0.876 |
| 30% | 600 | 0.813 | 0.537 | −0.277 | 10⁻²⁷ | 0.848 |
| 50% | 1000 | 0.876 | 0.672 | −0.204 | 10⁻³⁵ | 0.828 |

(Encoder-only full F1 = 0.934; single seed — we can add seeds during the discussion period.) The pattern is *stronger* than on GoEmotions: a 0.81-F1 standalone LLM drops to 0.40–0.67 accuracy on confidence-conditioned slices — supporting the methodological reading.

Script/data: `rebuttal_new_task.py`, `rebuttal_new_task_agnews.{json,csv}`, frozen split `agnews_rebuttal_seed42.json`.

---

## gF8J-5 — Softening general conclusions

> I would also encourage softening several statements that currently read as general conclusions about compact LLM verification.

We agree, and propose the following concrete edits (the two most load-bearing places):

- **Abstract:** "*Practitioners building closed-label emotion pipelines should prefer encoder ensembles and conformal abstention over LLM escalation*" → "*…should prefer encoder ensembles and conformal abstention over **uncertainty-gated escalation to compact (3–4B) LLM verifiers***"; and the scope sentence gains the trigger dimension: "*Our conclusion is scoped to inference-time 3–4B LLM verifiers, base encoders, closed-label emotion classification, **and uncertainty-triggered escalation rules***".
- **Contribution (ii), Introduction:** "*we show that no compact LLM verifier improves the high-quality low-cost Pareto frontier*" → "*we show that no compact LLM verifier improves the high-quality low-cost Pareto frontier **when escalation is triggered by encoder uncertainty — confidence, disagreement, learned-router, or novelty gates (and an error-oracle upper bound)***", citing the new experiment of gF8J-1.

The title's scoping ("…Behind Encoder Confidence Gates") stays. We also added a second LLM family during the rebuttal — zero-shot Gemma3-4B, same protocol: standalone macro-F1 0.353 (vs Qwen 0.429), rejected-slice Δ −0.261, p≈0 (`rebuttal_gemma_zs.json`) — so the conclusion is not Qwen-specific.
