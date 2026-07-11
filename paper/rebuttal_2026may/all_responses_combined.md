# ARR 2026 May — Submission 9833 — Author Responses (draft v2)

**The Selection Effect: Why Compact LLM Verifiers for Emotion Classification Fail Behind Encoder Confidence Gates**

Черновик ответов рецензентам (сокращённая версия по фидбеку АС). Блоки самодостаточны и пронумерованы; план выкладки по частям — в README: день 1 — клэрити/позиционирование, день 2 — блоки с новыми экспериментами. Все цифры посчитаны, трассируемость каждой таблицы до скрипта и json/csv — в README.

---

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


---

# Response to Reviewer P3G3 (Overall 1.5)

**Comment:**

We thank the reviewer for the frank feedback on clarity. The concerns are about presentation rather than the method or experiments, and we address each below: a plain-language description of the framework, the Table 1 legend, the label-mapping documentation, and the requested per-emotion statistics (computed during the rebuttal). All clarifications will go into the revised text.

---

## P3G3-1 — Section 3 is hard to read

> Section 3 seems quite hard to read [...] it is also not that easy to grasp the full framework idea in order to replicate it.

The framework in five sentences (the revised §3 will open with these):

1. A fine-tuned encoder (RoBERTa-base) classifies every example and outputs a calibrated confidence score (three scores tested: max-probability, top-2 margin, normalized entropy).
2. If confidence exceeds a threshold θ, the encoder's label is returned ("accepted").
3. Otherwise the example is abstained on, or forwarded to a **verifier** — one of seven candidates (zero-shot Qwen3.5-4B, LoRA Qwen, three multi-agent pipelines, an LLM voting committee, or a second encoder).
4. Each configuration (score, θ, verifier) has quality (accepted-set macro-F1, coverage) and cost (model calls / latency); NSGA-II merely enumerates the Pareto-optimal configurations — it is a tool, not a contribution.
5. Finding: in the high-quality/low-cost region no Pareto-optimal configuration uses a compact-LLM verifier; the "Selection effect" paragraph of §4 explains why.

The per-example procedure is Algorithm 1 (Appendix B). We will restructure §3 around these five steps, add a notation table, and move secondary details (temperature scaling, cost weighting) to the appendix.

---

## P3G3-2 — Figure 1 seems garbled

> It does also not help that Figure 1 seems a bit garbled...

We apologize — the TikZ layout is indeed confusing: the verifier branch wraps around the decision node, and the "yes/no" labels are easy to misread. The intended reading is: Encoder → confidence γ; **γ>θ ("yes")** → accept the encoder's label; **γ≤θ ("no")** → route up to the optional verifier (dashed) or abstain; the gray box below is the alternative conformal accept-rule. We have redrawn it as a strict left-to-right flow and will include the new figure in the revised version.

---

## P3G3-3 — Datasets and label mapping

> ...there is no indication of how the labels mapping was done (seems manually from the appendix, but how?). [I would have added IEMOCAP, MELD or CMU-MOSEI]

**Mapping.** For GoEmotions we use the **official Ekman mapping released by its authors** (Demszky et al., 2020, `ekman_mapping.json`): 28 labels → 6 Ekman + neutral. For EmpatheticDialogues, the 32 situation labels follow the same lexical conventions (furious→anger, terrified→fear, nostalgic→sadness, …); the full 32-line dictionary is in the released code (`automaslite/agents/label_mapper.py`). CEDR's five labels are already an Ekman subset. We will replace "manually specified" with this exact statement and print both mappings as an appendix table.

**IEMOCAP / MELD / CMU-MOSEI** are multimodal benchmarks, while our question is text-only encoder-vs-compact-LLM routing (no compact open LLM consumes the audio channel). Within text we cover three distribution types — social media (GoEmotions), dialogue situations (EmpatheticDialogues, zero-shot), a second language (CEDR) — and, during the rebuttal, a non-emotion task (AG News; see response to gF8J, point 4) with the same conclusion. Text-only MELD is natural future work.

---

## P3G3-4 — Table 1 legend

> ...what each row of the table represents, what are the baselines, what Calls/Latency columns mean.

The revised caption will state:

- **Block 1 "full coverage":** systems labeling every example — the encoder and each LLM/multi-agent baseline standalone. They anchor component quality.
- **Block 2 "selective routers":** systems that may abstain/escalate — the §3 router (main object), a DeBERTa variant, the k=3 encoder ensemble (unanimity acceptance), and the best LLM-verifier configuration found by the search.
- **Block 3:** split-conformal abstention at α∈{0.05,0.10,0.20} — the recommended alternative.
- **Columns:** *Enc./LLM* = average encoder/LLM calls per example; *Rel.lat.* = measured wall-clock per example normalized to one encoder forward; *F1-full* = macro-F1 on all examples; *F1-sel* = macro-F1 on accepted only; *Coverage* = fraction accepted; † = deterministic single-seed LLM baselines.

Every block-2 row is one configuration of the §3 search space; Figure 3 shows the full Pareto front.

---

## P3G3-5 — Which emotions the LLM corrects; which have high encoder confidence

> It would be nice also to get some statistics of which specific emotions where mostly corrected (rightly or wrongly) by the LLM...

Computed during the rebuttal (GoEmotions, seed 42; consistent across seeds). **Confidence by emotion:** joy is the high-confidence class (37% forwarded, mean confidence 0.72); all others are mostly forwarded — disgust 90%, neutral 89%, surprise 88%, anger 85%, sadness 74%, fear 70%. **What LoRA-Qwen changes on the forwarded slice:**

| Gold emotion | n | corrected | corrupted | net |
| --- | --- | --- | --- | --- |
| neutral | 1424 | 362 | 30 | **+332** |
| sadness | 234 | 26 | 26 | 0 |
| fear | 63 | 5 | 10 | −5 |
| disgust | 76 | 2 | 11 | −9 |
| surprise | 506 | 21 | 93 | −72 |
| anger | 594 | 37 | 123 | −86 |
| joy | 760 | 29 | 197 | −168 |

The verifier's gains are almost entirely a neutral bias, cancelled by corruptions of joy/anger/surprise (net −8 over the slice — the statistical tie of Table 2); dominant confusions are neutral↔joy and neutral↔anger for both systems. This table goes into the appendix (`rebuttal_per_class_analysis.py/.json`).

---

## P3G3-6 — Reproducibility

> Reproducibility: 1 = They would not be able to reproduce the results here no matter how hard they tried.

We would respectfully point to Appendix J: the submission links an anonymized repository with the complete pipeline — training scripts, the search, **cached per-example LLM verifier outputs**, frozen split/calibration indices — and a single entry script that regenerates every table and figure in ≈2 hours on one laptop. All datasets are public HuggingFace datasets downloaded automatically by the code (we release no new dataset, so we do not contest the Datasets score). If the reviewer hit an obstacle running the code, we would be glad to fix it during the discussion period.


---

# Response to Reviewer PSnx (Overall 4)

**Comment:**

We thank the reviewer for the careful reading, the accurate framing of the paper as both a negative-results and a decision paper, and the positive assessment. Both raised points are addressed below, with new experimental evidence added during the rebuttal.

---

## PSnx-1 — Positioning wrt each part of the discussed SOTA

> ...I'm missing a positioning of the proposed work wrt to each part of the sota that is discussed.

Agreed; the revision will close each related-work paragraph with an explicit positioning sentence:

- **Multi-agent / AutoMAS search (AutoAgents, EvoAgent, MaAS, BertMAS, MultiAgentESC):** these works *add* LLM agents and search topologies for quality; we take the complementary decision-theoretic view — given a supervised encoder, *when is adding a compact LLM agent Pareto-justified?* — and give the first controlled negative answer for closed-label emotion.
- **Selective / conformal prediction:** we do not extend the theory, we import it — placing abstention rules *in competition with* LLM escalation inside one cost-aware search, which is what licenses the conclusion "abstain, don't escalate".
- **LLM routing (FrugalGPT, RouteLLM, DAAO):** existing routers choose among *generative* LLMs seeing the same query distribution; we route from a supervised *discriminative* encoder, so the forwarded set is a confidence-conditioned subsample on which the LLM's advantage vanishes — the selection effect, undocumented in the routing literature to our knowledge.

---

## PSnx-2 — Why emotion; generality to other closed-label tasks

> I'm lacking a justification of choosing the emotion detection domain as a single use-case. How does the proposed method generalise to other fields?

**Why emotion:** it is where the escalation temptation is strongest — encoders are strong but far from ceiling (macro-F1 ≈0.62), class boundaries are genuinely ambiguous (new annotator analysis: 70% of the forwarded slice has rater plurality ≤0.75), and emotion pipelines run at high volume where a measured 70–1200× per-call latency multiplier matters.

**Generality — new experiment:** during the rebuttal we replicated the pipeline on **AG News** (4-class topic classification, non-affective). The pattern reproduces and is sharper: standalone encoder 0.934 macro-F1 vs zero-shot Qwen 0.812, yet behind the gate the LLM is worse on the forwarded slice at every budget (Δ −0.10…−0.285, McNemar p<10⁻³ for budgets ≥10%), and any escalation degrades end-to-end F1 (0.934 → 0.828 at 50% forwarded). Full table in our response to gF8J (point 4); artifacts `rebuttal_new_task.py`, `rebuttal_new_task_agnews.{json,csv}`.

The transferable added value for any closed-label task with an in-domain encoder is the protocol itself: (1) compare the verifier to the encoder *on the forwarded slice*, not the full test set; (2) sweep the escalation budget before buying LLM inference; (3) prefer conformal abstention or a small encoder ensemble when the slice comparison ties. We will state this protocol explicitly in the conclusion.

---

## PSnx-3 — Dimensional (VAD) emotion models

> ...there's a shift away from Ekman-style categorical models, towards dimensional models (like VAD)...

Fair point; we will add a discussion paragraph with three elements: (1) closed-label categorical prediction remains the deployed interface (moderation queues, call-center routing) and the format of the major text benchmarks, so the decision we inform is current; (2) the mechanism transfers to the dimensional paradigm — with a VAD regressor the same protocol applies via conformal *regression* (escalate when the predicted interval is wide, then paired-test the LLM on that forwarded slice), and the comparison is arguably *harder* for compact LLMs, which are weak at calibrated scalar prediction; (3) we will scope our empirical claims to categorical closed-label emotion (plus, after the rebuttal, one non-emotion closed-label task) and mark VAD escalation as follow-up work.


---

