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
