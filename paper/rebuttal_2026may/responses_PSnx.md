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
