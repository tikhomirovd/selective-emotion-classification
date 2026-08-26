# Revision change-log — Submission 9833 (ARR May 2026) → EMNLP commit 2935

Every commitment made in the rebuttal and in the response to the meta-review, mapped to the
place in the revised manuscript that delivers it, with the artifact each number comes from.
The paper's conclusions are unchanged; all revisions are additions, rescoping, and exposition.

## Meta-review

| Meta-review point | Where it is now | Artifact |
| --- | --- | --- |
| Generalization: add a dedicated discussion | New §5 "Scope and Generalization": non-affective replication and an explicit claim/no-claim statement; the transferable protocol is folded into §6 and the VAD discussion into the Limitations | — |
| Generalization (a): AG News replication | §5 + Appendix K "A Non-Affective Closed-Label Task", Table 10 | `rebuttal_new_task.py` → `rebuttal_new_task_agnews.{json,csv}` |
| Generalization (b): alternative gates + oracle | §4.2 ("Does the escalation trigger matter?") + Table 2 (lower panel) + Appendix H "Alternative Escalation Gates", Table 6 | `rebuttal_alt_gates.py` → `rebuttal_alt_gates.{json,csv}` |
| Generalization (c): forwarded-slice mechanism | §4.2 "What the forwarded examples are" + Appendix I, Tables 7–8, Fig. 4 | `rebuttal_slice_characterization.py` |
| Deployment costs: measured latency replaces the proxy | §3 "Cost accounting", Table 1 `Rel.lat.` column (now 70–1232×), Appendix G, Table 5 | `rebuttal_measured_latency.py` |
| Alternative escalation strategies | §4.2, Table 2 (lower panel), Appendix H | as above |
| Readability | §3 rewritten (five-step overview + notation table), Figure 1 redrawn, Table 1 legend expanded, label mappings documented, Related Work positioned per strand | — |

## Reviewer gF8J

| Point | Where it is now |
| --- | --- |
| **W1** Other escalation strategies may forward different subsets | §4.2 ("Does the escalation trigger matter?") and Appendix H: six gates (confidence, ensemble disagreement, cross-architecture disagreement, learned router, kNN novelty, Mahalanobis) plus an error oracle, at five matched budgets, three seeds. Jaccard overlap with the confidence gate drops to 0.20, yet the tie persists; the oracle gives LoRA-Qwen only +0.003 (p=0.38). The two-regime reading is stated explicitly: at large budgets the verifier binds, at small budgets the router binds (oracle 0.694 vs. best implementable 0.624 vs. encoder-only 0.618). |
| **W2** Characterize the forwarded examples | §4.2 and Appendix I: join to the raw multi-rater GoEmotions release (5427/5427). Forwarded vs. accepted: plurality 0.713 vs. 0.882 (p<10⁻¹⁶⁹), full agreement 24.8% vs. 64.4%, minority share 40.1% vs. 16.4%, kNN novelty 0.535 vs. 0.347. Fig. 4 bins the slice by agreement and shows encoder and verifier accuracy moving together. Appendix J adds the per-class corrections/corruptions. |
| **W3** Measured deployment cost | §3 and Appendix G: 70× (LoRA Qwen) to 1232× (self-consistency k=5). Table 1 now reports measured ratios; the sole LLM Pareto endpoint is ≈516× rather than the previously estimated ≈106×. The text states that the 10× proxy biased the search *toward* LLM verifiers and that Table 2 is cost-independent. |
| **W4** Another closed-label task | §5 and Appendix K: AG News, three encoder seeds (the rebuttal reported one). Encoder 0.936±0.003, zero-shot Qwen 0.812; the LLM is worse on the forwarded slice at every budget (Δ −0.063…−0.277, significant for budgets ≥10%) and end-to-end F1 falls 0.936 → 0.829 at a 50% budget. |
| **W5** Soften general conclusions | Abstract and §1 rescoped to "inference-time 3–4B verifiers, base encoders, closed-label classification, **uncertainty-triggered escalation**"; contribution (ii) now names the gates and the oracle; a claim/no-claim statement opens the Limitations. The title's scoping is unchanged, as promised. Gemma3-4B is added as a second LLM family (§4.2, Appendix L). |

## Reviewer P3G3

| Point | Where it is now |
| --- | --- |
| **W1** §3 hard to read | §3 opens with the five-step plain-language description promised in the rebuttal, states that NSGA-II is a tool rather than a contribution, and moves search and cost details to Appendix B. Notation is tabulated in Appendix A (Table 3). |
| **W2** Figure 1 garbled | Figure 1 redrawn as a strict left-to-right pipeline: encoder → confidence → gate, "yes" to accept, "no" to the optional verifier or abstention, with the conformal rule as a separate lane. No wrapped or backtracking edges. |
| **W3** Datasets and label mapping | New Appendix M "Label Mappings" prints the GoEmotions 28→7 grouping (the authors' official Ekman mapping), the full EmpatheticDialogues 32→7 dictionary, CEDR, and AG News, and notes the mapping is fixed before any experiment and identical for encoder and LLM. The phrase "manually specified mapping" is gone. Text-only scope (vs. IEMOCAP/MELD/CMU-MOSEI) is stated in the Limitations. |
| **W4** Table 1 legend | Caption now names the three blocks, defines every column (Enc./LLM calls, Rel.lat., F1-full, F1-sel, Coverage), explains † and ‡, and says each Block-2 row is one configuration of the §3 search space. |
| **W5** Per-emotion statistics | Appendix J (Table 9): per-class forwarding rate, mean confidence, encoder accuracy, and what LoRA-Qwen changes — neutral +315 net, cancelled by joy/anger/surprise −308, total −8, i.e. the aggregate tie decomposed. Top confusions are described in the same appendix. |
| **W6** Reproducibility | Appendix R extended: each appendix analysis is mapped to its script and cached artifact, and all of them recompute offline. |

## Reviewer PSnx

| Point | Where it is now |
| --- | --- |
| **W1** Positioning wrt each SOTA strand | §2 is now three labelled paragraphs, each ending with an explicit positioning sentence (multi-agent search / selective-conformal-deferral / LLM routing). Learning-to-defer and model cascades are cited, since the paper now includes a learned router. |
| **W2** Why emotion; generality | §5 opens with why emotion is a favorable test of the escalation hypothesis, then gives the AG News replication; the transferable three-step protocol closes §6. |
| **W3** Dimensional (VAD) models | Limitations: categorical prediction is still the deployed interface and the format of the major text benchmarks; the protocol transfers to a VAD regressor via conformal regression (escalate on wide intervals, compare on the forwarded slice); we mark the experiment as not run. |

## New experiments run for this revision

- **AG News on three encoder seeds.** `scripts/rebuttal_new_task.py` now takes `--seed`; splits and the cached Qwen predictions stay frozen, so only fine-tuning randomness varies (the GoEmotions protocol). Seeds 43 and 44 were trained for this revision; the seed-42 numbers reproduce the rebuttal exactly.
- **Per-class corrections recomputed and persisted.** The corrected/corrupted table reported in the rebuttal was computed inline and not stored; `scripts/rebuttal_per_class_analysis.py` now computes it for LoRA-Qwen and zero-shot Qwen over three seeds and writes it to `rebuttal_per_class_analysis.json` (`per_class_corrections`). Seed-42 values match the rebuttal answer.
- **Mechanism figure.** `scripts/make_rebuttal_figures.py` gained `render_agreement_bins()` → `paper/figures/agreement_bins.pdf`.

## Notes for the supervisor

- **Numbers.** Table 1 is unchanged from the reviewed version (encoder 0.623±0.005). All gate and slice analyses run on the released per-example outputs of the verifier-slot search runs, whose encoder-only macro-F1 is 0.618±0.004; this is stated once, in Appendix H, so the two figures cannot be read as a contradiction.
- **Length.** The body (§1–§6) runs about sixteen lines past five pages. Cut in this order if more room is needed: (1) the last paragraph of §4.2 on the two budget regimes, keeping only the oracle sentence, (2) the DeBERTa/CEDR sentence in §4.1, which duplicates Table 1, (3) the opening clause of §5 on why emotion is a favorable setting, (4) the "What we do and do not claim" paragraph in §5, whose content is repeated in the Limitations. The Limitations, Ethics, references and appendices do not count toward the limit.
- **Camera-ready switch.** `\usepackage[review]{acl}` → `\usepackage{acl}` and uncomment the author block at the top of `main.tex`.
