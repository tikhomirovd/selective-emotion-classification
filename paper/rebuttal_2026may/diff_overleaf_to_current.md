# Дифф: из текущего Overleaf в актуальную версию

Пошаговый список правок, превращающих **`overleaf.tex`** (то, что сейчас в проекте,
330 строк, 17 разделов) в актуальный `paper/main.tex` (939 строк, 26 разделов).
Ничего не переписано «новой версией» — каждая правка показана как БЫЛО → СТАЛО.

Тексты вытащены из файлов программно, не набирались руками.

## Легенда

- **ЗАМЕНИТЬ** — найти блок БЫЛО, заменить на блок СТАЛО целиком.
- **ВСТАВИТЬ** — в текущей версии этого нет, добавить в указанное место.
- В блоках СТАЛО строки, начинающиеся с `%`, — это **закомментированный оригинал**:
  он остаётся в файле, чтобы правка была видна. Так что «закомментить» отдельно
  ничего не надо, всё уже внутри блока СТАЛО.

## Два этапа в одном диффе

Текущий Overleaf отстал на две итерации, поэтому правки помечены:

| Метка | Что это |
| --- | --- |
| `ревизия` | правка от 2026-08-03, закрывавшая замечания gF8J / P3G3 / PSnx |
| `лестница` | правка от 2026-08-24: лестница размеров и межзадачный контроль |

Если научник хочет смотреть только новое — это блоки с меткой `лестница`.

---

### 1. Преамбула: строка `\documentclass`

**Этап:** `чистка`  
**Строки в `overleaf.tex`:** 1–2  
**Действие:** **ЗАМЕНИТЬ**

**БЫЛО**

```latex
%23\textsuperscript{1}Central University,
23%\documentclass[11pt]{article}
```

**СТАЛО**

```latex
\documentclass[11pt]{article}
```

---

### 2. Заголовок: альтернативы в комментариях

**Этап:** `лестница`  
**Строки в `overleaf.tex`:** 24–23  
**Действие:** **ВСТАВИТЬ**

**Куда:** после строки `\usetikzlibrary{arrows.meta, positioning, fit, shapes.geometric}`

```latex
% ---------------------------------------------------------------------------
% TITLE -- decide with supervisor. The size ladder (Appendix~\ref{sec:gemma})
% now spans 4B to 397B open weights plus a closed frontier model, and the slice
% deficit is flat across that whole range, so "compact" names the models we
% started from rather than the boundary we found. The cross-task control shows
% the boundary is the label convention, not model size. To switch, comment the
% live line above and uncomment one of these.
%
% ALT-1 (scale-neutral; smallest edit, keeps the rest of the framing):
% \title{The Selection Effect: Why LLM Verifiers for Emotion Classification Fail Behind Encoder Confidence Gates}
%
% ALT-2 (leads with the ladder's finding):
% \title{The Selection Effect: Scale Does Not Fix LLM Verification Behind Encoder Confidence Gates}
%
% ALT-3 (leads with the boundary the cross-task control identifies):
% \title{The Selection Effect: Label Conventions, Not Model Scale, Decide Whether an LLM Verifier Helps Behind a Confidence Gate}
% ---------------------------------------------------------------------------
```

---

### 3. Abstract

**Этап:** `ревизия + лестница`  
**Строки в `overleaf.tex`:** 38–39  
**Действие:** **ЗАМЕНИТЬ**

**БЫЛО**

```latex
Is a compact LLM verifier cost-effective for closed-label emotion classification when a supervised encoder is already available? We formulate inference-time escalation as cost-aware selective routing: an encoder predicts first, and only low-confidence examples may be forwarded to a verifier. We run a Pareto search over confidence scores, thresholds, and seven verifier slots, including zero-shot Qwen3.5-4B, LoRA-tuned Qwen, voting, self-consistency, MultiAgentESC-style routing, heterogeneous voting, and a second encoder. Across three-seed RoBERTa experiments, DeBERTa robustness checks, and an additional Russian XLM-R diagnostic, no compact-LLM verifier improves the high-quality low-cost frontier. The mechanism is a selection effect: encoder confidence gating forwards a conditional slice on which compact LLMs perform no better than the encoder itself, or substantially worse, erasing any standalone LLM advantage. Encoder-only confidence gating, split-conformal singleton acceptance, and a small RoBERTa ensemble are strictly preferable alternatives. Practitioners building closed-label emotion pipelines should prefer encoder ensembles and conformal abstention over LLM escalation. Scale does not rescue the verifier: holding the protocol fixed from 4B to 397B open weights and up to a closed frontier model leaves the slice deficit flat and makes end-to-end quality worse, while the same ladder rises on three other tasks — so what escalation needs behind the gate is a learned labelling convention, not a larger model. Supervised verifiers above 4B and training-time uses remain outside this study.
% Our conclusion is scoped to inference-time 3–4B LLM verifiers, base encoders, and closed-label emotion classification; larger LLMs and training-time uses remain outside the present study. %no compact-LLM verifier improves the high-quality low-cost frontier. The mechanism is a selection effect: the router forwards a conditional slice on which compact LLMs are no better than, or substantially worse than, the encoder. The strongest LLM verifier, LoRA-Qwen, is statistically tied with the encoder on the rejected slice it would actually handle (paired accuracy difference $-0.002{\pm}0.002$, McNemar $p=0.68$) while requiring a costly additional LLM call. Encoder-only confidence gating, split-conformal singleton acceptance, and a small RoBERTa ensemble provide stronger low-cost alternatives. Our conclusion is scoped to inference-time 3-4B LLM verifiers, base encoders, and closed-label emotion classification.
```

**СТАЛО**

```latex
%Is a compact LLM verifier cost-effective for closed-label emotion classification when a supervised encoder is already available? We formulate inference-time escalation as cost-aware selective routing: an encoder predicts first, and only low-confidence examples may be forwarded to a verifier. We run a Pareto search over confidence scores, thresholds, and seven verifier slots, including zero-shot Qwen3.5-4B, LoRA-tuned Qwen, voting, self-consistency, MultiAgentESC-style routing, heterogeneous voting, and a second encoder. Across three-seed RoBERTa experiments, DeBERTa robustness checks, and an additional Russian XLM-R diagnostic, no compact-LLM verifier improves the high-quality low-cost frontier. The mechanism is a selection effect: encoder confidence gating forwards a conditional slice on which compact LLMs perform no better than the encoder itself, or substantially worse, erasing any standalone LLM advantage. Encoder-only confidence gating, split-conformal singleton acceptance, and a small RoBERTa ensemble are strictly preferable alternatives. Practitioners building closed-label emotion pipelines should prefer encoder ensembles and conformal abstention over LLM escalation. Our conclusion is scoped to inference-time 3–4B LLM verifiers, base encoders, and closed-label emotion classification; larger LLMs and training-time uses remain outside the present study. %no compact-LLM verifier improves the high-quality low-cost frontier. The mechanism is a selection effect: the router forwards a conditional slice on which compact LLMs are no better than, or substantially worse than, the encoder. The strongest LLM verifier, LoRA-Qwen, is statistically tied with the encoder on the rejected slice it would actually handle (paired accuracy difference $-0.002{\pm}0.002$, McNemar $p=0.68$) while requiring a costly additional LLM call. Encoder-only confidence gating, split-conformal singleton acceptance, and a small RoBERTa ensemble provide stronger low-cost alternatives. Our conclusion is scoped to inference-time 3-4B LLM verifiers, base encoders, and closed-label emotion classification.
% SCOPE SENTENCE became false once the size ladder was run: the study now
% covers 4B to 397B open weights plus a closed frontier model, and a
% cross-task control. Only the final sentence changed. Original:
% Is a compact LLM verifier cost-effective for closed-label emotion classification when a supervised encoder is already available? We formulate inference-time escalation as cost-aware selective routing: an encoder predicts first, and only uncertain examples (via confidence, disagreement, or novelty gates) may be forwarded to a verifier. We run a Pareto search over thresholds and seven verifier slots, including zero-shot Qwen3.5-4B, LoRA-tuned Qwen, voting, self-consistency, MultiAgentESC-style routing, heterogeneous voting, and a second encoder. Across three-seed RoBERTa experiments, DeBERTa robustness checks, and an additional Russian LLM-R diagnostic, no compact-LLM verifier improves the high-quality low-cost frontier. The mechanism is a selection effect: encoder gating forwards a conditional slice on which compact LLMs perform no better than the encoder itself, or substantially worse, erasing any standalone LLM advantage. Measured latency (70–1200× overhead) confirms our cost proxy was conservative, favoring LLM verifiers. Encoder-only gating, split-conformal acceptance, and a small RoBERTa ensemble are strictly preferable alternatives. Practitioners should prefer these over LLM escalation. Our conclusion is scoped to inference-time 3–4B LLM verifiers, base encoders, and closed-label classification; larger LLMs and training-time uses remain outside this study.
Is a compact LLM verifier cost-effective for closed-label emotion classification when a supervised encoder is already available? We formulate inference-time escalation as cost-aware selective routing: an encoder predicts first, and only uncertain examples (via confidence, disagreement, or novelty gates) may be forwarded to a verifier. We run a Pareto search over thresholds and seven verifier slots, including zero-shot Qwen3.5-4B, LoRA-tuned Qwen, voting, self-consistency, MultiAgentESC-style routing, heterogeneous voting, and a second encoder. Across three-seed RoBERTa experiments, DeBERTa robustness checks, and an additional Russian LLM-R diagnostic, no compact-LLM verifier improves the high-quality low-cost frontier. The mechanism is a selection effect: encoder gating forwards a conditional slice on which compact LLMs perform no better than the encoder itself, or substantially worse, erasing any standalone LLM advantage. Measured latency (70–1200× overhead) confirms our cost proxy was conservative, favoring LLM verifiers. Encoder-only gating, split-conformal acceptance, and a small RoBERTa ensemble are strictly preferable alternatives. Practitioners should prefer these over LLM escalation. Scale does not rescue the verifier: holding the protocol fixed from 4B to 397B open weights and up to a closed frontier model leaves the slice deficit flat and makes end-to-end quality worse, while the same ladder rises on three other tasks — so what escalation needs behind the gate is a learned labelling convention, not a larger model. Supervised verifiers above 4B and training-time uses remain outside this study.


% Is a compact LLM verifier cost-effective for closed-label emotion classification when a supervised encoder is already available? We formulate inference-time escalation as cost-aware selective routing: an encoder predicts first, and only uncertain examples -- selected by confidence, disagreement, learned-router, or novelty gates -- may be forwarded to a verifier. We run a Pareto search over thresholds and seven verifier slots, including zero-shot Qwen3.5-4B, LoRA-tuned Qwen, voting, self-consistency, MultiAgentESC-style routing, heterogeneous voting, and a second encoder. Across three-seed RoBERTa experiments, DeBERTa robustness checks, a second LLM family, and an additional Russian XLM-R diagnostic, no compact-LLM verifier improves the high-quality low-cost frontier. The mechanism is a selection effect: encoder gating forwards a conditional slice on which compact LLMs are no better than the encoder itself, or substantially worse, erasing any standalone LLM advantage. That slice is dominated by annotation ambiguity (annotator agreement $0.713$ vs.\ $0.882$ on accepted examples), which explains why a same-taxonomy verifier cannot recover it, and the pattern replicates on a non-affective closed-label task. Measured latency ($70$-$1232\times$ overhead) confirms that our cost proxy was conservative, favoring LLM verifiers. Encoder-only gating, split-conformal acceptance, and a small RoBERTa ensemble are strictly preferable. Our conclusion is scoped to inference-time 3--4B LLM verifiers, base encoders, closed-label classification, and uncertainty-triggered escalation; larger LLMs and training-time uses remain outside this study.
```

---

### 4. §1 Introduction: вопрос, формализация, вклады

**Этап:** `ревизия`  
**Строки в `overleaf.tex`:** 45–51  
**Действие:** **ЗАМЕНИТЬ**

**БЫЛО**

```latex
In this paper, we ask a crisp, falsifiable question: given a fine-tuned encoder, does any inference-time compact LLM verifier (up to 4B parameters) improve the practical cost-quality frontier for closed-label emotion classification? We define compact LLM as a 3–4B model run locally; this is the parameter range typically proposed for low-overhead escalation. Once the verifier requires a substantially larger model, the premise of cheap correction changes.

The answer is not obvious. Compact LLMs can inject label descriptions and reasoning traces without supervised training, which may help under domain shift. Conversely, a supervised encoder has a strong inductive advantage on a fixed label set, and each LLM call is expensive. We hypothesize that encoder confidence gating creates a selection effect: the examples forwarded to a verifier are those where the encoder is uncertain, but encoder uncertainty and LLM-correctability are not the same condition; compact LLMs may perform no better than the encoder on this slice even when they outperform it globally.

We formalize escalation as cost-aware selective routing: the encoder predicts first; only low-confidence examples may be forwarded to an optional verifier. Using NSGA-II multi-objective search over confidence scores, thresholds, and seven verifier slots, including zero-shot and LoRA-tuned Qwen3.5-4B, voting, self-consistency, MultiAgentESC-style routing, heterogeneous voting, and a second encoder, we search for Pareto-efficient configurations trading off accepted-set macro-F1, coverage under a 5\% error budget, and inference cost.

This paper makes three contributions. First, we formalize compact-LLM verification as a cost-aware selective-routing problem. Second, across three seeds, two English encoder families, and multiple verifier designs, we show that no compact LLM verifier improves the high-quality low-cost Pareto frontier. Third, we identify the mechanism: confidence gating selects a slice on which compact LLMs are no better than, or significantly worse than, the encoder, erasing any standalone LLM advantage. Encoder-only confidence gating, split-conformal abstention, and a small encoder ensemble are strictly preferable alternatives. Our result is conditional: it applies when an in-domain supervised encoder is available and escalation is triggered by encoder uncertainty; larger LLMs and training-time use remain outside scope.
```

**СТАЛО**

```latex
% In this paper, we ask a crisp, falsifiable question: given a fine-tuned encoder, does any inference-time compact LLM verifier (up to 4B parameters) improve the practical cost-quality frontier for closed-label emotion classification? We define compact LLM as a 3–4B model run locally; this is the parameter range typically proposed for low-overhead escalation. Once the verifier requires a substantially larger model, the premise of cheap correction changes.

% The answer is not obvious. Compact LLMs can inject label descriptions and reasoning traces without supervised training, which may help under domain shift. Conversely, a supervised encoder has a strong inductive advantage on a fixed label set, and each LLM call is expensive. We hypothesize that encoder confidence gating creates a selection effect: the examples forwarded to a verifier are those where the encoder is uncertain, but encoder uncertainty and LLM-correctability are not the same condition; compact LLMs may perform no better than the encoder on this slice even when they outperform it globally.

In this paper, we ask a crisp, falsifiable question: given a fine-tuned encoder, does any inference-time compact LLM verifier improve the practical cost-quality frontier for closed-label emotion classification? By compact we mean a 3--4B model run locally, the range typically proposed for low-overhead escalation; once the verifier needs a substantially larger model, the premise of cheap correction changes. The answer is not obvious: compact LLMs can inject label descriptions and reasoning traces without supervised training, whereas a supervised encoder has a strong inductive advantage on a fixed label set and each LLM call is expensive. We hypothesize that uncertainty gating creates a \emph{selection effect}: the forwarded examples are those where the encoder is uncertain, but encoder uncertainty and LLM-correctability are not the same condition, so compact LLMs may be no better than the encoder there even when they outperform it globally.

% We formalize escalation as cost-aware selective routing: the encoder predicts first; only low-confidence examples may be forwarded to an optional verifier. Using NSGA-II multi-objective search over confidence scores, thresholds, and seven verifier slots, including zero-shot and LoRA-tuned Qwen3.5-4B, voting, self-consistency, MultiAgentESC-style routing, heterogeneous voting, and a second encoder, we search for Pareto-efficient configurations trading off accepted-set macro-F1, coverage under a 5\% error budget, and inference cost.

We formalize escalation as cost-aware selective routing: the encoder predicts first, and only uncertain examples may be forwarded to an optional verifier. NSGA-II multi-objective search over confidence scores, thresholds, and seven verifier slots -- zero-shot and LoRA-tuned Qwen3.5-4B, voting, self-consistency, MultiAgentESC-style routing, heterogeneous voting, and a second encoder -- returns configurations trading off accepted-set macro-F1, coverage under a 5\% error budget, and inference cost. So that the conclusion does not hinge on one trigger, every verifier is additionally evaluated under six escalation gates (confidence, ensemble and cross-architecture disagreement, a learned router, $k$NN and Mahalanobis novelty) and under an error oracle that upper-bounds any routing rule.

% This paper makes three contributions. First, we formalize compact-LLM verification as a cost-aware selective-routing problem. Second, across three seeds, two English encoder families, and multiple verifier designs, we show that no compact LLM verifier improves the high-quality low-cost Pareto frontier. Third, we identify the mechanism: confidence gating selects a slice on which compact LLMs are no better than, or significantly worse than, the encoder, erasing any standalone LLM advantage. Encoder-only confidence gating, split-conformal abstention, and a small encoder ensemble are strictly preferable alternatives. Our result is conditional: it applies when an in-domain supervised encoder is available and escalation is triggered by encoder uncertainty; larger LLMs and training-time use remain outside scope.

This paper makes four contributions. First, we formalize compact-LLM verification as a cost-aware selective-routing problem. Second, across three encoder seeds, two encoder families, two LLM families, seven verifier designs, and six escalation gates plus an oracle, no compact LLM verifier improves the high-quality low-cost Pareto frontier. Third, we demonstrate rather than postulate the mechanism: the forwarded slice is defined by annotation ambiguity, minority classes, and representation-space novelty, and encoder and verifier accuracy rise and fall together with human annotator agreement, so a same-taxonomy verifier has little to recover. Fourth, the pattern replicates on a non-affective closed-label task, which makes it methodological rather than affect-specific, and we distill it into a three-step evaluation protocol. The result is conditional: it applies when an in-domain encoder is available and escalation is triggered by encoder uncertainty.

% OPTIONAL (decide with supervisor): promote the size ladder and its
% cross-task control to a fifth contribution. The paragraph above is still
% factually correct as written, so this is a framing choice, not a fix.
% To use it, comment the paragraph above and uncomment this one.
% This paper makes five contributions. First, we formalize compact-LLM verification as a cost-aware selective-routing problem. Second, across three encoder seeds, two encoder families, two LLM families, seven verifier designs, and six escalation gates plus an oracle, no compact LLM verifier improves the high-quality low-cost Pareto frontier. Third, we demonstrate rather than postulate the mechanism: the forwarded slice is defined by annotation ambiguity, minority classes, and representation-space novelty, and encoder and verifier accuracy rise and fall together with human annotator agreement, so a same-taxonomy verifier has little to recover. Fourth, a size ladder that holds the protocol fixed and varies only verifier scale -- $4$B to $397$B open weights and a closed frontier model -- leaves the deficit flat while the same ladder rises on three other tasks, locating the boundary at the labelling convention rather than at model size. Fifth, the pattern replicates on a non-affective closed-label task, which makes it methodological rather than affect-specific, and we distill it into a three-step evaluation protocol. The result is conditional: it applies when an in-domain encoder is available and escalation is triggered by encoder uncertainty.
```

---

### 5. §2 Related Work

**Этап:** `ревизия`  
**Строки в `overleaf.tex`:** 67–69  
**Действие:** **ЗАМЕНИТЬ**

**БЫЛО**

```latex
Our work connects three lines of research. First, AutoAgents, EvoAgent, and MaAS search over LLM-agent roles and topologies, mostly for open-ended reasoning and code generation~\cite{chen2024autoagents,yuan2025evoagent,zhang2025maas}; recent analyses question whether such graphs justify their overhead~\cite{xu2026rethinking}. Emotion-oriented MAS systems such as BertMAS and MultiAgentESC motivate our multi-call baselines~\cite{baban2025bertmas,xu2025multiagentesc}. Second, selective prediction provides empirical abstention mechanisms, while conformal prediction provides finite-sample set-coverage guarantees~\cite{geifman2017selective,guo2017calibration,vovk2005algorithmic,angelopoulos2023gentle,romano2020aps}. Third, LLM routing work such as FrugalGPT, RouteLLM, and DAAO studies cost-aware model selection~\cite{chen2024frugalgpt,ong2025routellm,su2026daao}. These works route among generative LLMs or API endpoints and implicitly assume that all candidates share the same input distribution; our setting breaks this assumption by routing from a supervised discriminative encoder, which means the forwarded slice is a confidence-conditioned subsample rather than a random query, creating the selection effect we study. 
%Third, LLM routing work such as FrugalGPT, RouteLLM, and DAAO studies cost-aware model selection~\cite{chen2024frugalgpt,ong2025routellm,su2026daao}. These works route among generative LLMs or API endpoints, whereas our setting routes from a supervised discriminative encoder to optional compact LLM verifiers under a closed label space. 
Prior emotion classification on GoEmotions~\cite{demszky2020goemotions} and EmpatheticDialogues~\cite{rashkin2019empathetic} has relied on supervised encoders (RoBERTa~\cite{liu2019roberta}, DeBERTa~\cite{he2023deberta}); we fix a base-size encoder to isolate the routing question.
```

**СТАЛО**

```latex
% Our work connects three lines of research. First, AutoAgents, EvoAgent, and MaAS search over LLM-agent roles and topologies, mostly for open-ended reasoning and code generation~\cite{chen2024autoagents,yuan2025evoagent,zhang2025maas}; recent analyses question whether such graphs justify their overhead~\cite{xu2026rethinking}. Emotion-oriented MAS systems such as BertMAS and MultiAgentESC motivate our multi-call baselines~\cite{baban2025bertmas,xu2025multiagentesc}. Second, selective prediction provides empirical abstention mechanisms, while conformal prediction provides finite-sample set-coverage guarantees~\cite{geifman2017selective,guo2017calibration,vovk2005algorithmic,angelopoulos2023gentle,romano2020aps}. Third, LLM routing work such as FrugalGPT, RouteLLM, and DAAO studies cost-aware model selection~\cite{chen2024frugalgpt,ong2025routellm,su2026daao}. These works route among generative LLMs or API endpoints and implicitly assume that all candidates share the same input distribution; our setting breaks this assumption by routing from a supervised discriminative encoder, which means the forwarded slice is a confidence-conditioned subsample rather than a random query, creating the selection effect we study. 
% %Third, LLM routing work such as FrugalGPT, RouteLLM, and DAAO studies cost-aware model selection~\cite{chen2024frugalgpt,ong2025routellm,su2026daao}. These works route among generative LLMs or API endpoints, whereas our setting routes from a supervised discriminative encoder to optional compact LLM verifiers under a closed label space. 
% Prior emotion classification on GoEmotions~\cite{demszky2020goemotions} and EmpatheticDialogues~\cite{rashkin2019empathetic} has relied on supervised encoders (RoBERTa~\cite{liu2019roberta}, DeBERTa~\cite{he2023deberta}); we fix a base-size encoder to isolate the routing question.

Our work connects three lines of research, and we state our position with respect to each.

\textbf{Multi-agent systems and agent search.} AutoAgents, EvoAgent, and MaAS search over LLM-agent roles and topologies for open-ended reasoning and code generation~\cite{chen2024autoagents,yuan2025evoagent,zhang2025maas}; recent analyses question whether such graphs justify their overhead~\cite{xu2026rethinking}. Emotion-oriented systems such as BertMAS and MultiAgentESC motivate our multi-call baselines~\cite{baban2025bertmas,xu2025multiagentesc}. These works \emph{add} agents to improve quality; we take the complementary decision-theoretic view -- given an existing supervised encoder, when is adding a compact LLM agent Pareto-justified? -- and give the first controlled negative answer for closed-label emotion.

\textbf{Selective prediction, deferral, and conformal inference.} Rejection has been studied since \citet{chow1970reject}, through selective classifiers~\cite{elyaniv2010selective,geifman2017selective}, calibration~\cite{guo2017calibration}, learning to defer~\cite{madras2018deferral,mozannar2020defer}, model cascades~\cite{varshney2022cascading}, and conformal prediction~\cite{vovk2005algorithmic,angelopoulos2023gentle,romano2020aps}. We do not extend this theory; we import it, placing abstention \emph{in direct competition} with LLM escalation inside one cost-aware search, which is what licenses the conclusion: when abstention dominates, do not escalate.

\textbf{LLM routing.} FrugalGPT, RouteLLM, and DAAO study cost-aware model selection~\cite{chen2024frugalgpt,ong2025routellm,su2026daao}, choosing among generative LLMs that all see the same input distribution. We instead route \emph{from} a supervised discriminative encoder, so the forwarded set is an uncertainty-conditioned subsample rather than a random query, and on it the compact LLM's advantage disappears -- a selection effect not, to our knowledge, documented in the routing literature.

Prior work on GoEmotions~\cite{demszky2020goemotions} and EmpatheticDialogues~\cite{rashkin2019empathetic} relies on supervised encoders~\cite{liu2019roberta,he2023deberta}; we fix a base-size encoder to isolate the routing question.
```

---

### 6. Figure 1: перерисованная схема (P3G3-W2)

**Этап:** `ревизия`  
**Строки в `overleaf.tex`:** 73–96  
**Действие:** **ЗАМЕНИТЬ**

**БЫЛО**

```latex
\begin{figure}[t]
\centering
\begin{tikzpicture}[
  font=\footnotesize,
  node distance=4mm and 4mm,
  block/.style={draw, rounded corners, minimum height=7mm, minimum width=14mm, align=center, inner sep=2pt},
  opt/.style={draw, rounded corners, minimum height=7mm, minimum width=14mm, align=center, dashed, inner sep=2pt},
  branch/.style={draw, rounded corners, minimum height=7mm, minimum width=18mm, align=center, fill=gray!10, inner sep=2pt},
  arr/.style={-{Latex[length=1.5mm]}}
]
\node[block] (A) {[A]\\Encoder};
\node[block, right=of A] (B) {[B]\\Confidence};
\node[diamond, draw, aspect=2, right=of B, inner sep=1pt] (G) {$\gamma{>}\theta$?};
\node[opt, above right=2mm and 4mm of G] (C) {[C]\\Verifier};
\node[block, below right=2mm and 4mm of G] (D) {[D]\\Decision};
\node[branch, below=6mm of B] (CP) {Conformal wrapper: $S(x){=}\{y : p_y\!\geq\!1\!-\hat{q}\}$};
\draw[arr] (A) - (B);
\draw[arr] (B) - (G);
\draw[arr] (G) - node[above, font=\scriptsize] {no} (C);
\draw[arr] (G) - node[below, font=\scriptsize] {yes} (D);
\draw[arr] (C.east) -| ++(4mm,0) |- (D.east);
\draw[arr, dashed] (A.south) - ++(0,-2mm) -| (CP.north);
\end{tikzpicture}
\caption{Selective routing with an optional compact LLM verifier. In the high-quality low-cost Pareto region, Pareto-efficient configurations are encoder-first and do not use compact LLM verifiers.}
```

**СТАЛО**

```latex
% \begin{figure}[t]
% \centering
% \begin{tikzpicture}[
%   font=\footnotesize,
%   node distance=4mm and 4mm,
%   block/.style={draw, rounded corners, minimum height=7mm, minimum width=14mm, align=center, inner sep=2pt},
%   opt/.style={draw, rounded corners, minimum height=7mm, minimum width=14mm, align=center, dashed, inner sep=2pt},
%   branch/.style={draw, rounded corners, minimum height=7mm, minimum width=18mm, align=center, fill=gray!10, inner sep=2pt},
%   arr/.style={-{Latex[length=1.5mm]}}
% ]
% \node[block] (A) {[A]\\Encoder};
% \node[block, right=of A] (B) {[B]\\Confidence};
% \node[diamond, draw, aspect=2, right=of B, inner sep=1pt] (G) {$\gamma{>}\theta$?};
% \node[opt, above right=2mm and 4mm of G] (C) {[C]\\Verifier};
% \node[block, below right=2mm and 4mm of G] (D) {[D]\\Decision};
% \node[branch, below=6mm of B] (CP) {Conformal wrapper: $S(x){=}\{y : p_y\!\geq\!1\!-\hat{q}\}$};
% \draw[arr] (A) - (B);
% \draw[arr] (B) - (G);
% \draw[arr] (G) - node[above, font=\scriptsize] {no} (C);
% \draw[arr] (G) - node[below, font=\scriptsize] {yes} (D);
% \draw[arr] (C.east) -| ++(4mm,0) |- (D.east);
% \draw[arr, dashed] (A.south) - ++(0,-2mm) -| (CP.north);
% \end{tikzpicture}
% \caption{Selective routing with an optional compact LLM verifier. In the high-quality low-cost Pareto region, Pareto-efficient configurations are encoder-first and do not use compact LLM verifiers.}
% \label{fig:pipeline}
% \end{figure}

\begin{figure}[t]
\centering
\resizebox{\columnwidth}{!}{%
\begin{tikzpicture}[
  font=\footnotesize,
  box/.style={draw, rounded corners, minimum height=8mm, align=center, inner sep=3pt},
  opt/.style={box, dashed},
  arr/.style={-{Latex[length=1.6mm]}}
]
% main lane
\node[box] (enc) at (0,0) {Encoder\\$f_\theta(x)$};
\node[box] (conf) at (2.6,0) {Confidence\\$\gamma=\phi(p)$};
\node[diamond, draw, aspect=1.5, inner sep=1pt] (gate) at (5.1,0) {$\gamma>\theta_c$};
\node[box] (acc) at (8.2,0.95) {accept $\hat{y}$};
\node[opt] (ver) at (8.2,-0.95) {verifier $g(x)$\\or abstain $\bot$};
\draw[arr] (enc) -- (conf);
\draw[arr] (conf) -- (gate);
\draw[arr] (gate.east) -- ++(0.35,0) |- node[pos=0.72, above, font=\scriptsize] {yes} (acc.west);
\draw[arr] (gate.east) -- ++(0.35,0) |- node[pos=0.72, below, font=\scriptsize] {no} (ver.west);
% conformal lane
\node[box, fill=gray!10, text width=86mm, align=left, inner sep=5pt] (cp) at (4.4,-2.7)
  {\emph{Conformal alternative to the gate:} accept $\hat{y}$ iff
   $S(x)=\{y: p_y \ge 1-\hat{q}\}$ is a singleton, else abstain};
\draw[arr, dashed] (enc.south) -- (cp.north -| enc.south);
\end{tikzpicture}}
\caption{Selective routing with an optional compact LLM verifier, read strictly left to right. The encoder scores every example; confident examples are accepted; the rest are either abstained on or forwarded to one verifier slot. The gray lane is the conformal acceptance rule we evaluate as a principled alternative to the heuristic threshold. Our finding is that in the high-quality low-cost Pareto region the surviving configurations are encoder-first and leave the verifier slot empty.}
```

---

### 7. §3 Methodology: формализация и cost proxy

**Этап:** `ревизия`  
**Строки в `overleaf.tex`:** 100–102  
**Действие:** **ЗАМЕНИТЬ**

**БЫЛО**

```latex
Let $f_\theta$ be a fine-tuned encoder producing logits $\ell \in \mathbb{R}^K$ over a closed Ekman-style label set ($K=7$ in our main experiments)~\cite{ekman1971universals}. We evaluate selective routing pipelines (Fig.~\ref{fig:pipeline}) with four components: (i)~temperature-scaled encoder probabilities $p = \mathrm{softmax}(\ell/T)$ with $T$ fit on validation data~\cite{guo2017calibration}; (ii)~a normalized confidence score $\gamma \in [0,1]$, one of margin $p_{(1)}-p_{(2)}$, max probability $p_{(1)}$, or entropy-derived confidence $1-H(p)/\log K$; (iii)~an optional compact LLM verifier $g$ invoked only when $\gamma$ falls below threshold $\theta_c$; (iv)~a decision rule returning the encoder label if $\gamma > \theta_c$, the verifier label if invoked, or $\bot$ (abstain) otherwise. For verifier configurations, escalated examples are treated as accepted predictions unless the decision rule abstains; for no-verifier configurations, low-confidence examples are abstained. The resulting per-example inference path is summarized in Algorithm~\ref{alg:router} in Appendix~\ref{app:router}.

A configuration $c$ specifies the confidence score, threshold $\theta_c \in [0.30, 0.99]$, verifier slot $g \in \{\varnothing,\text{Qwen3.5-4B},\dots\}$, and a temperature-scaling switch. We optimize the multi-objective vector $\mathbf{F}(c) = \bigl(F_{1,\text{acc}}(c),\; \text{Cov}_{5\%}(c),\; -\text{cost}(c)\bigr)$, where $F_{1,\text{acc}}$ is macro-F1 on accepted validation examples and $\text{Cov}_{5\%}$ is accepted-example coverage (not conformal set coverage): the acceptance rate under a $5\%$ empirical accepted-error constraint (set to $0$ when violated). The NSGA-II search, a convenient continuous-threshold multi-objective optimizer, uses a conservative normalized cost proxy: one encoder call costs $1.0$, confidence computation $0.1$, and one compact-LLM classification call $10.0$ weighted by call rate. This proxy is intentionally conservative: by underestimating the true wall-clock gap (approximately 50× per Qwen call locally), any negative result on the Pareto front holds a fortiori under realistic cost ratios (see an explicit cost-ratio sweep at Section~\ref{subsec:ablation}). %This proxy deliberately underestimates the measured local wall-clock gap (approximately $50\times$ per Qwen call on our Apple-Silicon/Ollama setup), making the comparison favorable to LLM verifiers. %Tables additionally report measured relative latency and model-call counts for interpretability. %As the search space is low-dimensional, NSGA-II should be viewed as a convenient continuous-threshold multi-objective optimizer.
```

**СТАЛО**

```latex
% Let $f_\theta$ be a fine-tuned encoder producing logits $\ell \in \mathbb{R}^K$ over a closed Ekman-style label set ($K=7$ in our main experiments)~\cite{ekman1971universals}. We evaluate selective routing pipelines (Fig.~\ref{fig:pipeline}) with four components: (i)~temperature-scaled encoder probabilities $p = \mathrm{softmax}(\ell/T)$ with $T$ fit on validation data~\cite{guo2017calibration}; (ii)~a normalized confidence score $\gamma \in [0,1]$, one of margin $p_{(1)}-p_{(2)}$, max probability $p_{(1)}$, or entropy-derived confidence $1-H(p)/\log K$; (iii)~an optional compact LLM verifier $g$ invoked only when $\gamma$ falls below threshold $\theta_c$; (iv)~a decision rule returning the encoder label if $\gamma > \theta_c$, the verifier label if invoked, or $\bot$ (abstain) otherwise. For verifier configurations, escalated examples are treated as accepted predictions unless the decision rule abstains; for no-verifier configurations, low-confidence examples are abstained. The resulting per-example inference path is summarized in Algorithm~\ref{alg:router} in Appendix~\ref{app:router}.

% A configuration $c$ specifies the confidence score, threshold $\theta_c \in [0.30, 0.99]$, verifier slot $g \in \{\varnothing,\text{Qwen3.5-4B},\dots\}$, and a temperature-scaling switch. We optimize the multi-objective vector $\mathbf{F}(c) = \bigl(F_{1,\text{acc}}(c),\; \text{Cov}_{5\%}(c),\; -\text{cost}(c)\bigr)$, where $F_{1,\text{acc}}$ is macro-F1 on accepted validation examples and $\text{Cov}_{5\%}$ is accepted-example coverage (not conformal set coverage): the acceptance rate under a $5\%$ empirical accepted-error constraint (set to $0$ when violated). The NSGA-II search, a convenient continuous-threshold multi-objective optimizer, uses a conservative normalized cost proxy: one encoder call costs $1.0$, confidence computation $0.1$, and one compact-LLM classification call $10.0$ weighted by call rate. This proxy is intentionally conservative: by underestimating the true wall-clock gap (approximately 50× per Qwen call locally), any negative result on the Pareto front holds a fortiori under realistic cost ratios (see an explicit cost-ratio sweep at Section~\ref{subsec:ablation}). %This proxy deliberately underestimates the measured local wall-clock gap (approximately $50\times$ per Qwen call on our Apple-Silicon/Ollama setup), making the comparison favorable to LLM verifiers. %Tables additionally report measured relative latency and model-call counts for interpretability. %As the search space is low-dimensional, NSGA-II should be viewed as a convenient continuous-threshold multi-objective optimizer.

\textbf{The pipeline in five steps.} (1)~A fine-tuned encoder classifies every example and outputs a calibrated confidence score. (2)~If the confidence exceeds a threshold $\theta_c$, the encoder's label is returned (\emph{accepted}). (3)~Otherwise the example is abstained on or \emph{forwarded} to one of seven verifiers: zero-shot Qwen3.5-4B, LoRA-tuned Qwen, an LLM voting committee, self-consistency, two multi-agent pipelines, or a second encoder. (4)~Each configuration -- score, threshold, verifier slot -- has a quality (accepted-set macro-F1, coverage) and a cost (model calls, latency), and NSGA-II enumerates the Pareto-optimal ones; the optimizer is a tool, not a contribution. (5)~No Pareto-optimal configuration in the high-quality low-cost region uses a compact-LLM verifier, and Section~\ref{subsec:mechanism} explains why. Notation is in Appendix Table~\ref{tab:notation}, the per-example path in Appendix Algorithm~\ref{alg:router}.

\textbf{Formally}, let $f_\theta$ produce logits $\ell \in \mathbb{R}^K$ over a closed Ekman-style label set ($K=7$)~\cite{ekman1971universals} and $p = \mathrm{softmax}(\ell/T)$ be its temperature-scaled posterior, $T$ fit on validation data~\cite{guo2017calibration}. The gate score is $\gamma = \phi(p) \in [0,1]$, with $\phi$ one of margin $p_{(1)}-p_{(2)}$, max probability $p_{(1)}$, or entropy-derived confidence $1-H(p)/\log K$. A configuration $c$ specifies $\phi$, the threshold $\theta_c \in [0.30,0.99]$, the verifier slot, and a temperature switch; we optimize $\mathbf{F}(c) = \bigl(F_{1,\text{acc}}(c),\; \text{Cov}_{5\%}(c),\; -\text{cost}(c)\bigr)$, where $F_{1,\text{acc}}$ is macro-F1 on accepted validation examples and $\text{Cov}_{5\%}$ is the acceptance rate under a $5\%$ empirical accepted-error constraint (set to $0$ when violated), not conformal set coverage.

\textbf{Cost accounting.} The search prices one encoder call at $1.0$, confidence computation at $0.1$, and one compact-LLM call at $10.0$, weighted by the call rate. The proxy is deliberately favorable to LLM verifiers: measured on the machine that produced all results, one compact-LLM call costs $70$-$102\times$ an encoder forward and a multi-call committee $735$-$1232\times$ (Appendix Table~\ref{tab:latency}). A negative result under the proxy therefore holds a fortiori under deployment cost; Section~\ref{subsec:mechanism} adds a cost-ratio sweep, and the comparison of Table~\ref{tab:rejected_slice} is cost-independent altogether. Remaining hyperparameters: Appendix~\ref{sec:setup}.
```

---

### 8. Table 1: легенда и строки (P3G3-W4)

**Этап:** `ревизия`  
**Строки в `overleaf.tex`:** 109–109  
**Действие:** **ЗАМЕНИТЬ**

**БЫЛО**

```latex
\caption{Main quality-cost comparison. GE/ED cells are mean$\pm$std over seeds $\{42,43,44\}$ unless marked $^{\dagger}$ (deterministic single-seed LLM baseline). Rel.\ latency is local wall-clock normalized to one encoder forward; Enc./LLM columns are model calls per example. Coverage denotes accepted examples (heuristic gate, conformal singleton, or ensemble unanimity). $^{\ddagger}$ is the sole LLM-slot Pareto endpoint (seed 43), retained as a maximum-cost endpoint; CEDR conformal rows are in Appendix Table~\ref{tab:conformal_full}. The single Qwen ED result uses a 7-shot prompt.}
```

**СТАЛО**

```latex
% \caption{Main quality-cost comparison. GE/ED cells are mean$\pm$std over seeds $\{42,43,44\}$ unless marked $^{\dagger}$ (deterministic single-seed LLM baseline). Rel.\ latency is local wall-clock normalized to one encoder forward; Enc./LLM columns are model calls per example. Coverage denotes accepted examples (heuristic gate, conformal singleton, or ensemble unanimity). $^{\ddagger}$ is the sole LLM-slot Pareto endpoint (seed 43), retained as a maximum-cost endpoint; CEDR conformal rows are in Appendix Table~\ref{tab:conformal_full}. The single Qwen ED result uses a 7-shot prompt.}

\caption{Main quality-cost comparison. \emph{Block~1}: full-coverage systems, which label every example and anchor each component's standalone quality. \emph{Block~2}: selective routers, which may abstain or escalate; each row is one configuration of the search space of Section~\ref{sec:method} (full front: Appendix Fig.~\ref{fig:pareto_verifiers}). \emph{Block~3}: the split-conformal rule we recommend instead of escalation. \emph{Enc.}/\emph{LLM}: model calls per example. \emph{Rel.lat.}: measured wall-clock per example relative to one encoder forward (Appendix Table~\ref{tab:latency}). $F_{1,\text{full}}$/$F_{1,\text{sel}}$: macro-F1 over all/accepted examples. \emph{Coverage}: accepted fraction (gate, conformal singleton, or ensemble unanimity). Cells are mean$\pm$std over seeds $\{42,43,44\}$ unless marked $^{\dagger}$ (deterministic single-seed LLM baseline); $^{\ddagger}$ is the sole LLM-slot Pareto endpoint (seed 43), a maximum-cost endpoint. The Qwen ED result uses a 7-shot prompt.}
```

---

### 9. Table 1: легенда и строки (P3G3-W4) (2)

**Этап:** `ревизия`  
**Строки в `overleaf.tex`:** 118–127  
**Действие:** **ЗАМЕНИТЬ**

**БЫЛО**

```latex
\multicolumn{10}{l}{\emph{Full-coverage (no abstention)}} \\
RoBERTa FT            & 1 & 0 & $1\times$  & $0.623{\pm}0.005$ & -- & -- & $0.493{\pm}0.004$ & -- & -- \\
Qwen3.5-4B (single)$^{\dagger}$   & 0 & 1 & $50\times$ & 0.429 & -- & -- & 0.558 & -- & -- \\
Voting $k=3^{\dagger}$          & 0 & 3 & $150\times$& 0.416 & -- & -- & -- & -- & -- \\
Self-cons. $k=5^{\dagger}$      & 0 & 5 & $250\times$& 0.415 & -- & -- & -- & -- & -- \\
Heterog. voting $k=3^{\dagger}$ & 0 & 3 & $150\times$& 0.442 & -- & -- & -- & -- & -- \\
MultiAgentESC$^{\dagger}$         & 0 & 3 & $150\times$& 0.341 & -- & -- & -- & -- & -- \\
LoRA Qwen3.5-4B$^{\dagger}$       & 0 & 1 & $50\times$ & 0.608 & -- & -- & 0.534 & -- & -- \\
\midrule
\multicolumn{10}{l}{\emph{Selective routers}} \\
```

**СТАЛО**

```latex
% \multicolumn{10}{l}{\emph{Full-coverage (no abstention)}} \\
\multicolumn{10}{l}{\emph{Block 1: full-coverage systems (no abstention)}} \\
RoBERTa FT            & 1 & 0 & $1\times$  & $0.623{\pm}0.005$ & -- & -- & $0.493{\pm}0.004$ & -- & -- \\
% Qwen3.5-4B (single)$^{\dagger}$   & 0 & 1 & $50\times$ & 0.429 & -- & -- & 0.558 & -- & -- \\
% Voting $k=3^{\dagger}$          & 0 & 3 & $150\times$& 0.416 & -- & -- & -- & -- & -- \\
% Self-cons. $k=5^{\dagger}$      & 0 & 5 & $250\times$& 0.415 & -- & -- & -- & -- & -- \\
% Heterog. voting $k=3^{\dagger}$ & 0 & 3 & $150\times$& 0.442 & -- & -- & -- & -- & -- \\
% MultiAgentESC$^{\dagger}$         & 0 & 3 & $150\times$& 0.341 & -- & -- & -- & -- & -- \\
% LoRA Qwen3.5-4B$^{\dagger}$       & 0 & 1 & $50\times$ & 0.608 & -- & -- & 0.534 & -- & -- \\
Qwen3.5-4B (single)$^{\dagger}$   & 0 & 1 & $102\times$ & 0.429 & -- & -- & 0.558 & -- & -- \\
Voting $k=3^{\dagger}$          & 0 & 3 & $738\times$& 0.416 & -- & -- & -- & -- & -- \\
Self-cons. $k=5^{\dagger}$      & 0 & 5 & $1232\times$& 0.415 & -- & -- & -- & -- & -- \\
Heterog. voting $k=3^{\dagger}$ & 0 & 3 & $735\times$& 0.442 & -- & -- & -- & -- & -- \\
MultiAgentESC$^{\dagger}$         & 0 & 3 & $984\times$& 0.341 & -- & -- & -- & -- & -- \\
LoRA Qwen3.5-4B$^{\dagger}$       & 0 & 1 & $70\times$ & 0.608 & -- & -- & 0.534 & -- & -- \\
\midrule
% \multicolumn{10}{l}{\emph{Selective routers}} \\
\multicolumn{10}{l}{\emph{Block 2: selective routers (may abstain or escalate)}} \\
```

---

### 10. Table 1: строки роутеров и conformal-блок

**Этап:** `ревизия`  
**Строки в `overleaf.tex`:** 131–133  
**Действие:** **ЗАМЕНИТЬ**

**БЫЛО**

```latex
Sole LLM-slot Pareto endpoint$^{\ddagger}$ & 1 & 2.09 & $\approx106\times$ & 0.470 & 0.824 & 0.221 & -- & -- & -- \\
\midrule
\multicolumn{10}{l}{\emph{Split-conformal abstention sweep (3 seeds, marginal)}} \\
```

**СТАЛО**

```latex
% Sole LLM-slot Pareto endpoint$^{\ddagger}$ & 1 & 2.09 & $\approx106\times$ & 0.470 & 0.824 & 0.221 & -- & -- & -- \\
Sole LLM-slot Pareto endpoint$^{\ddagger}$ & 1 & 2.09 & $\approx516\times$ & 0.470 & 0.824 & 0.221 & -- & -- & -- \\
\midrule
% \multicolumn{10}{l}{\emph{Split-conformal abstention sweep (3 seeds, marginal)}} \\
\multicolumn{10}{l}{\emph{Block 3: split-conformal abstention sweep (3 seeds, marginal)}} \\
```

---

### 11. §3: абзац про conformal

**Этап:** `ревизия`  
**Строки в `overleaf.tex`:** 142–142  
**Действие:** **ЗАМЕНИТЬ**

**БЫЛО**

```latex
The NSGA-II search optimizes a heuristic threshold; its accepted-error guarantee is empirical and may not hold on test. As a principled abstention alternative we also evaluate split-conformal prediction~\cite{angelopoulos2023gentle}. On a calibration set, we compute nonconformity scores $s_i = 1 - p_{y_i}$; where $\hat{q}$ is the $\lceil (n+1)(1-\alpha) \rceil$-th smallest calibration score. This yields $S(x) = \{y : p_y \ge 1 - \hat{q}\}$ with marginal coverage $\Pr(y \in S(X)) \ge 1-\alpha$. We return a label only when $S(x)$ is a singleton.
```

**СТАЛО**

```latex
% The NSGA-II search optimizes a heuristic threshold; its accepted-error guarantee is empirical and may not hold on test. As a principled abstention alternative we also evaluate split-conformal prediction~\cite{angelopoulos2023gentle}. On a calibration set, we compute nonconformity scores $s_i = 1 - p_{y_i}$; where $\hat{q}$ is the $\lceil (n+1)(1-\alpha) \rceil$-th smallest calibration score. This yields $S(x) = \{y : p_y \ge 1 - \hat{q}\}$ with marginal coverage $\Pr(y \in S(X)) \ge 1-\alpha$. We return a label only when $S(x)$ is a singleton.

\textbf{Conformal alternative.} The searched threshold is heuristic: its accepted-error guarantee is empirical and need not hold on test. We therefore also evaluate split-conformal prediction~\cite{angelopoulos2023gentle}, taking nonconformity scores $s_i = 1 - p_{y_i}$ on a calibration set and $\hat{q}$ as their $\lceil (n+1)(1-\alpha) \rceil$-th smallest value, which yields $S(x) = \{y : p_y \ge 1 - \hat{q}\}$ with marginal coverage $\ge 1-\alpha$; a label is returned only when $S(x)$ is a singleton.
```

---

### 12. §4.1 Main Results

**Этап:** `ревизия`  
**Строки в `overleaf.tex`:** 151–154  
**Действие:** **ЗАМЕНИТЬ**

**БЫЛО**

```latex
Table~\ref{tab:main} gives the central comparison. Here $F_{1,\text{full}}$ denotes the full-coverage prediction stream associated with the system: the underlying full-coverage classifier for abstaining encoder-only rows, and the routed stream with verifier fallback for verifier rows. $F_{1,\text{sel}}$ is always computed only on the high-confidence accepted slice. On GoEmotions the encoder-first router reaches $\mathbf{0.828{\pm}0.003}$ accepted-set macro-F1 at $22.6{\pm}0.4\%$ coverage with no LLM calls; its reported full-coverage F1 equals the base encoder by construction (the router abstains, never overrides). The validation-selected $5\%$ empirical-risk gate reaches $\approx 8.7\%$ accepted error on test, illustrating the instability of heuristic thresholding and motivating the conformal alternative. On GE, all full-coverage LLM systems underperform the encoder while costing $50$-$250\times$ more per example, and a $k{=}3$ RoBERTa ensemble at $3\times$ cost reaches $F_1=0.659$ on its unanimous-accept subset ($87.5\%$ coverage) - a stronger low-cost non-LLM alternative to every $k\ge 3$ LLM committee in our comparison.

ED separates full-coverage prior utility from verifier utility: 7-shot Qwen ($0.558$) outperforms the transferred encoder ($0.493{\pm}0.004$), but the heuristic router has $\text{coverage}=0$ under the $5\%$ accepted-error budget across all three seeds; conformal at $\alpha=0.20$ recovers $25.1{\pm}0.1\%$ singleton acceptance at $F_{1,\text{acc}}=0.525{\pm}0.010$. This is the key counterexample to a simplistic ``encoders always beat LLMs'' reading: on ED, Qwen is better as a standalone classifier does not make a model useful as a selective verifier.
% , yet this does not imply usefulness as a selective verifier behind an encoder confidence gate. On Russian CEDR (2 seeds), the in-domain XLM-R router is strong at $F_{1,\text{sel}}=0.906$ and $68.2\%$ coverage, again without LLM calls. Because CEDR uses a reduced five-label mapping, we use it only as a qualitative non-English diagnostic and report full conformal rows in Appendix Table~\ref{tab:conformal_full}. A DeBERTa-v3-base robustness check ($F_{1,\text{full}}=0.614{\pm}0.005$, $F_{1,\text{sel}}=0.760{\pm}0.012$, coverage $23.9{\pm}0.7\%$) gives a near-identical risk-coverage curve to RoBERTa (Appendix Fig.~\ref{fig:risk_coverage}), showing encoder-family insensitivity.
```

**СТАЛО**

```latex
% Table~\ref{tab:main} gives the central comparison. Here $F_{1,\text{full}}$ denotes the full-coverage prediction stream associated with the system: the underlying full-coverage classifier for abstaining encoder-only rows, and the routed stream with verifier fallback for verifier rows. $F_{1,\text{sel}}$ is always computed only on the high-confidence accepted slice. On GoEmotions the encoder-first router reaches $\mathbf{0.828{\pm}0.003}$ accepted-set macro-F1 at $22.6{\pm}0.4\%$ coverage with no LLM calls; its reported full-coverage F1 equals the base encoder by construction (the router abstains, never overrides). The validation-selected $5\%$ empirical-risk gate reaches $\approx 8.7\%$ accepted error on test, illustrating the instability of heuristic thresholding and motivating the conformal alternative. On GE, all full-coverage LLM systems underperform the encoder while costing $50$-$250\times$ more per example, and a $k{=}3$ RoBERTa ensemble at $3\times$ cost reaches $F_1=0.659$ on its unanimous-accept subset ($87.5\%$ coverage) - a stronger low-cost non-LLM alternative to every $k\ge 3$ LLM committee in our comparison.

Table~\ref{tab:main} gives the central comparison; $F_{1,\text{full}}$ is the full-coverage stream associated with the system (the base classifier for abstaining rows, the routed stream for verifier rows) and $F_{1,\text{sel}}$ is computed on accepted examples only. On GoEmotions the encoder-first router reaches $\mathbf{0.828{\pm}0.003}$ accepted-set macro-F1 at $22.6{\pm}0.4\%$ coverage with no LLM calls; its full-coverage F1 equals the base encoder by construction, since the router abstains and never overrides. The validation-selected $5\%$ empirical-risk gate reaches $\approx 8.7\%$ accepted error on test, which illustrates the instability of heuristic thresholding and motivates the conformal alternative. Every full-coverage LLM system underperforms the encoder while costing $70$-$1232\times$ more per example, and a $k{=}3$ RoBERTa ensemble at $3\times$ cost reaches $F_1=0.659$ on its unanimous-accept subset ($87.5\%$ coverage), a stronger low-cost alternative than any $k\ge 3$ LLM committee here.

% ED separates full-coverage prior utility from verifier utility: 7-shot Qwen ($0.558$) outperforms the transferred encoder ($0.493{\pm}0.004$), but the heuristic router has $\text{coverage}=0$ under the $5\%$ accepted-error budget across all three seeds; conformal at $\alpha=0.20$ recovers $25.1{\pm}0.1\%$ singleton acceptance at $F_{1,\text{acc}}=0.525{\pm}0.010$. This is the key counterexample to a simplistic ``encoders always beat LLMs'' reading: on ED, Qwen is better as a standalone classifier, yet this does not imply usefulness as a selective verifier behind an encoder confidence gate. On Russian CEDR (2 seeds), the in-domain XLM-R router is strong at $F_{1,\text{sel}}=0.906$ and $68.2\%$ coverage, again without LLM calls. Because CEDR uses a reduced five-label mapping, we use it only as a qualitative non-English diagnostic and report full conformal rows in Appendix Table~\ref{tab:conformal_full}. A DeBERTa-v3-base robustness check ($F_{1,\text{full}}=0.614{\pm}0.005$, $F_{1,\text{sel}}=0.760{\pm}0.012$, coverage $23.9{\pm}0.7\%$) gives a near-identical risk-coverage curve to RoBERTa (Appendix Fig.~\ref{fig:risk_coverage}), showing encoder-family insensitivity.

ED separates full-coverage utility from verifier utility: 7-shot Qwen ($0.558$) beats the transferred encoder ($0.493{\pm}0.004$), yet the heuristic router has $\text{coverage}=0$ under the $5\%$ accepted-error budget on all three seeds, and conformal at $\alpha=0.20$ recovers $25.1{\pm}0.1\%$ acceptance at $F_{1,\text{acc}}=0.525{\pm}0.010$. This is the counterexample to a simplistic ``encoders always beat LLMs'' reading: being the better standalone classifier does not make a model useful as a selective verifier. % SHORTENED (cut-order item 2 in the change-log: this sentence duplicates Table~\ref{tab:main}) to make room for the size ladder. Original:
% Russian CEDR (XLM-R router, $F_{1,\text{sel}}=0.906$ at $68.2\%$ coverage) and the DeBERTa-v3-base row of Table~\ref{tab:main} reproduce the pattern across languages and encoder families, with a near-identical risk-coverage curve (Appendix Fig.~\ref{fig:risk_coverage}).
The Russian CEDR and DeBERTa-v3-base rows of Table~\ref{tab:main} reproduce the pattern across languages and encoder families (Appendix Fig.~\ref{fig:risk_coverage}).
```

---

### 13. §4.2: механизм, гейты, лестница

**Этап:** `ревизия + лестница`  
**Строки в `overleaf.tex`:** 157–162  
**Действие:** **ЗАМЕНИТЬ**

**БЫЛО**

```latex
\subsection{Verifier-Slot Expansion: Why LLMs Fail}\label{subsec:ablation}

Beyond the initial zero-shot Qwen slot, we placed six additional verifier candidates into the NSGA-II search on equal footing: LoRA-fine-tuned Qwen (standalone $F_1=0.608$), $k{=}3$ voting, $k{=}5$ self-consistency, MultiAgentESC, heterogeneous voting, and a second RoBERTa encoder. Across all seeds, only encoder-only and second-encoder configurations populate the high-quality low-cost region of the Pareto front (Appendix Fig.~\ref{fig:pareto_verifiers}). A single LLM-slot point survives only as a degenerate $k{=}3$ voting configuration at $\approx 22\times$ normalized search cost ($\approx106\times$ measured relative latency) with full-test $F_1=0.470$, retained as a maximum-cost endpoint rather than as a practical cost-quality improvement. Although this endpoint attains high accepted-set F1, it does so at essentially the same coverage as the encoder-first router while requiring more than two LLM calls per example on average; it is therefore a high-cost endpoint, not a low-cost frontier improvement. Thus, \textbf{no compact-LLM verifier improves the high-quality low-cost Pareto frontier}. A cost-ratio sweep over $\{2,5,10,20,50\}\times$ confirms the result: the LLM-slot share of the Pareto front is $\{0.133,0,0,0,0\}$, respectively, so only at the unrealistically optimistic $2\times$ ratio does any LLM configuration enter the front, and even then under $14\%$ of Pareto configurations use one.

\textbf{Selection Effect (key mechanism)}. Encoder confidence gating forwards examples from a conditional slice, the encoder's low-confidence region, on which compact LLMs are no better than, or substantially worse than, the encoder itself. This is not a failure of the LLMs in general: LoRA-Qwen achieves $F_1=0.608$ on the full test split, close to encoder parity. Rather, it is a distributional mismatch: the examples the encoder is uncertain about are not the examples where an LLM adds information. Table~\ref{tab:rejected_slice} quantifies this. LoRA-Qwen is statistically indistinguishable from the encoder on the rejected slice ($\Delta=-0.002\pm0.002$, Stouffer-combined $p=0.68$), giving no quality gain while requiring a costly additional LLM call; every other verifier is strictly and significantly worse ($\Delta\in[-0.27,-0.16]$, combined $p<0.001$). Crucially, even under a cost proxy of $10\times$ per LLM call, which is roughly $5\times$ smaller than the measured local wall-clock gap, no LLM verifier enters the Pareto front, making the negative result conservative.
%The mechanism is a selection effect: the confidence gate forwards examples from a conditional slice on which compact LLMs are no better than, or substantially worse than, the encoder. Table~\ref{tab:rejected_slice} quantifies this. LoRA-Qwen, the only verifier that approaches encoder quality, is indistinguishable from it on the rejected slice ($\Delta=-0.002\pm0.002$, Stouffer-combined $p=0.68$); every other candidate is strictly and significantly worse ($\Delta\in[-0.27,-0.16]$, combined $p<0.001$). The selection effect erases the standalone-F1 advantage that LoRA-Qwen has on the full test split.
```

**СТАЛО**

```latex
% \subsection{Verifier-Slot Expansion: Why LLMs Fail}\label{subsec:ablation}
\subsection{Why Compact LLM Verifiers Fail}\label{subsec:mechanism}


% Beyond the initial zero-shot Qwen slot, we placed six additional verifier candidates into the NSGA-II search on equal footing: LoRA-fine-tuned Qwen (standalone $F_1=0.608$), $k{=}3$ voting, $k{=}5$ self-consistency, MultiAgentESC, heterogeneous voting, and a second RoBERTa encoder. Across all seeds, only encoder-only and second-encoder configurations populate the high-quality low-cost region of the Pareto front (Appendix Fig.~\ref{fig:pareto_verifiers}). A single LLM-slot point survives only as a degenerate $k{=}3$ voting configuration at $\approx 22\times$ normalized search cost ($\approx106\times$ measured relative latency) with full-test $F_1=0.470$, retained as a maximum-cost endpoint rather than as a practical cost-quality improvement. Although this endpoint attains high accepted-set F1, it does so at essentially the same coverage as the encoder-first router while requiring more than two LLM calls per example on average; it is therefore a high-cost endpoint, not a low-cost frontier improvement. Thus, \textbf{no compact-LLM verifier improves the high-quality low-cost Pareto frontier}. A cost-ratio sweep over $\{2,5,10,20,50\}\times$ confirms the result: the LLM-slot share of the Pareto front is $\{0.133,0,0,0,0\}$, respectively, so only at the unrealistically optimistic $2\times$ ratio does any LLM configuration enter the front, and even then under $14\%$ of Pareto configurations use one.

Six further verifier candidates entered the NSGA-II search on equal footing with zero-shot Qwen: LoRA-fine-tuned Qwen (standalone $F_1=0.608$), $k{=}3$ voting, $k{=}5$ self-consistency, MultiAgentESC, heterogeneous voting, and a second RoBERTa encoder. Across all seeds, only encoder-only and second-encoder configurations populate the high-quality low-cost region of the front (Appendix Fig.~\ref{fig:pareto_verifiers}); the one surviving LLM-slot point is a degenerate $k{=}3$ voting configuration at $\approx22\times$ normalized search cost ($\approx516\times$ measured latency) with full-test $F_1=0.470$, a maximum-cost endpoint rather than a frontier improvement. Thus, \textbf{no compact-LLM verifier improves the high-quality low-cost Pareto frontier}. A cost-ratio sweep over $\{2,5,10,20,50\}\times$ agrees: the LLM-slot share of the front is $\{0.133,0,0,0,0\}$, so only at an unrealistic $2\times$ ratio does any LLM configuration enter it.

% \textbf{Selection Effect (key mechanism)}. Encoder confidence gating forwards examples from a conditional slice, the encoder's low-confidence region, on which compact LLMs are no better than, or substantially worse than, the encoder itself. This is not a failure of the LLMs in general: LoRA-Qwen achieves $F_1=0.608$ on the full test split, close to encoder parity. Rather, it is a distributional mismatch: the examples the encoder is uncertain about are not the examples where an LLM adds information. Table~\ref{tab:rejected_slice} quantifies this. LoRA-Qwen is statistically indistinguishable from the encoder on the rejected slice ($\Delta=-0.002\pm0.002$, Stouffer-combined $p=0.68$), giving no quality gain while requiring a costly additional LLM call; every other verifier is strictly and significantly worse ($\Delta\in[-0.27,-0.16]$, combined $p<0.001$). Crucially, even under a cost proxy of $10\times$ per LLM call, which is roughly $5\times$ smaller than the measured local wall-clock gap, no LLM verifier enters the Pareto front, making the negative result conservative.
% %The mechanism is a selection effect: the confidence gate forwards examples from a conditional slice on which compact LLMs are no better than, or substantially worse than, the encoder. Table~\ref{tab:rejected_slice} quantifies this. LoRA-Qwen, the only verifier that approaches encoder quality, is indistinguishable from it on the rejected slice ($\Delta=-0.002\pm0.002$, Stouffer-combined $p=0.68$); every other candidate is strictly and significantly worse ($\Delta\in[-0.27,-0.16]$, combined $p<0.001$). The selection effect erases the standalone-F1 advantage that LoRA-Qwen has on the full test split.

\textbf{The selection effect.} Uncertainty gating forwards a conditional slice -- the encoder's low-confidence region -- on which compact LLMs are no better than, or much worse than, the encoder. This is not a general failure of the LLMs (LoRA-Qwen scores $F_1=0.608$ on the full test split, close to encoder parity) but a distributional mismatch: the examples the encoder is unsure about are not those where an LLM adds information. In Table~\ref{tab:rejected_slice}, LoRA-Qwen is indistinguishable from the encoder on the rejected slice ($\Delta=-0.002\pm0.002$, Stouffer-combined $p=0.68$) while requiring a costly extra call, and every other verifier is significantly worse ($\Delta\in[-0.27,-0.16]$, $p<0.001$). As this comparison lives on the forwarded slice alone, it is independent of any cost model: no compact LLM would help even at zero cost. A second family behaves identically -- zero-shot Gemma3-4B has standalone $F_1=0.353$ and $\Delta=-0.261{\pm}0.010$ ($p\approx0$) -- so the conclusion is not Qwen-specific.

\textbf{What the forwarded examples are.} To test whether the mechanism is really ambiguity rather than an artifact of the gate, we joined the GE test split to the raw multi-rater annotations released with the dataset (join coverage $5427/5427$). The forwarded slice is at once more ambiguous (mean annotator plurality $0.713$ vs.\ $0.882$, Mann-Whitney $p<10^{-169}$), more minority-heavy ($40.1\%$ vs.\ $16.4\%$ non-\emph{joy}/\emph{neutral}) and more novel in embedding space ($k$NN distance $0.535$ vs.\ $0.347$, $p\approx0$). Binning it by annotator agreement (Appendix Fig.~\ref{fig:agreement}) shows why no same-taxonomy verifier helps: encoder and verifier accuracy rise and fall \emph{together} with human agreement, from $0.40$/$0.42$ (encoder/LoRA-Qwen) where at most half the annotators agreed to $0.75$/$0.71$ where they were unanimous. As $70\%$ of the slice has plurality $\le0.75$, the dominant failure source is irreducible label ambiguity, not a knowledge gap a compact LLM could close. Accordingly, LoRA-Qwen's corrections are almost entirely a \emph{neutral} bias ($+315$ net) cancelled by corruptions of \emph{joy}, \emph{anger} and \emph{surprise} ($-308$ combined; Appendix Table~\ref{tab:per_class}) -- the statistical tie of Table~\ref{tab:rejected_slice}, decomposed.

\textbf{Does the escalation trigger matter?} A confidence gate produced the results so far, so they might describe that trigger rather than inference-time verification as such. We therefore re-scored all seven cached verifiers under the six gates listed in Table~\ref{tab:rejected_slice}, which span ensemble and cross-architecture disagreement, learned routing (test AUC $0.76$), and representation-space novelty~\cite{lakshminarayanan2017ensembles,lee2018mahalanobis,sun2022knnood}, plus an \emph{oracle} forwarding exactly the encoder's errors, which upper-bounds any routing rule. Gates are compared at matched budgets over 3 seeds with the paired tests of Table~\ref{tab:rejected_slice}; definitions and the full grid are in Appendix~\ref{sec:gates}.

The lower panel of Table~\ref{tab:rejected_slice} reports the paper's operating budget ($67.9\%$ forwarded). The forwarded subsets genuinely differ -- Jaccard overlap with the confidence gate falls to $0.73$ here and $0.20$ at a $20\%$ budget -- yet the selection effect survives every gate, and even a router forwarding precisely the encoder's mistakes extracts no significant gain from the best compact LLM ($+0.003$, $p=0.38$): at this budget the binding constraint is the verifier's conditional accuracy, not the trigger.

% SHORTENED to pay for the new "Does verifier scale matter?" paragraph below
% (cut-order item 1 in the camera-ready change-log: keep only the oracle
% sentence from the two-budget-regimes paragraph). Original:
% Smaller budgets expose a second, distinct constraint. At a $20\%$ budget the disagreement and learned gates do give LoRA-Qwen a significant slice gain ($+0.030$ to $+0.044$), but end-to-end macro-F1 stays at $0.616$-$0.624$ against $0.618{\pm}0.004$ for encoder-only -- within seed noise, at $\approx15\times$ the latency -- while a second encoder reaches $0.623$ at $\approx1.3\times$ and the $k{=}3$ ensemble $0.622$ at $3\times$; the oracle gate would reach $0.694$. Escalation headroom therefore exists, but at small budgets it is bounded by \emph{routing} quality, which no implementable gate recovers, and at large budgets by \emph{verifier} quality, which compact LLMs do not supply.
Smaller budgets expose a second constraint: the disagreement and learned gates do give LoRA-Qwen a significant slice gain at a $20\%$ budget ($+0.030$ to $+0.044$), yet end-to-end macro-F1 stays within seed noise of encoder-only ($0.616$-$0.624$ vs.\ $0.618{\pm}0.004$) at $\approx15\times$ the latency, while the oracle gate would reach $0.694$. Escalation headroom is therefore bounded by \emph{routing} quality at small budgets and by \emph{verifier} quality at large ones.

% NEW (size ladder): the positive control the word "compact" was missing.
\textbf{Does verifier scale matter?} Every verifier so far is 3--4B, so the failure could be a capacity limit rather than a property of gating. We therefore ran a size ladder inside one model generation under the identical protocol, varying only scale: Qwen3.5 at $9$B and $27$B (dense) and $122$B-A10B and $397$B-A17B (mixture-of-experts)~\cite{qwen35}, plus the closed frontier model Qwen3.7-Max~\cite{qwen37max}. The deficit does not shrink. Over a ${\approx}100\times$ range in parameters the slice gap stays flat at $\Delta\in[-0.221,-0.181]$ ($p<10^{-180}$ at every rung, Table~\ref{tab:rejected_slice}), and end-to-end hybrid macro-F1 \emph{decreases} monotonically with size ($0.600\to0.566$ at a $20\%$ budget, against $0.618{\pm}0.004$ encoder-only). Parity still belongs to the $4$B model with task supervision. This is not a ceiling on what these models can do -- Section~\ref{sec:scope} shows the same ladder rising on three other tasks -- so what scale fails to supply is something other than capacity.

% \begin{table}[t]
% \centering
% \small
% \caption{Rejected-slice accuracy on GE (3 seeds). $\Delta$ is verifier minus encoder accuracy; $p$ is Stouffer-combined exact McNemar. Encoder rejected-slice accuracy: $0.586{\pm}0.014$. LoRA-Qwen is statistically tied; every other verifier is significantly worse. Verifier outputs are fixed for deterministic LLM/LoRA runs; variation reflects encoder seeds and their rejected slices.}
% \label{tab:rejected_slice}
% \resizebox{\columnwidth}{!}{%
% \begin{tabular}{lccc}
% \toprule
% Verifier & Acc.\ on rej.\ slice & $\Delta$ vs.\ encoder & $p$ \\
% \midrule
% \textbf{Qwen3.5-4B LoRA} & $0.584{\pm}0.012$ & $-0.002{\pm}0.002$ & $0.68$ \\
% Qwen3.5-4B zero-shot     & $0.406{\pm}0.004$ & $-0.181{\pm}0.010$ & ${<}10^{-3}$ \\
% Voting $k=3$             & $0.418{\pm}0.003$ & $-0.168{\pm}0.011$ & ${<}10^{-3}$ \\
% Self-cons.\ $k=5$        & $0.413{\pm}0.004$ & $-0.174{\pm}0.011$ & ${<}10^{-3}$ \\
% Heterog.\ voting $k=3$   & $0.422{\pm}0.005$ & $-0.164{\pm}0.009$ & ${<}10^{-3}$ \\
% MultiAgentESC            & $0.314{\pm}0.005$ & $-0.272{\pm}0.009$ & ${<}10^{-3}$ \\
% \bottomrule
% \end{tabular}}
% \end{table}
```

---

### 14. Table 2: слитая таблица + ступени лестницы

**Этап:** `ревизия + лестница`  
**Строки в `overleaf.tex`:** 167–167  
**Действие:** **ЗАМЕНИТЬ**

**БЫЛО**

```latex
\caption{Rejected-slice accuracy on GE (3 seeds). $\Delta$ is verifier minus encoder accuracy; $p$ is Stouffer-combined exact McNemar. Encoder rejected-slice accuracy: $0.586{\pm}0.014$. LoRA-Qwen is statistically tied; every other verifier is significantly worse. Verifier outputs are fixed for deterministic LLM/LoRA runs; variation reflects encoder seeds and their rejected slices.}
```

**СТАЛО**

```latex
% CAPTION replaced to describe the new scale block. Original:
% \caption{Verifier and gate analysis on GE (3 seeds). $\Delta$ is verifier minus encoder accuracy on the forwarded slice, $p$ is Stouffer-combined exact McNemar. \emph{Top}: verifiers behind the confidence gate (encoder accuracy $0.586{\pm}0.014$); LoRA-Qwen ties, all others are worse. \emph{Bottom}: LoRA-Qwen under alternative gates at a matched budget, $J$ = Jaccard overlap of the forwarded set with the confidence gate; the tie survives every gate, including the oracle, and zero-shot Qwen stays worse under all ($\Delta \le -0.155$, Appendix Table~\ref{tab:gates_full}).}
\caption{Verifier and gate analysis on GE (3 seeds). $\Delta$ is verifier minus encoder accuracy on the forwarded slice, $p$ is Stouffer-combined exact McNemar. \emph{Top}: verifiers behind the confidence gate (encoder accuracy $0.586{\pm}0.014$); LoRA-Qwen ties, all others are worse. Indented rows are the size ladder -- the same zero-shot protocol with only the verifier's scale changed, from $4$B to a closed frontier model; the deficit is flat, and Appendix~\ref{sec:gemma} shows the same ladder rising on three other tasks. \emph{Bottom}: LoRA-Qwen under alternative gates at a matched budget, $J$ = Jaccard overlap of the forwarded set with the confidence gate; the tie survives every gate, including the oracle, and zero-shot Qwen stays worse under all ($\Delta \le -0.155$, Appendix Table~\ref{tab:gates_full}).}
```

---

### 15. Table 2: слитая таблица + ступени лестницы (2)

**Этап:** `ревизия + лестница`  
**Строки в `overleaf.tex`:** 172–172  
**Действие:** **ЗАМЕНИТЬ**

**БЫЛО**

```latex
Verifier & Acc.\ on rej.\ slice & $\Delta$ vs.\ encoder & $p$ \\
```

**СТАЛО**

```latex
\multicolumn{4}{l}{\emph{Verifiers behind the confidence gate}} \\
Verifier & Acc.\ on slice & $\Delta$ vs.\ enc. & $p$ \\
```

---

### 16. Table 2: пять ступеней лестницы

**Этап:** `лестница`  
**Строки в `overleaf.tex`:** 176–175  
**Действие:** **ВСТАВИТЬ**

**Куда:** после строки `Verifier & Acc.\ on slice & $\Delta$ vs.\ enc. & $p$ \\`

```latex
% NEW: size-ladder rows. Numbers from data/results/rebuttal_size_ladder.json
% (per_rung); the accuracy column carries the across-seed std of the verifier's
% slice accuracy, matching the other rows.
\quad Qwen3.5-9B         & $0.374{\pm}0.008$ & $-0.212{\pm}0.006$ & ${<}10^{-3}$ \\
\quad Qwen3.5-27B        & $0.394{\pm}0.006$ & $-0.192{\pm}0.009$ & ${<}10^{-3}$ \\
\quad Qwen3.5-122B-A10B  & $0.382{\pm}0.008$ & $-0.204{\pm}0.006$ & ${<}10^{-3}$ \\
\quad Qwen3.5-397B-A17B  & $0.374{\pm}0.008$ & $-0.212{\pm}0.006$ & ${<}10^{-3}$ \\
\quad Qwen3.7-Max        & $0.365{\pm}0.006$ & $-0.221{\pm}0.008$ & ${<}10^{-3}$ \\
```

---

### 17. Table 2: строка Gemma

**Этап:** `ревизия`  
**Строки в `overleaf.tex`:** 180–179  
**Действие:** **ВСТАВИТЬ**

**Куда:** после строки `Voting $k=3$             & $0.418{\pm}0.003$ & $-0.168{\pm}0.011$ & ${<}10^{-3}$ \\`

```latex
Gemma3-4B zero-shot      & $0.326{\pm}0.004$ & $-0.261{\pm}0.010$ & ${<}10^{-3}$ \\
\midrule
\multicolumn{4}{l}{\emph{Escalation gates, best verifier (LoRA-Qwen)}} \\
Gate & $J$ vs.\ conf. & $\Delta$ vs.\ enc. & $p$ \\
\midrule
Confidence (margin)      & $1.00$ & $-0.002$ & $0.64$ \\
Ensemble / cross-arch.\ disagr. & $1.00$ & $-0.002$ & $0.62$-$0.65$ \\
Learned router           & $0.93$ & $-0.004$ & $0.49$ \\
$k$NN novelty            & $0.76$ & $-0.005$ & $0.35$ \\
Mahalanobis novelty      & $0.73$ & $-0.002$ & $0.69$ \\
\textbf{Oracle (errors only)} & $0.93$ & $\mathbf{+0.003}$ & $0.38$ \\
```

---

### 18. §5 Scope and Generalization (целиком новый раздел тела)

**Этап:** `ревизия + лестница`  
**Строки в `overleaf.tex`:** 186–185  
**Действие:** **ВСТАВИТЬ**

**Куда:** после строки `\end{table}`

```latex
\section{Scope and Generalization}\label{sec:scope}

% OPENING CLAUSE shortened (cut-order item 3 in the change-log) to make room
% for the size ladder; the motivation it carried is already in Section~1.
% Original opening: \textbf{Beyond affective labels.} Emotion is a favorable setting for the escalation hypothesis -- encoders are good but far from ceiling, boundaries are genuinely ambiguous, and pipelines run at volumes where a $70$-$1232\times$ multiplier is decisive -- which makes a negative result there informative. To separate mechanism from domain, we replicated the pipeline on AG News~\cite{zhang2015agnews},
\textbf{Beyond affective labels.} Emotion is a favorable setting for the escalation hypothesis, which makes a negative result there informative. To separate mechanism from domain, we replicated the pipeline on AG News~\cite{zhang2015agnews}, a 4-class news-topic task with no affective content (paper recipe, three encoder seeds, frozen 2k test subsample; Appendix~\ref{sec:agnews}). Both systems are competent standalone -- encoder $0.936{\pm}0.003$, zero-shot Qwen $0.812$ macro-F1 -- yet behind the gate the LLM is worse on the forwarded slice at every budget ($\Delta=-0.063$ to $-0.277$, significant for budgets ${\ge}10\%$) and escalation degrades end-to-end quality monotonically ($0.936 \to 0.829$ at a $50\%$ budget). The pattern is \emph{sharper} than on emotion -- an LLM scoring $0.81$ standalone falls to $0.44$-$0.68$ accuracy on uncertainty-conditioned slices -- so the selection effect is a property of encoder-first routing, not of affect.

% NEW: the cross-task capability control. Without it the flat ladder of
% Section~\ref{subsec:mechanism} reads as "large LLMs cannot do emotion", which
% our own measurements contradict.
\textbf{Is this a capability ceiling?} The flat ladder invites a simpler reading -- that large LLMs are just bad at this. They are not. The identical ladder lifts every other task we hold: AG News $0.812\to0.885$, ED $0.564\to0.650$, Russian CEDR $0.746\to0.827$ macro-F1 from $4$B to Qwen3.7-Max, against GE's $0.429\to0.392$ (Appendix~\ref{sec:gemma}). On CEDR the verifiers reach $0.75$-$0.83$ where the transferred XLM-R encoder scores $0.577$ on the same five classes: these models read emotion well when the label convention is one they can infer. GE's is not, its $28$ emotions being folded into $7$ Ekman classes by a grouping the annotators fixed, and the errors fall along its seams -- so there the verifiers agree with \emph{each other} far more than with the labels ($0.778$ vs.\ $0.481$, a gap of $0.297$ against $0.047$ on CEDR), consistent but calibrated to a different convention. What escalation needs behind the gate is therefore a \emph{learned} labelling convention, which supervision supplies and zero-shot scale does not.

% "Larger verifiers ... lie outside our evidence" became false once the ladder
% was run, and the claim can now be stated at its true, wider scope. Original:
% \textbf{What we do and do not claim.} We claim that for closed-label classification with an in-domain supervised base encoder and uncertainty-triggered escalation, an inference-time compact (3--4B) LLM verifier does not improve the high-quality low-cost frontier. We do not claim that LLMs are useless for emotion: on ED a 7-shot LLM beats the transferred encoder at full coverage. Larger verifiers, training-time LLM use, dimensional taxonomies, and multimodal benchmarks lie outside our evidence, and the Limitations state those boundaries in full.
% CUT (cut-order item 4 in the camera-ready change-log): this paragraph's
% content is now stated in full in the Limitations, and the room is needed
% for the size ladder. Uncomment to restore.
% \textbf{What we do and do not claim.} We claim that for closed-label classification with an in-domain supervised base encoder and uncertainty-triggered escalation, an inference-time \emph{zero-shot} LLM verifier does not improve the high-quality low-cost frontier at any scale we could test -- $4$B to $397$B open weights and a closed frontier model, with the deficit flat throughout. We do not claim that LLMs are useless for emotion: they reach $0.83$ macro-F1 on CEDR and beat the transferred encoder there and on ED at full coverage. What we have not tested is a \emph{supervised} verifier above $4$B, and that is precisely where our one tie comes from, so supervision rather than size is the boundary worth probing next; training-time LLM use, dimensional taxonomies, and multimodal benchmarks also lie outside our evidence, and the Limitations state those boundaries in full.
```

---

### 19. §6 Conclusion

**Этап:** `ревизия + лестница`  
**Строки в `overleaf.tex`:** 188–190  
**Действие:** **ЗАМЕНИТЬ**

**БЫЛО**

```latex
We asked whether inference-time compact LLM verifiers improve closed-label emotion classification given a supervised encoder. For base-size RoBERTa/DeBERTa encoders and LLMs up to 4B parameters, encoder-first routers and non-LLM alternatives populate the high-quality low-cost Pareto frontier. Even LoRA-Qwen matches the encoder only on the rejected slice, giving no quality gain under a cost proxy favorable to LLMs. Split-conformal abstention offers a principled set-valued alternative to heuristic thresholds and exposes the role of calibration. Under EmpatheticDialogues domain shift, zero-shot Qwen can outperform the encoder as a full-coverage classifier but still not as a selective verifier. The same qualitative pattern holds on Russian CEDR; larger LLMs (7B+) and training-time LLM use remain outside scope.

Thus, we formulate the following rules for practitioners. A compact LLM verifier is most plausible when (a) no in-domain labeled data is available for encoder fine-tuning, or (b) the target domain is substantially shifted from the encoder's training distribution and the LLM can be evaluated directly on that distribution. In both cases, the LLM should be evaluated as a full-coverage classifier, not assumed to help as a selective verifier behind a confidence gate. If a supervised encoder is available, prefer conformal abstention at $\alpha \in \{0.10, 0.20\}$ or a small encoder ensemble.
```

**СТАЛО**

```latex
% We asked whether inference-time compact LLM verifiers improve closed-label emotion classification given a supervised encoder. For base-size RoBERTa/DeBERTa encoders and LLMs up to 4B parameters, encoder-first routers and non-LLM alternatives populate the high-quality low-cost Pareto frontier. Even LoRA-Qwen matches the encoder only on the rejected slice, giving no quality gain under a cost proxy favorable to LLMs. Split-conformal abstention offers a principled set-valued alternative to heuristic thresholds and exposes the role of calibration. Under EmpatheticDialogues domain shift, zero-shot Qwen can outperform the encoder as a full-coverage classifier but still not as a selective verifier. The same qualitative pattern holds on Russian CEDR; larger LLMs (7B+) and training-time LLM use remain outside scope.

% Thus, we formulate the following rules for practitioners. A compact LLM verifier is most plausible when (a) no in-domain labeled data is available for encoder fine-tuning, or (b) the target domain is substantially shifted from the encoder's training distribution and the LLM can be evaluated directly on that distribution. In both cases, the LLM should be evaluated as a full-coverage classifier, not assumed to help as a selective verifier behind a confidence gate. If a supervised encoder is available, prefer conformal abstention at $\alpha \in \{0.10, 0.20\}$ or a small encoder ensemble.

% "LLMs up to 4B parameters" became false with the size ladder, and the
% mechanism sentence now has the cross-task control behind it. Original:
% For base-size encoders and LLMs up to 4B parameters, encoder-first routers and non-LLM alternatives populate the high-quality low-cost Pareto frontier -- under six escalation gates and an error oracle, two LLM families, two encoder families, and a non-affective closed-label task. The mechanism is a selection effect grounded in annotation ambiguity: uncertainty gates forward examples on which humans themselves disagree, and encoder and verifier accuracy fall together there. A compact LLM verifier stays plausible without in-domain labeled data, or under substantial domain shift, but even then it should be evaluated as a full-coverage classifier rather than assumed to help behind a gate. For any closed-label task with an in-domain encoder the finding becomes a three-step protocol: compare the verifier \emph{on the forwarded slice}, not the full test set; sweep the forwarding budget before buying LLM inference; and on a tie prefer conformal abstention or a small encoder ensemble.
For base-size encoders and zero-shot LLM verifiers from $4$B to a closed frontier model, encoder-first routers and non-LLM alternatives populate the high-quality low-cost Pareto frontier -- under six escalation gates and an error oracle, two LLM families, a ${\approx}100\times$ span of verifier scale, two encoder families, and a non-affective closed-label task. The mechanism is a selection effect grounded in annotation ambiguity: uncertainty gates forward examples on which humans themselves disagree, and encoder and verifier accuracy fall together there. Because the gap is about which examples are forwarded and under which labelling convention they are judged, scaling the verifier does not close it -- the same ladder lifts three other tasks -- while task supervision brings a verifier to parity, and even then only to a tie. An LLM verifier stays plausible without in-domain labeled data, or under substantial domain shift, but even then it should be evaluated as a full-coverage classifier rather than assumed to help behind a gate. For any closed-label task with an in-domain encoder the finding becomes a three-step protocol: compare the verifier \emph{on the forwarded slice}, not the full test set; sweep the forwarding budget before buying LLM inference; and on a tie prefer conformal abstention or a small encoder ensemble.
```

---

### 20. Limitations

**Этап:** `ревизия + лестница`  
**Строки в `overleaf.tex`:** 194–194  
**Действие:** **ЗАМЕНИТЬ**

**БЫЛО**

```latex
We study inference-time escalation with base encoders and local 3-4B LLMs; larger encoders, 7B+ or API LLMs, and training-time LLM use may shift the trade-off. We omit learned routers and SelectiveNet-style baselines, which could refine the encoder-first frontier. Accepted-set macro-F1 at low coverage should be read with coverage and class support; our conclusions also rely on rejected-slice paired tests, conformal singleton acceptance, and seed robustness. Latency ratios are measured on one Apple-Silicon/Ollama setup; batched GPU serving may compress wall-clock gaps but not model-call counts. CEDR results use only two XLM-R seeds. AutoAgents/EvoAgent and conformal prediction over LLM posteriors are appendix/future work because their call budget or required logprobs fall outside our low-overhead setting.
```

**СТАЛО**

```latex
% We study inference-time escalation with base encoders and local 3-4B LLMs; larger encoders, 7B+ or API LLMs, and training-time LLM use may shift the trade-off. We omit learned routers and SelectiveNet-style baselines, which could refine the encoder-first frontier. Accepted-set macro-F1 at low coverage should be read with coverage and class support; our conclusions also rely on rejected-slice paired tests, conformal singleton acceptance, and seed robustness. Latency ratios are measured on one Apple-Silicon/Ollama setup; batched GPU serving may compress wall-clock gaps but not model-call counts. CEDR results use only two XLM-R seeds. AutoAgents/EvoAgent and conformal prediction over LLM posteriors are appendix/future work because their call budget or required logprobs fall outside our low-overhead setting.

% OPENING SENTENCES became false with the size ladder: 7B+ and API-scale
% verifiers are now inside the evidence, not outside it. Rest unchanged.
% Original:
% We make no claim about 7B+ or API-scale verifiers, training-time LLM use such as distillation, generative settings, or multimodal benchmarks such as MELD and IEMOCAP~\cite{poria2019meld,busso2008iemocap}. We study inference-time escalation with base encoders and local 3-4B LLMs; larger encoders, 7B+ or API LLMs, and training-time LLM use may shift the trade-off. Our labels are categorical,
Our verifier evidence now spans $4$B to $397$B open weights and a closed frontier model behind an API, all zero-shot under one protocol, so scale and API serving are inside our evidence rather than outside it. Four boundaries remain. First, we fine-tuned a verifier only at $4$B: a \emph{supervised} verifier larger than that is untested, and since LoRA at $4$B is the single configuration reaching encoder parity, this is the most promising direction the ladder leaves open. Second, the gated ladder is run on GoEmotions; the cross-task control on AG News, ED and CEDR compares standalone quality only, because we do not hold gate-level per-example dumps for the latter two. Third, serving precision varies along the ladder -- the $4$B rungs are locally quantized while the API rungs are served at bf16/fp8 -- and we could not evaluate Qwen3.8-Max at all, since its endpoint refuses to disable reasoning (Appendix~\ref{sec:gemma}). Fourth, we make no claim about training-time LLM use such as distillation, generative settings, larger encoders, or multimodal benchmarks such as MELD and IEMOCAP~\cite{poria2019meld,busso2008iemocap}. Our labels are categorical, whereas affective computing is partly shifting towards dimensional models such as valence-arousal-dominance~\cite{russell1980circumplex,mohammad2018vad}; categorical prediction remains the deployed interface and the format of the major text benchmarks, and the protocol transfers to a VAD regressor through conformal regression~\cite{romano2019cqr} -- escalate on wide predicted intervals, then compare the verifier on the forwarded slice only -- but we have not run that experiment. Our learned router is a logistic model over calibrated confidence features (test AUC $0.76$); a stronger router could forward a different slice, although the error oracle bounds how much that could help. SelectiveNet-style trained abstention is likewise omitted. The oracle analysis shows real escalation headroom at small budgets ($0.694$ vs.\ $0.618$ end-to-end at a $20\%$ budget), which no implementable gate in our study recovers; closing that gap is an open routing problem rather than evidence for compact-LLM verification. Accepted-set macro-F1 at low coverage should be read together with coverage and class support; our conclusions rely on rejected-slice paired tests, conformal singleton acceptance, and seed robustness. Latency ratios are measured on one Apple-Silicon/Ollama setup, and we report wall-clock and call counts rather than energy; batched GPU serving may compress wall-clock gaps but not model-call counts. The non-affective replication uses one dataset and one verifier family, and CEDR results use only two XLM-R seeds. AutoAgents/EvoAgent and conformal prediction over LLM posteriors are appendix/future work because their call budget or required logprobs fall outside our low-overhead setting.
```

---

### 21. Ethics Statement

**Этап:** `лестница`  
**Строки в `overleaf.tex`:** 198–198  
**Действие:** **ЗАМЕНИТЬ**

**БЫЛО**

```latex
All datasets are public and were collected by their original authors. Emotion classification has dual-use risks (surveillance, user profiling, psychological inference); we do not recommend this pipeline for clinical, hiring, or other high-stakes decisions without task-specific validation, consent, and human oversight. Because the datasets contain user-generated text, they may include sensitive, offensive, or personally revealing content. We rely on the original dataset collection and anonymization procedures, do not attempt to identify individuals, and do not redistribute raw dataset examples. We use all datasets and checkpoints under their publicly stated licenses or access terms; the released artifact contains code, scripts, configuration files, and derived/cached verifier outputs for reproducing experiments from the original sources. AI assistants were used for language polishing, code assistance, and drafting support; the authors reviewed all claims, experiments, analyses, and final text and take full responsibility for the submission.
```

**СТАЛО**

```latex
All datasets are public and were collected by their original authors. Emotion classification has dual-use risks (surveillance, user profiling, psychological inference); we do not recommend this pipeline for clinical, hiring, or other high-stakes decisions without task-specific validation, consent, and human oversight. Because the datasets contain user-generated text, they may include sensitive, offensive, or personally revealing content. We rely on the original dataset collection and anonymization procedures, do not attempt to identify individuals, and do not redistribute raw dataset examples. We use all datasets and checkpoints under their publicly stated licenses or access terms; the released artifact contains code, scripts, configuration files, and derived/cached verifier outputs for reproducing experiments from the original sources. The size-ladder predictions (Appendix~\ref{sec:gemma}) were obtained through a third-party inference API (OpenRouter, routing to the Alibaba and DeepInfra endpoints), so those test examples were transmitted to an external provider; the datasets involved are public, we sent no additional data, and the resulting predictions are cached and released like every other verifier output. AI assistants were used for language polishing, code assistance, and drafting support; the authors reviewed all claims, experiments, analyses, and final text and take full responsibility for the submission.
```

---

### 22. Приложение: Notation

**Этап:** `ревизия`  
**Строки в `overleaf.tex`:** 203–202  
**Действие:** **ВСТАВИТЬ**

**Куда:** после строки `\bibliography{refs}`

```latex
\section{Notation}\label{sec:notation}

Table~\ref{tab:notation} collects the symbols used in Section~\ref{sec:method}.

\begin{table}[h]
\centering
\small
\caption{Notation.}
\label{tab:notation}
\begin{tabular}{ll}
\toprule
Symbol & Meaning \\
\midrule
$x, y$        & input text and its gold label \\
$f_\theta$    & fine-tuned encoder; $\ell = f_\theta(x)$ logits \\
$K$           & number of closed labels ($7$ for Ekman) \\
$T$           & temperature fit on validation data \\
$p$           & $\mathrm{softmax}(\ell/T)$, calibrated posterior \\
$\hat{y}$     & $\arg\max_y p_y$, the encoder label \\
$\phi$        & confidence function (margin, max prob., entropy) \\
$\gamma$      & $\phi(p) \in [0,1]$, the gate score \\
$\theta_c$    & acceptance threshold of configuration $c$ \\
$g$           & verifier slot ($\varnothing$ if unused) \\
$\bot$        & abstention \\
$\alpha$      & target conformal miscoverage \\
$\hat{q}$     & conformal quantile of calibration scores \\
$S(x)$        & conformal prediction set \\
budget        & fraction of examples forwarded by a gate \\
\bottomrule
\end{tabular}
\end{table}
```

---

### 23. Приложение Experimental Setup

**Этап:** `ревизия`  
**Строки в `overleaf.tex`:** 229–235  
**Действие:** **ЗАМЕНИТЬ**

**БЫЛО**

```latex
\textbf{Datasets.} We use three datasets collapsed to Ekman-7 labels: 1) \textbf{GoEmotions (GE)}~\cite{demszky2020goemotions}: 28 original labels (27 emotions plus neutral) $\to$ 6 Ekman emotions + neutral ($K=7$); train/val/test: 43,410/5,426/5,427; 2) \textbf{EmpatheticDialogues (ED)}~\cite{rashkin2019empathetic}: 2,542 test utterances; 32 situation labels $\to$ 6 Ekman emotions + neutral using a manually specified mapping. The encoder is the GE-trained RoBERTa applied zero-shot (transfer setting); and 3) \textbf{Russian CEDR}~\cite{sboev2021cedr}: 4,037 train, used to fine-tune an XLM-R-base encoder; mapped to 5 of 7 Ekman labels (no disgust, no separate neutral), so we treat it as a non-English diagnostic rather than a directly comparable main benchmark. Calibration sets are stratified subsamples ($n=500/400/400$): GE and ED use validation splits; CEDR partitions its test split into disjoint calibration and evaluation subsets because no validation split is available. Calibration examples are never included in reported evaluation metrics.

\textbf{Models and baselines.}
We use the following \textbf{Encoder}: RoBERTa-base~\cite{liu2019roberta} fine-tuned on GE (3 epochs, batch 32, lr $2\times10^{-5}$, seeds 42,43,44); XLM-R-base~\cite{conneau2020xlmr} on CEDR; DeBERTa-v3-base~\cite{he2023deberta} as a robustness check. The \textbf{LLM backbone} is Qwen3.5-4B~\cite{qwen35} (Ollama, greedy decoding, temperature 0). We have several \textbf{baselines}: single Qwen (zero-shot on GE; 7-shot~\cite{brown2020gpt3} on ED - asymmetry favours LLM on ED, making our conclusion conservative), homogeneous voting $k{=}3$, self-consistency $k{=}5$~\cite{wang2023selfconsistency}, heterogeneous voting (Lexical/Contextual/Logic roles, $k{=}3$) inspired by BertMAS~\cite{baban2025bertmas}, MultiAgentESC-style pipeline~\cite{xu2025multiagentesc}, and LoRA-fine-tuned~\cite{hu2022lora} Qwen (rank 16, $\alpha=32$, trained on GE).
In addition, we consider a \textbf{non-LLM cost baseline}: a $k{=}3$ RoBERTa ensemble across seeds, with unanimous agreement used as a selective-acceptance rule.

\textbf{Metrics.} Macro-F1 on full test split and on accepted subset, acceptance rate (coverage), per-sample model calls, and relative latency (encoder forward = $1\times$, Qwen classification call $\approx 50\times$ in local Apple-Silicon setup).
```

**СТАЛО**

```latex
% \textbf{Datasets.} We use three datasets collapsed to Ekman-7 labels: 1) \textbf{GoEmotions (GE)}~\cite{demszky2020goemotions}: 28 original labels (27 emotions plus neutral) $\to$ 6 Ekman emotions + neutral ($K=7$); train/val/test: 43,410/5,426/5,427; 2) \textbf{EmpatheticDialogues (ED)}~\cite{rashkin2019empathetic}: 2,542 test utterances; 32 situation labels $\to$ 6 Ekman emotions + neutral using a manually specified mapping. The encoder is the GE-trained RoBERTa applied zero-shot (transfer setting); and 3) \textbf{Russian CEDR}~\cite{sboev2021cedr}: 4,037 train, used to fine-tune an XLM-R-base encoder; mapped to 5 of 7 Ekman labels (no disgust, no separate neutral), so we treat it as a non-English diagnostic rather than a directly comparable main benchmark. Calibration sets are stratified subsamples ($n=500/400/400$): GE and ED use validation splits; CEDR partitions its test split into disjoint calibration and evaluation subsets because no validation split is available. Calibration examples are never included in reported evaluation metrics.

\textbf{Datasets.} We use three datasets collapsed to Ekman-7 labels: 1) \textbf{GoEmotions (GE)}~\cite{demszky2020goemotions}: 28 original labels (27 emotions plus neutral) $\to$ 6 Ekman emotions + neutral ($K=7$); train/val/test: 43,410/5,426/5,427; 2) \textbf{EmpatheticDialogues (ED)}~\cite{rashkin2019empathetic}: 2,542 test utterances; 32 situation labels $\to$ 6 Ekman emotions + neutral; the encoder is the GE-trained RoBERTa applied zero-shot (transfer setting); and 3) \textbf{Russian CEDR}~\cite{sboev2021cedr}: 4,037 train, used to fine-tune an XLM-R-base encoder; mapped to 5 of 7 Ekman labels (no disgust, no separate neutral), so we treat it as a non-English diagnostic rather than a directly comparable main benchmark. Label mappings are documented in Appendix~\ref{sec:mappings}. Calibration sets are stratified subsamples ($n=500/400/400$): GE and ED use validation splits; CEDR partitions its test split into disjoint calibration and evaluation subsets because no validation split is available. Calibration examples are never included in reported evaluation metrics.

% \textbf{Models and baselines.}
% We use the following \textbf{Encoder}: RoBERTa-base~\cite{liu2019roberta} fine-tuned on GE (3 epochs, batch 32, lr $2\times10^{-5}$, seeds 42,43,44); XLM-R-base~\cite{conneau2020xlmr} on CEDR; DeBERTa-v3-base~\cite{he2023deberta} as a robustness check. The \textbf{LLM backbone} is Qwen3.5-4B~\cite{qwen35} (Ollama, greedy decoding, temperature 0). We have several \textbf{baselines}: single Qwen (zero-shot on GE; 7-shot~\cite{brown2020gpt3} on ED - asymmetry favours LLM on ED, making our conclusion conservative), homogeneous voting $k{=}3$, self-consistency $k{=}5$~\cite{wang2023selfconsistency}, heterogeneous voting (Lexical/Contextual/Logic roles, $k{=}3$) inspired by BertMAS~\cite{baban2025bertmas}, MultiAgentESC-style pipeline~\cite{xu2025multiagentesc}, and LoRA-fine-tuned~\cite{hu2022lora} Qwen (rank 16, $\alpha=32$, trained on GE).
% In addition, we consider a \textbf{non-LLM cost baseline}: a $k{=}3$ RoBERTa ensemble across seeds, with unanimous agreement used as a selective-acceptance rule.

\textbf{Models and baselines.}
We use the following \textbf{Encoder}: RoBERTa-base~\cite{liu2019roberta} fine-tuned on GE (3 epochs, batch 32, lr $2\times10^{-5}$, seeds 42,43,44); XLM-R-base~\cite{conneau2020xlmr} on CEDR; DeBERTa-v3-base~\cite{he2023deberta} as a robustness check. The \textbf{LLM backbone} is Qwen3.5-4B~\cite{qwen35} (Ollama, greedy decoding, temperature 0), with zero-shot Gemma3-4B~\cite{gemma3} as a second family (Appendix~\ref{sec:gemma}). We have several \textbf{baselines}: single Qwen (zero-shot on GE; 7-shot~\cite{brown2020gpt3} on ED - asymmetry favours LLM on ED, making our conclusion conservative), homogeneous voting $k{=}3$, self-consistency $k{=}5$~\cite{wang2023selfconsistency}, heterogeneous voting (Lexical/Contextual/Logic roles, $k{=}3$) inspired by BertMAS~\cite{baban2025bertmas}, MultiAgentESC-style pipeline~\cite{xu2025multiagentesc}, and LoRA-fine-tuned~\cite{hu2022lora} Qwen (rank 16, $\alpha=32$, trained on GE).
In addition, we consider a \textbf{non-LLM cost baseline}: a $k{=}3$ RoBERTa ensemble across seeds, with unanimous agreement used as a selective-acceptance rule.

% \textbf{Metrics.} Macro-F1 on full test split and on accepted subset, acceptance rate (coverage), per-sample model calls, and relative latency (encoder forward = $1\times$, Qwen classification call $\approx 50\times$ in local Apple-Silicon setup).

\textbf{Search.} NSGA-II runs for 15 generations with a population of 20 (300 configuration evaluations per seed) over the configuration space of Section~\ref{sec:method} (confidence function, threshold $\theta_c \in [0.30,0.99]$, verifier slot, temperature switch), evaluating each configuration on the validation split and reporting test metrics for the selected configurations. Verifier outputs are cached per example, so the search prices a verifier slot without re-running inference.

\textbf{Metrics.} Macro-F1 on full test split and on accepted subset, acceptance rate (coverage), per-sample model calls, and measured relative latency (encoder forward $=1\times$; Appendix~\ref{sec:latency}).
```

---

### 24. Приложения: латентность, гейты, срез, per-class, AG News, семейство+масштаб, маппинги

**Этап:** `ревизия + лестница`  
**Строки в `overleaf.tex`:** 325–324  
**Действие:** **ВСТАВИТЬ**

**Куда:** после строки `The authors used Claude (Anthropic) and DeepSeek to assist with typesetting, phrasing of s`

```latex
% \section{Reproducibility}

% An anonymized snapshot of the full pipeline (encoder fine-tuning, cost-aware search, conformal evaluation, multi-seed orchestration) is available at \url{https://anonymous.4open.science/r/selective-emotion-classification-80BB}. The non-anonymous repository will be released upon acceptance. The repository contains \texttt{scripts/run\_paper\_overnight.sh}, which regenerates the reported tables and figures from the released cached LLM verifier outputs and re-runs encoder fine-tuning and the NSGA-II search in $\approx2$ hours on a single Apple-Silicon laptop. Package versions, command-line arguments, and hyperparameter configurations are included in the released configuration files.

% Each analysis in the appendices has one script and one output artifact, all released: escalation gates (Appendix~\ref{sec:gates}) from \texttt{rebuttal\_alt\_gates.py}; slice characterization (Appendix~\ref{sec:slice}) from \texttt{rebuttal\_slice\_characterization.py}; per-class analysis (Appendix~\ref{sec:perclass}) from \texttt{rebuttal\_per\_class\_analysis.py}; measured latency (Appendix~\ref{sec:latency}) from \texttt{rebuttal\_measured\_latency.py}; AG News (Appendix~\ref{sec:agnews}) from \texttt{rebuttal\_new\_task.py}; and the second LLM family (Appendix~\ref{sec:gemma}) from \texttt{rebuttal\_gemma\_verifier.py}. Encoder logits, embeddings, frozen split indices, and per-example verifier predictions are cached in the repository, so every appendix table can be recomputed offline without re-running any model.
```

---

### 25. Приложение: Measured Deployment Latency

**Этап:** `ревизия`  
**Строки в `overleaf.tex`:** 325–324  
**Действие:** **ВСТАВИТЬ**

**Куда:** после строки `% Each analysis in the appendices has one script and one output artifact, all released: es`

```latex
\section{Measured Deployment Latency}\label{sec:latency}

Table~\ref{tab:latency} reports wall-clock latency measured on the machine that produced every result in this paper (Apple Silicon; encoders on MPS, LLMs served by Ollama), averaged over the full GoEmotions test split. The $10\times$ proxy used inside the search understates the measured gap by one to two orders of magnitude, so the search was biased in favour of LLM verifiers and the negative result holds a fortiori. We do not have energy instrumentation; on fixed hardware, wall-clock and call counts are monotone proxies for it. Latency is reported for sequential execution, which is how the router would run a single request; the parenthesised wall-clock column reflects the concurrency used to produce the cached predictions.

\begin{table}[h]
\centering
\small
% EXTENDED with the size-ladder rungs. Original caption and table:
% \caption{Measured per-example latency on GoEmotions. Ratio is relative to one RoBERTa-base forward at batch size 1 ($0.0072$\,s; $0.0051$\,s at batch size 32).}
% \begin{tabular}{lccc}
% \toprule
% System & LLM calls & s/example & Ratio \\
% \midrule
% RoBERTa-base (encoder)   & 0 & 0.0072 & $1\times$ \\
% LoRA Qwen3.5-4B          & 1 & 0.503  & $70\times$ \\
% Zero-shot Qwen3.5-4B     & 1 & 0.740  & $102\times$ \\
% Zero-shot Gemma3-4B      & 1 & 1.533  & $212\times$ \\
% Heterogeneous voting $k{=}3$ & 3 & 5.315 & $735\times$ \\
% Voting $k{=}3$           & 3 & 5.339  & $738\times$ \\
% MultiAgentESC            & 3 & 7.117  & $984\times$ \\
% Self-consistency $k{=}5$ & 5 & 8.911  & $1232\times$ \\
% \bottomrule
% \end{tabular}
\caption{Measured per-example latency on GoEmotions. Ratio is relative to one RoBERTa-base forward at batch size 1 ($0.0072$\,s; $0.0051$\,s at batch size 32). The lower block is the size ladder of Appendix~\ref{sec:gemma}: those verifiers are served by a third-party API, so their wall-clock is dominated by the network and by another tenant's batching and is \emph{not} comparable to the local measurements above. We therefore report the call count, which is comparable, and mark latency as not applicable. None of them can be deployed on the hardware assumed throughout this paper -- $122$B-A10B and $397$B-A17B do not fit, and Qwen3.7-Max has no public weights at all -- which strengthens rather than weakens the cost argument.}
\label{tab:latency}
\resizebox{\columnwidth}{!}{%
\begin{tabular}{lccc}
\toprule
System & LLM calls & s/example & Ratio \\
\midrule
RoBERTa-base (encoder)   & 0 & 0.0072 & $1\times$ \\
LoRA Qwen3.5-4B          & 1 & 0.503  & $70\times$ \\
Zero-shot Qwen3.5-4B     & 1 & 0.740  & $102\times$ \\
Zero-shot Gemma3-4B      & 1 & 1.533  & $212\times$ \\
Heterogeneous voting $k{=}3$ & 3 & 5.315 & $735\times$ \\
Voting $k{=}3$           & 3 & 5.339  & $738\times$ \\
MultiAgentESC            & 3 & 7.117  & $984\times$ \\
Self-consistency $k{=}5$ & 5 & 8.911  & $1232\times$ \\
\midrule
\multicolumn{4}{l}{\emph{Size ladder (third-party API; not locally deployable)}} \\
Qwen3.5-9B               & 1 & n/a & n/a \\
Qwen3.5-27B              & 1 & n/a & n/a \\
Qwen3.5-122B-A10B        & 1 & n/a & n/a \\
Qwen3.5-397B-A17B        & 1 & n/a & n/a \\
Qwen3.7-Max              & 1 & n/a & n/a \\
\bottomrule
\end{tabular}}
\end{table}
```

---

### 26. Приложение: Alternative Escalation Gates

**Этап:** `ревизия`  
**Строки в `overleaf.tex`:** 325–324  
**Действие:** **ВСТАВИТЬ**

**Куда:** после строки `\end{tabular}}`

```latex
\section{Alternative Escalation Gates}\label{sec:gates}

\textbf{Gate definitions.} All gates score every test example and forward the top-$B$ fraction under a matched budget $B$, so quality differences cannot come from forwarding different numbers of examples. \emph{Confidence} uses the temperature-scaled margin of Section~\ref{sec:method}. \emph{Ensemble disagreement} counts argmax disagreements across the three RoBERTa seeds, breaking ties by margin~\cite{lakshminarayanan2017ensembles}. \emph{Cross-architecture disagreement} does the same between RoBERTa and DeBERTa-v3-base. The \emph{learned router} is a logistic regression on calibrated confidence features fit on validation data to predict encoder error (test AUC $0.763$-$0.765$ across seeds). \emph{$k$NN novelty} is the mean L2 distance to the $k{=}10$ nearest training embeddings~\cite{sun2022knnood}; \emph{Mahalanobis} is the distance to the nearest class centroid under a Ledoit-Wolf covariance estimated on 10k training examples~\cite{lee2018mahalanobis}. The \emph{oracle} forwards exactly the examples the encoder gets wrong (filling the remaining budget with the lowest-margin correct ones), and therefore upper-bounds any escalation rule at that budget.

\textbf{Results.} Table~\ref{tab:gates_full} gives the full grid. Two regimes are visible. At budgets at or above $60\%$ the verifier is the binding constraint: even the oracle gate yields no significant gain for the strongest compact LLM. At a $20\%$ budget the gate becomes the binding constraint: the oracle would lift end-to-end macro-F1 to $0.694$, but the best implementable gate reaches $0.624$, statistically indistinguishable from encoder-only ($0.618{\pm}0.004$) and from cheaper non-LLM alternatives -- a second encoder ($0.623$ at $\approx1.3\times$ latency) and the $k{=}3$ encoder ensemble ($0.622$ at $3\times$) -- while the LLM hybrid costs $\approx15\times$. Zero-shot Qwen is significantly worse than the encoder under every gate at every budget.

\begin{table}[h]
\centering
\small
\caption{All escalation gates at matched forwarding budgets (GE, 3 encoder seeds). $J$: Jaccard overlap of the forwarded set with the confidence gate at the same budget. $\Delta$: verifier minus encoder accuracy on the forwarded set; $p$ is Stouffer-combined exact McNemar for LoRA-Qwen. $F_1$: end-to-end macro-F1 of the LoRA-Qwen hybrid over the full test split; encoder-only is $0.618{\pm}0.004$ on the same cached outputs. The last two columns give $\Delta$ for zero-shot Qwen and for a DeBERTa second encoder.}
\label{tab:gates_full}
\resizebox{\columnwidth}{!}{%
\begin{tabular}{lcccccc}
\toprule
& & \multicolumn{3}{c}{LoRA Qwen} & Qwen ZS & 2nd enc. \\
\cmidrule(lr){3-5}\cmidrule(lr){6-6}\cmidrule(lr){7-7}
Gate & $J$ & $\Delta$ & $p$ & $F_1$ & $\Delta$ & $\Delta$ \\
\midrule
\multicolumn{7}{l}{\emph{Forwarding budget 20\%}} \\
\quad Confidence (margin) & 1.00 & $+0.034$ & $0.002$ & 0.620 & $-0.088$ & $+0.021$ \\
\quad Ensemble disagreement & 0.75 & $+0.044$ & ${<}10^{-3}$ & 0.621 & $-0.083$ & $+0.020$ \\
\quad Cross-arch.\ disagreement & 0.60 & $+0.044$ & ${<}10^{-3}$ & 0.624 & $-0.078$ & $-0.014$ \\
\quad Learned router & 0.56 & $+0.030$ & $0.010$ & 0.616 & $-0.085$ & $+0.022$ \\
\quad $k$NN novelty & 0.23 & $+0.010$ & $0.30$ & 0.616 & $-0.164$ & $-0.004$ \\
\quad Mahalanobis novelty & 0.20 & $+0.017$ & $0.06$ & 0.619 & $-0.152$ & $-0.009$ \\
\quad \textbf{Oracle} & 0.38 & $+0.344$ & ${<}10^{-3}$ & 0.694 & $+0.327$ & $+0.235$ \\
\midrule
\multicolumn{7}{l}{\emph{Forwarding budget 40\%}} \\
\quad Confidence (margin) & 1.00 & $+0.012$ & $0.12$ & 0.615 & $-0.128$ & $+0.002$ \\
\quad Ensemble disagreement & 0.98 & $+0.012$ & $0.10$ & 0.615 & $-0.128$ & $+0.003$ \\
\quad Cross-arch.\ disagreement & 0.93 & $+0.012$ & $0.11$ & 0.618 & $-0.129$ & $-0.007$ \\
\quad Learned router & 0.81 & $+0.011$ & $0.15$ & 0.614 & $-0.134$ & $+0.004$ \\
\quad $k$NN novelty & 0.43 & $+0.005$ & $0.52$ & 0.619 & $-0.173$ & $-0.006$ \\
\quad Mahalanobis novelty & 0.40 & $+0.008$ & $0.21$ & 0.618 & $-0.168$ & $-0.001$ \\
\quad \textbf{Oracle} & 0.57 & $+0.127$ & ${<}10^{-3}$ & 0.668 & $+0.103$ & $+0.051$ \\
\midrule
\multicolumn{7}{l}{\emph{Forwarding budget 60\%}} \\
\quad Confidence (margin) & 1.00 & $+0.002$ & $0.80$ & 0.611 & $-0.167$ & $-0.003$ \\
\quad Ensemble disagreement & 1.00 & $+0.002$ & $0.80$ & 0.611 & $-0.167$ & $-0.003$ \\
\quad Cross-arch.\ disagreement & 0.99 & $+0.002$ & $0.74$ & 0.612 & $-0.167$ & $-0.005$ \\
\quad Learned router & 0.91 & $-0.000$ & $0.97$ & 0.610 & $-0.166$ & $-0.003$ \\
\quad $k$NN novelty & 0.66 & $-0.003$ & $0.63$ & 0.611 & $-0.185$ & $-0.005$ \\
\quad Mahalanobis novelty & 0.63 & $-0.003$ & $0.55$ & 0.610 & $-0.179$ & $-0.004$ \\
\quad \textbf{Oracle} & 0.87 & $+0.017$ & $0.002$ & 0.621 & $-0.112$ & $+0.000$ \\
\midrule
\multicolumn{7}{l}{\emph{Forwarding budget 67.9\% (paper)}} \\
\quad Confidence (margin) & 1.00 & $-0.002$ & $0.64$ & 0.610 & $-0.181$ & $-0.004$ \\
\quad Ensemble disagreement & 1.00 & $-0.002$ & $0.65$ & 0.610 & $-0.181$ & $-0.004$ \\
\quad Cross-arch.\ disagreement & 1.00 & $-0.002$ & $0.62$ & 0.610 & $-0.181$ & $-0.004$ \\
\quad Learned router & 0.93 & $-0.004$ & $0.49$ & 0.610 & $-0.182$ & $-0.003$ \\
\quad $k$NN novelty & 0.76 & $-0.005$ & $0.35$ & 0.610 & $-0.192$ & $-0.004$ \\
\quad Mahalanobis novelty & 0.73 & $-0.002$ & $0.69$ & 0.611 & $-0.189$ & $-0.004$ \\
\quad \textbf{Oracle} & 0.93 & $+0.003$ & $0.38$ & 0.614 & $-0.155$ & $-0.003$ \\
\midrule
\multicolumn{7}{l}{\emph{Forwarding budget 80\%}} \\
\quad Confidence (margin) & 1.00 & $-0.005$ & $0.28$ & 0.608 & $-0.198$ & $-0.004$ \\
\quad Ensemble disagreement & 1.00 & $-0.005$ & $0.28$ & 0.608 & $-0.198$ & $-0.004$ \\
\quad Cross-arch.\ disagreement & 1.00 & $-0.005$ & $0.28$ & 0.608 & $-0.198$ & $-0.004$ \\
\quad Learned router & 0.98 & $-0.005$ & $0.27$ & 0.608 & $-0.199$ & $-0.003$ \\
\quad $k$NN novelty & 0.87 & $-0.004$ & $0.34$ & 0.610 & $-0.203$ & $-0.003$ \\
\quad Mahalanobis novelty & 0.87 & $-0.004$ & $0.34$ & 0.609 & $-0.204$ & $-0.003$ \\
\quad \textbf{Oracle} & 0.98 & $-0.004$ & $0.31$ & 0.608 & $-0.192$ & $-0.004$ \\
\bottomrule
\end{tabular}}
\end{table}

\textbf{Note on the encoder-only reference.} The gate and slice analyses in this appendix and in Appendix~\ref{sec:slice} are computed on the released per-example outputs of the verifier-slot search runs, whose encoder-only full-test macro-F1 is $0.618{\pm}0.004$; Table~\ref{tab:main} aggregates the primary search runs and reports $0.623{\pm}0.005$. The gap is within seed noise, and every comparison we draw is made within one set of runs, so no conclusion depends on it.
```

---

### 27. Приложение: Characterizing the Forwarded Slice

**Этап:** `ревизия`  
**Строки в `overleaf.tex`:** 325–324  
**Действие:** **ВСТАВИТЬ**

**Куда:** после строки `\textbf{Note on the encoder-only reference.} The gate and slice analyses in this appendix `

```latex
\section{Characterizing the Forwarded Slice}\label{sec:slice}

We joined the GoEmotions test split to the raw multi-rater release by example id (join coverage $5427/5427$), which gives, for every example, the individual annotator votes behind the aggregated gold label. Table~\ref{tab:slice_props} compares the forwarded and accepted slices on annotation and representation statistics, and Table~\ref{tab:agreement_bins} bins the forwarded slice by annotator plurality (the figure form is Fig.~\ref{fig:agreement}). The forwarded slice is not merely ``harder''; it is systematically the region where the human annotators themselves disagreed, and where the gold label is supported by a thin plurality. This is why a verifier that shares the taxonomy -- whether a compact LLM or a second encoder -- cannot recover it, and it predicts that the residual error is largely irreducible without changing the label definition or the annotation protocol~\cite{plank2022variation,uma2021disagreement}.

\begin{table}[h]
\centering
\small
\caption{Forwarded vs.\ accepted examples on GoEmotions (mean over 3 encoder seeds). Significance is Mann-Whitney over the pooled per-example values.}
\label{tab:slice_props}
\resizebox{\columnwidth}{!}{%
\begin{tabular}{lccc}
\toprule
Property & Forwarded & Accepted & $p$ \\
\midrule
Examples ($n$)                    & 3685 & 1742 & -- \\
Annotator plurality agreement     & 0.713 & 0.882 & ${<}10^{-169}$ \\
Full-agreement rate               & 24.8\% & 64.4\% & -- \\
Raters supporting the gold label  & 0.706 & 0.878 & -- \\
Minority-class share              & 40.1\% & 16.4\% & -- \\
Embedding novelty ($k$NN dist.)   & 0.535 & 0.347 & $\approx0$ \\
\bottomrule
\end{tabular}}
\end{table}

\begin{figure}[h]
\centering
\includegraphics[width=\linewidth]{figures/agreement_bins.pdf}
\caption{Accuracy on the forwarded slice by annotator plurality agreement (GE, mean$\pm$std over 3 encoder seeds). Encoder and verifier accuracy are governed by the same variable -- how much the human annotators agreed -- which is why a verifier sharing the taxonomy cannot recover the slice.}
\label{fig:agreement}
\end{figure}

\begin{table}[h]
\centering
\small
\caption{The forwarded slice binned by annotator plurality agreement (GE, mean over 3 seeds). Encoder and verifier accuracy move together with human agreement; $70\%$ of the slice lies in the two lowest-agreement bins.}
\label{tab:agreement_bins}
\resizebox{\columnwidth}{!}{%
\begin{tabular}{lcccc}
\toprule
Plurality & Share & Encoder & LoRA Qwen & Qwen ZS \\
\midrule
$\le0.50$    & 14.3\% & 0.400 & 0.419 & 0.362 \\
$0.50$-$0.75$ & 55.7\% & 0.549 & 0.560 & 0.391 \\
$0.75$-$1.00$ & 5.3\%  & 0.727 & 0.677 & 0.473 \\
$1.00$       & 24.8\% & 0.746 & 0.713 & 0.449 \\
\bottomrule
\end{tabular}}
\end{table}
```

---

### 28. Приложение: Per-Class Analysis

**Этап:** `ревизия`  
**Строки в `overleaf.tex`:** 325–324  
**Действие:** **ВСТАВИТЬ**

**Куда:** после строки `\end{tabular}}`

```latex
\section{Per-Class Analysis}\label{sec:perclass}

Table~\ref{tab:per_class} answers which emotions the gate keeps and what the verifier does to them. \emph{Joy} is the only high-confidence class ($38.7\%$ forwarded, mean confidence $0.756$); every other class is forwarded at $74$-$88\%$. On the forwarded slice, LoRA-Qwen's corrections are almost entirely a \emph{neutral} bias ($+315$ net), which is cancelled by corruptions of \emph{joy}, \emph{anger}, and \emph{surprise} ($-308$ combined), leaving a net of $-8$ examples -- the aggregate statistical tie of Table~\ref{tab:rejected_slice}, now decomposed. Zero-shot Qwen shows the same bias without the compensating accuracy: $483$ corrections against $1150$ corruptions. The dominant confusions on the forwarded slice are \emph{neutral}$\leftrightarrow$\emph{joy} and \emph{neutral}$\leftrightarrow$\emph{anger} for both the encoder and the verifiers, i.e.\ the two systems fail on the same boundary.

\begin{table}[h]
\centering
\small
\caption{Per-class behaviour on GoEmotions (mean over 3 encoder seeds). Fwd.: fraction of the class forwarded by the gate; Conf.: mean encoder confidence; Enc.: encoder accuracy on the forwarded part of the class; the last three columns count how LoRA-Qwen changes the encoder's answers there.}
\label{tab:per_class}
\resizebox{\columnwidth}{!}{%
\begin{tabular}{lccccccc}
\toprule
Class & Fwd. & Conf. & Enc. & $n$ & corr. & corrupt. & net \\
\midrule
neutral  & 87.9\% & 0.485 & 0.577 & 1412 & 345 & 30  & $+315$ \\
sadness  & 74.5\% & 0.537 & 0.436 & 236  & 24  & 24  & $-0$ \\
fear     & 74.1\% & 0.550 & 0.622 & 67   & 4   & 11  & $-7$ \\
disgust  & 85.3\% & 0.496 & 0.394 & 72   & 2   & 9   & $-7$ \\
surprise & 87.7\% & 0.490 & 0.618 & 502  & 21  & 96  & $-75$ \\
anger    & 85.4\% & 0.497 & 0.558 & 600  & 35  & 115 & $-79$ \\
joy      & 38.7\% & 0.756 & 0.662 & 795  & 32  & 186 & $-154$ \\
\midrule
Total    & 67.9\% & --    & 0.586 & 3685 & 463 & 471 & $-8$ \\
\bottomrule
\end{tabular}}
\end{table}
```

---

### 29. Приложение: A Non-Affective Closed-Label Task

**Этап:** `ревизия`  
**Строки в `overleaf.tex`:** 325–324  
**Действие:** **ВСТАВИТЬ**

**Куда:** после строки `\end{tabular}}`

```latex
\section{A Non-Affective Closed-Label Task}\label{sec:agnews}

We replicated the complete pipeline on AG News~\cite{zhang2015agnews}, a 4-class news-topic dataset with no affective content, chosen because it is a closed-label task on which supervised encoders are very strong -- the hardest possible case for our claim, since it leaves an LLM verifier a large error budget to recover. RoBERTa-base was fine-tuned with the paper's recipe on a stratified 20k train subsample (2 epochs, batch 32, lr $2\times10^{-5}$, seeds 42/43/44), temperature-scaled on a held-out 2k validation subsample, and zero-shot Qwen3.5-4B was run on a frozen stratified 2k test subsample (greedy decoding, no parse failures). Splits are frozen once and shared by all seeds, so only fine-tuning randomness varies and the LLM predictions are identical across seeds.

Table~\ref{tab:agnews} sweeps the margin gate. Standalone, both systems are competent (encoder $0.936{\pm}0.003$, LLM $0.812$ macro-F1), and the gap between them is smaller than the gap between their per-slice accuracies at every budget: escalation replaces encoder answers that are right $50$-$88\%$ of the time with LLM answers that are right $44$-$68\%$ of the time. End-to-end macro-F1 therefore falls monotonically with the escalation budget, from $0.936$ with no escalation to $0.829$ at a $50\%$ budget. The effect is significant for budgets of $10\%$ and above; at a $5\%$ budget only 100 examples are forwarded and the comparison is underpowered.

\begin{table}[h]
\centering
\small
\caption{Margin-gate budget sweep on AG News (mean$\pm$std over 3 encoder seeds; $n=2000$ test examples). Enc.\ and LLM are accuracies on the forwarded slice, $\Delta$ their difference, $p$ the largest per-seed exact McNemar $p$-value, and $F_1$ the end-to-end macro-F1 of the escalating hybrid. Encoder-only macro-F1 is $0.936{\pm}0.003$.}
\label{tab:agnews}
\resizebox{\columnwidth}{!}{%
\begin{tabular}{lcccccc}
\toprule
Budget & $n_{\text{fwd}}$ & Enc. & LLM & $\Delta$ & $p$ & $F_1$ \\
\midrule
5\% & 100 & $0.500$ & $0.437$ & $-0.063{\pm}0.047$ & $1.00$ & $0.933{\pm}0.003$ \\
10\% & 200 & $0.622$ & $0.473$ & $-0.148{\pm}0.024$ & $0.01$ & $0.921{\pm}0.005$ \\
20\% & 400 & $0.751$ & $0.474$ & $-0.277{\pm}0.019$ & ${<}10^{-3}$ & $0.879{\pm}0.003$ \\
30\% & 600 & $0.818$ & $0.545$ & $-0.273{\pm}0.004$ & ${<}10^{-3}$ & $0.850{\pm}0.003$ \\
50\% & 1000 & $0.880$ & $0.676$ & $-0.204{\pm}0.002$ & ${<}10^{-3}$ & $0.829{\pm}0.002$ \\
\bottomrule
\end{tabular}}
\end{table}


% RENAMED: this appendix now covers both axes (family and scale) plus the
% cross-task capability control. The label is unchanged so every
% \ref{sec:gemma} elsewhere still resolves. Original:
% \section{A Second LLM Family}\label{sec:gemma}
```

---

### 30. Приложение: Verifier Family and Scale

**Этап:** `лестница`  
**Строки в `overleaf.tex`:** 325–324  
**Действие:** **ВСТАВИТЬ**

**Куда:** после строки `% RENAMED: this appendix now covers both axes (family and scale) plus the`

```latex
\section{Verifier Family and Scale}\label{sec:gemma}

\paragraph{A second family.}
To check that the conclusion is not an artifact of the Qwen family, we ran zero-shot Gemma3-4B~\cite{gemma3} through the identical protocol (Ollama, greedy decoding, same prompt template, full GoEmotions test split, no parse failures). Standalone macro-F1 is $0.353$, below zero-shot Qwen ($0.429$), and on the rejected slice it is far worse than the encoder ($\Delta=-0.261{\pm}0.010$ over 3 encoder seeds, Stouffer-combined $p\approx0$). Its measured latency is $212\times$ an encoder forward (Table~\ref{tab:latency}). The selection effect therefore reproduces on a second, independently trained compact-LLM family.

% NEW: the size ladder -- the positive control for the word "compact".
\paragraph{A size ladder.}
Family robustness leaves a sharper question open: our largest verifier was $4$B, so the failure could be a capacity limit rather than a property of gating. We therefore fixed everything except scale. The prompt, the verbalizer, greedy decoding ($T{=}0$, $32$ output tokens), the parser and the full $5427$-example test split are shared with the $4$B runs, and reasoning is disabled at every rung (no rung billed a single reasoning token). The criterion for a rung to \emph{win} -- a significant positive slice $\Delta$ (Stouffer $p<0.05$ over the three encoder seeds) \emph{and} an end-to-end hybrid macro-F1 above encoder-only beyond seed noise -- was fixed before any rung ran, and every rung we ran is reported.

The ladder stays inside the Qwen3.5 generation that produced the paper's $4$B backbone, so the $4$B result lies on the same curve rather than beside it: $9$B and $27$B dense, then $122$B-A10B and $397$B-A17B mixture-of-experts~\cite{qwen35}, all open-weight, plus the closed frontier model Qwen3.7-Max~\cite{qwen37max} as an upper bound from what is available. Table~\ref{tab:ladder} and Fig.~\ref{fig:ladder} report the result: no rung wins, and none comes close. Across a ${\approx}100\times$ span of parameters the slice deficit is flat, standalone macro-F1 varies by less than $0.04$, and hybrid macro-F1 \emph{falls} as the verifier grows -- at a $20\%$ budget from $0.600$ ($4$B) to $0.566$ (Qwen3.7-Max), every value below the $0.618{\pm}0.004$ of encoder-only.

\begin{table}[h]
\centering
\small
\caption{Verifier size ladder on GE, zero-shot, one protocol, 3 encoder seeds. \emph{Act.} is active parameters ($=$ total for dense models). $\Delta$ is verifier minus encoder accuracy on the forwarded slice (encoder $0.586{\pm}0.014$); every $\Delta$ has Stouffer-combined exact McNemar $p<10^{-180}$. \emph{Hyb.} is end-to-end hybrid macro-F1 on the full split at a $20\%$ budget and at the paper's budget ($67.9\%$); encoder-only is $0.618{\pm}0.004$. No rung meets the pre-registered winning criterion, and hybrid quality degrades monotonically with scale.}
\label{tab:ladder}
\resizebox{\columnwidth}{!}{%
\begin{tabular}{lccccc}
\toprule
Verifier & Tot./Act. & $F_1$ & $\Delta$ vs.\ enc. & Hyb.\ $20\%$ & Hyb.\ paper \\
\midrule
Qwen3.5-4B        & $4$/$4$B     & $0.429$ & $-0.181{\pm}0.010$ & $0.600$ & $0.479$ \\
Qwen3.5-9B        & $9$/$9$B     & $0.396$ & $-0.212{\pm}0.006$ & $0.584$ & $0.442$ \\
Qwen3.5-27B       & $27$/$27$B   & $0.398$ & $-0.192{\pm}0.009$ & $0.582$ & $0.452$ \\
Qwen3.5-122B-A10B & $122$/$10$B  & $0.399$ & $-0.204{\pm}0.006$ & $0.578$ & $0.445$ \\
Qwen3.5-397B-A17B & $397$/$17$B  & $0.400$ & $-0.212{\pm}0.006$ & $0.571$ & $0.444$ \\
Qwen3.7-Max       & undisclosed  & $0.392$ & $-0.221{\pm}0.008$ & $0.566$ & $0.439$ \\
\midrule
\emph{Encoder only}    & --       & $0.618$ & --                 & $0.618$ & $0.618$ \\
\emph{Qwen3.5-4B LoRA} & $4$/$4$B & $0.608$ & $-0.002{\pm}0.002$ & --      & $0.610$ \\
\bottomrule
\end{tabular}}
\end{table}

\begin{figure}[h]
\centering
\includegraphics[width=\columnwidth]{figures/size_ladder.pdf}
\caption{Slice $\Delta$ against verifier size, with $95\%$ paired-bootstrap intervals. The gap neither closes nor trends; the dashed line is the supervised $4$B verifier, the only configuration that reaches encoder parity.}
\label{fig:ladder}
\end{figure}

% NEW: the cross-task control, i.e. the answer to "are large LLMs simply bad
% at this task?".
\paragraph{Is this a capability ceiling?}
A flat ladder could mean the models cannot do the task. To separate that from the labelling convention, we ran the same ladder on the three other datasets in this study, holding prompt skeleton, decoding and parser fixed (Table~\ref{tab:crosstask}, Fig.~\ref{fig:crosstask}). Scale lifts all three. The contrast with CEDR is the sharpest: the verifiers reach $0.75$-$0.83$ macro-F1 there while the transferred XLM-R encoder scores $0.577$ on the same five classes, so these models read emotion well -- in Russian, on a five-class Ekman subset -- when the convention is one they can infer. (CEDR gold covers five of the seven Ekman classes, so all CEDR figures here average over those five; the encoder's seven-way average, which charges it for two structurally absent classes, would be $0.412$.) Only GE, whose $28$ emotions are folded into $7$ Ekman classes by a fixed annotator convention, stays flat. Because the ladder rungs on AG News, ED and CEDR are standalone runs, these rows speak to verifier capability, not to gated escalation; the gated analysis remains GE (Table~\ref{tab:ladder}) and AG News (Appendix~\ref{sec:agnews}).

\begin{table}[h]
\centering
\small
\caption{The same ladder, four tasks, standalone macro-F1. Scale lifts every task whose labels carry no dataset-specific grouping convention; GE is the exception, and the only task where the ladder declines.}
\label{tab:crosstask}
\resizebox{\columnwidth}{!}{%
\begin{tabular}{lcccccc c}
\toprule
Task & $4$B & $9$B & $27$B & $122$B & $397$B & Max & $\Delta$ \\
\midrule
AG News (topic)   & $0.812$ & $0.796$ & $0.855$ & $0.852$ & $0.880$ & $0.885$ & $+0.073$ \\
CEDR (ru emotion) & $0.746$ & $0.752$ & $0.784$ & $0.805$ & $0.809$ & $0.827$ & $+0.081$ \\
ED (emotion)      & $0.564$ & $0.587$ & $0.626$ & $0.612$ & $0.629$ & $0.650$ & $+0.086$ \\
\midrule
GoEmotions        & $0.429$ & $0.396$ & $0.398$ & $0.399$ & $0.400$ & $0.392$ & $-0.037$ \\
\bottomrule
\end{tabular}}
\end{table}

\begin{figure}[h]
\centering
\includegraphics[width=\columnwidth]{figures/ladder_crosstask.pdf}
\caption{Standalone macro-F1 against verifier size on four tasks. GoEmotions is the only ladder that does not rise, which locates the difficulty in its label convention rather than in the models.}
\label{fig:crosstask}
\end{figure}

% NEW: why GoEmotions differs -- agreement structure and the per-class
% decomposition of the macro-F1 decline.
\paragraph{Why GoEmotions differs.}
Two measurements identify the cause. First, on GE the verifiers agree with \emph{each other} far more than with the labels, and that gap is by far the largest of the four tasks:

\begin{center}\small
\begin{tabular}{lccc}
\toprule
Task & model--model & vs.\ gold & gap \\
\midrule
GoEmotions & $0.778$ & $0.481$ & $0.297$ \\
ED         & $0.860$ & $0.653$ & $0.207$ \\
AG News    & $0.929$ & $0.850$ & $0.079$ \\
CEDR       & $0.813$ & $0.765$ & $0.047$ \\
\bottomrule
\end{tabular}
\end{center}

\noindent On GE the four largest rungs are unanimous on $67.7\%$ of examples yet match the label only $56.0\%$ of the time there, against $91.9\%$ unanimity at $90.4\%$ accuracy on AG News. The verifiers are consistent; they are calibrated to a different convention. Their errors fall along the seams of the official grouping: where the gold label is \emph{surprise}, Qwen3.7-Max answers \emph{neutral} $43\%$ of the time (the mapping folds \emph{realization}, \emph{confusion} and \emph{curiosity} into \emph{surprise}), and where it is \emph{anger} it answers \emph{disgust} $21\%$ of the time (the mapping folds \emph{annoyance} and \emph{disapproval} into \emph{anger}).

Second, the macro-F1 decline along the GE ladder is not a broad degradation but one rare class. Decomposing $0.429$ ($4$B) $\to 0.392$ (Max) by class, \emph{disgust} contributes $-0.030$ of the $-0.038$ total ($79\%$): its per-class F1 falls $0.333\to0.126$ because the larger model predicts \emph{disgust} on $11.0\%$ of examples where the true share is $1.5\%$. Overall accuracy is flat ($0.487\to0.468$) and the predicted label distribution actually moves \emph{closer} to gold (total variation $0.199\to0.139$); the larger models simply draw an \emph{anger}/\emph{disgust} distinction the taxonomy collapses, and macro-averaging over a $1.5\%$ class punishes that disproportionately. Treating the first gold label as the target is not the cause either: scoring leniently against any of an example's gold Ekman labels raises every rung by the same $+0.023$ to $+0.027$.

% NEW: the prompt-fairness check, i.e. "maybe you just prompted them badly".
\paragraph{Can the convention be prompted?}
If the gap is a convention, telling the model the convention should close it. We re-ran a frozen random $2000$-example subsample of the GE test split with the grouping made explicit in the prompt -- \emph{anger (also: annoyance, disapproval)}, \emph{surprise (also: realization, confusion, curiosity)}, and so on -- against the same subsample under the standard prompt. It helps, more for larger models, and nowhere near enough:

\begin{center}\small
\begin{tabular}{lcc}
\toprule
Verifier & macro-F1 & accuracy \\
\midrule
Qwen3.5-4B        & $0.428 \to 0.450$ & $0.481 \to 0.510$ \\
Qwen3.5-9B        & $0.380 \to 0.396$ & $0.476 \to 0.500$ \\
Qwen3.5-397B-A17B & $0.385 \to 0.408$ & $0.476 \to 0.507$ \\
Qwen3.7-Max       & $0.367 \to 0.406$ & $0.450 \to 0.502$ \\
\bottomrule
\end{tabular}
\end{center}

\noindent The largest model gains the most ($+0.039$ macro-F1, $+0.052$ accuracy), consistent with it having drifted furthest along the \emph{anger}/\emph{disgust} seam, but even with the convention spelled out it reaches $0.406$ against the encoder's $0.586$ on the slice. A grouping convention can be described in a prompt only partially; the rest has to be learned from labelled data, which is exactly what the LoRA verifier does and why it is the one configuration that ties.

\paragraph{Caveats.}
Four belong with these numbers. First, the $4$B rungs and Gemma3-4B are local Ollama runs at Q4\_K\_M, whereas the API rungs are served at bf16/fp8; serving precision therefore varies along the ladder, though the direction of that effect would favour the larger rungs. Second, $9$B and $27$B are dense while $122$B-A10B and $397$B-A17B are sparse, so we report total and active parameters separately; the dense and sparse rungs nonetheless sit on the same flat line. Third, Qwen3.7-Max is closed-weights with an undisclosed size, which is why it is drawn detached from the scaling curve. Fourth, we could not evaluate the newer Qwen3.8-Max at all: its endpoint refuses the request with \emph{``reasoning is mandatory for this endpoint and cannot be disabled''}. Forcing reasoning on would vary the decoding regime together with scale and multiply the per-call cost, which weighs against the cheap-escalation premise rather than for it. Because models behind an API can change silently, the exact model identifiers, the serving provider and the run date are recorded alongside every cached prediction.
```

---

### 31. Приложение: Label Mappings

**Этап:** `ревизия`  
**Строки в `overleaf.tex`:** 325–324  
**Действие:** **ВСТАВИТЬ**

**Куда:** после строки `Four belong with these numbers. First, the $4$B rungs and Gemma3-4B are local Ollama runs `

```latex
\section{Label Mappings}\label{sec:mappings}

For \textbf{GoEmotions} we apply the official Ekman grouping released by the dataset authors~\cite{demszky2020goemotions} without modification: \emph{anger} $\leftarrow$ anger, annoyance, disapproval; \emph{disgust} $\leftarrow$ disgust; \emph{fear} $\leftarrow$ fear, nervousness; \emph{joy} $\leftarrow$ joy, amusement, approval, excitement, gratitude, love, optimism, relief, pride, admiration, desire, caring; \emph{sadness} $\leftarrow$ sadness, disappointment, embarrassment, grief, remorse; \emph{surprise} $\leftarrow$ surprise, realization, confusion, curiosity; \emph{neutral} $\leftarrow$ neutral.

For \textbf{EmpatheticDialogues} the 32 situation labels are mapped by a fixed dictionary released with our code, following the lexical correspondence of the original label names: \emph{anger} $\leftarrow$ angry, furious, annoyed; \emph{disgust} $\leftarrow$ disgusted; \emph{fear} $\leftarrow$ afraid, terrified, anxious, apprehensive; \emph{joy} $\leftarrow$ joyful, excited, proud, grateful, hopeful, trusting, content, anticipating, confident, caring, faithful; \emph{sadness} $\leftarrow$ sad, devastated, guilty, ashamed, lonely, jealous, embarrassed, disappointed; \emph{surprise} $\leftarrow$ surprised, impressed; \emph{neutral} $\leftarrow$ sentimental, nostalgic, prepared. The mapping is fixed before any experiment and is identical for the encoder and every LLM baseline, so it cannot favour either system.

\textbf{CEDR} is already annotated in an Ekman subset (joy, sadness, surprise, fear, anger) and is used unchanged; it has no \emph{disgust} and no separate \emph{neutral} class, which is why we treat it as a diagnostic rather than a directly comparable benchmark. \textbf{AG News} uses its four original topic labels (world, sports, business, sci/tech) with no mapping.
```

---

### 32. Приложение Reproducibility: скрипты

**Этап:** `лестница`  
**Строки в `overleaf.tex`:** 329–328  
**Действие:** **ВСТАВИТЬ**

**Куда:** после строки `\section{Reproducibility}`

```latex
% EXTENDED with the size-ladder and diagnostics scripts. Original:
% Each analysis in the appendices has one script and one output artifact, all released: escalation gates (Appendix~\ref{sec:gates}) from \texttt{rebuttal\_alt\_gates.py}; slice characterization (Appendix~\ref{sec:slice}) from \texttt{rebuttal\_slice\_characterization.py}; per-class analysis (Appendix~\ref{sec:perclass}) from \texttt{rebuttal\_per\_class\_analysis.py}; measured latency (Appendix~\ref{sec:latency}) from \texttt{rebuttal\_measured\_latency.py}; AG News (Appendix~\ref{sec:agnews}) from \texttt{rebuttal\_new\_task.py}; and the second LLM family (Appendix~\ref{sec:gemma}) from \texttt{rebuttal\_gemma\_verifier.py}. Encoder logits, embeddings, frozen split indices, and per-example verifier predictions are cached in the repository, so every appendix table can be recomputed offline without re-running any model.
Each analysis in the appendices has one script and one output artifact, all released: escalation gates (Appendix~\ref{sec:gates}) from \texttt{rebuttal\_alt\_gates.py}; slice characterization (Appendix~\ref{sec:slice}) from \texttt{rebuttal\_slice\_characterization.py}; per-class analysis (Appendix~\ref{sec:perclass}) from \texttt{rebuttal\_per\_class\_analysis.py}; measured latency (Appendix~\ref{sec:latency}) from \texttt{rebuttal\_measured\_latency.py}; AG News (Appendix~\ref{sec:agnews}) from \texttt{rebuttal\_new\_task.py}; the second LLM family (Appendix~\ref{sec:gemma}) from \texttt{rebuttal\_gemma\_verifier.py}; and the verifier size ladder with its cross-task control (Appendix~\ref{sec:gemma}) from \texttt{rebuttal\_size\_ladder.py} and \texttt{rebuttal\_ladder\_diagnostics.py}, the former importing its prompt, decoding settings and label parser directly from the $4$B scripts so the protocol cannot drift between rungs or tasks. Encoder logits, embeddings, frozen split indices, and per-example verifier predictions are cached in the repository, so every appendix table can be recomputed offline without re-running any model -- including the ladder, whose API predictions are cached together with their model identifiers, serving provider and run date.
```

---

## Итого

32 правок. После их применения `overleaf.tex` побайтово совпадёт с `paper/main.tex`.

**Не забыть про фигуры.** Локальная версия ссылается на пять файлов в `figures/`,
из них двух в Overleaf нет — их надо загрузить, иначе сборка упадёт:

- `figures/size_ladder.pdf`
- `figures/ladder_crosstask.pdf`

Остальные три (`pareto_verifiers.pdf`, `risk_coverage_curve.pdf`, `agreement_bins.pdf`)
в проекте уже есть.

**Проверка после переноса:** сборка без ошибок, 17 страниц, ни одного `??` и ни одного
`Citation undefined`. Числа сверены с `data/results/`.

**Аффилиации.** В шапке текущего Overleaf мелькает `Central University`, локально в
закомментированном camera-ready блоке — HSE University / Sber AI Lab / ISP RAS.
Свести вручную, я не знаю, какой вариант актуальный.
