# Правки `paper/main.tex`: лестница размеров и межзадачный контроль

Дополнение к [`diff_before_after.md`](diff_before_after.md) — только правки от 2026-08-24,
вносящие эксперименты из [`size_ladder_report.md`](size_ladder_report.md).
Формат тот же, блоки идут в порядке появления в статье.

- **БЫЛО / СТАЛО** — найти первый блок в Overleaf и заменить целиком на второй.
- **ВСТАВИТЬ** — нового текста в старой версии нет.
- **ЗАКОММЕНТИРОВАТЬ** — блок убран из компиляции, но оставлен в файле под `%`.

В самом `main.tex` каждая заменённая строка сохранена над своей заменой как `%`-комментарий
с однострочным пояснением, зачем правка. Полный unified diff — `main_tex_changes.diff`.

> **Почему в Overleaf «всё новое».** Track Changes пишет правки, набранные *внутри*
> редактора; он не диф-движок. Если файл заменили целиком (загрузили или вставили
> select-all), Overleaf видит «удалили документ + вставили документ» и красит новым всё.
> Настоящий построчный диф даёт **History**, а не Track Changes. Правки локальные:
> 12 участков, +222/−13 строк, 83% строк побайтово не тронуты.

---

## Сводка

| # | Место | Тип | Зачем |
| --- | --- | --- | --- |
| 1 | Заголовок | ВСТАВИТЬ (комментарий) | «compact» уже доказательств — три альтернативы на решение с научником |
| 2 | Abstract | БЫЛО → СТАЛО | предложение про scope стало фактически неверным |
| 3 | §1, вклады | ВСТАВИТЬ (комментарий) | опциональный пятый вклад |
| 4 | §4.1 | БЫЛО → СТАЛО | сокращение #2 из change-log, дублирует Table 1 |
| 5 | §4.2 | БЫЛО → СТАЛО | сокращение #1 из change-log |
| 6 | §4.2 | ВСТАВИТЬ | **новый абзац: лестница размеров** |
| 7 | Table 2 | БЫЛО → СТАЛО | +5 строк лестницы, caption |
| 8 | §5 | БЫЛО → СТАЛО | сокращение #3 из change-log |
| 9 | §5 | ВСТАВИТЬ | **новый абзац: межзадачный контроль** |
| 10 | §5 | ЗАКОММЕНТИРОВАТЬ | сокращение #4, содержание дублируется в Limitations |
| 11 | §6 Conclusion | БЫЛО → СТАЛО | «LLMs up to 4B» стало неверным |
| 12 | Limitations | БЫЛО → СТАЛО | «7B+ вне scope» стало неверным |
| 13 | Ethics | БЫЛО → СТАЛО | предсказания получены через сторонний API |
| 14 | Приложение G | БЫЛО → СТАЛО | строки лестницы, латентность несравнима |
| 15 | Приложение L | БЫЛО → СТАЛО | переименование + всё наполнение |
| 16 | Приложение R | БЫЛО → СТАЛО | два новых скрипта |

**Связь с ревью:** закрывает gF8J-5 (сузить утверждения) уточнением границы, а не размыванием;
усиливает gF8J-4 (второй closed-label таск) и PSnx-W2 (общность); для P3G3-W6 добавлены скрипты.

---

### 1. Заголовок

**Где:** перед `\author`  
**Зачем:** лестница покрыла 4B→397B и закрытый флагман, поэтому «compact» описывает модели, с которых начинали, а не найденную границу. Живой заголовок не тронут.

**ВСТАВИТЬ**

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
```

---

### 2. Abstract

**Где:** последнее предложение  
**Зачем:** было «scoped to inference-time 3–4B … larger LLMs remain outside this study» — после лестницы это прямая ложь. Остальной abstract не тронут.

**БЫЛО**

```latex
Is a compact LLM verifier cost-effective for closed-label emotion classification when a supervised encoder is already available? We formulate inference-time escalation as cost-aware selective routing: an encoder predicts first, and only uncertain examples (via confidence, disagreement, or novelty gates) may be forwarded to a verifier. We run a Pareto search over thresholds and seven verifier slots, including zero-shot Qwen3.5-4B, LoRA-tuned Qwen, voting, self-consistency, MultiAgentESC-style routing, heterogeneous voting, and a second encoder. Across three-seed RoBERTa experiments, DeBERTa robustness checks, and an additional Russian LLM-R diagnostic, no compact-LLM verifier improves the high-quality low-cost frontier. The mechanism is a selection effect: encoder gating forwards a conditional slice on which compact LLMs perform no better than the encoder itself, or substantially worse, erasing any standalone LLM advantage. Measured latency (70–1200× overhead) confirms our cost proxy was conservative, favoring LLM verifiers. Encoder-only gating, split-conformal acceptance, and a small RoBERTa ensemble are strictly preferable alternatives. Practitioners should prefer these over LLM escalation. Our conclusion is scoped to inference-time 3–4B LLM verifiers, base encoders, and closed-label classification; larger LLMs and training-time uses remain outside this study.
```

**СТАЛО**

```latex
Is a compact LLM verifier cost-effective for closed-label emotion classification when a supervised encoder is already available? We formulate inference-time escalation as cost-aware selective routing: an encoder predicts first, and only uncertain examples (via confidence, disagreement, or novelty gates) may be forwarded to a verifier. We run a Pareto search over thresholds and seven verifier slots, including zero-shot Qwen3.5-4B, LoRA-tuned Qwen, voting, self-consistency, MultiAgentESC-style routing, heterogeneous voting, and a second encoder. Across three-seed RoBERTa experiments, DeBERTa robustness checks, and an additional Russian LLM-R diagnostic, no compact-LLM verifier improves the high-quality low-cost frontier. The mechanism is a selection effect: encoder gating forwards a conditional slice on which compact LLMs perform no better than the encoder itself, or substantially worse, erasing any standalone LLM advantage. Measured latency (70–1200× overhead) confirms our cost proxy was conservative, favoring LLM verifiers. Encoder-only gating, split-conformal acceptance, and a small RoBERTa ensemble are strictly preferable alternatives. Practitioners should prefer these over LLM escalation. Scale does not rescue the verifier: holding the protocol fixed from 4B to 397B open weights and up to a closed frontier model leaves the slice deficit flat and makes end-to-end quality worse, while the same ladder rises on three other tasks — so what escalation needs behind the gate is a learned labelling convention, not a larger model. Supervised verifiers above 4B and training-time uses remain outside this study.
```

---

### 3. §1, вклады

**Где:** после абзаца «This paper makes four contributions»  
**Зачем:** лестницу можно поднять в пятый вклад. Это выбор рамки, а не исправление факта, поэтому вариант лежит закомментированным.

**ВСТАВИТЬ**

```latex
% OPTIONAL (decide with supervisor): promote the size ladder and its
% cross-task control to a fifth contribution. The paragraph above is still
% factually correct as written, so this is a framing choice, not a fix.
% To use it, comment the paragraph above and uncomment this one.
% This paper makes five contributions. First, we formalize compact-LLM verification as a cost-aware selective-routing problem. Second, across three encoder seeds, two encoder families, two LLM families, seven verifier designs, and six escalation gates plus an oracle, no compact LLM verifier improves the high-quality low-cost Pareto frontier. Third, we demonstrate rather than postulate the mechanism: the forwarded slice is defined by annotation ambiguity, minority classes, and representation-space novelty, and encoder and verifier accuracy rise and fall together with human annotator agreement, so a same-taxonomy verifier has little to recover. Fourth, a size ladder that holds the protocol fixed and varies only verifier scale -- $4$B to $397$B open weights and a closed frontier model -- leaves the deficit flat while the same ladder rises on three other tasks, locating the boundary at the labelling convention rather than at model size. Fifth, the pattern replicates on a non-affective closed-label task, which makes it methodological rather than affect-specific, and we distill it into a three-step evaluation protocol. The result is conditional: it applies when an in-domain encoder is available and escalation is triggered by encoder uncertainty.
```

---

### 4. §4.1, предложение про CEDR и DeBERTa

**Где:** конец абзаца про ED  
**Зачем:** сокращение #1 в списке сокращений change-log: дублирует Table 1. Освобождает место под лестницу.

**БЫЛО**

```latex
ED separates full-coverage utility from verifier utility: 7-shot Qwen ($0.558$) beats the transferred encoder ($0.493{\pm}0.004$), yet the heuristic router has $\text{coverage}=0$ under the $5\%$ accepted-error budget on all three seeds, and conformal at $\alpha=0.20$ recovers $25.1{\pm}0.1\%$ acceptance at $F_{1,\text{acc}}=0.525{\pm}0.010$. This is the counterexample to a simplistic ``encoders always beat LLMs'' reading: being the better standalone classifier does not make a model useful as a selective verifier. Russian CEDR (XLM-R router, $F_{1,\text{sel}}=0.906$ at $68.2\%$ coverage) and the DeBERTa-v3-base row of Table~\ref{tab:main} reproduce the pattern across languages and encoder families, with a near-identical risk-coverage curve (Appendix Fig.~\ref{fig:risk_coverage}).
```

**СТАЛО**

```latex
ED separates full-coverage utility from verifier utility: 7-shot Qwen ($0.558$) beats the transferred encoder ($0.493{\pm}0.004$), yet the heuristic router has $\text{coverage}=0$ under the $5\%$ accepted-error budget on all three seeds, and conformal at $\alpha=0.20$ recovers $25.1{\pm}0.1\%$ acceptance at $F_{1,\text{acc}}=0.525{\pm}0.010$. This is the counterexample to a simplistic ``encoders always beat LLMs'' reading: being the better standalone classifier does not make a model useful as a selective verifier. % SHORTENED (cut-order item 2 in the change-log: this sentence duplicates Table~\ref{tab:main}) to make room for the size ladder. Original:
```

---

### 5. §4.2, абзац про два бюджетных режима

**Где:** после абзаца про гейты  
**Зачем:** сокращение #1 из change-log — оставлено только предложение про oracle. Оплачивает новый абзац ниже.

**БЫЛО**

```latex
Smaller budgets expose a second, distinct constraint. At a $20\%$ budget the disagreement and learned gates do give LoRA-Qwen a significant slice gain ($+0.030$ to $+0.044$), but end-to-end macro-F1 stays at $0.616$-$0.624$ against $0.618{\pm}0.004$ for encoder-only -- within seed noise, at $\approx15\times$ the latency -- while a second encoder reaches $0.623$ at $\approx1.3\times$ and the $k{=}3$ ensemble $0.622$ at $3\times$; the oracle gate would reach $0.694$. Escalation headroom therefore exists, but at small budgets it is bounded by \emph{routing} quality, which no implementable gate recovers, and at large budgets by \emph{verifier} quality, which compact LLMs do not supply.
```

**СТАЛО**

```latex
Smaller budgets expose a second constraint: the disagreement and learned gates do give LoRA-Qwen a significant slice gain at a $20\%$ budget ($+0.030$ to $+0.044$), yet end-to-end macro-F1 stays within seed noise of encoder-only ($0.616$-$0.624$ vs.\ $0.618{\pm}0.004$) at $\approx15\times$ the latency, while the oracle gate would reach $0.694$. Escalation headroom is therefore bounded by \emph{routing} quality at small budgets and by \emph{verifier} quality at large ones.
```

---

### 6. §4.2, новый абзац про лестницу

**Где:** сразу после сокращённого абзаца выше  
**Зачем:** **главная новая правка в теле.** Позитивный контроль к слову «compact»: один протокол, меняется только размер.

**ВСТАВИТЬ**

```latex
\textbf{Does verifier scale matter?} Every verifier so far is 3--4B, so the failure could be a capacity limit rather than a property of gating. We therefore ran a size ladder inside one model generation under the identical protocol, varying only scale: Qwen3.5 at $9$B and $27$B (dense) and $122$B-A10B and $397$B-A17B (mixture-of-experts)~\cite{qwen35}, plus the closed frontier model Qwen3.7-Max~\cite{qwen37max}. The deficit does not shrink. Over a ${\approx}100\times$ range in parameters the slice gap stays flat at $\Delta\in[-0.221,-0.181]$ ($p<10^{-180}$ at every rung, Table~\ref{tab:rejected_slice}), and end-to-end hybrid macro-F1 \emph{decreases} monotonically with size ($0.600\to0.566$ at a $20\%$ budget, against $0.618{\pm}0.004$ encoder-only). Parity still belongs to the $4$B model with task supervision. This is not a ceiling on what these models can do -- Section~\ref{sec:scope} shows the same ladder rising on three other tasks -- so what scale fails to supply is something other than capacity.
```

---

### 7. Table 2

**Где:** `tab:rejected_slice`  
**Зачем:** пять ступеней лестницы отдельным под-блоком с отступом `\quad`; caption объясняет блок. Колонка accuracy — std **по сидам**, как в остальных строках.

**БЫЛО**

```latex
\caption{Verifier and gate analysis on GE (3 seeds). $\Delta$ is verifier minus encoder accuracy on the forwarded slice, $p$ is Stouffer-combined exact McNemar. \emph{Top}: verifiers behind the confidence gate (encoder accuracy $0.586{\pm}0.014$); LoRA-Qwen ties, all others are worse. \emph{Bottom}: LoRA-Qwen under alternative gates at a matched budget, $J$ = Jaccard overlap of the forwarded set with the confidence gate; the tie survives every gate, including the oracle, and zero-shot Qwen stays worse under all ($\Delta \le -0.155$, Appendix Table~\ref{tab:gates_full}).}
\label{tab:rejected_slice}
\resizebox{\columnwidth}{!}{%
\begin{tabular}{lccc}
\toprule
\multicolumn{4}{l}{\emph{Verifiers behind the confidence gate}} \\
Verifier & Acc.\ on slice & $\Delta$ vs.\ enc. & $p$ \\
\midrule
\textbf{Qwen3.5-4B LoRA} & $0.584{\pm}0.012$ & $-0.002{\pm}0.002$ & $0.68$ \\
Qwen3.5-4B zero-shot     & $0.406{\pm}0.004$ & $-0.181{\pm}0.010$ & ${<}10^{-3}$ \\
Voting $k=3$             & $0.418{\pm}0.003$ & $-0.168{\pm}0.011$ & ${<}10^{-3}$ \\
Self-cons.\ $k=5$        & $0.413{\pm}0.004$ & $-0.174{\pm}0.011$ & ${<}10^{-3}$ \\
Heterog.\ voting $k=3$   & $0.422{\pm}0.005$ & $-0.164{\pm}0.009$ & ${<}10^{-3}$ \\
MultiAgentESC            & $0.314{\pm}0.005$ & $-0.272{\pm}0.009$ & ${<}10^{-3}$ \\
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
\bottomrule
\end{tabular}}
\end{table}
```

**СТАЛО**

```latex
\caption{Verifier and gate analysis on GE (3 seeds). $\Delta$ is verifier minus encoder accuracy on the forwarded slice, $p$ is Stouffer-combined exact McNemar. \emph{Top}: verifiers behind the confidence gate (encoder accuracy $0.586{\pm}0.014$); LoRA-Qwen ties, all others are worse. Indented rows are the size ladder -- the same zero-shot protocol with only the verifier's scale changed, from $4$B to a closed frontier model; the deficit is flat, and Appendix~\ref{sec:gemma} shows the same ladder rising on three other tasks. \emph{Bottom}: LoRA-Qwen under alternative gates at a matched budget, $J$ = Jaccard overlap of the forwarded set with the confidence gate; the tie survives every gate, including the oracle, and zero-shot Qwen stays worse under all ($\Delta \le -0.155$, Appendix Table~\ref{tab:gates_full}).}
\label{tab:rejected_slice}
\resizebox{\columnwidth}{!}{%
\begin{tabular}{lccc}
\toprule
\multicolumn{4}{l}{\emph{Verifiers behind the confidence gate}} \\
Verifier & Acc.\ on slice & $\Delta$ vs.\ enc. & $p$ \\
\midrule
\textbf{Qwen3.5-4B LoRA} & $0.584{\pm}0.012$ & $-0.002{\pm}0.002$ & $0.68$ \\
Qwen3.5-4B zero-shot     & $0.406{\pm}0.004$ & $-0.181{\pm}0.010$ & ${<}10^{-3}$ \\
% NEW: size-ladder rows. Numbers from data/results/rebuttal_size_ladder.json
% (per_rung); the accuracy column carries the across-seed std of the verifier's
% slice accuracy, matching the other rows.
\quad Qwen3.5-9B         & $0.374{\pm}0.008$ & $-0.212{\pm}0.006$ & ${<}10^{-3}$ \\
\quad Qwen3.5-27B        & $0.394{\pm}0.006$ & $-0.192{\pm}0.009$ & ${<}10^{-3}$ \\
\quad Qwen3.5-122B-A10B  & $0.382{\pm}0.008$ & $-0.204{\pm}0.006$ & ${<}10^{-3}$ \\
\quad Qwen3.5-397B-A17B  & $0.374{\pm}0.008$ & $-0.212{\pm}0.006$ & ${<}10^{-3}$ \\
\quad Qwen3.7-Max        & $0.365{\pm}0.006$ & $-0.221{\pm}0.008$ & ${<}10^{-3}$ \\
Voting $k=3$             & $0.418{\pm}0.003$ & $-0.168{\pm}0.011$ & ${<}10^{-3}$ \\
Self-cons.\ $k=5$        & $0.413{\pm}0.004$ & $-0.174{\pm}0.011$ & ${<}10^{-3}$ \\
Heterog.\ voting $k=3$   & $0.422{\pm}0.005$ & $-0.164{\pm}0.009$ & ${<}10^{-3}$ \\
MultiAgentESC            & $0.314{\pm}0.005$ & $-0.272{\pm}0.009$ & ${<}10^{-3}$ \\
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
\bottomrule
\end{tabular}}
\end{table}
```

---

### 8. §5, вводная клауза

**Где:** начало «Beyond affective labels»  
**Зачем:** сокращение #3 из change-log: мотивация уже есть в §1.

**БЫЛО**

```latex
\textbf{Beyond affective labels.} Emotion is a favorable setting for the escalation hypothesis -- encoders are good but far from ceiling, boundaries are genuinely ambiguous, and pipelines run at volumes where a $70$-$1232\times$ multiplier is decisive -- which makes a negative result there informative. To separate mechanism from domain, we replicated the pipeline on AG News~\cite{zhang2015agnews}, a 4-class news-topic task with no affective content (paper recipe, three encoder seeds, frozen 2k test subsample; Appendix~\ref{sec:agnews}). Both systems are competent standalone -- encoder $0.936{\pm}0.003$, zero-shot Qwen $0.812$ macro-F1 -- yet behind the gate the LLM is worse on the forwarded slice at every budget ($\Delta=-0.063$ to $-0.277$, significant for budgets ${\ge}10\%$) and escalation degrades end-to-end quality monotonically ($0.936 \to 0.829$ at a $50\%$ budget). The pattern is \emph{sharper} than on emotion -- an LLM scoring $0.81$ standalone falls to $0.44$-$0.68$ accuracy on uncertainty-conditioned slices -- so the selection effect is a property of encoder-first routing, not of affect.
```

**СТАЛО**

```latex
\textbf{Beyond affective labels.} Emotion is a favorable setting for the escalation hypothesis, which makes a negative result there informative. To separate mechanism from domain, we replicated the pipeline on AG News~\cite{zhang2015agnews}, a 4-class news-topic task with no affective content (paper recipe, three encoder seeds, frozen 2k test subsample; Appendix~\ref{sec:agnews}). Both systems are competent standalone -- encoder $0.936{\pm}0.003$, zero-shot Qwen $0.812$ macro-F1 -- yet behind the gate the LLM is worse on the forwarded slice at every budget ($\Delta=-0.063$ to $-0.277$, significant for budgets ${\ge}10\%$) and escalation degrades end-to-end quality monotonically ($0.936 \to 0.829$ at a $50\%$ budget). The pattern is \emph{sharper} than on emotion -- an LLM scoring $0.81$ standalone falls to $0.44$-$0.68$ accuracy on uncertainty-conditioned slices -- so the selection effect is a property of encoder-first routing, not of affect.
```

---

### 9. §5, новый абзац про межзадачный контроль

**Где:** перед «What we do and do not claim»  
**Зачем:** **вторая главная правка.** Отвечает на вопрос «а не потолок ли это способностей»: та же лестница на трёх других задачах растёт.

**ВСТАВИТЬ**

```latex
\textbf{Is this a capability ceiling?} The flat ladder invites a simpler reading -- that large LLMs are just bad at this. They are not. The identical ladder lifts every other task we hold: AG News $0.812\to0.885$, ED $0.564\to0.650$, Russian CEDR $0.746\to0.827$ macro-F1 from $4$B to Qwen3.7-Max, against GE's $0.429\to0.392$ (Appendix~\ref{sec:gemma}). On CEDR the verifiers reach $0.75$-$0.83$ where the transferred XLM-R encoder scores $0.577$ on the same five classes: these models read emotion well when the label convention is one they can infer. GE's is not, its $28$ emotions being folded into $7$ Ekman classes by a grouping the annotators fixed, and the errors fall along its seams -- so there the verifiers agree with \emph{each other} far more than with the labels ($0.778$ vs.\ $0.481$, a gap of $0.297$ against $0.047$ on CEDR), consistent but calibrated to a different convention. What escalation needs behind the gate is therefore a \emph{learned} labelling convention, which supervision supplies and zero-shot scale does not.
```

---

### 10. §5, «What we do and do not claim»

**Где:** конец §5  
**Зачем:** сокращение #4 из change-log — содержание полностью дублируется в Limitations, а место нужно под лестницу.

**ЗАКОММЕНТИРОВАТЬ** (оставить в файле под `%`)

```latex
\textbf{What we do and do not claim.} We claim that for closed-label classification with an in-domain supervised base encoder and uncertainty-triggered escalation, an inference-time compact (3--4B) LLM verifier does not improve the high-quality low-cost frontier. We do not claim that LLMs are useless for emotion: on ED a 7-shot LLM beats the transferred encoder at full coverage. Larger verifiers, training-time LLM use, dimensional taxonomies, and multimodal benchmarks lie outside our evidence, and the Limitations state those boundaries in full.
```

---

### 11. §6 Conclusion

**Где:** первый абзац  
**Зачем:** «LLMs up to 4B parameters» стало неверным; добавлена причина, по которой масштаб не закрывает разрыв.

**БЫЛО**

```latex
For base-size encoders and LLMs up to 4B parameters, encoder-first routers and non-LLM alternatives populate the high-quality low-cost Pareto frontier -- under six escalation gates and an error oracle, two LLM families, two encoder families, and a non-affective closed-label task. The mechanism is a selection effect grounded in annotation ambiguity: uncertainty gates forward examples on which humans themselves disagree, and encoder and verifier accuracy fall together there. A compact LLM verifier stays plausible without in-domain labeled data, or under substantial domain shift, but even then it should be evaluated as a full-coverage classifier rather than assumed to help behind a gate. For any closed-label task with an in-domain encoder the finding becomes a three-step protocol: compare the verifier \emph{on the forwarded slice}, not the full test set; sweep the forwarding budget before buying LLM inference; and on a tie prefer conformal abstention or a small encoder ensemble.
```

**СТАЛО**

```latex
For base-size encoders and zero-shot LLM verifiers from $4$B to a closed frontier model, encoder-first routers and non-LLM alternatives populate the high-quality low-cost Pareto frontier -- under six escalation gates and an error oracle, two LLM families, a ${\approx}100\times$ span of verifier scale, two encoder families, and a non-affective closed-label task. The mechanism is a selection effect grounded in annotation ambiguity: uncertainty gates forward examples on which humans themselves disagree, and encoder and verifier accuracy fall together there. Because the gap is about which examples are forwarded and under which labelling convention they are judged, scaling the verifier does not close it -- the same ladder lifts three other tasks -- while task supervision brings a verifier to parity, and even then only to a tie. An LLM verifier stays plausible without in-domain labeled data, or under substantial domain shift, but even then it should be evaluated as a full-coverage classifier rather than assumed to help behind a gate. For any closed-label task with an in-domain encoder the finding becomes a three-step protocol: compare the verifier \emph{on the forwarded slice}, not the full test set; sweep the forwarding budget before buying LLM inference; and on a tie prefer conformal abstention or a small encoder ensemble.
```

---

### 12. Limitations

**Где:** первые два предложения  
**Зачем:** было «We make no claim about 7B+ or API-scale verifiers» — теперь они внутри доказательств. Новые честные границы: супервизия >4B не тестирована, лестница гейтуется только на GE, точность обслуживания разная, Qwen3.8-Max прогнать нельзя.

**БЫЛО**

```latex
We make no claim about 7B+ or API-scale verifiers, training-time LLM use such as distillation, generative settings, or multimodal benchmarks such as MELD and IEMOCAP~\cite{poria2019meld,busso2008iemocap}. We study inference-time escalation with base encoders and local 3-4B LLMs; larger encoders, 7B+ or API LLMs, and training-time LLM use may shift the trade-off. Our labels are categorical, whereas affective computing is partly shifting towards dimensional models such as valence-arousal-dominance~\cite{russell1980circumplex,mohammad2018vad}; categorical prediction remains the deployed interface and the format of the major text benchmarks, and the protocol transfers to a VAD regressor through conformal regression~\cite{romano2019cqr} -- escalate on wide predicted intervals, then compare the verifier on the forwarded slice only -- but we have not run that experiment. Our learned router is a logistic model over calibrated confidence features (test AUC $0.76$); a stronger router could forward a different slice, although the error oracle bounds how much that could help. SelectiveNet-style trained abstention is likewise omitted. The oracle analysis shows real escalation headroom at small budgets ($0.694$ vs.\ $0.618$ end-to-end at a $20\%$ budget), which no implementable gate in our study recovers; closing that gap is an open routing problem rather than evidence for compact-LLM verification. Accepted-set macro-F1 at low coverage should be read together with coverage and class support; our conclusions rely on rejected-slice paired tests, conformal singleton acceptance, and seed robustness. Latency ratios are measured on one Apple-Silicon/Ollama setup, and we report wall-clock and call counts rather than energy; batched GPU serving may compress wall-clock gaps but not model-call counts. The non-affective replication uses one dataset and one verifier family, and CEDR results use only two XLM-R seeds. AutoAgents/EvoAgent and conformal prediction over LLM posteriors are appendix/future work because their call budget or required logprobs fall outside our low-overhead setting.
```

**СТАЛО**

```latex
Our verifier evidence now spans $4$B to $397$B open weights and a closed frontier model behind an API, all zero-shot under one protocol, so scale and API serving are inside our evidence rather than outside it. Four boundaries remain. First, we fine-tuned a verifier only at $4$B: a \emph{supervised} verifier larger than that is untested, and since LoRA at $4$B is the single configuration reaching encoder parity, this is the most promising direction the ladder leaves open. Second, the gated ladder is run on GoEmotions; the cross-task control on AG News, ED and CEDR compares standalone quality only, because we do not hold gate-level per-example dumps for the latter two. Third, serving precision varies along the ladder -- the $4$B rungs are locally quantized while the API rungs are served at bf16/fp8 -- and we could not evaluate Qwen3.8-Max at all, since its endpoint refuses to disable reasoning (Appendix~\ref{sec:gemma}). Fourth, we make no claim about training-time LLM use such as distillation, generative settings, larger encoders, or multimodal benchmarks such as MELD and IEMOCAP~\cite{poria2019meld,busso2008iemocap}. Our labels are categorical, whereas affective computing is partly shifting towards dimensional models such as valence-arousal-dominance~\cite{russell1980circumplex,mohammad2018vad}; categorical prediction remains the deployed interface and the format of the major text benchmarks, and the protocol transfers to a VAD regressor through conformal regression~\cite{romano2019cqr} -- escalate on wide predicted intervals, then compare the verifier on the forwarded slice only -- but we have not run that experiment. Our learned router is a logistic model over calibrated confidence features (test AUC $0.76$); a stronger router could forward a different slice, although the error oracle bounds how much that could help. SelectiveNet-style trained abstention is likewise omitted. The oracle analysis shows real escalation headroom at small budgets ($0.694$ vs.\ $0.618$ end-to-end at a $20\%$ budget), which no implementable gate in our study recovers; closing that gap is an open routing problem rather than evidence for compact-LLM verification. Accepted-set macro-F1 at low coverage should be read together with coverage and class support; our conclusions rely on rejected-slice paired tests, conformal singleton acceptance, and seed robustness. Latency ratios are measured on one Apple-Silicon/Ollama setup, and we report wall-clock and call counts rather than energy; batched GPU serving may compress wall-clock gaps but not model-call counts. The non-affective replication uses one dataset and one verifier family, and CEDR results use only two XLM-R seeds. AutoAgents/EvoAgent and conformal prediction over LLM posteriors are appendix/future work because their call budget or required logprobs fall outside our low-overhead setting.
```

---

### 13. Ethics Statement

**Где:** предложение про released artifact  
**Зачем:** часть предсказаний получена через сторонний API — это надо назвать.

**БЫЛО**

```latex
All datasets are public and were collected by their original authors. Emotion classification has dual-use risks (surveillance, user profiling, psychological inference); we do not recommend this pipeline for clinical, hiring, or other high-stakes decisions without task-specific validation, consent, and human oversight. Because the datasets contain user-generated text, they may include sensitive, offensive, or personally revealing content. We rely on the original dataset collection and anonymization procedures, do not attempt to identify individuals, and do not redistribute raw dataset examples. We use all datasets and checkpoints under their publicly stated licenses or access terms; the released artifact contains code, scripts, configuration files, and derived/cached verifier outputs for reproducing experiments from the original sources. AI assistants were used for language polishing, code assistance, and drafting support; the authors reviewed all claims, experiments, analyses, and final text and take full responsibility for the submission.
```

**СТАЛО**

```latex
All datasets are public and were collected by their original authors. Emotion classification has dual-use risks (surveillance, user profiling, psychological inference); we do not recommend this pipeline for clinical, hiring, or other high-stakes decisions without task-specific validation, consent, and human oversight. Because the datasets contain user-generated text, they may include sensitive, offensive, or personally revealing content. We rely on the original dataset collection and anonymization procedures, do not attempt to identify individuals, and do not redistribute raw dataset examples. We use all datasets and checkpoints under their publicly stated licenses or access terms; the released artifact contains code, scripts, configuration files, and derived/cached verifier outputs for reproducing experiments from the original sources. The size-ladder predictions (Appendix~\ref{sec:gemma}) were obtained through a third-party inference API (OpenRouter, routing to the Alibaba and DeepInfra endpoints), so those test examples were transmitted to an external provider; the datasets involved are public, we sent no additional data, and the resulting predictions are cached and released like every other verifier output. AI assistants were used for language polishing, code assistance, and drafting support; the authors reviewed all claims, experiments, analyses, and final text and take full responsibility for the submission.
```

---

### 14. Приложение G, таблица латентности

**Где:** `tab:latency`  
**Зачем:** строки лестницы с числом вызовов и `n/a` вместо секунд: латентность API несравнима с локальными замерами, а сами модели локально не разворачиваются вовсе — это усиливает аргумент про стоимость.

**БЫЛО**

```latex
\caption{Measured per-example latency on GoEmotions. Ratio is relative to one RoBERTa-base forward at batch size 1 ($0.0072$\,s; $0.0051$\,s at batch size 32).}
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
\bottomrule
\end{tabular}}
\end{table}
```

**СТАЛО**

```latex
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

### 15. Приложение L

**Где:** `\section{A Second LLM Family}` → `\section{Verifier Family and Scale}`  
**Зачем:** **основной объём правки.** `\label{sec:gemma}` НЕ меняется, иначе ломаются ссылки из §4.2, §5 и Appendix R. Абзац про Gemma3-4B сохранён как есть, к нему добавлены лестница, межзадачный контроль, разбор причины и таксономическая проба.

**БЫЛО**

```latex
\section{A Second LLM Family}\label{sec:gemma}

To check that the conclusion is not an artifact of the Qwen family, we ran zero-shot Gemma3-4B~\cite{gemma3} through the identical protocol (Ollama, greedy decoding, same prompt template, full GoEmotions test split, no parse failures). Standalone macro-F1 is $0.353$, below zero-shot Qwen ($0.429$), and on the rejected slice it is far worse than the encoder ($\Delta=-0.261{\pm}0.010$ over 3 encoder seeds, Stouffer-combined $p\approx0$). Its measured latency is $212\times$ an encoder forward (Table~\ref{tab:latency}). The selection effect therefore reproduces on a second, independently trained compact-LLM family.
```

**СТАЛО**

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

### 16. Приложение R, Reproducibility

**Где:** перечень «одна анализа — один скрипт»  
**Зачем:** P3G3-W6: два новых скрипта и уточнение, что кэши API несут model id, провайдера и дату прогона.

**БЫЛО**

```latex
Each analysis in the appendices has one script and one output artifact, all released: escalation gates (Appendix~\ref{sec:gates}) from \texttt{rebuttal\_alt\_gates.py}; slice characterization (Appendix~\ref{sec:slice}) from \texttt{rebuttal\_slice\_characterization.py}; per-class analysis (Appendix~\ref{sec:perclass}) from \texttt{rebuttal\_per\_class\_analysis.py}; measured latency (Appendix~\ref{sec:latency}) from \texttt{rebuttal\_measured\_latency.py}; AG News (Appendix~\ref{sec:agnews}) from \texttt{rebuttal\_new\_task.py}; and the second LLM family (Appendix~\ref{sec:gemma}) from \texttt{rebuttal\_gemma\_verifier.py}. Encoder logits, embeddings, frozen split indices, and per-example verifier predictions are cached in the repository, so every appendix table can be recomputed offline without re-running any model.
```

**СТАЛО**

```latex
Each analysis in the appendices has one script and one output artifact, all released: escalation gates (Appendix~\ref{sec:gates}) from \texttt{rebuttal\_alt\_gates.py}; slice characterization (Appendix~\ref{sec:slice}) from \texttt{rebuttal\_slice\_characterization.py}; per-class analysis (Appendix~\ref{sec:perclass}) from \texttt{rebuttal\_per\_class\_analysis.py}; measured latency (Appendix~\ref{sec:latency}) from \texttt{rebuttal\_measured\_latency.py}; AG News (Appendix~\ref{sec:agnews}) from \texttt{rebuttal\_new\_task.py}; the second LLM family (Appendix~\ref{sec:gemma}) from \texttt{rebuttal\_gemma\_verifier.py}; and the verifier size ladder with its cross-task control (Appendix~\ref{sec:gemma}) from \texttt{rebuttal\_size\_ladder.py} and \texttt{rebuttal\_ladder\_diagnostics.py}, the former importing its prompt, decoding settings and label parser directly from the $4$B scripts so the protocol cannot drift between rungs or tasks. Encoder logits, embeddings, frozen split indices, and per-example verifier predictions are cached in the repository, so every appendix table can be recomputed offline without re-running any model -- including the ladder, whose API predictions are cached together with their model identifiers, serving provider and run date.
```

---

## Проверка сборки

| Проверка | Результат |
| --- | --- |
| `pdflatex` ×2 + `bibtex` | без ошибок |
| `??` и `Citation undefined` | нет |
| Новые ссылки `fig:ladder`, `fig:crosstask`, `tab:ladder`, `tab:crosstask` | резолвятся |
| Страниц | 17 |
| Тело §1–§6 | +32 review-строки к исходному, **после всех четырёх** сокращений из change-log |
| Оригиналы | каждый заменённый фрагмент сохранён в файле |

Числа в таблицах сверены с `data/results/rebuttal_size_ladder.json`,
`rebuttal_ladder_{goemotions,agnews,ed,cedr}_v6.json`, `rebuttal_ladder_diagnostics.json`.

**Осторожно с CEDR.** Число энкодера `f1_all=0.412` из `transfer_cedr_xlmr_ge.json` усреднено
по 7 классам, включая disgust и neutral с F1=0, которых в CEDR нет структурно. Сопоставимое с
LLM-числами (они по 5 классам) — **0.577**. В статью пошло 0.577 с явной оговоркой про 0.412.
