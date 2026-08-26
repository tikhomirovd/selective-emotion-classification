# Проверка обновлённого `overleaf.tex`

Сверка от 2026-08-26 против локального `paper/main.tex`.

## Итог

Лестница перенесена **полностью и корректно** — все маркеры на месте
(`Does verifier scale matter`, `Is this a capability ceiling`, `tab:ladder`,
`tab:crosstask`, приложение `Verifier Family and Scale`, «Why GoEmotions differs»,
«Can the convention be prompted», ступени в Table 2, обе фигуры). Все 26 разделов есть.

**Но в текущем виде файл не собирается.** Три поломки, все — следы ручного переноса.
После их исправления собирается: 17 страниц, ноль ошибок, ноль `undefined`. Проверено.

---

## 1. Блокирующее — без этого не компилируется

### 1.1 Строки 1–2: мусор от копипаста, `\documentclass` похоронен в комментарии

Сейчас:

```latex
% 23\textsuperscript{1}Central University,
%   23%\documentclass[11pt]{article}
```

В текст вклеились номера строк Overleaf (`23`), и `\documentclass` оказался внутри
комментария. LaTeX падает на `\usepackage before \documentclass` двенадцать раз.

**Заменить обе строки на:**

```latex
\documentclass[11pt]{article}
```

### 1.2 Строка ~130: не закрыт `\begin{figure}`

`\begin{figure}[t]` открыт на строке 105, а после `\caption{Selective routing…}`
на строке 130 идёт сразу пустая строка и новый абзац. Отсюда `Not in outer par mode`
и несобранный PDF.

**Добавить сразу после строки 130** (после закрывающей `}` у `\caption`):

```latex
\label{fig:pipeline}
\end{figure}
```

### 1.3 Строка 205: остался старый заголовок подраздела

Сейчас:

```latex
\subsection{Verifier-Slot Expansion: Why LLMs Fail}\label{subsec:ablation}
```

Из-за этого `\ref{subsec:mechanism}` (на него ссылается §4.2) ведёт в никуда.

**Заменить на:**

```latex
\subsection{Why Compact LLM Verifiers Fail}\label{subsec:mechanism}
```

---

## 2. Опечатки при переносе

| Строка | Сейчас | Должно быть |
| --- | --- | --- |
| 40 | `Practitioners should prefer these LLM escalation` | `…prefer these **over** LLM escalation` |
| 46 | `a 3–4B model run locally, **he** range typically proposed` | `a 3--4B model run locally, **the** range…` |
| 46 | `3–4B` (юникодное тире) | `3--4B` (LaTeX-дефисы) |
| 50 | `This paper makes **three** contributions` — а перечислены четыре (First…Fourth) | `makes **four** contributions` |
| 40 | двойные пробелы: `encoder  gating`, `split-conformal  acceptance` | одинарные |

Строка 59 — внутри `\begin{comment}`, там «three contributions» трогать не надо.

---

## 3. Не перенесённое содержимое

Это уже не опечатки, а куски августовской ревизии и лестницы, которые не доехали.

### 3.1 Ethics: предложение про сторонний API (лестница)

**Добавить в конец абзаца на строке 310**, после
`…for reproducing experiments from the original sources.`:

```latex
The size-ladder predictions (Appendix~\ref{sec:gemma}) were obtained through a third-party inference API (OpenRouter, routing to the Alibaba and DeepInfra endpoints), so those test examples were transmitted to an external provider; the datasets involved are public, we sent no additional data, and the resulting predictions are cached and released like every other verifier output.
```

Без него в статье не сказано, что часть предсказаний ушла во внешний сервис.

### 3.2 Setup: Gemma3-4B как второе семейство (ревизия)

Строка 378, сейчас обрывается на `(Ollama, greedy decoding, temperature 0).`

**Должно быть:**

```latex
(Ollama, greedy decoding, temperature 0), with zero-shot Gemma3-4B~\cite{gemma3} as a second family (Appendix~\ref{sec:gemma}).
```

### 3.3 Setup: ссылка на приложение с маппингами (ревизия)

Строка 375, сейчас `…neutral using a manually specified mapping. The encoder is…`

**Должно быть:** `…neutral; the encoder is…`, и в конец абзаца добавить
`Label mappings are documented in Appendix~\ref{sec:mappings}.`

Формулировку «manually specified mapping» ревьюер P3G3 просил убрать (W3).

### 3.4 Мелкая шлифовка формулировок

Ещё в семи местах остались доревизионные формулировки: §3 (conformal), §4.1
(два абзаца), §2 (`\emph{add}`, `\emph{from}`, объединённая ссылка на энкодеры),
Metrics. Смысл не меняется, но если хочется побайтового совпадения — проще взять
эти абзацы из `main.tex`. Полный список — раздел «расхождения» ниже.

---

## 4. Потеряны комментарии режима рецензирования

| | комментариев |
| --- | --- |
| `overleaf.tex` | 76 |
| `main.tex` | 180 |

Около сотни строк с закомментированными оригиналами (`% <старый текст>` над новым)
не перенеслись. Компиляции это не мешает, но именно они и есть тот дифф, который
хочет видеть научник. Если он смотрит правки по исходнику, их стоит вернуть —
они все есть в `main.tex` и разложены по блокам в
[`diff_overleaf_to_current.md`](diff_overleaf_to_current.md).

---

## Как проверялось

`overleaf.tex` скопирован в отдельную папку с `refs.bib`, `.sty` и `figures/`,
собран `pdflatex ×2 + bibtex`. Сначала — с ошибками; после трёх правок раздела 1 —
17 страниц, ноль `! LaTeX Error`, ноль `undefined reference/citation`.
Живой текст (без комментариев) сравнён с `main.tex` пословно: 20 расхождений,
все перечислены выше.

## Что ещё не забыть

Фигуры `figures/size_ladder.pdf` и `figures/ladder_crosstask.pdf` должны лежать в
проекте Overleaf — в `overleaf.tex` на них есть `\includegraphics`, без файлов
сборка упадёт.

Аффилиации: в мусорной первой строке мелькнуло `Central University`, локально в
закомментированном camera-ready блоке — HSE University / Sber AI Lab / ISP RAS.
Свести вручную.
