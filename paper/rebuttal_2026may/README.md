# Rebuttal — ACL ARR 2026 May, Submission 9833

Три файла ответов (по одному на рецензента), формат: цитата рецензента →
ответ → компактная таблица → артефакт. `all_responses_combined.md` — всё
одним файлом для переноса в Google Doc («Правка → Вставить с
форматированием Markdown»).

## План выкладки по частям (лимит комментария OpenReview ~5000 символов)

**День 1 (клэрити и позиционирование, без экспериментов):**
- P3G3: интро + P3G3-1..P3G3-4 (два комментария), P3G3-6
- PSnx: интро + PSnx-1, PSnx-3
- gF8J: интро + gF8J-5 (конкретные правки формулировок)

**День 2 (блоки с новыми экспериментами):**
- gF8J-1 (альтернативные гейты + oracle), gF8J-2 (характеризация среза)
- gF8J-3 (измеренная латентность), gF8J-4 (AG News)
- P3G3-5 (per-class статистика), PSnx-2 (генерализация + AG News)

Каждый блок самодостаточен; постить по 1–2 на комментарий в порядке номеров.

## Трассируемость: каждая цифра в ответах посчитана и лежит в репозитории

| Таблица в ответе | Скрипт | Артефакт с числами |
| --- | --- | --- |
| gF8J-1: гейты × верификаторы (Δ, p, Jaccard, hybrid F1) | `scripts/rebuttal_alt_gates.py` | `data/results/rebuttal_alt_gates.{json,csv}` (поле `summary_at_paper_budget`, `aggregated`) |
| gF8J-2: forwarded vs accepted (agreement, minority, novelty) и бакеты | `scripts/rebuttal_slice_characterization.py` | `data/results/rebuttal_slice_characterization.{json,csv}` |
| gF8J-3: s/example и ратио | `scripts/rebuttal_measured_latency.py` | `data/results/rebuttal_measured_latency.{json,csv}` |
| gF8J-4: AG News (F1, sweep, McNemar) | `scripts/rebuttal_new_task.py` | `data/results/rebuttal_new_task_agnews.{json,csv}` |
| gF8J-5: Gemma3-4B (F1 0.353, Δ −0.261) | `scripts/rebuttal_gemma_verifier.py` | `data/results/rebuttal_gemma_zs.json` |
| P3G3-5: rejection rate / коррекции по классам | `scripts/rebuttal_per_class_analysis.py` + inline-подсчёт | `data/results/rebuttal_per_class_analysis.json` |
| Таблица 2 статьи (LoRA −0.002, p=0.68 и пр.) | `scripts/rejected_slice_stats.py` | `data/results/rejected_slice_stats.{json,csv}` |

Пререквизит для повторного прогона: `scripts/rebuttal_cache_encoder_outputs.py`
(кеш логитов/эмбеддингов энкодера, `experiments/rebuttal_cache/`); кеши
LLM-предсказаний — в соседнем репо `diploma_agents` + `experiments/rebuttal_cache/`
(Gemma) + `experiments/rebuttal_agnews/` (AG News qwen). Замороженные сплиты:
`data/splits/agnews_rebuttal_seed42.json`.

## Ограничения, о которых честно сказано в ответах

- AG News — один сид (заявлено в ответе; можно добавить сиды за ~40 мин:
  `uv run python scripts/rebuttal_new_task.py --stage train/llm/analyze`).
- На бюджете 20% disagreement-гейты дают LoRA небольшой значимый выигрыш
  на срезе — в ответе не скрыто, показано, что фронт не меняется.
- Новых датасетов статья не публикует — оценку Datasets у P3G3 не оспариваем,
  фокус на Reproducibility.
