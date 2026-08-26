# Prediction caches

Every table and figure in the paper recomputes from the files in this directory
— no GPU, no local model server, no API key. That is the point of it existing:
the analyses are cheap, but the predictions they analyse cost GPU-hours and paid
API calls, so the predictions are what gets carried.

All of it is per-example model *output*. None of it is training data, and no
model weights are here.

| Directory | What | Size |
| --- | --- | --- |
| `verifier/` | Per-example predictions for all seven verifier slots on GoEmotions and EmpatheticDialogues test | 1.8 MB |
| `ladder/` | Size-ladder predictions, 9B → 397B-A17B open weights plus the closed frontier model, on four tasks | 1.4 MB |
| `ladder/legacy_4b/` | The 4B rungs for GE and ED, produced by the original zero-shot scripts before the ladder existed | 0.3 MB |
| `runs/` | Per-seed router outputs: encoder predictions, confidences, accepted masks, chosen configs | 2.1 MB |
| `agnews/` | AG News encoder logits and the 4B zero-shot cache (the cross-task control) | 0.1 MB |
| `encoder/` | RoBERTa logits, CLS embeddings and labels per seed — **not committed**, see below | 94 MB |

`MANIFEST.json` records the sha256, size, and original path of every committed
file, so provenance stays checkable after the fact.

## Resolution order

Analyses look for a local `experiments/` tree first and fall back to this
directory — see [`selective_routing/paths.py`](../../selective_routing/paths.py). Re-running
a stage on a machine that has the full experiment outputs therefore reads the
fresh run, while a clean clone reads the snapshot, and both produce the same
numbers. The committed results in `data/results/` were regenerated from this
directory and verified byte-for-byte against the versions produced from
`experiments/`.

## The encoder cache is a release asset

`encoder/` holds full probability vectors and CLS embeddings for the GoEmotions
validation and test splits plus a stratified 10k train subsample, for each of
the three encoder seeds. The appendix analyses that score examples in
representation space need it — kNN novelty, Mahalanobis distance, and the
learned router over confidence features.

At 94 MB it would dominate a repository that is otherwise 10 MB, so it ships as
a release asset:

```bash
uv run python scripts/fetch_encoder_cache.py
```

The download is verified file-by-file against `encoder/MANIFEST.json`, which
*is* committed. To rebuild the arrays from the training checkpoints instead:

```bash
uv run python scripts/rebuttal_cache_encoder_outputs.py
```

## What is deliberately absent

Raw `*_raw.jsonl` streaming journals from the API runs. They are append-only
resume logs — one line per request, written so an interrupted run can pick up
where it stopped — and every prediction in them is already parsed into the
`.json` caches here. Carrying them would add 18 MB and no information.
