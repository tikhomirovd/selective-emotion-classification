"""
Rebuttal Step 0 — cache encoder logits and CLS embeddings for all seeds.

Downstream rebuttal experiments (alternative escalation gates, forwarded-slice
characterization) need full probability vectors and representation-space
embeddings, which the paper pipeline never persisted (only argmax + a scalar
confidence in test_per_sample.json). This script re-runs the frozen RoBERTa
checkpoints over the GoEmotions validation / test splits plus a stratified
10k train subsample and caches:

  experiments/rebuttal_cache/seed{S}/
    val_logits.npy / val_embeds.npy / val_labels.npy
    test_logits.npy / test_embeds.npy / test_labels.npy
    train10k_logits.npy / train10k_embeds.npy / train10k_labels.npy
    train10k_indices.json
    meta.json  (checkpoint path, temperature T fit on val, split sizes)

Sanity check: the recomputed test argmax must equal `preds` and the
temperature-scaled margin must match `confidences` from
experiments/multiseed/seed{S}_llm_all/test_per_sample.json — this guarantees
index alignment with the cached LLM verifier predictions.

Usage:
    uv run python scripts/rebuttal_cache_encoder_outputs.py
    uv run python scripts/rebuttal_cache_encoder_outputs.py --seeds 42
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from transformers import AutoModelForSequenceClassification, AutoTokenizer

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from automaslite.calibration.temperature_scale import TemperatureScaler
from automaslite.data_utils import DatasetWrapper, TokenizedDataset
from exp13_conformal_eval import stratified_subsample

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("rebuttal_cache")

DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"
MAX_LEN = 128
CACHE_ROOT = REPO / "experiments" / "rebuttal_cache"
TRAIN_SUBSAMPLE_N = 10_000
TRAIN_SUBSAMPLE_SEED = 20260709


def softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - logits.max(axis=1, keepdims=True)
    e = np.exp(shifted)
    return e / e.sum(axis=1, keepdims=True)


def forward_with_embeddings(
    wrapper, indices, model, tokenizer, batch_size: int = 64
):
    """Forward pass returning (logits f32, cls_embeds f16, labels).

    `indices=None` means the whole wrapper; otherwise a subset in the given
    (sorted) order.
    """
    ds = TokenizedDataset(wrapper, tokenizer, MAX_LEN)
    if indices is not None:
        ds = torch.utils.data.Subset(ds, list(indices))
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False)
    all_logits, all_embeds, all_labels = [], [], []
    with torch.no_grad():
        for batch in loader:
            out = model(
                input_ids=batch["input_ids"].to(DEVICE),
                attention_mask=batch["attention_mask"].to(DEVICE),
                output_hidden_states=True,
            )
            cls = out.hidden_states[-1][:, 0, :]
            all_logits.append(out.logits.cpu().float().numpy())
            all_embeds.append(cls.cpu().to(torch.float16).numpy())
            all_labels.append(batch["labels"].numpy())
    return (
        np.concatenate(all_logits),
        np.concatenate(all_embeds),
        np.concatenate(all_labels),
    )


def run_seed(seed: int, batch_size: int) -> None:
    out_dir = CACHE_ROOT / f"seed{seed}"
    meta_path = out_dir / "meta.json"
    if meta_path.exists():
        log.info(f"[seed={seed}] cache already present at {out_dir} — skipping")
        return
    out_dir.mkdir(parents=True, exist_ok=True)

    ckpt_dir = REPO / f"experiments/multiseed/seed{seed}/single_model_roberta"
    ckpts = sorted(ckpt_dir.glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[-1]))
    if not ckpts:
        raise FileNotFoundError(f"No checkpoint in {ckpt_dir}")
    ckpt = ckpts[-1]
    log.info(f"[seed={seed}] checkpoint: {ckpt}")

    tokenizer = AutoTokenizer.from_pretrained("roberta-base")
    model = (
        AutoModelForSequenceClassification.from_pretrained(
            str(ckpt), num_labels=7, ignore_mismatched_sizes=True
        )
        .to(DEVICE)
        .eval()
    )

    splits = {}
    ge_train = DatasetWrapper("goemotions", split="train", target_taxonomy="ekman")
    ge_val = DatasetWrapper("goemotions", split="validation", target_taxonomy="ekman")
    ge_test = DatasetWrapper("goemotions", split="test", target_taxonomy="ekman")

    train_labels_all = np.array([s.label_idx for s in ge_train])
    train_idx = stratified_subsample(
        train_labels_all, TRAIN_SUBSAMPLE_N, TRAIN_SUBSAMPLE_SEED
    )
    (out_dir / "train10k_indices.json").write_text(json.dumps({
        "n": int(len(train_idx)),
        "subsample_seed": TRAIN_SUBSAMPLE_SEED,
        "indices": [int(i) for i in train_idx.tolist()],
    }))

    for name, wrapper, idx in (
        ("val", ge_val, None),
        ("test", ge_test, None),
        ("train10k", ge_train, train_idx),
    ):
        log.info(f"[seed={seed}] forwarding {name} "
                 f"(n={len(idx) if idx is not None else len(wrapper)})...")
        logits, embeds, labels = forward_with_embeddings(
            wrapper, idx, model, tokenizer, batch_size=batch_size
        )
        np.save(out_dir / f"{name}_logits.npy", logits.astype(np.float32))
        np.save(out_dir / f"{name}_embeds.npy", embeds)
        np.save(out_dir / f"{name}_labels.npy", labels.astype(np.int64))
        splits[name] = int(len(labels))

    # Temperature on validation (same protocol as run_automaslite_multiseed).
    logits_val = np.load(out_dir / "val_logits.npy")
    labels_val = np.load(out_dir / "val_labels.npy")
    scaler = TemperatureScaler().fit(logits_val, labels_val)
    log.info(f"[seed={seed}] temperature T = {scaler.temperature:.4f}")

    # Sanity: alignment with the paper's per-sample dump. The stored
    # `confidences` use the per-seed best config's confidence method
    # (margin for seeds 42/44, max_prob for seed 43), so replicate that.
    best_cfg = json.loads(
        (REPO / f"experiments/multiseed/seed{seed}_llm_all/best_automaslite_config.json")
        .read_text()
    )["config"]
    conf_method = best_cfg["confidence_method"]
    dump_path = REPO / f"experiments/multiseed/seed{seed}_llm_all/test_per_sample.json"
    dump = json.loads(dump_path.read_text())
    logits_test = np.load(out_dir / "test_logits.npy")
    labels_test = np.load(out_dir / "test_labels.npy")
    probs_cal = scaler.calibrate(logits_test)
    preds_new = probs_cal.argmax(axis=1)
    if conf_method == "max_prob":
        margin_new = probs_cal.max(axis=1)
    elif conf_method == "entropy":
        ent = -np.sum(probs_cal * np.log(probs_cal + 1e-9), axis=1)
        margin_new = 1.0 - ent / np.log(probs_cal.shape[1])
    else:
        s = np.sort(probs_cal, axis=1)
        margin_new = s[:, -1] - s[:, -2]

    preds_old = np.asarray(dump["preds"], dtype=int)
    labels_old = np.asarray(dump["labels"], dtype=int)
    conf_old = np.asarray(dump["confidences"], dtype=float)

    assert len(preds_old) == len(preds_new), (
        f"seed {seed}: length mismatch {len(preds_old)} vs {len(preds_new)}"
    )
    assert (labels_old == labels_test).all(), f"seed {seed}: gold labels differ"
    pred_agree = float((preds_old == preds_new).mean())
    margin_close = float(np.isclose(conf_old, margin_new, atol=1e-3).mean())
    log.info(f"[seed={seed}] sanity ({conf_method}): pred agreement={pred_agree:.6f}, "
             f"confidence match (atol=1e-3)={margin_close:.6f}")
    if pred_agree < 0.999 or margin_close < 0.99:
        raise RuntimeError(
            f"seed {seed}: alignment check FAILED "
            f"(pred_agree={pred_agree}, margin_close={margin_close}) — "
            "do not use this cache."
        )

    meta = {
        "seed": seed,
        "checkpoint": str(ckpt),
        "device": DEVICE,
        "temperature_fit_on": "goemotions/validation (full split)",
        "temperature": float(scaler.temperature),
        "split_sizes": splits,
        "sanity_pred_agreement": pred_agree,
        "sanity_margin_match_rate": margin_close,
        "train_subsample_seed": TRAIN_SUBSAMPLE_SEED,
    }
    meta_path.write_text(json.dumps(meta, indent=2))
    log.info(f"[seed={seed}] wrote {meta_path}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44])
    p.add_argument("--batch-size", type=int, default=64)
    args = p.parse_args()
    log.info(f"device = {DEVICE}")
    for seed in args.seeds:
        run_seed(seed, args.batch_size)


if __name__ == "__main__":
    main()
