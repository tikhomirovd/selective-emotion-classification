"""
Compute per-seed RoBERTa-base full-coverage macro-F1 on EmpatheticDialogues
(zero-shot transfer from GoEmotions-trained checkpoints, seeds 42/43/44).

Used to add mean+/-std to the "RoBERTa FT" and "Encoder-first selective router"
rows on the ED column of Table 1, replacing the prior single-seed number.

Output:
    data/results/transfer_ed_multiseed.json
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

import numpy as np
import torch
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from selective_routing.data_utils import DatasetWrapper, TokenizedDataset


SEED_CKPTS = {
    s: REPO / f"experiments/multiseed/seed{s}/single_model_roberta/checkpoint-4071"
    for s in (42, 43, 44)
}
OUT = REPO / "data/results/transfer_ed_multiseed.json"
DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"
MAX_LEN = 128
BATCH = 64


def eval_one(ckpt: Path) -> float:
    tok = AutoTokenizer.from_pretrained("roberta-base")
    model = (
        AutoModelForSequenceClassification.from_pretrained(str(ckpt))
        .to(DEVICE)
        .eval()
    )
    wrapper = DatasetWrapper("empathetic_dialogues", split="test", target_taxonomy="ekman")
    ds = TokenizedDataset(wrapper, tok, MAX_LEN)
    loader = DataLoader(ds, batch_size=BATCH, shuffle=False)
    all_preds, all_labels = [], []
    with torch.no_grad():
        for batch in loader:
            out = model(
                input_ids=batch["input_ids"].to(DEVICE),
                attention_mask=batch["attention_mask"].to(DEVICE),
            )
            preds = out.logits.argmax(dim=-1).cpu().numpy()
            all_preds.append(preds)
            all_labels.append(batch["labels"].numpy())
    preds = np.concatenate(all_preds)
    labels = np.concatenate(all_labels)
    return float(f1_score(labels, preds, average="macro"))


def main() -> None:
    per_seed = {}
    for s, ckpt in SEED_CKPTS.items():
        if not ckpt.exists():
            raise FileNotFoundError(ckpt)
        f1 = eval_one(ckpt)
        per_seed[s] = round(f1, 4)
        print(f"seed{s}: ED full-coverage macro-F1 = {f1:.4f}")
    vals = list(per_seed.values())
    mean = float(np.mean(vals))
    std = float(np.std(vals, ddof=1))
    out = {
        "seeds": sorted(per_seed),
        "macro_f1_per_seed": per_seed,
        "macro_f1_mean": round(mean, 4),
        "macro_f1_std": round(std, 4),
        "n_seeds": len(per_seed),
        "dataset": "empathetic_dialogues",
        "split": "test",
        "target_taxonomy": "ekman",
        "note": (
            "GE-trained RoBERTa-base applied zero-shot to ED test. "
            "Full coverage (no abstention)."
        ),
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, indent=2))
    print(f"\nwrote {OUT}")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
