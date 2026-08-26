"""
Unified DatasetWrapper for emotion classification datasets.

Wraps HuggingFace `datasets` objects into a common interface so that
all downstream agents, baselines, and the search algorithm can iterate
over any supported dataset with the same API.

Supported datasets:
  - "goemotions"             (HuggingFace: google-research-datasets/go_emotions)
  - "empathetic_dialogues"   (HuggingFace: empathetic_dialogues)
  - "cedr"                   (local TSV, see download instructions in README)
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Dict, Iterator, List, Optional

import numpy as np
import pandas as pd
from datasets import Dataset, DatasetDict, load_dataset
from torch.utils.data import Dataset as TorchDataset
from transformers import PreTrainedTokenizerBase

from selective_routing.agents.label_mapper import DATASET_REGISTRY, LabelMapper


# ---------------------------------------------------------------------------
# Raw record
# ---------------------------------------------------------------------------
@dataclass
class EmotionSample:
    text: str
    label: str  # original dataset label string
    label_idx: int  # index in the *source* label set
    dataset: str
    context: Optional[List[str]] = None  # previous utterances (for dialogues)


# ---------------------------------------------------------------------------
# Dataset loaders
# ---------------------------------------------------------------------------


def _load_goemotions() -> DatasetDict:
    """
    GoEmotions: multi-label dataset. We take the 'simplified' subset
    (single-label, 28-class) for classification experiments.
    """
    ds = load_dataset("google-research-datasets/go_emotions", "simplified")
    return ds


def _load_empathetic_dialogues() -> DatasetDict:
    # facebook/empathetic_dialogues uses a legacy dataset script no longer supported
    # in datasets >= 3.x. We use the parquet mirror that has the same data but
    # exposes only the situation (context) + emotion columns we actually need.
    ds = load_dataset("bdotloh/empathetic-dialogues-contexts")
    return ds


def _load_cedr(data_dir: str) -> DatasetDict:
    """
    CEDR: loads from HuggingFace (sagteam/cedr_v1) by default.
    Falls back to local CSV files in data_dir if HF is unavailable.

    HF format: columns = text, labels (list of ClassLabel), source
    Label names (from ClassLabel): joy(0), sadness(1), surprise(2), fear(3), anger(4)
    Samples with empty labels are filtered out (no-emotion rows).
    """
    try:
        return load_dataset("sagteam/cedr_v1")
    except Exception:
        pass

    # Fallback: local CSV
    train_path = os.path.join(data_dir, "cedr_train.csv")
    test_path = os.path.join(data_dir, "cedr_test.csv")
    if not os.path.exists(train_path):
        raise FileNotFoundError(
            f"CEDR not found on HuggingFace and local files missing at {train_path}. "
            "Dataset: https://huggingface.co/datasets/sagteam/cedr_v1"
        )
    train_df = pd.read_csv(train_path)
    test_df = pd.read_csv(test_path)
    return DatasetDict(
        {
            "train": Dataset.from_pandas(train_df),
            "test": Dataset.from_pandas(test_df),
        }
    )


# ---------------------------------------------------------------------------
# Unified wrapper
# ---------------------------------------------------------------------------


class DatasetWrapper:
    """
    Wraps a supported emotion dataset and yields EmotionSample objects.

    Args:
        dataset_name: One of "goemotions", "empathetic_dialogues", "cedr"
        split: "train" | "validation" | "test"
        target_taxonomy: Label taxonomy to normalise to ("ekman" or dataset name)
        cedr_data_dir: Local path to CEDR files (required for "cedr" only)

    Example:
        wrapper = DatasetWrapper("goemotions", split="train", target_taxonomy="ekman")
        for sample in wrapper:
            print(sample.text, sample.label)
    """

    def __init__(
        self,
        dataset_name: str,
        split: str = "train",
        target_taxonomy: str = "ekman",
        cedr_data_dir: str = "data/cedr",
    ):
        if dataset_name not in DATASET_REGISTRY:
            raise ValueError(
                f"Unknown dataset '{dataset_name}'. Supported: {list(DATASET_REGISTRY)}"
            )
        self.dataset_name = dataset_name
        self.split = split
        self.target_taxonomy = target_taxonomy
        self.mapper = LabelMapper(source=dataset_name, target=target_taxonomy)

        self._raw = self._load_raw(cedr_data_dir)
        self._samples: List[EmotionSample] = self._parse(self._raw)

    # ------------------------------------------------------------------
    def _load_raw(self, cedr_data_dir: str):
        if self.dataset_name == "goemotions":
            ds = _load_goemotions()
        elif self.dataset_name == "empathetic_dialogues":
            ds = _load_empathetic_dialogues()
        elif self.dataset_name == "cedr":
            ds = _load_cedr(cedr_data_dir)
        else:
            raise ValueError(self.dataset_name)

        split_key = self.split
        # EmpatheticDialogues uses 'valid' instead of 'validation'
        if split_key == "validation" and "valid" in ds:
            split_key = "valid"
        if split_key not in ds:
            available = list(ds.keys())
            raise ValueError(
                f"Split '{self.split}' not found in dataset "
                f"'{self.dataset_name}'. Available: {available}"
            )
        return ds[split_key]

    # ------------------------------------------------------------------
    def _parse(self, raw) -> List[EmotionSample]:
        samples: List[EmotionSample] = []

        if self.dataset_name == "goemotions":
            label_names = raw.features["labels"].feature.names
            for row in raw:
                labels = row["labels"]
                if not labels:
                    continue
                # Take the first (simplified set is single-label)
                label_idx = labels[0]
                label = label_names[label_idx]
                samples.append(
                    EmotionSample(
                        text=row["text"],
                        label=label,
                        label_idx=self.mapper.map_to_idx(label),
                        dataset=self.dataset_name,
                    )
                )

        elif self.dataset_name == "empathetic_dialogues":
            # bdotloh/empathetic-dialogues-contexts: columns = situation, emotion
            for row in raw:
                label = row["emotion"].lower().strip()
                text = row["situation"]
                samples.append(
                    EmotionSample(
                        text=text,
                        label=label,
                        label_idx=self.mapper.map_to_idx(label),
                        dataset=self.dataset_name,
                    )
                )

        elif self.dataset_name == "cedr":
            # sagteam/cedr_v1: labels is a list of ClassLabel ints
            # ClassLabel names: joy(0), sadness(1), surprise(2), fear(3), anger(4)
            cedr_label_names = ["joy", "sadness", "surprise", "fear", "anger"]
            has_classLabel = "labels" in raw.column_names and hasattr(
                raw.features.get("labels", None), "feature"
            )
            for row in raw:
                if has_classLabel:
                    label_ids = row["labels"]
                    if not label_ids:
                        continue  # skip no-emotion samples
                    label = cedr_label_names[label_ids[0]]
                else:
                    # Local CSV fallback: plain string column "label"
                    label = str(row.get("label", row.get("labels", ""))).lower().strip()
                samples.append(
                    EmotionSample(
                        text=str(row["text"]),
                        label=label,
                        label_idx=self.mapper.map_to_idx(label),
                        dataset=self.dataset_name,
                    )
                )

        return samples

    # ------------------------------------------------------------------
    def __len__(self) -> int:
        return len(self._samples)

    def __iter__(self) -> Iterator[EmotionSample]:
        return iter(self._samples)

    def __getitem__(self, idx: int) -> EmotionSample:
        return self._samples[idx]

    @property
    def label_names(self) -> List[str]:
        return self.mapper.target_labels

    @property
    def num_classes(self) -> int:
        return self.mapper.num_classes

    def class_distribution(self) -> Dict[str, int]:
        from collections import Counter

        return dict(Counter(s.label for s in self._samples))


# ---------------------------------------------------------------------------
# HuggingFace-compatible torch Dataset
# ---------------------------------------------------------------------------


class TokenizedDataset(TorchDataset):
    """
    Wraps a DatasetWrapper and tokenizes on the fly for use with
    DataLoader → Trainer pipelines.

    Args:
        wrapper: DatasetWrapper instance
        tokenizer: HuggingFace tokenizer
        max_length: max token length (default 128)
    """

    def __init__(
        self,
        wrapper: DatasetWrapper,
        tokenizer: PreTrainedTokenizerBase,
        max_length: int = 128,
    ):
        self.wrapper = wrapper
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self) -> int:
        return len(self.wrapper)

    def __getitem__(self, idx: int) -> Dict:
        sample = self.wrapper[idx]

        # For dialogue datasets, prepend context as a single string
        if sample.context:
            text = " [SEP] ".join(sample.context) + " [SEP] " + sample.text
        else:
            text = sample.text

        encoding = self.tokenizer(
            text,
            max_length=self.max_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )
        return {
            "input_ids": encoding["input_ids"].squeeze(0),
            "attention_mask": encoding["attention_mask"].squeeze(0),
            "labels": sample.label_idx,
        }


def stratified_subsample(labels: np.ndarray, n: int, seed: int) -> np.ndarray:
    """
    Return n indices into `labels` that are stratified across class.

    Uses a deterministic round-robin draw per class to hit exactly n. Falls
    back to plain random if some class has fewer than its share.
    """
    rng = np.random.default_rng(seed)
    n_total = len(labels)
    if n >= n_total:
        return np.arange(n_total)

    classes, counts = np.unique(labels, return_counts=True)
    proportions = counts / n_total
    per_class_target = np.maximum(1, np.round(proportions * n).astype(int))

    picks: List[int] = []
    for c, tgt in zip(classes, per_class_target):
        idx_c = np.where(labels == c)[0]
        if len(idx_c) <= tgt:
            picks.extend(idx_c.tolist())
        else:
            picks.extend(rng.choice(idx_c, size=tgt, replace=False).tolist())

    # Trim or pad to exactly n
    picks = sorted(set(picks))
    if len(picks) > n:
        picks = rng.choice(picks, size=n, replace=False).tolist()
    elif len(picks) < n:
        remaining = list(set(range(n_total)) - set(picks))
        picks.extend(rng.choice(remaining, size=n - len(picks), replace=False).tolist())
    return np.array(sorted(picks))
