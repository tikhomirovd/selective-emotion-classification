"""
Agent D — Label Taxonomy Mapper.

Maps emotion labels between different dataset taxonomies using Ekman's 6
basic emotions as a coarse pivot layer. Supports:
  - GoEmotions: 27 emotions + Neutral (28 total)
  - EmpatheticDialogues: 32 emotions
  - CEDR: 5 emotions (Russian)
  - Ekman-6: anger, disgust, fear, joy, sadness, surprise (+ neutral)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List

# ---------------------------------------------------------------------------
# Ekman pivot labels
# ---------------------------------------------------------------------------
EKMAN_LABELS = ["anger", "disgust", "fear", "joy", "sadness", "surprise", "neutral"]

# ---------------------------------------------------------------------------
# GoEmotions → Ekman mapping  (27 fine + neutral → 7 coarse)
# Follows the grouping from the GoEmotions paper (Demszky et al., 2020)
# ---------------------------------------------------------------------------
GOEMOTIONS_TO_EKMAN: Dict[str, str] = {
    # anger
    "anger": "anger",
    "annoyance": "anger",
    "disapproval": "anger",
    # disgust
    "disgust": "disgust",
    # fear
    "fear": "fear",
    "nervousness": "fear",
    # joy
    "joy": "joy",
    "amusement": "joy",
    "approval": "joy",
    "excitement": "joy",
    "gratitude": "joy",
    "love": "joy",
    "optimism": "joy",
    "relief": "joy",
    "pride": "joy",
    "admiration": "joy",
    "desire": "joy",
    "caring": "joy",
    # sadness
    "sadness": "sadness",
    "disappointment": "sadness",
    "embarrassment": "sadness",
    "grief": "sadness",
    "remorse": "sadness",
    # surprise
    "surprise": "surprise",
    "realization": "surprise",
    "confusion": "surprise",
    "curiosity": "surprise",
    # neutral
    "neutral": "neutral",
}

# ---------------------------------------------------------------------------
# EmpatheticDialogues → Ekman mapping  (32 emotions)
# Source: Rashkin et al. (2019) — appendix emotion list
# ---------------------------------------------------------------------------
EMPATHETIC_DIALOGUES_TO_EKMAN: Dict[str, str] = {
    # anger
    "angry": "anger",
    "furious": "anger",
    "annoyed": "anger",
    "disgusted": "disgust",
    # fear
    "afraid": "fear",
    "terrified": "fear",
    "anxious": "fear",
    "apprehensive": "fear",
    # joy
    "joyful": "joy",
    "excited": "joy",
    "proud": "joy",
    "grateful": "joy",
    "hopeful": "joy",
    "trusting": "joy",
    "content": "joy",
    "anticipating": "joy",
    "confident": "joy",
    "caring": "joy",
    "faithful": "joy",
    # sadness
    "sad": "sadness",
    "devastated": "sadness",
    "guilty": "sadness",
    "ashamed": "sadness",
    "lonely": "sadness",
    "jealous": "sadness",
    "embarrassed": "sadness",
    "disappointed": "sadness",
    # surprise
    "surprised": "surprise",
    # neutral / other
    "sentimental": "neutral",
    "nostalgic": "neutral",
    "prepared": "neutral",
    "impressed": "surprise",
}

# ---------------------------------------------------------------------------
# CEDR → Ekman mapping  (5 Russian emotions)
# Labels from the CEDR paper (Sboev et al., 2021)
# ---------------------------------------------------------------------------
CEDR_TO_EKMAN: Dict[str, str] = {
    "joy": "joy",
    "sadness": "sadness",
    "surprise": "surprise",
    "fear": "fear",
    "anger": "anger",
}

# ---------------------------------------------------------------------------
# Ekman → GoEmotions coarse group  (inverse — maps to the most representative)
# ---------------------------------------------------------------------------
EKMAN_TO_GOEMOTIONS_REPR: Dict[str, str] = {
    "anger": "anger",
    "disgust": "disgust",
    "fear": "fear",
    "joy": "joy",
    "sadness": "sadness",
    "surprise": "surprise",
    "neutral": "neutral",
}


@dataclass
class DatasetInfo:
    name: str
    label_set: List[str]
    to_ekman: Dict[str, str]
    language: str = "en"


DATASET_REGISTRY: Dict[str, DatasetInfo] = {
    "goemotions": DatasetInfo(
        name="goemotions",
        label_set=list(GOEMOTIONS_TO_EKMAN.keys()),
        to_ekman=GOEMOTIONS_TO_EKMAN,
    ),
    "empathetic_dialogues": DatasetInfo(
        name="empathetic_dialogues",
        label_set=list(EMPATHETIC_DIALOGUES_TO_EKMAN.keys()),
        to_ekman=EMPATHETIC_DIALOGUES_TO_EKMAN,
    ),
    "cedr": DatasetInfo(
        name="cedr",
        label_set=list(CEDR_TO_EKMAN.keys()),
        to_ekman=CEDR_TO_EKMAN,
        language="ru",
    ),
    "ekman": DatasetInfo(
        name="ekman",
        label_set=EKMAN_LABELS,
        to_ekman={lbl: lbl for lbl in EKMAN_LABELS},
    ),
}


class LabelMapper:
    """
    Converts emotion labels between dataset-specific taxonomies.

    Usage:
        mapper = LabelMapper(source="goemotions", target="ekman")
        coarse = mapper.map("annoyance")  # → "anger"
        idx = mapper.label_to_idx("joy")  # index in target label set
    """

    def __init__(self, source: str, target: str = "ekman"):
        if source not in DATASET_REGISTRY:
            raise ValueError(
                f"Unknown source dataset '{source}'. Available: {list(DATASET_REGISTRY)}"
            )
        if target not in DATASET_REGISTRY:
            raise ValueError(
                f"Unknown target dataset '{target}'. Available: {list(DATASET_REGISTRY)}"
            )
        self.source_info = DATASET_REGISTRY[source]
        self.target_info = DATASET_REGISTRY[target]
        self._build_mapping()

    def _build_mapping(self) -> None:
        # Two-step: source → ekman → target
        # If target is ekman, one step is enough.
        ekman_to_target: Dict[str, str] = {}
        for tgt_label, info in DATASET_REGISTRY.items():
            if info.name == self.target_info.name:
                # Build reverse: ekman_label → target_label
                for t_lbl, e_lbl in info.to_ekman.items():
                    if e_lbl not in ekman_to_target:
                        ekman_to_target[e_lbl] = t_lbl  # first representative wins

        self._mapping: Dict[str, str] = {}
        for src_label in self.source_info.label_set:
            ekman = self.source_info.to_ekman.get(src_label, "neutral")
            if self.target_info.name == "ekman":
                self._mapping[src_label] = ekman
            else:
                self._mapping[src_label] = ekman_to_target.get(ekman, "neutral")

        self._target_labels = self.target_info.label_set
        self._target_idx: Dict[str, int] = {lbl: i for i, lbl in enumerate(self._target_labels)}

    # ------------------------------------------------------------------
    def map(self, label: str) -> str:
        """Map a source label to the target taxonomy."""
        return self._mapping.get(label, "neutral")

    def label_to_idx(self, label: str) -> int:
        """Return the integer index of a target-taxonomy label."""
        return self._target_idx.get(label, self._target_idx.get("neutral", 0))

    def map_to_idx(self, source_label: str) -> int:
        """Convenience: map source label → target label → index."""
        return self.label_to_idx(self.map(source_label))

    @property
    def target_labels(self) -> List[str]:
        return list(self._target_labels)

    @property
    def num_classes(self) -> int:
        return len(self._target_labels)

    def __repr__(self) -> str:
        return (
            f"LabelMapper(source={self.source_info.name!r}, "
            f"target={self.target_info.name!r}, "
            f"num_classes={self.num_classes})"
        )
