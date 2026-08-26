"""The zero-shot verifier protocol: prompts, verbalizers, and output parsers.

Everything that scores a rung of the size ladder or a second model family
reads its prompt from here. That is deliberate and load-bearing: the paper's
scale argument only holds if the protocol is identical from the 4B rung to the
closed frontier model and across all four tasks, so a difference in results
can be attributed to scale rather than to prompt drift. One definition, shared
by every caller, makes that structurally true rather than a claim to check.

The Ekman verbalizer is the v6 variant that produced the cached Qwen3.5-4B
predictions; changing it would silently invalidate every cache under
``data/cache/``.
"""

from __future__ import annotations

import re

from selective_routing.agents.label_mapper import EKMAN_LABELS

__all__ = [
    "EKMAN_SYSTEM_PROMPT",
    "EKMAN_CATEGORIES_LINE",
    "build_ekman_prompt",
    "parse_ekman_response",
    "AG_LABELS",
    "AG_SYSTEM_PROMPT",
    "AG_CATEGORIES_LINE",
    "parse_topic_response",
]

# --------------------------------------------------------------------------
# Ekman-7 emotion classification
# --------------------------------------------------------------------------
EKMAN_SYSTEM_PROMPT = (
    "You are an expert emotion classifier. "
    "Classify the speaker or writer’s primary emotion into exactly one of the provided categories. "
    "Respond with ONLY the canonical English emotion label token "
    f"({', '.join(EKMAN_LABELS)}), nothing else — no explanation, no punctuation, no extra words."
)

# Emoji are part of the verbalizer, not decoration: they were present in the
# runs that produced the committed caches.
EKMAN_CATEGORIES_LINE = " | ".join(
    [
        "anger \U0001f620",
        "disgust \U0001f922",
        "fear \U0001f628",
        "joy \U0001f60a",
        "sadness \U0001f622",
        "surprise \U0001f632",
        "neutral \U0001f610",
    ]
)


def build_ekman_prompt(text: str) -> str:
    return f"Categories: {EKMAN_CATEGORIES_LINE}\n\nText: {text}\nEmotion:"


def parse_ekman_response(response_text: str) -> str:
    """Recover a label from free-form output, falling back to ``neutral``.

    Reasoning models wrap their answer in <think> blocks and chatty ones add a
    sentence around the label, so exact match alone would score a capable
    model as wrong for a formatting reason. Falling back to ``neutral`` rather
    than dropping the example keeps every rung scored on the same 5427
    examples; it is the majority class, so it is also the conservative guess.
    """
    text = re.sub(r"<think>.*?</think>", "", response_text, flags=re.DOTALL)
    cleaned = text.strip().lower()
    first_tok = cleaned.split()[0] if cleaned else ""
    for lbl in EKMAN_LABELS:
        if cleaned == lbl or first_tok == lbl:
            return lbl
    for lbl in EKMAN_LABELS:
        if lbl in cleaned:
            return lbl
    return "neutral"


# --------------------------------------------------------------------------
# AG News topic classification (the non-affective control task)
# --------------------------------------------------------------------------
AG_LABELS = ["world", "sports", "business", "sci_tech"]

AG_SYSTEM_PROMPT = (
    "You are an expert news topic classifier. "
    "Classify the news article into exactly one of the provided categories. "
    "Respond with ONLY the canonical English category token "
    f"({', '.join(AG_LABELS)}), nothing else — no explanation, no punctuation, "
    "no extra words."
)

AG_CATEGORIES_LINE = " | ".join(AG_LABELS)

# Checked in order after exact and first-token match. "tech" comes after the
# longer sci/tech spellings so it cannot shadow them.
_AG_SUBSTRING_HINTS = [
    ("sci_tech", "sci_tech"),
    ("sci/tech", "sci_tech"),
    ("sci-tech", "sci_tech"),
    ("science", "sci_tech"),
    ("technolog", "sci_tech"),
    ("tech", "sci_tech"),
    ("sport", "sports"),
    ("business", "business"),
    ("financ", "business"),
    ("econom", "business"),
    ("world", "world"),
    ("politic", "world"),
    ("internation", "world"),
]


def parse_topic_response(response_text: str) -> tuple[str, bool]:
    """AG News counterpart of :func:`parse_ekman_response`.

    Returns ``(label, parse_ok)``. Unlike the Ekman parser this reports
    whether the fallback fired, because the AG News run tracks its parse
    failure rate as a check that the LLM baseline is not being scored down for
    formatting.
    """
    text = re.sub(r"<think>.*?</think>", "", response_text, flags=re.DOTALL)
    cleaned = text.strip().lower()
    first_tok = cleaned.split()[0] if cleaned else ""
    for lbl in AG_LABELS:
        if cleaned == lbl or first_tok == lbl:
            return lbl, True
    for hint, lbl in _AG_SUBSTRING_HINTS:
        if hint in cleaned:
            return lbl, True
    return "world", False
