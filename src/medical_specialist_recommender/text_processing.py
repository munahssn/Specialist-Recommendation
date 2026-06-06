"""Text cleaning helpers for symptom descriptions."""

from __future__ import annotations

import re
import string

from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

PUNCTUATION_TRANSLATOR = str.maketrans({char: " " for char in string.punctuation})
WHITESPACE_PATTERN = re.compile(r"\s+")
MEDICAL_KEEP_WORDS = {
    "above",
    "after",
    "back",
    "before",
    "below",
    "down",
    "lower",
    "no",
    "not",
    "off",
    "under",
    "upper",
    "without",
}
MEDICAL_STOP_WORDS = ENGLISH_STOP_WORDS - MEDICAL_KEEP_WORDS


def clean_text(value: object) -> str:
    """Normalize symptom text before vectorization.

    The dataset stores many symptom names with underscores, while users usually
    type natural language. Converting punctuation and underscores to spaces
    keeps both forms aligned for TF-IDF.
    """
    if value is None:
        return ""

    text = str(value).lower().replace("_", " ")
    text = text.translate(PUNCTUATION_TRANSLATOR)
    tokens = [
        token
        for token in WHITESPACE_PATTERN.split(text)
        if token and token not in MEDICAL_STOP_WORDS
    ]
    return " ".join(tokens)
