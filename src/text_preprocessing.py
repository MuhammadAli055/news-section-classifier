"""
text_preprocessing.py
=====================

Reusable text-preprocessing code for the News Category classifier.

The *same* functions are used by
  * the training notebook (notebooks/NLP_Multiclass_Classification.ipynb),
  * the training script (src/train.py), and
  * the Streamlit application (app.py, through the saved pipeline).

``TextCleaner`` is the first step of the saved scikit-learn pipeline, so any
text that reaches the model - during training, cross-validation, testing or
live prediction - is cleaned in exactly the same way.

Design principle: clean *gently*.  News headlines are already well-formed
English, and lower-casing / tokenisation are handled by the vectoriser, so we
only remove genuine noise (HTML, URLs, odd Unicode, extra whitespace) and keep
all words, including stop-words, numbers and negations.  Whether heavier steps
(stop-word removal, stemming) help is tested empirically in the notebook.
"""
from __future__ import annotations

import html
import re
import unicodedata
from typing import Any, Iterable, List

from sklearn.base import BaseEstimator, TransformerMixin

# --------------------------------------------------------------------------- #
# Pre-compiled patterns
# --------------------------------------------------------------------------- #
_HTML_TAG_RE = re.compile(r"<[^>]+>")
_URL_RE = re.compile(r"(?:https?://|www\.)\S+", flags=re.IGNORECASE)
_EMAIL_RE = re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b")
_WHITESPACE_RE = re.compile(r"\s+")

# Typographic characters -> plain ASCII, so "don’t" and "don't" look the same.
_CHAR_MAP = str.maketrans(
    {
        "\u2018": "'", "\u2019": "'", "\u201a": "'", "\u201b": "'",
        "\u201c": '"', "\u201d": '"', "\u201e": '"',
        "\u2013": "-", "\u2014": "-", "\u2212": "-",
        "\u2026": "...", "\u00a0": " ",
    }
)

_SENTENCE_END = (".", "!", "?", ":", ";")


def _to_str(value: Any) -> str:
    """Return ``value`` as a string; None / NaN / non-text values become ''."""
    if value is None:
        return ""
    if isinstance(value, float) and value != value:  # NaN
        return ""
    if not isinstance(value, str):
        value = str(value)
    return value


def clean_text(text: Any) -> str:
    """Clean one raw text string.

    Steps (none of them removes real words):
      1. convert None / NaN / non-strings to a string
      2. Unicode normalisation (NFKC) + typographic quotes/dashes -> ASCII
      3. decode HTML entities (``&amp;`` -> ``&``) and strip HTML tags
      4. remove URLs and e-mail addresses
      5. collapse any run of whitespace (newlines, tabs, ...) to one space

    Lower-casing is deliberately *not* done here; the TF-IDF vectoriser
    lower-cases tokens itself.
    """
    text = _to_str(text)
    text = unicodedata.normalize("NFKC", text)
    text = text.translate(_CHAR_MAP)
    text = html.unescape(text)
    text = _HTML_TAG_RE.sub(" ", text)
    text = _URL_RE.sub(" ", text)
    text = _EMAIL_RE.sub(" ", text)
    text = _WHITESPACE_RE.sub(" ", text).strip()
    return text


def build_text(headline: Any, short_description: Any = "") -> str:
    """Join the two raw dataset fields into the single model input.

    The model input is ``"<headline>. <short_description>"``.  If the headline
    already ends with punctuation no extra full stop is inserted.  Either part
    may be empty (about 9 % of articles have no description).

    No cleaning happens here: the joined *raw* text is cleaned exactly once, by
    ``TextCleaner`` inside the pipeline - during training and at prediction
    time alike.
    """
    head = _to_str(headline).strip()
    desc = _to_str(short_description).strip()
    if head and desc:
        sep = " " if head.endswith(_SENTENCE_END) else ". "
        return head + sep + desc
    return head or desc


class TextCleaner(BaseEstimator, TransformerMixin):
    """scikit-learn transformer that applies :func:`clean_text` to every item.

    It has no parameters and learns nothing from the data, therefore it cannot
    leak information from the test set.  It is the first step of the saved
    pipeline, which guarantees identical preprocessing at training and
    inference time.
    """

    def fit(self, X: Iterable[Any], y: Any = None) -> "TextCleaner":
        return self

    def transform(self, X: Iterable[Any]) -> List[str]:
        return [clean_text(item) for item in X]

    def __sklearn_is_fitted__(self) -> bool:  # stateless -> always "fitted"
        return True
