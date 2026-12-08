"""
predict.py
==========

Inference helpers shared by the Streamlit app (``app.py``) and the tests.

The app never re-implements the model.  It loads the *saved pipeline*
(``artifacts/model_pipeline.joblib`` = ``TextCleaner -> TF-IDF features ->
calibrated classifier``), so cleaning and vectorising a user's text is exactly
what happened to every article during training.
"""
from __future__ import annotations

import json
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import joblib
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:          # joblib must be able to import src.text_preprocessing
    sys.path.insert(0, str(PROJECT_ROOT))

ARTIFACT_DIR = PROJECT_ROOT / "artifacts"
MODEL_PATH = ARTIFACT_DIR / "model_pipeline.joblib"
METADATA_PATH = ARTIFACT_DIR / "model_metadata.json"
EVALUATION_PATH = ARTIFACT_DIR / "evaluation_metrics.json"

MAX_CHARS = 5_000          # longer input is truncated
SHORT_TEXT_WORDS = 5       # fewer words than this -> "less reliable" hint
LOW_CONFIDENCE = 0.30      # below this the model is "unsure"
HIGH_CONFIDENCE = 0.60     # at or above this the model is "confident"

# Hand-written examples (not taken from the dataset) for the "Try an example" buttons.
EXAMPLES: Dict[str, str] = {
    "Politics": "Senate passes bipartisan bill to keep federal agencies funded through winter. "
                "Lawmakers from both parties voted late on Thursday to avoid a government shutdown.",
    "Sports": "Lakers beat Celtics in overtime thriller as star guard scores 41 points. "
              "The win gives the team its fifth straight victory heading into the playoffs.",
    "Food": "Ten easy weeknight dinners the whole family will actually eat. "
            "These simple recipes use pantry staples and take less than thirty minutes to cook.",
    "Wellness": "New study links a daily 30-minute walk to lower blood pressure. "
                "Researchers followed thousands of adults and found that regular exercise improved sleep and stress levels.",
    "Tech": "Apple unveils new iPhone with faster chip and improved camera. "
            "The company also introduced updated software features for the phone and its smartwatch.",
    "Ambiguous": "How one town came together after the storm.",
}


class PredictionError(ValueError):
    """The input text cannot be classified (empty, no letters, wrong type)."""


class ModelLoadError(RuntimeError):
    """The saved model file is missing or cannot be loaded."""


@dataclass
class Prediction:
    """Result of classifying one text."""

    label: str                               # most likely section
    confidence: float                        # calibrated probability of that section
    ranking: List[Tuple[str, float]]         # every section, most likely first
    n_words: int
    warnings: List[str] = field(default_factory=list)

    def top(self, k: int = 5) -> List[Tuple[str, float]]:
        return self.ranking[:k]

    @property
    def confidence_level(self) -> str:
        if self.confidence >= HIGH_CONFIDENCE:
            return "high"
        if self.confidence >= LOW_CONFIDENCE:
            return "moderate"
        return "low"


# --------------------------------------------------------------------------- #
# Loading
# --------------------------------------------------------------------------- #
def load_pipeline(path: Path = MODEL_PATH):
    """Load the saved scikit-learn pipeline (no retraining happens here)."""
    path = Path(path)
    if not path.exists():
        raise ModelLoadError(
            f"Model file not found: {path.name}. Create it by running the notebook "
            "(notebooks/NLP_Multiclass_Classification.ipynb) or `python -m src.train`."
        )
    try:
        return joblib.load(path)
    except Exception as exc:  # noqa: BLE001 - surface any unpickling problem clearly
        raise ModelLoadError(
            f"The saved model could not be loaded ({type(exc).__name__}: {exc}). "
            "Install the library versions from requirements.txt - they must match the versions "
            "in artifacts/model_metadata.json that were used for training."
        ) from exc


def load_metadata(path: Path = METADATA_PATH) -> Dict[str, Any]:
    """Model metadata written at training time (empty dict if missing)."""
    path = Path(path)
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def load_evaluation(path: Path = EVALUATION_PATH) -> Dict[str, Any]:
    """Test-set evaluation results written at training time (empty dict if missing)."""
    path = Path(path)
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


# --------------------------------------------------------------------------- #
# Prediction
# --------------------------------------------------------------------------- #
def validate_text(text: Any) -> str:
    """Return the stripped text, or raise :class:`PredictionError`."""
    if text is None or not isinstance(text, str):
        raise PredictionError("Please enter some text to classify.")
    stripped = text.strip()
    if not stripped:
        raise PredictionError("Please enter a headline or a short description first.")
    if not re.search(r"[A-Za-z]", stripped):
        raise PredictionError("The text contains no English words. Please enter an English headline or sentence.")
    return stripped


def predict_text(text: Any, pipeline=None) -> Prediction:
    """Classify one text with the saved pipeline.

    The raw text goes straight into the pipeline: ``TextCleaner`` (identical to
    training) -> TF-IDF -> calibrated classifier -> class probabilities.
    """
    text = validate_text(text)
    warnings: List[str] = []
    if len(text) > MAX_CHARS:
        text = text[:MAX_CHARS]
        warnings.append(f"The text was longer than {MAX_CHARS:,} characters and was shortened.")

    pipeline = pipeline if pipeline is not None else load_pipeline()
    proba = np.asarray(pipeline.predict_proba([text])[0], dtype=float)
    order = np.argsort(proba)[::-1]
    ranking = [(str(pipeline.classes_[i]), float(proba[i])) for i in order]

    n_words = len(re.findall(r"[A-Za-z0-9']+", text))
    if n_words < SHORT_TEXT_WORDS:
        warnings.append("Very short text: add a sentence of description for a more reliable result.")
    if ranking[0][1] < LOW_CONFIDENCE:
        warnings.append("The model is unsure - this story may fit several sections (see the runner-up sections).")

    return Prediction(label=ranking[0][0], confidence=ranking[0][1], ranking=ranking,
                      n_words=n_words, warnings=warnings)
