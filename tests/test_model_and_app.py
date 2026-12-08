"""
Tests for the saved model, the inference helpers and the Streamlit app.

Run from the project root:   pytest -q

They check the *shipped* artifacts.  If you retrain the model, the few
tests that assert a specific section for a very clear headline may need
a glance - everything else is structural and keeps holding.
"""
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import joblib
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.predict import (EXAMPLES, MAX_CHARS, PredictionError, load_metadata, load_pipeline,  # noqa: E402
                         predict_text, validate_text)
from src.text_preprocessing import TextCleaner, build_text, clean_text  # noqa: E402

ARTIFACTS = ROOT / "artifacts"


@pytest.fixture(scope="module")
def pipeline():
    return load_pipeline()


# --------------------------------------------------------------------------- artifacts
def test_all_artifacts_exist():
    for name in ["model_pipeline.joblib", "tfidf_vectorizer.joblib", "classifier.joblib",
                 "label_mapping.json", "model_metadata.json", "evaluation_metrics.json"]:
        assert (ARTIFACTS / name).exists(), name


def test_pipeline_structure_matches_metadata(pipeline):
    meta = load_metadata()
    assert [name for name, _ in pipeline.steps] == ["clean", "features", "clf"]
    assert isinstance(pipeline.named_steps["clean"], TextCleaner)
    assert list(pipeline.classes_) == meta["classes"]
    assert len(pipeline.classes_) >= 3                       # multiclass, not binary


def test_separate_vectorizer_and_classifier_match_pipeline(pipeline):
    vectorizer = joblib.load(ARTIFACTS / "tfidf_vectorizer.joblib")
    classifier = joblib.load(ARTIFACTS / "classifier.joblib")
    texts = list(EXAMPLES.values())
    manual = classifier.predict(vectorizer.transform(TextCleaner().transform(texts)))
    assert list(manual) == list(pipeline.predict(texts))


def test_model_loads_in_a_fresh_process():
    script = (
        "import sys; from pathlib import Path; root = Path(sys.argv[1]); sys.path.insert(0, str(root));"
        "from src.predict import load_pipeline, predict_text;"
        "p = predict_text('Senate passes bipartisan bill to fund the government', load_pipeline());"
        "print(p.label, round(p.confidence, 3))"
    )
    out = subprocess.run([sys.executable, "-c", script, str(ROOT)], capture_output=True, text=True,
                         cwd=tempfile.gettempdir(), timeout=120)
    assert out.returncode == 0, out.stderr
    assert out.stdout.split()[0] == "POLITICS"


# --------------------------------------------------------------------------- predictions
@pytest.mark.parametrize("name", list(EXAMPLES))
def test_prediction_is_a_valid_probability_distribution(pipeline, name):
    pred = predict_text(EXAMPLES[name], pipeline)
    probs = np.array([p for _, p in pred.ranking])
    assert pred.label == pred.ranking[0][0]
    assert pred.label in set(pipeline.classes_)
    assert len(pred.ranking) == len(pipeline.classes_)
    assert np.isclose(probs.sum(), 1.0, atol=1e-6)
    assert (probs >= 0).all() and (probs <= 1).all()
    assert (np.diff(probs) <= 1e-12).all()                   # sorted, most likely first
    assert pred.confidence == probs[0]


@pytest.mark.parametrize("name, expected", [("Politics", "POLITICS"), ("Sports", "SPORTS"), ("Food", "FOOD & DRINK"),
                                            ("Wellness", "WELLNESS"), ("Tech", "TECH")])
def test_clear_examples_get_the_expected_section(pipeline, name, expected):
    assert predict_text(EXAMPLES[name], pipeline).label == expected


def test_inference_preprocessing_is_the_training_preprocessing(pipeline):
    """Raw, messy text and its pre-cleaned version must give identical probabilities."""
    messy = "<b>Senate</b> passes bipartisan bill &amp; keeps agencies funded — read https://example.com/x now"
    a = predict_text(messy, pipeline)
    b = predict_text(clean_text(messy), pipeline)
    assert a.label == b.label
    assert np.allclose([p for _, p in a.ranking], [p for _, p in b.ranking])


def test_build_text_joins_headline_and_description():
    assert build_text("Big news", "More detail here") == "Big news. More detail here"
    assert build_text("Big news?", "More detail") == "Big news? More detail"
    assert build_text("Only headline", None) == "Only headline"
    assert build_text(None, "Only description") == "Only description"


# --------------------------------------------------------------------------- validation / edge cases
@pytest.mark.parametrize("bad", ["", "   ", "\n\t", None, 123, "12345 !!! ???", "السلام عليكم"])
def test_invalid_input_raises_a_friendly_error(bad):
    with pytest.raises(PredictionError):
        validate_text(bad)


def test_very_short_text_gets_a_warning(pipeline):
    pred = predict_text("Hello", pipeline)
    assert any("short" in w.lower() for w in pred.warnings)


def test_overlong_text_is_shortened_not_rejected(pipeline):
    pred = predict_text("senate vote " * 3000, pipeline)
    assert len("senate vote " * 3000) > MAX_CHARS
    assert any("shortened" in w for w in pred.warnings)
    assert pred.label


def test_confidence_levels(pipeline):
    pred = predict_text(EXAMPLES["Politics"], pipeline)
    assert pred.confidence_level in {"high", "moderate", "low"}
    assert pred.confidence_level == "high"


# --------------------------------------------------------------------------- Streamlit app
def _run_app():
    from streamlit.testing.v1 import AppTest
    return AppTest.from_file(str(ROOT / "app.py"), default_timeout=90).run()


def test_app_starts_without_errors():
    at = _run_app()
    assert not at.exception
    assert len(at.text_area) == 1
    assert [b.label for b in at.button] == ["Classify story", "Clear"]


def test_app_classifies_a_story():
    at = _run_app()
    at.text_area[0].set_value(EXAMPLES["Food"])
    at.button[0].click().run()
    assert not at.exception
    html_blocks = " ".join(m.value for m in at.markdown)
    assert "class='stamp'" in html_blocks and "FOOD &amp; DRINK" in html_blocks


def test_app_rejects_empty_input_gracefully():
    at = _run_app()
    at.text_area[0].set_value("   ")
    at.button[0].click().run()
    assert not at.exception
    assert any("Please enter" in w.value for w in at.warning)


def test_app_handles_text_without_words():
    at = _run_app()
    at.text_area[0].set_value("12345 !!!")
    at.button[0].click().run()
    assert not at.exception
    assert any("no English words" in w.value for w in at.warning)


def test_metadata_is_consistent_with_evaluation_file():
    meta = load_metadata()
    evaluation = json.loads((ARTIFACTS / "evaluation_metrics.json").read_text())
    assert meta["test_metrics"]["accuracy"] == evaluation["final_model_test_metrics"]["accuracy"]
    assert meta["data"]["sample_size"] == 10_000
