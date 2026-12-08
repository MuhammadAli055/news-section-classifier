"""
train.py - command-line version of the training workflow in the notebook.

    python -m src.train --data data/raw/News_Category_Dataset_v3.csv
    python -m src.train --data ... --quick                  # smoke test: tiny grids, 3-fold CV
    python -m src.train --refit-from-metadata               # rebuild the final model without tuning (~1 minute)

The notebook (notebooks/NLP_Multiclass_Classification.ipynb) explains and
justifies every step; this script repeats the same workflow without the
commentary:

    clean data -> exactly 10,000 stratified random articles -> 80/20 split
    -> GridSearchCV (StratifiedKFold, macro-F1) for 3 models -> probability
    calibration -> pick the best deployable model by cross-validated macro-F1
    -> evaluate once on the test set -> save the artifacts

The choices that the notebook derived from experiments (section 6.4 and 13) are
fixed here as constants: merged legacy labels, English stop-words, balanced
class weights and word + character TF-IDF features.
"""
from __future__ import annotations

import argparse
import json
import platform
import shutil
import sys
import tempfile
import time
import warnings
from datetime import datetime, timezone
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import joblib  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import sklearn  # noqa: E402
from sklearn.base import clone  # noqa: E402
from sklearn.calibration import CalibratedClassifierCV  # noqa: E402
from sklearn.exceptions import ConvergenceWarning  # noqa: E402
from sklearn.feature_extraction.text import TfidfVectorizer  # noqa: E402
from sklearn.linear_model import SGDClassifier  # noqa: E402
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix, f1_score,  # noqa: E402
                             precision_score, recall_score, top_k_accuracy_score)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_validate, train_test_split  # noqa: E402
from sklearn.naive_bayes import ComplementNB  # noqa: E402
from sklearn.pipeline import FeatureUnion, Pipeline  # noqa: E402
from sklearn.svm import LinearSVC  # noqa: E402

from src.text_preprocessing import TextCleaner, build_text  # noqa: E402

# --------------------------------------------------------------------------- #
# Configuration (same values as the notebook)
# --------------------------------------------------------------------------- #
SEED = 42
SAMPLE_SIZE = 10_000
TEST_SIZE = 0.20
CV_FOLDS = 5
STOP_WORDS = "english"          # adopted in notebook section 13.1
CLASS_WEIGHT = "balanced"       # adopted in notebook section 13.2
DEFAULT_DATA = PROJECT_ROOT / "data" / "raw" / "News_Category_Dataset_v3.csv"

# Older section labels merged into the newer label of the same section (notebook section 6.4)
LEGACY_TO_SUCCESSOR = {
    "HEALTHY LIVING": "WELLNESS", "PARENTS": "PARENTING", "TASTE": "FOOD & DRINK", "STYLE": "STYLE & BEAUTY",
    "GREEN": "ENVIRONMENT", "ARTS": "CULTURE & ARTS", "ARTS & CULTURE": "CULTURE & ARTS",
    "WORLDPOST": "WORLD NEWS", "THE WORLDPOST": "WORLD NEWS",
}
SOURCE = {
    "name": "News Category Dataset v3 (HuffPost, 2012-2022)",
    "url": "https://www.kaggle.com/datasets/rmisra/news-category-dataset",
    "citation": "Misra, Rishabh. 'News Category Dataset.' arXiv:2209.11429 (2022).",
}


# --------------------------------------------------------------------------- #
# Data preparation
# --------------------------------------------------------------------------- #
def load_and_clean(csv_path: Path) -> pd.DataFrame:
    """Read the raw CSV and return the cleaned working dataset (the file itself is never modified)."""
    raw = pd.read_csv(csv_path)
    work = raw[["headline", "short_description", "category"]].copy()
    work["category"] = work["category"].str.strip().str.upper()
    work["label"] = work["category"].replace(LEGACY_TO_SUCCESSOR)
    work["text"] = [build_text(h, d) for h, d in zip(work["headline"], work["short_description"])]

    n0 = len(work)
    work = work[work["text"].str.contains(r"[A-Za-z]", regex=True)]            # unusable text
    work = work[work["label"].notna()]                                          # missing labels
    work = work[work.groupby("text")["label"].transform("nunique") == 1]       # conflicting labels
    work = work.drop_duplicates(subset="text", keep="first")                   # exact duplicates
    print(f"cleaning: {n0:,} raw rows -> {len(work):,} valid records, {work['label'].nunique()} classes")
    return work.reset_index(drop=True)


def sample_and_split(clean_df: pd.DataFrame):
    """Exactly 10,000 stratified random articles, then a stratified 80/20 train/test split."""
    if len(clean_df) < SAMPLE_SIZE:
        raise SystemExit(f"Only {len(clean_df)} valid records - fewer than the required {SAMPLE_SIZE:,}.")
    sample, _ = train_test_split(clean_df, train_size=SAMPLE_SIZE, stratify=clean_df["label"], random_state=SEED)
    sample = sample.reset_index(drop=True)
    idx_train, idx_test = train_test_split(np.arange(len(sample)), test_size=TEST_SIZE,
                                           stratify=sample["label"], random_state=SEED)
    return sample, sample.iloc[idx_train].reset_index(drop=True), sample.iloc[idx_test].reset_index(drop=True)


# --------------------------------------------------------------------------- #
# Pipelines and candidate models
# --------------------------------------------------------------------------- #
def make_features(word_ngram_range=(1, 2)) -> FeatureUnion:
    word = TfidfVectorizer(sublinear_tf=True, ngram_range=word_ngram_range, min_df=2, stop_words=STOP_WORDS)
    char = TfidfVectorizer(sublinear_tf=True, analyzer="char_wb", ngram_range=(3, 5), min_df=2, max_features=60_000)
    return FeatureUnion([("word", word), ("char", char)])


def make_pipeline(classifier, cache=None) -> Pipeline:
    return Pipeline([("clean", TextCleaner()), ("features", make_features()), ("clf", classifier)], memory=cache)


def candidate_models() -> dict:
    return {
        "Complement Naive Bayes": ComplementNB(),
        "Logistic Regression (SGD)": SGDClassifier(loss="log_loss", class_weight=CLASS_WEIGHT, max_iter=20,
                                                   tol=None, random_state=SEED),
        "Linear SVM": LinearSVC(class_weight=CLASS_WEIGHT, random_state=SEED),
    }


def param_grids(quick: bool) -> dict:
    vec = {"features__word__ngram_range": [(1, 1), (1, 2)]}
    grids = {
        "Complement Naive Bayes": {**vec, "clf__alpha": [0.03, 0.1, 0.3, 1.0]},
        "Logistic Regression (SGD)": {**vec, "clf__alpha": [6e-5, 1.2e-4, 2.4e-4, 4.8e-4]},
        "Linear SVM": {**vec, "clf__C": [0.05, 0.1, 0.3, 1.0]},
    }
    if quick:
        grids = {name: {k: v[:1] for k, v in grid.items()} for name, grid in grids.items()}
    return grids


def calibrated(pipeline: Pipeline) -> Pipeline:
    """Same pipeline, classifier wrapped in sigmoid probability calibration (5-fold on the training data)."""
    return clone(pipeline).set_params(
        clf=CalibratedClassifierCV(clone(pipeline.named_steps["clf"]), method="sigmoid", cv=5, ensemble=False))


# --------------------------------------------------------------------------- #
# Evaluation
# --------------------------------------------------------------------------- #
def evaluate_model(model, X, y, k: int = 3) -> dict:
    pred = model.predict(X)
    out = {
        "accuracy": accuracy_score(y, pred),
        "precision_macro": precision_score(y, pred, average="macro", zero_division=0),
        "recall_macro": recall_score(y, pred, average="macro", zero_division=0),
        "f1_macro": f1_score(y, pred, average="macro", zero_division=0),
        "precision_weighted": precision_score(y, pred, average="weighted", zero_division=0),
        "recall_weighted": recall_score(y, pred, average="weighted", zero_division=0),
        "f1_weighted": f1_score(y, pred, average="weighted", zero_division=0),
    }
    out[f"top{k}_accuracy"] = top_k_accuracy_score(y, model.predict_proba(X), k=k, labels=model.classes_)
    return out


def confidence_table(model, X, y) -> dict:
    proba = model.predict_proba(X)
    confidence, correct = proba.max(axis=1), model.predict(X) == np.asarray(y)
    bucket = pd.cut(confidence, bins=[0, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 1.0], include_lowest=True)
    table = (pd.DataFrame({"bucket": bucket, "confidence": confidence, "correct": correct})
             .groupby("bucket", observed=True).agg(articles=("correct", "size"), mean_confidence=("confidence", "mean"),
                                                   accuracy=("correct", "mean")))
    return table.reset_index(drop=True).to_dict(orient="list")


def _jsonable(obj):
    if hasattr(obj, "item"):
        return obj.item()
    if hasattr(obj, "tolist"):
        return obj.tolist()
    return str(obj)


def save_artifacts(out_dir: Path, final_model, final_name: str, best_params: dict, cv_rows: list, sample, train_df,
                   test_df, n_raw_clean: int, metrics: dict, X_test, y_test, quick: bool) -> None:
    artifacts, evaluation = out_dir / "artifacts", out_dir / "evaluation"
    for folder in (artifacts, evaluation, out_dir / "data"):
        folder.mkdir(parents=True, exist_ok=True)

    classes = [str(c) for c in final_model.classes_]
    final_model.set_params(memory=None)
    joblib.dump(final_model, artifacts / "model_pipeline.joblib", compress=3)
    joblib.dump(final_model.named_steps["features"], artifacts / "tfidf_vectorizer.joblib", compress=3)
    joblib.dump(final_model.named_steps["clf"], artifacts / "classifier.joblib", compress=3)

    sample = sample.copy()
    sample["clean_text"] = TextCleaner().transform(sample["text"])
    sample[["headline", "short_description", "category", "label", "text", "clean_text"]].to_csv(
        out_dir / "data" / "processed_sample.csv", index=False)

    y_pred = final_model.predict(X_test)
    report = pd.DataFrame(classification_report(y_test, y_pred, labels=classes, output_dict=True, zero_division=0)).T
    class_report = report.loc[classes, ["precision", "recall", "f1-score", "support"]]
    class_report.to_csv(evaluation / "classification_report.csv")
    cm = confusion_matrix(y_test, y_pred, labels=classes)

    (artifacts / "label_mapping.json").write_text(json.dumps(
        {"classes": classes, "n_classes": len(classes), "legacy_to_successor": LEGACY_TO_SUCCESSOR}, indent=2))
    (artifacts / "model_metadata.json").write_text(json.dumps({
        "project": "News Category Classification - NLP multiclass text classification",
        "model_name": final_name,
        "classifier_class": type(final_model.named_steps["clf"]).__name__,
        "pipeline_steps": [name for name, _ in final_model.steps],
        "best_hyperparameters": best_params,
        "text_representation": {"type": "word+char", "stop_words": STOP_WORDS, "class_weight": CLASS_WEIGHT,
                                "n_features": int(len(final_model.named_steps["features"].get_feature_names_out()))},
        "input": "headline + '. ' + short_description (raw text; the pipeline cleans it)",
        "classes": classes,
        "data": {"valid_records_after_cleaning": int(n_raw_clean), "sample_size": int(len(sample)),
                 "train_size": int(len(train_df)), "test_size": int(len(test_df)), "random_seed": SEED,
                 "legacy_labels_merged": True},
        "validation": {"cv_folds": 3 if quick else CV_FOLDS,
                       "selection_metric": "cross-validated macro-F1 on the training set"},
        "test_metrics": metrics,
        "dataset_source": SOURCE,
        "library_versions": {"python": platform.python_version(), "scikit-learn": sklearn.__version__,
                             "numpy": np.__version__, "pandas": pd.__version__, "joblib": joblib.__version__},
        "trained_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "run_mode": "quick smoke test (train.py)" if quick else "full (train.py)",
    }, indent=2, default=_jsonable))
    (artifacts / "evaluation_metrics.json").write_text(json.dumps({
        "final_model": final_name, "test_set_size": int(len(test_df)), "final_model_test_metrics": metrics,
        "per_class": class_report.to_dict(orient="index"),
        "confusion_matrix": {"labels": classes, "counts": cm.tolist()},
        "cross_validation": {row["candidate"]: {k: v for k, v in row.items() if k != "candidate"} for row in cv_rows},
        "confidence_calibration": confidence_table(final_model, X_test, y_test),
    }, indent=2, default=_jsonable))

    try:                                              # optional plot (matplotlib is a notebook dependency)
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        share = cm / cm.sum(axis=1, keepdims=True)
        fig, ax = plt.subplots(figsize=(16, 13))
        image = ax.imshow(share, cmap="Blues", vmin=0, vmax=1)
        ax.set_xticks(range(len(classes)), classes, rotation=90, fontsize=8)
        ax.set_yticks(range(len(classes)), classes, fontsize=8)
        ax.set_xlabel("Predicted category")
        ax.set_ylabel("True category")
        ax.set_title(f"Confusion matrix - {final_name} (test set)")
        fig.colorbar(image, label="share of the true class (= recall)")
        fig.tight_layout()
        fig.savefig(evaluation / "confusion_matrix.png", dpi=120)
        plt.close(fig)
    except ImportError:
        print("matplotlib not installed - confusion_matrix.png skipped")


# --------------------------------------------------------------------------- #
# Main workflow
# --------------------------------------------------------------------------- #
def tune_and_select(X_train, y_train, quick: bool, n_jobs: int):
    """GridSearchCV for every candidate, then score the calibrated (deployable) versions."""
    folds = 3 if quick else CV_FOLDS
    cv = StratifiedKFold(n_splits=folds, shuffle=True, random_state=SEED)
    cache = tempfile.mkdtemp(prefix="nlp_tfidf_cache_")
    searches, rows = {}, []
    try:
        for name, estimator in candidate_models().items():
            t0 = time.time()
            search = GridSearchCV(make_pipeline(estimator, cache), param_grids(quick)[name],
                                  scoring={"f1_macro": "f1_macro", "accuracy": "accuracy"}, refit="f1_macro",
                                  cv=cv, n_jobs=n_jobs)
            search.fit(X_train, y_train)
            searches[name] = search
            print(f"  {name:28s} tuned: CV macro-F1 {search.best_score_:.4f}  {search.best_params_}  ({time.time() - t0:.0f}s)")

        for name, search in searches.items():
            deployable = calibrated(search.best_estimator_)
            scores = cross_validate(deployable, X_train, y_train, cv=cv, n_jobs=n_jobs,
                                    scoring={"f1_macro": "f1_macro", "accuracy": "accuracy"})
            rows.append({"candidate": f"{name} + calibration", "tuned_model": name,
                         "cv_macro_f1": scores["test_f1_macro"].mean(), "cv_std": scores["test_f1_macro"].std(),
                         "cv_accuracy": scores["test_accuracy"].mean(), "raw_macro_f1": search.best_score_,
                         "best_params": search.best_params_, "template": deployable})
            print(f"  {name:28s} + calibration: CV macro-F1 {rows[-1]['cv_macro_f1']:.4f}")
    finally:
        shutil.rmtree(cache, ignore_errors=True)
    rows.sort(key=lambda r: r["cv_macro_f1"], reverse=True)
    return rows


def refit_from_metadata():
    """Rebuild the final pipeline from the best hyper-parameters stored by an earlier run (no tuning)."""
    meta = json.loads((PROJECT_ROOT / "artifacts" / "model_metadata.json").read_text())
    tuned_name = meta["model_name"].replace(" + calibration", "")
    params = {k: (tuple(v) if isinstance(v, list) else v) for k, v in meta["best_hyperparameters"].items()}
    pipeline = make_pipeline(candidate_models()[tuned_name]).set_params(**params)
    return meta["model_name"], params, calibrated(pipeline)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the News Category classifier (see the notebook for explanations).")
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA, help="path to News_Category_Dataset_v3.csv")
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT, help="where artifacts/, evaluation/ and data/ are written")
    parser.add_argument("--quick", action="store_true", help="smoke test: one value per grid parameter, 3-fold CV")
    parser.add_argument("--refit-from-metadata", action="store_true",
                        help="skip tuning; refit the final model with the best hyper-parameters in artifacts/model_metadata.json")
    parser.add_argument("--n-jobs", type=int, default=-1, help="CPU cores for cross-validation (-1 = all)")
    args = parser.parse_args()
    warnings.filterwarnings("ignore", category=ConvergenceWarning)
    t_start = time.time()

    if not args.data.exists():
        raise SystemExit(f"Dataset not found: {args.data}\nDownload it from {SOURCE['url']} and place it in data/raw/.")

    clean_df = load_and_clean(args.data)
    sample, train_df, test_df = sample_and_split(clean_df)
    print(f"sample: {len(sample):,} articles (seed {SEED}) -> train {len(train_df):,} / test {len(test_df):,}")
    X_train, y_train, X_test, y_test = train_df["text"], train_df["label"], test_df["text"], test_df["label"]

    if args.refit_from_metadata:
        final_name, best_params, template = refit_from_metadata()
        cv_rows = []
        print(f"refitting '{final_name}' with stored hyper-parameters {best_params}")
    else:
        print("tuning (GridSearchCV + StratifiedKFold, scoring = macro-F1):")
        rows = tune_and_select(X_train, y_train, args.quick, args.n_jobs)
        best = rows[0]
        final_name, best_params, template = best["candidate"], best["best_params"], best["template"]
        cv_rows = [{k: v for k, v in r.items() if k != "template"} for r in rows]
        print(f"selected by cross-validated macro-F1: {final_name}")

    final_model = clone(template).fit(X_train, y_train)
    metrics = evaluate_model(final_model, X_test, y_test)
    print("test set ->  " + "  ".join(f"{k}: {v:.4f}" for k, v in metrics.items()))

    save_artifacts(args.output_dir, final_model, final_name, best_params, cv_rows, sample, train_df, test_df,
                   len(clean_df), metrics, X_test, y_test, args.quick)
    print(f"saved to {args.output_dir}  (done in {time.time() - t_start:.0f}s)")


if __name__ == "__main__":
    main()
