# News Section Classifier: NLP Multiclass Text Classification

> Predict which of **33 HuffPost sections** a news story belongs to, from its headline and short description. The model is TF-IDF features + a calibrated linear SVM; a Streamlit web app serves it with confidence scores.

![The Streamlit app](docs/app_screenshot.png)

| Project status | |
|---|---|
| Notebook fully executed (every output comes from a real run; please *Run All* once on your computer as a final check) | ✅ done |
| Application tested locally (32 automated tests + live browser check) | ✅ done |
| Uploaded to GitHub | ⏳ to be done by you, see [docs/DEPLOYMENT_GUIDE.md](docs/DEPLOYMENT_GUIDE.md) |
| Deployed on Streamlit Community Cloud | ⏳ to be done by you |
| Public link verified | ⏳ after deployment |

**Live app:** _add your Streamlit link here after deployment_
**Repository:** _add your GitHub link here_

---

## 1. Overview and problem statement

News websites file every story under a *section* (Politics, Wellness, Food & Drink, ...). Doing this by hand is slow and inconsistent. This project builds a **multiclass text classifier** that predicts the section from the **headline + short description**, and wraps it in a web application.

It is a genuine multiclass problem: **33 classes** (the instructor requires at least three; binary problems are not allowed).

## 2. Objectives

1. Inspect and clean a real dataset systematically (missing values, empty text, duplicates, conflicting and inconsistent labels).
2. Develop the models on **exactly 10,000 randomly selected articles** (fixed seed, stratified).
3. Compare several classifiers, tune them with `GridSearchCV` + `StratifiedKFold`, and select the final model objectively.
4. Prevent data leakage and report accuracy, precision, recall, F1-score and the confusion matrix on an untouched test set.
5. Save the model and vectorizer, and serve them in a Streamlit app that uses **exactly the same preprocessing** as training.

## 3. Dataset

| | |
|---|---|
| Name | **News Category Dataset v3** (HuffPost headlines, 2012-2022) |
| Source | <https://www.kaggle.com/datasets/rmisra/news-category-dataset> |
| Citation | Misra, Rishabh. *News Category Dataset.* arXiv:2209.11429 (2022) |
| Records in the file | 209,527 articles, 6 columns |
| Valid records after cleaning | 209,020 |
| **Instances used for modelling** | **10,000** (stratified random sample, `random_state=42`) |
| **Input columns** | `headline` + `short_description` (joined into one text) |
| **Target column** | `category` (42 labels, harmonised to **33 classes**, stored as `label`) |
| Not used | `link`, `authors`, `date` (`date` would leak the label because sections were renamed over time) |
| Licence | See the licence on the Kaggle page. The repository only contains the 10,000-article working sample for coursework use, with attribution. |

The 33 classes: `BLACK VOICES`, `BUSINESS`, `COLLEGE`, `COMEDY`, `CRIME`, `CULTURE & ARTS`, `DIVORCE`, `EDUCATION`, `ENTERTAINMENT`, `ENVIRONMENT`, `FIFTY`, `FOOD & DRINK`, `GOOD NEWS`, `HOME & LIVING`, `IMPACT`, `LATINO VOICES`, `MEDIA`, `MONEY`, `PARENTING`, `POLITICS`, `QUEER VOICES`, `RELIGION`, `SCIENCE`, `SPORTS`, `STYLE & BEAUTY`, `TECH`, `TRAVEL`, `U.S. NEWS`, `WEDDINGS`, `WEIRD NEWS`, `WELLNESS`, `WOMEN`, `WORLD NEWS`.

The working sample is stored in `data/processed_sample.csv`. The original file is **not** included (about 68 MB): download it from the link above and place it in `data/raw/` to re-run the notebook ([data/README.md](data/README.md)).

## 4. Method

### Data cleaning
Only cleaning that the inspection justified, every step logged in the notebook:

| Step | Rows removed |
|---|---|
| Unusable text (empty or without a letter) | 8 |
| Conflicting labels (identical text filed under different sections) | 29 |
| Exact duplicates (same text and label) | 470 |
| **Total** | **507 of 209,527 (0.24 %)** |

Missing values were checked in every column (`headline` 6, `short_description` 19,712, `authors` 37,418). Articles without a description were **kept**: the headline alone is still informative.

**Label harmonisation (42 → 33 classes).** Nine older section labels stop appearing in 2017 to early 2018 while a similarly named section carries on (for example `HEALTHY LIVING` → `WELLNESS`, `THE WORLDPOST` → `WORLD NEWS`). A pair is merged only when the TF-IDF content similarity of the two labels is at least 0.50; `COLLEGE`/`EDUCATION` (0.43) was tested and kept apart. Setting `MERGE_LEGACY_LABELS = False` in the notebook reproduces the project with all 42 labels.

### Text preprocessing
One reusable class, `TextCleaner` in [`src/text_preprocessing.py`](src/text_preprocessing.py), is the **first step of the saved pipeline** (so the app cleans text exactly like training): Unicode normalisation and curly-quote replacement, HTML tags and entities removed, URLs and e-mail addresses removed, whitespace collapsed. Lower-casing is done by TF-IDF. Words, numbers and stop-words are kept; whether stop-word removal or stemming helps was **tested**, not assumed.

### Sampling and split
Exactly **10,000** articles drawn after cleaning, stratified by class, `random_state=42` (largest class-share deviation 0.00 percentage points; every class present with at least 49 articles). Then a stratified **80 / 20 split**: 8,000 training and 2,000 test articles. The test set is not used for any fitting, tuning or selection decision.

### Text representation
**TF-IDF on words (1-2-grams, English stop-words removed) combined with character n-grams (3-5 characters)**: 76,839 features. The notebook compares word-only, character-only and combined features with cross-validation: combined features reach macro-F1 0.450 versus 0.415 for words alone. Experiments on the training set also showed that using both text fields helps (headline only 0.336, description only 0.226, both 0.402) and that class weights raise macro-F1 from 0.368 to 0.415.

### Models and hyper-parameter tuning
| Model | Role | Tuned with `GridSearchCV` |
|---|---|---|
| Majority-class, Multinomial NB (defaults) | baselines | none |
| Complement Naive Bayes | candidate | `alpha`, TF-IDF n-gram range |
| Logistic regression (`SGDClassifier`, log-loss) | candidate | `alpha`, TF-IDF n-gram range |
| **Linear SVM** (`LinearSVC`) | candidate | `C`, TF-IDF n-gram range |

* `StratifiedKFold(5, shuffle=True, random_state=42)` on the **training set only**; scoring = **macro-F1**; the TF-IDF vectoriser is re-fitted inside every fold (Scikit-learn `Pipeline`), so nothing leaks.
* `class_weight="balanced"` for the SVM and SGD models.
* **Probability calibration.** The app must show trustworthy confidence scores. The raw probabilities of the models that have them were far off (average top probability 0.26 for Naive Bayes and 0.14 for the SGD model, while both are right about 58 % of the time), and the SVM has none. Every tuned model is therefore wrapped in sigmoid calibration (`CalibratedClassifierCV`, 5-fold) and re-scored; **these calibrated versions** compete in the selection.
* **Selection rule, fixed in advance:** highest cross-validated macro-F1 of the calibrated models. The test set only *confirms* the choice.

## 5. Results (independent test set, 2,000 articles)

**Final model: Linear SVM + probability calibration** (`C = 0.1`, word 1-2-grams + character 3-5-grams).

| Metric | Value |
|---|---|
| **Accuracy** | **59.3 %** |
| Precision (macro / weighted) | 0.494 / 0.578 |
| Recall (macro / weighted) | 0.429 / 0.593 |
| **F1-score (macro / weighted)** | **0.450** / 0.578 |
| Top-3 accuracy | 80.2 % |
| Cross-validated macro-F1 (training set) | 0.439 |

For reference: random guessing ≈ 3 %, always predicting the largest class (`POLITICS`) = 17 %.

### Model comparison

| Model | CV macro-F1 | Test accuracy | Test macro-F1 | Test weighted-F1 | Top-3 accuracy |
|---|---|---|---|---|---|
| Logistic Regression (SGD) (tuned, raw) | 0.451 | 0.572 | 0.452 | 0.575 | 0.795 |
| **Linear SVM + calibration ★ final** | **0.439** | **0.593** | **0.450** | **0.578** | **0.802** |
| Linear SVM (tuned, raw) | 0.453 | 0.566 | 0.448 | 0.573 | 0.772 |
| Logistic Regression (SGD) + calibration | 0.427 | 0.586 | 0.448 | 0.570 | 0.798 |
| Complement Naive Bayes (tuned, raw) | 0.375 | 0.575 | 0.375 | 0.537 | 0.797 |
| Complement Naive Bayes + calibration | 0.355 | 0.566 | 0.369 | 0.527 | 0.712 |
| Multinomial NB (default settings) | 0.046 | 0.302 | 0.048 | 0.173 | 0.505 |
| Majority-class baseline | 0.009 | 0.170 | 0.009 | 0.049 | 0.232 |

*"raw" = tuned model without calibration (no probabilities to show in the app); the models marked "+ calibration" are the deployable candidates. The four best models are within noise of each other on macro-F1 (a 2,000-article test set has only 10-13 test articles in the smallest classes); the pre-defined cross-validation rule decided.*

![Model comparison](evaluation/model_comparison.png)

### Confusion matrix

![Confusion matrix](evaluation/confusion_matrix.png)

Highlights of the error analysis (details in the notebook, section 21): most mistakes are between neighbouring sections whose stories genuinely overlap (`POLITICS` ↔ `WORLD NEWS`, `PARENTING` ↔ `WELLNESS`, `MEDIA` → `POLITICS`); sections with a distinctive vocabulary (`DIVORCE`, `STYLE & BEAUTY`, `WEDDINGS`) score best; three small sections (`FIFTY`, `LATINO VOICES`, `U.S. NEWS`) are never predicted by the calibrated model; short texts and missing descriptions reduce accuracy (46.5 % for texts of up to 10 words versus 61-64 % for 21-40 words).

### Are the confidence scores trustworthy?
Yes: on the test set, predictions with at least 80 % confidence were right 97.5 % of the time (118 articles); confidence is, if anything, slightly modest ([evaluation/confidence_vs_accuracy.png](evaluation/confidence_vs_accuracy.png)).

## 6. Architecture

![Architecture](docs/architecture.png)

## 7. Technology stack

Python 3.12 · pandas · NumPy · scikit-learn (TF-IDF, `Pipeline`, `GridSearchCV`, `StratifiedKFold`, `LinearSVC`, `CalibratedClassifierCV`) · joblib · Streamlit + Altair · Matplotlib / Seaborn (notebook) · pytest.

## 8. Project structure

```text
NLP_Multiclass_Classification/
├── app.py                         Streamlit application
├── requirements.txt               runtime dependencies (used by Streamlit Cloud)
├── requirements-dev.txt           + notebook, training and test dependencies
├── notebooks/
│   └── NLP_Multiclass_Classification.ipynb   the complete executed workflow
├── src/
│   ├── text_preprocessing.py      TextCleaner (shared by training and the app)
│   ├── predict.py                 loading + prediction used by the app and the tests
│   └── train.py                   command-line version of the training workflow
├── artifacts/                     saved model + vectorizer + metadata (no retraining needed)
│   ├── model_pipeline.joblib      full pipeline: TextCleaner -> TF-IDF -> calibrated SVM
│   ├── tfidf_vectorizer.joblib    fitted TF-IDF feature block
│   ├── classifier.joblib          fitted classifier
│   ├── label_mapping.json · model_metadata.json · evaluation_metrics.json
├── data/
│   ├── processed_sample.csv       the 10,000-article working sample
│   ├── README.md                  dataset source and columns
│   └── raw/                       put News_Category_Dataset_v3.csv here (not tracked by Git)
├── evaluation/                    confusion matrix, model comparison, EDA figures, classification report
├── presentation/NLP_Project_Presentation.pptx
├── docs/                          DEPLOYMENT_GUIDE.md · VIVA_PREPARATION.md · architecture and screenshots
├── tests/test_model_and_app.py    32 automated tests
└── .streamlit/config.toml         app theme
```

## 9. Run it locally (Windows PowerShell)

```powershell
# 1. open PowerShell in the project folder, then create and activate a virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. install the dependencies
python -m pip install --upgrade pip
pip install -r requirements.txt          # enough to run the app
pip install -r requirements-dev.txt      # also needed for the notebook, training and tests

# 3. start the app (opens http://localhost:8501)
streamlit run app.py

# 4. run the automated tests (32 tests)
pytest -q
```

**Re-run the notebook:** put `News_Category_Dataset_v3.csv` into `data/raw/`, open `notebooks/NLP_Multiclass_Classification.ipynb` in VS Code (select the `.venv` interpreter) or JupyterLab, and choose *Run All*. It takes a few minutes on a multi-core computer (about 15 minutes on a single CPU core). Everything is seeded, so the numbers are reproducible.

**Re-train from the command line:**

```powershell
python -m src.train --data data\raw\News_Category_Dataset_v3.csv                 # full workflow
python -m src.train --data data\raw\News_Category_Dataset_v3.csv --quick          # smoke test, tiny grids
python -m src.train --refit-from-metadata --data data\raw\News_Category_Dataset_v3.csv   # rebuild the final model, no tuning
```

`--refit-from-metadata` reproduces the saved test metrics exactly (verified), which is a handy reproducibility check.

## 10. Deployment and GitHub

A step-by-step beginner guide (virtual environment, Git, GitHub, Streamlit Community Cloud, logs, common errors) is in **[docs/DEPLOYMENT_GUIDE.md](docs/DEPLOYMENT_GUIDE.md)**. In short: push the folder to a public GitHub repository, open <https://share.streamlit.io>, create an app from that repository with main file `app.py` and **Python 3.12**, and deploy. The two large model files are about 16 MB each, so no Git LFS is needed.

## 11. Limitations

* Three small sections are never predicted by the calibrated model; sections overlap, so a close runner-up is normal.
* Trained on only 10,000 articles (the project's rule), English text, HuffPost 2012-2022.
* Very short inputs are less reliable; the app warns about them.

## 12. Credits

Dataset: R. Misra, *News Category Dataset* (HuffPost, 2012-2022), Kaggle / arXiv:2209.11429. Built with scikit-learn and Streamlit.
