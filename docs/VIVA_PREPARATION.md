# Viva preparation guide

Everything below is about **your** project. The numbers are the real ones from the notebook (section numbers in brackets tell you where to show the code). Read Part 1 and 2 first, then practise Part 4 out loud.

---

## Part 1: The project in one minute

> "My project predicts which **section** of the HuffPost website a news story belongs to, using only its **headline and short description**. It is a **multiclass** problem with **33 classes**. I cleaned the dataset, took **exactly 10,000 random articles**, turned the text into **TF-IDF** numbers, tuned three models with **GridSearchCV and stratified 5-fold cross-validation**, calibrated them so they give honest probabilities, and picked the best by **cross-validated macro-F1**. The final model, a **calibrated linear SVM**, reaches **59.3 % accuracy and 0.45 macro-F1** on 2,000 untouched test articles. It is saved with joblib and served by a **Streamlit app** that shows the predicted section, a confidence score and the top-5 sections."

## Part 2: Numbers to remember

| Item | Value |
|---|---|
| Dataset | News Category Dataset v3, HuffPost 2012-2022, **209,527** articles, 42 labels |
| After cleaning / classes | **209,020** valid articles, **33 classes** (9 renamed labels merged) |
| Instances used | **10,000** (stratified random, `random_state=42`) |
| Train / test | **8,000 / 2,000** (stratified 80/20) |
| Cross-validation | `StratifiedKFold(5, shuffle=True, random_state=42)` on the training set |
| Features | TF-IDF words (1-2-grams) + characters (3-5-grams) = **76,839** |
| Best settings | SVM `C = 0.1`, 1-2-grams · SGD `alpha = 2.4e-4` · Complement NB `alpha = 0.1` |
| CV macro-F1 (raw / calibrated) | SVM 0.453 / **0.439** · SGD 0.451 / 0.427 · Complement NB 0.375 / 0.355 |
| **Final model** | **Linear SVM + sigmoid calibration** |
| Test accuracy | **0.593** |
| Test macro precision / recall / F1 | 0.494 / 0.429 / **0.450** |
| Test weighted F1 | 0.578 |
| Top-3 accuracy | 0.802 |
| Chance / majority baseline | 3 % / 17 % accuracy |
| Confidence ≥ 80 % | right 97.5 % of the time (118 test articles) |
| Tests | 32 automated tests pass |

---

## Part 3: The ideas, explained simply

**What problem does it solve?** Editors file each story under a section. The model learns from 8,000 examples how headlines of each section tend to look and then predicts the section of new stories.

**What does the dataset contain?** One row per article: `headline`, `short_description`, `category` (the section), plus `link`, `authors` and `date` which I do not use (`date` would leak the answer because sections were renamed over time).

**Input and output.** Input: `headline + ". " + short_description` as one text. Output: one of 33 sections plus a probability for each section.

**Why this cleaning?** The headlines are already clean English, so I only remove real noise: curly quotes → plain quotes, HTML and URLs, extra whitespace (the class `TextCleaner`). I keep words, numbers and stop-words and *tested* whether stop-word removal and stemming help instead of assuming it.

**Why TF-IDF?** Computers need numbers. TF-IDF gives every word a weight: high if the word is frequent in this article but rare overall (so *"senate"* matters more than *"the"*). It is fast, needs no pre-trained model, and gives a small file that is easy to deploy. I add **character n-grams** so that *vote / voters / voting* look related.

**Why these models?** Complement Naive Bayes (fast, designed for text with unequal classes), logistic regression (a classic that outputs probabilities; trained with SGD because it is fast on 76,839 features), and a linear SVM (usually the strongest classical model for sparse text). Decision trees and k-NN are slow and weak on tens of thousands of sparse features.

**How does GridSearchCV work in my code?** For each model I list the values to try (`n-gram range` × `alpha` or `C`: 8 combinations). For every combination it does 5-fold cross-validation on the training data and averages the macro-F1. The best combination is then re-fitted on all 8,000 training articles. That is 8 × 5 = 40 fits per model, with the TF-IDF re-fitted inside every fold.

**What does StratifiedKFold do?** It cuts the training data into 5 folds that each keep the class proportions. This matters because my smallest class (`EDUCATION`) has only 39 training articles: ordinary random folds could leave a fold with almost none.

**Why a train-test split, and how did I prevent data leakage?** The test set (2,000 articles) imitates "new, unseen stories", so it gives an honest score. *Leakage* means information from the test set sneaking into training. I prevented it by: splitting first; fitting TF-IDF only inside the pipeline on training folds; doing all tuning and model selection with cross-validation on the training set only; touching the test set only for the final evaluation.

**The metrics.** *Accuracy*: share of correct predictions. *Precision* (for a class): of the articles I called that class, how many really are. *Recall*: of the articles that really are that class, how many I found. *F1*: the harmonic mean of precision and recall. *Macro* average = every class counts equally; *weighted* = by class size. *Confusion matrix*: rows = true section, columns = predicted section; the diagonal is correct.

**Why the final model?** Rule fixed in advance: the **calibrated** model with the highest cross-validated macro-F1. The test set only confirms.

**How do the saved model and vectorizer work together?** `model_pipeline.joblib` contains the whole chain `TextCleaner → TF-IDF → calibrated SVM`. The vectorizer turns text into a 76,839-number vector; the classifier turns that vector into probabilities. I also saved both parts separately (`tfidf_vectorizer.joblib`, `classifier.joblib`) and tested that they give the same answers as the pipeline.

**How does the Streamlit app predict?** The text box → `validate_text` (rejects empty or word-free input) → `pipeline.predict_proba([text])` → sort the 33 probabilities → show the top section as a stamp, its probability as confidence, and a top-5 chart. The model is loaded once from `artifacts/`; nothing is trained when the app starts.

**How does deployment work?** The project lives in a GitHub repository. Streamlit Community Cloud pulls the repository, installs the packages in `requirements.txt`, runs `app.py`, and gives a public link. Every `git push` redeploys.

---

## Part 4: Likely questions and answers

**1. What problem does your project solve?**
It predicts which of 33 website sections a news story belongs to from its headline and description, and offers this as a web app with a confidence score.

**2. Why is it multiclass, and how many classes are there?**
The model must choose one of **33** sections, not yes/no. The course requires at least three classes and forbids binary problems; 33 is far above that.

**3. What are the input and the output?**
Input: the text `headline + short_description`. Output: the predicted section and the probability of every section.

**4. Why did you combine headline and description?**
I tested it (notebook 13.1, cross-validated macro-F1): headline only 0.336, description only 0.226, both together 0.402. The description adds a lot of information.

**5. What data-quality problems did you find and what did you do?**
Missing: 6 headlines, 19,712 descriptions (9.4 %), 37,418 authors; 5 rows without any text; 13 exact duplicate rows, 489 duplicate headline-description pairs and 14 texts filed under different sections. I removed 8 unusable rows, 29 conflicting rows and 470 exact duplicates (0.24 % of the file) and **kept** articles without a description because the headline is still informative. (Notebook sections 6 and 7.)

**6. Why did you merge 9 labels? Is that legitimate?**
Nine older section labels (for example `HEALTHY LIVING`, `TASTE`, `WORLDPOST`) stop appearing in 2017 to early 2018 while a similar label continues, and their TF-IDF similarity is at least 0.50. Left separate, the model would have to guess the *year* rather than the topic. It is not blind: `COLLEGE`/`EDUCATION` (similarity 0.43) was tested and **not** merged. It is also reversible: `MERGE_LEGACY_LABELS = False` runs everything with 42 labels. (Section 6.4.)

**7. Why remove articles with the same text but different labels?**
No text-only model can be right for both; and the two copies could land in training and test with opposite answers. It was only 29 rows, and I investigated them (section 6.2) before removing them.

**8. How did you get exactly 10,000 instances, and why stratified?**
After cleaning, `train_test_split(clean_df, train_size=10000, stratify=label, random_state=42)` takes exactly 10,000 rows. Stratified means every class keeps its share (largest deviation 0.00 percentage points) so no small class disappears; the seed makes it reproducible. The notebook asserts `len(sample) == 10000`. (Section 9.)

**9. What preprocessing did you use, and why not stemming?**
`TextCleaner` (quotes, HTML, URLs, whitespace). Stop-word removal improved macro-F1 by +0.013, so I kept it. Stemming gave +0.021 on word features, but character n-grams give a bigger gain without adding the NLTK library to the app, so I did not use it. (Section 13.1.)

**10. What is TF-IDF and why words *and* characters?**
Term frequency × inverse document frequency: a word is important if it is frequent in the article but rare in the corpus. Words capture topic vocabulary; character 3-5-grams cope with word endings and rare words. Cross-validated macro-F1: words 0.415, characters 0.443, both **0.450**. (Section 13.3.)

**11. Why these models and not decision trees or BERT?**
Linear models are the standard strong choice for sparse TF-IDF text and are fast and small. Trees overfit and are slow on tens of thousands of sparse features. A transformer would need much more computing and a much bigger deployment; it is a good future improvement.

**12. How does GridSearchCV work here?**
8 parameter combinations per model × 5 folds = 40 fits; the combination with the best mean macro-F1 wins and is re-fitted on all training data. The vectorizer is inside the pipeline, so it is re-fitted in every fold. (Section 16.)

**13. What is StratifiedKFold and why use it?**
It makes 5 folds with the same class proportions in each. My smallest class has only 39 training articles, so plain folds could be badly unbalanced.

**14. What is data leakage and how did you avoid it?**
Leakage = test information influencing training. I split first, fitted TF-IDF only inside the training folds, tuned and selected only with cross-validation on the training set, and used the test set once at the end. (Section 12.)

**15. Why is macro-F1 your main metric, and what do accuracy, precision and recall mean?**
Classes are very unequal (`POLITICS` 1,702 vs `EDUCATION` 49 in the sample), so accuracy can look fine while small classes are ignored; macro-F1 gives every class the same weight. Example: for `SPORTS`, precision 0.44 means 44 % of the articles I called sports really are sports; recall 0.39 means I found 39 % of the real sports articles.

**16. How do you read the confusion matrix and what is confused?**
Rows are true sections, columns predicted ones; the diagonal is correct. The biggest confusions are between neighbouring sections: `POLITICS` → `WORLD NEWS` (26) and back (17), `PARENTING` → `WELLNESS` (18), `MEDIA` → `POLITICS` (13). Those stories genuinely overlap. (Section 20.)

**17. Why is the accuracy "only" 59 %? Is that good?**
There are 33 classes: guessing gives about 3 %, always predicting `POLITICS` 17 %. Sections overlap, so the label is partly an editorial choice, and I used only 10,000 articles. The correct section is among the top 3 predictions for 80 % of the articles.

**18. Why did you calibrate the probabilities, and what is calibration?**
The app shows confidence, so it must be honest. The SVM has no probabilities, and the raw probabilities of the others were far off (average top probability 0.26 and 0.14 while they were right about 58 % of the time). `CalibratedClassifierCV` (sigmoid, 5-fold) learns how to turn scores into real probabilities. Check: on the test set, predictions with at least 80 % confidence were right 97.5 % of the time. (Sections 16.4 and 19.)

**19. How did you choose the final model, and why not by test score?**
Rule fixed in advance: highest cross-validated macro-F1 among the calibrated models: SVM 0.439, SGD 0.427, Naive Bayes 0.355. Choosing by test score would use the test set for selection and make the final result optimistic. The test set agreed: calibrated SVM 0.450 vs 0.448 for the calibrated SGD model (a tie within noise). (Section 18.)

**20. The raw SVM scored higher in cross-validation. Why deploy the calibrated one?**
The raw SVM cannot give honest probabilities, and the app needs them. The calibrated SVM is a different model; I scored it fairly with the same cross-validation. Calibration costs about 1.3 points of cross-validated macro-F1 but raises test accuracy from 0.566 to 0.593.

**21. What did you save and how do the parts work together?**
`model_pipeline.joblib` (TextCleaner → TF-IDF → calibrated SVM), plus the vectorizer and classifier separately, label mapping, metadata and metrics as JSON. I load them in a **new Python process** and check that predictions match. (Sections 22 and 23.)

**22. How does the Streamlit app make a prediction?**
It validates the text, calls `pipeline.predict_proba` on the raw text, sorts the 33 probabilities and displays the top section, its confidence and a top-5 chart. All logic is in `src/predict.py`, shared with the tests.

**23. How do you know training and prediction preprocess text identically?**
`TextCleaner` is the first step of the saved pipeline, so the app runs the same code. A test feeds messy text and its pre-cleaned version and asserts identical probabilities.

**24. How does deployment on Streamlit Community Cloud work?**
GitHub repository → <https://share.streamlit.io> → choose repository, branch `main` and `app.py` → it installs the pinned `requirements.txt` on Python 3.12 → public URL. The model file is in the repository (about 16 MB) and is loaded once with `st.cache_resource`.

**25. What are the limitations and what would you improve?**
Three small sections (`FIFTY`, `LATINO VOICES`, `U.S. NEWS`) are never predicted after calibration; sections overlap; only 10,000 English HuffPost articles; short texts are less reliable. Improvements: more data for small sections, pre-trained embeddings or a transformer, merging or redefining overlapping sections.

**26. (Bonus) Why does the model fail on "Lakers beat Celtics in overtime thriller..."?**
`SPORTS` is only about 2.5 % of the data and its F1 is 0.41; names like *Lakers* are rare in 8,000 training articles. The notebook shows this honestly (10 of 11 hand-written headlines are right; section 23).

**27. (Bonus) What does `random_state=42` do?**
It fixes every random choice (sampling, splits, folds, model initialisation) so anyone gets the same numbers. I verified it: `python -m src.train --refit-from-metadata` reproduces the saved test metrics exactly.

**28. (Bonus) SVM versus logistic regression?**
Both are linear classifiers. The SVM maximises the margin between classes (hinge loss); logistic regression models probabilities (log-loss). Here they performed almost the same (CV macro-F1 0.453 vs 0.451).

---

## Part 5: Live demo script (2-3 minutes)

1. Show the app, click **Politics**: stamp *POLITICS*, about 82 % confidence, top-5 chart.
2. Click **Ambiguous**: lower confidence (about 32 %) and several runner-ups; say: *"the model is honest when unsure."*
3. Type your own headline with one description sentence.
4. Press **Classify** with an empty box: friendly warning. Type `12345 !!!`: warning.
5. Open the sidebar: accuracy 59.3 %, macro-F1 0.45, top-3 80 %.
6. Show the notebook sections: 6 (data quality), 9 (exactly 10,000), 16 (GridSearchCV), 20 (confusion matrix), 23 (loading the saved model in a fresh process).

## Part 6: If the examiner asks you to change something

| Request | What to change |
|---|---|
| Use all 42 original labels | Notebook section 3: `MERGE_LEGACY_LABELS = False`, then *Run All* |
| Different test size | `TEST_SIZE` in section 3 |
| Different random seed | `SEED` in section 3 |
| Faster smoke test | environment variable `NLP_QUICK_RUN=1` (tiny grids, 3 folds) |
| Another model | add it to `CANDIDATES` and `PARAM_GRIDS` (section 15) |
| Rebuild the model without tuning | `python -m src.train --refit-from-metadata` |

## Part 7: Honest points to be ready for

* The best models are statistically tied on macro-F1; the pre-defined cross-validation rule decided. Say so openly.
* Calibration trades a little macro-F1 for trustworthy probabilities and higher accuracy.
* The deployed link and the GitHub link are yours to add; the instructor must approve the dataset and topic.
