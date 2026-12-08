# Data

| File | What it is | In Git? |
|---|---|---|
| `processed_sample.csv` | The **10,000-article working sample** used for all modelling (cleaned, stratified random sample, `random_state=42`). Columns: `headline`, `short_description`, `category` (original label), `label` (harmonised label = target), `text` (headline + description, the model input), `clean_text` (after `TextCleaner`). | yes |
| `raw/News_Category_Dataset_v3.csv` | The original dataset (209,527 articles, ~68 MB). **Not included** - download it (below) and place it here to re-run the notebook or `src/train.py`. | no (`.gitignore`) |

## Source

**News Category Dataset v3** - HuffPost news headlines and short descriptions, 2012-2022, labelled with the website section.

* Download: <https://www.kaggle.com/datasets/rmisra/news-category-dataset>
* Cite: Misra, Rishabh. *News Category Dataset.* arXiv:2209.11429 (2022).
* Licence: see the licence shown on the Kaggle dataset page and respect it before redistributing. This repository only contains a small (10,000-article) derived sample for coursework, with attribution.

## Columns of the original file

| Column | Role in this project |
|---|---|
| `headline` | **input** (text) |
| `short_description` | **input** (text; empty for ~9 % of articles) |
| `category` | **target** (42 labels, harmonised to 33 classes - see notebook section 6.4) |
| `link`, `authors`, `date` | not used (`date` would leak the label because sections were renamed over time) |
