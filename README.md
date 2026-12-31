# Sentiment Analysis with Explainable AI on Yelp Reviews

Sentiment classification pipeline on the Yelp Reviews dataset using sentiment-aware feature engineering and Explainable AI (XAI) techniques to interpret model predictions and identify key drivers of review sentiment.

---

## Overview

Standard sentiment analysis pipelines rely on raw text features alone. This project incorporates domain-specific sentiment knowledge during preprocessing using statistical methods (PMI, TF-IDF, Flesch Reading Ease, Gunning Fog Index) alongside standard features, lifting Random Forest accuracy from a 70% baseline (PMI score plus user and business star ratings) to 80% after GridSearchCV tuning.

XAI techniques are applied post-training to explain model decisions at both global and instance levels.

---

## Dataset

- **Source:** Yelp Reviews Dataset (JSON)
- **Size used:** 20,000 balanced samples (10K positive, 10K negative)
- **Labels:** Binary — Positive (stars 4-5) vs Negative (stars 1-3)
- **Key features:** review text, user average stars, business stars

A pre-built `balanced_dataset.csv` is included in the repo so the notebook can run without the raw 9 GB Yelp JSON files.

---

## Features Engineered

| Feature | Description |
|---|---|
| PMI Score | Pointwise Mutual Information against a sentiment seed word list |
| TF-IDF Score | Average TF-IDF weight across review tokens |
| Sentiment Score | TextBlob polarity score |
| Flesch Reading Ease | Readability score based on sentence and syllable length |
| Gunning Fog Index | Grade-level readability estimate |

---

## Methodology

### 1. Preprocessing
- HTML tag and URL removal
- Non-alphabetical character removal
- Stopword removal via NLTK
- Contraction expansion

### 2. PMI Calculation
- Seed word lists defined for positive and negative polarity
- Co-occurrence matrix built from tokenized reviews
- PMI scores computed per review as sentiment signal

### 3. Model Selection
- LazyClassifier used to benchmark multiple classifiers
- Random Forest selected as best performing model
- GridSearchCV used for hyperparameter tuning

### 4. XAI Techniques Applied
- **SHAP** — global feature importance and instance-level force plots
- **LIME** — local instance explanations
- **PDP (Partial Dependence Plots)** — feature effect on predictions
- **Anchor Explanations** — rule-based instance explanations via Alibi
- **Permutation Importance** — feature contribution ranking via ELI5

---

## Results

| Model | Accuracy | F1 (macro) |
|---|---|---|
| PMI rule-based (no model) | 52% | 51% |
| Random Forest baseline (PMI score, user and business star ratings) | 70% | 70% |
| Random Forest with engineered features | 79% | 79% |
| Random Forest + GridSearchCV | **80%** | **80%** |

Best hyperparameters: `n_estimators=100, max_depth=10, min_samples_split=2, min_samples_leaf=2`

---

## Key Findings

- PMI is a weak signal: 52% accuracy as a rule-based classifier, and the smallest average SHAP impact of the seven features
- Sentiment Score is the most influential feature per SHAP analysis (mean absolute SHAP 0.180), followed by the reviewer's average star rating (0.112) and the business's star rating (0.095)
- PDP plots show the PMI score has a positive influence on prediction confidence beyond a threshold
- Hyperparameter tuning via GridSearchCV gave a small (~1%) lift over default settings

---

## Quick Start

### 1. Clone the repo
```bash
git clone https://github.com/ruhinpatel/yelp-sentiment-xai.git
cd yelp-sentiment-xai
```

### 2. Create a virtual environment (Python 3.12)
```bash
python -m venv venv
# Windows
venv\Scripts\activate
# macOS / Linux
source venv/bin/activate
```

### 3. Install dependencies
```bash
pip install jupyter notebook ipykernel
pip install pandas numpy scikit-learn matplotlib seaborn
pip install nltk textblob contractions textstat
pip install alibi lazypredict eli5 shap lime
# pdpbox 0.2.0 is incompatible with Python 3.12, install 0.3.0 from GitHub:
pip install git+https://github.com/SauceCat/PDPbox.git
```

### 4. Download NLTK resources
```bash
python -c "import nltk; [nltk.download(p) for p in ['punkt','punkt_tab','stopwords','wordnet','averaged_perceptron_tagger','averaged_perceptron_tagger_eng','omw-1.4','vader_lexicon']]"
```

### 5. Open and run the notebook
```bash
jupyter notebook Model_XAI_Implementation.ipynb
```
Run cells from top to bottom. Full execution takes ~15-25 minutes (LazyClassifier and GridSearchCV are the slow parts).

---

## Tech Stack

- **Language:** Python 3.12
- **ML:** Scikit-learn, LazyPredict, Random Forest, GridSearchCV
- **XAI:** SHAP, LIME, PDPBox, Alibi, ELI5
- **NLP:** NLTK, TextBlob, TF-IDF
- **Visualization:** Matplotlib, Seaborn

---

## Notes on Compatibility

The notebook has been validated end-to-end on Python 3.12 with the latest versions of pandas (2.x), scikit-learn (1.5+), SHAP (0.49+), and PDPbox (0.3.0 from GitHub). Several API migrations from the original Python 3.9 / pandas 1.x version are baked in:

- `corr(numeric_only=True)` for pandas 2.x
- `pd.MultiIndex(codes=...)` instead of deprecated `labels=`
- PDPbox `PDPIsolate` / `PDPInteract` classes (replacing `pdp_isolate` / `pdp_interact`)
- SHAP 3D `shap_values[:, :, class_index]` indexing
- LIME's `IPython.core.display` import patched at install time (see `venv/Lib/site-packages/lime/explanation.py`)
