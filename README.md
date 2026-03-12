# Sentiment Analysis with Explainable AI on Yelp Reviews

Sentiment classification pipeline on the Yelp Reviews dataset using sentiment-aware feature engineering and Explainable AI (XAI) techniques to interpret model predictions and identify key drivers of review sentiment.

---

## Overview

Standard sentiment analysis pipelines rely on raw text features alone. This project incorporates domain-specific sentiment knowledge during preprocessing using statistical methods (PMI, TF-IDF, Flesch Reading Ease, Gunning Fog Index) alongside standard features, improving classification accuracy from a 76% baseline to 83%.

XAI techniques are applied post-training to explain model decisions at both global and instance levels.

---

## Dataset

- **Source:** Yelp Reviews Dataset (JSON)
- **Size used:** 20,000 balanced samples (10K positive, 10K negative)
- **Labels:** Binary — Positive (stars 4-5) vs Negative (stars 1-3)
- **Key features:** review text, user average stars, business stars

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

| Model | Accuracy | F1 | Precision | Recall |
|---|---|---|---|---|
| Baseline (PMI only) | 76% | 79% | 78% | 80% |
| PMI (no model) | 54% | 62% | 46% | 93% |
| XAI (LazyClassifier) | 83% | 86% | 85% | 87% |
| XAI + Hyperparameter Tuning | 83% | 86% | 85% | 87% |

---

## Key Findings

- PMI scores alone cannot classify sentiment but provide meaningful signal when combined with other features
- Sentiment Score and PMI Score are the most influential features per SHAP analysis
- PDP plots show PMI score has a positive influence on prediction confidence beyond a threshold of 200
- Hyperparameter tuning via GridSearchCV did not improve beyond LazyClassifier-selected defaults

---

## Installation

```bash
pip install alibi lazypredict scikit-learn contractions textstat pdpbox==0.2.0 eli5 shap pyforest lime pandas numpy nltk textblob matplotlib seaborn
```

---

## Usage

1. Place `balanced_dataset.csv` in the working directory
2. Open `Model_XAI_Implementation.ipynb` in Google Colab or Jupyter
3. Run cells sequentially from top to bottom

---

## Tech Stack

- **Language:** Python
- **ML:** Scikit-learn, LazyPredict, Random Forest, GridSearchCV
- **XAI:** SHAP, LIME, PDPBox, Alibi, ELI5
- **NLP:** NLTK, TextBlob, TF-IDF
- **Visualization:** Matplotlib, Seaborn
