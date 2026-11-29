# emailPhishSpamAnalyzer

A Python desktop application (`tkinter`) for multi-class email classification (`0 = ham`, `1 = phish`, `2 = spam`) and categorical error analysis built with `pandas`, `scikit-learn`, and `numpy`.

## Overview & Key Features

- **Unified 3-Class Label Mapping (`normalizeLabels`):** Standardizes different label formats (`0`/`ham`, `1`/`phish`/`phishing`, `2`/`spam`) into integer target classes (`0`, `1`, `2`) and raises a clear error if unrecognized labels appear.
- **Chunked CSV Processing & Cleaning (`runSpamAnalysis`):** Reads large datasets in chunks (`chunksize=25000`), automatically detects text and label columns, and filters out missing (`NaN`) or empty entries before training.
- **Stratified Classification Pipeline:** Splits data `80/20` using `stratify=y` to preserve class ratios, converts email texts into word count vectors with `CountVectorizer`, and trains a `MultinomialNB` classifier.
- **Per-Category Error Breakdown:** Tracks counts for every `actual -> predicted` misclassification pair (e.g., `ham (0) -> phish (1)`, `ham (0) -> spam (2)`, `spam (2) -> phish (1)`, `spam (2) -> ham (0)`).
- **Trigger Word Dominance Scoring:** Computes log-probability differences (`feature_log_prob_`) relative to `ham` to highlight the top positive words pushing each misclassified email toward its predicted class.
- **Interactive GUI & Markdown Reporting (`SpamAnalyzerApp`):** Lets you load datasets, inspect accuracy and categorical error counts, browse misclassified examples, and export a structured `.md` report (`buildMarkdownReport`).

## Dataset

Validated on a multi-class email dataset containing `text` and `label` columns (`0 = ham`, `1 = phish`, `2 = spam`):

- **Kaggle Dataset:** [The Biggest Spam Ham Phish Email Dataset (300,000+)](https://www.kaggle.com/datasets/akshatsharma2/the-biggest-spam-ham-phish-email-dataset-300000/data)

> Large `.csv` files are excluded from version control via `.gitignore`. Download the dataset locally and load it through **Select CSV & Analyze**.

## Requirements

- **Python 3.8+**
- **Third-party libraries:**
  - `pandas`
  - `scikit-learn`
  - `numpy`
- **Built-in Python modules:** `tkinter`, `pathlib` *(Note: on some Linux distributions, `python3-tk` may need to be installed separately.)*

## Installation & Usage (Terminal)

1. **Clone the repository:**
   ```bash
   git clone [https://github.com/KULLANICI_ADIN/emailPhishSpamAnalyzer.git](https://github.com/xiratyMustackym/emailPhishSpamAnalyzer.git)
   cd emailPhishSpamAnalyzer