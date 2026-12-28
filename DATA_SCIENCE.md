# AI-SCAM | Data Science, Statistical Analysis & ML Experiment Guide

This module adds a reproducible **SMS spam classifier** (UCI SMS Spam Collection, Almeida & Hidalgo 2011, CC BY 4.0, DOI `10.24432/C5CC84`) as a supplementary advisory layer alongside AI-SCAM's heuristic, URL sandbox, OCR, and optional LLM engines.

## Quick Run
```bash
cd backend
python -m pip install -r requirements.txt -r ml/requirements-training.txt
python -m ml.train --save-report
python -m pytest -v --cov=ml --cov=routes.ml --cov=routes.history --cov=routes.analyze --cov-report=term-missing
```

## Key Verified Numbers (`random_seed = 42`)
- **Dataset:** `5,574` raw records → `415` normalized duplicates removed (`0` missing/empty/conflicting) → **`5,159`** unique messages (`4,517` ham = `87.56%`, `642` spam = `12.44%`, imbalance `7.04:1`).
- **Split:** 80:20 stratified — `4,127` training / `1,032` held-out test.
- **Statistical Tests (Training Split):**
  - Message length: median diff `+95.5` chars (95% bootstrap CI `[93.0, 98.5]`, Mann-Whitney `U = 1,616,097`, `p = 5.81e-163`, rank-biserial `r = 0.7405`, Cohen's `d = 1.2339`).
  - Currency indicator: `35.21%` spam vs `0.58%` ham (`Chi² = 1,159.44`, `p = 3.98e-254`, `Phi = 0.530`, Odds Ratio `92.97` [95% CI `58.37, 148.10`]).
  - URL indicator: `19.07%` spam vs `0.25%` ham (`Phi = 0.391`, Odds Ratio `94.34`).
- **Upgraded Selected Model (`tuned_linear_svm_combined`):**
  - 5-fold CV F1 = **`0.9465`** (vs original TF-IDF-only `linear_svm` CV F1 = `0.9405`, majority baseline `0.0000`).
  - Held-out test: Accuracy **`99.22%`**, Balanced Accuracy **`96.88%`**, Precision **`100.00%`**, Recall **`93.75%`**, F1 **`96.77%`**, ROC-AUC **`0.9976`**, PR-AUC **`0.9912`**, Brier Score **`0.0066`**, Confusion Matrix `[[904, 0], [8, 120]]`.

## Privacy, Scope & Governance
- No raw uploaded SMS messages or batch CSV rows are stored in reports, artifacts, or logs.
- Individual explanations use additive linear feature weights (**not SHAP**).
- A `ham` prediction never proves a message is safe from modern WhatsApp, UPI, or phishing fraud.
- See [MODEL_CARD.md](MODEL_CARD.md), [TESTING.md](TESTING.md), [DEPLOYMENT.md](DEPLOYMENT.md), and the executed notebook [notebooks/sms_spam_analysis.ipynb](notebooks/sms_spam_analysis.ipynb).
