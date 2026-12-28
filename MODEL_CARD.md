# Model Card — AI-SCAM SMS Spam Classifier

## 1. Model Details
- **Model Identifier:** `tuned_linear_svm_combined` (`CalibratedClassifierCV` with `cv=3` wrapping a `FeatureUnion` of `TfidfVectorizer(ngram_range=(1, 2), min_df=2, strip_accents='unicode', sublinear_tf=True, max_features=40000)` + 9 `MaxAbsScaler`-scaled engineered features and `LinearSVC(C=1.0, class_weight='balanced', random_state=42)`)
- **Framework:** `scikit-learn 1.10.0` (training & runtime version verified on load)
- **Serialization:** Local `joblib` artifact (`backend/ml/artifacts/spam_model.joblib`), generated reproducibly during training/build — never loaded from untrusted external binaries.
- **License / Attribution:** Trained on UCI SMS Spam Collection (Almeida & Hidalgo, 2011; CC BY 4.0, DOI `10.24432/C5CC84`).

---

## 2. Intended Use & Explicit Scope Limitations
- **Primary Intended Use:** Advisory SMS spam signal (`ham` vs `spam`) inside AI-SCAM (`POST /api/analyze` and `POST /api/ml/batch-predict`) alongside AI-SCAM's heuristic pattern engine, zero-visit URL sandbox, OCR, and optional LLM synthesis.
- **Out-of-Scope / Limitations:**
  1. **Not a Universal Fraud Detector:** Predicts similarity to historical **2011 English SMS spam**, not modern Indian UPI QR traps, Telegram task scams, Digital Arrest impersonation, or Hinglish/multilingual WhatsApp fraud.
  2. **Never Overrides Safety Warnings:** A `ham` prediction or low `spam_probability` does **not** prove a message is safe; `sms_prediction` never lowers AI-SCAM's `risk_score`.
  3. **Explainability Scope:** Individual predictions use **additive linear feature weights** from the classifier (`coef_` × feature value), **not SHAP**. They cannot capture sarcasm, unseen slang, or non-linear multi-token interactions.
  4. **Repeated Benchmark Note:** While all tuning, ablations, and OOF threshold selection used strictly the 80% training split, both the original and upgraded models were evaluated against the same 20% UCI holdout (`n = 1,032`); a fresh external SMS corpus is recommended before production reliance.

---

## 3. Dataset & Preprocessing Audit
- **Raw Records:** `5,574` (`SMSSpamCollection`, SHA-256 `7d039a24a6083ed9ef0f806ebad56bbb976e3aeb8de05669173bfdc4996c239d`)
- **Cleaning Removals:** `415` normalized duplicates (`0` missing values, `0` empty rows, `0` conflicting labels)
- **Cleaned Corpus:** `5,159` unique messages (`4,517` ham = `87.56%`, `642` spam = `12.44%`, imbalance ratio `7.04:1`)
- **Stratified Split (`seed=42`):** `4,127` training (`3,613` ham, `514` spam) / `1,032` held-out test (`904` ham, `128` spam)
- **Engineered Features (`9`):** `length`, `word_count`, `avg_word_length`, `digit_count`, `uppercase_count`, `uppercase_ratio`, `exclamation_count`, `has_currency`, `has_url`

---

## 4. Quantitative Evaluation (Held-Out Test Set, n = 1,032)

| Metric | Upgraded Selected (`tuned_linear_svm_combined`) | Original Baseline (`linear_svm` TF-IDF only) | Majority Baseline (`DummyClassifier`) |
| :--- | :---: | :---: | :---: |
| **Accuracy** | **99.22%** (`0.9922`) | 98.84% (`0.9884`) | 87.60% (`0.8760`) |
| **Balanced Accuracy** | **96.88%** (`0.9688`) | 95.98% (`0.9598`) | 50.00% (`0.5000`) |
| **Precision (Spam)** | **100.00%** (`1.0000`) | 98.33% (`0.9833`) | 0.00% |
| **Recall (Spam)** | **93.75%** (`0.9375`) | 92.19% (`0.9219`) | 0.00% |
| **F1-Score (Spam)** | **96.77%** (`0.9677`) | 95.16% (`0.9516`) | 0.00% |
| **ROC-AUC** | **0.9976** | 0.9952 | 0.5000 |
| **PR-AUC (Average Precision)** | **0.9912** | 0.9822 | — |
| **Brier Score** | **0.0066** | 0.0104 | — |
| **Confusion Matrix `[[TN, FP], [FN, TP]]`** | `[[904, 0], [8, 120]]` | `[[902, 2], [10, 118]]` | `[[904, 0], [128, 0]]` |
| **False Positive Rate / False Negative Rate** | **0.00%** / **6.25%** | 0.22% / 7.81% | 0.00% / 100.00% |

- **Error Analysis (Aggregate Only):** `0` False Positives and `8` False Negatives (mean length `125.4` chars, `2.5` digits, `0%` currency/URL — conversational spam messages lacking explicit currency symbols or telecom shortcodes).
- **Single-Message Latency (`n = 500` warmed-up calls):** Mean `15.2 ms`–`17.9 ms` p95 (`65.4 msgs/sec` single-item sequential loop; vectorized batch CSV inference runs significantly faster per row).

---

## 5. Ethical & Privacy Considerations
- No uploaded user messages, OCR text, or batch CSV contents are written to ML training artifacts, `reports/`, or experiment logs.
- Scan history persisted in SQLite (`backend/routes/history.py`) is isolated per browser session via `X-Session-ID`.
