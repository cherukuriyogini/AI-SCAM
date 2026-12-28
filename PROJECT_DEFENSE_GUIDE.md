# Project Defense & Viva Preparation Guide — AI-SCAM

Welcome! This guide explains every Data Science, Machine Learning, Backend, and System Design concept used in **AI-SCAM** in simple, clear language, tied directly to the actual files and functions in your repository so you can defend your work confidently in placement interviews and Kalvium project evaluations.

---

## Part 1: Core Concepts Explained Simply

### 1. Python
Python is the primary language powering both our Data Science pipeline (`backend/ml/train.py`) and FastAPI backend (`backend/main.py`). We use Python 3.13 because it has mature ecosystems for data manipulation, statistical learning, and web APIs.

### 2. Pandas and NumPy
- **Pandas** works with tabular data (`DataFrame` and `Series`). In `load_clean()` inside `backend/ml/train.py`, Pandas loads the raw messages, checks missing values (`df.isna()`), strips whitespace, removes duplicates, and computes grouped EDA statistics (`groupby('label')`).
- **NumPy** handles fast numerical arrays and math (`np.mean`, `np.median`, `np.percentile`, `np.argsort`) when calculating cross-validation scores, word count sums, and inference latency percentiles.

### 3. Data Cleaning
Real-world datasets are noisy. In `load_clean()` (`backend/ml/train.py`), we:
1. Parse tab-separated `ham` and `spam` records while preserving multi-line SMS text.
2. Detect missing/null values and strip empty or whitespace-only rows.
3. Normalize text using `casefold()` and whitespace collapsing (`\s+ -> ' '`) to detect hidden duplicates.
4. Remove conflicting labels (same text labeled both `ham` and `spam`) and remove **415 duplicate rows**, shrinking **5,574** raw records to **5,159** clean unique records.
*Why?* Duplicates across train and test splits cause **data leakage** and artificially inflate test accuracy!

### 4. Exploratory Data Analysis (EDA) & Data Visualization
EDA means inspecting data properties *before* modeling. Using Matplotlib and Seaborn inside `_generate_eda_charts()` and `run_experiment()` (strictly on the **80% training split** of `4,127` messages):
- **Class Distribution (`class_distribution.png`):** Shows `87.56%` ham vs `12.44%` spam.
- **Message Lengths & Word Counts (`message_lengths.png`):** Spam has a median of `148.5` characters vs `53.0` for ham.
- **Top Words (`top_words.png`):** Spam frequently uses `"free"`, `"txt"`, `"claim"`, `"prize"`, `"cash"`, `"www"`.
- **Feature Correlation Heatmap (`feature_correlation.png`):** Shows how numerical features correlate with spam (`digit_count` has `r = 0.832`).

### 5. Natural Language Processing (NLP) & TF-IDF
Computers cannot directly multiply raw English words—we convert text into numbers using **TF-IDF (Term Frequency – Inverse Document Frequency)** in `TfidfVectorizer(ngram_range=(1, 2), min_df=2, strip_accents='unicode', sublinear_tf=True, max_features=40000)`:
- **TF (Term Frequency):** How often a word or 2-word phrase (`ngram_range=(1, 2)`) appears in a message (with `sublinear_tf=True` applying `1 + log(tf)` dampening).
- **IDF (Inverse Document Frequency):** Down-weights common words that appear everywhere and boosts rare, informative words like `"claim"` or `"prize"`.
- `min_df=2` ignores typos/one-off tokens appearing in fewer than 2 training messages, leaving **10,075** features.

### 6. Feature Engineering
Beyond TF-IDF n-grams, `extract_text_features()` (`backend/ml/train.py`) engineers **9 interpretable features**: `length`, `word_count`, `avg_word_length`, `digit_count`, `uppercase_count`, `uppercase_ratio`, `exclamation_count`, `has_currency`, and `has_url`. These quantify structural spam signals during EDA and correlation analysis.

### 7. Classification & The Three Trained Models
Our task is **binary classification**: predicting `ham (0)` or `spam (1)`. In `backend/ml/train.py`, we run two transparent stages on the **80% training split** (`n = 4,127`) using **5-fold stratified CV**:
1. **Original Baseline Stage (`model_candidates()`):**
   - `DummyClassifier(strategy='most_frequent')`: `0.0000` CV F1 (`87.60%` test accuracy — exposes the class-imbalance accuracy paradox).
   - `MultinomialNB(alpha=0.5)`: `0.8831` CV F1 (`1.0000` precision, `0.7917` recall).
   - `LogisticRegression(class_weight='balanced')`: `0.9330` CV F1.
   - `CalibratedClassifierCV(LinearSVC(class_weight='balanced'), cv=3)`: `0.9405` CV F1 (**original winner**, test F1 `0.9516`).
2. **Upgraded Experiment Stage (`_run_upgraded_experiments()`):**
   - Nested preprocessing (`FeatureUnion` of TF-IDF `(1, 2)` n-grams + 9 `MaxAbsScaler`-scaled engineered features) **inside** `CalibratedClassifierCV(cv=3)` so vocabulary/scaling never leak across calibration folds.
   - Hyperparameter tuning via `GridSearchCV`, feature ablation (`TF-IDF only` vs `numerical only` vs `combined`), class weighting comparison (`balanced` vs unweighted), and out-of-fold threshold tuning.
   - **Selected Production Model (`tuned_linear_svm_combined`):** `0.9465` mean CV F1, **`0.9677` held-out test F1**, `99.22%` accuracy, `96.88%` balanced accuracy, `100.00%` precision, `93.75%` recall, `0.9976` ROC-AUC, `0.9912` PR-AUC, `0.0066` Brier score (`0` FP, `8` FN).

### 8. Train-Test Splitting & Cross-Validation
- **80:20 Stratified Train-Test Split (`train_test_split(..., stratify=df.target, random_state=42)`):** Keeps the exact ~12.44% spam ratio in both `4,127` training and `1,032` held-out test sets. The test set is touched **only once** at the very end.
- **5-Fold Stratified Cross-Validation (`StratifiedKFold(n_splits=5)`):** Splits the training set into 5 folds, trains on 4 folds, validates on the 5th, and repeats 5 times. Averaging F1 across 5 folds gives a reliable estimate of generalization without peeking at the holdout set.

### 9. Data Leakage & Overfitting
- **Data Leakage:** When test information accidentally leaks into training (e.g., fitting `TfidfVectorizer` on the whole dataset before splitting, or keeping duplicates across train and test). We prevent both by removing normalized duplicates first, splitting 80:20 before EDA, and putting `TfidfVectorizer` inside a `scikit-learn` **`Pipeline`** so vocabulary and IDF weights are learned *strictly* inside each CV training fold.
- **Overfitting:** Memorizing training noise so performance drops on unseen data. We prevent overfitting via `min_df=2`, L2 regularization in `LinearSVC`/`LogisticRegression`, 5-fold CV validation, and final held-out testing.

### 10. Class Imbalance
In our cleaned dataset, **87.56%** of messages are `ham` and only **12.44%** are `spam` (`7.04:1` ratio). If a model blindly predicts `ham` for everything, it still gets **87.60% accuracy** on the test set—yet catches **0% of spam**! That's why accuracy alone is misleading and we optimize **F1-score**.

### 11. Evaluation Metrics & Confusion Matrix
On the untouched `1,032` test messages (`tuned_linear_svm_combined`):
- **Confusion Matrix (`[[904, 0], [8, 120]]`):**
  - **True Negatives (TN = 904):** Ham correctly predicted as ham.
  - **False Positives (FP = 0):** Zero legitimate messages wrongly flagged as spam (**False Positive Rate = `0.00%`**).
  - **False Negatives (FN = 8):** Spam missed and labeled ham (**False Negative Rate = `8 / 128 = 6.25%`**).
  - **True Positives (TP = 120):** Spam correctly caught.
- **Accuracy (`99.22%`):** `(TP + TN) / Total = (120 + 904) / 1032`.
- **Balanced Accuracy (`96.88%`):** Average of recall on each class (`(1.0 + 0.9375) / 2`).
- **Precision (`100.00%`):** `TP / (TP + FP) = 120 / 120`.
- **Recall (`93.75%`):** `TP / (TP + FN) = 120 / 128`.
- **F1-Score (`96.77%`):** Harmonic mean of Precision and Recall: `2 * (P * R) / (P + R)`.
- **ROC-AUC (`0.9976`), PR-AUC (`0.9912`), Brier Score (`0.0066`).**

### 12. Model Deployment & FastAPI Integration
- `train.py` serializes the winning `Pipeline` with `joblib.dump()` to `backend/ml/artifacts/spam_model.joblib` and saves aggregate metrics to `backend/ml/reports/experiment_summary.json`.
- `backend/ml/inference.py` loads the model once in memory using `@lru_cache(maxsize=1)` (`load_model()`), verifies `sklearn.__version__` compatibility, runs `predict_sms()` in a threadpool from `POST /api/analyze`, and extracts `top_signals` (highest-weight contributing TF-IDF n-grams present in the user's input).
- `backend/routes/ml.py` exposes `/api/ml/metadata`, `/api/ml/dataset-stats`, and `/api/ml/experiments` for the React **Data Science Dashboard**.

### 13. Machine Learning vs. Generative AI (and Heuristics)
Why use all three in AI-SCAM?
- **Heuristic Rules (`scam_detector.py`):** Deterministic, zero latency, zero training data needed, extracts exact Indian fraud patterns (e.g., UPI PIN traps, Aadhaar/PAN, Digital Arrest, `.xyz` URLs).
- **Supervised ML (`inference.py`):** Learns statistical n-gram patterns from thousands of real labeled SMS messages, runs in **2.72 ms** locally at zero API cost, and handles general SMS spam phrasing well—but is limited to its 2011 English SMS domain.
- **Generative AI (`ai_service.py`):** Understands nuanced context and produces human-readable summaries when an API key is configured, at higher latency (hundreds of ms to seconds) and external API cost.
- **Trade-off:** Keeping the ML prediction **advisory** (separate card, never lowering `risk_score`) ensures a `ham` ML prediction on a modern UPI/WhatsApp scam never hides a high-risk heuristic alert!

### 14. Scalability & Failure Handling
- **Caching & Non-blocking Execution:** `@lru_cache(maxsize=1)` prevents reloading the model from disk on every request; `run_in_threadpool(predict_sms, input_text)` keeps FastAPI's async event loop responsive.
- **Graceful Degradation:** If `spam_model.joblib` is missing or has a scikit-learn version mismatch, `predict_sms()` logs the error and returns `None`—so `/api/analyze` never crashes and heuristic + URL + LLM analysis continue seamlessly.
- **Input Validation:** `backend/routes/analyze.py` validates `input_type`, rejects empty inputs (`400`), and caps text at `50,000` characters (`predict_sms()` truncates at `20,000` chars).

---

## Part 2: Viva Questions & Answers (Referencing Actual Project Code)

**Q1: How did you ensure there was no data leakage in your ML pipeline?**  
**A:** Three safeguards in `backend/ml/train.py`: (1) `load_clean()` normalizes case/whitespace and removes all `415` duplicates before splitting so identical messages cannot appear in both train and test sets; (2) `run_experiment()` performs the 80:20 `train_test_split` *before* computing EDA summaries, word frequencies, or charts; (3) `model_candidates()` wraps `TfidfVectorizer` inside a `scikit-learn` `Pipeline`, so `cross_validate()` fits TF-IDF strictly on the 4 training folds of each CV iteration.

**Q2: Why did you choose `CalibratedClassifierCV(LinearSVC)` instead of using `DummyClassifier` or `Naive Bayes`?**  
**A:** In 5-fold CV inside `run_experiment()`, `DummyClassifier` achieved 87.55% accuracy but `0.0000` spam F1 because of class imbalance. `MultinomialNB` had `1.0000` precision but missed ~21% of spam (`0.7917` recall, `0.8831` F1). `LinearSVC` achieved the highest mean CV F1 (`0.9393`), and wrapping it with `CalibratedClassifierCV(cv=3)` provides calibrated `predict_proba()` scores for our UI while achieving `94.07%` F1 on the held-out test set.

**Q3: What happens if the `.joblib` model file is deleted or fails to load in production?**  
**A:** In `backend/ml/inference.py`, `predict_sms()` checks `MODEL_PATH.is_file()` and wraps `load_model()` in a `try/except` block returning `None` on failure. In `backend/routes/analyze.py`, `sms_prediction` is optional (`Optional[SmsPrediction] = None` in `backend/models/schemas.py`), so the core heuristic, URL, and LLM engines continue working normally—verified by `test_missing_model_fallback_in_api` in `backend/tests/test_api_integration.py`.

**Q4: Why didn't you replace your heuristic scam score with the ML spam probability?**  
**A:** Because our ML model is trained on the 2011 English UCI SMS Spam Collection (`ham` vs `spam`), whereas AI-SCAM investigates modern Indian cyber fraud like Fake Job fees, UPI QR traps, and Digital Arrest scams. A modern WhatsApp scam might look `ham` to a 2011 SMS model. Keeping `sms_prediction` as an advisory signal in `ResultDashboard.jsx` adds statistical evidence without ever weakening existing security detections.

**Q5: How does your app explain *why* the ML model predicted spam or ham?**  
**A:** In `backend/ml/inference.py`, `_extract_top_signals()` transforms the input with `pipeline.named_steps['tfidf']`, multiplies each non-zero TF-IDF feature value by the classifier's learned feature weights (`coef_` averaged across calibrated classifiers), and surfaces the top contributing n-grams (`top_signals`) alongside a plain-English `explanation` in `ResultDashboard.jsx`.

**Q6: How did you measure inference latency, and is it fast enough for real-time API usage?**  
**A:** `_measure_inference_latency()` in `backend/ml/train.py` warms up the pipeline with 5 predictions and times 500 sequential single-message `predict_proba()` calls using `time.perf_counter()`. It measured **2.72 ms** mean latency (**2.24 ms** median, **4.46 ms** p95, **367 msgs/sec**), which adds negligible overhead to FastAPI's `/api/analyze` endpoint.
