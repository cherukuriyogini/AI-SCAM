# Data Science & Machine Learning Resume Evidence — AI-SCAM

**Candidate:** Cherukuri Yogini  
**Program:** B.Tech Computer Science (Software Product Engineering), Kalasalingam Academy of Research and Education (Kalvium)  
**Project:** AI-SCAM (ScamInvestigation AI) — Hybrid Cybersecurity, Data Science, ML & Generative AI Platform  

---

## 🔗 Verified Project Links

- **GitHub Repository:** https://github.com/cherukuriyogini/AI-SCAM
- **Executed Jupyter Notebook:** [notebooks/sms_spam_analysis.ipynb](https://github.com/cherukuriyogini/AI-SCAM/blob/feature/data-science-ml/notebooks/sms_spam_analysis.ipynb)
- **Live Web Application:** https://ai-scam-nu.vercel.app/

---

## 📊 Verified Experimental Metrics (Zero Fabrication)

All figures below were measured directly from `reports/metrics.json`, `reports/eda_summary.csv`, `reports/cv_results.csv`, and `notebooks/sms_spam_analysis.ipynb` using `random_seed = 42`.

| Metric / Attribute | Measured Value |
| :--- | :--- |
| **Dataset Source** | UCI SMS Spam Collection (Almeida & Hidalgo, 2011; DOI `10.24432/C5CC84`) |
| **Raw Dataset Size** | **5,574** labelled SMS messages |
| **Cleaning Removals** | **415** duplicates removed (case/whitespace normalized); **0** missing values; **0** conflicting labels; **0** empty rows |
| **Cleaned Dataset Size** | **5,159** unique messages (**4,517 ham = 87.56%**, **642 spam = 12.44%**, imbalance ratio **7.04:1**) |
| **Engineered & Vector Features** | **9** engineered lexical/structural features (`length`, `word_count`, `avg_word_length`, `digit_count`, `uppercase_count`, `uppercase_ratio`, `exclamation_count`, `has_currency`, `has_url`) + **10,075** TF-IDF unigram/bigram features (`ngram_range=(1, 2)`, `min_df=2`) |
| **Train / Test Split** | 80:20 stratified split — **4,127** training (`3,613` ham, `514` spam) / **1,032** untouched holdout (`904` ham, `128` spam) |
| **Models Trained & Compared** | **4** pipelines (**3** ML classifiers: Calibrated Linear SVM, Logistic Regression, Multinomial Naive Bayes + **1** Majority-Class `DummyClassifier` baseline) |
| **Cross-Validation Methodology** | **5-fold Stratified Cross-Validation** (`StratifiedKFold`, `shuffle=True`, `random_state=42`); TF-IDF fitted strictly inside each fold; selected on mean CV spam F1-score |
| **Selected Model** | **Calibrated Linear SVM** (`CalibratedClassifierCV(LinearSVC(class_weight='balanced', random_state=42), cv=3)`) |
| **5-Fold CV Performance (Winner)** | Mean F1 = **0.9393** (std `0.0164`), Precision = **0.9595**, Recall = **0.9202**, Accuracy = **0.9852** |
| **Held-Out Test Accuracy** | **98.55%** (`0.9855`) vs Majority Baseline **87.60%** (`0.8760`) |
| **Held-Out Test Precision** | **95.20%** (`0.9520`) vs Majority Baseline **0.00%** |
| **Held-Out Test Recall** | **92.97%** (`0.9297`) vs Majority Baseline **0.00%** |
| **Held-Out Test F1-Score** | **94.07%** (`0.9407`) vs Majority Baseline **0.00%** |
| **Held-Out PR-AUC / Error Rates** | Average Precision = **0.9824**, False Positive Rate = **0.66%** (`6/904`), False Negative Rate = **7.03%** (`9/128`) |
| **Confusion Matrix (`[[TN, FP], [FN, TP]]`)** | `[[898, 6], [9, 119]]` |
| **Measured Inference Latency** | **2.72 ms** mean / **2.24 ms** median (p50) / **4.46 ms** p95 (**367.0 msgs/sec**) over `n = 500` held-out single-message `predict_proba()` calls |

---

## 🔍 Genuine Analytical Findings (From Training Split, n = 4,127)

1. **Spam Message Length & Word Density:** Spam messages have a median length of **148.5 characters** (mean **23.62 words**) compared to **53.0 characters** (mean **14.25 words**) for legitimate ham — a **+95.5 character** median difference.
2. **Digits, Currency & URL Signals:** Spam messages average **15.38 digits** per SMS vs **0.31** for ham (Pearson `r = 0.832` with the spam target). Currency symbols appear in **35.21%** of spam vs **0.58%** of ham (`r = 0.530`), and URLs appear in **19.07%** of spam vs **0.25%** of ham (`r = 0.391`).
3. **Imbalance Exposes Accuracy Paradox:** With an **87.56% / 12.44%** class split, the majority-class baseline achieves **87.60%** accuracy while catching **0%** of spam (`F1 = 0.0000`), confirming why precision-recall trade-offs and F1-score are critical for fraud/spam analytics.

---

## 🛠️ Technologies Actually Implemented

- **Data Science & ML:** Python, Pandas, NumPy, Scikit-learn, Joblib, Matplotlib, Seaborn, Jupyter Notebook (`nbconvert`)
- **Backend & Persistence:** FastAPI, Pydantic, Uvicorn, SQLite
- **Frontend & Visualization:** React, Vite, Tailwind CSS, Tesseract.js
- **Testing & CI:** `unittest`, FastAPI `TestClient` (`httpx`), `oxlint`, GitHub Actions

---

## 📁 Relevant Source Code Paths

- ML Cleaning, EDA, Training & Benchmarking: [backend/ml/train.py](backend/ml/train.py)
- Real-Time ML Inference & Explainability: [backend/ml/inference.py](backend/ml/inference.py)
- ML Telemetry API Endpoints: [backend/routes/ml.py](backend/routes/ml.py)
- Scam Investigation Analysis Route: [backend/routes/analyze.py](backend/routes/analyze.py)
- Executed Research Notebook: [notebooks/sms_spam_analysis.ipynb](notebooks/sms_spam_analysis.ipynb)
- Unit & API Integration Tests: [backend/tests/test_sms_ml.py](backend/tests/test_sms_ml.py), [backend/tests/test_api_integration.py](backend/tests/test_api_integration.py)
- Data Science Dashboard UI: [frontend/src/components/DataScienceDashboard.jsx](frontend/src/components/DataScienceDashboard.jsx)
- ML Signal Card UI: [frontend/src/components/ResultDashboard.jsx](frontend/src/components/ResultDashboard.jsx)
- Saved Experimental Reports & Charts: [reports/metrics.json](reports/metrics.json), [backend/ml/reports/experiment_summary.json](backend/ml/reports/experiment_summary.json)

---

## ✍️ Four Quantified, Evidence-Based Resume Bullet Points

1. **Built an end-to-end NLP spam classification pipeline on the UCI SMS Spam Collection (5,574 raw → 5,159 cleaned records after removing 415 duplicates)** using Pandas, NumPy, Matplotlib, and Seaborn, discovering that digit count (`r = 0.832`), currency prevalence (35.2% vs 0.6%), and median length (148.5 vs 53.0 chars) strongly differentiate spam from legitimate messages.
2. **Engineered leak-free Scikit-learn `Pipeline` models (`10,075` TF-IDF 1–2 n-gram features) across Multinomial Naive Bayes, Logistic Regression, and Calibrated Linear SVM** using an 80:20 stratified split and 5-fold stratified cross-validation, selecting Calibrated Linear SVM (CV F1 = `0.9393`) over a majority-class baseline (`F1 = 0.0000`).
3. **Achieved 98.55% accuracy, 95.20% precision, 92.97% recall, 94.07% F1-score, and 0.9824 PR-AUC (0.66% FPR) on 1,032 untouched held-out test messages**, delivering **2.72 ms** mean single-message inference latency (**367 msgs/sec**) on CPU.
4. **Integrated the trained ML model and interactive Data Science telemetry dashboard into a FastAPI + React full-stack scam investigation platform**, adding `/api/ml/metadata`, `/api/ml/dataset-stats`, `/api/ml/experiments`, n-gram prediction explanations, missing-model graceful fallbacks, and automated `unittest`/FastAPI integration test suites.
