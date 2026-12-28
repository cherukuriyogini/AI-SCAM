# AI-SCAM (ScamInvestigation AI) 🛡️

> **Hybrid Cybersecurity, Data Science, Machine Learning & Generative AI Platform**  
> *Detect. Explain. Protect.*

**AI-SCAM (ScamInvestigation AI)** is a full-stack digital scam investigation and SMS spam classification platform built by **Cherukuri Yogini** (B.Tech Computer Science — Software Product Engineering, Kalasalingam Academy of Research and Education / Kalvium).

It combines:
1. **Data Science & Supervised Machine Learning**: End-to-end analysis of the official UCI SMS Spam Collection dataset, leak-free TF-IDF feature extraction, 5-fold stratified cross-validation across three ML classifiers + majority baseline, and real-time FastAPI inference.
2. **Heuristic & Pattern Threat Engine**: Multi-vector regex/NLP scam detection across Fake Job, Investment, Phishing, Impersonation, UPI/Payment, and Lottery scams with exact quoted evidence.
3. **Zero-Visit URL Security Sandbox**: Safe inspection of protocol, IP hosts, shorteners, punycode (`xn--`), risky TLDs, and brand spoofing without loading dangerous pages.
4. **OCR Screenshot Analysis**: In-browser neural OCR (`tesseract.js`) and optional backend Tesseract (`pytesseract`) transcription.
5. **Optional Generative AI Enrichment**: Groq/OpenAI LLM integration for deeper plain-language forensic explanations.

- **Live Web Application:** https://ai-scam-nu.vercel.app/
- **GitHub Repository:** https://github.com/cherukuriyogini/AI-SCAM
- **Executed Data Science Notebook:** [notebooks/sms_spam_analysis.ipynb](notebooks/sms_spam_analysis.ipynb)
- **Data Science Resume Evidence:** [DATA_SCIENCE_RESUME_EVIDENCE.md](DATA_SCIENCE_RESUME_EVIDENCE.md)
- **Project Defense & Viva Guide:** [PROJECT_DEFENSE_GUIDE.md](PROJECT_DEFENSE_GUIDE.md)

---

## 📌 Problem Statement

Digital fraud tools often return opaque binary verdicts (`SAFE` or `SCAM`), while heuristic-only detectors rely solely on hand-crafted rules without empirical statistical validation. **AI-SCAM** bridges this gap by pairing:
- **Forensic Explainability**: Multi-vector risk scoring (0–100), extracted entities, URL sandboxing, and actionable defensive steps.
- **Reproducible Supervised ML**: An empirically validated SMS spam classifier trained on the UCI SMS Spam Collection (`n = 5,574` raw -> `5,159` cleaned) serving calibrated spam probabilities and contributing TF-IDF n-gram signals as a supplementary advisory layer.

---

## 🧰 Complete Technology Stack

| Layer | Technologies |
| :--- | :--- |
| **Data Science & ML** | Python 3.13, Pandas, NumPy, Scikit-learn (`TfidfVectorizer`, `Pipeline`, `MultinomialNB`, `LogisticRegression`, `LinearSVC`, `CalibratedClassifierCV`, `DummyClassifier`, `StratifiedKFold`), Joblib, Matplotlib, Seaborn, Jupyter Notebook (`nbconvert`) |
| **Backend API** | FastAPI, Pydantic v2, Uvicorn, SQLite (`scam_history.db`), Python-Dotenv, Requests |
| **Generative AI (Optional)** | Groq / OpenAI Chat Completions API (structured JSON enrichment) |
| **Frontend & UI** | React 19, Vite 8, Tailwind CSS v4, Lucide React, Tesseract.js (in-browser OCR) |
| **Testing & QA** | Python `unittest`, FastAPI `TestClient` (`httpx`), `oxlint`, Vite production build validation |
| **Deployment & CI** | Vercel (Frontend), Render (`render.yaml` Backend with build-time ML training), GitHub Actions (`.github/workflows/sms-ml-experiment.yml`) |

---

## 🏗️ System Architecture

```text
User Input (Message / Screenshot / URL)
   │
   ├── Screenshot ───────► Tesseract.js / Backend OCR Engine
   │
   ├── URL Link ─────────► Zero-Visit URL Security Sandbox (backend/services/url_analyzer.py)
   │
   └── Text / Message ───┬──► Heuristic NLP & Threat Pattern Engine (backend/services/scam_detector.py)
                         │        └──► Optional Groq/OpenAI LLM Enrichment (backend/services/ai_service.py)
                         │
                         └──► Advisory Supervised ML Pipeline (backend/ml/inference.py)
                                  └── TF-IDF (1–2 n-grams) + Calibrated Linear SVM
                                  └── Returns spam_probability, top_signals, explanation & limitations
   │
   ▼
FastAPI Backend (backend/main.py) ──► SQLite Audit History (backend/routes/history.py)
   │
   ├──► /api/analyze, /api/analyze-url, /api/ocr, /api/history
   └──► /api/ml/metadata, /api/ml/dataset-stats, /api/ml/experiments
   │
   ▼
React + Tailwind Dashboard (frontend/src/App.jsx)
   ├── ResultDashboard.jsx (Risk Gauge + Forensic Evidence + ML Signal Card)
   └── DataScienceDashboard.jsx (EDA, Model Comparison, Confusion Matrix, Latency & Findings)
```

---

## 📊 Dataset Source & Attribution

- **Dataset:** *SMS Spam Collection*
- **Citation:** Almeida, T. & Hidalgo, J. (2011). *SMS Spam Collection*. UCI Machine Learning Repository. https://doi.org/10.24432/C5CC84 (CC BY 4.0)
- **Official Source:** https://archive.ics.uci.edu/dataset/228/sms+spam+collection
- **Archive SHA-256:** `7d039a24a6083ed9ef0f806ebad56bbb976e3aeb8de05669173bfdc4996c239d`

---

## 🔬 Data Science Methodology & EDA Findings

All data cleaning, exploratory analysis, and model selection follow strict anti-leakage guarantees (`backend/ml/train.py`):
1. **Cleaning & Deduplication Audit**:
   - Raw records parsed: **5,574**
   - Missing values detected: **0** | Empty records removed: **0** | Conflicting labels removed: **0**
   - Case- and whitespace-normalized duplicates removed: **415**
   - **Cleaned dataset size:** **5,159** unique messages (**4,517 ham = 87.56%**, **642 spam = 12.44%**, imbalance ratio **7.04:1**)
2. **Leakage-Free Split**:
   - **80:20 stratified split** (`random_state=42`): **4,127** training messages (`3,613` ham, `514` spam) and **1,032** untouched held-out test messages (`904` ham, `128` spam).
   - All EDA statistics, word frequencies, correlations, and charts are computed strictly on the **4,127 training records**.
3. **Engineered Features & EDA Findings**:
   - **Finding 1 (Message Length & Density):** Training spam messages have a median length of **148.5 characters** (mean **23.62 words**) vs **53.0 characters** (mean **14.25 words**) for ham — a **+95.5 character** median difference.
   - **Finding 2 (Digits, Currency & URLs):** Training spam messages average **15.38 digits** per SMS vs **0.31** for ham (Pearson `r = 0.832` with spam). Currency indicators appear in **35.21%** of spam vs **0.58%** of ham (`r = 0.530`), and URLs appear in **19.07%** of spam vs **0.25%** of ham (`r = 0.391`).
   - **Finding 3 (Class Imbalance & Metric Selection):** Because ham accounts for 87.56% of records, a majority-class baseline scores **87.60% accuracy** on the held-out set while catching **0% of spam (`F1 = 0.0000`)**. Model selection therefore optimizes **5-fold CV spam F1-score**.

| EDA Visualization | Model & Evaluation Visualization |
| :---: | :---: |
| ![Class Distribution](reports/class_distribution.png) | ![Model Comparison](reports/model_comparison.png) |
| ![Message Lengths](reports/message_lengths.png) | ![Confusion Matrix](reports/confusion_matrix.png) |
| ![Top Words](reports/top_words.png) | ![Feature Correlation](reports/feature_correlation.png) |

---

## 🤖 Model Comparison & Evaluation Results

Each candidate uses a `scikit-learn` `Pipeline` with `TfidfVectorizer(ngram_range=(1, 2), min_df=2, strip_accents='unicode', sublinear_tf=True, max_features=40000)` (`10,075` training vocabulary features) fitted strictly inside each fold of **5-fold stratified cross-validation**.

### 5-Fold Stratified Cross-Validation (Training Split, n = 4,127)

| Model | Mean CV F1 | F1 Std | CV Precision | CV Recall | CV Accuracy | CV Total Fit Time |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Calibrated Linear SVM** *(Selected)* | **0.9393** | 0.0164 | 0.9595 | 0.9202 | 0.9852 | 1.15 s |
| Logistic Regression (`class_weight='balanced'`) | 0.9330 | 0.0126 | 0.9322 | 0.9338 | 0.9833 | 0.92 s |
| Multinomial Naive Bayes (`alpha=0.5`) | 0.8831 | 0.0277 | **1.0000** | 0.7917 | 0.9741 | 0.82 s |
| Majority-Class Baseline (`DummyClassifier`) | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.8755 | 0.77 s |

### Untouched Held-Out Test Evaluation (n = 1,032; 128 Spam, 904 Ham)

| Metric | Selected Model (`linear_svm`) | Majority Baseline |
| :--- | :---: | :---: |
| **Accuracy** | **98.55%** (`0.9855`) | 87.60% (`0.8760`) |
| **Precision (Spam)** | **95.20%** (`0.9520`) | 0.00% |
| **Recall (Spam)** | **92.97%** (`0.9297`) | 0.00% |
| **F1-Score (Spam)** | **94.07%** (`0.9407`) | 0.00% |
| **PR-AUC (Average Precision)** | **0.9824** | — |
| **False Positive Rate (FPR)** | **0.66%** (`6 / 904`) | 0.00% (`0 / 904`) |
| **False Negative Rate (FNR)** | **7.03%** (`9 / 128`) | 100.00% (`128 / 128`) |
| **Confusion Matrix (`[[TN, FP], [FN, TP]]`)** | `[[898, 6], [9, 119]]` | `[[904, 0], [128, 0]]` |
| **Final Training Fit Time** | `0.2576 s` | `0.1903 s` |

### Inference Latency & Hardware Benchmark
- **Methodology:** Single-message `predict_proba()` timed sequentially with `time.perf_counter()` across `500` held-out test messages after a 5-message warmup.
- **Runtime:** Python 3.13.7, scikit-learn 1.10.0, Windows 11, 12-core Intel64 CPU.
- **Measured Latency:** Mean **`2.72 ms`**, Median (p50) **`2.24 ms`**, p95 **`4.46 ms`**, Throughput **`367.0 msgs/sec`**.

---

## 🚀 Installation & Quick Start

### 1. Backend & ML Setup
```bash
cd backend
python -m pip install -r requirements.txt -r ml/requirements-training.txt
python -m ml.train --save-report
uvicorn main:app --host 127.0.0.1 --port 8000 --reload
```
*(If external download is blocked in an offline environment, download `SMSSpamCollection` from UCI and run `python -m ml.train --data /path/to/SMSSpamCollection --save-report`.)*

### 2. Frontend Setup
```bash
cd frontend
npm install
npm run dev
```
Open http://localhost:5173 (or run `python run_app.py` from the repository root).

### 3. Optional Environment Variables
Never commit `.env` files or API keys. Configure optional LLM keys in `backend/.env` or `.env.local`:
```env
GROQ_API_KEY=gsk_...
GROQ_ANALYSIS_MODEL=openai/gpt-oss-120b
# Or
OPENAI_API_KEY=sk-...
OPENAI_MODEL=gpt-4o-mini
```

---

## 🔌 API Documentation

Interactive Swagger documentation is available at `/docs` when running the backend.

| Method & Endpoint | Description |
| :--- | :--- |
| `GET /api/health` | Service status, ML artifact availability (`sms_ml_artifact_present`), heuristic/LLM capabilities. |
| `POST /api/analyze` | Multi-vector scam investigation + advisory ML `sms_prediction` (`label`, `spam_probability`, `model`, `explanation`, `top_signals`, `scope`, `limitations`). |
| `POST /api/analyze-url` | Zero-visit URL reputation and spoofing analysis. |
| `POST /api/ocr` | Backend image OCR text extraction (complemented by client Tesseract.js). |
| `GET /api/history` / `DELETE /api/history` | SQLite-backed scan history search, filtering, and deletion. |
| `GET /api/ml/metadata` | ML model readiness, vocabulary size, runtime scikit-learn version, scope, and latency stats. |
| `GET /api/ml/dataset-stats` | UCI cleaning audit, 80:20 split sizes, class imbalance, length/word/digit stats, correlations, and top words. |
| `GET /api/ml/experiments` | 5-fold CV comparison, held-out test metrics, confusion matrix, FPR/FNR, baseline comparison, and findings. |

---

## 🧪 Testing Instructions

```bash
# Backend unit tests (cleaning, feature engineering, pipeline, fallback) & FastAPI integration tests
cd backend
python -m unittest discover -s tests -v

# Live API regression smoke test (with uvicorn running on port 8000)
python test_api.py

# Frontend lint and production bundle verification
cd ../frontend
npm run lint
npm run build
```

---

## ⚠️ Limitations & Future Improvements

### Known Limitations
- **Historical Domain Coverage:** The UCI SMS Spam Collection (2011) consists of English SMS messages and does not cover modern UPI QR traps, Telegram task scams, or Hinglish/multilingual WhatsApp fraud.
- **Advisory Boundary:** `sms_prediction` never overrides or lowers the heuristic/LLM scam risk score; a `ham` prediction does **not** prove a message is safe.
- **Near-Duplicate Templates:** Exact/normalized duplicates (`415` records) were removed, though minor promotional rewordings may share templates.

### Future Improvements
- Curate an anonymized, consent-verified multilingual Indian scam & phishing SMS/WhatsApp benchmark dataset.
- Evaluate calibrated transformer embeddings (e.g., distilled multilingual encoders) against TF-IDF linear baselines.
- Add periodic drift monitoring and user-flagged false-positive/false-negative review workflows.
