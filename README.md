# AI-SCAM (ScamInvestigation AI) 🛡️

> **Hybrid Cybersecurity, Data Science, Machine Learning & Generative AI Platform**  
> *Detect. Explain. Protect.*

**AI-SCAM (ScamInvestigation AI)** is a full-stack digital scam investigation and SMS spam classification platform built by **Cherukuri Yogini** (B.Tech Computer Science — Software Product Engineering, Kalasalingam Academy of Research and Education / Kalvium).

- **Live Frontend:** https://ai-scam-nu.vercel.app/
- **Live Backend API (Render):** https://scam-detection-backend-zq47.onrender.com/docs
- **GitHub Repository:** https://github.com/cherukuriyogini/AI-SCAM
- **Executed Research Notebook:** [notebooks/sms_spam_analysis.ipynb](notebooks/sms_spam_analysis.ipynb)
- **Model Card:** [MODEL_CARD.md](MODEL_CARD.md)
- **Testing & Coverage Report:** [TESTING.md](TESTING.md)
- **Deployment Guide (Vercel, Render & Docker):** [DEPLOYMENT.md](DEPLOYMENT.md)
- **Resume Evidence:** [DATA_SCIENCE_RESUME_EVIDENCE.md](DATA_SCIENCE_RESUME_EVIDENCE.md)
- **Project Defense & Viva Guide:** [PROJECT_DEFENSE_GUIDE.md](PROJECT_DEFENSE_GUIDE.md)

---

## 📌 Key Capabilities

1. **Data Science & Supervised Machine Learning**: End-to-end analysis of the official UCI SMS Spam Collection (`5,574` raw → `5,159` cleaned records), statistical hypothesis testing (Mann-Whitney U, Welch's t-test, Chi-square, Fisher's exact, Phi, Odds Ratios, 95% bootstrap CIs), hyperparameter tuning, feature ablation (`TF-IDF only`, `numerical only`, `combined TF-IDF + 9 lexical features`), class-weighting comparison, OOF threshold tuning, calibration, and error analysis.
2. **Heuristic & Pattern Threat Engine**: Multi-vector regex/NLP scam detection across Fake Job, Investment, Phishing, Impersonation, UPI/Payment, and Lottery scams with exact quoted evidence.
3. **Zero-Visit URL Security Sandbox**: Safe inspection of protocol, IP hosts, shorteners, punycode (`xn--`), risky TLDs, and brand spoofing without loading dangerous pages.
4. **OCR Screenshot Analysis**: In-browser neural OCR (`tesseract.js`) and optional backend Tesseract (`pytesseract`) transcription.
5. **Ephemeral Batch CSV SMS Prediction**: Upload `.csv` files (up to 2 MB / 2,000 rows) for vectorized batch spam predictions, spam probabilities, latency benchmarking, and downloadable results without persisting uploaded data.
6. **Optional Generative AI Enrichment**: Groq/OpenAI LLM integration for deeper plain-language forensic explanations.
7. **Session-Scoped Privacy Controls**: Scan history in SQLite is isolated per browser session via `X-Session-ID`. Unscoped callers receive `[]` on `GET /api/history` and `403` on `DELETE`.

---

## 🧰 Complete Technology Stack

| Layer | Technologies |
| :--- | :--- |
| **Data Science & ML** | Python 3.13, Pandas, NumPy, SciPy (`stats`), Scikit-learn `1.10.0` (`TfidfVectorizer`, `FeatureUnion`, `MaxAbsScaler`, `Pipeline`, `MultinomialNB`, `LogisticRegression`, `LinearSVC`, `CalibratedClassifierCV`, `DummyClassifier`, `StratifiedKFold`, `GridSearchCV`), Joblib, Matplotlib, Seaborn, Jupyter Notebook (`nbconvert`) |
| **Backend API** | FastAPI `2.1.0`, Pydantic v2, Uvicorn, SQLite (`scam_history.db`), Python-Dotenv, Requests |
| **Frontend & UI** | React 19, Vite 8, Tailwind CSS v4, Lucide React, Tesseract.js (in-browser OCR) |
| **Testing & QA** | Pytest + `pytest-cov`, FastAPI `TestClient` (`httpx`), Vitest + React Testing Library, Playwright (Chromium E2E), `oxlint` |
| **Deployment & CI/CD** | Vercel (Frontend), Render (`render.yaml` Backend), Docker + Docker Compose (`docker-compose.yml`), GitHub Actions (`.github/workflows/ci.yml`) |

---

## 📊 Dataset & Statistical Analysis Findings (Training Split, n = 4,127)

- **Source:** Almeida, T. & Hidalgo, J. (2011). *SMS Spam Collection*. UCI Machine Learning Repository. https://doi.org/10.24432/C5CC84 (CC BY 4.0)
- **Archive SHA-256:** `7d039a24a6083ed9ef0f806ebad56bbb976e3aeb8de05669173bfdc4996c239d`
- **Cleaning Audit:** `5,574` raw → `415` case/whitespace-normalized duplicates removed (`0` missing, `0` empty, `0` conflicting) → **`5,159`** unique messages (`4,517` ham = `87.56%`, `642` spam = `12.44%`, imbalance ratio **`7.04:1`**).
- **80:20 Stratified Split (`seed=42`):** `4,127` training (`3,613` ham, `514` spam) / `1,032` held-out test (`904` ham, `128` spam).
- **Inferential Findings (Training Split Only):**
  1. **Message Length:** Spam median `148.5` chars vs ham `53.0` chars (`+95.5` median diff, 95% bootstrap CI `[93.0, 98.5]`; Mann-Whitney `U = 1,616,097`, `p = 5.81e-163`, rank-biserial `r = 0.7405`, Cohen's `d = 1.2339`).
  2. **Currency Association:** Present in `35.21%` of spam vs `0.58%` of ham (`Chi² = 1,159.44`, `p = 3.98e-254`, `Phi = 0.530`, Odds Ratio `92.97`, 95% CI `[58.37, 148.10]`).
  3. **URL Association:** Present in `19.07%` of spam vs `0.25%` of ham (`Phi = 0.391`, Odds Ratio `94.34`).

| EDA Charts | Evaluation & Explainability Charts |
| :---: | :---: |
| ![Class Distribution](reports/class_distribution.png) | ![Evaluation Curves](reports/evaluation_curves.png) |
| ![Message Lengths](reports/message_lengths.png) | ![Confusion Matrix](reports/confusion_matrix.png) |
| ![Feature Correlation](reports/feature_correlation.png) | ![Feature Importance](reports/feature_importance.png) |

---

## 🤖 Upgraded Model Comparison & Held-Out Test Results (n = 1,032)

All hyperparameter tuning, feature ablations, class-weighting tests, and out-of-fold threshold tuning ran strictly on the **80% training split** via **5-fold stratified CV**, with preprocessing nested inside `CalibratedClassifierCV(cv=3)`.

| Metric | Upgraded Selected (`tuned_linear_svm_combined`) | Original Baseline (`linear_svm` TF-IDF only) | Majority Baseline (`DummyClassifier`) |
| :--- | :---: | :---: | :---: |
| **5-Fold CV Spam F1** | **0.9465** | 0.9405 | 0.0000 |
| **Held-Out Accuracy** | **99.22%** (`0.9922`) | 98.84% (`0.9884`) | 87.60% (`0.8760`) |
| **Balanced Accuracy** | **96.88%** (`0.9688`) | 95.98% (`0.9598`) | 50.00% (`0.5000`) |
| **Precision (Spam)** | **100.00%** (`1.0000`) | 98.33% (`0.9833`) | 0.00% |
| **Recall (Spam)** | **93.75%** (`0.9375`) | 92.19% (`0.9219`) | 0.00% |
| **F1-Score (Spam)** | **96.77%** (`0.9677`) | 95.16% (`0.9516`) | 0.00% |
| **ROC-AUC** | **0.9976** | 0.9952 | 0.5000 |
| **PR-AUC (Average Precision)** | **0.9912** | 0.9822 | — |
| **Brier Score** | **0.0066** | 0.0104 | — |
| **Confusion Matrix (`[[TN, FP], [FN, TP]]`)** | `[[904, 0], [8, 120]]` | `[[902, 2], [10, 118]]` | `[[904, 0], [128, 0]]` |
| **FPR / FNR** | **0.00%** / **6.25%** | 0.22% / 7.81% | 0.00% / 100.00% |

> **Scope & Explainability Notice:** This classifier predicts historical English SMS spam (`ham` vs `spam`), **not** universal fraud safety. Individual explanations use additive linear feature weights (**not SHAP**) and never lower AI-SCAM's heuristic/LLM `risk_score`.

---

## 🚀 Quick Start (Local, Docker & Tests)

### Local Development
```bash
# Backend + ML Training
cd backend
python -m pip install -r requirements.txt -r ml/requirements-training.txt
python -m ml.train --save-report
uvicorn main:app --host 127.0.0.1 --port 8000 --reload

# Frontend (new terminal)
cd frontend
npm install
npm run dev
```

### Docker Compose
```bash
docker compose up --build -d
```
- Frontend: `http://localhost:5173`
- Backend API & Swagger Docs: `http://localhost:8000/docs`

### Automated Testing
```bash
# Backend Pytest + Coverage (87% across core ML & API modules)
cd backend && python -m pytest -v --cov=ml --cov=routes.ml --cov=routes.history --cov=routes.analyze --cov-report=term-missing

# Frontend Lint, Unit Tests & Build
cd frontend && npm run lint && npm test && npm run build

# Playwright End-to-End Verification
python backend/tests/e2e_playwright.py
```

---

## 🔌 API Endpoints

| Method & Endpoint | Description |
| :--- | :--- |
| `GET /api/health` | Service status, version (`2.1.0`), `sms_ml_artifact_present`, and LLM capabilities. |
| `POST /api/analyze` | Scam investigation + advisory `sms_prediction` (`label`, `spam_probability`, `model`, `explanation`, `top_signals`, `dataset`, `scope`, `limitations`). |
| `POST /api/analyze-url` | Zero-visit URL reputation and spoofing analysis. |
| `POST /api/ocr` | Backend image OCR text extraction (complemented by in-browser `tesseract.js`). |
| `GET /api/history` / `DELETE /api/history` | Session-scoped (`X-Session-ID`) SQLite scan history. |
| `GET /api/ml/metadata` | ML artifact availability, vocabulary size, runtime versions, and scope. |
| `GET /api/ml/dataset-stats` | Cleaning audit, 80:20 split sizes, statistical tests, correlations, and top words. |
| `GET /api/ml/experiments` | Baseline + upgraded CV results, ablations, curves, error analysis, and global feature importance. |
| `POST /api/ml/batch-predict` | Ephemeral CSV upload (`.csv`, max 2 MB / 2,000 rows) returning JSON or downloadable CSV predictions (`?download=true`). |

---

## ⚠️ Production Deployment Status

- **Frontend (`https://ai-scam-nu.vercel.app/`):** Deployed on Vercel from `main`, proxying `/api/*` directly to the live Render backend via [frontend/vercel.json](frontend/vercel.json).
- **Backend (`https://scam-detection-backend-zq47.onrender.com`):** Live on Render (Free tier) from [render.yaml](render.yaml), serving trained `tuned_linear_svm_combined` (`sms_ml_artifact_present: true`, `model_available: true`, `test_f1: 0.9677`).
