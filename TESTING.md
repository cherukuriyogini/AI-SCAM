# Testing & Verification Guide — AI-SCAM

This document records the automated test suites, commands, coverage targets, and verification methodology for **AI-SCAM**.

---

## 1. Backend Automated Tests (`pytest` + Coverage)

Run from `backend/`:
```bash
cd backend
python -m pytest -v --cov=ml --cov=routes.ml --cov=routes.history --cov=routes.analyze --cov-report=term-missing
```

### What Is Tested
- **Data Loading & Cleaning (`tests/test_sms_ml.py`):**
  - Tab-separated parsing, missing values, empty row removal, case/whitespace normalization, duplicate removal, conflicting label removal, and malformed/insufficient-class validation errors.
- **Feature Engineering & Leakage Safety (`tests/test_sms_ml.py`):**
  - All 9 engineered lexical features (`length`, `word_count`, `avg_word_length`, `digit_count`, `uppercase_count`, `uppercase_ratio`, `exclamation_count`, `has_currency`, `has_url`) and `NumericalFeaturesTransformer` matrix output.
- **ML Pipeline, Serialization & Inference (`tests/test_sms_ml.py`):**
  - End-to-end training on synthetic fixtures, statistical hypothesis tests, feature ablations, OOF threshold tuning, `joblib` serialization, spam/ham inference, probability bounds `[0, 1]`, linear explanation generation, batch prediction, missing artifact fallback, and incompatible `scikit-learn` version rejection.
- **FastAPI Integration, Batch CSV, Validation & Privacy (`tests/test_api_integration.py`):**
  - `/`, `/api/health`, `/api/analyze` (scam, safe, missing model fallback, invalid `input_type`, empty input `400`, >50k chars `400`), `/api/analyze-url`, `/api/ocr` (non-image `400`), `/api/ml/metadata`, `/api/ml/dataset-stats`, `/api/ml/experiments`, `503` missing report fallback.
  - `/api/ml/batch-predict` (valid CSV + empty row skipping, downloadable CSV export, non-CSV rejection, empty file, missing column, >2000 row limit, all-empty rows).
  - **Session Privacy Isolation:** Verifies unscoped callers receive `[]` on `GET /api/history` and `403` on `DELETE`, and Session B cannot read or delete Session A's scan history (`404`).

### Latest Observed Backend Test Run
- **Result:** `11 passed` (`backend/tests/test_sms_ml.py` + `backend/tests/test_api_integration.py`)
- **Measured Coverage (`924` statements):** **87% total** (`ml/__init__.py` 100%, `ml/features.py` 100%, `ml/inference.py` 93%, `ml/train.py` 84%, `routes/ml.py` 92%, `routes/analyze.py` 88%, `routes/history.py` 80%).

---

## 2. Frontend Unit Tests (`Vitest` + React Testing Library)

Run from `frontend/`:
```bash
cd frontend
npm run lint
npm test
npm run build
```

### What Is Tested
- **`src/utils/__tests__/offlineAnalyzer.test.js`:**
  - Proves benign messages return `risk_level: 'SAFE'`, `sms_prediction: null`, and empty `amounts`/`keywords`/`urls`/`phone_numbers` (zero fabricated `₹999` or `"registration fee"`).
  - Verifies only entities genuinely present in the input text/URL are extracted.
  - Verifies clean HTTPS URLs evaluate as `SAFE` with `0` suspicious patterns.
- **`src/components/__tests__/DataScienceDashboard.test.jsx`:**
  - Verifies loading spinner state, error state with retry button, and full rendering of real dataset counts, statistical test results, and evaluation metrics.

### Latest Observed Frontend Test Run
- **Vitest:** `2 test files, 7 passed`
- **Oxlint:** `0 errors`
- **Vite Build:** `dist/` built cleanly in `~1s`

---

## 3. End-to-End Browser Tests (Playwright)

With `frontend/dist` built, run from repository root:
```bash
python backend/tests/e2e_playwright.py
```
This launches a real FastAPI server serving the compiled React SPA, opens headless Chromium, verifies live backend health status (`ML + AI Backend Active`), submits a synthetic spam/scam message, asserts that both the Heuristic Risk Dashboard and the ML `SMS Spam Classifier Signal` card render, and navigates to the **Data Science** tab to verify dataset stats, active model badge, and Batch CSV Classifier render.

---

## 4. Known Testing Limitations
- Unit tests in `test_sms_ml.py` use synthetic fixtures to verify pipeline code paths quickly without downloading UCI in CI; real-world accuracy/F1 metrics come exclusively from executing `python -m ml.train --save-report` and `notebooks/sms_spam_analysis.ipynb` on the official UCI dataset.
- Live production verification against Vercel + Render requires the Render service URL to be deployed and configured in Vercel's `VITE_API_URL` environment variable.
