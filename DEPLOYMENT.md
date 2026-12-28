# Deployment Guide — AI-SCAM (Vercel, Render & Docker)

## 1. Current Production Deployment Architecture

| Component | Host | Configuration | Status |
| :--- | :--- | :--- | :--- |
| **Frontend SPA** | Vercel (`https://ai-scam-nu.vercel.app/`) | `frontend/vercel.json` (`/api/*` rewrite to Render) | **Live** |
| **Backend API + ML** | Render (`https://scam-detection-backend-zq47.onrender.com`) | `render.yaml` (`rootDir: backend`) | **Live** (`tuned_linear_svm_combined`) |

### Why Frontend Currently Falls Back to Offline/Saved Report Mode
When `VITE_API_URL` is unset in Vercel Project Settings (or when no Render backend service is running), `frontend/src/services/api.js` receives HTML from Vercel's SPA rewrite on `/api/*`. To prevent crashes:
- The **Data Science** tab honestly displays `"Serving Saved Report (Artifact Offline)"` using `/ml-report.json`.
- Message analysis uses the input-derived offline heuristic fallback (`sms_prediction: null`) and displays `"Backend Inference Required"` rather than fabricating ML predictions.

---

## 2. Connecting Render Backend + Vercel Production ML Inference

### Step 1: Deploy Backend on Render (`render.yaml`)
1. Open https://dashboard.render.com/ -> **New +** -> **Blueprint** (or **Web Service**).
2. Connect `cherukuriyogini/AI-SCAM` (`main` branch).
3. Render reads [render.yaml](render.yaml):
   - **Root Directory:** `backend`
   - **Build Command:** `pip install -r requirements.txt -r ml/requirements-render.txt && python -m ml.train --save-report`
   - **Start Command:** `uvicorn main:app --host 0.0.0.0 --port $PORT`
   - **Health Check Path:** `/api/health`
   - **Python Version:** `3.11.8`
4. *(Optional)* Add `GROQ_API_KEY` or `OPENAI_API_KEY` in Render Environment Variables for LLM enrichment.
5. Verify the Render URL once live:
   - `GET https://<your-render-service>.onrender.com/api/health` -> `"sms_ml_artifact_present": true`
   - `GET https://<your-render-service>.onrender.com/api/ml/metadata` -> `"model_available": true`

### Step 2: Connect Vercel Frontend (`VITE_API_URL`)
1. Open your Vercel project (`ai-scam`) -> **Settings** -> **Environment Variables**.
2. Add:
   - **Name:** `VITE_API_URL`
   - **Value:** `https://<your-render-service>.onrender.com` *(no trailing `/api` needed, though handled safely either way)*
3. Trigger a **Redeploy** in Vercel so Vite injects `VITE_API_URL` into the production bundle.
4. Verify on `https://ai-scam-nu.vercel.app/`:
   - Top navbar shows `ML + AI Backend Active` (and handles Render free-tier cold starts with up to 25–45s timeouts).
   - Analyzing a message returns a live `sms_prediction` card with probability and linear n-gram explanation.
   - **Data Science** tab shows `Active Model: Tuned Linear Svm Combined` and supports live CSV batch uploads.

---

## 3. Docker & Docker Compose Deployment (Local / Self-Hosted)

Both services include production Dockerfiles (`backend/Dockerfile` trains the UCI SMS model reproducibly during image build; `frontend/Dockerfile` builds Vite and serves via Nginx with `/api/` reverse proxy).

```bash
# Build and start full stack (Frontend :5173 + Backend ML API :8000)
docker compose up --build -d

# Check container health
docker compose ps

# Verify backend health & ML readiness
curl http://localhost:8000/api/health
curl http://localhost:8000/api/ml/metadata

# Stop containers
docker compose down
```
