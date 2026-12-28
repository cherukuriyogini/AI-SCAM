import os
import sys
from contextlib import asynccontextmanager
from pathlib import Path
from dotenv import load_dotenv
from fastapi import FastAPI, Request, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, FileResponse
from fastapi.staticfiles import StaticFiles

# Add current directory to path
BASE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE_DIR))

# Load .env file if available
load_dotenv(dotenv_path=BASE_DIR / ".env")
load_dotenv(dotenv_path=BASE_DIR.parent / ".env.local")

from routes.analyze import router as analyze_router
from routes.history import router as history_router
from routes.ml import router as ml_router
from ml.inference import MODEL_PATH, load_model


@asynccontextmanager
async def lifespan(_app: FastAPI):
    # Pre-warm trained SMS ML model on startup if compatible artifact exists
    if MODEL_PATH.is_file():
        try:
            load_model()
        except Exception:
            pass
    yield


app = FastAPI(
    title="ScamInvestigation AI API",
    description="Hybrid Cybersecurity, Data Science, Machine Learning & Generative AI API for digital scam investigation and SMS spam classification.",
    version="2.1.0",
    lifespan=lifespan,
)

# Explicit CORS origins for Vercel production/previews and local dev
_default_origins = [
    "https://ai-scam-nu.vercel.app",
    "http://localhost:5173",
    "http://127.0.0.1:5173",
    "http://localhost:3000",
    "http://127.0.0.1:3000",
]
_extra_origins = [
    o.strip() for o in os.getenv("ALLOWED_ORIGINS", "").split(",") if o.strip()
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=_default_origins + _extra_origins,
    allow_origin_regex=r"https://.*\.vercel\.app",
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


# Global error handler so no raw unhandled traces leak
@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    return JSONResponse(
        status_code=500,
        content={
            "error": "Internal Server Error",
            "message": "An unexpected error occurred during security analysis. Please try again or simplify the input.",
            "detail": str(exc) if os.getenv("ENVIRONMENT") == "development" else "Security engine operational safeguard."
        }
    )


# Include Routers
app.include_router(analyze_router)
app.include_router(history_router)
app.include_router(ml_router)


@app.get("/")
async def root():
    return {
        "service": "ScamInvestigation AI API",
        "status": "online",
        "version": "2.1.0",
        "documentation": "/docs",
        "health": "/api/health",
        "ml_endpoints": [
            "/api/ml/metadata",
            "/api/ml/dataset-stats",
            "/api/ml/experiments",
            "/api/ml/batch-predict",
        ],
        "message": "Backend engine is operational."
    }


@app.get("/api/health")
async def health_check():
    has_groq = bool(os.getenv("GROQ_API_KEY"))
    has_openai = bool(os.getenv("OPENAI_API_KEY"))

    return {
        "status": "online",
        "service": "ScamInvestigation AI Engine",
        "version": "2.1.0",
        "active_capabilities": {
            "sms_ml_artifact_present": MODEL_PATH.is_file(),
            "heuristic_nlp": True,
            "url_reputation_analyzer": True,
            "entity_extractor": True,
            "llm_enrichment_enabled": has_groq or has_openai,
            "llm_provider": "Groq (OpenAI-compatible)" if has_groq else ("OpenAI" if has_openai else "None (Using Heuristic Rules)")
        }
    }


# Optional: Serve built frontend if dist exists (enables single-service 1-click deployment)
DIST_DIR = BASE_DIR.parent / "frontend" / "dist"
if (DIST_DIR / "index.html").exists():
    if (DIST_DIR / "assets").exists():
        app.mount("/assets", StaticFiles(directory=str(DIST_DIR / "assets")), name="assets")

    @app.get("/{full_path:path}")
    async def serve_spa(full_path: str):
        if full_path.startswith("api"):
            raise HTTPException(status_code=404, detail="API endpoint not found")
        target_file = DIST_DIR / full_path
        if target_file.is_file():
            return FileResponse(str(target_file))
        return FileResponse(str(DIST_DIR / "index.html"))


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
