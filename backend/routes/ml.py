"""Data Science & Machine Learning API endpoints for model metadata, dataset stats, and experiments."""
import json
from pathlib import Path
from typing import Any, Dict, Optional

from fastapi import APIRouter, HTTPException

from ml.inference import METRICS_PATH, REPORT_PATH, get_model_status

router = APIRouter(prefix="/api/ml", tags=["Data Science & ML"])


def _load_experiment_report() -> Optional[Dict[str, Any]]:
    """Load saved experimental metrics from artifacts or committed summary report."""
    for candidate in (METRICS_PATH, REPORT_PATH):
        if candidate.is_file():
            try:
                return json.loads(candidate.read_text(encoding="utf-8"))
            except Exception:
                continue
    return None


@router.get("/metadata")
async def get_ml_metadata():
    """Return runtime status, architecture metadata, scope, and limitations of the SMS ML model."""
    status = get_model_status()
    report = _load_experiment_report()
    if report:
        status.setdefault("selected_model", report.get("selected_model"))
        status.setdefault("selection_criterion", report.get("selection"))
        status.setdefault("inference_latency", report.get("inference_latency"))
        status.setdefault("runtime_environment", report.get("runtime_environment"))
        status.setdefault("clean_records", report.get("audit", {}).get("clean_records"))
        status.setdefault("training_size", report.get("training_size"))
        status.setdefault("test_size", report.get("test_size"))
        status.setdefault("tfidf_vocabulary_size", report.get("tfidf_vocabulary_size"))
    return status


@router.get("/dataset-stats")
async def get_dataset_stats():
    """Return UCI SMS Spam Collection cleaning audit, class imbalance, and training EDA statistics."""
    report = _load_experiment_report()
    if not report:
        raise HTTPException(
            status_code=503,
            detail="Dataset experiment summary is not available yet. Run python -m ml.train to generate metrics.",
        )

    return {
        "source": report.get("source"),
        "dataset_name": "UCI SMS Spam Collection (Almeida & Hidalgo, 2011)",
        "random_seed": report.get("random_seed"),
        "audit": report.get("audit"),
        "split": {
            "strategy": "80:20 Stratified Train-Test Split",
            "training_size": report.get("training_size"),
            "test_size": report.get("test_size"),
            "train_ham_count": report.get("train_ham_count"),
            "train_spam_count": report.get("train_spam_count"),
            "test_ham_count": report.get("test_ham_count"),
            "test_spam_count": report.get("test_spam_count"),
        },
        "training_length_summary": report.get("training_length_summary"),
        "training_word_count_summary": report.get("training_word_count_summary"),
        "training_digit_summary": report.get("training_digit_summary"),
        "training_feature_prevalence": report.get("training_feature_prevalence"),
        "target_correlations": report.get("target_correlations"),
        "top_words": report.get("top_words"),
        "analytical_findings": report.get("analytical_findings", []),
    }


@router.get("/experiments")
async def get_experiment_results():
    """Return 5-fold stratified CV comparison, held-out test metrics, confusion matrix, and latency."""
    report = _load_experiment_report()
    if not report:
        raise HTTPException(
            status_code=503,
            detail="Experiment results are not available yet. Run python -m ml.train to generate metrics.",
        )

    status = get_model_status()
    return {
        "model_available": status.get("model_available", False),
        "source": report.get("source"),
        "random_seed": report.get("random_seed"),
        "selected_model": report.get("selected_model"),
        "selection": report.get("selection"),
        "tfidf_vocabulary_size": report.get("tfidf_vocabulary_size"),
        "training_size": report.get("training_size"),
        "test_size": report.get("test_size"),
        "test_spam_count": report.get("test_spam_count"),
        "test_ham_count": report.get("test_ham_count"),
        "cv": report.get("cv", []),
        "test": report.get("test"),
        "test_average_precision": report.get("test_average_precision"),
        "baseline_test": report.get("baseline_test"),
        "inference_latency": report.get("inference_latency"),
        "runtime_environment": report.get("runtime_environment"),
        "analytical_findings": report.get("analytical_findings", []),
        "limitations": [
            "Historical English SMS dataset (2011) may not reflect modern WhatsApp, UPI, or multilingual scam phrasing.",
            "Near-duplicate messages with minor token edits may still share lexical patterns across splits.",
            "Predicted probabilities are model-calibrated estimates for SMS spam, not proof of financial fraud or safety.",
            "Designed strictly as a supplementary signal alongside AI-SCAM's heuristic, URL sandbox, and LLM engines.",
        ],
    }
