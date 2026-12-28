"""Data Science & Machine Learning API endpoints for telemetry, experiments, and batch prediction."""
import csv
import io
import json
from typing import Any, Dict, Optional

from fastapi import APIRouter, File, HTTPException, Query, UploadFile
from fastapi.responses import StreamingResponse
from starlette.concurrency import run_in_threadpool

from ml.inference import METRICS_PATH, REPORT_PATH, get_model_status, predict_sms_batch

router = APIRouter(prefix="/api/ml", tags=["Data Science & ML"])

MAX_BATCH_BYTES = 2 * 1024 * 1024  # 2 MB
MAX_BATCH_ROWS = 2000
CANDIDATE_TEXT_COLS = ("text", "message", "sms", "content", "body")
CANDIDATE_ID_COLS = ("id", "message_id", "msg_id", "row_id")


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
    """Return UCI SMS Spam Collection cleaning audit, statistical tests, and training EDA stats."""
    report = _load_experiment_report()
    if not report:
        raise HTTPException(
            status_code=503,
            detail="Dataset experiment summary is not available yet. Run python -m ml.train --save-report.",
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
        "statistical_tests": report.get("statistical_tests"),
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
    """Return CV comparisons, ablations, evaluation curves, error analysis, and explainability."""
    report = _load_experiment_report()
    if not report:
        raise HTTPException(
            status_code=503,
            detail="Experiment results are not available yet. Run python -m ml.train --save-report.",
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
        "test_roc_auc": report.get("test_roc_auc"),
        "test_brier_score": report.get("test_brier_score"),
        "baseline_test": report.get("baseline_test"),
        "original_experiment": report.get("original_experiment"),
        "upgraded_experiment": report.get("upgraded_experiment"),
        "evaluation_curves": report.get("evaluation_curves"),
        "error_analysis": report.get("error_analysis"),
        "global_feature_importance": report.get("global_feature_importance"),
        "explainability_limitations": report.get("explainability_limitations"),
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


@router.post("/batch-predict")
async def batch_predict_sms(
    file: UploadFile = File(...),
    text_column: Optional[str] = Query(None, description="CSV column containing SMS text"),
    id_column: Optional[str] = Query(None, description="Optional CSV column containing message ID"),
    download: bool = Query(False, description="Return downloadable CSV instead of JSON"),
):
    """Run ephemeral batch SMS spam classification on an uploaded CSV (never persisted to disk/DB)."""
    filename = (file.filename or "").lower()
    content_type = (file.content_type or "").lower()
    if not filename.endswith(".csv") and "csv" not in content_type:
        raise HTTPException(status_code=400, detail="Only .csv files are supported for batch prediction.")

    raw_bytes = await file.read()
    if not raw_bytes:
        raise HTTPException(status_code=400, detail="Uploaded CSV file is empty.")
    if len(raw_bytes) > MAX_BATCH_BYTES:
        raise HTTPException(status_code=400, detail="CSV file exceeds the 2 MB size limit.")

    try:
        decoded = raw_bytes.decode("utf-8-sig")
    except UnicodeDecodeError:
        decoded = raw_bytes.decode("latin-1")

    reader = csv.DictReader(io.StringIO(decoded))
    if not reader.fieldnames:
        raise HTTPException(status_code=400, detail="CSV file must contain a header row.")

    fieldnames_clean = [f.strip() for f in reader.fieldnames if f is not None]
    lower_map = {f.lower(): f for f in reader.fieldnames if f is not None}

    resolved_text_col = None
    if text_column:
        resolved_text_col = lower_map.get(text_column.strip().lower())
        if not resolved_text_col:
            raise HTTPException(
                status_code=400,
                detail=f"Requested text column '{text_column}' not found. Available columns: {fieldnames_clean}",
            )
    else:
        for cand in CANDIDATE_TEXT_COLS:
            if cand in lower_map:
                resolved_text_col = lower_map[cand]
                break
        if not resolved_text_col:
            raise HTTPException(
                status_code=400,
                detail=f"Required SMS text column not found (expected one of {list(CANDIDATE_TEXT_COLS)}). Found: {fieldnames_clean}",
            )

    resolved_id_col = None
    if id_column:
        resolved_id_col = lower_map.get(id_column.strip().lower())
    else:
        for cand in CANDIDATE_ID_COLS:
            if cand in lower_map:
                resolved_id_col = lower_map[cand]
                break

    rows = list(reader)
    if not rows:
        raise HTTPException(status_code=400, detail="CSV file contains no data rows.")
    if len(rows) > MAX_BATCH_ROWS:
        raise HTTPException(
            status_code=400,
            detail=f"CSV contains {len(rows)} rows; maximum allowed per batch is {MAX_BATCH_ROWS}.",
        )

    valid_indices = []
    valid_texts = []
    parsed_rows = []
    for idx, row in enumerate(rows, start=1):
        msg_id = str(row.get(resolved_id_col) or f"row-{idx}").strip() if resolved_id_col else f"row-{idx}"
        msg_text = str(row.get(resolved_text_col) or "").strip()
        parsed_rows.append({"id": msg_id, "text": msg_text})
        if msg_text:
            valid_indices.append(idx - 1)
            valid_texts.append(msg_text)

    if not valid_texts:
        raise HTTPException(status_code=400, detail="All rows in the CSV had empty or missing SMS text.")

    try:
        batch_out = await run_in_threadpool(predict_sms_batch, valid_texts)
    except FileNotFoundError:
        raise HTTPException(
            status_code=503,
            detail="Trained SMS ML model artifact is unavailable on the server.",
        )

    pred_by_index = {
        row_idx: pred for row_idx, pred in zip(valid_indices, batch_out["predictions"])
    }

    results = []
    spam_count = 0
    ham_count = 0
    skipped_empty = 0

    for idx, item in enumerate(parsed_rows):
        pred = pred_by_index.get(idx)
        preview = item["text"][:120] + ("..." if len(item["text"]) > 120 else "")
        if pred is None:
            skipped_empty += 1
            results.append({
                "id": item["id"],
                "text_preview": "",
                "status": "skipped_empty",
                "label": None,
                "spam_probability": None,
                "top_signals": [],
            })
        else:
            if pred["label"] == "spam":
                spam_count += 1
            else:
                ham_count += 1
            results.append({
                "id": item["id"],
                "text_preview": preview,
                "status": "predicted",
                "label": pred["label"],
                "spam_probability": pred["spam_probability"],
                "top_signals": pred["top_signals"],
            })

    processed = spam_count + ham_count
    summary = {
        "total_rows": len(parsed_rows),
        "processed_rows": processed,
        "skipped_empty": skipped_empty,
        "spam_count": spam_count,
        "ham_count": ham_count,
        "spam_rate_pct": round((spam_count / processed) * 100, 2) if processed else 0.0,
        "model": batch_out["model"],
        "threshold": batch_out["threshold"],
        "batch_latency_ms": batch_out["batch_latency_ms"],
        "throughput_msgs_per_sec": batch_out["throughput_msgs_per_sec"],
        "text_column_used": resolved_text_col,
        "id_column_used": resolved_id_col or "auto_row_index",
        "privacy_note": "Uploaded CSV contents were processed in memory only and not persisted.",
    }

    if download:
        buf = io.StringIO()
        writer = csv.writer(buf)
        writer.writerow(["id", "status", "label", "spam_probability", "top_signals", "text_preview"])
        for r in results:
            writer.writerow([
                r["id"],
                r["status"],
                r["label"] if r["label"] is not None else "",
                r["spam_probability"] if r["spam_probability"] is not None else "",
                "; ".join(r["top_signals"]),
                r["text_preview"],
            ])
        buf.seek(0)
        return StreamingResponse(
            iter([buf.getvalue()]),
            media_type="text/csv",
            headers={"Content-Disposition": "attachment; filename=ai_scam_batch_predictions.csv"},
        )

    return {"summary": summary, "results": results}
