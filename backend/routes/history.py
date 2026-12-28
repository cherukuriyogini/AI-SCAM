import json
import re
import sqlite3
from pathlib import Path
from typing import List, Optional
from fastapi import APIRouter, Header, HTTPException, Query
from models.schemas import (
    AnalyzeResponse,
    HistoryItem,
    IndicatorItem,
    RiskBreakdown,
    ExtractedEntities,
    UrlSecurityAnalysis
)

router = APIRouter(prefix="/api/history", tags=["History"])

# SQLite DB Path
DB_DIR = Path(__file__).resolve().parent.parent
DB_PATH = DB_DIR / "scam_history.db"

# In-memory fallback keyed by session_id if disk SQLite is restricted
_memory_fallback: List[tuple] = []

SESSION_ID_PATTERN = re.compile(r"^[A-Za-z0-9_-]{8,128}$")


def normalize_session_id(raw_session_id: Optional[str]) -> Optional[str]:
    """Validate and normalize caller session ID for strict history isolation."""
    if not raw_session_id:
        return None
    cleaned = raw_session_id.strip()
    if not SESSION_ID_PATTERN.match(cleaned):
        return None
    return cleaned


def get_db_connection():
    conn = sqlite3.connect(str(DB_PATH))
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    try:
        with get_db_connection() as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS analyses (
                    id TEXT PRIMARY KEY,
                    session_id TEXT DEFAULT 'legacy-unscoped',
                    input_type TEXT,
                    input_text TEXT,
                    risk_score INTEGER,
                    risk_level TEXT,
                    category TEXT,
                    confidence INTEGER,
                    summary TEXT,
                    indicators_json TEXT,
                    risk_breakdown_json TEXT,
                    recommended_actions_json TEXT,
                    safety_tips_json TEXT,
                    extracted_entities_json TEXT,
                    url_security_json TEXT,
                    analysis_engine TEXT,
                    created_at TEXT
                )
            """)
            cols = {row["name"] for row in conn.execute("PRAGMA table_info(analyses)").fetchall()}
            if "session_id" not in cols:
                conn.execute("ALTER TABLE analyses ADD COLUMN session_id TEXT DEFAULT 'legacy-unscoped'")
            conn.commit()
    except Exception as e:
        print(f"Warning: SQLite init failed, using in-memory store: {e}")


# Run schema init
init_db()


def add_history_entry(item: AnalyzeResponse, session_id: Optional[str] = None) -> Optional[HistoryItem]:
    """Persist scan history scoped to the caller's session_id; skip if unscoped."""
    scoped_session = normalize_session_id(session_id)
    if not scoped_session:
        return None

    hist_item = HistoryItem(
        id=item.id,
        input_type=item.input_type,
        input_text=item.input_text,
        risk_score=item.risk_score,
        risk_level=item.risk_level,
        category=item.category,
        confidence=item.confidence,
        summary=item.summary,
        indicators=item.indicators,
        risk_breakdown=item.risk_breakdown,
        recommended_actions=item.recommended_actions,
        safety_tips=item.safety_tips,
        extracted_entities=item.extracted_entities,
        url_security=item.url_security,
        analysis_engine=item.analysis_engine,
        created_at=item.created_at
    )

    try:
        with get_db_connection() as conn:
            conn.execute("""
                INSERT OR REPLACE INTO analyses (
                    id, session_id, input_type, input_text, risk_score, risk_level, category, confidence,
                    summary, indicators_json, risk_breakdown_json, recommended_actions_json,
                    safety_tips_json, extracted_entities_json, url_security_json,
                    analysis_engine, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                item.id,
                scoped_session,
                item.input_type,
                item.input_text,
                item.risk_score,
                item.risk_level,
                item.category,
                item.confidence,
                item.summary,
                json.dumps([i.model_dump() for i in item.indicators]),
                json.dumps(item.risk_breakdown.model_dump()),
                json.dumps(item.recommended_actions),
                json.dumps(item.safety_tips),
                json.dumps(item.extracted_entities.model_dump()),
                json.dumps(item.url_security.model_dump() if item.url_security else None),
                item.analysis_engine,
                item.created_at
            ))
            conn.commit()
    except Exception as e:
        print(f"SQLite insert fallback: {e}")
        _memory_fallback.insert(0, (scoped_session, hist_item))

    return hist_item


def row_to_history_item(row) -> HistoryItem:
    indicators_raw = json.loads(row["indicators_json"] or "[]")
    indicators = [IndicatorItem(**i) for i in indicators_raw]

    breakdown_raw = json.loads(row["risk_breakdown_json"] or "{}")
    risk_breakdown = RiskBreakdown(**breakdown_raw)

    entities_raw = json.loads(row["extracted_entities_json"] or "{}")
    entities = ExtractedEntities(**entities_raw)

    url_sec_raw = json.loads(row["url_security_json"] or "null")
    url_sec = UrlSecurityAnalysis(**url_sec_raw) if url_sec_raw else None

    return HistoryItem(
        id=row["id"],
        input_type=row["input_type"] or "message",
        input_text=row["input_text"] or "",
        risk_score=row["risk_score"] or 0,
        risk_level=row["risk_level"] or "LOW",
        category=row["category"] or "General",
        confidence=row["confidence"] or 80,
        summary=row["summary"] or "",
        indicators=indicators,
        risk_breakdown=risk_breakdown,
        recommended_actions=json.loads(row["recommended_actions_json"] or "[]"),
        safety_tips=json.loads(row["safety_tips_json"] or "[]"),
        extracted_entities=entities,
        url_security=url_sec,
        analysis_engine=row["analysis_engine"] or "Pattern & Heuristic AI Engine",
        created_at=row["created_at"] or ""
    )


@router.get("", response_model=List[HistoryItem])
async def get_history(
    search: Optional[str] = Query(None, description="Search keyword in text or summary"),
    risk_level: Optional[str] = Query(None, description="Filter by HIGH, MEDIUM, LOW, SAFE"),
    category: Optional[str] = Query(None, description="Filter by scam category"),
    x_session_id: Optional[str] = Header(None, alias="X-Session-ID"),
):
    scoped_session = normalize_session_id(x_session_id)
    if not scoped_session:
        # Never expose shared or other users' private scan history to unscoped callers
        return []

    try:
        with get_db_connection() as conn:
            rows = conn.execute(
                "SELECT * FROM analyses WHERE session_id = ? ORDER BY created_at DESC LIMIT 100",
                (scoped_session,),
            ).fetchall()
            items = [row_to_history_item(r) for r in rows]
    except Exception:
        items = [item for sess, item in _memory_fallback if sess == scoped_session]

    # Apply in-memory filtering
    if risk_level:
        items = [h for h in items if h.risk_level.upper() == risk_level.upper()]
    if category:
        items = [h for h in items if category.lower() in h.category.lower()]
    if search:
        s = search.lower()
        items = [
            h for h in items
            if s in h.input_text.lower() or s in h.summary.lower() or s in h.category.lower()
        ]
    return items


@router.delete("/{item_id}")
async def delete_history_item(
    item_id: str,
    x_session_id: Optional[str] = Header(None, alias="X-Session-ID"),
):
    scoped_session = normalize_session_id(x_session_id)
    if not scoped_session:
        raise HTTPException(status_code=403, detail="Valid X-Session-ID header required to delete history entries.")

    try:
        with get_db_connection() as conn:
            cur = conn.execute(
                "DELETE FROM analyses WHERE id = ? AND session_id = ?",
                (item_id, scoped_session),
            )
            conn.commit()
            if cur.rowcount == 0:
                raise HTTPException(status_code=404, detail="History entry not found for this session.")
    except HTTPException:
        raise
    except Exception:
        global _memory_fallback
        before = len(_memory_fallback)
        _memory_fallback = [
            pair for pair in _memory_fallback
            if not (pair[0] == scoped_session and pair[1].id == item_id)
        ]
        if len(_memory_fallback) == before:
            raise HTTPException(status_code=404, detail="History entry not found for this session.")

    return {"success": True, "message": f"Deleted analysis {item_id}"}


@router.delete("")
async def clear_all_history(
    x_session_id: Optional[str] = Header(None, alias="X-Session-ID"),
):
    scoped_session = normalize_session_id(x_session_id)
    if not scoped_session:
        raise HTTPException(status_code=403, detail="Valid X-Session-ID header required to clear history.")

    try:
        with get_db_connection() as conn:
            conn.execute("DELETE FROM analyses WHERE session_id = ?", (scoped_session,))
            conn.commit()
    except Exception:
        global _memory_fallback
        _memory_fallback = [pair for pair in _memory_fallback if pair[0] != scoped_session]

    return {"success": True, "message": "Session history cleared."}
