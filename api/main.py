"""FastAPI backend for the BizMind AI React frontend.

Wraps the existing ingestion / agent / tools / report pipeline behind a small
JSON + multipart API. State (dataframe, metrics, agent) is held in memory per
session id, mirroring the Streamlit session model. This is intended for local,
single-user use.

Run with:
    uvicorn api.main:app --reload --port 8000
from the ``bizzmind-ai`` directory.
"""

import os
import uuid
import shutil
import logging
import tempfile
from typing import Optional

import pandas as pd
from dotenv import load_dotenv
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from pipeline.ingestion import DataIngestionPipeline
from pipeline.vector_store import VectorStoreManager
from pipeline.agent import BizMindAgent
from pipeline.report import generate_weekly_report
from pipeline.tools.anomaly_detector import detect_anomalies, set_context_df as set_anom
from pipeline.tools.restock_predictor import predict_restock, set_context_df as set_rest
from pipeline.tools.revenue_forecaster import forecast_revenue, set_context_df as set_rev
from utils.translator import translate, normalize_lang

load_dotenv()

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("bizmind.api")

app = FastAPI(title="BizMind AI API", version="1.0.0")

# In production the frontend is served from this same origin, so CORS is not
# needed. For a split deploy (or local dev on a different port), set
# ALLOWED_ORIGINS to a comma-separated list of frontend URLs.
_DEFAULT_ORIGINS = [
    "http://localhost:5173",
    "http://127.0.0.1:5173",
    "http://localhost:5174",
    "http://localhost:4173",
]
_env_origins = os.environ.get("ALLOWED_ORIGINS", "").strip()
ALLOWED_ORIGINS = (
    [o.strip() for o in _env_origins.split(",") if o.strip()]
    if _env_origins
    else _DEFAULT_ORIGINS
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ------------------------------------------------------------------
# In-memory session store
# ------------------------------------------------------------------

# session_id -> {"df": DataFrame, "metrics": dict, "agent": BizMindAgent}
SESSIONS: dict[str, dict] = {}

# Cap how many sessions we hold in memory at once. Each session keeps a
# dataframe + agent (and an on-disk FAISS index), so without a cap a long-lived
# instance leaks memory and disk as people try the demo. Oldest is evicted
# first. Override with MAX_SESSIONS.
MAX_SESSIONS = int(os.environ.get("MAX_SESSIONS", "3"))


def _evict_session(session_id: str) -> None:
    """Drop a session from memory and remove its on-disk FAISS index."""
    SESSIONS.pop(session_id, None)
    index_dir = os.path.join("faiss_index", session_id)
    try:
        if os.path.isdir(index_dir):
            shutil.rmtree(index_dir, ignore_errors=True)
    except Exception:
        logger.warning("Could not remove index dir for %s", session_id[:8])


def _enforce_session_cap() -> None:
    """Evict the oldest sessions until we're within MAX_SESSIONS."""
    while len(SESSIONS) > MAX_SESSIONS:
        oldest = next(iter(SESSIONS))
        logger.info("Evicting oldest session %s (cap %d).", oldest[:8], MAX_SESSIONS)
        _evict_session(oldest)

DAY_ORDER = ["Monday", "Tuesday", "Wednesday", "Thursday",
             "Friday", "Saturday", "Sunday"]


# ------------------------------------------------------------------
# Request / response models
# ------------------------------------------------------------------

class ChatRequest(BaseModel):
    session_id: str
    message: str
    language: str = "en"


class TranslateRequest(BaseModel):
    text: str
    target_lang: str = "hi"


# ------------------------------------------------------------------
# Helpers
# ------------------------------------------------------------------

def _get_session(session_id: str) -> dict:
    session = SESSIONS.get(session_id)
    if session is None:
        raise HTTPException(status_code=404, detail="Session not found. Upload data again.")
    return session


def _build_session(csv_path: str) -> str:
    """Run the full ingestion pipeline and register a new session."""
    pipeline = DataIngestionPipeline()
    df = pipeline.load_csv(csv_path)
    df = pipeline.clean_data(df)
    df = pipeline.add_features(df)
    metrics = pipeline.get_summary_stats(df)
    chunks = pipeline.to_text_chunks(df)

    session_id = str(uuid.uuid4())
    index_path = os.path.join("faiss_index", session_id)
    vsm = VectorStoreManager(index_path=index_path)
    vsm.build_store(chunks)

    agent = BizMindAgent(df, vsm)
    SESSIONS[session_id] = {"df": df, "metrics": metrics, "agent": agent}
    _enforce_session_cap()
    logger.info("Session %s built. Rows: %d (live sessions: %d)",
                session_id[:8], len(df), len(SESSIONS))
    return session_id


def _dashboard_payload(session: dict) -> dict:
    """Serialise metrics and chart series for the dashboard."""
    df = session["df"]
    metrics = session["metrics"]

    day_rev = (
        df.groupby("day_of_week")["revenue"].sum()
        .reindex(DAY_ORDER).fillna(0).reset_index()
    )
    revenue_by_day = [
        {"label": r["day_of_week"], "value": round(float(r["revenue"]), 2)}
        for _, r in day_rev.iterrows()
    ]

    top_products = (
        df.groupby("product")["revenue"].sum()
        .sort_values(ascending=False).head(10).reset_index()
    )
    top_products_series = [
        {"label": r["product"], "value": round(float(r["revenue"]), 2)}
        for _, r in top_products.iterrows()
    ]

    trend = df.groupby("date")["revenue"].sum().reset_index().sort_values("date")
    revenue_trend = [
        {"label": r["date"].strftime("%Y-%m-%d"), "value": round(float(r["revenue"]), 2)}
        for _, r in trend.iterrows()
    ]

    pay = df.groupby("payment_mode")["revenue"].sum().reset_index()
    payment_split = [
        {"label": r["payment_mode"], "value": round(float(r["revenue"]), 2)}
        for _, r in pay.iterrows()
    ]

    cat = (
        df.groupby("category")["revenue"].sum()
        .sort_values(ascending=False).reset_index()
    )
    category_performance = [
        {"label": r["category"], "value": round(float(r["revenue"]), 2)}
        for _, r in cat.iterrows()
    ]

    return {
        "metrics": {
            "total_revenue": round(float(metrics["total_revenue"]), 2),
            "total_orders": int(metrics["total_orders"]),
            "unique_customers": int(metrics["unique_customers"]),
            "unique_products": int(metrics["unique_products"]),
            "date_range": metrics["date_range"],
            "top_product": metrics["top_product"],
            "top_category": metrics["top_category"],
        },
        "charts": {
            "revenue_by_day": revenue_by_day,
            "top_products": top_products_series,
            "revenue_trend": revenue_trend,
            "payment_split": payment_split,
            "category_performance": category_performance,
        },
    }


def _alert_lines(text: str) -> list[dict]:
    """Turn a newline-delimited tool output into tagged alert lines."""
    lines = []
    for raw in text.splitlines():
        line = raw.strip()
        if not line:
            continue
        upper = line.upper()
        if "HIGH" in upper or "RESTOCK NOW" in upper:
            severity = "high"
        elif "MEDIUM" in upper or "ORDER WITHIN" in upper:
            severity = "medium"
        else:
            severity = "low"
        lines.append({"severity": severity, "text": line})
    return lines


# ------------------------------------------------------------------
# Endpoints
# ------------------------------------------------------------------

@app.get("/api/health")
def health():
    return {"status": "ok", "sessions": len(SESSIONS)}


@app.post("/api/demo")
def load_demo():
    demo_path = os.path.join(os.path.dirname(__file__), "..", "data", "mock_store.csv")
    demo_path = os.path.abspath(demo_path)
    if not os.path.exists(demo_path):
        from data.generate_mock import generate_data
        generate_data()
    session_id = _build_session(demo_path)
    payload = _dashboard_payload(SESSIONS[session_id])
    return {"session_id": session_id, **payload}


@app.post("/api/upload")
async def upload(file: UploadFile = File(...)):
    if not file.filename.lower().endswith(".csv"):
        raise HTTPException(status_code=400, detail="Please upload a .csv file.")

    suffix = os.path.splitext(file.filename)[1] or ".csv"
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(await file.read())
        tmp_path = tmp.name
    try:
        session_id = _build_session(tmp_path)
    except Exception as exc:
        logger.error("Upload failed: %s", exc, exc_info=True)
        raise HTTPException(status_code=400, detail=f"Could not process CSV: {exc}")
    finally:
        os.unlink(tmp_path)

    payload = _dashboard_payload(SESSIONS[session_id])
    return {"session_id": session_id, **payload}


@app.get("/api/dashboard/{session_id}")
def dashboard(session_id: str):
    session = _get_session(session_id)
    return _dashboard_payload(session)


@app.post("/api/chat")
def chat(req: ChatRequest):
    session = _get_session(req.session_id)
    agent: BizMindAgent = session["agent"]
    lang = normalize_lang(req.language)

    prompt = req.message
    if lang == "hi":
        prompt = f"{req.message}\n\n(Please answer fully in Hindi.)"

    answer, trace = agent.run_query(prompt, thread_id=req.session_id)
    return {"answer": answer, "trace": trace}


@app.get("/api/alerts/{session_id}")
def alerts(session_id: str, language: str = "en"):
    session = _get_session(session_id)
    df = session["df"]
    lang = normalize_lang(language)

    set_anom(df)
    anomalies_raw = detect_anomalies.invoke({"product_name": "all"})
    set_rest(df)
    restock_raw = predict_restock.invoke({"product_name": "all"})

    if lang == "hi":
        anomalies_raw = translate(anomalies_raw, "hi")
        restock_raw = translate(restock_raw, "hi")

    return {
        "anomalies": _alert_lines(anomalies_raw),
        "restock": _alert_lines(restock_raw),
    }


@app.post("/api/report/{session_id}")
def report(session_id: str):
    session = _get_session(session_id)
    df = session["df"]

    set_rev(df)
    forecast = forecast_revenue.invoke({"timeframe": "next week"})
    set_anom(df)
    anom = detect_anomalies.invoke({"product_name": "all"})
    set_rest(df)
    restk = predict_restock.invoke({"product_name": "all"})

    insights_text = (
        f"Next Week Forecast:\n{forecast}\n\n"
        f"Anomalies:\n{anom}\n\n"
        f"Restock Alerts:\n{restk}"
    )
    pdf_path = generate_weekly_report(df, insights_text)
    logger.info("PDF report generated: %s", pdf_path)
    return FileResponse(
        pdf_path,
        media_type="application/pdf",
        filename=os.path.basename(pdf_path),
    )


@app.post("/api/translate")
def translate_text(req: TranslateRequest):
    return {"text": translate(req.text, req.target_lang)}


# ------------------------------------------------------------------
# Static frontend (single-service deploy)
# ------------------------------------------------------------------
# When a production build exists at frontend/dist, serve it from the root so
# the whole app runs from one origin. Mounted last, so /api/* routes win.
# In local dev the build is absent and this is skipped — use the Vite server.

_FRONTEND_DIST = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "frontend", "dist")
)
if os.path.isdir(_FRONTEND_DIST):
    app.mount(
        "/",
        StaticFiles(directory=_FRONTEND_DIST, html=True),
        name="frontend",
    )
    logger.info("Serving frontend build from %s", _FRONTEND_DIST)
else:
    logger.info("No frontend build found at %s — API only.", _FRONTEND_DIST)
