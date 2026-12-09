"""FastAPI backend for the BizMind AI React frontend.

Wraps the ingestion / agent / tools / report pipeline behind a small JSON +
multipart API and serves the React build. State (dataframe, metrics, agent) is
held in memory per session id, capped and TTL-evicted. For a single instance;
horizontal scaling needs a shared session store (e.g. Redis).

Run with:
    uvicorn api.main:app --reload --port 8000
from the ``bizzmind-ai`` directory.
"""

import os
import time
import uuid
import shutil
import logging
import tempfile
from collections import OrderedDict, deque

from dotenv import load_dotenv
from fastapi import (
    FastAPI, File, UploadFile, HTTPException, Request, Header, Depends,
)
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from starlette.background import BackgroundTask
from pydantic import BaseModel

from pipeline.ingestion import DataIngestionPipeline
from pipeline.vector_store import VectorStoreManager
from pipeline.agent import BizMindAgent
from pipeline.report import generate_weekly_report
from pipeline.tools.anomaly_detector import run_anomaly_detection, detect_anomalies_structured
from pipeline.tools.restock_predictor import run_restock_prediction, predict_restock_structured
from pipeline.tools.revenue_forecaster import run_revenue_forecast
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
# Config & limits (all overridable via environment)
# ------------------------------------------------------------------

MAX_UPLOAD_BYTES = int(os.environ.get("MAX_UPLOAD_MB", "5")) * 1024 * 1024
MAX_ROWS = int(os.environ.get("MAX_ROWS", "200000"))
SESSION_TTL_SECONDS = int(os.environ.get("SESSION_TTL_SECONDS", "3600"))
RATE_LIMIT_PER_MIN = int(os.environ.get("RATE_LIMIT_PER_MIN", "20"))

# Optional shared API key. When API_KEY is set, every data route requires a
# matching X-API-Key header. Unset (the default) leaves the API open so the
# public demo keeps working; set it in any real deployment.
API_KEY = os.environ.get("API_KEY", "").strip()


def require_api_key(x_api_key: str | None = Header(default=None)) -> None:
    """Gate data routes behind a shared API key when one is configured."""
    if API_KEY and x_api_key != API_KEY:
        raise HTTPException(status_code=401, detail="Invalid or missing API key.")


_rate_hits: dict[str, deque] = {}


def rate_limit(request: Request) -> None:
    """In-process sliding-window rate limit, per client IP.

    Guards the LLM / compute-heavy routes against abuse and runaway Groq cost.
    In-process only: with more than one instance this must move to a shared
    store (e.g. Redis). Disabled when RATE_LIMIT_PER_MIN <= 0.
    """
    if RATE_LIMIT_PER_MIN <= 0:
        return
    ip = request.client.host if request.client else "unknown"
    now = time.time()
    hits = _rate_hits.setdefault(ip, deque())
    while hits and now - hits[0] > 60:
        hits.popleft()
    if len(hits) >= RATE_LIMIT_PER_MIN:
        raise HTTPException(
            status_code=429,
            detail="Too many requests. Please slow down and retry shortly.",
        )
    hits.append(now)


# Shared dependency set for data routes: auth gate + rate limit.
PROTECTED = [Depends(require_api_key), Depends(rate_limit)]

# ------------------------------------------------------------------
# In-memory session store
# ------------------------------------------------------------------

# session_id -> {"df", "metrics", "agent", "created_at", "last_seen"}.
# OrderedDict so we can track recency: most-recently-used moves to the end,
# so eviction (from the front) removes the least-recently-used session.
SESSIONS: "OrderedDict[str, dict]" = OrderedDict()

# Cap how many sessions we hold in memory at once. Each session keeps a
# dataframe + agent (and a lazily-built on-disk FAISS index), so without a cap a
# long-lived instance leaks memory and disk. Eviction is least-recently-used:
# an active user is never bumped by a newcomer — only the most idle session goes.
# Combined with the idle TTL below. Override with MAX_SESSIONS.
MAX_SESSIONS = int(os.environ.get("MAX_SESSIONS", "50"))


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
    """Evict least-recently-used sessions until we're within MAX_SESSIONS."""
    while len(SESSIONS) > MAX_SESSIONS:
        lru = next(iter(SESSIONS))  # front = least recently used
        logger.info("Evicting least-recently-used session %s (cap %d).", lru[:8], MAX_SESSIONS)
        _evict_session(lru)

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
    # Idle timeout: expire only after SESSION_TTL_SECONDS of *inactivity*, so an
    # actively-used session never expires out from under the user.
    if SESSION_TTL_SECONDS > 0 and (time.time() - session.get("last_seen", 0)) > SESSION_TTL_SECONDS:
        _evict_session(session_id)
        raise HTTPException(status_code=404, detail="Session expired after inactivity. Upload data again.")
    session["last_seen"] = time.time()
    SESSIONS.move_to_end(session_id)  # mark most-recently-used for LRU eviction
    return session


def _build_session(csv_path: str) -> str:
    """Run the full ingestion pipeline and register a new session."""
    pipeline = DataIngestionPipeline()
    df = pipeline.load_csv(csv_path)
    df = pipeline.clean_data(df)
    if len(df) > MAX_ROWS:
        raise ValueError(
            f"Dataset too large: {len(df):,} rows (limit {MAX_ROWS:,}). "
            "Please upload a smaller date range."
        )
    df = pipeline.add_features(df)
    metrics = pipeline.get_summary_stats(df)
    chunks = pipeline.to_text_chunks(df)

    session_id = str(uuid.uuid4())
    index_path = os.path.join("faiss_index", session_id)
    vsm = VectorStoreManager(index_path=index_path)
    vsm.build_store(chunks)

    agent = BizMindAgent(df, vsm)
    now = time.time()
    SESSIONS[session_id] = {
        "df": df, "metrics": metrics, "agent": agent,
        "created_at": now, "last_seen": now,
    }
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


# ------------------------------------------------------------------
# Endpoints
# ------------------------------------------------------------------

@app.get("/api/health")
def health():
    return {"status": "ok", "sessions": len(SESSIONS)}


@app.post("/api/demo", dependencies=PROTECTED)
def load_demo():
    demo_path = os.path.join(os.path.dirname(__file__), "..", "data", "mock_store.csv")
    demo_path = os.path.abspath(demo_path)
    if not os.path.exists(demo_path):
        from data.generate_mock import generate_data
        generate_data()
    session_id = _build_session(demo_path)
    payload = _dashboard_payload(SESSIONS[session_id])
    return {"session_id": session_id, **payload}


@app.post("/api/upload", dependencies=PROTECTED)
async def upload(file: UploadFile = File(...)):
    if not (file.filename or "").lower().endswith(".csv"):
        raise HTTPException(status_code=400, detail="Please upload a .csv file.")

    # Stream to a temp file with a hard size cap so a huge upload can't OOM us.
    suffix = os.path.splitext(file.filename)[1] or ".csv"
    too_large = False
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp_path = tmp.name
        size = 0
        while True:
            chunk = await file.read(1024 * 1024)
            if not chunk:
                break
            size += len(chunk)
            if size > MAX_UPLOAD_BYTES:
                too_large = True
                break
            tmp.write(chunk)

    if too_large:
        os.unlink(tmp_path)
        raise HTTPException(
            status_code=413,
            detail=f"File too large (max {MAX_UPLOAD_BYTES // (1024 * 1024)} MB).",
        )

    try:
        session_id = _build_session(tmp_path)
    except ValueError as exc:
        # Expected, user-facing validation errors (bad schema, too big, empty).
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception as exc:
        logger.error("Upload failed: %s", exc, exc_info=True)
        raise HTTPException(status_code=400, detail=f"Could not process CSV: {exc}")
    finally:
        if os.path.exists(tmp_path):
            os.unlink(tmp_path)

    payload = _dashboard_payload(SESSIONS[session_id])
    return {"session_id": session_id, **payload}


@app.get("/api/dashboard/{session_id}", dependencies=[Depends(require_api_key)])
def dashboard(session_id: str):
    session = _get_session(session_id)
    return _dashboard_payload(session)


@app.post("/api/chat", dependencies=PROTECTED)
def chat(req: ChatRequest):
    session = _get_session(req.session_id)
    agent: BizMindAgent = session["agent"]
    lang = normalize_lang(req.language)

    prompt = req.message
    if lang == "hi":
        prompt = f"{req.message}\n\n(Please answer fully in Hindi.)"

    answer, trace = agent.run_query(prompt, thread_id=req.session_id)
    return {"answer": answer, "trace": trace}


@app.get("/api/alerts/{session_id}", dependencies=PROTECTED)
def alerts(session_id: str, language: str = "en"):
    session = _get_session(session_id)
    df = session["df"]
    lang = normalize_lang(language)

    # Severity comes straight from the structured records (computed from the
    # statistics), not guessed by parsing display text.
    anomalies = detect_anomalies_structured(df, "all")
    restock = predict_restock_structured(df, "all")

    if lang == "hi":
        for item in anomalies:
            item["text"] = translate(item["text"], "hi")
        for item in restock:
            item["text"] = translate(item["text"], "hi")

    return {"anomalies": anomalies, "restock": restock}


@app.post("/api/report/{session_id}", dependencies=PROTECTED)
def report(session_id: str):
    session = _get_session(session_id)
    df = session["df"]

    forecast = run_revenue_forecast(df, "next week")
    anom = run_anomaly_detection(df, "all")
    restk = run_restock_prediction(df, "all")

    insights_text = (
        f"Next Week Forecast:\n{forecast}\n\n"
        f"Anomalies:\n{anom}\n\n"
        f"Restock Alerts:\n{restk}"
    )
    pdf_path = generate_weekly_report(df, insights_text)
    logger.info("PDF report generated: %s", pdf_path)
    # Delete the unique temp PDF after it's streamed, so reports/ doesn't grow.
    return FileResponse(
        pdf_path,
        media_type="application/pdf",
        filename="BizMind_Weekly_Report.pdf",
        background=BackgroundTask(os.remove, pdf_path),
    )


@app.post("/api/translate", dependencies=PROTECTED)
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
