# Deploying BizMind AI

The app ships as a **single Docker service**: FastAPI serves the API under
`/api/*` and the compiled React frontend from `/`, so the whole thing runs from
one origin with no CORS setup.

## What the image contains

- Python 3.12 + all backend dependencies
- The production React build (`frontend/dist`), built during the image build
- The `all-MiniLM-L6-v2` embedding model, pre-downloaded so the first request
  doesn't stall

## Requirements

- **Memory:** at least **2 GB RAM**. `sentence-transformers` pulls in PyTorch
  and loads the embedding model into memory; 512 MB free tiers will OOM.
- **Secret:** `GROQ_API_KEY` — set it in the host's environment, never commit it.
- Optional: `GROQ_MODEL` (default `openai/gpt-oss-120b`),
  `ALLOWED_ORIGINS` (only needed for a split deploy).

## Known limitations of this build

- **Session state is in memory.** Uploaded data and its index live in the
  process. They are lost on restart, and the app must run as a **single
  instance** (do not scale to multiple replicas as-is). For multi-instance use,
  move `SESSIONS` and the FAISS index to a shared store.
- Per-session FAISS indexes accumulate under `faiss_index/` for the life of the
  instance. On platforms with an ephemeral filesystem this clears on restart.

---

## Test the container locally

```bash
# from bizzmind-ai/
docker build -t bizmind-ai .
docker run --rm -p 8000:8000 -e GROQ_API_KEY=your_key_here bizmind-ai
# open http://localhost:8000
```

## Deploy to Render (blueprint included)

1. Push the repo to GitHub.
2. In Render: **New +  →  Blueprint**, select the repo. It reads `render.yaml`.
3. Set `GROQ_API_KEY` in the service's **Environment** tab.
4. Deploy. Health check is `/api/health`.

## Deploy to Railway

1. Push to GitHub, then **New Project → Deploy from GitHub repo**.
   Railway auto-detects the `Dockerfile`.
2. Add a variable `GROQ_API_KEY` (and optionally `GROQ_MODEL`).
3. Under Settings, add a public domain. Railway sets `$PORT` automatically.

## Deploy to Fly.io

```bash
# from bizzmind-ai/ (Dockerfile is detected automatically)
fly launch --no-deploy            # answer no to Postgres/Redis
fly secrets set GROQ_API_KEY=your_key_here
fly scale memory 2048             # ensure 2 GB
fly deploy
```

---

## Note on the Streamlit app

`app.py` (the original Streamlit UI) is independent of this deploy. If you want
that hosted instead, Streamlit Community Cloud runs it directly from the repo —
but it is a separate service from the React build above.
