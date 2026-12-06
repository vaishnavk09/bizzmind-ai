# BizMind AI — React frontend

A Vite + React + TypeScript interface for the BizMind AI backend.

## Running

The frontend talks to the FastAPI backend. Start both from the `bizzmind-ai`
directory.

**1. Backend** (serves the pipeline on port 8000):

```bash
pip install -r requirements.txt
uvicorn api.main:app --reload --port 8000
```

Make sure `.env` contains a valid `GROQ_API_KEY`.

**2. Frontend** (dev server on port 5173, proxies `/api` to the backend):

```bash
cd frontend
npm install
npm run dev
```

Open http://localhost:5173.

## What's here

- **Dashboard** — revenue, orders, customers, and five charts rendered with Recharts.
- **Assistant** — chat with the ReAct agent; tool traces are collapsible per answer.
- **Alerts** — anomaly detection and restock predictions, severity-coded.
- **Report** — downloads the generated weekly PDF.
- **Language** — an English / हिंदी toggle. UI strings come from `src/i18n.ts`;
  agent answers and alert text are translated on the backend via the Groq model.

## Design

Editorial type system: Fraunces (display), Inter (UI), Noto Sans Devanagari
(Hindi). Warm paper background, a single deep-green accent, muted data tones.
No emojis. Tokens live at the top of `src/styles.css`.
