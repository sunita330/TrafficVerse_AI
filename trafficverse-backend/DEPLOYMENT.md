# TrafficVerse AI — Deployment Guide (Phase 12)

This covers deploying the backend (Render or Railway) and connecting
it to the frontend already on Vercel.

## Before you deploy

Decide your model situation first — this affects everything downstream:
- **CPU-only, stock weights** (default in this project): works on any
  of the options below, slower inference (~50-150ms/frame on a small
  CPU instance rather than the ~2ms GPU figure quoted in the
  architecture doc).
- **GPU**: Render and Railway's standard tiers are CPU-only. For GPU
  you'd need a different provider (e.g. a GPU-enabled VM on AWS/GCP/
  Lambda Labs) — out of scope for this guide, ask if you need it
  scoped separately.

---

## Option A: Render

### 1. Database — Render PostgreSQL
1. Render dashboard → **New** → **PostgreSQL**.
2. Name it (e.g. `trafficverse-db`), pick a region close to your
   backend's region (same region = lower latency, sometimes free
   internal networking).
3. Once created, copy the **Internal Database URL** — looks like
   `postgresql://user:pass@host/dbname`. Use the *internal* URL if
   your backend is also on Render (faster, no egress cost); use the
   *external* URL only if connecting from outside Render.

### 2. Backend — Render Web Service
1. Push this repo to GitHub (Render deploys from a connected repo).
2. Render dashboard → **New** → **Web Service** → connect your repo.
3. **Root directory**: `backend`
4. **Runtime**: Docker (Render will pick up the `Dockerfile` in `backend/` automatically since Root Directory is set to it)
5. **Environment variables** (Render dashboard → Environment):
   ```
   DATABASE_URL=<the Internal Database URL from step 1>
   MODEL_PATH=models/yolo11n.pt
   DEVICE=cpu
   CORS_ORIGINS=https://your-app.vercel.app
   ANTHROPIC_API_KEY=<optional — leave blank for template-fallback copilot>
   ```
6. **Health check path**: `/health` (Render uses this to know the
   service is actually up — matches the `HEALTHCHECK` already in the
   Dockerfile).
7. Deploy. First deploy will be slow (~5-10 min) — it's building the
   Docker image with OpenCV/PaddleOCR/Ultralytics, which are large.
8. Once live, run the one-time table creation. Render's dashboard has
   a **Shell** tab for web services — open it and run:
   ```bash
   python init_db.py
   ```
   (Only needed once, ever, per database — it's idempotent if you run
   it again by accident, since `create_all` skips existing tables.)
9. Confirm it's up: `https://your-service.onrender.com/health` should
   return `{"status":"ok",...}`.

### Render free-tier note
Render's free web services spin down after inactivity and take ~30-60s
to wake on the next request — fine for a demo/hackathon, not for a
24/7 production deployment. Upgrade to a paid instance type if you
need it always-on.

---

## Option B: Railway

### 1. Database — Railway PostgreSQL
1. Railway dashboard → **New Project** → **Provision PostgreSQL**.
2. Railway auto-generates `DATABASE_URL` as a variable on that service
   — you'll reference it from the backend service via Railway's
   variable-reference syntax (next step), not by copy-pasting it.

### 2. Backend — Railway service from this repo
1. Same project → **New** → **GitHub Repo** → select this repo.
2. **Settings → Root Directory**: `backend`
3. Railway auto-detects the `Dockerfile` and builds from it.
4. **Variables** tab — add:
   ```
   DATABASE_URL=${{Postgres.DATABASE_URL}}
   MODEL_PATH=models/yolo11n.pt
   DEVICE=cpu
   CORS_ORIGINS=https://your-app.vercel.app
   ANTHROPIC_API_KEY=
   ```
   The `${{Postgres.DATABASE_URL}}` syntax references the Postgres
   service's own URL automatically — Railway resolves this at deploy
   time, so you never hardcode credentials.
5. **Settings → Networking → Generate Domain** to get a public URL.
6. **Settings → Healthcheck Path**: `/health`
7. Deploy, then use Railway's **Shell** (or `railway run` via the CLI
   locally) to run `python init_db.py` once.

---

## Connecting the Vercel frontend to your deployed backend

`index.html` reads the backend URL from one place:
```js
const API_BASE = window.TRAFFICVERSE_API_BASE || 'http://localhost:8000';
```

You have two ways to point it at your real deployed backend, in order
of how little you need to touch the file:

**Option 1 — set it before the page loads (no file edit needed).**
If your Vercel project has an `index.html` plus maybe a tiny loader,
add one line before this script runs:
```html
<script>window.TRAFFICVERSE_API_BASE = 'https://your-service.onrender.com';</script>
```

**Option 2 — edit the one constant directly** in `index.html`:
```js
const API_BASE = 'https://your-service.onrender.com';
```

Either way, redeploy on Vercel (push to your connected branch, or
`vercel --prod` if using the CLI) and the live site will call your
real backend.

### CORS — the most common deployment gotcha
The backend's `CORS_ORIGINS` env var must list your **exact** Vercel
URL (including `https://`, no trailing slash), e.g.:
```
CORS_ORIGINS=https://trafficverse-ai.vercel.app
```
If you have a preview-deployment domain too (Vercel gives every PR/
branch its own URL), add that as well, comma-separated:
```
CORS_ORIGINS=https://trafficverse-ai.vercel.app,https://trafficverse-ai-git-feature.vercel.app
```
A mismatch here is the #1 cause of "it works locally but not in
production" — the browser console will show a CORS error naming the
exact origin that was rejected, which tells you exactly what to add.

---

## Verifying the full deployment

1. `curl https://your-backend-url/health` → should return `{"status":"ok",...}`
2. Open your Vercel URL, go to the Detection section, upload a real
   image, open browser DevTools → Network tab, confirm the `POST
   .../api/detect` call succeeds (status 200, not a CORS error or
   timeout).
3. Check the Risk section — the gauge and zone rows should reflect
   whatever's actually in your (probably still empty) database. An
   empty database is expected to show baseline scores everywhere —
   that's correct behavior (see `risk_engine.py`'s `BASELINE_SCORE`),
   not a bug.
4. Try the AI Copilot — if `ANTHROPIC_API_KEY` isn't set, you'll get
   `used_llm: false` and a real (non-LLM) data summary, which is
   expected, not broken.

## What this guide does NOT cover
- GPU-backed deployment (see note at top).
- A managed/separate RTSP camera ingestion pipeline (Phase 1's
  architecture diagram lists "47 live cameras" — this backend accepts
  uploads via `/api/detect`; wiring a live RTSP stream into the same
  pipeline is a meaningfully different task involving a long-running
  video-consumer process, not just a REST endpoint — flag if you want
  this scoped separately).
- Horizontal scaling / load balancing multiple backend instances
  behind one Postgres — fine for a single instance as configured here.
