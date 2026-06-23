# Frontend wiring — what changed in `index.html`

Only the following pieces were touched. Everything else (CSS, layout,
animations, the 3D twin, heatmap, copilot, officer dashboard, evidence
canvas) is untouched.

## 1. API config (new, ~7 lines, right after `<body>`)
```js
const API_BASE = window.TRAFFICVERSE_API_BASE || 'http://localhost:8000';
```
Change this one line (or set `window.TRAFFICVERSE_API_BASE` before the
page loads) to point at your deployed backend.

## 2. Detection module (`handleFile()`)
- Old: `handleFile(){simulateDetection()}` — always fake.
- New: `handleFile()` is now `async`, POSTs the real uploaded file to
  `${API_BASE}/api/detect`, and on success:
  - Replaces the canvas overlay boxes (`DBOXES`) with real bounding
    boxes from the YOLO response (scaled into the canvas's existing
    0–1 relative coordinate system — `drawDetection()` itself is
    **unmodified**, it just now draws real boxes).
  - Replaces `v-list` with real violations via new `renderViolationList()`.
  - Replaces `plate-grid` with real OCR plate reads via new `renderPlateGrid()`
    (only when at least one plate was actually read — otherwise the
    demo cards stay as-is rather than showing an empty grid).
  - Updates `fps-disp` with the real FPS/inference time.
  - On network failure, shows an inline error in `v-list` instead of
    failing silently (`is the backend running at ${API_BASE}?`).
- `simulateDetection()` (bound to the **"▶ Simulate detection"** button)
  is untouched — that's a deliberate offline demo mode, not a bug.
- `clearDetect()` is untouched.

## 3. Hero metrics (`startHeroCounters()`)
- Old: 4 hardcoded targets (`12847`, `98.3`, `47`, `2.1`) animated with
  a count-up easing function.
- New: same count-up animation now runs **twice** — once immediately
  with the old hardcoded numbers (so the page never looks broken or
  stalled while waiting on the network), then again once
  `/api/stats` responds, animating up to the real numbers. The easing
  function itself (`renderHeroCounters()`) is the exact same code,
  just extracted so it can be called with either dataset.

## 4. Analytics charts (`trend-chart`, `donut-chart`)
- Old: `new Chart(...)` constructed once with hardcoded arrays, never
  updated again.
- New: charts are constructed identically (same config, same demo
  data as the first paint), but are now kept as `trendChart` /
  `donutChart` references. A new `loadLiveAnalytics()` function fetches
  `/api/analytics` and calls `chart.update()` with real data —
  standard Chart.js in-place update, no chart re-creation, no visual
  flash.
- Violation-type keys from the backend (`no_helmet`, `illegal_parking`,
  etc.) are mapped to the donut's existing label set via
  `ANALYTICS_DONUT_LABELS` so the legend text doesn't change.

## 5. Risk gauge + zone rows (`#risk`)
- `drawGauge()` is now a function taking a score parameter (0-100),
  instead of a one-shot IIFE hardcoded at ~74%. The drawing code itself
  (arc math, gradient, needle) is **identical**, just generalized.
- New `loadLiveRisk()` fetches `/api/risk/zones`, redraws the gauge with
  the real `city_risk_score`, and rebuilds `ZONES` from the real
  per-zone scores — color-coded via a new `scoreColor()` helper that
  matches the gauge's own gradient bands (red ≥80, amber ≥55, blue ≥35,
  green below).
- `renderZoneRows()` is the exact same template-string render the
  original hardcoded `ZONES.map(...)` used, just extracted into a
  reusable function.
- New `loadForecastForTopZone()` fetches `/api/risk/forecast/{zone}`
  for whichever zone currently has the highest risk score, and updates
  `pred-chart` in place via `renderPredictionChart()` (same Chart.js
  update-in-place pattern as the analytics charts). Falls back silently
  to the original demo curve if the forecast call fails — **this is
  expected on a non-PostgreSQL database**, since the forecast query
  uses a Postgres-specific SQL function. See the backend README for
  details.

## 6. Heatmap (`#hmap`)
- `SPOTS` keeps its original fixed `x,y,r` spatial layout (there's no
  GPS-coordinate feed in the risk API, so the map geography is still
  hand-placed) — only `i` (intensity) is now updated from real
  `/api/risk/zones` data via a new `loadLiveHeatmap()`, matched to each
  spot by zone name.

## 7. AI Copilot (`#copilot`)
- Old: `getResp(q)` keyword-matched against a hardcoded `RESP` object
  of 7 canned strings — same response every time regardless of when
  you asked.
- New: `sendChat()` is now `async`, POSTs the question to
  `/api/copilot/ask`, and renders `data.reply` — text that's grounded
  in the actual current database state (real violation counts, real
  zone risk scores) every time, whether or not an LLM is configured on
  the backend. On a network error, shows an inline message instead of
  hanging on the typing indicator forever.
- The typing-indicator UX (animated dots while waiting) is preserved
  exactly — it's now tied to the real fetch's round-trip time instead
  of a fake `setTimeout`.
- `addMsg()`, `askCopilot()`, and the quick-prompt buttons (`QPS`/
  `qp-list`) are unchanged.

## 8. Bug fix: FPS display being overwritten
- Found while wiring: a `setInterval` at the bottom of the file was
  overwriting `fps-disp` with a random number every 2.2 seconds,
  **even after a real detection had just written real FPS data to the
  same element** — so a real result would visibly flicker back to fake
  numbers within ~2 seconds. Fixed with a `hasRealDetection` flag that
  the interval checks before writing; once `handleFile()` completes a
  real detection, the random-number interval stops touching that
  element.

## Not yet wired
- Officer dashboard (`#officer`) — static HTML, no JS hooks yet (no
  corresponding backend endpoint built yet either — officers table
  exists in the DB but has no API surface).
- Evidence panel's animated canvas (`#evidence`) — still pure
  illustrative animation. The *real* evidence data (image/PDF/QR) is
  fully built on the backend (`GET /api/evidence/{id}`), just not
  pulled into this specific canvas illustration yet — say the word if
  you want the evidence panel to show a real generated evidence image
  instead of the generic illustration.
- 3D City Twin (`#twin`) — uses the `tLayer==='heatmap'` risk color
  logic already in place, but isn't pulling live per-building/road
  risk data; still procedural.

## How to test locally
1. Start the backend (see backend README): `uvicorn main:app --reload --port 8000`
2. Serve `index.html` over HTTP, not `file://`, so `fetch()` isn't
   blocked by CORS-on-null-origin:
   ```bash
   python3 -m http.server 5500
   ```
3. Open `http://localhost:5500/index.html`, go to the Detection
   section, upload a real image. Open browser dev tools → Network tab
   to confirm the `POST /api/detect` call and inspect the response.
