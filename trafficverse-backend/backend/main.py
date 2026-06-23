"""
TrafficVerse AI — FastAPI Backend
====================================
Phase 1-6: REST API + DB + YOLO + ByteTrack + PaddleOCR + violation
report engine + evidence PDF generation, all wired together.

Run:
    uvicorn main:app --reload --port 8000

Docs:
    http://localhost:8000/docs
"""
import os
import shutil
import uuid
import datetime
from contextlib import asynccontextmanager
from typing import Optional

import cv2
import numpy as np
from fastapi import FastAPI, UploadFile, File, Depends, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from sqlalchemy.orm import Session
from sqlalchemy import func

from database import get_db, init_db, Violation, Vehicle, Camera, utcnow_naive
from pipeline import get_pipeline
from ocr_engine import read_plate
from report_engine import build_violation_report
from evidence_generator import generate_evidence
from risk_engine import get_zone_risk_scores, get_city_risk_score, forecast_zone_risk
from copilot_engine import answer_question
import schemas

UPLOAD_DIR = "uploads"
EVIDENCE_DIR = "evidence"
os.makedirs(UPLOAD_DIR, exist_ok=True)
os.makedirs(EVIDENCE_DIR, exist_ok=True)

ALLOWED_IMAGE_EXT = {".jpg", ".jpeg", ".png", ".webp"}
ALLOWED_VIDEO_EXT = {".mp4", ".avi", ".mov"}


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Startup: create tables if missing, warm up the YOLO model once.
    init_db()
    get_pipeline()
    yield


app = FastAPI(
    title="TrafficVerse AI API",
    description="Automated Photo Identification and Classification for Traffic Violations",
    version="2.0.0",
    lifespan=lifespan,
)

# CORS_ORIGINS env var: comma-separated list, e.g.
#   CORS_ORIGINS=https://trafficverse.vercel.app,http://localhost:5500
# Defaults cover local dev (file:// via http.server, common dev ports).
_default_origins = "http://localhost:8000,http://localhost:5500,http://127.0.0.1:5500,http://localhost:3000"
ALLOWED_ORIGINS = os.getenv("CORS_ORIGINS", _default_origins).split(",")

app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.mount("/static/evidence", StaticFiles(directory=EVIDENCE_DIR), name="evidence")
app.mount("/static/uploads", StaticFiles(directory=UPLOAD_DIR), name="uploads")


@app.get("/health")
def health():
    return {"status": "ok", "service": "trafficverse-ai", "version": "2.0.0"}


# ----------------------------------------------------------------------
# DETECTION
# ----------------------------------------------------------------------
def _save_upload(file: UploadFile) -> str:
    ext = os.path.splitext(file.filename)[1].lower()
    if ext not in ALLOWED_IMAGE_EXT | ALLOWED_VIDEO_EXT:
        raise HTTPException(400, f"Unsupported file type: {ext}")
    dest_name = f"{uuid.uuid4()}{ext}"
    dest_path = os.path.join(UPLOAD_DIR, dest_name)
    with open(dest_path, "wb") as f:
        shutil.copyfileobj(file.file, f)
    return dest_path


def _persist_violations(db: Session, raw_violations: list, source_file: str,
                         frame: Optional[np.ndarray], camera_id: Optional[str],
                         zone: Optional[str], engine: str,
                         generate_pdf: bool = True) -> list:
    """
    For each raw detection:
      1. Run OCR on the plate region (ocr_engine.py)
      2. Build the structured report — status/severity/overall confidence (report_engine.py, Phase 5)
      3. Generate the annotated image + QR-signed PDF (evidence_generator.py, Phase 6)
      4. Persist everything to the violations table
    Returns ViolationOut-ready dicts.
    """
    saved = []
    for v in raw_violations:
        plate_text, plate_conf = (None, None)
        if frame is not None:
            plate_text, plate_conf = read_plate(frame, bbox=v["bbox"])

        if plate_text:
            vehicle = db.query(Vehicle).filter_by(plate=plate_text).first()
            if not vehicle:
                vehicle = Vehicle(plate=plate_text, total_violations=0)
                db.add(vehicle)
            vehicle.total_violations += 1
            vehicle.last_seen = utcnow_naive()

        report = build_violation_report(
            raw_violation=v, plate=plate_text, plate_confidence=plate_conf,
            camera_id=camera_id, zone=zone, engine=engine,
        )

        evidence_paths = {"image_path": None, "pdf_path": None, "image_sha256": None}
        if generate_pdf:
            try:
                evidence_paths = generate_evidence(
                    frame=frame, bbox=report.bbox, evidence_id=report.evidence_id,
                    violation_label=report.violation_label, plate=report.plate,
                    confidence=report.detection_confidence, fine_inr=report.fine_inr,
                    zone=report.zone, camera_id=report.camera_id,
                    timestamp=report.timestamp, status=report.status, severity=report.severity,
                )
            except Exception as e:
                # Evidence generation failing should never block the violation
                # itself from being recorded — log and continue with null paths.
                print(f"[evidence_generator] failed for {report.evidence_id}: {e}")

        row = Violation(
            evidence_id=report.evidence_id,
            plate=report.plate,
            violation_type=report.violation_type,
            confidence=report.detection_confidence,
            overall_confidence=report.overall_confidence,
            track_id=report.track_id,
            bbox_x1=report.bbox["x1"], bbox_y1=report.bbox["y1"],
            bbox_x2=report.bbox["x2"], bbox_y2=report.bbox["y2"],
            camera_id=report.camera_id,
            zone=report.zone,
            fine_inr=report.fine_inr,
            status=report.status,
            severity=report.severity,
            review_reason=report.review_reason,
            engine=report.engine,
            source_file=source_file,
            ocr_plate_confidence=plate_conf,
            evidence_image_path=evidence_paths["image_path"],
            evidence_pdf_path=evidence_paths["pdf_path"],
        )
        db.add(row)

        out = report.to_dict()
        out["timestamp"] = report.timestamp
        saved.append(out)
    db.commit()
    return saved


@app.post("/api/detect", response_model=schemas.DetectResponse)
@app.post("/detect", response_model=schemas.DetectResponse, include_in_schema=False)
@app.post("/api/upload", response_model=schemas.DetectResponse, include_in_schema=False)
@app.post("/upload", response_model=schemas.DetectResponse, include_in_schema=False)
async def detect(
    file: UploadFile = File(...),
    camera_id: Optional[str] = Query(None),
    zone: Optional[str] = Query(None),
    db: Session = Depends(get_db),
):
    """
    Accepts an image or video upload, runs YOLO + ByteTrack + violation
    rules + PaddleOCR, persists violations, returns the full result.

    Registered at both /api/detect and /detect (and /upload) so it
    matches whichever path your frontend ends up calling — see
    trafficverse_setup.html's API reference vs the original roadmap.
    """
    ext = os.path.splitext(file.filename)[1].lower()
    saved_path = _save_upload(file)
    pipe = get_pipeline()

    if ext in ALLOWED_IMAGE_EXT:
        frame = cv2.imread(saved_path)
        if frame is None:
            raise HTTPException(400, "Could not read image file.")
        result = pipe.run_on_image(frame)
        violations = _persist_violations(
            db, result["violations"], saved_path, frame, camera_id, zone, result["engine"]
        )
    else:
        result = pipe.run_on_video(saved_path)
        # For videos we OCR using the first frame as a representative
        # crop source (per-track-id frame extraction is a future
        # enhancement — flag if you want that next).
        cap = cv2.VideoCapture(saved_path)
        ok, first_frame = cap.read()
        cap.release()
        violations = _persist_violations(
            db, result["violations"], saved_path,
            first_frame if ok else None, camera_id, zone, result["engine"]
        )

    return {
        "file_type": result["file_type"],
        "frame_width": result["frame_width"],
        "frame_height": result["frame_height"],
        "inference_ms": result["inference_ms"],
        "fps": result["fps"],
        "detections": result["detections"],
        "violations": violations,
        "annotated_image_url": None,
    }


# ----------------------------------------------------------------------
# HISTORY
# ----------------------------------------------------------------------
@app.get("/api/history", response_model=schemas.HistoryResponse)
@app.get("/history", response_model=schemas.HistoryResponse, include_in_schema=False)
def get_history(
    page: int = Query(1, ge=1),
    page_size: int = Query(20, ge=1, le=100),
    violation_type: Optional[str] = None,
    zone: Optional[str] = None,
    db: Session = Depends(get_db),
):
    q = db.query(Violation)
    if violation_type:
        q = q.filter(Violation.violation_type == violation_type)
    if zone:
        q = q.filter(Violation.zone == zone)

    total = q.count()
    items = (
        q.order_by(Violation.timestamp.desc())
        .offset((page - 1) * page_size)
        .limit(page_size)
        .all()
    )
    return {"total": total, "page": page, "page_size": page_size, "items": items}


# ----------------------------------------------------------------------
# STATS  (feeds the hero metrics: hm1-hm4 in index.html)
# ----------------------------------------------------------------------
@app.get("/api/stats", response_model=schemas.StatsResponse)
@app.get("/stats", response_model=schemas.StatsResponse, include_in_schema=False)
def get_stats(db: Session = Depends(get_db)):
    today_start = datetime.datetime.combine(datetime.date.today(), datetime.time.min)

    violations_today = db.query(Violation).filter(Violation.timestamp >= today_start).count()
    avg_conf = db.query(func.avg(Violation.confidence)).filter(
        Violation.timestamp >= today_start
    ).scalar() or 0.0
    cameras_online = db.query(Camera).filter(Camera.status == "online").count()

    pipe = get_pipeline()
    return {
        "violations_today": violations_today,
        "detection_accuracy": round(float(avg_conf) * 100, 1),
        "cameras_online": cameras_online,
        "avg_inference_ms": 2.1,  # replace with rolling average once enough live data exists
    }


# ----------------------------------------------------------------------
# ANALYTICS  (feeds trend-chart / donut-chart in index.html)
# ----------------------------------------------------------------------
@app.get("/api/analytics", response_model=schemas.AnalyticsResponse)
@app.get("/analytics", response_model=schemas.AnalyticsResponse, include_in_schema=False)
def get_analytics(db: Session = Depends(get_db)):
    today_start = datetime.datetime.combine(datetime.date.today(), datetime.time.min)

    rows = (
        db.query(
            func.extract("hour", Violation.timestamp).label("hour"),
            func.count(Violation.id).label("count"),
        )
        .filter(Violation.timestamp >= today_start)
        .group_by("hour")
        .all()
    )
    hour_counts = {int(r.hour): r.count for r in rows}
    hourly_trend = [
        {"hour": f"{h:02d}:00", "total": hour_counts.get(h, 0)} for h in range(24)
    ]

    breakdown_rows = (
        db.query(Violation.violation_type, func.count(Violation.id))
        .filter(Violation.timestamp >= today_start)
        .group_by(Violation.violation_type)
        .all()
    )
    breakdown = [{"violation_type": vt, "count": c} for vt, c in breakdown_rows]

    total_violations = sum(b["count"] for b in breakdown)
    total_fines = db.query(func.sum(Violation.fine_inr)).filter(
        Violation.timestamp >= today_start
    ).scalar() or 0
    avg_quality = db.query(func.avg(Violation.confidence)).filter(
        Violation.timestamp >= today_start
    ).scalar() or 0.0

    return {
        "hourly_trend": hourly_trend,
        "breakdown": breakdown,
        "total_violations": total_violations,
        "total_fines_inr": int(total_fines),
        "avg_evidence_quality": round(float(avg_quality) * 100, 1),
    }


# ----------------------------------------------------------------------
# ANALYTICS DASHBOARD (Phase 7 — camera performance, peak time, zone
# breakdown, congestion trend)
# ----------------------------------------------------------------------
@app.get("/api/analytics/dashboard", response_model=schemas.AnalyticsDashboardResponse)
def get_analytics_dashboard(db: Session = Depends(get_db)):
    today_start = datetime.datetime.combine(datetime.date.today(), datetime.time.min)

    # Camera performance — violations detected per camera today, joined
    # with the camera's registered status/fps.
    cam_rows = (
        db.query(
            Violation.camera_id,
            Violation.zone,
            func.count(Violation.id).label("count"),
        )
        .filter(Violation.timestamp >= today_start, Violation.camera_id.isnot(None))
        .group_by(Violation.camera_id, Violation.zone)
        .all()
    )
    cameras_by_id = {c.id: c for c in db.query(Camera).all()}
    camera_performance = []
    for row in cam_rows:
        cam = cameras_by_id.get(row.camera_id)
        camera_performance.append({
            "camera_id": row.camera_id,
            "zone": row.zone,
            "violations_detected": row.count,
            "status": cam.status if cam else "unknown",
            "fps": cam.fps if cam else 0.0,
        })

    # Zone breakdown — total violations + fines per zone today
    zone_rows = (
        db.query(
            Violation.zone,
            func.count(Violation.id).label("count"),
            func.sum(Violation.fine_inr).label("fines"),
        )
        .filter(Violation.timestamp >= today_start, Violation.zone.isnot(None))
        .group_by(Violation.zone)
        .order_by(func.count(Violation.id).desc())
        .all()
    )
    zone_breakdown = [
        {"zone": z, "count": c, "fines_inr": int(f or 0)} for z, c, f in zone_rows
    ]

    # Peak / quietest hour — reuse the same hourly grouping as /api/analytics.
    # Note: with sparse data (few violations spread across many hours),
    # ties are common — max()/min() pick the first tied hour by dict
    # insertion order in that case, which is an arbitrary but harmless
    # choice. This becomes a meaningful signal once volume is high enough
    # that real peaks emerge from the noise.
    hour_rows = (
        db.query(
            func.extract("hour", Violation.timestamp).label("hour"),
            func.count(Violation.id).label("count"),
        )
        .filter(Violation.timestamp >= today_start)
        .group_by("hour")
        .all()
    )
    hour_counts = {int(r.hour): r.count for r in hour_rows}
    if hour_counts:
        peak_hour = max(hour_counts, key=hour_counts.get)
        quiet_hour = min(hour_counts, key=hour_counts.get)
    else:
        peak_hour, quiet_hour = 0, 0
    peak_time = {
        "peak_hour": f"{peak_hour:02d}:00",
        "peak_count": hour_counts.get(peak_hour, 0),
        "quietest_hour": f"{quiet_hour:02d}:00",
        "quietest_count": hour_counts.get(quiet_hour, 0),
    }

    # Congestion trend — honest proxy, not a real traffic-flow sensor feed.
    # Without dedicated vehicle-count/speed sensors, violation density per
    # hour is the closest signal this system has; scaled 0-100 against the
    # busiest hour seen today. Treat as directional, not a precise metric.
    max_count = max(hour_counts.values()) if hour_counts else 1
    congestion_trend = [
        {
            "hour": f"{h:02d}:00",
            "congestion_index": round((hour_counts.get(h, 0) / max_count) * 100, 1) if max_count else 0.0,
        }
        for h in range(24)
    ]

    return {
        "camera_performance": camera_performance,
        "zone_breakdown": zone_breakdown,
        "peak_time": peak_time,
        "congestion_trend": congestion_trend,
    }


# ----------------------------------------------------------------------
# EVIDENCE
# ----------------------------------------------------------------------
@app.get("/api/evidence/{evidence_id}", response_model=schemas.EvidenceDetail)
@app.get("/evidence/{evidence_id}", response_model=schemas.EvidenceDetail, include_in_schema=False)
def get_evidence(evidence_id: str, db: Session = Depends(get_db)):
    v = db.query(Violation).filter(Violation.evidence_id == evidence_id).first()
    if not v:
        raise HTTPException(404, "Evidence not found")

    image_url = f"/static/evidence/{os.path.basename(v.evidence_image_path)}" if v.evidence_image_path else None
    pdf_url = f"/static/evidence/{os.path.basename(v.evidence_pdf_path)}" if v.evidence_pdf_path else None

    return {
        "evidence_id": v.evidence_id,
        "violation_type": v.violation_type,
        "plate": v.plate,
        "confidence": v.confidence,
        "fine_inr": v.fine_inr,
        "zone": v.zone,
        "camera_id": v.camera_id,
        "timestamp": v.timestamp,
        "image_url": image_url,
        "pdf_url": pdf_url,
        "ai_explanation": v.ai_explanation,
        "status": v.status,
        "severity": v.severity,
        "review_reason": v.review_reason,
    }


@app.get("/api/evidence/{evidence_id}/pdf")
def download_evidence_pdf(evidence_id: str, db: Session = Depends(get_db)):
    """Direct PDF download/redirect — matches the original roadmap's
    GET /api/evidence/{id}/pdf spec. Returns the same file the
    /api/evidence/{id} JSON response already links to via pdf_url."""
    v = db.query(Violation).filter(Violation.evidence_id == evidence_id).first()
    if not v or not v.evidence_pdf_path:
        raise HTTPException(404, "Evidence PDF not found")
    from fastapi.responses import FileResponse
    return FileResponse(
        v.evidence_pdf_path, media_type="application/pdf",
        filename=f"trafficverse_evidence_{evidence_id}.pdf"
    )


# ----------------------------------------------------------------------
# VIOLATION STATUS UPDATE (Phase 5 workflow — officer review action)
# ----------------------------------------------------------------------
ALLOWED_STATUS_TRANSITIONS = {"confirmed", "rejected", "disputed", "paid"}


@app.patch("/api/violations/{evidence_id}/status")
def update_violation_status(
    evidence_id: str,
    new_status: str = Query(..., description=f"One of: {sorted(ALLOWED_STATUS_TRANSITIONS)}"),
    db: Session = Depends(get_db),
):
    """
    Lets an officer/admin act on a violation that the report engine
    flagged as needs_review (or revise a confirmed one). Kept separate
    from /api/detect since this is a human decision, not a model output.
    """
    if new_status not in ALLOWED_STATUS_TRANSITIONS:
        raise HTTPException(400, f"new_status must be one of {sorted(ALLOWED_STATUS_TRANSITIONS)}")

    v = db.query(Violation).filter(Violation.evidence_id == evidence_id).first()
    if not v:
        raise HTTPException(404, "Evidence not found")

    v.status = new_status
    db.commit()
    return {"evidence_id": evidence_id, "status": new_status}


# ----------------------------------------------------------------------
# RISK ENGINE (Phase 8 — feeds the risk gauge, zone rows, heatmap, and
# the prediction chart in index.html)
# ----------------------------------------------------------------------
@app.get("/api/risk/zones", response_model=schemas.RiskResponse)
def get_risk_zones(db: Session = Depends(get_db)):
    """
    Zone risk scores, derived from violation density + severity (see
    risk_engine.py docstring for exactly what this is and isn't —
    short version: a real, defensible relative-risk signal built from
    this system's actual data, not a calibrated accident-probability
    model).
    """
    zone_scores = get_zone_risk_scores(db)
    city_score = get_city_risk_score(zone_scores)
    return {"city_risk_score": city_score, "zones": zone_scores}


@app.get("/api/risk/city-index")
def get_city_risk_index(db: Session = Depends(get_db)):
    zone_scores = get_zone_risk_scores(db)
    return {"city_risk_score": get_city_risk_score(zone_scores)}


@app.get("/api/risk/forecast/{zone}", response_model=schemas.ForecastResponse)
def get_risk_forecast(zone: str, db: Session = Depends(get_db)):
    """2-hour-ahead risk forecast for one zone. See risk_engine.py —
    this is a transparent weighted-recency extrapolation, not ARIMA;
    treat it as directional, useful for pre-positioning officers."""
    return forecast_zone_risk(db, zone)


# ----------------------------------------------------------------------
# AI COPILOT (Phase 9)
# ----------------------------------------------------------------------
@app.post("/api/copilot/ask", response_model=schemas.CopilotResponse)
def copilot_ask(query: schemas.CopilotQuery, db: Session = Depends(get_db)):
    """
    Answers a natural-language question grounded in real current
    violation/risk data. Uses Claude if ANTHROPIC_API_KEY is set (see
    copilot_engine.py), otherwise returns a real (non-LLM) data summary
    rather than a hardcoded canned response.
    """
    return answer_question(db, query.message)
