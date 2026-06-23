"""
TrafficVerse AI — API schemas (Pydantic)
==========================================
These define exactly what JSON shape the frontend receives.
Keep field names stable — index.html will be wired to read these directly.
"""
from pydantic import BaseModel
from typing import List, Optional
import datetime


class BoundingBox(BaseModel):
    x1: float
    y1: float
    x2: float
    y2: float


class Detection(BaseModel):
    class_name: str          # e.g. "no_helmet", "car", "license_plate"
    confidence: float        # 0-1
    bbox: BoundingBox
    track_id: Optional[int] = None


class ViolationOut(BaseModel):
    evidence_id: str
    violation_type: str
    confidence: float
    overall_confidence: Optional[float] = None
    plate: Optional[str] = None
    plate_confidence: Optional[float] = None
    bbox: BoundingBox
    track_id: Optional[int] = None
    fine_inr: int
    zone: Optional[str] = None
    camera_id: Optional[str] = None
    status: str = "pending"
    severity: str = "moderate"
    review_reason: Optional[str] = None
    engine: Optional[str] = None
    timestamp: datetime.datetime
    ai_explanation: Optional[str] = None

    class Config:
        from_attributes = True


class DetectResponse(BaseModel):
    """Response for POST /detect and POST /upload on an image."""
    file_type: str                  # "image" or "video"
    frame_width: int
    frame_height: int
    inference_ms: float
    fps: Optional[float] = None     # populated for video
    detections: List[Detection]
    violations: List[ViolationOut]
    annotated_image_url: Optional[str] = None


class HistoryItem(BaseModel):
    evidence_id: str
    violation_type: str
    plate: Optional[str]
    confidence: float
    fine_inr: int
    zone: Optional[str]
    status: str
    severity: str = "moderate"
    timestamp: datetime.datetime

    class Config:
        from_attributes = True


class HistoryResponse(BaseModel):
    total: int
    page: int
    page_size: int
    items: List[HistoryItem]


class StatsResponse(BaseModel):
    violations_today: int
    detection_accuracy: float
    cameras_online: int
    avg_inference_ms: float


class ViolationBreakdownItem(BaseModel):
    violation_type: str
    count: int


class HourlyTrendItem(BaseModel):
    hour: str
    total: int


class AnalyticsResponse(BaseModel):
    hourly_trend: List[HourlyTrendItem]
    breakdown: List[ViolationBreakdownItem]
    total_violations: int
    total_fines_inr: int
    avg_evidence_quality: float


class CameraPerformance(BaseModel):
    camera_id: str
    zone: Optional[str]
    violations_detected: int
    status: str
    fps: float


class ZoneViolationCount(BaseModel):
    zone: str
    count: int
    fines_inr: int


class PeakTimeInfo(BaseModel):
    peak_hour: str
    peak_count: int
    quietest_hour: str
    quietest_count: int


class CongestionPoint(BaseModel):
    hour: str
    congestion_index: float   # 0-100, derived from violation density as a proxy


class AnalyticsDashboardResponse(BaseModel):
    """Phase 7 — richer analytics for camera performance, peak time,
    zone comparison, and a congestion proxy graph."""
    camera_performance: List[CameraPerformance]
    zone_breakdown: List[ZoneViolationCount]
    peak_time: PeakTimeInfo
    congestion_trend: List[CongestionPoint]


class ZoneRisk(BaseModel):
    zone: str
    risk_score: float
    violation_count: int


class RiskResponse(BaseModel):
    city_risk_score: float
    zones: List[ZoneRisk]


class ForecastPoint(BaseModel):
    minutes_ahead: int
    predicted_risk: float


class ForecastResponse(BaseModel):
    zone: str
    current_risk: float
    forecast: List[ForecastPoint]


class CopilotQuery(BaseModel):
    message: str


class CopilotResponse(BaseModel):
    reply: str
    used_llm: bool   # true if a real LLM generated this, false if template fallback


class EvidenceDetail(BaseModel):
    evidence_id: str
    violation_type: str
    plate: Optional[str]
    confidence: float
    fine_inr: int
    zone: Optional[str]
    camera_id: Optional[str]
    timestamp: datetime.datetime
    image_url: Optional[str]
    pdf_url: Optional[str]
    ai_explanation: Optional[str]
    status: str = "pending"
    severity: str = "moderate"
    review_reason: Optional[str] = None

    class Config:
        from_attributes = True
