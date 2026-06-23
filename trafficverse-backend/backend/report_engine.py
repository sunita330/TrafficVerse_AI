"""
TrafficVerse AI — Violation Report Engine (Phase 5)
=======================================================
Takes the raw outputs from pipeline.py (YOLO detections + ByteTrack IDs)
and ocr_engine.py (plate text + confidence), and combines them into one
"final violation report" per violation — the structured object that
the evidence generator (Phase 6), analytics (Phase 7), and AI Copilot
(Phase 9) all consume downstream.

This is deliberately a thin, explicit combination step rather than
folding more logic into pipeline.py — keeping detection (what the
model saw) separate from reporting (what we decided to do about it)
makes both easier to reason about and test independently.
"""
import datetime
from typing import Dict, Optional, List
from dataclasses import dataclass, field

from violation_rules import VIOLATION_LABELS, FINE_INR
from database import utcnow_naive


# Confidence bands used to decide whether a violation needs human review
# before a challan is issued, or can go straight to "confirmed".
AUTO_CONFIRM_THRESHOLD = 0.85   # >= this: confident enough to auto-confirm
REVIEW_THRESHOLD = 0.55          # below this: flagged for manual review, not auto-rejected


@dataclass
class ViolationReport:
    evidence_id: str
    violation_type: str
    violation_label: str
    detection_confidence: float
    plate: Optional[str]
    plate_confidence: Optional[float]
    track_id: Optional[int]
    bbox: Dict[str, float]
    fine_inr: int
    camera_id: Optional[str]
    zone: Optional[str]
    engine: str                      # "trained_model" or "heuristic" — from pipeline
    status: str = "pending"          # pending | confirmed | needs_review | rejected
    severity: str = "moderate"       # low | moderate | high | critical
    overall_confidence: float = 0.0  # combined detection+OCR score used for status decision
    review_reason: Optional[str] = None
    timestamp: datetime.datetime = field(default_factory=utcnow_naive)

    def to_dict(self) -> Dict:
        return {
            "evidence_id": self.evidence_id,
            "violation_type": self.violation_type,
            "violation_label": self.violation_label,
            "confidence": self.detection_confidence,
            "overall_confidence": self.overall_confidence,
            "plate": self.plate,
            "plate_confidence": self.plate_confidence,
            "track_id": self.track_id,
            "bbox": self.bbox,
            "fine_inr": self.fine_inr,
            "camera_id": self.camera_id,
            "zone": self.zone,
            "engine": self.engine,
            "status": self.status,
            "severity": self.severity,
            "review_reason": self.review_reason,
            "timestamp": self.timestamp.isoformat(),
        }


# Violation types considered higher-severity regardless of confidence —
# e.g. red light running is a bigger safety risk than illegal parking.
HIGH_SEVERITY_TYPES = {"red_light_violation", "wrong_side", "triple_riding"}
LOW_SEVERITY_TYPES = {"illegal_parking", "stop_line_violation"}


def _compute_severity(violation_type: str, overall_confidence: float) -> str:
    if violation_type in HIGH_SEVERITY_TYPES:
        return "critical" if overall_confidence >= AUTO_CONFIRM_THRESHOLD else "high"
    if violation_type in LOW_SEVERITY_TYPES:
        return "low"
    return "moderate"


def _compute_overall_confidence(detection_confidence: float,
                                 plate_confidence: Optional[float]) -> float:
    """
    Plate confidence matters for enforceability (can't issue a challan to
    an unreadable plate) but shouldn't be allowed to single-handedly tank
    a violation that was clearly detected — weighted 70/30 toward
    detection confidence, and only applied when a plate was attempted.
    """
    if plate_confidence is None:
        return round(detection_confidence, 4)
    return round(detection_confidence * 0.7 + plate_confidence * 0.3, 4)


def _compute_status(overall_confidence: float, plate: Optional[str],
                     engine: str) -> tuple[str, Optional[str]]:
    """Returns (status, review_reason)."""
    if engine == "heuristic":
        # Heuristic-engine violations are placeholders by design (see
        # pipeline.py docstring) — never auto-confirm them into something
        # that looks like a trained model's verdict. Always route to review.
        return "needs_review", "Detected by heuristic engine, not a trained violation model — requires human confirmation before a challan is issued."
    if not plate:
        return "needs_review", "No license plate could be read — cannot issue challan without identifying the vehicle."
    if overall_confidence >= AUTO_CONFIRM_THRESHOLD:
        return "confirmed", None
    if overall_confidence >= REVIEW_THRESHOLD:
        return "needs_review", "Confidence below auto-confirm threshold — flagged for officer review."
    return "needs_review", "Low confidence detection — requires manual verification."


def build_violation_report(raw_violation: Dict, plate: Optional[str],
                            plate_confidence: Optional[float],
                            camera_id: Optional[str], zone: Optional[str],
                            engine: str) -> ViolationReport:
    """
    Main entry point. Called once per violation from main.py, right after
    pipeline.run_on_image/run_on_video and ocr_engine.read_plate have run.
    """
    vtype = raw_violation["violation_type"]
    detection_confidence = raw_violation["confidence"]
    overall_confidence = _compute_overall_confidence(detection_confidence, plate_confidence)
    status, review_reason = _compute_status(overall_confidence, plate, engine)
    severity = _compute_severity(vtype, overall_confidence)

    return ViolationReport(
        evidence_id=raw_violation["evidence_id"],
        violation_type=vtype,
        violation_label=VIOLATION_LABELS.get(vtype, vtype),
        detection_confidence=detection_confidence,
        plate=plate,
        plate_confidence=plate_confidence,
        track_id=raw_violation.get("track_id"),
        bbox=raw_violation["bbox"],
        fine_inr=FINE_INR.get(vtype, 0),
        camera_id=camera_id,
        zone=zone,
        engine=engine,
        status=status,
        severity=severity,
        overall_confidence=overall_confidence,
        review_reason=review_reason,
    )


def build_reports_batch(raw_violations: List[Dict], plate_lookup: Dict[str, tuple],
                         camera_id: Optional[str], zone: Optional[str],
                         engine: str) -> List[ViolationReport]:
    """
    Batch helper for video processing — plate_lookup maps evidence_id ->
    (plate, plate_confidence) since OCR is run separately per violation.
    """
    reports = []
    for rv in raw_violations:
        plate, plate_conf = plate_lookup.get(rv["evidence_id"], (None, None))
        reports.append(build_violation_report(rv, plate, plate_conf, camera_id, zone, engine))
    return reports
