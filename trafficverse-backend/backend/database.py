"""
TrafficVerse AI — Database layer
==================================
PostgreSQL via SQLAlchemy. Table names/columns match what's already
documented in trafficverse_architecture.html so the rest of the stack
(evidence generator, analytics, copilot) has a stable contract.

Run `python init_db.py` once to create tables.
"""
import os
import datetime
from sqlalchemy import (
    create_engine, Column, Integer, String, Float, DateTime, Text, Boolean, ForeignKey
)
from sqlalchemy.orm import declarative_base, sessionmaker


def utcnow_naive() -> datetime.datetime:
    """
    Returns the current UTC time as a naive datetime (no tzinfo).

    Why not just datetime.datetime.utcnow()? It's deprecated as of
    Python 3.12. Why not just datetime.datetime.now(datetime.UTC)?
    Because every DateTime column in this schema is naive (no
    timezone=True), so storing/comparing aware datetimes against them
    raises "can't subtract offset-naive and offset-aware datetimes" —
    confirmed by testing the exact mismatch during development. This
    helper gets the modern, non-deprecated UTC time and strips the
    tzinfo so it stays consistent with everything already in the DB.
    """
    return datetime.datetime.now(datetime.timezone.utc).replace(tzinfo=None)


DATABASE_URL = os.getenv(
    "DATABASE_URL",
    "postgresql://postgres:Sunita%4029@localhost:5432/trafficverse"
)

# pool_pre_ping avoids "server closed the connection unexpectedly" on idle conns
engine = create_engine(DATABASE_URL, pool_pre_ping=True)
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
Base = declarative_base()


class Camera(Base):
    __tablename__ = "cameras"

    id = Column(String, primary_key=True)          # e.g. "CAM-MG-01"
    zone = Column(String, index=True)               # e.g. "MG Road"
    lat = Column(Float, nullable=True)
    lon = Column(Float, nullable=True)
    rtsp_url = Column(String, nullable=True)
    status = Column(String, default="offline")      # online / offline
    fps = Column(Float, default=0.0)
    created_at = Column(DateTime, default=utcnow_naive)


class Vehicle(Base):
    __tablename__ = "vehicles"

    plate = Column(String, primary_key=True)        # normalized plate text, unique
    vehicle_type = Column(String, nullable=True)     # car / motorcycle / bus / truck
    make = Column(String, nullable=True)
    color = Column(String, nullable=True)
    total_violations = Column(Integer, default=0)
    first_seen = Column(DateTime, default=utcnow_naive)
    last_seen = Column(DateTime, default=utcnow_naive)


class Violation(Base):
    __tablename__ = "violations"

    id = Column(Integer, primary_key=True, autoincrement=True)
    evidence_id = Column(String, unique=True, index=True)   # public-facing UUID
    plate = Column(String, ForeignKey("vehicles.plate"), nullable=True, index=True)
    violation_type = Column(String, index=True)              # e.g. "no_helmet"
    confidence = Column(Float)
    track_id = Column(Integer, nullable=True)                # ByteTrack ID
    bbox_x1 = Column(Float)
    bbox_y1 = Column(Float)
    bbox_x2 = Column(Float)
    bbox_y2 = Column(Float)
    camera_id = Column(String, ForeignKey("cameras.id"), nullable=True)
    zone = Column(String, index=True, nullable=True)
    lat = Column(Float, nullable=True)
    lon = Column(Float, nullable=True)
    fine_inr = Column(Integer, default=0)
    status = Column(String, default="pending")   # pending / confirmed / needs_review / rejected / disputed / paid
    severity = Column(String, default="moderate")  # low / moderate / high / critical
    overall_confidence = Column(Float, nullable=True)  # combined detection+OCR score (Phase 5)
    review_reason = Column(Text, nullable=True)        # why status is needs_review, if applicable
    engine = Column(String, nullable=True)              # "trained_model" or "heuristic" — from pipeline
    source_file = Column(String, nullable=True)   # stored upload path
    evidence_image_path = Column(String, nullable=True)
    evidence_pdf_path = Column(String, nullable=True)
    ocr_plate_confidence = Column(Float, nullable=True)
    ai_explanation = Column(Text, nullable=True)   # AI Copilot generated text
    timestamp = Column(DateTime, default=utcnow_naive, index=True)


class Officer(Base):
    __tablename__ = "officers"

    id = Column(String, primary_key=True)
    name = Column(String)
    beat = Column(String, nullable=True)
    lat = Column(Float, nullable=True)
    lon = Column(Float, nullable=True)
    status = Column(String, default="off_duty")  # on_duty / off_duty / responding
    today_challans = Column(Integer, default=0)


class ZoneRiskScore(Base):
    __tablename__ = "zone_risk_scores"

    id = Column(Integer, primary_key=True, autoincrement=True)
    zone = Column(String, index=True)
    risk_score = Column(Float)
    violation_count = Column(Integer, default=0)
    recorded_at = Column(DateTime, default=utcnow_naive, index=True)


class CitizenReport(Base):
    __tablename__ = "citizen_reports"

    id = Column(Integer, primary_key=True, autoincrement=True)
    user_id = Column(String, nullable=True)
    image_path = Column(String, nullable=True)
    status = Column(String, default="submitted")  # submitted / verified / rejected
    points = Column(Integer, default=0)
    linked_violation_id = Column(String, ForeignKey("violations.evidence_id"), nullable=True)
    created_at = Column(DateTime, default=utcnow_naive)


def get_db():
    """FastAPI dependency — yields a session, closes it after the request."""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


def init_db():
    Base.metadata.create_all(bind=engine)
