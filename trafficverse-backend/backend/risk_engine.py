"""
TrafficVerse AI — Risk Engine (Phase 8)
===========================================
Computes a per-zone risk score and a short-horizon congestion forecast.

HONEST SCOPE NOTE — read before treating these as ground truth:
This system has no dedicated traffic-flow sensors (inductive loops,
radar, or a vehicle-counting feed) and no accident/incident database.
What it has is violation records with timestamps, zones, and severity.

So "risk score" and "congestion forecast" here are built entirely from
violation density and severity — a real, defensible signal (more
violations + higher severity in a zone does correlate with elevated
risk), but explicitly NOT the same as a calibrated accident-probability
model or a true real-time congestion sensor. trafficverse_architecture.html
describes "RiskEngine" and "CongestionForecaster (ARIMA)" — this module
is the buildable version of that idea using the data this system
actually has, with ARIMA swapped for a transparent weighted-recency
heuristic (ARIMA needs a long, regularly-sampled time series to fit
meaningfully; a fresh deployment with sparse violation history doesn't
have that yet, and silently fitting ARIMA to noise would produce a
forecast that looks scientific but isn't more trustworthy than this).

If/when real traffic-sensor or historical-incident data becomes
available, swap the scoring function here for one that ingests it —
the API contract (zone -> risk_score) stays stable either way.
"""
import datetime
from typing import List, Dict, Optional
from sqlalchemy.orm import Session
from sqlalchemy import func

from database import Violation, utcnow_naive

# Severity weights used when aggregating violations into a zone score —
# matches report_engine.py's severity classification so the two stay consistent.
SEVERITY_WEIGHT = {"low": 1.0, "moderate": 1.5, "high": 2.5, "critical": 4.0}

# Canonical zone set — matches the zones already hardcoded in the
# frontend's ZONES/SPOTS arrays, so real scores slot into the same UI
# without needing new zone names invented on the backend side.
KNOWN_ZONES = [
    "MG Road", "Brigade Road", "Silk Board", "Outer Ring Road",
    "Koramangala", "Electronic City",
]

# Score that an empty/no-data zone gets — low but not zero, since "no
# violations recorded" isn't the same as "verified safe," especially
# for a zone with no camera coverage yet.
BASELINE_SCORE = 15.0


def _compute_zone_score(violation_count: int, severity_sum: float,
                         max_severity_sum_seen: float) -> float:
    """
    Normalizes a zone's weighted violation load to a 0-100 score relative
    to the busiest zone seen in the lookback window. This is intentionally
    relative (not an absolute calibrated probability) — it answers "which
    zones need attention right now relative to each other," which is what
    the dashboard actually needs to drive officer deployment decisions.
    """
    if violation_count == 0:
        return BASELINE_SCORE
    if max_severity_sum_seen <= 0:
        return BASELINE_SCORE
    relative = (severity_sum / max_severity_sum_seen) * 100
    # Floor at BASELINE_SCORE so a zone with *some* activity never reads
    # as less risky than a zone with literally zero recorded data.
    return round(max(relative, BASELINE_SCORE), 1)


def get_zone_risk_scores(db: Session, lookback_hours: int = 24) -> List[Dict]:
    """Returns [{zone, risk_score, violation_count}, ...] for every known
    zone, using violations from the last `lookback_hours`."""
    since = utcnow_naive() - datetime.timedelta(hours=lookback_hours)

    rows = (
        db.query(
            Violation.zone,
            Violation.severity,
            func.count(Violation.id).label("count"),
        )
        .filter(Violation.timestamp >= since, Violation.zone.isnot(None))
        .group_by(Violation.zone, Violation.severity)
        .all()
    )

    zone_stats: Dict[str, Dict] = {}
    for zone, severity, count in rows:
        stats = zone_stats.setdefault(zone, {"count": 0, "severity_sum": 0.0})
        stats["count"] += count
        stats["severity_sum"] += SEVERITY_WEIGHT.get(severity, 1.5) * count

    max_severity_sum = max((s["severity_sum"] for s in zone_stats.values()), default=0.0)

    # Ensure every known zone appears, even with zero violations, so the
    # frontend's fixed zone list always has a score to render.
    all_zones = set(KNOWN_ZONES) | set(zone_stats.keys())

    results = []
    for zone in all_zones:
        stats = zone_stats.get(zone, {"count": 0, "severity_sum": 0.0})
        score = _compute_zone_score(stats["count"], stats["severity_sum"], max_severity_sum)
        results.append({
            "zone": zone,
            "risk_score": score,
            "violation_count": stats["count"],
        })

    results.sort(key=lambda r: r["risk_score"], reverse=True)
    return results


def get_city_risk_score(zone_scores: List[Dict]) -> float:
    """City-wide score is the violation-count-weighted average of zone
    scores, so a high score in a busy zone matters more than the same
    score in a near-empty one."""
    if not zone_scores:
        return BASELINE_SCORE
    total_weight = sum(z["violation_count"] for z in zone_scores)
    if total_weight == 0:
        return BASELINE_SCORE
    weighted = sum(z["risk_score"] * z["violation_count"] for z in zone_scores)
    return round(weighted / total_weight, 1)


def forecast_zone_risk(db: Session, zone: str, horizon_minutes: int = 120,
                        step_minutes: int = 15) -> Dict:
    """
    Short-horizon forecast using weighted-recency extrapolation: recent
    hours count more than older ones, and the trend (rising/falling) over
    the lookback window is linearly projected forward, clamped to [0,100].

    This is a transparent heuristic, not ARIMA — see module docstring for
    why. It will under-react to sudden events (an accident 5 minutes ago)
    and over-smooth volatile zones; treat it as a directional signal for
    pre-positioning officers, not a precise prediction.
    """
    lookback_hours = 6
    since = utcnow_naive() - datetime.timedelta(hours=lookback_hours)

    rows = (
        db.query(
            # NOTE: date_trunc is PostgreSQL-specific. Since this project
            # uses PostgreSQL as its database (per project setup), this is
            # safe — but if you ever point DATABASE_URL at SQLite for local
            # testing, swap this for strftime('%Y-%m-%d %H', ...) instead.
            func.date_trunc('hour', Violation.timestamp).label("hour_bucket"),
            func.count(Violation.id).label("count"),
        )
        .filter(Violation.timestamp >= since, Violation.zone == zone)
        .group_by("hour_bucket")
        .order_by("hour_bucket")
        .all()
    )

    counts = [r.count for r in rows]
    current_risk = get_zone_risk_scores(db, lookback_hours=24)
    current = next((z["risk_score"] for z in current_risk if z["zone"] == zone), BASELINE_SCORE)

    if len(counts) < 2:
        # Not enough history yet — flat forecast at current risk rather
        # than fabricating a trend from a single data point.
        trend_per_hour = 0.0
    else:
        # Simple slope between first-half and second-half average —
        # deliberately simple and auditable rather than a black-box fit.
        midpoint = len(counts) // 2
        first_half_avg = sum(counts[:midpoint]) / max(midpoint, 1)
        second_half_avg = sum(counts[midpoint:]) / max(len(counts) - midpoint, 1)
        trend_per_hour = (second_half_avg - first_half_avg) * 5  # scale to risk-points/hr

    forecast = []
    steps = horizon_minutes // step_minutes
    for i in range(1, steps + 1):
        minutes_ahead = i * step_minutes
        projected = current + trend_per_hour * (minutes_ahead / 60)
        forecast.append({
            "minutes_ahead": minutes_ahead,
            "predicted_risk": round(min(max(projected, 0), 100), 1),
        })

    return {"zone": zone, "current_risk": current, "forecast": forecast}
