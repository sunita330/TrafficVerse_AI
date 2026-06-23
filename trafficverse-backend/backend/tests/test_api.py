"""
API contract tests — verifies every endpoint responds correctly and
the report-engine safety rules actually hold, the same way they were
manually verified throughout this project's development.

Run locally with:
    cd backend && pip install pytest httpx -r requirements.txt
    pytest tests/ -v
"""
from database import utcnow_naive


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"


def test_stats_empty_db(client):
    r = client.get("/api/stats")
    assert r.status_code == 200
    data = r.json()
    assert data["violations_today"] == 0
    assert data["cameras_online"] == 0


def test_history_empty_db(client):
    r = client.get("/api/history")
    assert r.status_code == 200
    data = r.json()
    assert data["total"] == 0
    assert data["items"] == []


def test_analytics_empty_db(client):
    r = client.get("/api/analytics")
    assert r.status_code == 200
    data = r.json()
    assert len(data["hourly_trend"]) == 24
    assert data["total_violations"] == 0


def test_analytics_dashboard_empty_db(client):
    r = client.get("/api/analytics/dashboard")
    assert r.status_code == 200
    data = r.json()
    assert data["camera_performance"] == []
    assert data["zone_breakdown"] == []


def test_risk_zones_empty_db(client):
    """Even with zero data, every known zone should appear at baseline."""
    r = client.get("/api/risk/zones")
    assert r.status_code == 200
    data = r.json()
    assert len(data["zones"]) >= 6  # KNOWN_ZONES in risk_engine.py
    assert all(z["risk_score"] >= 15.0 for z in data["zones"])


def test_evidence_not_found(client):
    r = client.get("/api/evidence/does-not-exist")
    assert r.status_code == 404


def test_status_update_not_found(client):
    r = client.patch("/api/violations/does-not-exist/status?new_status=confirmed")
    assert r.status_code == 404


def test_status_update_invalid_status(client):
    r = client.patch("/api/violations/anything/status?new_status=not_a_real_status")
    assert r.status_code == 400


def test_copilot_template_fallback(client):
    """No ANTHROPIC_API_KEY set (see conftest) -> used_llm must be False,
    and the reply must still contain real (if empty) data, not a 500."""
    r = client.post("/api/copilot/ask", json={"message": "What's the city risk score?"})
    assert r.status_code == 200
    data = r.json()
    assert data["used_llm"] is False
    assert len(data["reply"]) > 0


def test_report_engine_heuristic_never_auto_confirms():
    """Safety-critical rule: a heuristic-engine violation must never be
    auto-confirmed, regardless of confidence. Verified directly against
    report_engine.py rather than through HTTP, since this is core logic
    that every other safety property depends on."""
    from report_engine import build_violation_report

    raw = {
        "evidence_id": "test-1", "violation_type": "triple_riding",
        "confidence": 0.99, "bbox": {"x1": 0, "y1": 0, "x2": 10, "y2": 10},
        "track_id": 1,
    }
    report = build_violation_report(
        raw, plate="KA01AB1234", plate_confidence=0.99,
        camera_id="CAM-1", zone="MG Road", engine="heuristic",
    )
    assert report.status == "needs_review"
    assert "heuristic" in report.review_reason.lower()


def test_report_engine_no_plate_never_auto_confirms():
    """Safety-critical rule: missing plate must never auto-confirm,
    even with a trained model and high confidence."""
    from report_engine import build_violation_report

    raw = {
        "evidence_id": "test-2", "violation_type": "red_light_violation",
        "confidence": 0.97, "bbox": {"x1": 0, "y1": 0, "x2": 10, "y2": 10},
        "track_id": 2,
    }
    report = build_violation_report(
        raw, plate=None, plate_confidence=None,
        camera_id="CAM-1", zone="MG Road", engine="trained_model",
    )
    assert report.status == "needs_review"
    assert "plate" in report.review_reason.lower()


def test_report_engine_high_confidence_trained_model_auto_confirms():
    """Confirms the positive case too — auto-confirm should actually
    happen when conditions are met, not just never happen."""
    from report_engine import build_violation_report

    raw = {
        "evidence_id": "test-3", "violation_type": "no_helmet",
        "confidence": 0.95, "bbox": {"x1": 0, "y1": 0, "x2": 10, "y2": 10},
        "track_id": 3,
    }
    report = build_violation_report(
        raw, plate="KA01AB1234", plate_confidence=0.95,
        camera_id="CAM-1", zone="MG Road", engine="trained_model",
    )
    assert report.status == "confirmed"


def test_evidence_generation_creates_real_files(tmp_path, monkeypatch):
    """Confirms evidence_generator actually writes files and the SHA-256
    hash actually changes if the file is tampered with — the same check
    performed manually during development."""
    import numpy as np
    monkeypatch.setenv("EVIDENCE_DIR", str(tmp_path))
    import importlib
    import evidence_generator
    importlib.reload(evidence_generator)

    frame = np.full((200, 200, 3), 50, dtype=np.uint8)
    result = evidence_generator.generate_evidence(
        frame=frame, bbox={"x1": 10, "y1": 10, "x2": 100, "y2": 100},
        evidence_id="pytest-evidence", violation_label="Test violation",
        plate="KA01AB1234", confidence=0.9, fine_inr=1000, zone="Test Zone",
        camera_id="CAM-TEST", timestamp=utcnow_naive(),
        status="confirmed", severity="high",
    )
    assert result["image_path"] is not None
    assert result["pdf_path"] is not None
    import os
    assert os.path.exists(result["image_path"])
    assert os.path.exists(result["pdf_path"])

    original_hash = result["image_sha256"]
    with open(result["image_path"], "ab") as f:
        f.write(b"tampered")
    tampered_hash = evidence_generator._sha256_of_file(result["image_path"])
    assert tampered_hash != original_hash
