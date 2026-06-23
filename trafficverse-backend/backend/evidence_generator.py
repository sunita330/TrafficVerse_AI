"""
TrafficVerse AI — Evidence Generator (Phase 6)
==================================================
Generates two artifacts per violation, matching what's already
documented in trafficverse_architecture.html ("Evidence PDF Generator
· ReportLab · QR-signed · court-ready" and "QR-signed evidence ·
SHA-256 hash embedded · tamper-proof"):

1. An annotated evidence image — the original frame with the
   violation's bounding box drawn on it, saved as a JPEG.
2. A PDF report — violation details, the annotated image, a QR code
   that encodes a SHA-256 hash of the image bytes (so anyone can
   verify the image hasn't been altered since it was generated), and
   a chain-of-custody footer.

IMPORTANT — what "tamper-proof" means here, honestly: this embeds a
verifiable hash so post-generation tampering with the *image file* is
detectable. It does NOT cryptographically prove the original camera
frame wasn't altered before this code ever saw it (that would require
camera-side signing, outside this backend's scope). Treat this as
"chain-of-custody from ingestion onward," not an end-to-end guarantee.
"""
import os
import hashlib
import datetime
from typing import Optional, Dict

import cv2
import numpy as np
import qrcode
from reportlab.lib.pagesizes import A4
from reportlab.lib.units import mm
from reportlab.lib import colors
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image as RLImage
)
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle

from database import utcnow_naive

EVIDENCE_DIR = os.getenv("EVIDENCE_DIR", "evidence")
os.makedirs(EVIDENCE_DIR, exist_ok=True)

BOX_COLOR_BGR = (51, 51, 255)   # matches the frontend's --c3 red, in BGR for OpenCV


def _draw_bbox(frame: np.ndarray, bbox: Dict[str, float], label: str) -> np.ndarray:
    """Returns a copy of frame with the violation box + label drawn on it."""
    annotated = frame.copy()
    x1, y1, x2, y2 = int(bbox["x1"]), int(bbox["y1"]), int(bbox["x2"]), int(bbox["y2"])
    cv2.rectangle(annotated, (x1, y1), (x2, y2), BOX_COLOR_BGR, 3)

    # Label background for readability against any frame content
    (text_w, text_h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
    label_y = max(y1 - 8, text_h + 4)
    cv2.rectangle(annotated, (x1, label_y - text_h - 6), (x1 + text_w + 8, label_y + 4), BOX_COLOR_BGR, -1)
    cv2.putText(annotated, label, (x1 + 4, label_y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    return annotated


def _save_annotated_image(frame: np.ndarray, bbox: Dict[str, float], label: str,
                           evidence_id: str) -> str:
    annotated = _draw_bbox(frame, bbox, label)
    filename = f"{evidence_id}.jpg"
    path = os.path.join(EVIDENCE_DIR, filename)
    cv2.imwrite(path, annotated, [cv2.IMWRITE_JPEG_QUALITY, 90])
    return path


def _sha256_of_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            h.update(chunk)
    return h.hexdigest()


def _make_qr_image(data: str, out_path: str) -> str:
    qr = qrcode.QRCode(box_size=6, border=2)
    qr.add_data(data)
    qr.make(fit=True)
    img = qr.make_image(fill_color="black", back_color="white")
    img.save(out_path)
    return out_path


def generate_evidence_pdf(
    evidence_id: str,
    violation_label: str,
    plate: Optional[str],
    confidence: float,
    fine_inr: int,
    zone: Optional[str],
    camera_id: Optional[str],
    timestamp: datetime.datetime,
    annotated_image_path: str,
    image_sha256: str,
    status: str,
    severity: str,
) -> str:
    """Builds the court-ready PDF and returns its file path."""
    pdf_path = os.path.join(EVIDENCE_DIR, f"{evidence_id}.pdf")

    qr_payload = f"evidence_id={evidence_id}|sha256={image_sha256}"
    qr_path = os.path.join(EVIDENCE_DIR, f"{evidence_id}_qr.png")
    _make_qr_image(qr_payload, qr_path)

    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "TVTitle", parent=styles["Title"], textColor=colors.HexColor("#0a1525"), fontSize=18
    )
    label_style = ParagraphStyle(
        "TVLabel", parent=styles["Normal"], textColor=colors.HexColor("#64748b"), fontSize=8
    )
    mono_style = ParagraphStyle(
        "TVMono", parent=styles["Normal"], fontName="Courier", fontSize=8,
        textColor=colors.HexColor("#1e3a5f")
    )

    doc = SimpleDocTemplate(
        pdf_path, pagesize=A4,
        topMargin=20 * mm, bottomMargin=20 * mm, leftMargin=20 * mm, rightMargin=20 * mm,
    )
    story = []

    story.append(Paragraph("TrafficVerse AI — Violation Evidence Report", title_style))
    story.append(Spacer(1, 4 * mm))
    story.append(Paragraph(f"Evidence ID: {evidence_id}", mono_style))
    story.append(Spacer(1, 6 * mm))

    # Annotated evidence image
    try:
        story.append(RLImage(annotated_image_path, width=160 * mm, height=90 * mm, kind="proportional"))
    except Exception:
        # If the image can't be loaded (corrupt frame, etc.), the PDF still
        # generates with the data table below rather than failing outright.
        story.append(Paragraph("[Evidence image unavailable]", styles["Normal"]))
    story.append(Spacer(1, 6 * mm))

    rows = [
        ["Violation type", violation_label],
        ["License plate", plate or "Not legible / not detected"],
        ["Detection confidence", f"{confidence * 100:.1f}%"],
        ["Recommended fine", f"Rs. {fine_inr}"],
        ["Zone", zone or "Unknown"],
        ["Camera ID", camera_id or "Manual upload"],
        ["Timestamp (UTC)", timestamp.strftime("%Y-%m-%d %H:%M:%S")],
        ["Status", status.replace("_", " ").title()],
        ["Severity", severity.title()],
    ]
    table = Table(rows, colWidths=[50 * mm, 110 * mm])
    table.setStyle(TableStyle([
        ("FONTSIZE", (0, 0), (-1, -1), 9),
        ("TEXTCOLOR", (0, 0), (0, -1), colors.HexColor("#64748b")),
        ("FONTNAME", (0, 0), (0, -1), "Helvetica-Bold"),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
        ("TOPPADDING", (0, 0), (-1, -1), 6),
        ("LINEBELOW", (0, 0), (-1, -2), 0.5, colors.HexColor("#e2e8f0")),
    ]))
    story.append(table)
    story.append(Spacer(1, 8 * mm))

    # QR + integrity section
    story.append(Paragraph("Tamper-evidence verification", styles["Heading4"]))
    story.append(Paragraph(
        "Scan the QR code or compare the hash below against the SHA-256 of "
        "the evidence image file to verify it has not been altered since "
        "generation. This establishes chain-of-custody from the moment "
        "this report was generated; it does not independently verify the "
        "camera source.",
        label_style
    ))
    story.append(Spacer(1, 3 * mm))
    story.append(RLImage(qr_path, width=30 * mm, height=30 * mm))
    story.append(Spacer(1, 2 * mm))
    story.append(Paragraph(f"SHA-256: {image_sha256}", mono_style))
    story.append(Spacer(1, 8 * mm))

    story.append(Paragraph(
        f"Generated by TrafficVerse AI v2.0 on "
        f"{utcnow_naive().strftime('%Y-%m-%d %H:%M:%S')} UTC. "
        "This report is generated by an automated computer-vision system "
        "and is subject to human review before enforcement action, per "
        "the status field above.",
        label_style
    ))

    doc.build(story)

    # QR image is only an intermediate artifact for the PDF — remove it so
    # /evidence doesn't accumulate stray PNGs alongside the .jpg/.pdf pair.
    try:
        os.remove(qr_path)
    except OSError:
        pass

    return pdf_path


def generate_evidence(frame: np.ndarray, bbox: Dict[str, float], evidence_id: str,
                       violation_label: str, plate: Optional[str], confidence: float,
                       fine_inr: int, zone: Optional[str], camera_id: Optional[str],
                       timestamp: datetime.datetime, status: str, severity: str) -> Dict[str, str]:
    """
    Single entry point called from main.py after a violation is persisted.
    Returns {"image_path":..., "pdf_path":..., "image_sha256":...}.

    If frame is None (e.g. the source frame couldn't be re-read), evidence
    generation is skipped gracefully — callers should check for None paths
    rather than assume evidence always exists.
    """
    if frame is None:
        return {"image_path": None, "pdf_path": None, "image_sha256": None}

    image_path = _save_annotated_image(frame, bbox, violation_label, evidence_id)
    image_sha256 = _sha256_of_file(image_path)
    pdf_path = generate_evidence_pdf(
        evidence_id=evidence_id, violation_label=violation_label, plate=plate,
        confidence=confidence, fine_inr=fine_inr, zone=zone, camera_id=camera_id,
        timestamp=timestamp, annotated_image_path=image_path,
        image_sha256=image_sha256, status=status, severity=severity,
    )
    return {"image_path": image_path, "pdf_path": pdf_path, "image_sha256": image_sha256}
