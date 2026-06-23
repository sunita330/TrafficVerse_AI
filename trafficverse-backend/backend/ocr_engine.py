"""
TrafficVerse AI — License Plate OCR (Phase 4)
=================================================
Wraps PaddleOCR. Crops the region around a detected vehicle (or a
dedicated license_plate box if your model has that class) and reads
the plate text.

NOTE: PaddleOCR's stock model reads general text, not Indian plates
specifically. Indian plate format is typically:
  [State Code][District Code][Series Letters][4 digits]
  e.g. KA01AB1234

We apply a light regex-based cleanup pass after OCR to strip noise
characters and validate against this pattern. This improves apparent
accuracy but does NOT replace fine-tuning PaddleOCR on an Indian
plate dataset for production-grade accuracy.
"""
import re
import numpy as np
from typing import Optional, Tuple

from paddleocr import PaddleOCR

_ocr_engine: Optional[PaddleOCR] = None

# Loose Indian plate pattern — used to score/clean OCR output, not to reject it
INDIAN_PLATE_PATTERN = re.compile(r"^[A-Z]{2}[0-9]{1,2}[A-Z]{1,3}[0-9]{4}$")


def get_ocr_engine() -> PaddleOCR:
    global _ocr_engine
    if _ocr_engine is None:
        # use_angle_cls handles slightly rotated/tilted plates
        _ocr_engine = PaddleOCR(use_angle_cls=True, lang="en", show_log=False)
    return _ocr_engine


def _clean_plate_text(raw: str) -> str:
    text = raw.upper()
    text = re.sub(r"[^A-Z0-9]", "", text)
    return text


def read_plate(image: np.ndarray, bbox: Optional[dict] = None) -> Tuple[Optional[str], float]:
    """
    Args:
        image: full frame (BGR, numpy array)
        bbox: optional {x1,y1,x2,y2} to crop to the vehicle/plate region
              before OCR. If omitted, OCR runs on the full image (slower,
              noisier — only use this for already-cropped plate images).
    Returns:
        (plate_text, confidence) — plate_text is None if nothing legible found.
    """
    ocr = get_ocr_engine()

    crop = image
    if bbox:
        h, w = image.shape[:2]
        x1, y1 = max(0, int(bbox["x1"])), max(0, int(bbox["y1"]))
        x2, y2 = min(w, int(bbox["x2"])), min(h, int(bbox["y2"]))
        if x2 > x1 and y2 > y1:
            crop = image[y1:y2, x1:x2]

    result = ocr.ocr(crop, cls=True)
    if not result or not result[0]:
        return None, 0.0

    # Pick the highest-confidence text line — plates are usually the
    # most prominent text in a cropped vehicle region.
    best_text, best_conf = None, 0.0
    for line in result[0]:
        _, (text, conf) = line
        if conf > best_conf:
            best_text, best_conf = text, conf

    if best_text is None:
        return None, 0.0

    cleaned = _clean_plate_text(best_text)

    # Bonus confidence nudge if it matches the expected Indian format —
    # this is a heuristic signal, not a guarantee of correctness.
    if INDIAN_PLATE_PATTERN.match(cleaned):
        best_conf = min(1.0, best_conf + 0.03)

    return cleaned, round(float(best_conf), 4)
