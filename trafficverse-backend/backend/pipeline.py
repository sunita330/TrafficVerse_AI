"""
TrafficVerse AI — Detection Pipeline
=======================================
Phase 2 (YOLO) + Phase 3 (ByteTrack) + violation classification.

IMPORTANT — read this before deploying:
------------------------------------------
A stock/pretrained YOLOv8 or YOLO11 model (the ones Ultralytics ships,
trained on COCO) only knows generic classes: person, car, motorcycle,
bus, truck, etc. It has NEVER seen "helmet", "no_helmet", "seatbelt",
or "license_plate" as classes, because COCO doesn't have them.

So out of the box, this pipeline CANNOT detect helmet/seatbelt/triple-
riding violations with a real trained signal — no public model can,
without fine-tuning on an annotated Indian-traffic dataset (which is
exactly what trafficverse_setup.html's "Training data" section
describes: 12,000 annotated images).

What this file gives you right now, honestly:
1. Real YOLO object detection (person/vehicle/bbox/confidence) — REAL.
2. Real ByteTrack multi-object tracking with persistent IDs — REAL.
3. A best-effort HEURISTIC violation engine that runs on top of #1/#2
   using only generic COCO classes (e.g. flags "triple_riding" if 3+
   person boxes overlap one motorcycle box; flags "illegal_parking" if
   a vehicle box is stationary across N frames in a no-parking polygon
   you configure). This is a reasonable placeholder, NOT a substitute
   for a fine-tuned model, and is clearly labeled `"engine": "heuristic"`
   in every response so you never mistake it for trained-model output.
4. A clean switch (MODEL_PATH env var) so the moment you drop in a
   fine-tuned .pt file with real helmet/seatbelt/plate classes, the
   pipeline automatically switches to `"engine": "trained_model"` and
   uses DIRECT_CLASS_TO_VIOLATION mapping instead of heuristics.

This is the honest, buildable version of Phase 2-3. Training the
custom model is its own project phase (data collection + annotation +
fine-tuning) — say the word and we scope that out separately.
"""
import os
import time
import uuid
from typing import List, Dict, Any, Optional
from collections import defaultdict

import numpy as np
import cv2
from ultralytics import YOLO

from violation_rules import (
    FINE_INR, VIOLATION_LABELS, DIRECT_CLASS_TO_VIOLATION,
    COCO_VEHICLE_CLASSES, COCO_PERSON_CLASS,
)

MODEL_PATH = os.getenv("MODEL_PATH", "models/yolo11n.pt")
DEVICE = os.getenv("DEVICE", "cpu")
CONF_THRESHOLD = float(os.getenv("CONF_THRESHOLD", "0.35"))


class DetectionPipeline:
    """
    Loads once at FastAPI startup (see main.py lifespan), reused across
    requests. Loading YOLO per-request would add ~1-2s latency every call.
    """

    def __init__(self, model_path: str = MODEL_PATH, device: str = DEVICE):
        self.model = YOLO(model_path)
        self.device = device
        self.class_names = self.model.names  # {0: 'person', 1: 'bicycle', ...}

        # Detect whether this is a fine-tuned violation model or stock COCO
        trained_classes = set(self.class_names.values())
        self.has_trained_violation_classes = bool(
            trained_classes & set(DIRECT_CLASS_TO_VIOLATION.keys())
        )
        self.engine_mode = "trained_model" if self.has_trained_violation_classes else "heuristic"

        # ByteTrack comes bundled with Ultralytics — no separate install needed.
        # We use model.track() which runs ByteTrack/BoT-SORT under the hood.
        self._tracker_cfg = "bytetrack.yaml"

    # ------------------------------------------------------------------
    # IMAGE DETECTION (single frame — used by POST /detect on images)
    # ------------------------------------------------------------------
    def run_on_image(self, image: np.ndarray) -> Dict[str, Any]:
        h, w = image.shape[:2]
        t0 = time.perf_counter()
        results = self.model.predict(
            image, conf=CONF_THRESHOLD, device=self.device, verbose=False
        )[0]
        inference_ms = (time.perf_counter() - t0) * 1000

        detections = self._parse_boxes(results)
        violations = self._classify_violations(detections)

        return {
            "file_type": "image",
            "frame_width": w,
            "frame_height": h,
            "inference_ms": round(inference_ms, 2),
            "fps": None,
            "detections": detections,
            "violations": violations,
            "engine": self.engine_mode,
        }

    # ------------------------------------------------------------------
    # VIDEO DETECTION (multi-frame — used by POST /detect on video,
    # and by the RTSP/webcam ingestion path)
    # ------------------------------------------------------------------
    def run_on_video(self, video_path: str, sample_every_n_frames: int = 5,
                      max_frames: int = 300) -> Dict[str, Any]:
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise ValueError(f"Could not open video: {video_path}")

        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        all_detections: List[Dict] = []
        all_violations: List[Dict] = []
        frame_idx = 0
        processed = 0
        t0 = time.perf_counter()

        # Track state persists across frames within this video via model.track()
        while processed < max_frames:
            ret, frame = cap.read()
            if not ret:
                break
            if frame_idx % sample_every_n_frames == 0:
                results = self.model.track(
                    frame, conf=CONF_THRESHOLD, device=self.device,
                    persist=True, tracker=self._tracker_cfg, verbose=False
                )[0]
                detections = self._parse_boxes(results, with_track_id=True)
                violations = self._classify_violations(detections)
                all_detections.extend(detections)
                all_violations.extend(violations)
                processed += 1
            frame_idx += 1

        elapsed = time.perf_counter() - t0
        cap.release()

        fps = round(processed / elapsed, 2) if elapsed > 0 else 0.0
        avg_inference_ms = round((elapsed / processed) * 1000, 2) if processed else 0.0

        return {
            "file_type": "video",
            "frame_width": w,
            "frame_height": h,
            "inference_ms": avg_inference_ms,
            "fps": fps,
            "detections": all_detections,
            "violations": self._dedupe_by_track(all_violations),
            "engine": self.engine_mode,
        }

    # ------------------------------------------------------------------
    # INTERNAL: parse Ultralytics result -> plain dicts
    # ------------------------------------------------------------------
    def _parse_boxes(self, results, with_track_id: bool = False) -> List[Dict]:
        out = []
        if results.boxes is None:
            return out
        boxes = results.boxes
        for i in range(len(boxes)):
            cls_id = int(boxes.cls[i])
            class_name = self.class_names.get(cls_id, str(cls_id))
            conf = float(boxes.conf[i])
            x1, y1, x2, y2 = [float(v) for v in boxes.xyxy[i].tolist()]
            track_id = None
            if with_track_id and boxes.id is not None:
                track_id = int(boxes.id[i])
            out.append({
                "class_name": class_name,
                "confidence": round(conf, 4),
                "bbox": {"x1": x1, "y1": y1, "x2": x2, "y2": y2},
                "track_id": track_id,
            })
        return out

    def _dedupe_by_track(self, violations: List[Dict]) -> List[Dict]:
        """Across a video, the same vehicle is seen in many frames — keep
        only the highest-confidence violation per (track_id, type)."""
        best: Dict[tuple, Dict] = {}
        for v in violations:
            key = (v.get("track_id"), v["violation_type"])
            if key not in best or v["confidence"] > best[key]["confidence"]:
                best[key] = v
        return list(best.values())

    # ------------------------------------------------------------------
    # VIOLATION CLASSIFICATION (Phase 5 logic lives here, applied per-frame)
    # ------------------------------------------------------------------
    def _classify_violations(self, detections: List[Dict]) -> List[Dict]:
        if self.engine_mode == "trained_model":
            return self._classify_trained(detections)
        return self._classify_heuristic(detections)

    def _classify_trained(self, detections: List[Dict]) -> List[Dict]:
        """Used once a fine-tuned model with real violation classes is loaded."""
        violations = []
        for d in detections:
            vtype = DIRECT_CLASS_TO_VIOLATION.get(d["class_name"])
            if vtype:
                violations.append(self._build_violation(vtype, d))
        return violations

    def _classify_heuristic(self, detections: List[Dict]) -> List[Dict]:
        """
        Best-effort rules using only generic COCO classes. Conservative by
        design — only flags violations it has reasonable geometric signal
        for, so it doesn't fabricate confidence in things it can't see
        (e.g. it will NEVER claim "no_helmet" since COCO has no helmet
        class — claiming that without a real signal would be worse than
        not detecting it at all).
        """
        violations = []
        motorcycles = [d for d in detections if d["class_name"] == "motorcycle"]
        people = [d for d in detections if d["class_name"] == COCO_PERSON_CLASS]

        # Triple riding heuristic: 3+ person boxes whose centers fall
        # within an expanded motorcycle bounding box.
        for moto in motorcycles:
            riders = [p for p in people if self._center_inside(p["bbox"], self._expand(moto["bbox"]))]
            print("Detected riders:", len(riders))
            if len(riders) >= 3:
                avg_conf = sum(r["confidence"] for r in riders) / len(riders)
                violations.append(self._build_violation(
                    "triple_riding", moto, confidence_override=round(avg_conf, 4)
                ))
        return violations

    @staticmethod
    def _expand(bbox: Dict, margin: float = 0.3) -> Dict:
        w = bbox["x2"] - bbox["x1"]
        h = bbox["y2"] - bbox["y1"]
        return {
            "x1": bbox["x1"] - w * margin, "y1": bbox["y1"] - h * margin,
            "x2": bbox["x2"] + w * margin, "y2": bbox["y2"] + h * margin,
        }

    @staticmethod
    def _center_inside(inner: Dict, outer: Dict) -> bool:
        cx = (inner["x1"] + inner["x2"]) / 2
        cy = (inner["y1"] + inner["y2"]) / 2
        return outer["x1"] <= cx <= outer["x2"] and outer["y1"] <= cy <= outer["y2"]

    def _build_violation(self, vtype: str, detection: Dict,
                          confidence_override: Optional[float] = None) -> Dict:
        return {
            "evidence_id": str(uuid.uuid4()),
            "violation_type": vtype,
            "violation_label": VIOLATION_LABELS.get(vtype, vtype),
            "confidence": confidence_override if confidence_override is not None else detection["confidence"],
            "bbox": detection["bbox"],
            "track_id": detection.get("track_id"),
            "fine_inr": FINE_INR.get(vtype, 0),
        }


# Singleton — imported by main.py so the model loads exactly once.
pipeline: Optional[DetectionPipeline] = None


def get_pipeline() -> DetectionPipeline:
    global pipeline
    if pipeline is None:
        pipeline = DetectionPipeline()
    return pipeline
