"""
Violation type definitions, fine amounts, and class-to-violation mapping.

Fine amounts are illustrative defaults based on Motor Vehicles
(Amendment) Act 2019 ranges — adjust FINE_INR per your state's actual
notified amounts before using this for real enforcement.
"""

# Indian Motor Vehicles Act — illustrative fine amounts (₹)
FINE_INR = {
    "no_helmet": 1000,
    "triple_riding": 1000,
    "no_seatbelt": 1000,
    "wrong_side": 1000,
    "illegal_parking": 500,
    "stop_line_violation": 500,
    "red_light_violation": 1000,
    "no_plate": 500,
}

VIOLATION_LABELS = {
    "no_helmet": "Helmet violation",
    "triple_riding": "Triple riding",
    "no_seatbelt": "No seatbelt",
    "wrong_side": "Wrong side driving",
    "illegal_parking": "Illegal parking",
    "stop_line_violation": "Stop line violation",
    "red_light_violation": "Red light violation",
    "no_plate": "No license plate",
}

# Map a custom-trained YOLO model's class names directly to violation types.
# If you're using a generic/pretrained model (e.g. stock YOLOv8n/YOLO11n
# trained on COCO), this mapping won't have helmet/seatbelt classes —
# see ViolationRuleEngine below for the COCO-class fallback heuristics.
DIRECT_CLASS_TO_VIOLATION = {
    "no_helmet": "no_helmet",
    "no_seatbelt": "no_seatbelt",
    "wrong_side": "wrong_side",
    "illegal_parking": "illegal_parking",
    "stop_line_violation": "stop_line_violation",
    "red_light_violation": "red_light_violation",
}

# COCO class names relevant to traffic scenes (used by the fallback engine
# when running a stock/pretrained model that has no violation-specific classes)
COCO_VEHICLE_CLASSES = {"car", "motorcycle", "bus", "truck", "bicycle"}
COCO_PERSON_CLASS = "person"
