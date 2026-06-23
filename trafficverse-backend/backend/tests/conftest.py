"""
Shared pytest fixtures.

The CI runner doesn't have a GPU and shouldn't need to download
multi-hundred-MB model weights just to verify the API contract (routes,
schemas, DB writes, status logic) is correct — that's what these tests
check. Heavy ML correctness (does YOLO actually detect a helmet) is a
separate concern from "does the FastAPI app wire everything together
correctly," and the latter is what's practical to run in CI on every
push without a GPU runner.

This stubs `ultralytics` and `paddleocr` with minimal fakes BEFORE
pipeline.py / ocr_engine.py import them, using sys.modules injection —
the same approach used manually throughout this project's development
to verify main.py end-to-end without the full ML stack installed.
"""
import sys
import os
import types
import pytest


def _install_stub_modules():
    if "ultralytics" not in sys.modules:
        ultralytics_stub = types.ModuleType("ultralytics")

        class _FakeYOLO:
            def __init__(self, path):
                self.names = {0: "person", 1: "car", 2: "motorcycle", 3: "bus", 4: "truck"}

            def predict(self, *a, **k):
                class R:
                    boxes = None
                return [R()]

            def track(self, *a, **k):
                class R:
                    boxes = None
                return [R()]

        ultralytics_stub.YOLO = _FakeYOLO
        sys.modules["ultralytics"] = ultralytics_stub

    if "paddleocr" not in sys.modules:
        paddleocr_stub = types.ModuleType("paddleocr")

        class _FakePaddleOCR:
            def __init__(self, *a, **k):
                pass

            def ocr(self, *a, **k):
                return None  # no plate text — tests that need OCR results override this

        paddleocr_stub.PaddleOCR = _FakePaddleOCR
        sys.modules["paddleocr"] = paddleocr_stub


_install_stub_modules()


@pytest.fixture()
def client(tmp_path, monkeypatch):
    """A TestClient backed by a fresh throwaway SQLite DB per test."""
    db_path = tmp_path / "test.db"
    monkeypatch.setenv("DATABASE_URL", f"sqlite:////{db_path}")
    monkeypatch.setenv("EVIDENCE_DIR", str(tmp_path / "evidence"))
    monkeypatch.setenv("ANTHROPIC_API_KEY", "")  # force template fallback in copilot tests
    os.makedirs(tmp_path / "evidence", exist_ok=True)

    # Re-import main fresh so it picks up the monkeypatched env vars —
    # main.py reads DATABASE_URL etc. at module load time via database.py.
    for mod in ["main", "database", "pipeline", "ocr_engine", "report_engine",
                "evidence_generator", "risk_engine", "copilot_engine"]:
        sys.modules.pop(mod, None)

    import main as main_module
    from fastapi.testclient import TestClient

    with TestClient(main_module.app) as c:
        yield c
