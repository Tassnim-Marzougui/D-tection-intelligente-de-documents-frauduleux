import cv2
import numpy as np
import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")
from fastapi.testclient import TestClient

from docguard_ai.api.main import create_app


class FakeDetector:
    name, thr = "fake", 0.5

    def predict(self, rgb):
        return {"score": 0.9, "forged": True, "threshold": 0.5, "n_patches": 4,
                "suspect_box": {"x": 0, "y": 0, "w": 224, "h": 224}, "model": "fake"}


class FakeCollection:
    def __init__(self):
        self.docs = []

    def insert_one(self, d):
        self.docs.append(d)
        return type("R", (), {"inserted_id": len(self.docs)})()


def png_bytes(h=300, w=400):
    img = (np.random.default_rng(0).random((h, w, 3)) * 255).astype(np.uint8)
    return cv2.imencode(".png", img)[1].tobytes()


@pytest.fixture
def setup():
    col = FakeCollection()
    with TestClient(create_app(FakeDetector(), col)) as c:
        yield c, col


def test_health(setup):
    r = setup[0].get("/health")
    assert r.status_code == 200 and r.json()["model"] == "fake"


def test_predict_ok_and_saved(setup):
    c, col = setup
    r = c.post("/predict", files={"file": ("a.png", png_bytes(), "image/png")})
    j = r.json()
    assert r.status_code == 200 and j["forged"] is True and j["width"] == 400 and j["height"] == 300
    assert len(col.docs) == 1 and "sha256" in col.docs[0]


def test_predict_rejects_non_image(setup):
    r = setup[0].post("/predict", files={"file": ("a.txt", b"pas une image", "text/plain")})
    assert r.status_code == 400


def test_metrics_exposed(setup):
    c = setup[0]
    c.post("/predict", files={"file": ("a.png", png_bytes(), "image/png")})
    assert "docguard_predictions_total" in c.get("/metrics").text
