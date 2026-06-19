"""
tests/test_api.py — Unit tests for the FastAPI application

Uses FastAPI's TestClient (httpx) for synchronous testing.
The model is NOT loaded in these tests — they verify the API contract
when no checkpoint is present (503 behaviour) and health endpoint correctness.
"""
import pytest
from fastapi.testclient import TestClient

# We need to ensure no model is loaded during tests
import os
os.environ["MEDSEG_CHECKPOINT"] = "./checkpoints/nonexistent_test.pth"

from api import app


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


class TestHealthEndpoint:
    def test_health_returns_200(self, client):
        resp = client.get("/health")
        assert resp.status_code == 200

    def test_health_schema(self, client):
        data = client.get("/health").json()
        assert "status" in data
        assert "model_loaded" in data
        assert "device" in data
        assert "checkpoint" in data
        assert "checkpoint_exists" in data

    def test_health_status_ok(self, client):
        data = client.get("/health").json()
        assert data["status"] == "ok"

    def test_health_model_not_loaded(self, client):
        """When no checkpoint exists, model_loaded must be False."""
        data = client.get("/health").json()
        assert data["model_loaded"] is False


class TestPredictEndpoint:
    def test_predict_no_model_returns_503(self, client):
        """Without a checkpoint, /predict should return 503 Service Unavailable."""
        import io
        fake_file = io.BytesIO(b"not-a-real-nifti")
        resp = client.post(
            "/predict",
            files={"file": ("test.nii.gz", fake_file, "application/gzip")},
        )
        assert resp.status_code == 503

    def test_predict_wrong_file_type_returns_400(self, client):
        """Non-NIfTI file should be rejected with 400."""
        import io
        fake_file = io.BytesIO(b"not-a-nifti")
        resp = client.post(
            "/predict",
            files={"file": ("image.jpg", fake_file, "image/jpeg")},
        )
        assert resp.status_code == 400
        assert "nii" in resp.json()["detail"].lower()


class TestMaskDownloadEndpoint:
    def test_mask_not_found_returns_404(self, client):
        """Requesting a mask with unknown file_id should return 404."""
        resp = client.get("/mask/nonexistent-id-12345")
        assert resp.status_code == 404
