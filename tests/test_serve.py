from fastapi.testclient import TestClient

from ml_pipeline import serve


def test_missing_model_returns_service_unavailable(monkeypatch, tmp_path):
    monkeypatch.setattr(serve, "MODEL_PATH", tmp_path / "missing.onnx")
    assert TestClient(serve.app).get("/health").status_code == 503


def test_predict_validates_empty_batch(monkeypatch, tmp_path):
    monkeypatch.setattr(serve, "MODEL_PATH", tmp_path / "missing.onnx")
    assert (
        TestClient(serve.app).post("/predict", json={"features": []}).status_code == 422
    )
