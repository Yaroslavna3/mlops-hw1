"""Small FastAPI service for the exported ONNX regression model."""

import os
from pathlib import Path
from typing import cast

import numpy as np
import onnxruntime as ort
from fastapi import FastAPI, Header, HTTPException
from pydantic import BaseModel

MODEL_PATH = Path(os.getenv("MODEL_PATH", "/model/model.onnx"))
MAX_BATCH = int(os.getenv("MAX_BATCH", "1000"))
API_KEY = os.getenv("API_KEY", "")
API_KEY_FILE = os.getenv("API_KEY_FILE")
app = FastAPI(title="MLOps regression inference")


class PredictionRequest(BaseModel):
    features: list[list[float]]


def _configured_key() -> str:
    if API_KEY_FILE:
        return Path(API_KEY_FILE).read_text(encoding="utf-8").strip()
    return API_KEY


def _session() -> ort.InferenceSession:
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(f"ONNX model not found: {MODEL_PATH}")
    return ort.InferenceSession(str(MODEL_PATH), providers=["CPUExecutionProvider"])


@app.get("/health")
def health() -> dict[str, object]:
    try:
        session = _session()
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    return {
        "status": "ok",
        "model": str(MODEL_PATH),
        "features": session.get_inputs()[0].shape[-1],
    }


@app.post("/predict")
def predict(
    request: PredictionRequest, x_api_key: str | None = Header(default=None)
) -> dict[str, object]:
    expected_key = _configured_key()
    if expected_key and x_api_key != expected_key:
        raise HTTPException(status_code=401, detail="invalid API key")
    if not request.features:
        raise HTTPException(status_code=422, detail="features must not be empty")
    if len(request.features) > MAX_BATCH:
        raise HTTPException(
            status_code=422, detail=f"batch exceeds MAX_BATCH={MAX_BATCH}"
        )
    try:
        session = _session()
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    expected_features = session.get_inputs()[0].shape[-1]
    if any(len(row) != expected_features for row in request.features):
        raise HTTPException(
            status_code=422, detail=f"expected {expected_features} features per row"
        )
    values = np.asarray(request.features, dtype=np.float32)
    raw_output = session.run(None, {session.get_inputs()[0].name: values})[0]
    predictions = cast(np.ndarray, raw_output).reshape(-1)
    return {"predictions": predictions.tolist(), "n_rows": len(request.features)}
