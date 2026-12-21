"""Run inference with an MLflow-registered ONNX model, without PyTorch."""

import argparse

import mlflow
import mlflow.onnx
import numpy as np
import onnxruntime as ort


def predict(tracking_uri: str, model_uri: str, features: list[float]) -> np.ndarray:
    if not features:
        raise ValueError("at least one input value is required")
    mlflow.set_tracking_uri(tracking_uri)
    graph = mlflow.onnx.load_model(model_uri)
    session = ort.InferenceSession(
        graph.SerializeToString(), providers=["CPUExecutionProvider"]
    )
    data = np.asarray(features, dtype=np.float32).reshape(-1, 1)
    output = session.run(["prediction"], {"features": data})[0]
    if not isinstance(output, np.ndarray):
        raise TypeError("ONNX prediction is not a NumPy array")
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("values", nargs="+", type=float)
    parser.add_argument("--tracking-uri", default="sqlite:///mlflow.db")
    parser.add_argument("--model-uri", default="models:/mlops-regression@champion")
    args = parser.parse_args()
    predictions = predict(args.tracking_uri, args.model_uri, args.values)
    for value, prediction in zip(args.values, predictions, strict=True):
        print(f"{value:g} -> {float(prediction[0]):.6f}")


if __name__ == "__main__":
    main()
