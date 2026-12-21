"""Export the best comparable MLflow run as a validated ONNX model."""

import argparse
import hashlib
import math
from pathlib import Path

import mlflow
import mlflow.onnx
import numpy as np
import onnx
import onnxruntime as ort
import torch
from mlflow.tracking import MlflowClient
from torch.utils.data import random_split

from ml_pipeline.data import RegressionDataset
from ml_pipeline.model import create_model


def best_run(
    client: MlflowClient,
    experiment_name: str,
    data_path: Path,
    seed: int = 42,
    run_id: str | None = None,
):
    """Select the best finished run with the same data and holdout seed."""
    experiment = client.get_experiment_by_name(experiment_name)
    if experiment is None:
        raise ValueError(f"experiment not found: {experiment_name}")
    digest = hashlib.sha256(data_path.read_bytes()).hexdigest()
    runs = client.search_runs(
        [experiment.experiment_id], filter_string="attributes.status = 'FINISHED'"
    )
    candidates = [
        run
        for run in runs
        if run.data.tags.get("data.sha256") == digest
        and (run_id is None or run.info.run_id == run_id)
        and run.data.params.get("seed") == str(seed)
        and "hidden_size" in run.data.params
        and math.isfinite(run.data.metrics.get("validation_mse", float("nan")))
    ]
    if not candidates:
        raise ValueError(
            "no finished runs with matching data, seed and validation metric"
        )
    return min(candidates, key=lambda run: run.data.metrics["validation_mse"])


def export_run(
    tracking_uri: str,
    experiment_name: str,
    data_path: Path,
    output_path: Path,
    seed: int = 42,
    run_id: str | None = None,
) -> tuple[str, str, float]:
    """Validate predictions and save the ONNX graph as an MLflow model."""
    mlflow.set_tracking_uri(tracking_uri)
    client = MlflowClient(tracking_uri=tracking_uri)
    run = best_run(client, experiment_name, data_path, seed, run_id)
    hidden_size = int(run.data.params["hidden_size"])
    dataset = RegressionDataset(data_path)
    validation_size = max(1, len(dataset) // 5)
    _, validation = random_split(
        dataset,
        [len(dataset) - validation_size, validation_size],
        generator=torch.Generator().manual_seed(seed),
    )
    if str(validation_size) != run.data.params.get("validation_samples"):
        raise ValueError("validation split does not match the recorded run")
    features = dataset.features[validation.indices]
    targets = dataset.targets[validation.indices]
    model = create_model(seed=seed, hidden_size=hidden_size)
    weights = client.download_artifacts(run.info.run_id, "model.pt")
    model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
    model.eval()
    with torch.no_grad():
        expected = model(features).numpy()
        actual_mse = float(torch.mean((model(features) - targets) ** 2).item())
    recorded_mse = run.data.metrics["validation_mse"]
    if not math.isclose(actual_mse, recorded_mse, rel_tol=1e-4, abs_tol=1e-6):
        raise ValueError("the model no longer reproduces the recorded validation MSE")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        model,
        (torch.zeros(2, 1, dtype=torch.float32),),
        str(output_path),
        input_names=["features"],
        output_names=["prediction"],
        dynamic_shapes={"features": {0: torch.export.Dim("batch", min=1)}},
        opset_version=18,
        dynamo=True,
        external_data=False,
    )
    graph = onnx.load(str(output_path))
    onnx.helper.set_model_props(
        graph,
        {
            "run_id": run.info.run_id,
            "validation_mse": str(recorded_mse),
            "data_sha256": run.data.tags["data.sha256"],
            "seed": str(seed),
        },
    )
    onnx.checker.check_model(graph)
    onnx.save(graph, str(output_path))
    session = ort.InferenceSession(str(output_path), providers=["CPUExecutionProvider"])
    output = session.run(["prediction"], {"features": features.numpy()})[0]
    if not isinstance(output, np.ndarray):
        raise TypeError("ONNX prediction is not a NumPy array")
    np.testing.assert_allclose(output, expected, rtol=1e-4, atol=1e-4)
    one = session.run(["prediction"], {"features": features[:1].numpy()})[0]
    if not isinstance(one, np.ndarray):
        raise TypeError("ONNX prediction is not a NumPy array")
    np.testing.assert_allclose(one, expected[:1], rtol=1e-4, atol=1e-4)
    max_difference = float(np.max(np.abs(output - expected)))
    existing_uri = run.data.tags.get("onnx.model_uri")
    if existing_uri:
        existing_graph = mlflow.onnx.load_model(existing_uri)
        if existing_graph.SerializeToString() == graph.SerializeToString():
            return run.info.run_id, existing_uri, max_difference
    with mlflow.start_run(run_id=run.info.run_id):
        info = mlflow.onnx.log_model(
            graph,
            name="onnx_regression",
            save_as_external_data=False,
            pip_requirements=["mlflow", "onnx", "onnxruntime", "numpy>=2"],
        )
        mlflow.set_tag("onnx.model_uri", info.model_uri)
        mlflow.log_metric("onnx.max_abs_difference", max_difference)
    return run.info.run_id, info.model_uri, max_difference


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tracking-uri", default="sqlite:///mlflow.db")
    parser.add_argument("--experiment", default="regression")
    parser.add_argument("--data", type=Path, default=Path("data/raw.csv"))
    parser.add_argument("--output", type=Path, default=Path("model/model.onnx"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--run-id", help="export a specific matching run")
    args = parser.parse_args()
    run_id, uri, difference = export_run(
        args.tracking_uri,
        args.experiment,
        args.data,
        args.output,
        args.seed,
        args.run_id,
    )
    print(f"run: {run_id}\nmodel: {uri}\nmax difference: {difference:.8g}")


if __name__ == "__main__":
    main()
