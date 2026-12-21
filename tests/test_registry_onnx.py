from pathlib import Path

import mlflow
import numpy as np
import onnx
import pytest
import torch
from mlflow.tracking import MlflowClient

from ml_pipeline.export import best_run, export_run
from ml_pipeline.model import create_model
from ml_pipeline.predict import predict
from ml_pipeline.registry import register_run
from ml_pipeline.tracking import run_experiment


@pytest.mark.integration
def test_onnx_export_registry_and_champion(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("MLFLOW_DISABLE_AGENT_HINT", "1")
    data = tmp_path / "data.csv"
    data.write_text("x,y\n0,1\n1,3\n2,5\n3,7\n4,9\n5,11\n", encoding="utf-8")
    uri = f"sqlite:///{(tmp_path / 'tracking.db').as_posix()}"
    mlflow.set_tracking_uri(uri)
    mlflow.create_experiment(
        "test-onnx", artifact_location=(tmp_path / "artifacts").as_uri()
    )
    first = run_experiment(
        data, uri, experiment="test-onnx", epochs=5, learning_rate=0.001
    )
    second = run_experiment(
        data, uri, experiment="test-onnx", epochs=30, learning_rate=0.05
    )
    client = MlflowClient(tracking_uri=uri)
    ordered = sorted(
        [first, second],
        key=lambda run_id: client.get_run(run_id).data.metrics["validation_mse"],
    )
    better, worse = ordered

    wrong_data = tmp_path / "wrong.csv"
    wrong_data.write_text("x,y\n0,1\n1,4\n", encoding="utf-8")
    with pytest.raises(ValueError, match="matching data"):
        best_run(client, "test-onnx", wrong_data)

    _, _, poor_diff = export_run(
        uri, "test-onnx", data, tmp_path / "poor.onnx", run_id=worse
    )
    first_version, promoted = register_run(uri, worse, "test-regression")
    assert promoted and poor_diff < 1e-4
    best_id, _, best_diff = export_run(uri, "test-onnx", data, tmp_path / "best.onnx")
    second_version, promoted = register_run(uri, best_id, "test-regression")
    assert best_id == better
    assert promoted and best_diff < 1e-4
    assert first_version != second_version
    assert onnx.load(str(tmp_path / "best.onnx")).metadata_props
    assert (
        client.get_model_version_by_alias("test-regression", "champion").version
        == second_version
    )
    assert register_run(uri, worse, "test-regression") == (first_version, False)
    _, same_uri, _ = export_run(uri, "test-onnx", data, tmp_path / "again.onnx")
    assert same_uri == client.get_run(best_id).data.tags["onnx.model_uri"]
    assert register_run(uri, better, "test-regression") == (second_version, False)
    assert len(client.search_model_versions("name = 'test-regression'")) == 2

    weights = client.download_artifacts(best_id, "model.pt")
    model = create_model(
        hidden_size=int(client.get_run(best_id).data.params["hidden_size"])
    )
    model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
    model.eval()
    inputs = [0.0, 2.0, 5.0]
    with torch.no_grad():
        expected = model(
            torch.tensor(inputs, dtype=torch.float32).reshape(-1, 1)
        ).numpy()
    actual = predict(uri, "models:/test-regression@champion", inputs)
    assert actual.shape == (3, 1)
    np.testing.assert_allclose(actual, expected, rtol=1e-4, atol=1e-4)
    assert predict(uri, "models:/test-regression@champion", [1.0]).shape == (1, 1)
