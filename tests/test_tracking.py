from pathlib import Path

import pytest
from mlflow.tracking import MlflowClient

from ml_pipeline.tracking import run_experiment


@pytest.mark.integration
def test_tracking_records_parameters_metrics_and_artifacts(tmp_path: Path) -> None:
    data = tmp_path / "data.csv"
    data.write_text("x,y\n0,1\n1,3\n2,5\n3,7\n4,9\n", encoding="utf-8")
    uri = f"sqlite:///{(tmp_path / 'tracking.db').as_posix()}"

    run_id = run_experiment(data, uri, experiment="test-tracking", epochs=3)

    client = MlflowClient(tracking_uri=uri)
    run = client.get_run(run_id)
    assert run.info.status == "FINISHED"
    assert run.data.params["epochs"] == "3"
    assert run.data.params["validation_samples"] == "1"
    assert run.data.metrics["validation_mse"] >= 0
    assert len(client.get_metric_history(run_id, "train_loss")) == 3
    assert {item.path for item in client.list_artifacts(run_id)} == {
        "model.pt",
        "metrics.json",
    }
    assert len(run.data.tags["data.sha256"]) == 64


@pytest.mark.unit
def test_tracking_rejects_invalid_hyperparameters(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="positive"):
        run_experiment(tmp_path / "unused.csv", "sqlite:///unused.db", epochs=0)
