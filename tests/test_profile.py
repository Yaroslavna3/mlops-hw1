from pathlib import Path

import pytest
import yaml

from ml_pipeline.fit import fit
from ml_pipeline.profile import profile_training


def prepare_workspace(path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(path)
    monkeypatch.delenv("MLFLOW_TRACKING_URI", raising=False)
    (path / "data").mkdir()
    (path / "data/raw.csv").write_text(
        "x,y\n0,1\n1,3\n2,5\n3,7\n4,9\n", encoding="utf-8"
    )
    (path / "params.yaml").write_text(
        yaml.safe_dump(
            {
                "train": {
                    "epochs": 3,
                    "learning_rate": 0.01,
                    "hidden_size": 4,
                    "batch_size": 2,
                    "seed": 42,
                },
                "profile": {"epochs": 2},
            }
        ),
        encoding="utf-8",
    )


@pytest.mark.integration
def test_fit_produces_model_and_holdout_metric(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    prepare_workspace(tmp_path, monkeypatch)
    fit()
    assert (tmp_path / "artifacts/model.pt").is_file()
    assert '"validation_mse"' in (tmp_path / "reports/train.json").read_text()


@pytest.mark.integration
def test_profile_measures_time_and_memory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    prepare_workspace(tmp_path, monkeypatch)
    metrics, report = profile_training()
    assert metrics["train_time_s"] > 0
    assert metrics["sampled_peak_rss_mb"] > 0
    assert "function calls" in report
