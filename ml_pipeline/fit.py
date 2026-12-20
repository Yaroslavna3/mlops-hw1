"""DVC training stage: read parameters and optionally log to MLflow."""

import json
import os
from pathlib import Path

import torch
import yaml
from torch.utils.data import DataLoader, random_split

from ml_pipeline.data import RegressionDataset
from ml_pipeline.evaluation import evaluate_model
from ml_pipeline.training import save_model, train_model


def load_params(path: Path = Path("params.yaml")) -> dict:
    with path.open(encoding="utf-8") as source:
        return yaml.safe_load(source)


def fit() -> None:
    settings = load_params()["train"]
    data_path = Path("data/raw.csv")
    model_path = Path("artifacts/model.pt")
    metrics_path = Path("reports/train.json")
    tracking_uri = os.environ.get("MLFLOW_TRACKING_URI")
    if tracking_uri:
        from ml_pipeline.tracking import run_experiment

        run_id = run_experiment(
            data_path,
            tracking_uri,
            experiment="dvc-regression",
            model_path=model_path,
            metrics_path=metrics_path,
            **settings,
        )
        print(f"MLflow run: {run_id}")
        return

    dataset = RegressionDataset(data_path)
    if len(dataset) < 2:
        raise ValueError("at least two samples are required for a holdout")
    validation_size = max(1, len(dataset) // 5)
    train_data, validation_data = random_split(
        dataset,
        [len(dataset) - validation_size, validation_size],
        generator=torch.Generator().manual_seed(settings["seed"]),
    )
    train_loader = DataLoader(
        train_data,
        batch_size=settings["batch_size"],
        shuffle=True,
        generator=torch.Generator().manual_seed(settings["seed"]),
    )
    validation_loader = DataLoader(validation_data, batch_size=settings["batch_size"])
    model, _ = train_model(
        train_loader,
        epochs=settings["epochs"],
        learning_rate=settings["learning_rate"],
        hidden_size=settings["hidden_size"],
        seed=settings["seed"],
    )
    mse = evaluate_model(model, validation_loader)
    save_model(model, model_path)
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.write_text(
        json.dumps({"validation_mse": mse}, indent=2) + "\n", encoding="utf-8"
    )
    print(f"Validation MSE: {mse:.6f}")


if __name__ == "__main__":
    fit()
