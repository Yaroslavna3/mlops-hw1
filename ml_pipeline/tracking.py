"""Run and compare reproducible MLflow regression experiments."""

import argparse
import hashlib
import json
import os
import subprocess
import tempfile
from pathlib import Path

import mlflow
import torch
from torch.utils.data import DataLoader, random_split

from ml_pipeline.data import RegressionDataset
from ml_pipeline.evaluation import evaluate_model
from ml_pipeline.training import save_model, train_model


def run_experiment(
    data_path: Path,
    tracking_uri: str,
    experiment: str = "regression",
    epochs: int = 300,
    learning_rate: float = 0.01,
    hidden_size: int = 8,
    batch_size: int = 4,
    seed: int = 42,
    model_path: Path | None = None,
    metrics_path: Path | None = None,
) -> str:
    """Train with a deterministic holdout and record parameters and artifacts."""
    if epochs < 1 or learning_rate <= 0 or hidden_size < 1 or batch_size < 1:
        raise ValueError(
            "epochs, learning rate, hidden size and batch size must be positive"
        )
    dataset = RegressionDataset(data_path)
    if len(dataset) < 2:
        raise ValueError("at least two samples are required for a holdout")
    validation_size = max(1, len(dataset) // 5)
    train_data, validation_data = random_split(
        dataset,
        [len(dataset) - validation_size, validation_size],
        generator=torch.Generator().manual_seed(seed),
    )
    train_loader = DataLoader(
        train_data,
        batch_size=batch_size,
        shuffle=True,
        generator=torch.Generator().manual_seed(seed),
    )
    validation_loader = DataLoader(validation_data, batch_size=batch_size)
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(experiment)
    with mlflow.start_run() as run:
        mlflow.log_params(
            {
                "epochs": epochs,
                "learning_rate": learning_rate,
                "hidden_size": hidden_size,
                "batch_size": batch_size,
                "seed": seed,
                "train_samples": len(train_data),
                "validation_samples": len(validation_data),
            }
        )
        mlflow.set_tag(
            "data.sha256", hashlib.sha256(data_path.read_bytes()).hexdigest()
        )
        if os.environ.get("DVC_EXP_NAME"):
            mlflow.set_tag("dvc.experiment", os.environ["DVC_EXP_NAME"])
        git = subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=False
        )
        if git.returncode == 0:
            mlflow.set_tag("git.commit", git.stdout.strip())
            dirty = subprocess.run(
                ["git", "status", "--porcelain"],
                capture_output=True,
                text=True,
                check=False,
            )
            if dirty.returncode == 0:
                mlflow.set_tag("git.dirty", str(bool(dirty.stdout.strip())).lower())
        model, losses = train_model(
            train_loader,
            epochs=epochs,
            learning_rate=learning_rate,
            hidden_size=hidden_size,
            seed=seed,
        )
        for epoch, loss in enumerate(losses):
            mlflow.log_metric("train_loss", loss, step=epoch)
        mse = evaluate_model(model, validation_loader)
        mlflow.log_metric("validation_mse", mse)
        if model_path is not None:
            save_model(model, model_path)
        if metrics_path is not None:
            metrics_path.parent.mkdir(parents=True, exist_ok=True)
            metrics_path.write_text(
                json.dumps({"validation_mse": mse}, indent=2) + "\n", encoding="utf-8"
            )
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            save_model(model, path / "model.pt")
            (path / "metrics.json").write_text(
                json.dumps({"validation_mse": mse}, indent=2) + "\n", encoding="utf-8"
            )
            mlflow.log_artifact(str(path / "model.pt"))
            mlflow.log_artifact(str(path / "metrics.json"))
        return run.info.run_id


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/raw.csv"))
    parser.add_argument("--tracking-uri", default="sqlite:///mlflow.db")
    parser.add_argument("--experiment", default="regression")
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--learning-rate", type=float, default=0.01)
    parser.add_argument("--hidden-size", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    run_id = run_experiment(
        args.data,
        args.tracking_uri,
        args.experiment,
        args.epochs,
        args.learning_rate,
        args.hidden_size,
        args.batch_size,
        args.seed,
    )
    print(f"MLflow run: {run_id}")


if __name__ == "__main__":
    main()
