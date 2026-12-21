"""Register a validated ONNX model and maintain a champion alias."""

import argparse
import math
import re

import mlflow
from mlflow.exceptions import MlflowException
from mlflow.tracking import MlflowClient


def register_run(tracking_uri: str, run_id: str, name: str = "mlops-regression"):
    """Register once per run; promote only comparable non-worse candidates."""
    if not re.fullmatch(r"[A-Za-z0-9_.-]+", name):
        raise ValueError("model name contains unsupported characters")
    mlflow.set_tracking_uri(tracking_uri)
    client = MlflowClient(tracking_uri=tracking_uri)
    run = client.get_run(run_id)
    uri = run.data.tags.get("onnx.model_uri")
    mse = run.data.metrics.get("validation_mse", float("nan"))
    if run.info.status != "FINISHED" or not uri or not math.isfinite(mse):
        raise ValueError(
            "run must be finished and contain a validated ONNX model and MSE"
        )
    data_hash = run.data.tags.get("data.sha256")
    seed = run.data.params.get("seed")
    if not data_hash or seed is None:
        raise ValueError("run must identify its dataset and validation seed")
    try:
        client.get_registered_model(name)
    except MlflowException as error:
        if error.error_code != "RESOURCE_DOES_NOT_EXIST":
            raise
        client.create_registered_model(name)

    versions = client.search_model_versions(f"name = '{name}'")
    version = next(
        (item for item in versions if item.run_id == run_id and item.source == uri),
        None,
    )
    if version is None:
        version = client.create_model_version(
            name,
            source=uri,
            run_id=run_id,
            description=f"ONNX regression model. Validation MSE: {mse:.8g}. Data SHA-256: {data_hash}. Seed: {seed}.",
        )
    aliases = client.get_registered_model(name).aliases
    champion_number = aliases.get("champion")
    champion = (
        client.get_model_version(name, champion_number)
        if champion_number is not None
        else None
    )
    promote = champion is None
    if champion is not None and champion.run_id:
        champion_run = client.get_run(champion.run_id)
        champion_mse = champion_run.data.metrics.get("validation_mse", float("nan"))
        comparable = (
            champion_run.data.tags.get("data.sha256") == data_hash
            and champion_run.data.params.get("seed") == seed
            and math.isfinite(champion_mse)
        )
        promote = (
            comparable and mse <= champion_mse and champion.version != version.version
        )
    if promote:
        client.set_registered_model_alias(name, "champion", version.version)
    return version.version, promote


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_id")
    parser.add_argument("--tracking-uri", default="sqlite:///mlflow.db")
    parser.add_argument("--name", default="mlops-regression")
    args = parser.parse_args()
    version, promoted = register_run(args.tracking_uri, args.run_id, args.name)
    print(f"{args.name} version {version}; champion updated: {promoted}")


if __name__ == "__main__":
    main()
