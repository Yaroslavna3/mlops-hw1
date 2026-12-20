"""Print MLflow runs sorted by validation MSE."""

import argparse

import mlflow


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tracking-uri", default="sqlite:///mlflow.db")
    parser.add_argument("--experiment", default="regression")
    args = parser.parse_args()
    mlflow.set_tracking_uri(args.tracking_uri)
    experiment = mlflow.get_experiment_by_name(args.experiment)
    if experiment is None:
        raise SystemExit(f"Experiment not found: {args.experiment}")
    runs = mlflow.search_runs(
        experiment_ids=[experiment.experiment_id],
        filter_string="attributes.status = 'FINISHED'",
        order_by=["metrics.validation_mse ASC"],
        output_format="list",
    )
    print("run_id                           learning_rate hidden_size validation_mse")
    for run in runs:
        print(
            f"{run.info.run_id} {run.data.params['learning_rate']:>13} "
            f"{run.data.params['hidden_size']:>11} "
            f"{run.data.metrics['validation_mse']:>14.6f}"
        )


if __name__ == "__main__":
    main()
