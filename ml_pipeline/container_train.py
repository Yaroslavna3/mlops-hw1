"""Train and export a self-contained model for the Docker Compose demo."""

from pathlib import Path

import torch

from ml_pipeline.data import RegressionDataset
from ml_pipeline.model import create_model


def main() -> None:
    dataset = RegressionDataset(Path("data/raw.csv"))
    model = create_model(seed=42)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    loss_fn = torch.nn.MSELoss()
    for _ in range(150):
        optimizer.zero_grad()
        loss = loss_fn(model(dataset.features), dataset.targets)
        loss.backward()
        optimizer.step()
    model.eval()
    output = Path("/model/model.onnx")
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        model,
        (dataset.features[:2],),
        str(output),
        input_names=["features"],
        output_names=["prediction"],
        dynamic_shapes={"features": {0: torch.export.Dim("batch", min=1)}},
        opset_version=18,
        dynamo=True,
        external_data=False,
    )
    print(f"Model exported to {output}")


if __name__ == "__main__":
    main()
