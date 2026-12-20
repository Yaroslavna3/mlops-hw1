"""Profile a CPU training run with cProfile and process-memory sampling."""

import cProfile
import io
import json
import pstats
import threading
import time
from pathlib import Path

import psutil

from ml_pipeline.data import create_dataloader
from ml_pipeline.fit import load_params
from ml_pipeline.training import train_model


def profile_training() -> tuple[dict[str, float], str]:
    params = load_params()
    settings = params["train"]
    dataloader = create_dataloader("data/raw.csv", batch_size=settings["batch_size"])
    process = psutil.Process()
    samples = [process.memory_info().rss]
    stop = threading.Event()

    def sample_memory() -> None:
        while not stop.wait(0.01):
            samples.append(process.memory_info().rss)

    thread = threading.Thread(target=sample_memory, daemon=True)
    profiler = cProfile.Profile()
    thread.start()
    started = time.perf_counter()
    try:
        profiler.enable()
        train_model(
            dataloader,
            epochs=params["profile"]["epochs"],
            learning_rate=settings["learning_rate"],
            hidden_size=settings["hidden_size"],
            seed=settings["seed"],
        )
        profiler.disable()
    finally:
        elapsed = time.perf_counter() - started
        samples.append(process.memory_info().rss)
        stop.set()
        thread.join()
    output = io.StringIO()
    pstats.Stats(profiler, stream=output).strip_dirs().sort_stats(
        "tottime"
    ).print_stats(20)
    return {
        "train_time_s": elapsed,
        "sampled_peak_rss_mb": max(samples) / 1024**2,
    }, output.getvalue()


def main() -> None:
    metrics, report = profile_training()
    metrics_path = Path("reports/profile.json")
    report_path = Path("profile/report.txt")
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    report_path.write_text(report, encoding="utf-8")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
