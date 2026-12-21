"""Pure-Python ETL helpers used by the Airflow DAG."""

import csv
import math
import sqlite3
from pathlib import Path


def transform(rows: list[dict[str, str]]) -> list[dict[str, object]]:
    result = []
    seen = set()
    for row in rows:
        try:
            values = [float(row[f"x{i}"]) for i in range(1, 4)]
            label = int(row["label"])
        except (KeyError, ValueError):
            continue
        key = (*values, label)
        if label not in {0, 1} or key in seen:
            continue
        seen.add(key)
        result.append(  # type: ignore[invalid-assignment]
            {
                "x1": values[0],
                "x2": values[1],
                "x3": values[2],
                "label": label,
                "radius": math.sqrt(sum(x * x for x in values)),
            }
        )
    if not result:
        raise ValueError("no usable rows")
    return result  # ty: ignore[invalid-return-type]


def run_etl(raw: Path, warehouse: Path) -> int:
    with raw.open(newline="", encoding="utf-8") as handle:
        rows = transform(list(csv.DictReader(handle)))
    warehouse.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(warehouse) as db:
        db.execute(
            "CREATE TABLE IF NOT EXISTS blobs (x1 REAL,x2 REAL,x3 REAL,label INTEGER,radius REAL)"
        )
        db.execute("DELETE FROM blobs")
        db.executemany("INSERT INTO blobs VALUES (:x1,:x2,:x3,:label,:radius)", rows)
    return len(rows)
