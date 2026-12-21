from pathlib import Path

from hw15.etl import run_etl

try:
    from airflow import DAG
    from airflow.operators.python import PythonOperator
    from pendulum import datetime

    with DAG(
        "blob_etl",
        start_date=datetime(2026, 1, 1),
        schedule="@daily",
        catchup=False,
        max_active_runs=1,
    ) as dag:
        PythonOperator(
            task_id="extract_transform_load",
            python_callable=lambda: run_etl(
                Path("hw15/data/raw/blobs.csv"), Path("hw15/data/warehouse.sqlite")
            ),
        )
except ImportError:
    dag = None
