# ДЗ 15: ETL DAG

`etl.py` очищает CSV, удаляет невалидные и дублирующиеся строки, вычисляет
радиус и идемпотентно загружает результат в SQLite. `dags/blob_etl.py` содержит
минимальный Airflow DAG-обёртку; без Airflow чистые ETL-функции остаются
тестируемыми локально.

```powershell
uv run pytest hw15/tests/test_etl.py
```
