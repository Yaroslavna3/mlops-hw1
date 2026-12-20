# ДЗ 5: учёт экспериментов с MLflow

Поверх модели регрессии из предыдущих заданий добавлен учёт экспериментов.
MLflow записывает параметры запуска, loss на каждой эпохе, MSE на отложенной
части данных и артефакты `model.pt` и `metrics.json`. Датасет делится в
соотношении 80/20 с фиксированным seed, чтобы сравнения были сопоставимы.

Также записываются SHA-256 исходного CSV, Git-коммит и признак незакоммиченных
изменений. `model.pt` содержит PyTorch `state_dict`: для его загрузки нужно
создать `RegressionModel` с сохранённым параметром `hidden_size`.

## Запуск

Из корня репозитория:

```powershell
uv sync
uv run dvc pull
uv run python -m ml_pipeline.tracking --learning-rate 0.001 --epochs 150
uv run python -m ml_pipeline.tracking --learning-rate 0.01 --epochs 150
uv run python -m ml_pipeline.tracking --learning-rate 0.05 --hidden-size 16 --epochs 150
uv run python -m ml_pipeline.compare
uv run mlflow ui --backend-store-uri sqlite:///mlflow.db
```

Интерфейс по умолчанию доступен по адресу `http://127.0.0.1:5000`.
При необходимости путь к базе можно задать параметром `--tracking-uri`.
Локальные `mlflow.db` и `mlruns/` исключены из Git; они не появятся при
клонировании. DVC remote тоже локальный и на другом компьютере требует
доступной копии и настройки пути.

## Пример выполненных запусков

При `seed=42`, 150 эпохах и размере батча 4 получены:

| Learning rate | Hidden size | Validation MSE |
| --- | --- | --- |
| 0.01 | 8 | 0.000325 |
| 0.05 | 16 | 0.000767 |
| 0.001 | 8 | 3.879808 |

Датасет учебный и очень мал: отложенная часть содержит всего две точки.
Результат показывает работу учёта запусков, а не качество реальной модели.

## Проверки

```powershell
uv run pytest
uv run ruff check .
uv run ruff format --check .
uv run ty check
uv run dvc status
```
