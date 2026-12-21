# Статус домашних заданий MLOps

| ДЗ | Артефакты | Проверка | Статус |
|---|---|---|---|
| 5 | MLflow tracking, сравнение запусков | `pytest tests/test_tracking.py` | подтверждено |
| 6 | DVC pipeline, профилирование | `dvc repro`, `dvc status` | подтверждено локально |
| 7 | ONNX export, Registry, champion alias | интеграционный тест, 17+ тестов | подтверждено |
| 8 | train/serve Dockerfiles, FastAPI, Compose | train container, Compose chain, `/health`, `/predict` | подтверждено |
| 9 | Compose continuation | документация и root `compose.yaml` | отдельной папки в ориентирах нет |
| 10 | Kubernetes Deployment/Service | `kubectl kustomize hw10` | манифесты подтверждены, кластер не запущен |
| 11 | ConfigMap, Secret, PVC, quota | `kubectl kustomize hw11` | манифесты подтверждены, кластер не запущен |
| 12 | Kubernetes validation notes | render validation | cluster checks не запускались |
| 13 | GitHub Actions CI | workflow committed | GitHub runner зависит от push/PR |
| 14 | Helm chart | chart committed | Helm CLI не установлен |
| 15 | ETL functions and Airflow DAG | ETL unit test | Airflow runtime не запускался |

Итоговая локальная проверка Python: `19 passed`, Ruff и `ty` проходят. Внешние
ограничения не скрыты: Kubernetes, Helm и зависший Docker backend нельзя заменить
фиктивными результатами.
