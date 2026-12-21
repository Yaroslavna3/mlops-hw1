# ДЗ 8: Docker и Compose

Проект разделён на два образа: `train` содержит PyTorch и экспортирует модель
в ONNX, а `serve` содержит FastAPI, NumPy и ONNX Runtime. Модель передаётся
между контейнерами через именованный volume.

```powershell
docker compose build
docker compose up --abort-on-container-exit train
docker compose up -d serve
curl http://localhost:8000/health
docker compose down -v
```

Поддерживаются `MODEL_PATH`, `MAX_BATCH`, `API_KEY` и `API_KEY_FILE`. API-
валидации проверены локальными тестами; фактическая сборка зависит от Docker
Engine.
