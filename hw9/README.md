# ДЗ 9: Docker Compose workflow

В доступных ориентирах отдельного каталога HW9 нет: практическая часть
продолжает HW8. Поэтому цепочка `train -> named volume -> serve`, healthcheck,
порты и teardown реализованы в корневом [`compose.yaml`](../compose.yaml), а
инструкции находятся в [`hw8/README.md`](../hw8/README.md).

Проверенный smoke-test: Docker-образ сервиса собран, `/health` ответил 200, а
`/predict` обработал батч из двух строк. Полный Compose-запуск требует свежей
сборки большого train-образа и Docker Desktop с достаточным диском.
