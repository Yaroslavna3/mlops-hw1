# ДЗ 11: ConfigMap, Secret, PVC и ResourceQuota

Конфигурация сервиса вынесена из образа: настройки идут через ConfigMap, ключ
создаётся отдельно из `secret.example.yaml`, а модель монтируется из PVC.

```powershell
kubectl apply -f hw11/namespace.yaml
kubectl create secret generic serve-secret -n mlops --from-literal=api-key=s3cr3t
kubectl apply -k hw11
kubectl rollout status deployment/serve -n mlops
```

В репозитории нет рабочего секрета; пример содержит только заменяемое значение.
