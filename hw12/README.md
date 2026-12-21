# ДЗ 12: проверка Kubernetes-конфигурации

Проверка HW11 выполняется через `kubectl kustomize hw11`; это гарантирует, что
Kustomize собирает namespace, ConfigMap, PVC, quota, Deployment и Service в
единый манифест. В текущем компьютере Kubernetes API не запущен, поэтому
кластерные проверки (pods, Secret, PVC и quota) оставлены как команды из HW11,
а не заявлены выполненными.

```powershell
kubectl kustomize hw11 | Out-File .pytest_tmp\hw11-rendered.yaml
```
