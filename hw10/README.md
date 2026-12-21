# ДЗ 10: Kubernetes Deployment и Service

Манифесты разворачивают три реплики ONNX-сервиса из HW8, с readiness/liveness
probe, rolling update без потери доступных реплик и постоянным Service-именем.

```powershell
kubectl apply -k hw10
kubectl rollout status deployment/serve
kubectl port-forward service/serve 8000:80
curl http://localhost:8000/health
```

Образы должны быть доступны нодам (`mlops-hw1-serve:test` для Docker Desktop).
