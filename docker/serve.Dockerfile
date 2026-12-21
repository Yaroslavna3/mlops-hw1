FROM python:3.12-slim
WORKDIR /app
RUN pip install --no-cache-dir fastapi uvicorn onnxruntime numpy
COPY ml_pipeline ./ml_pipeline
ENV MODEL_PATH=/model/model.onnx PYTHONUNBUFFERED=1
EXPOSE 8000
CMD ["uvicorn", "ml_pipeline.serve:app", "--host", "0.0.0.0", "--port", "8000"]
