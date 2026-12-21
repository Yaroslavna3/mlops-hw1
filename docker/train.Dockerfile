FROM python:3.12-slim
WORKDIR /app
RUN pip install --no-cache-dir --extra-index-url https://download.pytorch.org/whl/cpu \
    torch==2.15.0+cpu numpy onnx onnxscript
COPY ml_pipeline ./ml_pipeline
COPY data ./data
RUN mkdir -p /model
ENV PATH="/app/.venv/bin:$PATH" PYTHONUNBUFFERED=1
CMD ["python", "-m", "ml_pipeline.container_train"]
