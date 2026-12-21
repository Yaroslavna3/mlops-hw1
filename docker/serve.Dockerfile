FROM python:3.12-slim
WORKDIR /app
COPY pyproject.toml uv.lock ./
RUN pip install --no-cache-dir uv && uv sync --frozen --group serve --no-dev --no-install-project
COPY ml_pipeline ./ml_pipeline
ENV PATH="/app/.venv/bin:$PATH" MODEL_PATH=/model/model.onnx PYTHONUNBUFFERED=1
EXPOSE 8000
CMD ["uvicorn", "ml_pipeline.serve:app", "--host", "0.0.0.0", "--port", "8000"]
