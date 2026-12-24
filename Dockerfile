
FROM python:3.14-slim

# Prevent Python from generating bytecode and buffer output.
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    ML_MODEL_PATH=/app/models/production_model.joblib

WORKDIR /app

# Install production dependencies.
COPY requirements-api.txt .
RUN pip install --no-cache-dir -r requirements-api.txt

# Copy application source.
COPY src/ ./src/

# Create a non-root application user.
RUN useradd --create-home appuser \
    && mkdir -p /app/models \
    && chown -R appuser:appuser /app

USER appuser

EXPOSE 8000

CMD ["uvicorn", "src.ml_pipeline.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
