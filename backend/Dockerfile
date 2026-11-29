# CardioLens AI FastAPI Inference & Research Backend
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    CARDIOLENS_ARTIFACTS_DIR=/app/artifacts/api_v1 \
    CARDIOLENS_RESULTS_DIR=/app/results

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*

COPY backend/requirements-api.txt /app/backend/requirements-api.txt
RUN pip install --no-cache-dir \
    numpy==2.3.3 pandas==2.3.3 scipy==1.17.1 scikit-learn==1.7.2 \
    joblib==1.6.0 matplotlib==3.10.6 shap==0.51.0 \
    -r /app/backend/requirements-api.txt \
    && (pip install --no-cache-dir xgboost-cpu==3.2.0 || pip install --no-cache-dir --no-deps xgboost==3.2.0)

COPY backend /app/backend
COPY src /app/src
COPY artifacts/api_v1 /app/artifacts/api_v1
COPY results /app/results
COPY paper /app/paper

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/api/health').read()"

CMD ["uvicorn", "backend.app.main:app", "--host", "0.0.0.0", "--port", "8000"]
