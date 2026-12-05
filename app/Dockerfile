# Dockerfile для ML-сервиса (FastAPI + XGBoost)
# Сборка:  docker build -t ml-api -f app/Dockerfile .
# Запуск:   docker run -d -p 8000:8000 -e MODEL_PATH=models/model.joblib ml-api
FROM python:3.12-slim

WORKDIR /srv/app

# Системные зависимости (libgomp нужен для xgboost)
RUN apt-get update \
    && apt-get install -y --no-install-recommends curl libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Сначала только зависимости — для кэширования слоёв
COPY requirements-docker.txt ./
RUN pip install --no-cache-dir -r requirements-docker.txt

# Код приложения и артефакты модели
COPY app/ ./app/
COPY src/log_config.py ./src/log_config.py
COPY models/ ./models/
COPY params.yaml ./

ENV PYTHONPATH=/srv/app/src \
    PYTHONUNBUFFERED=1 \
    # Конфигурация через переменные окружения (можно переопределить при запуске):
    MODEL_PATH=models/model.joblib \
    SCALER_PATH=models/scaler.joblib \
    PORT=8000

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD curl -fsS http://localhost:${PORT}/health || exit 1

CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port ${PORT}"]
