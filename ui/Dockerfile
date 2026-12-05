# Dockerfile для UI-сервиса (Streamlit), общается с ML API по HTTP
# Сборка:  docker build -t ml-ui -f ui/Dockerfile .
FROM python:3.12-slim

WORKDIR /srv/ui

RUN apt-get update \
    && apt-get install -y --no-install-recommends curl \
    && rm -rf /var/lib/apt/lists/*

COPY ui/requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

COPY ui/ ./

ENV PYTHONUNBUFFERED=1 \
    # Конфигурация через переменные окружения:
    API_URL=http://ml-api:8000 \
    PORT=8501

EXPOSE 8501

HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
    CMD curl -fsS http://localhost:${PORT}/_stcore/health || exit 1

CMD ["sh", "-c", "streamlit run app.py --server.port ${PORT} --server.address 0.0.0.0 --server.headless true"]
