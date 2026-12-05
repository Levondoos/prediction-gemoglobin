Обучение грдиентного бустинга для предсказания гемоглобина в крови по показателям из мочи

Проект посвящён обучению и оценки градиентного бустинга (XGBoost) на табличных данных с воспроизводимыми запусками через Bash-скрипт. Управление зависимостями — через uv.

Проект включает себя следующие файлы:

    src/load_dataset.py - загрузка датасета из kaggle и сохранение его в data/raw.

    src/prepare.py - предобработка загруженного датасета и разделение его на тренировочную и тестовую выборку (data/processed/train.csv и data/processed/test.csv соответственно)

    src/train.py — обучение модели XGBoost на data/processed/train.csv и сохранение в формате .joblib.

    src/evaluate.py — оценка модели на data/processed/test.csv с сохранением метрик в JSON в директорию reports/.

    run_experiment.sh — Bash-обёртка, объединяющая обучение и оценку в один воспроизводимый запуск с логированием и замером времени.

    pyproject.toml / uv.lock — описание окружения и зафиксированные версии зависимостей (pandas, scikit-learn, xgboost, kagglehub и др.).

Требования к окружению

    Python: >= 3.14.4

    uv: актуальная версия (>= 0.12.23)

    ОС: Linux

    Bash: >= 4.x

Установка зависимостей

Все зависимости зафиксированы в uv.lock. Установка одной командой:

    uv sync

После синхронизации запускать скрипты можно через uv run, например:

    uv run python src/train.py

Запуск

Базовый запуск эксперимента с параметрами по умолчанию:

    chmod +x run_experiment.sh
    ./run_experiment.sh

Или через uv (чтобы гарантированно использовать окружение проекта):

    uv run bash run_experiment.sh

Пример запуска с гиперпараметрами:

    ./run_experiment.sh \
      --n-estimators 500 \
      --max-depth 7 \
      --learning-rate 0.05 \
      --seed 123 \
      --model-out models/xgb_v2.joblib \
      --tag "tuned-run"


Скрипт включает в себя следующие гиперпараметры:

    Флаг	Длинный флаг	Описание
    -n	--n-estimators	Число деревьев (по умолчанию 100)
    -o	--model-out	Путь сохранения модели (по умолчанию models/model.joblib)
    -m	--max-depth	Глубина дерева (по умолчанию 5)
    -s	--seed	Random seed (по умолчанию 42)
    -l	--learning-rate	Скорость обучения (по умолчанию 0.01)
    -t	--tag	Метка запуска
    -h	--help	Показать справку и выйти


Пример вывода

    [14:32:01] запуск эксперимента models/model.joblib
    [14:32:01] параметры: n_estimators=100 max_depth=5 learning_rate=0.01 seed=42
    [14:32:15] заняло 14 секунд

---

## Контейнеризация (Docker / Docker Compose)

Многокомпонентное приложение: **REST API** на FastAPI (сервис `ml-api`) +
**веб-интерфейс** на Streamlit (сервис `ui`, обновлённая версия `LgbmApp.py`).
UI больше не загружает модель локально — все предсказания выполняются через API.

### Структура

| Файл / каталог        | Назначение                                                        |
|-----------------------|-------------------------------------------------------------------|
| `app/main.py`         | FastAPI-сервис: `/health`, `/predict` (Swagger: `/docs`)          |
| `app/Dockerfile`      | Образ ML-API (python:3.12-slim, uvicorn)                          |
| `ui/app.py`           | Streamlit-интерфейс, общается с API по HTTP (`requests`)          |
| `ui/Dockerfile`       | Образ UI (python:3.12-slim, streamlit)                            |
| `docker-compose.yml`  | Оркестрация двух сервисов в общей сети `ml-net` (bridge)          |
| `requirements-docker.txt` | Зависимости API-сервиса                                       |
| `models/*.joblib`     | Обученная модель XGBoost и скейлер (кладутся в образ)             |

### Описание данных

Датасет — показатели мочи пациента (7 признаков): относительная плотность
(`specific_gravity`), уровень альбумина (`albumin`), гнойные скопления
(`pus_cell_clumps`), гипертония (`hypertension`), диабет (`diabetes_mellitus`),
аппетит (`appetite`), анемия (`aanemia`). Целевая переменная — уровень
гемоглобина в крови. Модель возвращает числовое предсказание (г/л).

### Сборка и запуск одной командой

    docker compose up --build -d

После запуска:

* API:        http://localhost:8000  (документация — http://localhost:8000/docs)
* Streamlit:  http://localhost:8501

Остановка и удаление контейнеров:

    docker compose down

### Одиночный контейнер с API (без Compose)

    docker build -t ml-hemo-api -f app/Dockerfile .
    # MODEL_PATH — конфигурация через переменную окружения; порт проброшен -p 8000:8000
    docker run -d --name ml-api -p 8000:8000 -e MODEL_PATH=models/model.joblib ml-hemo-api

### Конфигурация через переменные окружения

| Переменная   | Сервис | По умолчанию            | Описание                                   |
|--------------|--------|-------------------------|--------------------------------------------|
| `MODEL_PATH` | ml-api | `models/model.joblib`   | Путь к файлу модели внутри контейнера      |
| `SCALER_PATH`| ml-api | `models/scaler.joblib`  | Путь к скейлеру (опционально)              |
| `PORT`       | оба    | `8000` / `8501`         | Порт HTTP-сервиса внутри контейнера        |
| `API_URL`    | ui     | `http://ml-api:8000`    | Адрес API; внутри сети Compose — по имени сервиса |

Пример переопределения без правки файлов (`docker-compose.override.yml` или CLI):

    MODEL_PATH=models/model.joblib docker compose up --build

### Проверка доступа к API с хост-машины

    curl http://localhost:8000/health
    # {"status":"ok","model_loaded":true,"scaler_loaded":true,...}

    curl -X POST http://localhost:8000/predict \
         -H 'Content-Type: application/json' \
         -d '{"specific_gravity":1.015,"albumin":2,"pus_cell_clumps":1,
              "hypertension":1,"diabetes_mellitus":1,"appetite":1,"aanemia":1}'
    # {"prediction": <ожидаемый гемоглобин, г/л>}

### Взаимодействие контейнеров

Внутри сети `ml-net` сервис `ui` обращается к API по DNS-имени сервиса
(`http://ml-api:8000`) — проброс портов на хост для этого не требуется.
На хост проброшены только порты `8000` (API) и `8501` (UI). Оба сервиса имеют
`HEALTHCHECK`; `ui` стартует после `ml-api` (`depends_on`).

### Локальный запуск без Docker (для разработки)

    # API
    PYTHONPATH=src uvicorn app.main:app --port 8000
    # UI (в другом терминале)
    API_URL=http://localhost:8000 streamlit run ui/app.py
