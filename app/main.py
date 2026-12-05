import logging
import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, Field

import log_config  # noqa: F401

# --- Конфигурация через переменные окружения ---
# MODEL_PATH  — путь к файлу модели (по умолчанию models/model.joblib)
# PORT        — порт HTTP-сервиса (используется в ENTRYPOINT/docker-compose)
MODEL_PATH = Path(os.getenv("MODEL_PATH", "models/model.joblib"))
SCALER_PATH = Path(os.getenv("SCALER_PATH", "models/scaler.joblib"))
SERVICE_PORT = int(os.getenv("PORT", "8000"))
logger = logging.getLogger("[ml-api]")

state: dict = {
    "model": None,
    "feature_names": None,
    "target_names": None,
    "scaler": None,
}


def load_model() -> None:
    """Загружает модель с диска ОДИН раз при старте приложения."""
    if not MODEL_PATH.exists():
        raise RuntimeError(
            f"Файл модели не найдеЫн: {MODEL_PATH}. Сначала выполните: python train_model.py"
        )
    payload = joblib.load(MODEL_PATH)
    state["model"] = payload["model"]
    state["feature_names"] = list(payload["feature_names"])
    if SCALER_PATH.exists():
        state["scaler"] = joblib.load(SCALER_PATH)
    else:
        # Скейлер не найден — используем identity-преобразование,
        # чтобы API оставался работоспособным.
        state["scaler"] = None
        logger.warning("Скейлер не найден: %s, используется identity", SCALER_PATH)
    logger.info("Модель загружена из %s (порт сервиса: %s)", MODEL_PATH, SERVICE_PORT)


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("Запуск приложения: загрузка ML-модели...")
    load_model()
    logger.info("Приложение готово к обработке запросов")
    yield
    logger.info("Остановка приложения")


app = FastAPI(
    title="ML Prediction API",
    description="REST API для классификации цветков ириса (RandomForest, sklearn)",
    version="1.0.0",
    lifespan=lifespan,
)


FEATURE_CONSTRAINTS = {
    "ge": 0.0,
    "le": 10.0,
}  # разумные границы в см для морфометрии ириса


class Features(BaseModel):
    """Входные данные"""

    specific_gravity: float = Field(
        1.015,
        description="Относителтная плотность мочи",
        gt=1,
        le=1.025,
        multiple_of=0.005,
    )
    albumin: int = Field(2, description="Уровень альбумина в моче", gt=-1, le=6)
    pus_cell_clumps: Literal[0, 1] = Field(
        1, description="Присутствую ли гнойные скопления в моче?", **FEATURE_CONSTRAINTS
    )
    hypertension: Literal[0, 1] = Field(
        1, description="Более ли вы гепортонией?", **FEATURE_CONSTRAINTS
    )
    diabetes_mellitus: Literal[0, 1] = Field(
        1, description="Более ли вы диабетом?", **FEATURE_CONSTRAINTS
    )
    appetite: Literal[0, 1] = Field(
        1, description="Как вы оцениваете свой аппетит?", **FEATURE_CONSTRAINTS
    )
    aanemia: Literal[0, 1] = Field(
        1, description="Более ли вы анемией?", **FEATURE_CONSTRAINTS
    )

    model_config = {
        "json_schema_extra": {
            "examples": [
                {
                    "specific_gravity": 1.015,
                    "albumin": 2,
                    "pus_cell_clumps": 1,
                    "hypertension": 1,
                    "diabetes_mellitus": 1,
                    "appetite": 1,
                    "aanemia": 1,
                }
            ]
        }
    }


class PredictionResponse(BaseModel):
    """Структура ответа /predict."""

    prediction: float = Field(..., description="Показатель гемоглобина")


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    scaler_loaded: bool
    model_path: str


@app.middleware("http")
async def log_requests(request: Request, call_next):
    """Логирование каждого входящего запроса."""
    logger.info("Получен запрос: %s %s", request.method, request.url.path)
    response = await call_next(request)
    logger.info(
        "Ответ: %s %s -> %s", request.method, request.url.path, response.status_code
    )
    return response


@app.get("/health", response_model=HealthResponse, tags=["service"])
def health() -> HealthResponse:
    """Информация о работоспособности сервиса."""
    ok = state["model"] is not None
    return HealthResponse(
        status="ok" if ok else "model_not_loaded",
        model_loaded=state["model"] is not None,
        scaler_loaded=state["scaler"] is not None,
        model_path=str(MODEL_PATH),
    )


@app.post("/predict", response_model=PredictionResponse, tags=["ml"])
def predict(features: Features) -> PredictionResponse:
    """Предсказание класса цветка по признакам."""
    if state["model"] is None:
        logger.error("Запрос /predict до загрузки модели")
        raise HTTPException(
            status_code=503,
            detail="Сервис ещё не готов (модель или скейлер не загружены)",
        )

    try:
        vector = np.array(
            [[getattr(features, name) for name in state["feature_names"]]], dtype=float
        )
        df_vector = pd.DataFrame(vector, columns=state["feature_names"])
        if state["scaler"] is not None:
            scaled = state["scaler"].transform(df_vector)
            # На вход модели подаём признаки с теми же именами, на которых она обучалась
            vector_scaled = pd.DataFrame(
                np.asarray(scaled, dtype=float),
                columns=list(getattr(scaled, "columns", state["feature_names"])),
            )
        else:
            vector_scaled = df_vector

        # 4. Делаем предсказание уже на масштабированных данных
        pred = float(state["model"].predict(vector_scaled)[0])

        logger.info(
            "Предсказание выполнено: features=%s -> prediction=%.4f",
            vector.tolist(),
            pred,
        )
        return PredictionResponse(
            prediction=pred,
        )
    except Exception as err:
        logger.exception("Ошибка при выполнении предсказания")
        raise HTTPException(status_code=500, detail="Внутренняя ошибка модели") from err
