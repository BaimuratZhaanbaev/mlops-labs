"""Микросервис прогнозирования времени выполнения SQL-запросов в PostgreSQL.

Модуль реализует REST API на базе FastAPI для инференса ONNX-модели,
предсказывающей фактическое время выполнения запроса по метрикам плана EXPLAIN.
"""

import time
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import TypedDict

import numpy as np
import onnxruntime as ort
from fastapi import Depends, FastAPI, HTTPException, Request, Response
from loguru import logger
from prometheus_client import (
    CONTENT_TYPE_LATEST,
    Counter,
    Histogram,
    generate_latest,
)
from pydantic import BaseModel, Field

MODEL_PATH = Path("pg_execution_model.onnx")
MODEL_VERSION = "pg_execution_onnx_v1.0"

# ---------- Метрики Prometheus ----------

PREDICTIONS_COUNTER = Counter(
    "predictions_total",
    "Суммарное количество обработанных запросов на инференс",
    labelnames=["query_category", "model_version"],
)

INFERENCE_LATENCY = Histogram(
    "inference_duration_seconds",
    "Время выполнения полного цикла инференса модели в секундах",
    buckets=[0.001, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, float("inf")],
)


# ---------- Контракты данных ----------


class PgPlanRequestData(BaseModel):
    """Схема валидации входящих признаков плана выполнения SQL-запроса."""

    startup_cost: float = Field(
        ...,
        ge=0,
        description="Оценка стоимости подготовки к выполнению первой строки",
        examples=[12.5],
    )
    total_cost: float = Field(
        ...,
        ge=0,
        description="Оценка полной стоимости плана планировщиком",
        examples=[1500.0],
    )
    plan_rows: float = Field(
        ...,
        ge=0,
        description="Оценочное количество возвращаемых строк",
        examples=[1200],
    )
    plan_width: float = Field(
        ...,
        ge=0,
        description="Средняя ширина одной строки в байтах",
        examples=[64],
    )
    join_nodes_cnt: float = Field(
        ...,
        ge=0,
        description="Количество операторов соединений (Join)",
        examples=[2],
    )
    scan_nodes_cnt: float = Field(
        ...,
        ge=0,
        description="Количество операторов сканирования таблиц",
        examples=[3],
    )
    index_scans_cnt: float = Field(
        ...,
        ge=0,
        description="Количество используемых индексных сканов",
        examples=[1],
    )
    filter_selectivity: float = Field(
        ...,
        ge=0,
        le=1,
        description="Селективность фильтров (от 0 до 1)",
        examples=[0.35],
    )


class PgPlanResponseData(BaseModel):
    """Схема исходящего ответа с результатом предсказания модели."""

    predicted_time_ms: float = Field(
        ...,
        description="Прогнозируемое время выполнения запроса в миллисекундах",
    )
    model_status: str = Field(
        ...,
        description="Системный статус и идентификатор версии инференса",
    )


# ---------- Состояние приложения ----------


class AppState(TypedDict):
    """Типизированный словарь состояния приложения FastAPI."""

    onnx_session: ort.InferenceSession


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[AppState, None]:
    """Управляет жизненным циклом приложения и сессией ONNX Runtime.

    Загружает граф вычислений в память при старте сервера (паттерн Singleton)
    и освобождает выделенные ресурсы при его корректной остановке.
    """
    if not MODEL_PATH.exists():
        logger.critical(f"Файл модели не найден: {MODEL_PATH.resolve()}")
        raise FileNotFoundError(f"Модель отсутствует: {MODEL_PATH}")

    logger.info("Инициализация сервера: загрузка графа ONNX в память...")
    session = ort.InferenceSession(str(MODEL_PATH))
    logger.success("Модель ONNX успешно загружена и готова к инференсу")

    try:
        yield {"onnx_session": session}
    finally:
        # Освобождаем память, занятую весами модели, при завершении работы
        logger.info("Остановка сервера: освобождение ресурсов памяти...")
        del session


app = FastAPI(
    title="PostgreSQL Query Execution Time Predictor",
    description=("Прогноз фактического времени выполнения SQL-запросов по плану EXPLAIN"),
    version="1.0.0",
    lifespan=lifespan,
)


def get_onnx_session(request: Request) -> ort.InferenceSession:
    """Извлекает инициализированную сессию ONNX из состояния запроса."""
    return request.state.onnx_session


def classify_query_latency(predicted_time_ms: float) -> str:
    """Классифицирует прогноз времени выполнения SQL-запроса по категориям.

    Используется для формирования категориальной метки (Label) в Prometheus,
    чтобы отслеживать распределение типов нагрузки на дашбордах Grafana.
    """
    if predicted_time_ms < 50.0:
        return "fast"
    if predicted_time_ms < 500.0:
        return "medium"
    return "slow"


# ---------- Эндпоинт инференса ----------


@app.post("/v1/predict", response_model=PgPlanResponseData)
def predict(
    data: PgPlanRequestData,
    session: ort.InferenceSession = Depends(get_onnx_session),
) -> PgPlanResponseData:
    """Выполняет синхронный инференс модели по признакам плана запроса.

    Объявлена через стандартный def для автоматического выноса CPU-bound
    вычислений в фоновый пул потоков без блокировки Event Loop.
    """
    start_time = time.perf_counter()

    # Упаковываем 8 признаков в двумерный тензор формы (1, 8) типа float32
    input_array = np.array(
        [
            [
                data.startup_cost,
                data.total_cost,
                data.plan_rows,
                data.plan_width,
                data.join_nodes_cnt,
                data.scan_nodes_cnt,
                data.index_scans_cnt,
                data.filter_selectivity,
            ]
        ],
        dtype=np.float32,
    )

    try:
        # Получаем имя входного узла графа и запускаем прямой проход
        input_name = session.get_inputs()[0].name
        raw_predictions = session.run(None, {input_name: input_array})
        predicted_time = float(raw_predictions[0][0][0])
    except Exception as exc:
        logger.exception("Ошибка при выполнении инференса ONNX")
        raise HTTPException(
            status_code=500,
            detail="Ошибка вычисления предсказания модели",
        ) from exc

    # Фиксируем метрики Prometheus в оперативной памяти
    duration = time.perf_counter() - start_time
    query_category = classify_query_latency(predicted_time)

    PREDICTIONS_COUNTER.labels(
        query_category=query_category,
        model_version=MODEL_VERSION,
    ).inc()
    INFERENCE_LATENCY.observe(duration)

    return PgPlanResponseData(
        predicted_time_ms=predicted_time,
        model_status=MODEL_VERSION,
    )


@app.get("/metrics")
def metrics() -> Response:
    """Экспортирует накопленные метрики Prometheus в формате OpenMetrics."""
    return Response(
        content=generate_latest(),
        media_type=CONTENT_TYPE_LATEST,
    )
