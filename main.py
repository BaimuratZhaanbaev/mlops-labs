"""Микросервис прогнозирования времени выполнения SQL-запросов в PostgreSQL.

Модуль реализует REST API на базе FastAPI для инференса ONNX-модели,
предсказывающей фактическое время выполнения запроса по метрикам плана EXPLAIN.
"""

from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import TypedDict

import numpy as np
import onnxruntime as ort
from fastapi import Depends, FastAPI, HTTPException, Request
from loguru import logger
from pydantic import BaseModel, Field

MODEL_PATH = Path("pg_execution_model.onnx")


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
    description=(
        "Прогноз фактического времени выполнения SQL-запросов "
        "по плану EXPLAIN"
    ),
    version="1.0.0",
    lifespan=lifespan,
)


def get_onnx_session(request: Request) -> ort.InferenceSession:
    """Извлекает инициализированную сессию ONNX из состояния запроса."""
    return request.state.onnx_session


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

    return PgPlanResponseData(
        predicted_time_ms=predicted_time,
        model_status="pg_execution_onnx_v1.0",
    )
