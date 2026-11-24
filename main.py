from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import TypedDict

from fastapi import Depends, FastAPI, HTTPException, Request
from loguru import logger
import numpy as np
import onnxruntime as ort
from pydantic import BaseModel, Field

MODEL_PATH = Path("iris_model.onnx")


class IrisRequestData(BaseModel):
    sepal_length: float = Field(
        ...,
        gt=0,
        description="Длина чашелистика в см",
        examples=[5.1],
    )
    sepal_width: float = Field(
        ...,
        gt=0,
        description="Ширина чашелистика в см",
        examples=[3.5],
    )
    petal_length: float = Field(
        ...,
        gt=0,
        description="Длина лепестка в см",
        examples=[1.4],
    )
    petal_width: float = Field(
        ...,
        gt=0,
        description="Ширина лепестка в см",
        examples=[0.2],
    )


class IrisResponseData(BaseModel):
    predicted_class: int = Field(
        ...,
        ge=0,
        le=2,
        description="Индекс предсказанного класса (0, 1 или 2)",
    )
    probabilities: list[float] = Field(
        ...,
        description="Вектор вероятностей распределения по классам",
    )
    model_status: str = Field(
        ...,
        description="Системный статус и идентификатор версии инференса",
    )


class AppState(TypedDict):
    onnx_session: ort.InferenceSession


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[AppState]:
    if not MODEL_PATH.exists():
        logger.critical(f"Файл модели не найден: {MODEL_PATH.resolve()}")
        raise FileNotFoundError(f"Модель отсутствует: {MODEL_PATH}")

    logger.info("Инициализация сервера: загрузка графа ONNX в память...")
    session = ort.InferenceSession(str(MODEL_PATH))
    logger.success("Модель ONNX успешно загружена и готова к инференсу")

    yield {"onnx_session": session}

    logger.info("Остановка сервера: освобождение ресурсов памяти...")
    del session


app = FastAPI(lifespan=lifespan)


def get_onnx_session(request: Request) -> ort.InferenceSession:
    return request.state.onnx_session


@app.post("/v1/predict")
def predict(
    data: IrisRequestData,
    session: ort.InferenceSession = Depends(get_onnx_session),
) -> IrisResponseData:
    input_array = np.array(
        [
            [
                data.sepal_length,
                data.sepal_width,
                data.petal_length,
                data.petal_width,
            ]
        ],
        dtype=np.float32,
    )

    try:
        input_name = session.get_inputs()[0].name
        raw_predictions = session.run(None, {input_name: input_array})

        predicted_class = int(raw_predictions[0][0])
        raw_probs = raw_predictions[1][0]
        probabilities = (
            list(raw_probs.values())
            if isinstance(raw_probs, dict)
            else raw_probs.tolist()
        )
    except Exception as exc:
        logger.exception("Ошибка при выполнении инференса ONNX")
        raise HTTPException(
            status_code=500,
            detail="Ошибка вычисления предсказания модели",
        ) from exc

    return IrisResponseData(
        predicted_class=predicted_class,
        probabilities=probabilities,
        model_status="iris_onnx_v1.0",
    )
