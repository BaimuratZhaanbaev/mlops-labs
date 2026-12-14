"""Модульные тесты REST API прогнозирования времени выполнения SQL-запросов."""

import math
from typing import Any

from fastapi.testclient import TestClient

from main import PgPlanResponseData


def test_predict_success(
    client: TestClient,
    valid_plan_payload: dict[str, Any],
) -> None:
    """Проверяет штатный инференс реальной ONNX-модели на валидных данных."""
    response = client.post("/v1/predict", json=valid_plan_payload)

    assert response.status_code == 200

    # Валидируем структуру и типы ответа через продакшен-схему Pydantic
    parsed = PgPlanResponseData.model_validate(response.json())

    assert math.isfinite(parsed.predicted_time_ms)
    assert parsed.predicted_time_ms >= 0.0
    assert parsed.model_status == "pg_execution_onnx_v1.0"


def test_predict_mocked_tensor_contract(
    mocked_client: TestClient,
    valid_plan_payload: dict[str, Any],
) -> None:
    """Проверяет корректность упаковки признаков в тензор через мок сессии."""
    response = mocked_client.post("/v1/predict", json=valid_plan_payload)

    assert response.status_code == 200
    parsed = PgPlanResponseData.model_validate(response.json())

    # Проверяем точное совпадение с детерминированным ответом мока (42.5 мс)
    assert math.isclose(parsed.predicted_time_ms, 42.5, rel_tol=1e-5)
