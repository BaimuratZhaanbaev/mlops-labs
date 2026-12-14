"""Модульные тесты REST API прогнозирования времени выполнения SQL-запросов."""

import math
from typing import Any
from unittest.mock import MagicMock

import pytest
from fastapi.testclient import TestClient

from main import PgPlanResponseData, app, get_onnx_session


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


# ---------- Негативные тесты (Edge Cases & Validation) ----------


@pytest.mark.parametrize(
    ("field_name", "invalid_value", "expected_msg_part"),
    [
        ("startup_cost", -1.0, "greater than or equal to 0"),
        ("total_cost", -150.5, "greater than or equal to 0"),
        ("plan_rows", -10, "greater than or equal to 0"),
        ("plan_width", -4, "greater than or equal to 0"),
        ("join_nodes_cnt", -1, "greater than or equal to 0"),
        ("scan_nodes_cnt", -2, "greater than or equal to 0"),
        ("index_scans_cnt", -1, "greater than or equal to 0"),
        ("filter_selectivity", -0.05, "greater than or equal to 0"),
        ("filter_selectivity", 1.25, "less than or equal to 1"),
        ("total_cost", "invalid_number", "unable to parse string as a number"),
    ],
)
def test_predict_field_validation_errors(
    client: TestClient,
    valid_plan_payload: dict[str, Any],
    field_name: str,
    invalid_value: Any,
    expected_msg_part: str,
) -> None:
    """Проверяет блокировку некорректных значений и типов признаков (422)."""
    broken_payload = valid_plan_payload.copy()
    broken_payload[field_name] = invalid_value

    response = client.post("/v1/predict", json=broken_payload)

    assert response.status_code == 422
    error_detail = response.json()["detail"][0]
    assert field_name in error_detail["loc"]
    assert expected_msg_part in error_detail["msg"]


def test_predict_empty_payload_error(client: TestClient) -> None:
    """Проверяет отклонение пустого JSON-пакета при отсутствии полей (422)."""
    response = client.post("/v1/predict", json={})

    assert response.status_code == 422
    assert "Field required" in response.text


def test_predict_runtime_failure_returns_500(
    valid_plan_payload: dict[str, Any],
) -> None:
    """Проверяет перехват аварийного сбоя ONNX Runtime с возвратом 500."""
    broken_session = MagicMock()
    broken_session.get_inputs.side_effect = RuntimeError("ONNX graph crash")

    app.dependency_overrides[get_onnx_session] = lambda: broken_session
    try:
        with TestClient(app) as test_client:
            response = test_client.post("/v1/predict", json=valid_plan_payload)
    finally:
        app.dependency_overrides.clear()

    assert response.status_code == 500
    assert response.json()["detail"] == "Ошибка вычисления предсказания модели"
