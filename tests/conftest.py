"""Конфигурация и общие фикстуры Pytest для тестирования FastAPI-сервиса."""

from collections.abc import Generator
from typing import Any
from unittest.mock import MagicMock

import numpy as np
import pytest
from fastapi.testclient import TestClient

from main import app, get_onnx_session


@pytest.fixture(scope="module")
def client() -> Generator[TestClient, None, None]:
    """Инициализирует TestClient с выполнением жизненного цикла lifespan.

    Использует scope='module', чтобы граф ONNX загружался в память один раз
    на весь модуль тестов, имитируя реальный паттерн Singleton в продакшене.
    """
    with TestClient(app) as test_client:
        yield test_client


@pytest.fixture
def valid_plan_payload() -> dict[str, Any]:
    """Возвращает эталонный валидный JSON-пакет метрик плана PostgreSQL."""
    return {
        "startup_cost": 12.5,
        "total_cost": 1500.0,
        "plan_rows": 1200,
        "plan_width": 64,
        "join_nodes_cnt": 2,
        "scan_nodes_cnt": 3,
        "index_scans_cnt": 1,
        "filter_selectivity": 0.35,
    }


@pytest.fixture
def mocked_client() -> Generator[TestClient, None, None]:
    """Создаёт изолированный клиент с моком ONNX-сессии (без чтения с диска).

    Применяет механизм dependency_overrides FastAPI для подмены реальной
    модели заглушкой, возвращающей детерминированное предсказание 42.5 мс.
    """
    mock_session = MagicMock()
    mock_input = MagicMock()
    mock_input.name = "float_input"
    mock_session.get_inputs.return_value = [mock_input]
    # Имитируем выход ONNX-тензора формы (1, 1) со значением 42.5
    mock_session.run.return_value = [np.array([[42.5]], dtype=np.float32)]

    app.dependency_overrides[get_onnx_session] = lambda: mock_session
    try:
        with TestClient(app) as test_client:
            yield test_client
    finally:
        # Обязательно сбрасываем подмену зависимостей после завершения теста
        app.dependency_overrides.clear()
