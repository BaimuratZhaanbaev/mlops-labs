"""Индустриальный клиент для функционального и нагрузочного тестирования API.

Скрипт проверяет валидацию контрактов Pydantic, обрабатывает сетевые исключения
и измеряет перцентили задержки (p50, p95, p99) при конкурентных запросах.
"""

from concurrent.futures import ThreadPoolExecutor, as_completed
import time

import numpy as np
from loguru import logger
from pydantic import BaseModel, Field, ValidationError
import requests


class TestConfig(BaseModel):
    """Конфигурация запуска тестового стенда."""

    api_url: str = "http://127.0.0.1:8000/v1/predict"
    total_requests: int = Field(default=20, ge=1)
    concurrency: int = Field(default=5, ge=1)
    timeout_sec: float = Field(default=5.0, gt=0)


class PgPlanPayload(BaseModel):
    """Типизированный контракт тестового запроса."""

    startup_cost: float
    total_cost: float
    plan_rows: float
    plan_width: float
    join_nodes_cnt: float
    scan_nodes_cnt: float
    index_scans_cnt: float
    filter_selectivity: float


class PgPlanResponse(BaseModel):
    """Типизированный контракт ожидаемого ответа от сервера."""

    predicted_time_ms: float
    model_status: str


def send_single_request(
    session: requests.Session,
    config: TestConfig,
    payload: PgPlanPayload,
    request_id: int,
) -> float | None:
    """Отправляет одиночный POST-запрос и возвращает задержку в миллисекундах."""
    start_time = time.perf_counter()

    try:
        response = session.post(
            config.api_url,
            json=payload.model_dump(),
            timeout=config.timeout_sec,
        )
        latency_ms = (time.perf_counter() - start_time) * 1000

        if response.status_code == 200:
            parsed = PgPlanResponse.model_validate(response.json())
            logger.info(
                f"[#{request_id:02d}] 200 OK | Latency: {latency_ms:.2f} мс | "
                f"Прогноз: {parsed.predicted_time_ms:.4f} мс "
                f"({parsed.model_status})"
            )
            return latency_ms

        logger.error(
            f"[#{request_id:02d}] HTTP {response.status_code} | "
            f"Ответ: {response.text}"
        )
        return None

    except requests.RequestException as exc:
        logger.error(f"[#{request_id:02d}] Сетевая ошибка: {exc}")
        return None
    except ValidationError as exc:
        logger.error(f"[#{request_id:02d}] Ошибка схемы ответа: {exc}")
        return None


def run_benchmark(config: TestConfig, payload: PgPlanPayload) -> None:
    """Запускает конкурентное тестирование и рассчитывает метрики Latency."""
    logger.info(
        f"Старт нагрузочного теста: запросов={config.total_requests}, "
        f"потоков={config.concurrency}, URL={config.api_url}"
    )

    latencies: list[float] = []

    # Используем Session для переиспользования TCP-соединений (Keep-Alive)
    with requests.Session() as session:
        with ThreadPoolExecutor(max_workers=config.concurrency) as executor:
            futures = [
                executor.submit(
                    send_single_request, session, config, payload, req_id
                )
                for req_id in range(1, config.total_requests + 1)
            ]

            for future in as_completed(futures):
                result = future.result()
                if result is not None:
                    latencies.append(result)

    if not latencies:
        logger.critical("Ни один запрос не завершился успешно!")
        return

    arr = np.array(latencies, dtype=np.float64)
    success_rate = (len(latencies) / config.total_requests) * 100

    logger.success(
        f"Тест завершён | Успешность: {success_rate:.1f}% "
        f"({len(latencies)}/{config.total_requests})"
    )
    logger.info(
        f"Статистика Latency: "
        f"Mean={np.mean(arr):.2f} мс | "
        f"p50={np.percentile(arr, 50):.2f} мс | "
        f"p95={np.percentile(arr, 95):.2f} мс | "
        f"p99={np.percentile(arr, 99):.2f} мс"
    )


if __name__ == "__main__":
    test_config = TestConfig(total_requests=10, concurrency=3)
    sample_payload = PgPlanPayload(
        startup_cost=12.5,
        total_cost=1500.0,
        plan_rows=1200,
        plan_width=64,
        join_nodes_cnt=2,
        scan_nodes_cnt=3,
        index_scans_cnt=1,
        filter_selectivity=0.35,
    )
    run_benchmark(test_config, sample_payload)
