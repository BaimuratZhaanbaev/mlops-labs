"""Сценарий нагрузочного тестирования REST API на базе фреймворка Locust.

Моделирует поток конкурентных HTTP-запросов к эндпоинту инференса /v1/predict
для оценки пропускной способности (RPS) и задержки ответа (Latency).
"""

import random

from locust import HttpUser, between, task


class PgPredictorUser(HttpUser):
    """Виртуальный пользователь сервиса прогнозирования времени SQL-запросов."""

    # Случайная пауза от 0.5 до 2.0 секунд между запросами одного пользователя
    wait_time = between(0.5, 2.0)

    @task
    def send_predict_request(self) -> None:
        """Отправляет штатный POST-запрос с метриками плана PostgreSQL."""
        payload = {
            "startup_cost": round(random.uniform(5.0, 25.0), 2),
            "total_cost": round(random.uniform(200.0, 2500.0), 2),
            "plan_rows": random.randint(100, 3000),
            "plan_width": random.choice([32, 64, 128]),
            "join_nodes_cnt": random.randint(0, 3),
            "scan_nodes_cnt": random.randint(1, 4),
            "index_scans_cnt": random.randint(1, 3),
            "filter_selectivity": round(random.uniform(0.1, 0.6), 3),
        }

        with self.client.post(
            "/v1/predict",
            json=payload,
            name="/v1/predict [Happy Path]",
            catch_response=True,
        ) as response:
            if response.status_code != 200:
                response.failure(f"Ожидался код 200, получен {response.status_code}")
            elif "predicted_time_ms" not in response.json():
                response.failure("В ответе отсутствует поле predicted_time_ms")
