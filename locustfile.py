"""Сценарий нагрузочного тестирования и симуляции дрейфа данных (Data Drift).

Моделирует смешанный поток запросов: 10% штатных планов SQL-запросов
и 90% аномально тяжёлых планов для демонстрации феномена Silent Failure.
"""

import random

from locust import HttpUser, between, task


class PgPredictorUser(HttpUser):
    """Виртуальный пользователь сервиса прогнозирования времени SQL-запросов."""

    wait_time = between(0.5, 2.0)

    @task(1)
    def send_predict_request(self) -> None:
        """Отправляет штатный POST-запрос (10% от общего объёма трафика)."""
        payload = {
            "startup_cost": round(random.uniform(0.1, 2.0), 2),
            "total_cost": round(random.uniform(5.0, 40.0), 2),
            "plan_rows": random.randint(1, 50),
            "plan_width": random.choice([16, 32]),
            "join_nodes_cnt": 0,
            "scan_nodes_cnt": 1,
            "index_scans_cnt": 1,
            "filter_selectivity": round(random.uniform(0.01, 0.1), 3),
        }

        with self.client.post(
            "/v1/predict",
            json=payload,
            name="/v1/predict [Happy Path]",
            catch_response=True,
        ) as response:
            if response.status_code != 200:
                response.failure(f"Ошибка HTTP {response.status_code}")

    @task(9)
    def send_drifted_request(self) -> None:
        """Отправляет аномальный смещённый пакет признаков (90% трафика)."""
        noise = random.gauss(0, 500.0)
        drifted_payload = {
            "startup_cost": round(random.uniform(5000.0, 15000.0), 2),
            "total_cost": round(max(100000.0, 450000.0 + noise), 2),
            "plan_rows": random.randint(500000, 5000000),
            "plan_width": random.choice([512, 1024, 2048]),
            "join_nodes_cnt": random.randint(8, 15),
            "scan_nodes_cnt": random.randint(10, 20),
            "index_scans_cnt": 0,
            "filter_selectivity": round(random.uniform(0.85, 0.99), 3),
        }

        with self.client.post(
            "/v1/predict",
            json=drifted_payload,
            name="/v1/predict [Data Drift]",
            catch_response=True,
        ) as response:
            if response.status_code != 200:
                response.failure(f"Ошибка HTTP {response.status_code}")
