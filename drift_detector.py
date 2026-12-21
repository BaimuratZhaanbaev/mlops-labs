"""Модуль автоматического детектирования дрейфа данных (Data Drift).

Сравнивает эталонное распределение признаков плана выполнения SQL-запросов
PostgreSQL с текущим срезом продакшен-трафика средствами библиотеки Evidently AI,
генерирует интерактивный HTML-отчёт и инициирует системный алертинг.
"""

import json
from typing import Any

import pandas as pd

try:
    from evidently import Report
    from evidently.presets import DataDriftPreset
except ImportError:
    from evidently.metric_preset import DataDriftPreset
    from evidently.report import Report

FEATURE_NAMES = [
    "startup_cost",
    "total_cost",
    "plan_rows",
    "plan_width",
    "join_nodes_cnt",
    "scan_nodes_cnt",
    "index_scans_cnt",
    "filter_selectivity",
]

ALERT_THRESHOLD = 0.50  # Порог срабатывания триггера — 50% сдрейфовавших фичей


def load_datasets() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Формирует эталонную (Reference) и текущую (Current) выборки признаков."""
    reference_data = pd.DataFrame(
        [
            [1.2, 25.4, 45, 32, 0, 1, 1, 0.05],
            [0.8, 18.0, 20, 16, 0, 1, 1, 0.03],
            [2.5, 42.1, 80, 64, 1, 2, 1, 0.12],
            [1.0, 15.5, 15, 32, 0, 1, 1, 0.04],
            [3.1, 55.0, 110, 64, 1, 2, 2, 0.15],
            [0.5, 12.0, 10, 16, 0, 1, 1, 0.02],
            [1.8, 34.2, 60, 32, 0, 1, 1, 0.08],
            [2.1, 38.9, 75, 64, 1, 2, 1, 0.10],
        ],
        columns=FEATURE_NAMES,
    )

    current_data = pd.DataFrame(
        [
            [8500.0, 450120.5, 2500000, 1024, 12, 15, 0, 0.92],
            [11200.5, 512300.0, 3800000, 2048, 14, 18, 0, 0.96],
            [6400.0, 398000.2, 1900000, 512, 10, 12, 0, 0.89],
            [1.2, 25.4, 45, 32, 0, 1, 1, 0.05],
            [9800.3, 480500.8, 3100000, 1024, 11, 16, 0, 0.94],
            [12500.0, 540000.0, 4200000, 2048, 15, 19, 0, 0.98],
            [7200.8, 415200.4, 2100000, 1024, 9, 14, 0, 0.91],
            [10400.0, 495100.0, 3400000, 2048, 13, 17, 0, 0.95],
        ],
        columns=FEATURE_NAMES,
    )

    return reference_data, current_data


def detect_drift() -> Any:
    """Конфигурирует и запускает статистический аудит сдвигов ковариат."""
    print("Инициализация математического аудита стабильности признаков...\n")
    reference_data, current_data = load_datasets()

    drift_report = Report(metrics=[DataDriftPreset()])
    result = drift_report.run(
        reference_data=reference_data,
        current_data=current_data,
    )
    return result if result is not None else drift_report


def extract_drift_summary(report_json: dict[str, Any]) -> tuple[int, int, float]:
    """Извлекает сводные метрики дрейфа из JSON-структуры отчёта Evidently AI."""
    first_metric = report_json["metrics"][0]

    # Формат Evidently 0.4–0.6
    if "result" in first_metric and isinstance(first_metric["result"], dict):
        res = first_metric["result"]
        return (
            int(res["number_of_features"]),
            int(res["number_of_drifted_features"]),
            float(res["share_of_drifted_features"]),
        )

    # Формат Evidently >= 0.7 (DriftedColumnsCount)
    val = first_metric["value"]
    total_features = len(FEATURE_NAMES)
    drifted_count = int(val["count"])
    drifted_share = float(val["share"])
    return total_features, drifted_count, drifted_share


def main() -> None:
    """Точка входа: генерация отчёта, парсинг метрик и проверка порога алерта."""
    report = detect_drift()

    # 1. Экспортируем интерактивный визуальный отчёт в формате HTML
    report_html_path = "data_drift_report.html"
    report.save_html(report_html_path)
    print(f"Успех: Визуальный отчёт сохранён по пути: '{report_html_path}'")

    # 2. Выгружаем и парсим JSON-структуру отчёта
    report_json = json.loads(report.json())
    total_features, drifted_count, drifted_share = extract_drift_summary(
        report_json
    )

    print(f"Всего проанализировано признаков: {total_features}")
    print(f"Количество признаков с зафиксированным дрейфом: {drifted_count}")
    print(f"Доля сдрейфовавших признаков: {drifted_share:.2%}")

    # 3. Контур автоматического реагирования и алертинга
    print("\nПроверка контура безопасности ИИ-системы...")
    if drifted_share >= ALERT_THRESHOLD:
        print("=" * 70)
        print("!!! КРИТИЧЕСКИЙ АЛЕРТ: ОБНАРУЖЕН СДВИГ КОВАРИАТ (DATA DRIFT) !!!")
        print(
            f"ВНИМАНИЕ: Доля дефектных фичей ({drifted_share:.2%}) "
            f"превысила порог {ALERT_THRESHOLD:.2%}"
        )
        print("Высокий риск молчаливого отказа (Silent Failure) модели в продакшене!")
        print("Рекомендация: Немедленно запустить конвейер Continuous Training.")
        print("=" * 70)
    else:
        print("Контур безопасности в норме. Распределение стабильно.")


if __name__ == "__main__":
    main()
