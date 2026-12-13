# === ЭТАП 1: Сборщик (Builder) на базе официального образа Pixi ===
FROM ghcr.io/prefix-dev/pixi:0.41.4-bookworm-slim AS builder

WORKDIR /app

# Копируем только манифесты зависимостей для кэширования слоя
COPY pixi.toml pixi.lock ./

# Устанавливаем строго продакшен-окружение (без dev, train и data)
RUN pixi install --locked -e prod-serving

# Генерируем shell-скрипт активации окружения
RUN pixi shell-hook -e prod-serving -s bash > /shell-hook.sh \
    && echo 'exec "$@"' >> /shell-hook.sh

# === ЭТАП 2: Финальный продакшен-образ (Production) ===
FROM debian:bookworm-slim AS production

WORKDIR /app

# Создаём непривилегированного пользователя для безопасности
RUN groupadd --gid 1000 appgroup \
    && useradd --uid 1000 --gid appgroup --shell /bin/bash --create-home appuser

# Переносим только изолированное продакшен-окружение и скрипт активации
COPY --from=builder --chown=appuser:appgroup /app/.pixi/envs/prod-serving /app/.pixi/envs/prod-serving
COPY --from=builder --chown=appuser:appgroup /shell-hook.sh /shell-hook.sh
RUN chmod +x /shell-hook.sh

# Копируем веса модели и код (меняются чаще всего)
COPY --chown=appuser:appgroup pg_execution_model.onnx .
COPY --chown=appuser:appgroup main.py .

USER appuser

# Переменные для корректного вывода логов loguru в Docker
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1

EXPOSE 8000

ENTRYPOINT ["/bin/bash", "/shell-hook.sh"]
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
