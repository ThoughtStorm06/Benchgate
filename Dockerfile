FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_SYSTEM_PYTHON=1 \
    PORT=8080

RUN apt-get update && \
    apt-get install -y --no-install-recommends build-essential cmake && \
    rm -rf /var/lib/apt/lists/*

COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/uv

WORKDIR /app

COPY pyproject.toml ./
COPY benchgate ./benchgate
COPY shop_metrics_demo ./shop_metrics_demo
COPY cpp_orderbook_demo ./cpp_orderbook_demo

RUN uv pip install --no-cache .

EXPOSE 8080

CMD ["sh", "-c", "uvicorn benchgate.web:app --host 0.0.0.0 --port ${PORT:-8080}"]
