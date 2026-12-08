# Unbuilt and untested: Docker is not installed on the machine this was written on.
FROM python:3.12-slim

COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /bin/

WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_LINK_MODE=copy \
    ORCH_DATA_DIR=/data \
    AWS_REGION=us-west-2

# Dependencies first so the layer is cached when only source changes.
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev --no-install-project

COPY src ./src
COPY bench ./bench
COPY ui ./ui
RUN uv sync --frozen --no-dev && mkdir -p /data

EXPOSE 8000
HEALTHCHECK --interval=15s --timeout=5s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')"

CMD ["uv", "run", "--no-dev", "uvicorn", "orchestrator.api:app", "--host", "0.0.0.0", "--port", "8000"]
