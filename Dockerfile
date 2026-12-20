# syntax=docker/dockerfile:1.7
# Multi-stage images for the GridCast 24h demand forecaster.
#   trainer  : trains a model on deterministic synthetic data so both images are self-contained
#              (a CD run can replace /model with `gridcast-platform export` of the @champion)
#   pipeline : `--target pipeline` -> ops image: MLflow, Evidently, KFP. Used by the Kubeflow /
#              Vertex AI components, the drift and retrain CronJobs and the MLflow server
#   runtime  : default target -> serving: FastAPI + LightGBM only (no MLflow), non-root, port 8000
ARG PYTHON_VERSION=3.12

FROM python:${PYTHON_VERSION}-slim AS base
COPY --from=ghcr.io/astral-sh/uv:0.11 /uv /usr/local/bin/uv
ENV UV_LINK_MODE=copy UV_COMPILE_BYTECODE=1 UV_PYTHON_DOWNLOADS=never \
    PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /app

FROM base AS trainer
COPY pyproject.toml uv.lock README.md ./
RUN --mount=type=cache,target=/root/.cache/uv uv sync --frozen --no-dev --no-install-project
COPY src ./src
RUN --mount=type=cache,target=/root/.cache/uv uv sync --frozen --no-dev
ARG TRAIN_DAYS=730
ARG TRAIN_SEED=0
RUN GRIDCAST_JOBS=2 .venv/bin/gridcast-platform train --no-mlflow --days ${TRAIN_DAYS} \
    --seed ${TRAIN_SEED} --export-dir /model

FROM base AS pipeline
COPY pyproject.toml uv.lock README.md ./
RUN --mount=type=cache,target=/root/.cache/uv uv sync --frozen --no-dev --extra train --extra monitor \
    --extra pipeline --extra serve --no-install-project
COPY src ./src
RUN --mount=type=cache,target=/root/.cache/uv uv sync --frozen --no-dev --extra train --extra monitor \
    --extra pipeline --extra serve --no-editable && rm -rf src
COPY --from=trainer /model /app/model
# /data and /mlflow are owned by the app user so fresh named volumes inherit that ownership
RUN useradd --uid 10001 --create-home --shell /usr/sbin/nologin app \
    && mkdir -p /data /mlflow && chown app /data /mlflow
USER 10001
WORKDIR /data
ENV PATH="/app/.venv/bin:${PATH}" GRIDCAST_JOBS=2 MLFLOW_DISABLE_AGENT_HINT=1 \
    MLFLOW_ENABLE_ARTIFACTS_PROGRESS_BAR=false
ENTRYPOINT ["gridcast-platform"]
CMD ["--help"]

FROM base AS runtime
COPY pyproject.toml uv.lock README.md ./
RUN --mount=type=cache,target=/root/.cache/uv uv sync --frozen --no-dev --extra serve --no-install-project
COPY src ./src
RUN --mount=type=cache,target=/root/.cache/uv uv sync --frozen --no-dev --extra serve --no-editable \
    && rm -rf src
COPY --from=trainer /model /app/model
RUN useradd --uid 10001 --no-create-home --shell /usr/sbin/nologin app && mkdir -p /data && chown app /data
USER 10001
ENV PATH="/app/.venv/bin:${PATH}" MODEL_DIR=/app/model GRIDCAST_JOBS=1
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=3s --start-period=10s \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=2)"
CMD ["uvicorn", "--factory", "gridcast_platform.serve.app:create_app", "--host", "0.0.0.0", "--port", "8000"]
