# CrediScore API image (lot E2): multi-stage build.
#
#   build   : Poetry exports the locked runtime dependencies (no dev group) and
#             builds the crediscore wheel; everything is installed in /opt/venv.
#   runtime : python:3.11-slim + that venv, non-root user, HEALTHCHECK on /health.
#
# scikit-learn (and every other dependency) is installed at the exact version of
# poetry.lock, with hashes (contract 2 section 2: the served artifact must be
# loaded by the version it was trained with).
#
# Usage:
#   docker build -t crediscore-api .
#   docker run --rm -p 8000:8000 -e MLFLOW_TRACKING_URI=http://host:5000 crediscore-api

ARG PYTHON_IMAGE=python:3.11-slim

FROM ${PYTHON_IMAGE} AS build
ENV PIP_DISABLE_PIP_VERSION_CHECK=1
RUN pip install --no-cache-dir "poetry==2.5.1" "poetry-plugin-export==1.10.1"
WORKDIR /src
# Dependencies first: this layer is rebuilt only when the lock changes.
COPY pyproject.toml poetry.lock README.md ./
# nvidia-nccl-*: XGBoost's multi-GPU collective library (~350 MB), useless on a
# CPU API; the lock is complete, so --no-deps installs exactly the rest of it.
# The cache mount keeps downloaded wheels between builds (BuildKit). Long
# timeout and retries: large wheels (xgboost, 130 MB) stall on slow networks.
RUN --mount=type=cache,target=/root/.cache/pip \
    poetry export --format requirements.txt --only main --output requirements.lock \
    && awk '/^nvidia-nccl-/ {skip=1} !skip {print} skip && !/\\$/ {skip=0}' \
        requirements.lock > requirements.txt \
    && python -m venv /opt/venv \
    && /opt/venv/bin/pip install --timeout 120 --retries 10 \
        --no-deps --require-hashes -r requirements.txt
COPY src ./src
RUN poetry build --format wheel \
    && /opt/venv/bin/pip install --no-cache-dir --no-deps dist/*.whl

FROM ${PYTHON_IMAGE} AS runtime
# libgomp1: OpenMP runtime needed by LightGBM / XGBoost wheels.
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --create-home --uid 1000 crediscore
COPY --from=build /opt/venv /opt/venv
WORKDIR /app
# load_params() reads params.yaml relative to the working directory.
COPY params.yaml ./params.yaml
RUN mkdir -p /app/reports/drift && chown -R crediscore:crediscore /app
ENV PATH="/opt/venv/bin:${PATH}" \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    CREDISCORE_PARAMS=/app/params.yaml \
    CREDISCORE_MODEL_URI=models:/crediscore@champion \
    CREDISCORE_DRIFT_REPORT=/app/reports/drift/latest.json
USER crediscore
EXPOSE 8000
# No curl in slim images: probe with the standard library.
HEALTHCHECK --interval=15s --timeout=5s --start-period=60s --retries=4 \
    CMD ["python", "-c", "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://localhost:8000/health', timeout=4).status == 200 else 1)"]
CMD ["uvicorn", "crediscore.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
