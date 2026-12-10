# CommerceRank API image: FastAPI service, demo mode by default with the synthetic-persona demo store baked in.
# One Dockerfile per service, because Render builds a Dockerfile's last stage and has no build-target setting.
#   docker build -f docker/api.Dockerfile --build-arg GIT_SHA=$(git rev-parse --short=12 HEAD) -t commercerank-api:<sha> .
# Build context: the repository root (.dockerignore keeps data/, artifacts/, reports/, internal_docs/ and secrets out).
# Demo store: 8 synthetic personas with illustrative rule-based lists; no customer data.
# Full mode mounts an HMAC-keyed store read-only and reads COMMERCERANK_ID_KEY from the environment (docker-compose.full.yml).
# On Render this image runs as a PUBLIC Free web service in demo mode: every route except /health needs the API key.
# Secrets (API key, HMAC key) are never baked in: they come from the environment at run time.

ARG PYTHON_IMAGE=python:3.12-slim

FROM ${PYTHON_IMAGE} AS builder
COPY --from=ghcr.io/astral-sh/uv:0.9 /uv /usr/local/bin/uv
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy UV_PYTHON_DOWNLOADS=never
WORKDIR /app
COPY pyproject.toml uv.lock README.md ./
COPY src ./src
RUN uv sync --frozen --no-dev --no-editable

FROM ${PYTHON_IMAGE}
ARG GIT_SHA=unknown
LABEL org.opencontainers.image.revision="${GIT_SHA}" org.opencontainers.image.title="commercerank-api"
RUN useradd --create-home --uid 10001 app
WORKDIR /app
COPY --from=builder /app/.venv /app/.venv
COPY configs ./configs
COPY deploy_demo/store /app/demo_store
ENV PATH="/app/.venv/bin:$PATH" PYTHONUNBUFFERED=1 COMMERCERANK_MODE=demo COMMERCERANK_ARTIFACTS=/app/demo_store \
    COMMERCERANK_GIT_SHA="${GIT_SHA}"
USER app
EXPOSE 8000
HEALTHCHECK --interval=15s --timeout=3s --start-period=20s --retries=3 \
  CMD python -c "import os,urllib.request,sys; p=os.environ.get('PORT','8000'); sys.exit(0 if urllib.request.urlopen(f'http://127.0.0.1:{p}/health', timeout=2).status == 200 else 1)"
# Port: $PORT when set (Render web services; render.yaml sets 8000), else 8000 (compose).
# --no-access-log: uvicorn's access log would print request paths, which carry customer ids in full mode.
# --timeout-graceful-shutdown: on SIGTERM (Render/compose stop) finish in-flight requests for up to 10 s, then exit.
# exec: uvicorn becomes PID 1 and receives SIGTERM directly.
CMD ["sh", "-c", "exec uvicorn commercerank.serving.app:app --host 0.0.0.0 --port \"${PORT:-8000}\" --workers 1 --no-access-log --timeout-graceful-shutdown 10"]
