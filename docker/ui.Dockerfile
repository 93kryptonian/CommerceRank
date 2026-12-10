# CommerceRank UI image: Streamlit in client mode. It talks to the API over HTTP only; no store and no engine code
# (only the `app` dependency group). One Dockerfile per service (Render builds the last stage; no build-target setting).
#   docker build -f docker/ui.Dockerfile --build-arg GIT_SHA=$(git rev-parse --short=12 HEAD) -t commercerank-ui:<sha> .
# Port: $PORT when set (Render web services), else 8501. API location: COMMERCERANK_API_URL (http://host:port, or host:port).

ARG PYTHON_IMAGE=python:3.12-slim

FROM ${PYTHON_IMAGE} AS builder
COPY --from=ghcr.io/astral-sh/uv:0.9 /uv /usr/local/bin/uv
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy UV_PYTHON_DOWNLOADS=never
WORKDIR /app
COPY pyproject.toml uv.lock README.md ./
RUN uv sync --frozen --only-group app --no-install-project

FROM ${PYTHON_IMAGE}
ARG GIT_SHA=unknown
LABEL org.opencontainers.image.revision="${GIT_SHA}" org.opencontainers.image.title="commercerank-ui"
RUN useradd --create-home --uid 10001 app
WORKDIR /app
COPY --from=builder /app/.venv /app/.venv
COPY app/streamlit_app.py app/ui_demo.py app/ui_client.py app/ui_cards.py ./app/
COPY app/assets ./app/assets
COPY deploy_demo/analytics ./analytics
ENV PATH="/app/.venv/bin:$PATH" PYTHONUNBUFFERED=1 HOME=/tmp COMMERCERANK_ANALYTICS=/app/analytics \
    STREAMLIT_SERVER_HEADLESS=true STREAMLIT_BROWSER_GATHER_USAGE_STATS=false STREAMLIT_SERVER_ADDRESS=0.0.0.0 \
    STREAMLIT_CLIENT_SHOW_ERROR_DETAILS=false STREAMLIT_CLIENT_TOOLBAR_MODE=minimal
USER app
EXPOSE 8501
HEALTHCHECK --interval=15s --timeout=3s --start-period=30s --retries=3 \
  CMD python -c "import os,urllib.request,sys; p=os.environ.get('PORT','8501'); sys.exit(0 if urllib.request.urlopen(f'http://127.0.0.1:{p}/_stcore/health', timeout=2).status == 200 else 1)"
# exec: Streamlit becomes PID 1 and receives SIGTERM directly on stop.
CMD ["sh", "-c", "exec streamlit run app/streamlit_app.py --server.port \"${PORT:-8501}\""]
