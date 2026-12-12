# One image for both processes: the API (default command) and the Temporal worker.
FROM python:3.12-slim-trixie AS build
COPY --from=ghcr.io/astral-sh/uv:0.13.15 /uv /bin/uv
# git is needed because tau2 is installed from its repository.
RUN apt-get update \
    && apt-get install -y --no-install-recommends git \
    && rm -rf /var/lib/apt/lists/*
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy UV_PYTHON_DOWNLOADS=never
WORKDIR /app

# Dependencies first, so code changes do not reinstall them.
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev --extra temporal --no-install-project

COPY src ./src
COPY scripts ./scripts
RUN uv sync --frozen --no-dev --extra temporal --no-editable
RUN TAU2_DATA_DIR=/app/data .venv/bin/python scripts/fetch_tau2_data.py

FROM python:3.12-slim-trixie
RUN useradd --create-home --uid 10001 agent \
    && install -d -o agent /var/lib/support-agent
WORKDIR /app
COPY --from=build /app/.venv ./.venv
COPY --from=build /app/data ./data
ENV PATH=/app/.venv/bin:$PATH \
    PYTHONUNBUFFERED=1 \
    TAU2_DATA_DIR=/app/data \
    API_DB_PATH=/var/lib/support-agent/threads.sqlite \
    PORT=8080
USER agent
EXPOSE 8080
# One worker only: conversation locks are in memory. Cloud Run sets PORT.
CMD ["sh", "-c", "exec uvicorn support_agent.api.app:app --host 0.0.0.0 --port ${PORT}"]
