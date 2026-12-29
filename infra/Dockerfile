# App image: one image, many processes (sigcup run / sigcup kill / mock server).
FROM python:3.12-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 UV_PROJECT_ENVIRONMENT=/opt/venv
RUN pip install --no-cache-dir uv==0.12.21
WORKDIR /app
COPY pyproject.toml uv.lock* ./
RUN uv sync --no-install-project --no-dev --frozen || uv sync --no-install-project --no-dev
COPY src ./src
COPY data ./data
# The app applies infra/sql/001_schema.sql on startup (storage.SCHEMA_PATH = /app/infra/sql).
COPY infra/sql ./infra/sql
ENV PATH="/opt/venv/bin:$PATH" PYTHONPATH=/app/src
ENTRYPOINT ["python", "-m", "sigcup.cli"]
CMD ["status"]
