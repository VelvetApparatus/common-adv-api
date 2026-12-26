FROM python:3.13-slim-bookworm
RUN pip install --no-cache-dir uv==0.12.21 && useradd --create-home --uid 10001 researcher
WORKDIR /app
ENV PATH="/app/.venv/bin:$PATH" PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
COPY pyproject.toml uv.lock ./
RUN uv sync --locked --no-dev --no-cache
COPY alembic.ini ./
COPY migrations/ migrations/
COPY demo/ demo/
COPY src/ src/
USER researcher
EXPOSE 8000
CMD ["sh", "-c", "alembic upgrade head && exec uvicorn src.main:app --host 0.0.0.0 --port 8000"]
