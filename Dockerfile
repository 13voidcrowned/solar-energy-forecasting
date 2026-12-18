FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    SOLAR_ARTIFACTS_DIR=/app/artifacts/latest

WORKDIR /app

COPY pyproject.toml requirements.txt README.md ./
COPY src ./src

RUN pip install --upgrade pip && \
    pip install -e ".[api,dashboard]"

EXPOSE 8000 8501

CMD ["solar-forecast", "serve", "--host", "0.0.0.0", "--port", "8000"]
