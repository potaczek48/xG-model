FROM python:3.12-slim

COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /bin/

WORKDIR /app

RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*
#trzeba doinstalowac, bo docker na linuxie

# Kopiujemy najpierw zależności (lepszy cache warstw Dockera)
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev

# Kopiujemy kod aplikacji i wytrenowany model
COPY src/ ./src/
COPY models/ ./models/

EXPOSE 8000

CMD ["uv", "run", "uvicorn", "src.api.main:app", "--host", "0.0.0.0", "--port", "8000"]