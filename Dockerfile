# CampaignForge AI: API and Proof Desk (FastAPI, port 8000) and Streamlit (port 8501) in one image.
# Keys are never baked in: .env is excluded by .dockerignore; pass it at run time with --env-file.
#
#   docker build -t campaignforge .
#   docker run --rm --env-file .env -p 127.0.0.1:8000:8000 -v %cd%\outputs:/app/outputs campaignforge
#   (Streamlit: add  -p 127.0.0.1:8501:8501  and the streamlit command; docker-compose.yml runs both)
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /app

# Fonts: python:3.11-slim has none of banner.py FONT_CANDIDATES; DejaVuSans-Bold.ttf comes from
# fonts-dejavu-core (Pillow finds it under /usr/share/fonts). tzdata: TZ in docker-compose.yml.
RUN apt-get update \
    && apt-get install -y --no-install-recommends fonts-dejavu-core tzdata \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install -r requirements.txt

COPY campaignforge ./campaignforge
COPY ui ./ui
COPY data ./data

# Non-root user; it owns only outputs/ (runs, RAG index, brand memory, publish queues).
RUN useradd --create-home --uid 10001 app \
    && mkdir -p /app/outputs \
    && chown -R app:app /app/outputs
USER app

EXPOSE 8000 8501

HEALTHCHECK --interval=15s --timeout=5s --start-period=20s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health', timeout=4)" || exit 1

# One process on purpose: no --workers and no --reload. The API runs one job at a time and keeps its live
# progress in memory; at a start it marks the jobs of an earlier process as interrupted.
CMD ["python", "-m", "uvicorn", "ui.server:app", "--host", "0.0.0.0", "--port", "8000"]
