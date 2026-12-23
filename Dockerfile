# Dockerfile — Lung Cancer Ensemble (Gradio UI + FastAPI) untuk Heroku Container Registry
FROM python:3.10-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PORT=7860 \
    REPORT_DIR=/app/reports \
    GRADIO_ANALYTICS_ENABLED=False

WORKDIR /app

# libgomp1 diperlukan scikit-learn (OpenMP); curl untuk healthcheck.
RUN apt-get update \
 && apt-get install -y --no-install-recommends libgomp1 curl \
 && rm -rf /var/lib/apt/lists/*

# Layer dependency dipisah agar cache build tidak invalid saat kode berubah.
COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

# Jalankan sebagai non-root (Heroku tidak mewajibkan, tapi lebih aman).
RUN useradd --create-home --uid 1000 appuser \
 && mkdir -p /app/reports \
 && chown -R appuser:appuser /app
USER appuser

EXPOSE 7860

HEALTHCHECK --interval=30s --timeout=5s --start-period=90s --retries=3 \
  CMD curl -fsS "http://127.0.0.1:${PORT}/api/health" || exit 1

# Heroku meng-inject $PORT saat runtime; shell form supaya variabel terbaca.
CMD ["sh", "-c", "exec uvicorn api:app --host 0.0.0.0 --port ${PORT:-7860} --workers 1 --timeout-keep-alive 75"]
