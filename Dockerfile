# ── Base Image ──────────────────────────────────────────────────────────────
FROM python:3.11-slim

# ── System Dependencies ──────────────────────────────────────────────────────
# libgomp1 is required by XGBoost for OpenMP multi-threading support.
# Without it, joblib.load() on XGBoost models raises a shared library error.
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# ── Working Directory ────────────────────────────────────────────────────────
WORKDIR /app

# ── Python Dependencies ──────────────────────────────────────────────────────
# Copy only requirements first to exploit Docker layer cache.
# This layer is only invalidated when requirements change, not when code changes.
COPY requirements.txt ./requirements.txt
RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir -r requirements.txt \
    && pip uninstall -y nvidia-nccl-cu12 || true

# ── Application Code ─────────────────────────────────────────────────────────
COPY app/ ./app/

# ── Model Artifacts ──────────────────────────────────────────────────────────
# models2/ contains the production-grade trained models (~1.4MB total).
COPY models2/ ./models2/

# ── Data Files ───────────────────────────────────────────────────────────────
COPY data/current_elo.parquet ./data/current_elo.parquet
COPY data/teams_all.json ./data/teams_all.json
COPY data/form/recent_form.parquet ./data/form/recent_form.parquet
# All season files needed for H2H history computation
COPY data/sportmonks/seasonal_processed/ ./data/sportmonks/seasonal_processed/

# ── Runtime Configuration ────────────────────────────────────────────────────
# Run as non-root user for security hardening.
RUN useradd --create-home --shell /bin/bash appuser
USER appuser

EXPOSE 8000

# ── Entrypoint ───────────────────────────────────────────────────────────────
# --workers 1 is intentional: multiple workers would each load 4 models into
# memory independently. For a single small model server, 1 worker + async is
# the right approach. Scale horizontally via docker-compose replicas instead.
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
