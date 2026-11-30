# ─── FedForensic Dockerfile ───────────────────────────────────────────────────
# Multi-stage build — keeps the final image lean by not including build deps.
# Runs the unified FastAPI + SOC Dashboard on port 8000.
#
# Build:  docker build -t fedforensic .
# Run:    docker run -p 8000:8000 fedforensic

# ── Stage 1: builder — installs all Python deps ────────────────────────────
FROM python:3.11-slim AS builder

# libpcap-dev  → scapy PCAP capture
# gcc          → native extensions (XGBoost, numpy)
# libgomp1     → OpenMP for scikit-learn Random Forest parallelism
RUN apt-get update && apt-get install -y --no-install-recommends \
        libpcap-dev \
        gcc \
        libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /build
COPY requirements.txt .
RUN pip install --no-cache-dir --prefix=/install -r requirements.txt


# ── Stage 2: runtime — lean image with only what's needed ──────────────────
FROM python:3.11-slim AS runtime

# Runtime-only system libraries (no gcc/dev headers)
RUN apt-get update && apt-get install -y --no-install-recommends \
        libpcap0.8 \
        libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Copy installed Python packages from builder
COPY --from=builder /install /usr/local

WORKDIR /app

# Copy project source (data/raw/ excluded via .dockerignore)
COPY src/           ./src/
COPY dashboard/     ./dashboard/
COPY models/        ./models/
COPY data/processed/ ./data/processed/
COPY requirements.txt generate_test_csv.py generate_report.py ./

# Non-root user for security
RUN useradd --create-home appuser
USER appuser

# Health check — hits the FastAPI health endpoint
HEALTHCHECK --interval=30s --timeout=10s --start-period=15s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/api/health')" || exit 1

EXPOSE 8000

# Default: run the unified FastAPI SOC dashboard
CMD ["uvicorn", "dashboard.server:app", "--host", "0.0.0.0", "--port", "8000"]
