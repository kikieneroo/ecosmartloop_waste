# ==============================================================
# 🏗️ Stage 1 — Build and Install Dependencies
# ==============================================================
FROM python:3.11-slim AS builder

# Prevent Python from writing .pyc files and use unbuffered stdout
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    DEBIAN_FRONTEND=noninteractive \
    PIP_NO_CACHE_DIR=1

# Install only necessary build dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    curl \
    git \
    ffmpeg \
    libglib2.0-0 \
    libsm6 \
    libxrender1 \
    libxext6 && \
    rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Copy requirements first to leverage Docker layer caching
COPY requirements.txt .

# Upgrade pip & install dependencies in build stage
RUN pip install --upgrade pip && \
    pip install --no-cache-dir tensorflow==2.16.1 keras==3.11.3 && \
    pip install --no-cache-dir -r requirements.txt


# ==============================================================
# 🧩 Stage 2 — Runtime Image (Lightweight)
# ==============================================================
FROM python:3.11-slim AS runtime

# Environment configuration for runtime
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

# Install only minimal runtime dependencies (no compilers)
RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg \
    libglib2.0-0 \
    libsm6 \
    libxrender1 \
    libxext6 && \
    rm -rf /var/lib/apt/lists/*

# Set working directory
WORKDIR /app

# Copy installed Python packages from builder stage
COPY --from=builder /usr/local/lib/python3.11 /usr/local/lib/python3.11
COPY --from=builder /usr/local/bin /usr/local/bin

# Copy only essential app files (ignore large /data etc. via .dockerignore)
COPY api ./api
COPY models/transfer_4bin/transfer_model.keras ./models/transfer_4bin/transfer_model.keras
COPY models/transfer_4bin/labels.json ./models/transfer_4bin/labels.json
COPY requirements.txt .

# Create a non-root user and give ownership of /app
RUN useradd -m appuser && \
    mkdir -p /app/logs && chown -R appuser:appuser /app

USER appuser

# Expose FastAPI port
EXPOSE 8000

# Health check endpoint for ECS (adjust as needed)
HEALTHCHECK --interval=30s --timeout=5s --retries=3 CMD curl -f http://localhost:8000/health || exit 1

# ==============================================================
# 🚀 Stage 3 — Start FastAPI with Uvicorn
# ==============================================================
CMD ["uvicorn", "api.app:app", "--host", "0.0.0.0", "--port", "8000"]
