# ═══════════════════════════════════════════
#  Stage 1 — builder: install Python deps
# ═══════════════════════════════════════════
FROM python:3.11-slim AS builder

WORKDIR /build

# Install system build tools needed for some packages
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --upgrade pip \
    && pip install --no-cache-dir --prefix=/install -r requirements.txt


# ═══════════════════════════════════════════
#  Stage 2 — runtime: lean final image
# ═══════════════════════════════════════════
FROM python:3.11-slim AS runtime

WORKDIR /app

# Copy installed packages from builder
COPY --from=builder /install /usr/local

# Download NLP data at build time (no internet at runtime)
RUN python -m spacy download en_core_web_sm \
    && python -m textblob.download_corpora

# Copy application source
COPY app/ ./app/

# Volume for ChromaDB persistence
VOLUME ["/app/chroma_data"]

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    CHROMA_PERSIST_DIR=/app/chroma_data

EXPOSE 8000

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
