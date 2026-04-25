# ── Stage 1: dependency builder ───────────────────────────────────────────────
# Separate build stage keeps the final image lean and avoids shipping compilers.
FROM python:3.12-slim AS builder

WORKDIR /build
COPY requirements.txt .

# Install into a prefix directory so Stage 2 can copy without pip
RUN pip install --no-cache-dir --prefix=/install -r requirements.txt


# ── Stage 2: runtime image ────────────────────────────────────────────────────
FROM python:3.12-slim AS runtime

# Security: run as non-root user — Cloud Run supports this natively
RUN useradd --no-create-home --shell /bin/false appuser

WORKDIR /app

# Copy installed packages from builder stage
COPY --from=builder /install /usr/local

# Copy application source
COPY --chown=appuser:appuser . .

USER appuser

ENV PORT=8080
ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

EXPOSE 8080

# Gunicorn with Uvicorn workers — better signal handling than plain uvicorn in containers
CMD ["python", "-m", "uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8080", "--workers", "2", "--loop", "uvloop"]
