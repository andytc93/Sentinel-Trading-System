# Sentinel Trading Systems — PAPER TRADING ONLY.
#
# Slim Python base, non-root user, no secrets in any layer: every credential or
# path is supplied at run time through the environment (see .env.example).
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    SENTINEL_CONFIG_DIR=/app/config \
    SENTINEL_WEB_HOST=0.0.0.0 \
    SENTINEL_WEB_PORT=8010

WORKDIR /app

# Non-root runtime user. Fixed uid so a bind-mounted volume stays writable.
RUN groupadd --gid 10001 sentinel \
 && useradd --uid 10001 --gid 10001 --no-create-home --shell /usr/sbin/nologin sentinel

# Dependency layer first, so code edits do not re-resolve wheels.
COPY pyproject.toml README.md ./
COPY sentinel/ ./sentinel/
COPY config/ ./config/
RUN pip install --no-cache-dir --upgrade pip \
 && pip install --no-cache-dir ".[postgres]"

# Writable places (SQLite fallback + JSON logs) owned by the runtime user.
RUN mkdir -p /data /app/logs && chown -R 10001:10001 /data /app/logs

USER sentinel

EXPOSE 8010

# Read-only liveness check: /health only issues SELECTs.
HEALTHCHECK --interval=30s --timeout=6s --start-period=20s --retries=3 \
  CMD python -c "import urllib.request,sys;sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8010/health',timeout=5).status==200 else 1)"

# The dashboard is read-only; trading controls stay in `python -m sentinel.cli`.
CMD ["python", "-m", "sentinel.web"]
