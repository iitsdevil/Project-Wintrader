# Wintrader application image: API, scheduler, dashboard and one-off commands.
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    MLFLOW_DISABLE_AGENT_HINT=1

# libgomp: OpenMP runtime LightGBM links against
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY pyproject.toml README.md ./
COPY src ./src
# "serve" covers training, registry, monitoring, scheduling and the API. The research
# studies (GRU, GARCH, Optuna) are not installed: they are not needed in production.
RUN pip install ".[serve,dashboard]"
COPY configs ./configs
# Result tables of earlier studies: the Deflated Sharpe gate counts every variant ever
# tried, so these must travel with the image (they seed the results volume).
COPY results ./results

RUN useradd --create-home --uid 1000 wintrader \
    && mkdir -p /app/data /app/reports /app/results /app/mlartifacts /app/backups \
    && chown -R wintrader:wintrader /app
USER wintrader

EXPOSE 8000 8501
HEALTHCHECK --interval=60s --timeout=10s --start-period=30s --retries=3 \
    CMD curl -fsS http://localhost:8000/health || exit 1

ENTRYPOINT ["python", "-m", "wintrader"]
CMD ["serve"]
