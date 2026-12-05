FROM python:3.12-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 MLFLOW_DISABLE_AGENT_HINT=1 PYTHONPATH=/app/src
WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends make && rm -rf /var/lib/apt/lists/*
COPY requirements.txt .
RUN python -m pip install --no-cache-dir -r requirements.txt
# Non-root; /evidence is created here so a fresh named volume inherits this owner.
RUN useradd --uid 10001 --create-home app && mkdir -p /evidence && chown app /evidence
COPY Makefile ./
COPY src ./src
COPY tests ./tests
USER app
EXPOSE 8000
HEALTHCHECK --interval=15s --timeout=3s --start-period=60s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=2)"
CMD ["python", "-m", "uvicorn", "--app-dir", "src", "api:app", "--host", "0.0.0.0", "--port", "8000"]
