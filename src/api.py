"""Inspection API. In replay mode it also hosts the agent loop in a background thread."""
import logging
import os
import threading
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Response
from prometheus_client import generate_latest

import metrics
import registry
from config import Config
from store import Store

logging.basicConfig(level=os.environ.get("LOG_LEVEL", "INFO"),
                    format="%(asctime)s %(levelname)s %(name)s %(message)s")

CONFIG = Config.from_env()
runtime = {"agent": None, "thread": None}


def evidence():
    return Path(os.environ.get("EVIDENCE_PATH", CONFIG.evidence_path))


def model_version():
    _, manifest = registry.load_active(evidence())
    version = manifest["model_version"] if manifest else None
    metrics.model_ready.set(1 if version else 0)
    return version


@asynccontextmanager
async def lifespan(_app):
    if CONFIG.data_mode == "replay":
        from agent import Agent
        from market import MarketClient
        client = MarketClient(CONFIG.market_api_url, CONFIG.market_api_token, CONFIG.session_id,
                              CONFIG.bars_limit)
        agent = Agent(CONFIG, client, Store(CONFIG.evidence_path))
        thread = threading.Thread(target=agent.run_forever, name="agent", daemon=True)
        runtime.update(agent=agent, thread=thread)
        thread.start()
    yield
    if runtime["agent"]:
        runtime["agent"].stop_event.set()
        runtime["thread"].join(timeout=30)


app = FastAPI(lifespan=lifespan)


@app.get("/health")
def health():
    return {"status": "ok", "roll_no": os.environ.get("ROLL_NO"), "mode": CONFIG.data_mode}


@app.get("/ready")
def ready(response: Response):
    version = model_version()
    agent_ok = CONFIG.data_mode == "offline" or bool(runtime["thread"] and runtime["thread"].is_alive())
    if version is None or not agent_ok:
        response.status_code = 503
    return {"ready": version is not None and agent_ok, "model_version": version, "agent_running": agent_ok}


@app.get("/prediction/latest")
def latest():
    if runtime["agent"]:
        row = runtime["agent"].store.latest()
    else:
        store = Store.open_existing(evidence())
        row = store.latest() if store else None
        if store:
            store.close()
    if row is None:
        raise HTTPException(404, "No replay attempt recorded")
    keys = ("event_id", "as_of", "status", "p_up", "model_version", "delivery", "receipt_id", "attempts",
            "last_error", "outcome")
    return {key: row[key] for key in keys}


@app.get("/agent/status")
def status():
    if runtime["agent"]:
        return runtime["agent"].status()
    return {"roll_no": os.environ.get("ROLL_NO"), "last_event_id": None, "state": "OFFLINE",
            "last_action": None, "model_version": model_version(),
            "drift_detected": None, "last_receipt_id": None}


@app.get("/metrics")
def metrics_endpoint():
    model_version()
    return Response(generate_latest(metrics.registry), media_type="text/plain; version=0.0.4")
