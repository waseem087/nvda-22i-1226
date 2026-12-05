"""Student-hosted inspection API (port 8000). In replay mode it also starts the listener.

Offline mode never contacts the central API. Replay mode refuses to start
without ROLL_NO, MARKET_API_URL, MARKET_API_TOKEN and SESSION_ID.
"""
import json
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
log = logging.getLogger("nvda.api")

CONFIG = Config.from_env()
runtime = {"agent": None, "thread": None}


def evidence():
    return Path(os.environ.get("EVIDENCE_PATH", CONFIG.evidence_path))


def model_version():
    _, manifest = registry.load_active(evidence())
    version = manifest["model_version"] if manifest else None
    metrics.model_ready.set(1 if version else 0)
    return version


def bootstrap_model():
    """Train from the development CSV when no verified model exists yet (both modes)."""
    if model_version():
        return
    candidates = [CONFIG.dataset_path, CONFIG.dataset_path.parent / "nvda_snapshot.csv",
                  CONFIG.dataset_path.parent / "all_stocks_5yr.csv"]
    dataset = next((path for path in candidates if path.exists()), None)
    if dataset is None:
        log.warning("no verified model and no dataset at %s", CONFIG.dataset_path)
        return
    from agent_trace import Recorder
    from pipeline import train
    log.info("no verified model; training from %s", dataset)
    store = Store(CONFIG.evidence_path)
    try:
        manifest = train(dataset, CONFIG.evidence_path)
        Recorder(store, CONFIG.roll_no, CONFIG.session_id or None).record(
            "TRAIN", "COMPLETED", None, manifest["model_version"], {
                "source": str(dataset), "trigger": "startup: no verified model",
                "trained_through": manifest["trained_through"], "method": manifest["method"],
                "data_version": manifest["dataset_sha256"], "dvc_revision": manifest["dvc_revision"],
                "mlflow_run_id": manifest["mlflow_run_id"]})
    except Exception:
        log.exception("startup training failed; replay will abstain with MODEL_UNAVAILABLE until a model exists")
    finally:
        store.close()
    model_version()


@asynccontextmanager
async def lifespan(_app):
    bootstrap_model()
    if CONFIG.data_mode == "replay":
        from agent import Agent
        from central import CentralClient
        client = CentralClient(CONFIG.market_api_url, CONFIG.market_api_token)
        agent = Agent(CONFIG, client, Store(CONFIG.evidence_path))
        thread = threading.Thread(target=agent.run_forever, name="agent", daemon=True)
        runtime.update(agent=agent, thread=thread)
        thread.start()
        log.info("replay listener started for session %s", CONFIG.session_id)
    yield
    if runtime["agent"]:
        runtime["agent"].stop_event.set()
        runtime["thread"].join(timeout=30)


app = FastAPI(lifespan=lifespan, title="NVDA Market Intelligence")


@app.get("/health")
def health():
    return {"status": "ok", "roll_no": os.environ.get("ROLL_NO") or CONFIG.roll_no or None,
            "mode": CONFIG.data_mode}


@app.get("/ready")
def ready(response: Response):
    version = model_version()
    agent_ok = CONFIG.data_mode == "offline" or bool(runtime["thread"] and runtime["thread"].is_alive())
    if version is None or not agent_ok:
        response.status_code = 503
    return {"ready": version is not None and agent_ok, "model_version": version, "mode": CONFIG.data_mode,
            "agent_running": agent_ok}


@app.get("/prediction/latest")
def latest():
    """The last attempted prediction envelope, exactly as sent (no secrets are ever in it)."""
    if runtime["agent"]:
        row = runtime["agent"].store.latest_prediction()
    else:
        store = Store.open_existing(evidence())
        row = store.latest_prediction() if store else None
        if store:
            store.close()
    if row is None or row["attempts"] == 0:
        raise HTTPException(404, "No prediction attempted yet")
    return json.loads(row["payload"])


@app.get("/agent/status")
def status():
    if runtime["agent"]:
        return runtime["agent"].status()
    return {"roll_no": os.environ.get("ROLL_NO") or CONFIG.roll_no or None, "last_event_id": None,
            "state": "OFFLINE", "last_action": None, "model_version": model_version(),
            "drift_detected": None, "last_receipt_id": None}


@app.get("/metrics")
def metrics_endpoint():
    model_version()
    return Response(generate_latest(metrics.registry), media_type="text/plain; version=0.0.4")
