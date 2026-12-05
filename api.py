"""Local inspection API for the offline checkpoint."""
import hashlib
import json
import os
from pathlib import Path

import joblib
from fastapi import FastAPI, HTTPException, Response
from prometheus_client import CollectorRegistry, Counter, Gauge, Histogram, generate_latest

if os.environ.get("DATA_MODE", "offline") != "offline":
    raise RuntimeError("This checkpoint supports offline mode only")

app = FastAPI()
registry = CollectorRegistry()
accepted = Counter("nvda_predictions_total", "Accepted predictions", ["status"], registry=registry)
for state in ("PREDICTED", "ABSTAINED"):
    accepted.labels(state)
Counter("nvda_data_validation_failures_total", "Validation failures", registry=registry)
Gauge("nvda_drift_detected", "Detected drift", registry=registry)
retrains = Counter("nvda_model_retrains_total", "Retrain outcomes", ["outcome"], registry=registry)
for outcome in ("promoted", "rejected", "failed"):
    retrains.labels(outcome)
Histogram("nvda_prediction_latency_seconds", "Processing time", registry=registry)
Counter("nvda_submission_failures_total", "Submission failures", registry=registry)


def model_version():
    directory = Path(os.environ.get("EVIDENCE_PATH", "evidence"))
    try:
        manifest = json.loads((directory / "model_manifest.json").read_text())
        path = directory / manifest["model_path"]
        if hashlib.sha256(path.read_bytes()).hexdigest() == manifest["model_sha256"]:
            joblib.load(path)
            return manifest["model_version"]
    except Exception:
        return None
    return None


@app.get("/health")
def health():
    return {"status": "ok", "roll_no": os.environ.get("ROLL_NO")}


@app.get("/ready")
def ready(response: Response):
    version = model_version()
    if version is None:
        response.status_code = 503
    return {"ready": version is not None, "model_version": version}


@app.get("/prediction/latest")
def latest():
    raise HTTPException(404, "No replay attempt recorded")


@app.get("/agent/status")
def status():
    return {"roll_no": os.environ.get("ROLL_NO"), "last_event_id": None, "state": "OFFLINE",
            "last_action": None, "model_version": model_version(),
            "drift_detected": None, "last_receipt_id": None}


@app.get("/metrics")
def metrics():
    return Response(generate_latest(registry), media_type="text/plain; version=0.0.4")
