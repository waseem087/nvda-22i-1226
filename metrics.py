"""Prometheus metrics shared by the API and the agent."""
from prometheus_client import CollectorRegistry, Counter, Gauge, Histogram

registry = CollectorRegistry()

predictions = Counter("nvda_predictions_total", "Accepted predictions", ["status"], registry=registry)
for _state in ("PREDICTED", "ABSTAINED"):
    predictions.labels(_state)
validation_failures = Counter("nvda_data_validation_failures_total", "Validation failures", registry=registry)
drift_detected = Gauge("nvda_drift_detected", "Detected drift", registry=registry)
retrains = Counter("nvda_model_retrains_total", "Retrain outcomes", ["outcome"], registry=registry)
for _outcome in ("promoted", "rejected", "failed"):
    retrains.labels(_outcome)
latency = Histogram("nvda_prediction_latency_seconds", "Processing time", registry=registry)
submission_failures = Counter("nvda_submission_failures_total", "Submission failures", registry=registry)
pending = Gauge("nvda_pending_submissions", "Decisions written but not yet acknowledged", registry=registry)
model_ready = Gauge("nvda_model_ready", "1 when a verified model is loaded", registry=registry)
agent_up = Gauge("nvda_agent_running", "1 while the replay loop is alive", registry=registry)
last_poll = Gauge("nvda_last_poll_timestamp_seconds", "Unix time of the last successful poll", registry=registry)
