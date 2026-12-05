"""Unattended replay loop: poll, decide, write ahead, submit, monitor, retrain."""
import hashlib
import json
import logging
import math
import threading
import time

import pandas as pd

import drift
import lineage
import metrics
import registry
from market import SubmitError
from pipeline import (MIN_HISTORY, baseline_probability, build_model, challenge, features, predict,
                      validate)
from store import idempotency_key

log = logging.getLogger("nvda.agent")
MAX_BACKOFF = 300


def build_payload(cfg, event_id, as_of, status, p_up, model_version, reason):
    return {"roll_no": cfg.roll_no, "session_id": cfg.session_id, "event_id": event_id, "as_of": as_of,
            "status": status, "p_up": p_up, "model_version": model_version, "reason": reason}


class Agent:
    def __init__(self, cfg, client, store):
        self.cfg, self.client, self.store = cfg, client, store
        self.state = "STARTING"
        self.last_event_id = None
        self.last_action = None
        self.drift = None
        self.drift_detail = None
        self.stop_event = threading.Event()
        latest = store.latest()
        if latest:
            self.last_event_id = latest["event_id"]
            self.last_action = latest["status"]

    # ---- delivery -------------------------------------------------------
    def deliver(self, row):
        try:
            receipt = self.client.submit(json.loads(row["payload"]), row["idempotency_key"])
        except SubmitError as error:
            metrics.submission_failures.inc()
            self.store.mark_failed(row["event_id"], str(error), permanent=not error.retryable)
            self.store.log("submit_failed", event_id=row["event_id"], error=str(error), retryable=error.retryable,
                           attempt=row["attempts"] + 1)
            log.warning("submit %s failed: %s", row["event_id"], error)
            return False
        self.store.mark_submitted(row["event_id"], receipt)
        metrics.predictions.labels(row["status"]).inc()
        self.store.log("submitted", event_id=row["event_id"], receipt_id=receipt, status=row["status"],
                       attempt=row["attempts"] + 1)
        return True

    def flush(self):
        now = time.time()
        for row in self.store.pending():
            wait = min(2 ** row["attempts"], MAX_BACKOFF) if row["attempts"] else 0
            if now - row["updated_at"] >= wait:
                self.deliver(row)
        metrics.pending.set(len(self.store.pending()))

    # ---- decision -------------------------------------------------------
    def step(self):
        self.flush()
        try:
            snapshot = self.client.latest()
        except Exception as error:
            self.state = "DEGRADED"
            log.warning("poll failed: %s", error)
            return
        metrics.last_poll.set_to_current_time()
        if snapshot.get("done"):
            if self.state != "DONE":
                self.store.log("session_done", last_event_id=self.last_event_id)
            self.state = "DONE"
            return
        event_id = str(snapshot.get("event_id"))
        if not snapshot.get("event_id") or self.store.get(event_id):
            self.state = "WAITING"
            return
        started = time.perf_counter()
        bars, reason = None, None
        try:
            bars = validate(pd.DataFrame(snapshot.get("bars") or []))
        except Exception as error:
            metrics.validation_failures.inc()
            reason = f"validation: {error}"
            self.store.log("validation_failed", event_id=event_id, error=str(error))
        model, manifest = registry.load_active(self.cfg.evidence_path)
        metrics.model_ready.set(1 if model else 0)
        if bars is not None:
            self.mature(bars)
        status, p_up, base = "ABSTAINED", None, None
        if bars is not None and model is None:
            reason = "no verified model"
        elif bars is not None and len(bars) < MIN_HISTORY:
            reason = f"only {len(bars)} bars, need {MIN_HISTORY}"
        elif bars is not None:
            try:
                p_up = predict(model, bars)
                base = baseline_probability(bars)
                if not math.isfinite(p_up):
                    raise ValueError("non-finite probability")
                p_up = round(min(max(p_up, 0.01), 0.99), 6)
                status, reason = "PREDICTED", None
            except Exception as error:
                p_up, reason = None, f"prediction error: {error}"
        as_of = str(bars.date.iloc[-1]) if bars is not None else self._raw_date(snapshot)
        version = manifest["model_version"] if manifest else None
        payload = build_payload(self.cfg, event_id, as_of, status, p_up, version, reason)
        key = idempotency_key(self.cfg.roll_no, self.cfg.session_id, event_id)
        row = self.store.record(event_id, as_of, key, status, p_up, base, version, payload)
        self.store.log("decided", **payload)
        self.deliver(row)
        metrics.latency.observe(time.perf_counter() - started)
        metrics.pending.set(len(self.store.pending()))
        self.last_event_id, self.last_action, self.state = event_id, status, "RUNNING"
        if bars is not None and model is not None:
            self.monitor(bars, model, manifest)

    @staticmethod
    def _raw_date(snapshot):
        try:
            return str(snapshot["bars"][-1]["date"])
        except Exception:
            return "unknown"

    def mature(self, bars):
        position = {date: i for i, date in enumerate(bars.date.astype(str))}
        closes = bars.close.to_numpy()
        for row in self.store.unmatured():
            i = position.get(row["as_of"])
            if i is not None and i + 1 < len(bars):
                self.store.set_outcome(row["event_id"], float(closes[i + 1] > closes[i]))

    # ---- monitoring and retraining --------------------------------------
    def monitor(self, bars, model, manifest):
        flag, detail = drift.check(model.get("profile"), features(bars).tail(self.cfg.drift_window),
                                   self.store.matured(self.cfg.brier_window), self.cfg)
        if flag != self.drift:
            self.store.log("drift_state", as_of=str(bars.date.iloc[-1]), drift=flag, detail=detail)
        self.drift, self.drift_detail = flag, detail
        metrics.drift_detected.set(1 if flag else 0)
        if flag and self._cooled_down(bars):
            self.retrain(bars, model, manifest, ",".join(detail["reasons"]))

    def _cooled_down(self, bars):
        last = self.store.last_retrain()
        if not last:
            return True
        dates = list(bars.date.astype(str))
        if last["as_of"] not in dates:
            return True
        return len(dates) - 1 - dates.index(last["as_of"]) >= self.cfg.retrain_cooldown

    def retrain(self, bars, model, manifest, reason):
        as_of = str(bars.date.iloc[-1])
        incumbent = manifest["model_version"]
        outcome, candidate, detail = "failed", None, {}
        try:
            with lineage.run(f"retrain-{as_of}") as tracked:
                promote, method, detail = challenge(bars, model, self.cfg.eval_window, self.cfg.promotion_margin)
                tracked.params({"reason": reason, "incumbent": incumbent, "candidate_method": method,
                                "as_of": as_of})
                tracked.metrics({k: v for k, v in detail.items() if k.endswith("_brier")})
                outcome = "promoted" if promote else "rejected"
                tracked.tags({"outcome": outcome})
                if promote:
                    data = bars.to_csv(index=False).encode()
                    new = registry.save_model(self.cfg.evidence_path, build_model(bars, method), {
                        "trained_through": as_of, "method": method,
                        "dataset_sha256": hashlib.sha256(data).hexdigest(),
                        "source_sha256": None, "source": f"replay:{self.cfg.session_id}",
                        "dvc_revision": None, "mlflow_run_id": tracked.run_id,
                        "previous_version": incumbent, "promoted_reason": reason, "metrics": detail,
                    })
                    candidate = new["model_version"]
        except Exception as error:
            detail = {**detail, "error": str(error)}
            log.exception("retrain failed")
        metrics.retrains.labels(outcome).inc()
        self.store.record_retrain(as_of, outcome, reason, incumbent, candidate, detail)
        self.store.log("retrain", as_of=as_of, outcome=outcome, reason=reason, incumbent=incumbent,
                       candidate=candidate, detail=detail)
        self.last_action = f"RETRAIN_{outcome.upper()}"
        return outcome

    # ---- lifecycle ------------------------------------------------------
    def run_forever(self):
        metrics.agent_up.set(1)
        try:
            while not self.stop_event.is_set():
                try:
                    self.step()
                except Exception:
                    self.state = "ERROR"
                    log.exception("agent step failed")
                self.stop_event.wait(self.cfg.poll_seconds)
        finally:
            metrics.agent_up.set(0)

    def status(self):
        return {"roll_no": self.cfg.roll_no, "last_event_id": self.last_event_id, "state": self.state,
                "last_action": self.last_action,
                "model_version": (registry.load_active(self.cfg.evidence_path)[1] or {}).get("model_version"),
                "drift_detected": self.drift, "last_receipt_id": self.store.last_receipt(),
                "pending_submissions": len(self.store.pending()), "drift_detail": self.drift_detail}
