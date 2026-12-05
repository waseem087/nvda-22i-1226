"""Replay listener and decision agent (contract v1/v2).

Each tick polls GET /v1/session and acts on the phase:
  WAITING  load warm-up history and make sure a verified model is available
  OPEN     for a new event: FETCH (identity-checked) -> archive raw snapshot -> VALIDATE ->
           DRIFT_CHECK -> PREDICT or ABSTAIN -> persist envelope -> SUBMIT (retries within deadline)
           -> drift alert may RETRAIN_REQUESTED (worker thread: TRAIN, QUALITY_CHECK, PROMOTE/REJECT)
  CLOSED   no new decision; identical retries may only recover a receipt
  FINISHED settle matured labels with the final bar, write a summary, keep delivering evidence
Evidence is delivered after the prediction work of each tick, never before it.

States reported by /agent/status: STARTING, WAITING, PROCESSING, SUBMITTED, PENDING_RETRY,
SUBMIT_FAILED, CLOSED, FINISHED, DEGRADED (central unreachable), AUTH_ERROR, ERROR.
"""
import json
import logging
import math
import threading
import time
from datetime import datetime
from pathlib import Path

import numpy as np

import drift
import metrics
import registry
from agent_trace import Recorder, utc_now
from central import ACCEPTED, AUTH, RETRY, classify
from history import canonical_hash, frame as to_frame, inspect
from pipeline import baseline_probability, features, predict, train_frame
from policy import POLICY, SCHEMA_VERSION, SYMBOL
from retrain import Retrainer

log = logging.getLogger("nvda.agent")


def parse_utc(text):
    if not text:
        return None
    try:
        return datetime.fromisoformat(str(text).replace("Z", "+00:00")).timestamp()
    except ValueError:
        return None


class Agent:
    def __init__(self, cfg, client, store, policy=POLICY, sleep=None):
        self.cfg, self.client, self.store, self.policy = cfg, client, store, policy
        self.evidence = Path(cfg.evidence_path)
        self.recorder = Recorder(store, cfg.roll_no, cfg.session_id, central=client)
        self.retrainer = Retrainer(store, self.recorder, policy, self.evidence)
        self.stop_event = threading.Event()
        self.sleep = sleep or self.stop_event.wait
        self.skew = 0.0
        self.state = "STARTING"
        self.phase = None
        self.poll_seconds = cfg.poll_seconds
        self.evidence_deadline = None
        self.last_event_id = store.get("last_event_id")
        self.drift = store.get("alert_active")
        self.warmed = False

    # ---- time ------------------------------------------------------------
    def now(self):
        """Server time is authoritative: local clock corrected by the last Date header."""
        return time.time() + self.skew

    def _observe(self, reply):
        if reply.server_time is not None:
            self.skew = reply.server_time.timestamp() - time.time()

    # ---- main loop -------------------------------------------------------
    def tick(self):
        reply = self.client.session()
        self._observe(reply)
        if not reply.ok or not reply.body:
            self._central_error("session", reply)
            return reply.retry_after or self.poll_seconds
        session = reply.body
        if session.get("session_id") != self.cfg.session_id:
            self._set_state("ERROR", "session_id from server does not match SESSION_ID",
                            {"expected": self.cfg.session_id, "received": session.get("session_id")})
            return self.poll_seconds
        if session.get("poll_seconds"):
            self.poll_seconds = max(1.0, float(session["poll_seconds"]))
        self.evidence_deadline = parse_utc(session.get("evidence_deadline_utc")) or self.evidence_deadline
        self.phase = session.get("phase")
        event_id = session.get("event_id")
        if self.phase == "WAITING":
            self._waiting()
        elif self.phase == "OPEN" and event_id:
            row = self.store.prediction(event_id)
            if row is None:
                self._process(session)
            elif row["delivery"] == "pending":
                self._deliver(row, parse_utc(session.get("deadline_utc")))
            else:
                self.state = "SUBMITTED" if row["delivery"] == "accepted" else "SUBMIT_FAILED"
        elif self.phase == "CLOSED":
            self.state = "CLOSED"
        elif self.phase == "FINISHED":
            self._finished(session)
        for row in self.store.pending_predictions():
            if not (self.phase == "OPEN" and row["event_id"] == event_id):
                self._deliver(row, None, single=True)      # identical retry: recover receipt or learn 409
        self.recorder.deliver(self.evidence_deadline, now=self.now)
        metrics.pending.set(len(self.store.pending_predictions()))
        return self.poll_seconds

    def run_forever(self):
        metrics.agent_up.set(1)
        try:
            while not self.stop_event.is_set():
                try:
                    interval = self.tick()
                    metrics.last_poll.set_to_current_time()
                except Exception as error:
                    log.exception("agent tick failed")
                    self._set_state("ERROR", f"{type(error).__name__}: {error}", {})
                    interval = self.poll_seconds
                self.stop_event.wait(interval)
        finally:
            metrics.agent_up.set(0)

    def _set_state(self, state, message, details):
        if state != self.state and state in ("ERROR", "DEGRADED", "AUTH_ERROR"):
            self.recorder.record("ERROR", state, self.last_event_id, self._model_version(),
                                 {"message": message, **details})
        self.state = state

    def _central_error(self, what, reply):
        state = "AUTH_ERROR" if classify(reply) == AUTH else "DEGRADED"
        self._set_state(state, f"{what}: {reply.error}", {"http_status": reply.status})

    def _model_version(self):
        manifest = registry.load_active(self.evidence)[1]
        return manifest["model_version"] if manifest else None

    # ---- WAITING -----------------------------------------------------------
    def _waiting(self):
        self.state = "WAITING"
        if self.warmed:
            return
        reply = self.client.bars(self.cfg.bars_limit)
        self._observe(reply)
        if not reply.ok or not isinstance(reply.body, dict):
            return
        bars = reply.body.get("bars") or []
        report = inspect(bars, None, self.policy.feature_lookback)
        self.store.merge_bars(report["valid"], report["covered"], "warmup")
        self.recorder.record("VALIDATE", "FAILED" if report["invalid"] else "PASSED", None, self._model_version(), {
            "phase": "WAITING", "rows": len(bars), "valid_rows": len(report["valid"]),
            "invalid_rows": report["invalid"][:20], "data_sha256": canonical_hash(bars)})
        self.warmed = True
        model, _ = registry.load_active(self.evidence)
        frame = to_frame(self.store.history())
        if model is None and len(frame) > self.policy.min_retrain_rows:
            try:
                manifest = train_frame(frame, self.evidence, source="replay warm-up", reason="warm-up training")
                self.recorder.record("TRAIN", "COMPLETED", None, manifest["model_version"], {
                    "source": "warm-up history", "rows": len(frame), "trained_through": manifest["trained_through"],
                    "method": manifest["method"], "data_version": manifest["dataset_sha256"],
                    "mlflow_run_id": manifest["mlflow_run_id"]})
            except Exception as error:
                self.recorder.record("ERROR", "WARMUP_TRAIN_FAILED", None, None, {"error": str(error)})
        metrics.model_ready.set(1 if registry.load_active(self.evidence)[0] else 0)

    # ---- OPEN: one decision per event ---------------------------------------
    def _fetch(self, session, deadline):
        for attempt in range(1, 6):
            reply = self.client.bars(self.cfg.bars_limit)
            self._observe(reply)
            body = reply.body or {}
            identity = {k: body.get(k) for k in ("session_id", "event_id", "as_of")}
            expected = {k: session.get(k) for k in ("session_id", "event_id", "as_of")}
            if reply.ok and identity == expected and isinstance(body.get("bars"), list):
                self.recorder.record("FETCH", "OK", session["event_id"], None,
                                     {"attempt": attempt, "rows": len(body["bars"]), "http_status": reply.status})
                return body, reply.raw
            outcome = "MISMATCH" if reply.ok else "HTTP_ERROR"
            self.recorder.record("FETCH", outcome, session["event_id"], None, {
                "attempt": attempt, "http_status": reply.status, "error": reply.error,
                "expected": expected, "received": identity})
            if outcome == "MISMATCH":
                again = self.client.session()
                if again.ok and again.body and again.body.get("event_id") != session["event_id"]:
                    return "moved", None         # the event changed: the next tick handles the new one
            wait = reply.retry_after if reply.retry_after is not None else min(0.5 * 2 ** (attempt - 1), 4)
            if deadline is not None and self.now() + wait >= deadline - 5:
                break
            self.sleep(wait)
        return None, None

    def _process(self, session):
        started = time.perf_counter()
        event_id, as_of, target = session["event_id"], session.get("as_of"), session.get("next_session")
        deadline = parse_utc(session.get("deadline_utc"))
        self.state = "PROCESSING"
        self.last_event_id = event_id
        self.store.put("last_event_id", event_id)
        snapshot, raw = self._fetch(session, deadline)
        if snapshot == "moved":
            return
        model, manifest = registry.load_active(self.evidence)
        metrics.model_ready.set(1 if model else 0)
        version = manifest["model_version"] if manifest else None
        data_hash, report = None, None
        if snapshot is not None:
            bars = snapshot["bars"]
            path = self.store.archive_snapshot(self.cfg.session_id, event_id, raw)
            data_hash = canonical_hash(bars)
            report = inspect(bars, as_of, self.policy.feature_lookback)
            self.store.merge_bars(report["valid"], report["covered"], event_id)
            if report["invalid"]:
                metrics.validation_failures.inc()
            self.recorder.record("VALIDATE", "PASSED" if not report["invalid"] else "FAILED", event_id, version, {
                "rows": len(bars), "valid_rows": len(report["valid"]), "invalid_count": len(report["invalid"]),
                "invalid_rows": report["invalid"][:20], "safe_to_predict": report["safe"],
                "unsafe_reason": report["reason"], "feature_lookback": self.policy.feature_lookback,
                "snapshot_path": path, "data_sha256": data_hash})
        frame = to_frame(self.store.history(through=as_of))
        self._mature(frame)
        recent = features(frame).tail(self.policy.drift_window) if len(frame) else frame
        drift_status, drift_details = drift.check(model.get("profile") if model else None, recent,
                                                  self.store.matured(self.policy.brier_window), self.policy)
        drift_flag = drift_status == "DETECTED"
        drift_id = self.recorder.record("DRIFT_CHECK", drift_status, event_id, version, drift_details)
        metrics.drift_detected.set(1 if drift_flag else 0)
        self.drift = drift_flag

        p_up = base = None
        reason, why = None, None
        if snapshot is None:
            reason, why = "INVALID_DATA", "no identity-verified snapshot before the deadline"
        elif data_hash is None or not report["safe"]:
            reason, why = "INVALID_DATA", report["reason"] or "snapshot could not be canonically serialised"
        elif model is None:
            reason, why = "MODEL_UNAVAILABLE", "no model passed the hash check"
        elif str(manifest.get("trained_through")) > str(as_of):
            reason, why = "MODEL_UNAVAILABLE", "model training cutoff is after as_of"
        elif len(frame) < self.policy.min_history:
            reason, why = "INSUFFICIENT_DATA", f"{len(frame)} valid rows, need {self.policy.min_history}"
        else:
            try:
                p_up = float(predict(model, frame))
                base = float(baseline_probability(frame))
                if not math.isfinite(p_up):
                    raise ValueError("non-finite probability")
                p_up = round(min(max(p_up, self.policy.prob_floor), self.policy.prob_ceil), 6)
            except Exception as error:
                p_up, reason, why = None, "MODEL_UNAVAILABLE", f"prediction failed: {error}"
        predicted = reason is None
        payload = {
            "schema_version": SCHEMA_VERSION, "roll_no": self.cfg.roll_no, "session_id": self.cfg.session_id,
            "event_id": event_id, "symbol": SYMBOL, "as_of": as_of, "target_date": target,
            "status": "PREDICTED" if predicted else "ABSTAINED",
            "direction": ("UP" if p_up > 0.5 else "DOWN") if predicted else None,
            "probability_up": p_up, "model_version": version,
            "model_sha256": manifest["model_sha256"] if manifest else None,
            "trained_through": str(manifest["trained_through"]) if manifest else None,
            "data_sha256": data_hash, "drift_detected": drift_flag, "reason_code": "OK" if predicted else reason}
        row = self.store.insert_prediction(event_id, self.cfg.session_id, as_of, target, payload, p_up, base)
        if predicted:
            self.recorder.record("PREDICT", "PREDICTED", event_id, version, {
                "probability_up": p_up, "direction": payload["direction"], "baseline_probability": base,
                "rows": len(frame), "method": model["method"], "drift_detected": drift_flag})
        else:
            self.recorder.record("ABSTAIN", reason, event_id, version, {"reason": why, "drift_detected": drift_flag})
        self._deliver(row, deadline)
        metrics.latency.observe(time.perf_counter() - started)
        self._alert(event_id, drift_flag, drift_id, drift_details, frame, version)
        self.retrainer.poll(event_id, frame, version)

    def _deliver(self, row, deadline, single=False):
        payload = json.loads(row["payload"])
        event_id = row["event_id"]
        attempt = row["attempts"]
        if deadline is not None and self.now() >= deadline:
            single = True
        while True:
            attempt += 1
            reply = self.client.post_prediction(payload)
            self._observe(reply)
            kind = classify(reply)
            self.store.append_jsonl("predictions.jsonl", {
                "timestamp_utc": utc_now(), "roll_no": self.cfg.roll_no, "session_id": self.cfg.session_id,
                "event_id": event_id, "attempt_no": attempt, "payload": payload, "http_status": reply.status,
                "receipt": reply.receipt, "error": reply.error})
            self.store.prediction_attempted(event_id, reply.error)
            if kind == ACCEPTED:
                self.store.prediction_accepted(event_id, reply.receipt)
                metrics.predictions.labels(payload["status"]).inc()
                self.recorder.record("SUBMIT", "ACCEPTED", event_id, payload["model_version"], {
                    "receipt_id": reply.receipt["receipt_id"], "accepted_at": reply.receipt.get("accepted_at"),
                    "http_status": reply.status, "attempt_no": attempt, "status": payload["status"]})
                self.state = "SUBMITTED"
                return True
            metrics.submission_failures.inc()
            if kind == RETRY:
                wait = reply.retry_after if reply.retry_after is not None else min(0.5 * 2 ** (attempt - 1), 8)
                if single or deadline is None or self.now() + wait >= deadline:
                    self.state = "PENDING_RETRY"
                    return False
                self.sleep(wait)
                continue
            self.store.prediction_failed(event_id, f"{kind}: {reply.error}")
            self.recorder.record("SUBMIT", f"FAILED_{kind.upper()}", event_id, payload["model_version"], {
                "http_status": reply.status, "error": reply.error, "attempt_no": attempt})
            self.recorder.record("ERROR", f"SUBMIT_{kind.upper()}", event_id, payload["model_version"], {
                "http_status": reply.status, "error": reply.error})
            self.state = "AUTH_ERROR" if kind == AUTH else "SUBMIT_FAILED"
            return False

    def _mature(self, frame):
        """Labels mature only when the next valid bar after as_of is visible."""
        if not len(frame):
            return
        index = {d: i for i, d in enumerate(frame.date)}
        closes = frame.close.to_numpy()
        for row in self.store.unmatured():
            i = index.get(row["as_of"])
            if i is not None and i + 1 < len(frame):
                self.store.set_outcome(row["event_id"], float(closes[i + 1] > closes[i]))

    def _alert(self, event_id, flag, drift_id, details, frame, version):
        """Every NEW actionable alert requests retraining; a persisting alert re-arms after N events."""
        active = self.store.get("alert_active", False)
        since = self.store.get("events_since_request", 0)
        if flag and (not active or since >= self.policy.rearm_events):
            self.retrainer.request(event_id, drift_id, details.get("reasons", []), frame, version)
            since = 0
        elif flag:
            since += 1
        self.store.put("alert_active", flag)
        self.store.put("events_since_request", since)

    # ---- FINISHED ------------------------------------------------------------
    def _finished(self, session):
        self.state = "FINISHED"
        if self.store.get("settled"):
            return
        reply = self.client.bars(self.cfg.bars_limit)
        self._observe(reply)
        if not reply.ok or not isinstance(reply.body, dict):
            return
        bars = reply.body.get("bars") or []
        report = inspect(bars, session.get("as_of"), self.policy.feature_lookback)
        self.store.merge_bars(report["valid"], report["covered"], "final")
        self._mature(to_frame(self.store.history()))
        summary = self.summary()
        (self.evidence / "replay_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
        self.recorder.record("VALIDATE", "FINAL_SETTLED", None, self._model_version(), summary)
        self.store.put("settled", True)

    def summary(self):
        rows = self.store._all("SELECT status, delivery, p_up, baseline_p, outcome FROM predictions")
        matured = [r for r in rows if r["status"] == "PREDICTED" and r["outcome"] is not None]
        out = {"events": len(rows), "accepted": sum(r["delivery"] == "accepted" for r in rows),
               "predicted": sum(r["status"] == "PREDICTED" for r in rows),
               "abstained": sum(r["status"] == "ABSTAINED" for r in rows), "matured": len(matured),
               "coverage": round(sum(r["status"] == "PREDICTED" for r in rows) / len(rows), 4) if rows else None}
        if matured:
            y = np.array([r["outcome"] for r in matured])
            p = np.array([r["p_up"] for r in matured])
            b = np.array([r["baseline_p"] for r in matured])
            out.update(brier=round(float(np.mean((p - y) ** 2)), 5),
                       baseline_brier=round(float(np.mean((b - y) ** 2)), 5),
                       accuracy=round(float(np.mean((p > .5) == y)), 4))
            if 0 < y.sum() < len(y):
                tpr = float(np.mean(p[y == 1] > .5))
                tnr = float(np.mean(p[y == 0] <= .5))
                out["balanced_accuracy"] = round((tpr + tnr) / 2, 4)
        return out

    def status(self):
        return {"roll_no": self.cfg.roll_no, "last_event_id": self.last_event_id, "state": self.state,
                "last_action": self.recorder.last_action, "model_version": self._model_version(),
                "drift_detected": self.drift, "last_receipt_id": self.store.last_receipt_id(),
                "phase": self.phase, "pending_predictions": len(self.store.pending_predictions()),
                "evidence_delivery": self.store.evidence_counts(), "retraining": self.retrainer.running()}
