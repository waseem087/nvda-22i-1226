"""Drift-triggered retraining with a fixed quality gate, run off the polling thread.

Every new actionable alert creates a request. A request with too few safe
labelled rows is recorded as BLOCKED and resumes automatically once enough data
has been seen. The gate (policy.py) compares candidate, incumbent and baseline
on the same past-only window; only a passing candidate is activated.
"""
import logging
import threading

import lineage
import metrics
import registry
from history import canonical_hash
from pipeline import build_model, challenge

log = logging.getLogger("nvda.retrain")
BASELINE_INCUMBENT = {"method": "baseline", "estimator": None, "profile": {}}


def data_version(frame):
    return canonical_hash(frame.assign(volume=frame.volume.astype(int)).to_dict(orient="records"))


class Retrainer:
    def __init__(self, store, recorder, policy, evidence_path):
        self.store, self.recorder, self.policy, self.evidence = store, recorder, policy, evidence_path
        self.thread = None

    def running(self):
        return self.thread is not None and self.thread.is_alive()

    def _sufficient(self, frame):
        return len(frame) - 1 >= self.policy.min_retrain_rows

    def _data_details(self, frame):
        return {"data_version": data_version(frame), "label_cutoff": str(frame.date.iloc[-1]) if len(frame) else None,
                "labelled_rows": max(len(frame) - 1, 0), "required_rows": self.policy.min_retrain_rows}

    def request(self, event_id, trigger_evidence_id, reasons, frame, model_version):
        state = "pending" if self._sufficient(frame) else "blocked"
        request_id = self.store.add_retrain_request(event_id, trigger_evidence_id, ",".join(reasons), state)
        self.recorder.record("RETRAIN_REQUESTED", "QUEUED" if state == "pending" else "BLOCKED_INSUFFICIENT_DATA",
                             event_id, model_version, {"request_id": request_id, "trigger_evidence_id":
                                                       trigger_evidence_id, "reasons": reasons,
                                                       **self._data_details(frame)})
        return request_id

    def poll(self, event_id, frame, model_version, wait=False):
        """Called after each processed event: unblock requests, start one worker if idle."""
        if self._sufficient(frame):
            for request in self.store.retrain_requests(["blocked"]):
                self.store.update_retrain(request["id"], "pending")
                self.recorder.record("RETRAIN_REQUESTED", "RESUMED", event_id, model_version, {
                    "request_id": request["id"], "trigger_evidence_id": request["trigger_evidence_id"],
                    "blocked_since_event": request["event_id"], **self._data_details(frame)})
        if self.running():
            return
        pending = self.store.retrain_requests(["pending"])
        if not pending:
            return
        current, rest = pending[-1], pending[:-1]
        for older in rest:          # one training run serves all queued alerts
            self.store.update_retrain(older["id"], "done", "coalesced", {"served_by_request": current["id"]})
        self.store.update_retrain(current["id"], "running")
        self.thread = threading.Thread(target=self.run, args=(current, frame.copy(), event_id),
                                       name="retrain", daemon=True)
        self.thread.start()
        if wait:
            self.thread.join()

    def run(self, request, frame, event_id):
        model, manifest = registry.load_active(self.evidence)
        incumbent = model or BASELINE_INCUMBENT
        old_version = manifest["model_version"] if manifest else None
        old_sha = manifest["model_sha256"] if manifest else None
        base = {"request_id": request["id"], "trigger_evidence_id": request["trigger_evidence_id"],
                **self._data_details(frame)}
        outcome, detail = "failed", {}
        try:
            with lineage.run(f"retrain-{event_id}") as tracked:
                tracked.params({**{k: v for k, v in base.items()}, "incumbent": old_version,
                                "eval_window": self.policy.eval_window, "margin": self.policy.promotion_margin})
                self.recorder.record("TRAIN", "STARTED", event_id, old_version,
                                     {**base, "mlflow_run_id": tracked.run_id})
                promote, method, detail = challenge(frame, incumbent, self.policy.eval_window,
                                                    self.policy.promotion_margin)
                tracked.metrics({k: v for k, v in detail.items() if k.endswith("_brier")})
                self.recorder.record("TRAIN", "COMPLETED", event_id, old_version, {
                    **base, "candidate_method": method, "candidate_label_cutoff": detail["candidate_trained_through"],
                    "inner_selection": detail["inner_selection"], "mlflow_run_id": tracked.run_id})
                gate = {"criteria": "candidate_brier < incumbent_brier - margin AND candidate_brier <= baseline_brier",
                        "margin": self.policy.promotion_margin, "window_start": detail["window_start"],
                        "window_end": detail["window_end"], "window_rows": detail["window_rows"],
                        "candidate_brier": detail["candidate_brier"], "incumbent_brier": detail["incumbent_brier"],
                        "baseline_brier": detail["baseline_brier"], "incumbent_version": old_version,
                        "incumbent_method": incumbent["method"], "passed": promote}
                self.recorder.record("QUALITY_CHECK", "PASS" if promote else "FAIL", event_id, old_version, gate)
                tracked.tags({"gate": "PASS" if promote else "FAIL"})
                if promote:
                    new = registry.save_model(self.evidence, build_model(frame, method), {
                        "trained_through": str(frame.date.iloc[-1]), "method": method,
                        "dataset_sha256": base["data_version"], "source_sha256": None, "source": "replay history",
                        "dvc_revision": None, "mlflow_run_id": tracked.run_id, "previous_version": old_version,
                        "promoted_reason": f"retrain request {request['id']}", "metrics": gate})
                    _, active = registry.load_active(self.evidence)
                    serving = bool(active) and active["model_sha256"] == new["model_sha256"]
                    tracked.artifact(self.evidence / registry.MANIFEST)
                    self.recorder.record("PROMOTE", "PROMOTED" if serving else "PROMOTE_UNVERIFIED", event_id,
                                         new["model_version"], {
                                             "old_version": old_version, "old_sha256": old_sha,
                                             "new_version": new["model_version"], "new_sha256": new["model_sha256"],
                                             "model_path": new["model_path"], "serving_verified": serving,
                                             "fallback_version": old_version, "mlflow_run_id": tracked.run_id})
                    outcome = "promoted"
                else:
                    self.recorder.record("REJECT", "REJECTED", event_id, old_version, {
                        "kept_version": old_version, "candidate_method": method,
                        "candidate_brier": detail["candidate_brier"], "incumbent_brier": detail["incumbent_brier"],
                        "baseline_brier": detail["baseline_brier"], "mlflow_run_id": tracked.run_id})
                    outcome = "rejected"
        except Exception as error:
            log.exception("retrain failed")
            detail = {**detail, "error": f"{type(error).__name__}: {error}"}
            self.recorder.record("TRAIN", "FAILED", event_id, old_version, {**base, "error": detail["error"]})
            self.recorder.record("ERROR", "RETRAIN_FAILED", event_id, old_version,
                                 {"request_id": request["id"], "error": detail["error"], "serving": old_version})
        metrics.retrains.labels(outcome).inc()
        self.store.update_retrain(request["id"], "done", outcome, detail)
        return outcome
