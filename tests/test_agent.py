"""Agent behaviour against the contract mock: identity, idempotence, retries, recovery,
malformed data, evidence delivery, drift-triggered retraining and the promotion gate."""
import json
import os
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import numpy as np
from fastapi.testclient import TestClient

import drift
import metrics
import registry
from agent import Agent
from agent_trace import Recorder
from central import CentralClient, Reply
from config import Config
from history import canonical_hash, frame as to_frame, inspect, row_problem
from mock_central import PREDICTION_KEYS, Central, create_app, synthetic_bars
from pipeline import build_model, challenge, evaluate, features, labels, predict_series, train
from policy import POLICY
from retrain import Retrainer
from store import Store

ROLL, TOKEN, SESSION = "22I-1226", "tok", "s1"
SHIFT, WARMUP = 780, 700


class ConstantModel:
    """A deliberately poor incumbent: always says 95% UP."""

    def predict_proba(self, x):
        return np.column_stack([np.full(len(x), .05), np.full(len(x), .95)])


class Flaky(CentralClient):
    """Client whose prediction POSTs misbehave a set number of times."""

    def __init__(self, *args, fail=0, status=503, lose_response=0, **kwargs):
        super().__init__(*args, **kwargs)
        self.fail, self.status, self.lose_response = fail, status, lose_response

    def post_prediction(self, payload):
        if self.fail:
            self.fail -= 1
            if self.status is None:
                return Reply(None, None, "transport: ReadTimeout")
            return Reply(self.status, {"error_code": "X", "message": "injected"}, "X: injected", retry_after=0)
        reply = super().post_prediction(payload)
        if self.lose_response:          # accepted by the server, but the response never arrives
            self.lose_response -= 1
            return Reply(None, None, "transport: response lost")
        return reply


def sample(name, **labels_):
    return metrics.registry.get_sample_value(name, labels_ or None) or 0.0


def jsonl(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines()] if Path(path).exists() else []


class Harness(unittest.TestCase):
    rows, events = 900, 150

    @classmethod
    def setUpClass(cls):
        cls.bars = synthetic_bars(rows=cls.rows, shift_at=SHIFT)
        cls.root = Path(tempfile.mkdtemp())
        source = cls.root / "nvda.csv"
        cls.bars.iloc[:WARMUP].to_csv(source, index=False)
        cls.trained = cls.root / "trained"
        cls.manifest = train(source, cls.trained)

    def setUp(self):
        self.evidence = Path(tempfile.mkdtemp())
        for item in self.trained.rglob("*"):
            if item.is_file():
                target = self.evidence / item.relative_to(self.trained)
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(item.read_bytes())
        self.central = Central(self.bars, warmup=WARMUP, events=self.events, session_id=SESSION, token=TOKEN,
                               roll_no=ROLL)
        self.mock = TestClient(create_app(self.central))
        self.cfg = Config.from_env({"DATA_MODE": "replay", "ROLL_NO": ROLL, "SESSION_ID": SESSION,
                                    "MARKET_API_URL": "http://testserver", "MARKET_API_TOKEN": TOKEN,
                                    "EVIDENCE_PATH": str(self.evidence)})

    def agent(self, client=None, policy=POLICY):
        store = Store(self.evidence)
        self.addCleanup(store.close)
        client = client or CentralClient("http://testserver", TOKEN, client=self.mock)
        return Agent(self.cfg, client, store, policy=policy, sleep=lambda seconds: None)

    def flaky(self, **kwargs):
        return Flaky("http://testserver", TOKEN, client=self.mock, **kwargs)

    def open(self, agent, ticks=1):
        self.mock.post("/admin/open")
        for _ in range(ticks):
            agent.tick()
        return self.mock.get("/v1/session", headers={"Authorization": f"Bearer {TOKEN}"}).json()

    def state(self):
        return self.mock.get("/admin/state").json()

    def sent(self):
        return self.mock.get("/admin/predictions").json()

    def events_log(self):
        return jsonl(self.evidence / "agent_events.jsonl")


class TestListener(Harness):
    def test_waiting_loads_history_without_predicting(self):
        agent = self.agent()
        agent.tick()
        self.assertEqual(agent.state, "WAITING")
        self.assertEqual(len(agent.store.history()), WARMUP)
        self.assertEqual(self.state()["accepted_predictions"], 0)

    def test_one_contract_envelope_per_event(self):
        agent = self.agent()
        agent.tick()
        session = self.open(agent, ticks=3)
        state = self.state()
        self.assertEqual((state["prediction_new"], state["prediction_retry"]), (1, 0))
        payload = self.sent()[0]
        self.assertEqual(set(payload), PREDICTION_KEYS)
        self.assertEqual((payload["event_id"], payload["as_of"], payload["target_date"]),
                         (session["event_id"], session["as_of"], session["next_session"]))
        self.assertEqual(payload["status"], "PREDICTED")
        self.assertEqual(payload["direction"], "UP" if payload["probability_up"] > 0.5 else "DOWN")
        self.assertLessEqual(payload["trained_through"], payload["as_of"])
        bars = self.mock.get("/v1/bars", params={"limit": 750}, headers={"Authorization": f"Bearer {TOKEN}"}).json()
        self.assertEqual(payload["data_sha256"], canonical_hash(bars["bars"]))
        self.assertEqual(payload["model_sha256"], self.manifest["model_sha256"])
        line = jsonl(self.evidence / "predictions.jsonl")[0]
        self.assertEqual(set(line), {"timestamp_utc", "roll_no", "session_id", "event_id", "attempt_no", "payload",
                                     "http_status", "receipt", "error"})
        self.assertEqual((line["http_status"], line["attempt_no"]), (201, 1))
        self.assertEqual(agent.status()["last_receipt_id"], line["receipt"]["receipt_id"])
        self.assertTrue((self.evidence / "snapshots" / SESSION / f"{payload['event_id']}.json").exists())

    def test_transient_failures_retry_same_envelope_within_deadline(self):
        before = sample("nvda_submission_failures_total")
        agent = self.agent(self.flaky(fail=2, status=503))
        self.open(agent)
        attempts = jsonl(self.evidence / "predictions.jsonl")
        self.assertEqual([a["http_status"] for a in attempts], [503, 503, 201])
        self.assertEqual(len({json.dumps(a["payload"], sort_keys=True) for a in attempts}), 1)
        self.assertEqual(sample("nvda_submission_failures_total") - before, 2)

    def test_crash_before_receipt_is_saved_recovers_same_receipt(self):
        agent = self.agent()
        agent.tick()
        with patch.object(Store, "prediction_accepted", side_effect=RuntimeError("simulated crash")):
            with self.assertRaises(RuntimeError):
                self.open(agent)
        restarted = self.agent()
        restarted.tick()
        state = self.state()
        self.assertEqual((state["prediction_new"], state["prediction_retry"]), (1, 1))
        row = restarted.store.latest_prediction()
        self.assertEqual(row["delivery"], "accepted")
        self.assertEqual(json.loads(row["receipt"])["receipt_id"],
                         jsonl(self.evidence / "predictions.jsonl")[-1]["receipt"]["receipt_id"])

    def test_lost_response_recovers_receipt_after_close(self):
        agent = self.agent(self.flaky(lose_response=1, fail=0))
        with patch.object(agent, "now", return_value=float("inf")):     # deadline already passed: one attempt
            self.open(agent)
        self.assertEqual(agent.store.latest_prediction()["delivery"], "pending")
        self.mock.post("/admin/close")
        agent.tick()
        row = agent.store.latest_prediction()
        self.assertEqual(row["delivery"], "accepted")
        self.assertEqual(self.state()["prediction_retry"], 1)

    def test_unaccepted_event_after_close_becomes_failed_not_resubmitted_differently(self):
        agent = self.agent(self.flaky(fail=1, status=None))
        with patch.object(agent, "now", return_value=float("inf")):
            self.open(agent)
        self.mock.post("/admin/close")
        agent.tick()
        row = agent.store.latest_prediction()
        self.assertEqual(row["delivery"], "failed")
        self.assertEqual(self.state()["accepted_predictions"], 0)

    def test_conflict_is_not_blindly_retried(self):
        agent = self.agent()
        session = self.open(agent, ticks=0)
        conflicting = {"schema_version": "1.0", "roll_no": ROLL, "session_id": SESSION,
                       "event_id": session["event_id"], "symbol": "NVDA", "as_of": session["as_of"],
                       "target_date": session["next_session"], "status": "ABSTAINED", "direction": None,
                       "probability_up": None, "model_version": None, "model_sha256": None,
                       "trained_through": None, "data_sha256": None, "drift_detected": False,
                       "reason_code": "INVALID_DATA"}
        self.mock.post("/v1/predictions", json=conflicting, headers={"Authorization": f"Bearer {TOKEN}"})
        agent.tick()
        row = agent.store.latest_prediction()
        self.assertEqual((row["delivery"], row["attempts"]), ("failed", 1))
        self.assertIn("ERROR", [e["action"] for e in self.events_log()])

    def test_bad_token_reports_auth_error(self):
        agent = self.agent(CentralClient("http://testserver", "wrong", client=self.mock))
        agent.tick()
        self.assertEqual(agent.status()["state"], "AUTH_ERROR")

    def test_event_mismatch_is_discarded_and_repolled(self):
        agent = self.agent()
        self.mock.post("/admin/open")
        self.mock.post("/admin/faults", params={"mismatch": 1})
        agent.tick()
        self.assertEqual(self.sent()[0]["status"], "PREDICTED")
        fetches = [e["outcome"] for e in self.events_log() if e["action"] == "FETCH"]
        self.assertEqual(fetches[:2], ["MISMATCH", "OK"])

    def test_missing_model_abstains(self):
        (self.evidence / registry.MANIFEST).unlink()
        agent = self.agent()
        self.open(agent)
        payload = self.sent()[0]
        self.assertEqual((payload["status"], payload["reason_code"], payload["direction"]),
                         ("ABSTAINED", "MODEL_UNAVAILABLE", None))


class TestMalformedData(Harness):
    def test_malformed_latest_bar_abstains_then_repair_predicts(self):
        before = sample("nvda_data_validation_failures_total")
        agent = self.agent()
        self.mock.post("/admin/faults", params={"malform": "null_close"})
        first = self.open(agent)
        payload = self.sent()[0]
        self.assertEqual((payload["status"], payload["reason_code"]), ("ABSTAINED", "INVALID_DATA"))
        self.assertIsNotNone(payload["data_sha256"])
        self.assertEqual(sample("nvda_data_validation_failures_total") - before, 1)
        archived = json.loads((self.evidence / "snapshots" / SESSION / f"{first['event_id']}.json").read_text())
        self.assertIsNone(archived["bars"][-1]["close"])           # original kept, not repaired
        self.open(agent)
        self.assertEqual(self.sent()[1]["status"], "PREDICTED")
        dates = [r["date"] for r in agent.store.history()]
        self.assertIn(first["as_of"], dates)                       # repaired bar now in valid history

    def test_old_malformed_row_is_excluded_without_blocking(self):
        agent = self.agent()
        self.mock.post("/admin/faults", params={"malform": "negative_volume", "offset": 40})
        session = self.open(agent)
        self.assertEqual(self.sent()[0]["status"], "PREDICTED")
        bad_date = self.bars.date.iloc[WARMUP - 40]
        self.assertNotIn(bad_date, [r["date"] for r in agent.store.history()])
        validate = [e for e in self.events_log() if e["action"] == "VALIDATE" and e["event_id"] == session["event_id"]]
        self.assertEqual(validate[0]["outcome"], "FAILED")

    def test_duplicate_latest_date_is_invalid(self):
        agent = self.agent()
        self.mock.post("/admin/faults", params={"malform": "duplicate_date"})
        self.open(agent)
        self.assertEqual(self.sent()[0]["reason_code"], "INVALID_DATA")


class TestEvidence(Harness):
    def test_central_evidence_and_receipts(self):
        agent = self.agent()
        self.open(agent)
        actions = set(self.state()["evidence_actions"])
        self.assertTrue({"DRIFT_CHECK", "VALIDATE", "PREDICT", "SUBMIT"} <= actions)
        self.assertNotIn("FETCH", actions)
        drift_check = [e for e in self.mock.get("/admin/evidence").json() if e["action"] == "DRIFT_CHECK"][0]
        self.assertTrue({"statistic", "threshold", "window"} <= set(drift_check["details"]))
        receipts = jsonl(self.evidence / "agent_receipts.jsonl")
        self.assertTrue(receipts and {"timestamp_utc", "payload", "http_status", "receipt", "error"} <= set(receipts[0]))
        local = self.events_log()[0]
        self.assertTrue({"timestamp_utc", "roll_no", "session_id", "event_id", "action", "outcome",
                         "model_version", "details"} <= set(local))

    def test_offline_recorder_never_calls_central(self):
        store = Store(self.evidence)
        self.addCleanup(store.close)
        Recorder(store, ROLL, None, central=None).record("TRAIN", "COMPLETED")
        self.assertEqual(store.evidence_counts(), {"local": 1})

    def test_finished_settles_labels_and_writes_summary(self):
        self.central = Central(self.bars, warmup=WARMUP, events=3, session_id=SESSION, token=TOKEN, roll_no=ROLL)
        self.mock = TestClient(create_app(self.central))
        agent = self.agent()
        for _ in range(4):
            self.open(agent)
        self.assertEqual(agent.state, "FINISHED")
        summary = json.loads((self.evidence / "replay_summary.json").read_text())
        self.assertEqual((summary["events"], summary["accepted"], summary["matured"]), (3, 3, 3))
        self.assertIn("brier", summary)


class TestDriftRetrain(Harness):
    def run_until(self, agent, events):
        for _ in range(events):
            self.open(agent)
        if agent.retrainer.thread:
            agent.retrainer.thread.join()

    def test_regime_shift_triggers_retrain_automatically(self):
        agent = self.agent()
        self.run_until(agent, SHIFT - WARMUP + 40)
        log = self.events_log()
        drift_outcomes = [e["outcome"] for e in log if e["action"] == "DRIFT_CHECK"]
        self.assertNotIn("DETECTED", drift_outcomes[:SHIFT - WARMUP])      # no false alarm before the shift
        self.assertIn("DETECTED", drift_outcomes)
        actions = [e["action"] for e in log]
        for action in ("RETRAIN_REQUESTED", "TRAIN", "QUALITY_CHECK"):
            self.assertIn(action, actions)
        self.assertTrue({"PROMOTE", "REJECT"} & set(actions))
        request = [e for e in log if e["action"] == "RETRAIN_REQUESTED"][0]
        trigger = [e for e in log if e["evidence_id"] == request["details"]["trigger_evidence_id"]][0]
        self.assertEqual((trigger["action"], trigger["outcome"]), ("DRIFT_CHECK", "DETECTED"))

    def test_blocked_retrain_resumes_when_data_suffices(self):
        policy = replace(POLICY, min_retrain_rows=SHIFT + 45)
        agent = self.agent(policy=policy)
        self.run_until(agent, SHIFT - WARMUP + 55)
        outcomes = [e["outcome"] for e in self.events_log() if e["action"] == "RETRAIN_REQUESTED"]
        self.assertEqual(outcomes[:2], ["BLOCKED_INSUFFICIENT_DATA", "RESUMED"])
        self.assertIn("QUALITY_CHECK", [e["action"] for e in self.events_log()])


class TestPromotionGate(Harness):
    def retrainer(self, policy=POLICY):
        store = Store(self.evidence)
        self.addCleanup(store.close)
        recorder = Recorder(store, ROLL, SESSION)
        return Retrainer(store, recorder, policy, self.evidence), store

    def request(self, store):
        return {"id": store.add_retrain_request("evt-0001", "e-1", "test", "running"), "trigger_evidence_id": "e-1"}

    def test_promotes_over_poor_incumbent_and_serves_it(self):
        bad = registry.save_model(self.evidence, {"method": "logistic", "estimator": ConstantModel(), "profile": {}},
                                  {"method": "logistic", "trained_through": self.bars.date.iloc[WARMUP - 1]})
        retrainer, store = self.retrainer()
        before = sample("nvda_model_retrains_total", outcome="promoted")
        frame = to_frame(self.bars.iloc[:820].to_dict(orient="records"))
        self.assertEqual(retrainer.run(self.request(store), frame, "evt-0001"), "promoted")
        _, active = registry.load_active(self.evidence)
        self.assertEqual(active["previous_version"], bad["model_version"])
        promote = [e for e in self.events_log() if e["action"] == "PROMOTE"][0]
        self.assertTrue(promote["details"]["serving_verified"])
        self.assertEqual(promote["details"]["new_sha256"], active["model_sha256"])
        self.assertEqual(promote["details"]["old_sha256"], bad["model_sha256"])
        self.assertEqual(sample("nvda_model_retrains_total", outcome="promoted") - before, 1)

    def test_rejects_candidate_that_fails_gate(self):
        retrainer, store = self.retrainer(replace(POLICY, promotion_margin=0.5))
        frame = to_frame(self.bars.iloc[:820].to_dict(orient="records"))
        before = registry.load_active(self.evidence)[1]["model_version"]
        self.assertEqual(retrainer.run(self.request(store), frame, "evt-0001"), "rejected")
        self.assertEqual(registry.load_active(self.evidence)[1]["model_version"], before)
        gate = [e for e in self.events_log() if e["action"] == "QUALITY_CHECK"][0]
        self.assertEqual((gate["outcome"], gate["details"]["passed"]), ("FAIL", False))

    def test_failed_training_keeps_serving_model(self):
        retrainer, store = self.retrainer()
        before = registry.load_active(self.evidence)[1]["model_version"]
        self.assertEqual(retrainer.run(self.request(store), to_frame(self.bars.iloc[:150].to_dict("records")),
                                       "evt-0001"), "failed")
        self.assertEqual(registry.load_active(self.evidence)[1]["model_version"], before)
        self.assertIn(("TRAIN", "FAILED"), [(e["action"], e["outcome"]) for e in self.events_log()])

    def test_rollback_restores_previous_model(self):
        first = registry.load_active(self.evidence)[1]
        registry.save_model(self.evidence, build_model(self.bars.iloc[:400], "logistic"),
                            {"method": "logistic", "trained_through": self.bars.date.iloc[399],
                             "previous_version": first["model_version"]})
        restored = registry.rollback(self.evidence)
        self.assertEqual(registry.load_active(self.evidence)[1]["model_sha256"], restored["model_sha256"])
        self.assertEqual(restored["model_version"], first["model_version"])

    def test_promoted_model_is_used_for_next_event(self):
        agent = self.agent()
        self.open(agent)
        new = registry.save_model(self.evidence, build_model(self.bars.iloc[:WARMUP], "logistic"),
                                  {"method": "logistic", "trained_through": self.bars.date.iloc[WARMUP - 1]})
        self.open(agent)
        self.assertEqual(self.sent()[-1]["model_version"], new["model_version"])


class TestComponents(unittest.TestCase):
    def test_canonical_hash_matches_spec_reference(self):
        import hashlib
        bars = [{"volume": 2, "date": "2025-03-07", "open": 1.0, "high": 2.0, "low": 1.0, "close": 2.0},
                {"date": "2025-03-06", "open": 1.0, "high": 1.5, "low": 0.5, "close": 1.0, "volume": 1}]
        ordered = sorted(bars, key=lambda b: b["date"])
        reference = hashlib.sha256(json.dumps(ordered, sort_keys=True, separators=(",", ":"), ensure_ascii=False,
                                              allow_nan=False).encode()).hexdigest()
        self.assertEqual(canonical_hash(bars), reference)
        self.assertIsNone(canonical_hash([{"date": "2025-03-06", "close": float("nan")}]))

    def test_row_rules(self):
        good = {"date": "2025-03-06", "open": 120.0, "high": 124.0, "low": 119.0, "close": 123.0, "volume": 0}
        self.assertIsNone(row_problem(good))
        for bad in (dict(good, close=None), dict(good, volume=-1), dict(good, volume=1.5), dict(good, high=118.0),
                    dict(good, low=0), dict(good, date="2025-02-30"), dict(good, open=True)):
            self.assertIsNotNone(row_problem(bad), bad)

    def test_inspect_lookback(self):
        rows = synthetic_bars(rows=80).to_dict(orient="records")
        rows[10]["close"] = None
        self.assertTrue(inspect(rows, rows[-1]["date"], 21)["safe"])
        rows[-5]["close"] = None
        self.assertFalse(inspect(rows, rows[-1]["date"], 21)["safe"])

    def test_replay_requires_credentials_and_base_url(self):
        with self.assertRaisesRegex(RuntimeError, "MARKET_API_TOKEN"):
            Config.from_env({"DATA_MODE": "replay", "ROLL_NO": ROLL, "MARKET_API_URL": "https://x", "SESSION_ID": "s"})
        with self.assertRaisesRegex(RuntimeError, "without /v1"):
            Config.from_env({"DATA_MODE": "replay", "ROLL_NO": ROLL, "MARKET_API_URL": "https://x/v1",
                             "MARKET_API_TOKEN": "t", "SESSION_ID": "s"})
        self.assertEqual(Config.from_env({"ROLL_NO": "0123"}).roll_no, "0123")   # leading zero kept

    def test_policy_cannot_be_overridden_by_environment(self):
        with patch.dict(os.environ, {"PSI_THRESHOLD": "0.0001", "PROMOTION_MARGIN": "-1"}):
            cfg = Config.from_env()
        self.assertFalse(hasattr(cfg, "psi_threshold"))
        self.assertEqual((POLICY.psi_threshold, POLICY.promotion_margin), (0.5, 0.0))

    def test_psi_separates_shift(self):
        x = features(synthetic_bars(rows=900, shift_at=600))
        profile = drift.reference_profile(x.iloc[:500])
        self.assertFalse(drift.feature_drift(profile, x.iloc[500:560], 0.5, 2)[0])
        shifted, detail = drift.feature_drift(profile, x.iloc[700:760], 0.5, 2)
        self.assertTrue(shifted)
        self.assertIn("volatility_10", detail["psi_flagged"])

    def test_tampered_model_is_not_loaded(self):
        root = Path(tempfile.mkdtemp())
        manifest = registry.save_model(root, build_model(synthetic_bars(rows=300), "logistic"), {"method": "logistic"})
        path = root / manifest["model_path"]
        path.write_bytes(path.read_bytes() + b"x")
        self.assertEqual(registry.load_active(root), (None, None))

    def test_served_series_is_causal(self):
        bars = synthetic_bars(rows=400)
        model = build_model(bars.iloc[:300], "logistic")
        np.testing.assert_allclose(predict_series(model, bars).iloc[:350].to_numpy(),
                                   predict_series(model, bars.iloc[:351]).iloc[:350].to_numpy())

    def test_challenge_window_excludes_unlabelled_row(self):
        bars = synthetic_bars(rows=600)
        _, _, detail = challenge(bars, build_model(bars.iloc[:400], "logistic"), eval_window=100, margin=0.0)
        self.assertEqual((detail["window_rows"], detail["window_end"]), (100, bars.date.iloc[-2]))
        self.assertLess(detail["candidate_trained_through"], detail["window_start"])
        self.assertTrue(labels(bars).iloc[-101:-1].notna().all())

    def test_selection_reports_all_candidates(self):
        method, report = evaluate(synthetic_bars(rows=600))
        self.assertIn(method, ("baseline", "logistic", "forest"))
        for key in ("selection_baseline_brier", "selection_logistic_brier", "selection_forest_brier"):
            self.assertIn(key, report)


if __name__ == "__main__":
    unittest.main()
