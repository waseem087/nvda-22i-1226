"""Contract tests: central client against the student-built mock of the v1/v2 API."""
import unittest

from fastapi.testclient import TestClient

from central import ACCEPTED, AUTH, CONFLICT, INVALID, RETRY, TOO_LARGE, CentralClient, Reply, classify
from mock_central import Central, create_app, synthetic_bars

TOKEN = "t0k"
HASH = "0" * 64


def prediction(session, p=0.63, **overrides):
    body = {"schema_version": "1.0", "roll_no": "22I-1226", "session_id": session["session_id"],
            "event_id": session["event_id"], "symbol": "NVDA", "as_of": session["as_of"],
            "target_date": session["next_session"], "status": "PREDICTED",
            "direction": "UP" if p > 0.5 else "DOWN", "probability_up": p, "model_version": "nvda-x",
            "model_sha256": HASH, "trained_through": session["as_of"], "data_sha256": HASH,
            "drift_detected": False, "reason_code": "OK"}
    body.update(overrides)
    return body


def evidence(evidence_id="e-1", **overrides):
    body = {"schema_version": "1.0", "roll_no": "22I-1226", "session_id": "s1", "event_id": "evt-0001",
            "evidence_id": evidence_id, "timestamp_utc": "2026-12-05T10:00:15Z", "action": "DRIFT_CHECK",
            "outcome": "NOT_DETECTED", "model_version": "nvda-x", "details": {"statistic": 0.1, "threshold": 0.5}}
    body.update(overrides)
    return body


class TestContract(unittest.TestCase):
    def setUp(self):
        self.bars = synthetic_bars(rows=120)
        self.central = Central(self.bars, warmup=100, events=5, session_id="s1", token=TOKEN, roll_no="22I-1226")
        self.mock = TestClient(create_app(self.central))
        self.client = CentralClient("http://testserver", TOKEN, client=self.mock)

    def open(self):
        self.mock.post("/admin/open")
        return self.client.session().body

    def test_waiting_has_null_event_and_warmup_history(self):
        session = self.client.session().body
        self.assertEqual((session["phase"], session["event_id"], session["as_of"]), ("WAITING", None, None))
        bars = self.client.bars(750).body
        self.assertIsNone(bars["event_id"])
        self.assertEqual(len(bars["bars"]), 100)

    def test_open_event_releases_next_bar(self):
        session = self.open()
        bars = self.client.bars(750).body
        self.assertEqual(session["phase"], "OPEN")
        self.assertEqual((bars["event_id"], bars["as_of"]), (session["event_id"], session["as_of"]))
        self.assertEqual(bars["bars"][-1]["date"], self.bars.date.iloc[100])
        self.assertEqual(session["next_session"], self.bars.date.iloc[101])
        self.assertTrue(session["deadline_utc"].endswith("Z"))

    def test_bad_token_is_auth_error(self):
        reply = CentralClient("http://testserver", "wrong", client=self.mock).session()
        self.assertEqual(reply.status, 401)
        self.assertIn("UNAUTHORIZED", reply.error)

    def test_prediction_idempotency_and_conflict(self):
        session = self.open()
        first = self.client.post_prediction(prediction(session))
        self.assertEqual((first.status, classify(first)), (201, ACCEPTED))
        again = self.client.post_prediction(prediction(session))
        self.assertEqual((again.status, again.body["receipt_id"]), (200, first.body["receipt_id"]))
        changed = self.client.post_prediction(prediction(session, p=0.4))
        self.assertEqual((changed.status, classify(changed)), (409, CONFLICT))

    def test_identical_retry_after_close_recovers_receipt(self):
        session = self.open()
        first = self.client.post_prediction(prediction(session))
        self.mock.post("/admin/close")
        retry = self.client.post_prediction(prediction(session))
        self.assertEqual((retry.status, retry.body["receipt_id"]), (200, first.body["receipt_id"]))

    def test_new_submission_after_close_is_rejected(self):
        session = self.open()
        self.mock.post("/admin/close")
        self.assertEqual(classify(self.client.post_prediction(prediction(session))), CONFLICT)

    def test_invalid_payloads(self):
        session = self.open()
        for bad in (prediction(session, direction="DOWN"), prediction(session, probability_up=1.5, direction="UP"),
                    prediction(session, status="ABSTAINED", reason_code="MAYBE", direction=None, probability_up=None),
                    {k: v for k, v in prediction(session).items() if k != "symbol"}):
            reply = self.client.post_prediction(bad)
            self.assertEqual((reply.status, classify(reply)), (422, INVALID), bad)

    def test_abstention_is_accepted(self):
        session = self.open()
        reply = self.client.post_prediction(prediction(session, status="ABSTAINED", direction=None,
                                                       probability_up=None, data_sha256=None,
                                                       reason_code="INVALID_DATA"))
        self.assertEqual(reply.status, 201)

    def test_identity_mismatch(self):
        session = self.open()
        reply = self.client.post_prediction(prediction(session, roll_no="22I-9999"))
        self.assertEqual((reply.status, classify(reply)), (403, AUTH))

    def test_retry_after_is_parsed(self):
        self.mock.post("/admin/faults", params={"fail": 1, "status": 429, "retry_after": 3})
        reply = self.client.session()
        self.assertEqual((reply.status, reply.retry_after, classify(reply)), (429, 3.0, RETRY))

    def test_evidence_contract(self):
        self.open()
        self.assertEqual(self.client.post_evidence(evidence()).status, 201)
        self.assertEqual(self.client.post_evidence(evidence()).status, 200)
        self.assertEqual(classify(self.client.post_evidence(evidence(outcome="DETECTED"))), CONFLICT)
        self.assertEqual(classify(self.client.post_evidence(evidence("e-2", action="GUESS"))), INVALID)
        big = evidence("e-3", details={"blob": "x" * 70000})
        self.assertEqual(classify(self.client.post_evidence(big)), TOO_LARGE)

    def test_malformed_bar_is_repaired_next_event(self):
        self.mock.post("/admin/faults", params={"malform": "null_close"})
        self.open()
        self.assertIsNone(self.client.bars(750).body["bars"][-1]["close"])
        self.open()
        bars = self.client.bars(750).body["bars"]
        self.assertTrue(all(b["close"] is not None for b in bars))

    def test_event_mismatch_fault(self):
        session = self.open()
        self.mock.post("/admin/faults", params={"mismatch": 1})
        self.assertNotEqual(self.client.bars(750).body["event_id"], session["event_id"])
        self.assertEqual(self.client.bars(750).body["event_id"], session["event_id"])

    def test_finished_exposes_final_target_bar(self):
        for _ in range(6):
            self.mock.post("/admin/open")
        session = self.client.session().body
        self.assertEqual((session["phase"], session["event_id"], session["next_session"]), ("FINISHED", None, None))
        self.assertEqual(session["as_of"], self.bars.date.iloc[105])
        self.assertIsNotNone(session["evidence_deadline_utc"])
        self.assertEqual(self.client.bars(750).body["bars"][-1]["date"], self.bars.date.iloc[105])

    def test_transport_error_is_retryable(self):
        reply = CentralClient("http://127.0.0.1:9", TOKEN, timeout=0.5).session()
        self.assertIsNone(reply.status)
        self.assertEqual(classify(reply), RETRY)

    def test_missing_receipt_is_retryable(self):
        self.assertEqual(classify(Reply(201, {}, None)), RETRY)


if __name__ == "__main__":
    unittest.main()
