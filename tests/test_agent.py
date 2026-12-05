import itertools
import json
import tempfile
import time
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
from config import Config
from market import MarketClient
from mock_server import Replay, create_app, synthetic_bars
from pipeline import build_model, challenge, evaluate, labels, predict_series, train
from store import Store

SHIFT = 780
TRAIN_ROWS = 700


class ConstantModel:
    """A deliberately poor incumbent: always says 95% UP."""

    def predict_proba(self, x):
        return np.column_stack([np.full(len(x), .05), np.full(len(x), .95)])


def sample(name, **labels_):
    return metrics.registry.get_sample_value(name, labels_ or None) or 0.0


class AgentHarness(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.bars = synthetic_bars(rows=900, shift_at=SHIFT)
        cls.root = Path(tempfile.mkdtemp())
        source = cls.root / "nvda.csv"
        cls.bars.iloc[:TRAIN_ROWS].to_csv(source, index=False)
        cls.trained = cls.root / "trained"
        cls.manifest = train(source, cls.trained)

    def setUp(self):
        self.evidence = Path(tempfile.mkdtemp())
        for item in self.trained.rglob("*"):
            if item.is_file():
                target = self.evidence / item.relative_to(self.trained)
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(item.read_bytes())
        self.replay = Replay(self.bars, start=TRAIN_ROWS, session="s1", token="secret")
        self.mock = TestClient(create_app(self.replay))
        self.cfg = replace(Config.from_env({}), data_mode="replay", roll_no="21-0001", session_id="s1",
                           market_api_url="http://testserver", market_api_token="secret",
                           evidence_path=self.evidence)

    def agent(self, cfg=None):
        cfg = cfg or self.cfg
        client = MarketClient(cfg.market_api_url, cfg.market_api_token, cfg.session_id, cfg.bars_limit,
                              client=self.mock)
        store = Store(cfg.evidence_path)
        self.addCleanup(store.close)
        return Agent(cfg, client, store)

    def advance(self, steps=1):
        self.mock.post("/admin/advance", params={"steps": steps})

    def server(self):
        return self.mock.get("/admin/state").json()


class TestReplay(AgentHarness):
    def test_one_submission_per_event(self):
        agent = self.agent()
        agent.step()
        agent.step()
        self.assertEqual(self.server()["accepted"], 1)
        self.advance()
        agent.step()
        self.assertEqual(self.server()["accepted"], 2)
        sent = self.replay.submissions[-1]
        self.assertEqual(sent["status"], "PREDICTED")
        self.assertTrue(0 < sent["p_up"] < 1)
        self.assertEqual(sent["model_version"], self.manifest["model_version"])
        self.assertEqual(sent["as_of"], self.bars.date.iloc[TRAIN_ROWS + 1])
        self.assertTrue(agent.status()["last_receipt_id"].startswith("rcpt-"))

    def test_retries_after_server_errors(self):
        self.mock.post("/admin/faults", params={"fail_next": 2})
        before = sample("nvda_submission_failures_total")
        agent = self.agent()
        agent.step()
        self.assertEqual(agent.store.latest()["delivery"], "pending")
        clock = itertools.count(time.time() + 1000, 1000)  # each call is 1000 s later
        with patch("agent.time.time", side_effect=lambda: next(clock)):
            agent.flush()
            agent.flush()
        self.assertEqual(agent.store.latest()["delivery"], "submitted")
        self.assertEqual(self.server()["accepted"], 1)
        self.assertEqual(sample("nvda_submission_failures_total") - before, 2)

    def test_permanent_rejection_is_not_retried(self):
        self.mock.post("/admin/faults", params={"fail_next": 1, "status": 422})
        agent = self.agent()
        agent.step()
        self.assertEqual(agent.store.latest()["delivery"], "rejected")
        self.assertEqual(agent.store.pending(), [])

    def test_crash_between_submit_and_ack_resends_same_key(self):
        agent = self.agent()
        with patch.object(Store, "mark_submitted", side_effect=RuntimeError("simulated crash")):
            with self.assertRaises(RuntimeError):
                agent.step()
        self.assertEqual(self.server()["accepted"], 1)
        agent.store.close()
        restarted = self.agent()
        restarted.step()
        state = self.server()
        self.assertEqual(state["accepted"], 1)
        self.assertEqual(state["duplicates"], 1)
        row = restarted.store.latest()
        self.assertEqual((row["delivery"], row["receipt_id"]), ("submitted", "rcpt-00001"))

    def test_invalid_bars_abstain(self):
        before = sample("nvda_data_validation_failures_total")
        self.mock.post("/admin/faults", params={"corrupt_next": 1})
        agent = self.agent()
        agent.step()
        sent = self.replay.submissions[-1]
        self.assertEqual((sent["status"], sent["p_up"]), ("ABSTAINED", None))
        self.assertIn("validation", sent["reason"])
        self.assertEqual(sample("nvda_data_validation_failures_total") - before, 1)

    def test_missing_model_abstains(self):
        (self.evidence / registry.MANIFEST).unlink()
        agent = self.agent()
        agent.step()
        self.assertEqual(self.replay.submissions[-1]["reason"], "no verified model")

    def test_session_done(self):
        agent = self.agent()
        self.advance(1000)
        agent.step()
        self.assertEqual(agent.status()["state"], "DONE")

    def test_outcomes_mature(self):
        agent = self.agent()
        agent.step()
        self.advance()
        agent.step()
        first = agent.store.get(f"s1-{TRAIN_ROWS:05d}")
        expected = float(self.bars.close.iloc[TRAIN_ROWS + 1] > self.bars.close.iloc[TRAIN_ROWS])
        self.assertEqual(first["outcome"], expected)


class TestDriftAndRetrain(AgentHarness):
    def test_regime_shift_triggers_retrain(self):
        cfg = replace(self.cfg, drift_window=20, retrain_cooldown=5)
        agent = self.agent(cfg)
        agent.step()
        self.assertFalse(agent.drift)
        self.advance(SHIFT + 30 - TRAIN_ROWS)
        agent.step()
        self.assertTrue(agent.drift)
        self.assertIn("feature", agent.drift_detail["reasons"])
        self.assertIn(agent.store.last_retrain()["outcome"], ("promoted", "rejected"))
        self.assertEqual(sample("nvda_drift_detected"), 1)

    def test_promotes_over_poor_incumbent(self):
        agent = self.agent()
        bars = self.bars.iloc[:820].reset_index(drop=True)
        bad = {"method": "logistic", "estimator": ConstantModel(), "profile": {}}
        before = sample("nvda_model_retrains_total", outcome="promoted")
        incumbent = {"model_version": "nvda-bad"}
        self.assertEqual(agent.retrain(bars, bad, incumbent, "test"), "promoted")
        _, active = registry.load_active(self.evidence)
        self.assertEqual(active["previous_version"], "nvda-bad")
        self.assertEqual(active["trained_through"], bars.date.iloc[-1])
        self.assertEqual(sample("nvda_model_retrains_total", outcome="promoted") - before, 1)
        history = (self.evidence / "registry.jsonl").read_text().splitlines()
        self.assertEqual(json.loads(history[-1])["model_version"], active["model_version"])

    def test_rejects_candidate_that_is_not_better(self):
        cfg = replace(self.cfg, promotion_margin=0.5)
        agent = self.agent(cfg)
        bars = self.bars.iloc[:820].reset_index(drop=True)
        model, manifest = registry.load_active(self.evidence)
        self.assertEqual(agent.retrain(bars, model, manifest, "test"), "rejected")
        self.assertEqual(registry.load_active(self.evidence)[1]["model_version"], manifest["model_version"])

    def test_retrain_failure_is_recorded(self):
        agent = self.agent()
        model, manifest = registry.load_active(self.evidence)
        self.assertEqual(agent.retrain(self.bars.iloc[:150], model, manifest, "test"), "failed")
        self.assertIn("error", json.loads(agent.store.last_retrain()["detail"]))


class TestComponents(unittest.TestCase):
    def test_psi_separates_shift(self):
        bars = synthetic_bars(rows=900, shift_at=600)
        from pipeline import features
        x = features(bars)
        profile = drift.reference_profile(x.iloc[:500])
        quiet, _ = drift.feature_drift(profile, x.iloc[500:560], 0.5, 2)
        shifted, detail = drift.feature_drift(profile, x.iloc[700:760], 0.5, 2)
        self.assertFalse(quiet)
        self.assertTrue(shifted)
        self.assertIn("volatility_10", detail["psi_flagged"])

    def test_tampered_model_is_not_loaded(self):
        root = Path(tempfile.mkdtemp())
        bars = synthetic_bars(rows=300)
        manifest = registry.save_model(root, build_model(bars, "logistic"), {"method": "logistic"})
        self.assertIsNotNone(registry.load_active(root)[0])
        path = root / manifest["model_path"]
        path.write_bytes(path.read_bytes() + b"x")
        self.assertEqual(registry.load_active(root), (None, None))

    def test_served_series_is_causal(self):
        bars = synthetic_bars(rows=400)
        model = build_model(bars.iloc[:300], "logistic")
        full = predict_series(model, bars).iloc[:350]
        cut = predict_series(model, bars.iloc[:351]).iloc[:350]
        np.testing.assert_allclose(full.to_numpy(), cut.to_numpy())

    def test_challenge_window_excludes_unlabelled_row(self):
        bars = synthetic_bars(rows=600)
        model = build_model(bars.iloc[:400], "logistic")
        _, _, detail = challenge(bars, model, eval_window=100, margin=0.0)
        self.assertEqual(detail["window_rows"], 100)
        self.assertEqual(detail["window_end"], bars.date.iloc[-2])
        self.assertTrue(labels(bars).iloc[-101:-1].notna().all())

    def test_selection_reports_all_candidates(self):
        method, report = evaluate(synthetic_bars(rows=600))
        self.assertIn(method, ("baseline", "logistic", "forest"))
        for key in ("selection_baseline_brier", "selection_logistic_brier", "selection_forest_brier"):
            self.assertIn(key, report)


if __name__ == "__main__":
    unittest.main()
