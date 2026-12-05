import os
import unittest
from unittest.mock import patch

import pandas as pd
from fastapi.testclient import TestClient

from api import app
from pipeline import features, labels, validate


class TestCheckpoint(unittest.TestCase):
    def setUp(self):
        self.bars = pd.DataFrame({
            "date": pd.date_range("2025-01-01", periods=40).strftime("%Y-%m-%d"),
            "open": 10, "high": 14, "low": 8, "close": [10, 11, 11, 9] * 10, "volume": 4,
        })

    def test_features_do_not_need_future_rows(self):
        pd.testing.assert_frame_equal(features(self.bars).iloc[:25], features(self.bars.iloc[:25]))

    def test_ties_and_unknown_last_label(self):
        y = labels(self.bars)
        self.assertEqual(y.iloc[:3].tolist(), [1, 0, 0])
        self.assertTrue(pd.isna(y.iloc[-1]))

    def test_invalid_volume_and_duplicate_dates(self):
        with self.assertRaises(ValueError):
            validate(self.bars.assign(volume=1.5))
        with self.assertRaises(ValueError):
            validate(self.bars.assign(date="2025-01-01"))

    def test_unsafe_price(self):
        with self.assertRaises(ValueError):
            validate(self.bars.assign(high=9))

    def test_api_before_training(self):
        with patch.dict(os.environ, {"EVIDENCE_PATH": "/__missing_checkpoint_evidence__"}):
            client = TestClient(app)
            self.assertEqual(client.get("/health").status_code, 200)
            self.assertEqual(client.get("/ready").status_code, 503)
            self.assertEqual(client.get("/prediction/latest").status_code, 404)
            self.assertEqual(client.get("/agent/status").json()["state"], "OFFLINE")
            self.assertIn("nvda_predictions_total", client.get("/metrics").text)

    def test_api_reports_recorded_decision(self):
        import tempfile
        from store import Store
        directory = tempfile.mkdtemp()
        store = Store(directory)
        envelope = {"event_id": "e1", "status": "PREDICTED", "probability_up": 0.53}
        store.insert_prediction("e1", "s1", "2018-02-07", "2018-02-08", envelope, 0.53, 0.5)
        with patch.dict(os.environ, {"EVIDENCE_PATH": directory}):
            self.assertEqual(TestClient(app).get("/prediction/latest").status_code, 404)   # not yet attempted
            store.prediction_attempted("e1")
            store.close()
            self.assertEqual(TestClient(app).get("/prediction/latest").json(), envelope)
