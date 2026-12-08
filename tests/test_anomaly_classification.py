import unittest
from unittest.mock import MagicMock, patch
import sys
from pathlib import Path
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import predict


class DummyModel:
    def __init__(self, preds):
        self.preds = preds
        self.last_X = None

    def predict(self, X):
        self.last_X = X
        return self.preds


class TestAnomalyClassification(unittest.TestCase):
    def setUp(self):
        predict._profile_cache.clear()
        predict._model_cache.clear()

    def _make_baseline_df(self, base_ms=110.0, count=60):
        timestamps = pd.date_range("2026-11-28 10:00:00", periods=count, freq="min")
        # Slight realistic jitter around base_ms (100-130ms)
        rts = [base_ms + ((i % 7) - 3) * 4.0 for i in range(count)]
        return pd.DataFrame({
            "created_at": timestamps,
            "response_time": rts,
            "dns_lookup": [10.0] * count,
            "tcp_connection": [10.0] * count,
            "tls_handshake": [20.0] * count,
            "server_processing": [rt - 45.0 for rt in rts],
            "content_transfer": [5.0] * count,
            "status_code": [200] * count,
        })

    def test_fast_response_never_flagged_even_when_ml_predicts_outlier(self):
        df = self._make_baseline_df(base_ms=110.0)
        dummy_model = DummyModel([-1, -1])

        with patch("data.get_clickhouse_client", return_value=MagicMock()), \
             patch("data.get_monitor_data", return_value=df), \
             patch.object(predict, "_get_or_load_model", return_value=dummy_model):
            anomalies, preds, uppers, lowers = predict.predict_timings_for_monitor(
                monitor_id=1,
                team_id=1,
                timings=[
                    {"response_time": 40.0, "created_at": "2026-11-28T10:30:00Z"},
                    {"response_time": 208.0, "created_at": "2026-11-28T10:31:00Z"},
                ],
            )

        self.assertEqual(anomalies, [False, False])
        self.assertGreaterEqual(uppers[0], 260.0)  # median 110 + 150ms floor

    def test_real_spike_flagged_when_ml_confirms(self):
        df = self._make_baseline_df(base_ms=110.0)
        dummy_model = DummyModel([-1])

        with patch("data.get_clickhouse_client", return_value=MagicMock()), \
             patch("data.get_monitor_data", return_value=df), \
             patch.object(predict, "_get_or_load_model", return_value=dummy_model):
            anomalies, preds, uppers, _ = predict.predict_timings_for_monitor(
                monitor_id=1,
                team_id=1,
                timings=[{"response_time": 450.0, "created_at": "2026-11-28T10:30:00Z"}],
            )

        self.assertEqual(anomalies, [True])

    def test_moderate_exceedance_not_flagged_if_ml_says_inlier(self):
        df = self._make_baseline_df(base_ms=110.0)
        dummy_model = DummyModel([1])  # ML considers it an inlier

        with patch("data.get_clickhouse_client", return_value=MagicMock()), \
             patch("data.get_monitor_data", return_value=df), \
             patch.object(predict, "_get_or_load_model", return_value=dummy_model):
            anomalies, preds, uppers, _ = predict.predict_timings_for_monitor(
                monitor_id=1,
                team_id=1,
                timings=[{"response_time": 290.0, "created_at": "2026-11-28T10:30:00Z"}],
            )

        self.assertEqual(anomalies, [False])

    def test_extreme_spike_flagged_even_if_ml_says_inlier(self):
        df = self._make_baseline_df(base_ms=110.0)
        dummy_model = DummyModel([1])

        with patch("data.get_clickhouse_client", return_value=MagicMock()), \
             patch("data.get_monitor_data", return_value=df), \
             patch.object(predict, "_get_or_load_model", return_value=dummy_model):
            anomalies, _, _, _ = predict.predict_timings_for_monitor(
                monitor_id=1,
                team_id=1,
                timings=[{"response_time": 1800.0, "created_at": "2026-11-28T10:30:00Z"}],
            )

        self.assertEqual(anomalies, [True])

    def test_timestamp_features_parsed_from_created_at(self):
        df = self._make_baseline_df(base_ms=110.0)
        dummy_model = DummyModel([1, 1])

        with patch("data.get_clickhouse_client", return_value=MagicMock()), \
             patch("data.get_monitor_data", return_value=df), \
             patch.object(predict, "_get_or_load_model", return_value=dummy_model):
            predict.predict_timings_for_monitor(
                monitor_id=1,
                team_id=1,
                timings=[
                    {"response_time": 115.0, "created_at": "2026-11-28T03:15:00Z"},
                    {"response_time": 120.0, "created_at": "2026-11-29T19:45:00Z"},
                ],
            )

        self.assertEqual(list(dummy_model.last_X["hour"]), [3, 19])
        self.assertEqual(list(dummy_model.last_X["day_of_week"]), [5, 6])

    def test_missing_model_uses_statistical_baseline_fallback(self):
        # Without any historical baseline, do not emit false-positive anomalies.
        empty_profile = ({}, {"mean": 0.0, "std": 0.0, "p95": 0.0, "p99": 0.0, "count": 0})
        with patch.object(predict, "_get_or_load_model", return_value=None), patch.object(
            predict, "get_monitor_profile", return_value=empty_profile
        ):
            anomalies = predict.predict_anomalies_for_monitor(
                monitor_id=99,
                team_id=1,
                timings=[{"response_time": 250.0}, {"response_time": 4050.0}],
            )
        self.assertEqual(anomalies, [False, False])

        # With an established baseline, indisputable extreme spikes are still flagged.
        warm_profile = ({}, {"mean": 120.0, "std": 20.0, "p95": 160.0, "p99": 180.0, "count": 25})
        with patch.object(predict, "_get_or_load_model", return_value=None), patch.object(
            predict, "get_monitor_profile", return_value=warm_profile
        ):
            anomalies = predict.predict_anomalies_for_monitor(
                monitor_id=99,
                team_id=1,
                timings=[{"response_time": 250.0}, {"response_time": 4050.0}],
            )
        self.assertEqual(anomalies, [False, True])


if __name__ == "__main__":
    unittest.main()
