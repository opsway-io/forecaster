import json
import os
import socket
import sys
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

from fastapi import HTTPException

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src import api, worker


class TestForecasterAPIAuthAndTenant(unittest.TestCase):
    def test_health_open_when_auth_enabled(self):
        with patch.dict(os.environ, {"OPSWAY_HUB_INTERNAL_KEY": "super-secret"}, clear=False):
            self.assertEqual(api.health(), {"status": "ok"})

    def test_predict_requires_bearer_auth_when_key_configured(self):
        with patch.dict(os.environ, {"OPSWAY_HUB_INTERNAL_KEY": "super-secret"}, clear=False):
            # Missing header
            with self.assertRaises(HTTPException) as ctx:
                api.verify_internal_auth(None)
            self.assertEqual(ctx.exception.status_code, 401)

            # Wrong key
            with self.assertRaises(HTTPException) as ctx:
                api.verify_internal_auth("Bearer wrong-key")
            self.assertEqual(ctx.exception.status_code, 401)

            # Valid key
            api.verify_internal_auth("Bearer super-secret")

            with patch("src.api.predict_timings_for_monitor", return_value=([], [], [], [])):
                resp = api.predict(api.PredictRequest(team_id=5, monitor_id=1, timings=[]))
                self.assertEqual(resp.anomalies, [])

    def test_predict_and_forecast_require_team_id_returns_400(self):
        with self.assertRaises(HTTPException) as ctx:
            api.predict(api.PredictRequest(monitor_id=1, timings=[]))
        self.assertEqual(ctx.exception.status_code, 400)

        with self.assertRaises(HTTPException) as ctx:
            api.forecast(api.ForecastRequest(monitor_id=1, timestamps=["2026-12-09T12:00:00Z"]))
        self.assertEqual(ctx.exception.status_code, 400)

    def test_auth_enabled_flag_fails_closed_without_key(self):
        env = {"AUTH_ENABLED": "true", "OPSWAY_HUB_INTERNAL_KEY": "", "AGENT_API_KEY": ""}
        with patch.dict(os.environ, env, clear=False):
            with self.assertRaises(HTTPException) as ctx:
                api.verify_internal_auth(None)
            self.assertEqual(ctx.exception.status_code, 401)


class TestForecasterWorkerPEL(unittest.TestCase):
    def test_consumer_name_uses_hostname(self):
        with patch.dict(os.environ, {"FORECASTER_CONSUMER_NAME": ""}, clear=False):
            self.assertEqual(worker.get_consumer_name(), socket.gethostname())

    def test_process_message_only_acks_on_success(self):
        r = MagicMock()
        msg_data = {"payload": json.dumps({"monitor_id": 7, "team_id": 3})}

        with patch("src.worker.train_forecaster_for_monitor", side_effect=RuntimeError("boom")):
            ok = worker.process_message(r, "TrainForecasterTask", "forecaster_group", "1-0", msg_data)
            self.assertFalse(ok)
            r.xack.assert_not_called()

        with patch("src.worker.train_forecaster_for_monitor") as mock_train:
            ok = worker.process_message(r, "TrainForecasterTask", "forecaster_group", "1-0", msg_data)
            self.assertTrue(ok)
            mock_train.assert_called_once_with(7, team_id=3)
            r.xack.assert_called_once_with("TrainForecasterTask", "forecaster_group", "1-0")

    def test_recover_pending_messages_reclaims_and_drops_poison(self):
        r = MagicMock()
        r.xautoclaim.return_value = (
            "0-0",
            [
                ("10-0", {"payload": json.dumps({"monitor_id": 1, "team_id": 2})}),
                ("11-0", {"payload": json.dumps({"monitor_id": 9, "team_id": 2})}),
            ],
            [],
        )
        r.xpending_range.side_effect = [
            [{"times_delivered": 2}],
            [{"times_delivered": 9}],
        ]

        with patch("src.worker.train_forecaster_for_monitor") as mock_train:
            recovered = worker.recover_pending_messages(
                r, "TrainForecasterTask", "forecaster_group", "pod-1", min_idle_ms=1000, max_deliveries=5
            )
            self.assertEqual(recovered, 1)
            mock_train.assert_called_once_with(1, team_id=2)
            # Both 10-0 (succeeded) and 11-0 (poison dropped) should be acked
            self.assertEqual(r.xack.call_count, 2)


if __name__ == "__main__":
    unittest.main()
