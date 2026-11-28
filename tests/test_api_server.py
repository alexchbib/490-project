import json
import socket
import threading
import time
import unittest
import urllib.request

import uvicorn

from traffic_sensing.api import app


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _http_json(url: str, payload: dict | None = None) -> tuple[int, dict]:
    data = None if payload is None else json.dumps(payload).encode("utf-8")
    headers = {"Content-Type": "application/json"} if data is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers, method="POST" if data is not None else "GET")
    with urllib.request.urlopen(req, timeout=5) as resp:
        return resp.status, json.loads(resp.read().decode("utf-8"))


class ApiServerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.port = _free_port()
        cls.base_url = f"http://127.0.0.1:{cls.port}"
        config = uvicorn.Config(app, host="127.0.0.1", port=cls.port, log_level="warning")
        cls.server = uvicorn.Server(config)
        cls.thread = threading.Thread(target=cls.server.run, daemon=True)
        cls.thread.start()
        deadline = time.time() + 10.0
        while time.time() < deadline:
            try:
                status, _ = _http_json(f"{cls.base_url}/health")
                if status == 200:
                    return
            except Exception:
                time.sleep(0.1)
        raise RuntimeError("Uvicorn test server failed to start within 10s")

    @classmethod
    def tearDownClass(cls) -> None:
        cls.server.should_exit = True
        cls.thread.join(timeout=5)

    def test_health_and_model_info(self) -> None:
        status, h = _http_json(f"{self.base_url}/health")
        self.assertEqual(status, 200)
        self.assertTrue(h["model_loaded"])
        self.assertEqual(h["corridor_count"], 61)
        self.assertGreater(h["leg_count"], 400)

        st2, info = _http_json(f"{self.base_url}/model/info")
        self.assertEqual(st2, 200)
        self.assertEqual(info["stage_b_model"]["candidate_id"], "hist_gbdt__history")
        self.assertEqual(info["stage_c_spatial"]["validated_radius_m"], 750.0)

    def test_corridors_filter(self) -> None:
        status, payload = _http_json(f"{self.base_url}/corridors?stratum=backbone_v1")
        self.assertEqual(status, 200)
        self.assertEqual(payload["count"], 30)

    def test_predict_refresh_and_schedule(self) -> None:
        sample = {
            "corridor_id": "c01_north_coastal_inbound",
            "age_minutes": 60.0,
            "last_delay_ratio": 1.35,
            "last_speed_kph": 28.0,
            "last_delay_delta": 0.15,
            "last_tier": 1,
            "hour_beirut": 8.5,
            "day_of_week": 3,
            "is_weekend": 0,
            "hist_mean_delay_ratio": 1.5,
            "hist_p90_delay_ratio": 2.2,
            "hist_change_rate_per_hr": 0.4,
            "hist_support_days": 4.0,
        }
        status, pred = _http_json(f"{self.base_url}/predict/refresh", sample)
        self.assertEqual(status, 200)
        self.assertTrue(0.0 <= pred["refresh_probability"] <= 1.0)
        self.assertIn(pred["recommended_action"], ("POLL_NOW", "USE_CACHE"))

        sched_req = {
            "budget_calls": 2,
            "corridors": [
                sample,
                {**sample, "corridor_id": "c02_south_airport_inbound", "age_minutes": 180.0, "last_delay_ratio": 2.1},
                {**sample, "corridor_id": "c03_ring_hamra_westbound", "age_minutes": 5.0, "last_delay_ratio": 1.02},
            ],
        }
        st2, sched = _http_json(f"{self.base_url}/predict/schedule", sched_req)
        self.assertEqual(st2, 200)
        self.assertEqual(len(sched["selected_to_poll"]), 2)
        self.assertEqual(len(sched["deferred_to_cache"]), 1)
        self.assertGreaterEqual(
            sched["selected_to_poll"][0]["refresh_probability"],
            sched["selected_to_poll"][1]["refresh_probability"],
        )

    def test_predict_spatial_guardrails(self) -> None:
        # 1. Central Beirut arterial within 750m -> INFERRED
        st1, inf = _http_json(
            f"{self.base_url}/predict/spatial",
            {"lat": 33.895, "lon": 35.505, "highway": "primary"},
        )
        self.assertEqual(st1, 200)
        self.assertEqual(inf["status"], "INFERRED")
        self.assertIsNotNone(inf["estimated_delay_ratio"])
        self.assertLessEqual(inf["nearest_probe_m"], 750.0)

        # 2. Far point outside validated 750m radius -> OUTSIDE_VALIDATED_RADIUS
        st2, far = _http_json(
            f"{self.base_url}/predict/spatial",
            {"lat": 33.70, "lon": 35.70, "highway": "primary"},
        )
        self.assertEqual(st2, 200)
        self.assertEqual(far["status"], "OUTSIDE_VALIDATED_RADIUS")
        self.assertIsNone(far["estimated_delay_ratio"])

        # 3. Residential street -> UNSUPPORTED_LOCAL_STREET
        st3, res = _http_json(
            f"{self.base_url}/predict/spatial",
            {"lat": 33.895, "lon": 35.505, "highway": "residential"},
        )
        self.assertEqual(st3, 200)
        self.assertEqual(res["status"], "UNSUPPORTED_LOCAL_STREET")
        self.assertIsNone(res["estimated_delay_ratio"])

    def test_map_mount(self) -> None:
        with urllib.request.urlopen(f"{self.base_url}/map/", timeout=5) as resp:
            self.assertEqual(resp.status, 200)
            html = resp.read().decode("utf-8")
        self.assertIn("Greater Beirut Corridors", html)


if __name__ == "__main__":
    unittest.main()
