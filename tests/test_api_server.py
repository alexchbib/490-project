import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import time
import unittest
from urllib.error import HTTPError
import urllib.request

import joblib
import pandas as pd
from sklearn.dummy import DummyClassifier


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
        directory = tempfile.TemporaryDirectory()
        cls.addClassCleanup(directory.cleanup)
        root = Path(directory.name)
        cls.model_path = root / "model.joblib"
        frame = pd.DataFrame({"age_minutes": [0.0, 1.0]})
        estimator = DummyClassifier(strategy="prior").fit(frame, [0, 1])
        joblib.dump({"estimator": estimator, "features": ["age_minutes"], "candidate_id": "test_prior"},
                    cls.model_path)
        (root / "index.html").write_text("Greater Beirut Corridors", encoding="utf-8")
        (root / "legacy_report.json").write_text(json.dumps({
            "best_model": "spatial_gbdt", "best_model_metrics": {"delay_ratio_mae": 0.1},
        }), encoding="utf-8")
        cls.server = subprocess.Popen(
            [sys.executable, "-m", "uvicorn", "traffic_sensing.api:app",
             "--host", "127.0.0.1", "--port", str(cls.port), "--log-level", "warning"],
            env={**os.environ, "MODEL_PATH": str(cls.model_path), "MAP_DIR": str(root),
                 "SPATIAL_REPORT_PATH": str(root / "legacy_report.json")},
        )
        cls.addClassCleanup(cls.stop_server)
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
    def stop_server(cls) -> None:
        cls.server.terminate()
        cls.server.wait(timeout=5)

    def test_health_and_model_info(self) -> None:
        status, h = _http_json(f"{self.base_url}/health")
        self.assertEqual(status, 200)
        self.assertTrue(h["model_loaded"])
        self.assertEqual(h["corridor_count"], 61)
        self.assertGreater(h["leg_count"], 400)

        st2, info = _http_json(f"{self.base_url}/model/info")
        self.assertEqual(st2, 200)
        self.assertEqual(info["stage_b_model"]["candidate_id"], "test_prior")
        self.assertEqual(info["stage_c_spatial"]["search_radius_m"], 750.0)
        self.assertIsNone(info["stage_c_spatial"]["deployed_estimator_benchmark"])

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

        # The schedule derives calendar features from its decision time, so items omit them.
        item = {k: v for k, v in sample.items() if k not in ("hour_beirut", "day_of_week", "is_weekend")}
        sched_req = {
            "budget_calls": 2,
            "corridors": [
                item,
                {**item, "corridor_id": "c02_south_airport_inbound", "age_minutes": 180.0, "last_delay_ratio": 2.1},
                {**item, "corridor_id": "c03_ring_hamra_westbound", "age_minutes": 5.0, "last_delay_ratio": 1.02},
            ],
        }
        st2, sched = _http_json(f"{self.base_url}/predict/schedule", sched_req)
        self.assertEqual(st2, 200)
        self.assertEqual(len(sched["selected_to_poll"]), 2)
        self.assertEqual(len(sched["deferred_to_cache"]), 1)
        self.assertTrue(sched["selected_to_poll"][0]["sentinel"])
        self.observed = (
            f"HTTP {st2}, {len(sched['selected_to_poll'])} selected, "
            f"{len(sched['deferred_to_cache'])} deferred."
        )
        st3, next_slot = _http_json(f"{self.base_url}/predict/schedule", {
            **sched_req, "decision_at": sched["decision_at"],
            "last_sentinel_at": sched["last_sentinel_at_if_dispatched"],
        })
        self.assertEqual(st3, 200)
        self.assertIsNone(next_slot["sentinel_selected"])
        self.assertGreaterEqual(next_slot["selected_to_poll"][0]["expected_changed_length_m"],
                                next_slot["selected_to_poll"][1]["expected_changed_length_m"])
        _, cold_cache = _http_json(f"{self.base_url}/predict/schedule", {"budget_calls": 5, "legs": []})
        self.assertEqual(cold_cache["total_candidates"], 61)
        self.assertEqual(cold_cache["input_mode"], "leg_features")
        self.assertEqual(len(cold_cache["selected_to_poll"]), 5)

    def test_schedule_rejects_non_finite_age_before_selecting_sentinel(self) -> None:
        url = f"{self.base_url}/predict/schedule"
        features = {"last_delay_ratio": 1.5, "last_speed_kph": 25.0}
        older = {**features, "corridor_id": "c01_north_coastal_inbound", "age_minutes": 100}
        newer = {**features, "corridor_id": "c03_ring_hamra_westbound", "age_minutes": 5}
        valid = {"budget_calls": 1, "corridors": [older, newer]}
        _, selection = _http_json(url, valid)
        self.assertEqual(selection["sentinel_selected"], older["corridor_id"])

        inputs = {
            "corridors": [older, newer],
            "legs": [{**features, "leg_id": "c03_ring_hamra_westbound__L00", "age_minutes": 5}],
        }
        for input_mode, rows in inputs.items():
            for value in ('"Infinity"', '"NaN"', "1e999"):
                with self.subTest(input_mode=input_mode, value=value):
                    payload = {"budget_calls": 1, input_mode: [*rows[:-1], {**rows[-1], "age_minutes": "VALUE"}]}
                    data = json.dumps(payload).replace('"VALUE"', value).encode()
                    request = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
                    with self.assertRaises(HTTPError) as caught:
                        urllib.request.urlopen(request, timeout=5)
                    with caught.exception as response:
                        self.assertEqual(response.code, 422)
                        detail = json.load(response)["detail"]
                    self.assertTrue(any(error["loc"] == ["body", input_mode, len(rows) - 1, "age_minutes"]
                                        for error in detail))

    def test_predict_spatial_guardrails(self) -> None:
        from traffic_sensing.api import DEFAULT_CORRIDORS_CONFIG, midpoint_catalog

        config = json.loads(DEFAULT_CORRIDORS_CONFIG.read_text())
        leg_id, probe = next(iter(midpoint_catalog(config).items()))
        lon, lat = probe["point"]
        query = {"lat": lat, "lon": lon, "highway": probe["highway"]}
        st1, inf = _http_json(
            f"{self.base_url}/predict/spatial", {**query, "live_leg_delays": {leg_id: 1.7}},
        )
        self.assertEqual(st1, 200)
        self.assertEqual(inf["status"], "INFERRED")
        self.assertEqual(inf["estimated_delay_ratio"], 1.7)
        self.assertEqual(inf["estimator"], "midpoint_top3")
        self.assertIsNone(inf["validation_benchmark"])
        _, missing = _http_json(f"{self.base_url}/predict/spatial", {**query, "live_leg_delays": {}})
        self.assertEqual(missing["status"], "NO_USABLE_PROBES")
        _, stale = _http_json(f"{self.base_url}/predict/spatial", {
            **query, "live_leg_delays": {leg_id: 1.7}, "leg_ages_minutes": {leg_id: 61},
        })
        self.assertEqual(stale["status"], "NO_USABLE_PROBES")
        _, fresh = _http_json(f"{self.base_url}/predict/spatial", {
            **query, "live_leg_delays": {leg_id: 1.7}, "leg_ages_minutes": {leg_id: 60},
        })
        self.assertEqual(fresh["estimated_delay_ratio"], 1.7)
        _, unclassified = _http_json(f"{self.base_url}/predict/spatial", {
            "lat": lat, "lon": lon, "live_leg_delays": {leg_id: 1.7},
        })
        self.assertEqual(unclassified["status"], "UNSUPPORTED_LOCAL_STREET")

        st2, far = _http_json(
            f"{self.base_url}/predict/spatial",
            {"lat": 33.70, "lon": 35.70, "highway": "primary", "live_leg_delays": {}},
        )
        self.assertEqual(st2, 200)
        self.assertEqual(far["status"], "OUTSIDE_SEARCH_RADIUS")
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

    def test_spatial_rejects_nonfinite_coordinates(self):
        with self.assertRaises(HTTPError) as caught:
            _http_json(f"{self.base_url}/predict/spatial", {"lat": float("inf"), "lon": 35.5})
        self.assertEqual(caught.exception.code, 422)
        caught.exception.close()

    def test_repeated_requests_and_failure_recovery(self) -> None:
        from traffic_sensing.api import DEFAULT_CORRIDORS_CONFIG, midpoint_catalog

        config = json.loads(DEFAULT_CORRIDORS_CONFIG.read_text(encoding="utf-8"))
        leg_id, probe = next(iter(midpoint_catalog(config).items()))
        lon, lat = probe["point"]
        base_item = {
            "corridor_id": "c01_north_coastal_inbound",
            "age_minutes": 45.0,
            "last_delay_ratio": 1.4,
            "last_speed_kph": 26.0,
            "last_delay_delta": 0.1,
            "last_tier": 1,
        }
        # 20 consecutive scheduling + spatial requests succeed cleanly
        for i in range(10):
            st_s, sched = _http_json(
                f"{self.base_url}/predict/schedule",
                {"budget_calls": 1, "corridors": [{**base_item, "age_minutes": 10.0 + i}]},
            )
            self.assertEqual(st_s, 200)
            self.assertEqual(len(sched["selected_to_poll"]), 1)

            st_p, spat = _http_json(
                f"{self.base_url}/predict/spatial",
                {"lat": lat, "lon": lon, "highway": probe["highway"], "live_leg_delays": {leg_id: 1.5}},
            )
            self.assertEqual(st_p, 200)
            self.assertEqual(spat["status"], "INFERRED")

        # Stale probe -> abstains cleanly; fresh probe immediately afterward -> recovers to INFERRED
        _, stale = _http_json(
            f"{self.base_url}/predict/spatial",
            {"lat": lat, "lon": lon, "highway": probe["highway"], "live_leg_delays": {leg_id: 1.7}, "leg_ages_minutes": {leg_id: 61}},
        )
        self.assertEqual(stale["status"], "NO_USABLE_PROBES")
        self.assertIsNone(stale["estimated_delay_ratio"])
        _, recovered = _http_json(
            f"{self.base_url}/predict/spatial",
            {"lat": lat, "lon": lon, "highway": probe["highway"], "live_leg_delays": {leg_id: 1.7}, "leg_ages_minutes": {leg_id: 5}},
        )
        self.assertEqual(recovered["status"], "INFERRED")
        self.assertEqual(recovered["congestion_tier"], 2)

        # Malformed request (422) does not poison server state; next valid call recovers
        bad_req = urllib.request.Request(
            f"{self.base_url}/predict/spatial",
            data=b'{"lat": NaN, "lon": 35.5}',
            headers={"Content-Type": "application/json"},
        )
        with self.assertRaises(HTTPError) as err:
            urllib.request.urlopen(bad_req, timeout=5)
        self.assertEqual(err.exception.code, 422)
        err.exception.close()

        st_ok, h = _http_json(f"{self.base_url}/health")
        self.assertEqual(st_ok, 200)
        self.assertTrue(h["model_loaded"])
        self.observed = (
            f"`{stale['status']}` with no estimate, then `{recovered['status']}` with a fresh probe. "
            f"Malformed request returned HTTP {err.exception.code}. `/health` returned HTTP {st_ok}."
        )

    def test_startup_refuses_model_graph_mismatch(self) -> None:
        from traffic_sensing.api import DEFAULT_CORRIDORS_CONFIG

        config = json.loads(DEFAULT_CORRIDORS_CONFIG.read_text(encoding="utf-8"))
        bundle = joblib.load(self.model_path)
        bundle["corridors_version"] = config["corridors_version"]
        bundle["graph_version"] = f"{config['graph_version']}-mismatch"
        mismatched_model = self.model_path.with_name("mismatched_model.joblib")
        joblib.dump(bundle, mismatched_model)

        process = subprocess.run(
            [sys.executable, "-m", "uvicorn", "traffic_sensing.api:app",
             "--host", "127.0.0.1", "--port", "0"],
            env={**os.environ, "MODEL_PATH": str(mismatched_model)},
            capture_output=True, text=True, timeout=20, check=False,
        )
        self.assertNotEqual(process.returncode, 0, process.stderr)
        message = "Incompatible graph_version"
        self.assertIn(f"{message} in {mismatched_model}.", process.stderr)
        self.assertIn("Application startup failed", process.stderr)
        self.observed = f"Uvicorn exited with code {process.returncode} and reported `{message}`."

    def test_exported_map_contains_monitoring_panel(self) -> None:
        from traffic_sensing.corridor_map_export import _build_html_page

        html = _build_html_page(has_local_vendor=False)
        for token in (
            "Greater Beirut Corridors",
            "replay-budget",
            "replay-policy",
            "toggle-api-probe",
            "/predict/spatial",
            "Archived replay simulation",
        ):
            self.assertIn(token, html)


if __name__ == "__main__":
    unittest.main()
