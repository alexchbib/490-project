import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import networkx as nx
from shapely.geometry import LineString

from test_road_graph import fixture_graph
from traffic_sensing.beirut_corridors import (
    DEFAULT_CORRIDORS_PATH,
    build_beirut_corridors,
    compute_edge_midpoint_and_bearing,
)
from traffic_sensing.corridor_collector import (
    build_apify_directions_payload,
    build_mapbox_request_url,
    collect_snapshot,
    parse_apify_directions_items,
    parse_mapbox_corridor_response,
    parse_open_meteo_payload,
    redact_secrets,
)
from traffic_sensing.road_graph import haversine_m, load_road_graph


class CorridorPipelineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.corridors_data = json.loads(DEFAULT_CORRIDORS_PATH.read_text(encoding="utf-8"))

    def test_bearing_and_midpoint_geometry(self):
        # Straight line heading due North -> bearing ~ 0 deg
        north_line = LineString([(35.50, 33.80), (35.50, 33.81)])
        lat, lon, bearing = compute_edge_midpoint_and_bearing(north_line)
        self.assertAlmostEqual(lat, 33.805, places=4)
        self.assertAlmostEqual(lon, 35.50, places=4)
        self.assertIn(bearing, (0, 360))

        # Straight line heading due East -> bearing ~ 90 deg
        east_line = LineString([(35.50, 33.80), (35.51, 33.80)])
        _, _, east_bearing = compute_edge_midpoint_and_bearing(east_line)
        self.assertLessEqual(abs(east_bearing - 90), 1)

    def test_generated_corridors_use_mid_segments_and_valid_bearings(self):
        self.assertGreaterEqual(self.corridors_data["corridor_count"], 55)
        self.assertLessEqual(self.corridors_data["corridor_count"], 80)
        self.assertGreaterEqual(self.corridors_data["total_legs"], 350)
        self.assertGreater(self.corridors_data["median_checkpoint_junction_clearance_m"], 25.0)
        strata = {c.get("stratum") for c in self.corridors_data["corridors"]}
        self.assertEqual(strata, {"backbone_v1", "arterial_greedy", "tertiary_greedy"})
        backbone_count = sum(1 for c in self.corridors_data["corridors"] if c.get("stratum") == "backbone_v1")
        self.assertEqual(backbone_count, 30)
        ids = set()
        for c in self.corridors_data["corridors"]:
            self.assertIn(c["checkpoint_count"], range(4, 11))
            self.assertEqual(c["leg_count"], c["checkpoint_count"] - 1)
            for cp in c["checkpoints"]:
                self.assertTrue(0 <= cp["bearing_deg"] < 360)
                self.assertGreater(cp["min_junction_clearance_m"], 5.0)
            for leg in c["legs"]:
                self.assertNotIn(leg["leg_id"], ids)
                ids.add(leg["leg_id"])
                self.assertGreater(leg["expected_distance_m"], 0)
                self.assertGreater(leg["expected_free_flow_sec"], 0)
                self.assertIn(leg.get("road_class"), ("arterial", "tertiary", "local"))

    def test_mapbox_url_bearings_45_and_normalization_with_live_probe_pct_and_detour(self):
        corridor = self.corridors_data["corridors"][0]
        url = build_mapbox_request_url(corridor, "pk.eyJTESTSECRET", bearing_tolerance_deg=45)
        self.assertIn("mapbox/driving-traffic/", url)
        self.assertIn("bearings=", url)
        self.assertIn("%2C45", url)
        self.assertNotIn("pk.eyJTESTSECRET", redact_secrets(url, ("pk.eyJTESTSECRET",)))

        fake_legs = []
        for idx, leg_spec in enumerate(corridor["legs"]):
            dist = leg_spec["expected_distance_m"] * (1.25 if idx == 0 else 1.0)
            fake_legs.append(
                {
                    "distance": dist,
                    "duration": leg_spec["expected_free_flow_sec"] * 1.4,
                    "annotation": {
                        "congestion": ["low", "moderate", "unknown", "unknown"] if idx == 0 else ["unknown", "unknown"],
                        "congestion_numeric": [10, 40, None, None] if idx == 0 else [None, None],
                    },
                }
            )
        fake_payload = {
            "code": "Ok",
            "routes": [
                {
                    "duration": sum(l["duration"] for l in fake_legs),
                    "duration_typical": sum(l["duration"] for l in fake_legs) * 0.85,
                    "legs": fake_legs,
                }
            ],
        }
        rows = parse_mapbox_corridor_response(
            fake_payload,
            corridor,
            self.corridors_data["corridors_version"],
            "20261123T100000Z",
            "2026-11-23T10:00:00+00:00",
            "2026-11-23T10:00:01+00:00",
        )
        self.assertEqual(len(rows), len(corridor["legs"]))
        self.assertTrue(rows[0]["detour_flag"])
        self.assertFalse(rows[1]["detour_flag"])
        self.assertEqual(rows[0]["live_probe_pct"], 0.5)
        self.assertEqual(rows[1]["live_probe_pct"], 0.0)
        self.assertEqual(rows[0]["mean_congestion_numeric"], 25.0)

    def test_apify_batch_payload_and_leg_parsing(self):
        subset = self.corridors_data["corridors"][:2]
        payload = build_apify_directions_payload(subset)
        self.assertEqual(len(payload["routes"]), 2)
        self.assertEqual(payload["modes"], ["driving"])
        self.assertEqual(len(payload["routes"][0]["waypoints"]), subset[0]["checkpoint_count"] - 2)

        items = [
            {
                "legs": [
                    {
                        "duration": {"value": int(leg["expected_free_flow_sec"] * 1.5)},
                        "distance": {"value": int(leg["expected_distance_m"])},
                    }
                    for leg in c["legs"]
                ]
            }
            for c in subset
        ]
        rows = parse_apify_directions_items(
            items,
            subset,
            self.corridors_data["corridors_version"],
            "20261123T100000Z",
            "2026-11-23T10:00:00+00:00",
            "2026-11-23T10:00:10+00:00",
        )
        self.assertEqual(len(rows), sum(len(c["legs"]) for c in subset))
        self.assertEqual(rows[0]["cost_units"], 1)
        self.assertEqual(rows[1]["cost_units"], 0)

    def test_open_meteo_weather_parsing_and_missing_fallback(self):
        rainy = parse_open_meteo_payload(
            {
                "current": {
                    "time": "2026-11-23T10:00",
                    "temperature_2m": 18.4,
                    "relative_humidity_2m": 78,
                    "precipitation": 1.2,
                    "rain": 1.2,
                    "weather_code": 61,
                    "wind_speed_10m": 12.5,
                }
            },
            "snap1",
            "2026-11-23T10:01:00+00:00",
        )
        self.assertEqual(rainy["rain_condition"], 1)
        self.assertEqual(rainy["weather_missing"], 0)

        missing = parse_open_meteo_payload({}, "snap1", "2026-11-23T10:01:00+00:00")
        self.assertEqual(missing["weather_missing"], 1)
        self.assertEqual(missing["rain_condition"], 0)

    def test_dry_run_and_monthly_cap_guard(self):
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "live"
            dry = collect_snapshot(
                provider="mapbox",
                corridor_ids=[self.corridors_data["corridors"][0]["corridor_id"]],
                output_dir=out_dir,
                execute=False,
            )
            self.assertFalse(dry["executed"])
            self.assertFalse((out_dir / "observations.csv").exists())

            # Exceeding monthly cap fails closed before any HTTP call
            out_dir.mkdir(parents=True, exist_ok=True)
            from datetime import datetime, timezone
            month_now = datetime.now(timezone.utc).strftime("%Y-%m")
            (out_dir / "runs.jsonl").write_text(
                json.dumps({"provider": "mapbox", "started_at": f"{month_now}-01T10:00:00+00:00", "requests_made": 8999}) + "\n",
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "monthly safety cap"):
                collect_snapshot(
                    provider="mapbox",
                    corridor_ids=[c["corridor_id"] for c in self.corridors_data["corridors"][:2]],
                    output_dir=out_dir,
                    execute=True,
                    max_monthly_requests=9000,
                )

    def test_mapbox_concurrent_collection_preserves_order_and_aggregates_errors(self):
        subset = [c["corridor_id"] for c in self.corridors_data["corridors"][:4]]

        def _fake_fetch(corridor, token, corridors_version, snapshot_id):
            cid = corridor["corridor_id"]
            if cid == subset[2]:
                raise RuntimeError("transient timeout")
            row = {
                "snapshot_id": snapshot_id,
                "provider": "mapbox",
                "corridors_version": corridors_version,
                "corridor_id": cid,
                "leg_id": corridor["legs"][0]["leg_id"],
                "leg_index": 0,
                "sector": corridor["sector"],
                "direction": corridor["direction"],
                "dominant_highway": corridor["legs"][0]["dominant_highway"],
                "request_started_at": "2026-11-24T15:00:00+00:00",
                "available_at": "2026-11-24T15:00:01+00:00",
                "duration_sec": 100.0,
                "typical_duration_sec": 95.0,
                "expected_free_flow_sec": corridor["legs"][0]["expected_free_flow_sec"],
                "distance_m": corridor["legs"][0]["expected_distance_m"],
                "expected_distance_m": corridor["legs"][0]["expected_distance_m"],
                "detour_pct": 0.0,
                "detour_flag": False,
                "live_speed_kph": 30.0,
                "live_probe_pct": 0.8,
                "cong_low": 2,
                "cong_moderate": 1,
                "cong_heavy": 0,
                "cong_severe": 0,
                "cong_unknown": 0,
                "mean_congestion_numeric": 20.0,
                "bearing_fallback": False,
                "cost_units": 1,
                "status": "SUCCEEDED",
            }
            return [row], {"corridor_id": cid}, 1

        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "concurrent"
            with (
                patch.dict("os.environ", {"MAPBOX_ACCESS_TOKEN": "pk.eyJFAKE"}, clear=False),
                patch(
                    "traffic_sensing.corridor_collector.fetch_open_meteo_weather",
                    return_value=({"snapshot_id": "s1", "weather_missing": 0, "rain_condition": 0}, {}),
                ),
                patch("traffic_sensing.corridor_collector.fetch_mapbox_corridor", side_effect=_fake_fetch),
            ):
                res = collect_snapshot(
                    provider="mapbox",
                    corridor_ids=subset,
                    output_dir=out_dir,
                    execute=True,
                    max_workers=5,
                )
            self.assertTrue(res["executed"])
            self.assertEqual(res["requests_made"], 4)
            self.assertEqual(res["legs_saved"], 3)
            self.assertEqual(len(res["errors"]), 1)
            csv_lines = (out_dir / "observations.csv").read_text(encoding="utf-8").splitlines()
            saved_cids = [line.split(",")[3] for line in csv_lines[1:]]
            self.assertEqual(saved_cids, [subset[0], subset[1], subset[3]])


if __name__ == "__main__":
    unittest.main()
