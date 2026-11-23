import json
from pathlib import Path
import tempfile
import subprocess
import sys
import unittest
from unittest.mock import patch
import pandas as pd

from traffic_sensing.apify_runtime import run_dataset
from traffic_sensing.collected import normalize_traffic, normalize_weather, weather_context
from traffic_sensing.prepare_collected import build_examples
from traffic_sensing.prepare_collected import REAL_FEATURES
from traffic_sensing.recommend_collected import choose_areas
from traffic_sensing.train_collected import chronological_masks


def metadata(actor="traffic", start="2026-10-25T09:00:00Z", available="2026-10-25T09:01:00Z"):
    return {"actor": "romy~google-maps-traffic-scraper" if actor == "traffic" else "epctex~weather-scraper",
            "input": {"lat": "33.89", "lon": "35.5", "radius": 0, "zoom": 17, "seconds": -1}
            if actor == "traffic" else {"units": "metric", "timeFrame": "today"},
            "request_started_at": start, "response_received_at": available}


def feature(level=1):
    return {"type": "Feature", "geometry": {"type": "LineString", "coordinates": [[35.5, 33.89], [35.51, 33.9]]},
            "properties": {"speed_level": level}}


def weather_row(**extra):
    return {"city": "Beirut", "country": "Lebanon", "time": "2026-10-25T09:00:00Z",
            "temperature": 22, "humidity": 70, "windSpeed": 8, "forecast": "Rain", **extra}


class CollectedTests(unittest.TestCase):
    def test_regularized_selection_ignores_final_test_labels(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            rows = []
            for step in range(12 * 24):
                decision = pd.Timestamp("2026-10-03T00:00:00Z") + pd.Timedelta(hours=step)
                for interval, age in [("a", 5), ("b", 120)]:
                    row = dict.fromkeys(REAL_FEATURES, 0.)
                    row.update(age_minutes=age, last_speed_level=1, interval_id=interval,
                               decision_at=decision.isoformat(),
                               label_available_at=(decision + pd.Timedelta(minutes=1)).isoformat(),
                               refresh_needed=int(age > 30))
                    rows.append(row)
            frame = pd.DataFrame(rows)
            selections = []
            for changed_test in [False, True]:
                output = root / str(changed_test)
                current = frame.copy()
                if changed_test:
                    mask = pd.to_datetime(current.decision_at, utc=True) >= pd.Timestamp("2026-10-13T00:00:00Z")
                    current.loc[mask, "refresh_needed"] = 1 - current.loc[mask, "refresh_needed"]
                path = root / "examples.csv"
                current.to_csv(path, index=False)
                run = subprocess.run([sys.executable, "-m", "traffic_sensing.train_collected",
                    "--examples", str(path), "--train-before", "2026-10-10T00:00:00Z",
                    "--test-from", "2026-10-13T00:00:00Z", "--output", str(output)],
                    capture_output=True, text=True)
                self.assertEqual(run.returncode, 0, run.stderr)
                report = json.loads((output / "metrics.json").read_text())
                self.assertTrue(report["data_sufficient_for_selection"])
                self.assertEqual(report["candidates"]["with_weather"]["model_type"], "regularized_random_forest")
                selections.append(report["selected_candidate"])
            self.assertEqual(selections, ["without_weather", "without_weather"])

    def test_offline_capture_to_model_to_recommendation_workflow(self):
        # Generated fixtures only. No token, internet call, or real-world result.
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            captures = root / "captures"
            captures.mkdir()
            for index in range(24):
                start = pd.Timestamp("2026-10-20T00:00:00Z") + pd.Timedelta(hours=index * 3)
                for source in ["traffic", "weather"]:
                    capture = start if source == "traffic" else start - pd.Timedelta(minutes=15)
                    meta = metadata(source, capture.isoformat(), (capture + pd.Timedelta(minutes=1)).isoformat())
                    value = [feature(1 if index % 4 < 2 else 4)] if source == "traffic" else [
                        weather_row(time=capture.isoformat(), forecast="Rain" if index % 4 >= 2 else "Sunny")]
                    path = captures / f"{source}_{index:02d}.json"
                    path.write_text(json.dumps(value))
                    path.with_suffix(".metadata.json").write_text(json.dumps(meta))
            prepared, models = root / "prepared", root / "models"
            commands = [
                ["traffic_sensing.prepare_collected", "--captures", str(captures), "--output", str(prepared)],
                ["traffic_sensing.train_collected", "--examples", str(prepared / "training_examples.csv"),
                 "--train-before", "2026-10-21T00:00:00Z", "--test-from", "2026-10-22T00:00:00Z",
                 "--output", str(models)],
                ["traffic_sensing.recommend_collected", "--data", str(prepared),
                 "--model", str(models / "selected.joblib"), "--budget-tiles", "1",
                 "--at", "2026-10-22T21:02:00Z", "--output", str(root / "recommendation.json")],
                ["traffic_sensing.recommend_collected", "--data", str(prepared),
                 "--model", str(models / "selected.joblib"), "--budget-tiles", "9",
                 "--remaining-daily-tiles", "0", "--at", "2026-10-22T21:02:00Z",
                 "--output", str(root / "zero_budget.json")]]
            for command in commands:
                completed = subprocess.run([sys.executable, "-m", *command], capture_output=True, text=True)
                self.assertEqual(completed.returncode, 0, completed.stderr)
            result = json.loads((root / "recommendation.json").read_text())
            self.assertFalse(result["executed"])
            self.assertEqual(result["model_mode"], "constant_prior")
            self.assertFalse(result["data_sufficient_for_selection"])
            self.assertLessEqual(result["planned_tiles"], 1)
            self.assertEqual(result["weather_context"]["weather_missing"], 0)
            metrics = json.loads((models / "metrics.json").read_text())
            self.assertLess(metrics["training_weather_missing_fraction"], 1)
            self.assertFalse(metrics["data_sufficient_for_selection"])
            self.assertEqual(metrics["selected_candidate"], "constant_baseline")
            self.assertEqual(json.loads((root / "zero_budget.json").read_text())["planned_tiles"], 0)

    def test_duplicate_geometry_is_not_extra_coverage_and_conflicts_are_unknown(self):
        rows, report = normalize_traffic([feature(), feature()], metadata())
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["expected_tiles"], 1)
        self.assertEqual(report["duplicate_intervals"], 1)
        rows, report = normalize_traffic([feature(1), feature(4)], metadata())
        self.assertEqual(rows, [])
        self.assertEqual(report["conflicting_intervals"], 1)

    def test_weekly_pattern_cannot_become_a_live_training_reference(self):
        meta = metadata()
        meta["input"]["seconds"] = 86400
        with self.assertRaisesRegex(ValueError, "Weekly-pattern"):
            normalize_traffic([feature()], meta)
        with self.assertRaisesRegex(ValueError, "weekly-pattern"):
            normalize_traffic({"type": "FeatureCollection", "metadata": {"seconds_in_week": 123},
                               "features": [feature()]}, metadata())

    def test_weather_rejects_day_night_wrong_location_and_future_values(self):
        rows, report = normalize_weather([weather_row(temperature="24/16"), weather_row(city="Tripoli"),
            weather_row(time="2026-10-26T09:00:00Z"), weather_row()], metadata("weather"))
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["rain_condition"], 1)
        self.assertEqual(report["ignored"], 3)

    def test_weather_is_missing_until_available_and_after_expiry(self):
        rows, _ = normalize_weather([weather_row()], metadata("weather"))
        self.assertEqual(weather_context(rows, "2026-10-25T09:00:30Z")["weather_missing"], 1)
        self.assertEqual(weather_context(rows, "2026-10-25T09:02:00Z")["weather_missing"], 0)
        self.assertEqual(weather_context(rows, "2026-10-25T11:00:00Z")["weather_missing"], 1)

    def test_rain_onset_uses_only_prior_available_weather(self):
        earlier, _ = normalize_weather([weather_row(forecast="Sunny", time="2026-10-25T08:30:00Z")],
            metadata("weather", "2026-10-25T08:30:00Z", "2026-10-25T08:31:00Z"))
        later, _ = normalize_weather([weather_row()], metadata("weather"))
        self.assertEqual(weather_context(earlier + later, "2026-10-25T09:02:00Z")["rain_onset"], 1)
        self.assertEqual(weather_context(earlier + later, "2026-10-25T08:50:00Z")["rain_condition"], 0)

    def test_training_features_never_use_target_traffic_or_late_weather(self):
        first, _ = normalize_traffic([feature(1)], metadata())
        later, _ = normalize_traffic([feature(4)], metadata(start="2026-10-25T09:15:00Z", available="2026-10-25T09:16:00Z"))
        future, _ = normalize_weather([weather_row(time="2026-10-25T09:15:00Z")],
            metadata("weather", "2026-10-25T09:15:00Z", "2026-10-25T09:20:00Z"))
        examples = build_examples(first + later, future)
        self.assertEqual(len(examples), 1)
        self.assertEqual(examples[0]["last_speed_level"], 1)
        self.assertEqual(examples[0]["refresh_needed"], 1)
        self.assertEqual(examples[0]["weather_missing"], 1)

    def test_training_cutoffs_exclude_labels_not_available_at_boundary(self):
        frame = pd.DataFrame({"decision_at": ["2026-10-25T08:00:00Z", "2026-10-25T09:30:00Z"],
                              "label_available_at": ["2026-10-25T09:01:00Z", "2026-10-25T09:31:00Z"]})
        masks = chronological_masks(frame, "2026-10-25T09:00:00Z", "2026-10-25T10:00:00Z")
        self.assertEqual(masks["train"].tolist(), [False, False])
        self.assertEqual(masks["validation"].tolist(), [False, True])

    def test_recommendation_respects_tile_cost_and_marginal_overlap(self):
        actions = [{"action_id": "a", "expected_tiles": 1, "intervals": ["x", "y"]},
                   {"action_id": "b", "expected_tiles": 1, "intervals": ["x", "y"]},
                   {"action_id": "c", "expected_tiles": 1, "intervals": ["z"]}]
        selected, remaining = choose_areas(actions, {"x": 1, "y": 1, "z": 1}, 2)
        self.assertEqual([a["action_id"] for a in selected], ["a", "c"])
        self.assertEqual(remaining, 0)

    def test_actor_run_cap_and_id_are_persisted_without_credentials(self):
        run = {"id": "run1", "status": "SUCCEEDED", "defaultDatasetId": "dataset1", "usageTotalUsd": .001}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "capture.json"
            with patch("traffic_sensing.apify_runtime.api_request", side_effect=[{"data": run}, [feature()]]) as api:
                result = run_dataset("romy~google-maps-traffic-scraper", {"seconds": -1}, path, "secret", .02)
            self.assertIn("maxTotalChargeUsd=0.02", api.call_args_list[0].args[0])
            self.assertEqual(result["run_id"], "run1")
            self.assertNotIn("secret", path.with_suffix(".metadata.json").read_text())

    def test_poll_failure_preserves_run_id_and_never_restarts(self):
        run = {"id": "run1", "status": "RUNNING"}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "capture.json"
            with patch("traffic_sensing.apify_runtime.api_request", side_effect=[{"data": run}, TimeoutError]) as api:
                with self.assertRaises(RuntimeError):
                    run_dataset("actor", {}, path, "secret")
                self.assertEqual(api.call_count, 2)
            saved = json.loads(path.with_suffix(".metadata.json").read_text())
            self.assertEqual(saved["run_id"], "run1")
            self.assertEqual(saved["client_error_type"], "TimeoutError")


if __name__ == "__main__":
    unittest.main()
