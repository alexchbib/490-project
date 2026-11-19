from collections import Counter
from dataclasses import replace
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd

from traffic_sensing.aggregate_tari2ak import (
    CORE, WEATHER, HistoricalRoads, Settings, aggregate_windows, prepare, refresh_labels,
)
from traffic_sensing.import_tari2ak import file_hash
from traffic_sensing.map_matching import LocalMetres


class HistoricalAggregationTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.projection = LocalMetres(35.5, 33.9)
        self.region = {"type": "FeatureCollection", "features": [{"type": "Feature",
            "properties": {"role": "monitoring_extent"}, "geometry": {"type": "Polygon",
                "coordinates": [[self.projection.lonlat(p) for p in [(-50, -50), (700, -50), (700, 50), (-50, 50), (-50, -50)]]]}}]}
        self.street_path = self.root / "streets.geojson"
        self.write_streets()
        self.settings = Settings(cache_offsets=(1, 2))

    def write_streets(self, oneway="no", parallel=False):
        features = [{"type": "Feature", "id": "way/1", "properties": {"oneway": oneway},
                     "geometry": {"type": "LineString", "coordinates": [self.projection.lonlat(p) for p in [(0, 0), (600, 0)]]}}]
        if parallel:
            features.append({"type": "Feature", "id": "way/2", "properties": {},
                "geometry": {"type": "LineString", "coordinates": [self.projection.lonlat(p) for p in [(450, 2), (600, 2)]]}})
        self.street_path.write_text(json.dumps({"type": "FeatureCollection", "features": features}))

    def point(self, when, speed=30, x=100, y=0, course=90, street="way/1"):
        lon, lat = self.projection.lonlat((x, y))
        return {"source_street_id": street, "observed_at_utc": when, "longitude": lon, "latitude": lat,
                "course_degrees": course, "speed_kmh": speed}

    def window_points(self, speeds, missing=(), direction="forward"):
        rows = []
        base = pd.Timestamp("2018-01-01T08:00:00Z")
        for window, speed in enumerate(speeds):
            if window in missing:
                continue
            for minute, adjustment in [(9, -.5), (11, 0), (13, .5)]:
                rows.append({"unit_id": "way/1:segment:0:" + direction,
                    "observed_at_utc": base + pd.Timedelta(minutes=15 * window + minute),
                    "speed_kmh": speed + adjustment})
        return pd.DataFrame(rows)

    def test_geometry_course_oneway_and_parallel_ambiguity(self):
        self.write_streets(oneway="yes", parallel=True)
        roads = HistoricalRoads(self.street_path, self.region)
        frame = pd.DataFrame([
            self.point("2018-01-01T08:00:00Z"),
            self.point("2018-01-01T08:01:00Z", y=30),
            self.point("2018-01-01T08:02:00Z", course=0),
            self.point("2018-01-01T08:03:00Z", course=270),
            self.point("2018-01-01T08:04:00Z", x=500, y=1),
            self.point("2018-01-01T08:05:00Z", speed=200),
            self.point("2018-01-01T08:06:00Z", street="missing"),
        ])
        counts = Counter()
        screened = roads.screen(frame, self.settings, counts)
        self.assertEqual(len(screened), 1)
        self.assertEqual(screened.unit_id.iloc[0], "way/1:segment:0:forward")
        for key in ["too_far_from_assigned_street", "course_not_aligned", "oneway_conflict_or_dynamic_direction",
                    "ambiguous_parallel_or_overlapping_street", "invalid_values_or_speed_above_cap", "street_geometry_missing_or_outside_region"]:
            self.assertEqual(counts[key], 1, key)

    def test_opposite_directions_and_spatial_segments_remain_separate(self):
        roads = HistoricalRoads(self.street_path, self.region)
        frame = pd.DataFrame([self.point("2018-01-01T08:00Z", speed=10),
            self.point("2018-01-01T08:01Z", speed=60, course=270),
            self.point("2018-01-01T08:02Z", x=300)])
        result = roads.screen(frame, self.settings, Counter())
        self.assertEqual(set(result.unit_id), {"way/1:segment:0:forward", "way/1:segment:0:reverse", "way/1:segment:1:forward"})

    def test_zero_length_historical_geometry_is_withheld_and_counted(self):
        data = json.loads(self.street_path.read_text())
        coordinate = self.projection.lonlat((100, 0))
        data["features"].append({"type": "Feature", "id": "way/broken", "properties": {},
            "geometry": {"type": "LineString", "coordinates": [coordinate, coordinate]}})
        self.street_path.write_text(json.dumps(data))
        roads = HistoricalRoads(self.street_path, self.region)
        self.assertEqual(roads.catalog_counts["invalid_or_zero_length_geometry"], 1)
        self.assertNotIn("way/broken", roads.lookup)

    def test_minute_balancing_prevents_burst_domination(self):
        points = self.window_points([30])
        burst = pd.concat([points.iloc[[0]]] * 100, ignore_index=True)
        burst.speed_kmh = 50
        result = aggregate_windows(pd.concat([points, burst]), self.settings).iloc[0]
        self.assertAlmostEqual(result.median_speed_kmh, 30.5)
        self.assertEqual(result.occupied_minutes, 3)
        self.assertEqual(result.sample_count, 103)
        self.assertTrue(result.supported)

    def test_support_screens_count_span_freshness_and_dispersion(self):
        settings = self.settings
        points = self.window_points([30])
        self.assertTrue(aggregate_windows(points, settings).supported.iloc[0])
        self.assertEqual(aggregate_windows(points.iloc[:2], settings).quality_status.iloc[0], "too_few_occupied_minutes")
        short = points.copy()
        short.observed_at_utc = pd.to_datetime(["2018-01-01T08:09:59Z", "2018-01-01T08:10:01Z", "2018-01-01T08:11:01Z"])
        self.assertEqual(aggregate_windows(short, settings).quality_status.iloc[0], "too_short_sample_span")
        old = points.copy()
        old.observed_at_utc -= pd.Timedelta(minutes=7)
        self.assertEqual(aggregate_windows(old, settings).quality_status.iloc[0], "last_sample_too_old")
        mixed = points.copy()
        mixed.speed_kmh = [0, 30, 90]
        self.assertEqual(aggregate_windows(mixed, settings).quality_status.iloc[0], "speed_dispersion_too_high")

    def test_labels_use_absolute_and_relative_changes_and_withhold_uncertainty(self):
        settings = replace(self.settings, cache_offsets=(1,))
        windows = aggregate_windows(self.window_points([30, 31, 10]), settings)
        examples, diagnostics = refresh_labels(windows, settings)
        self.assertEqual(examples.refresh_needed.tolist(), [0, 1])
        self.assertEqual(diagnostics["candidate_pairs"], 2)
        wide = windows.iloc[:2].copy()
        wide.loc[wide.index[0], ["q25_speed_kmh", "q75_speed_kmh"]] = [29, 31]
        wide.loc[wide.index[1], ["median_speed_kmh", "q25_speed_kmh", "q75_speed_kmh"]] = [20, 19, 21]
        examples, diagnostics = refresh_labels(wide, settings)
        self.assertTrue(examples.empty)
        self.assertEqual(diagnostics["uncertain_change_pairs_withheld"], 1)
        high = aggregate_windows(self.window_points([100, 80]), settings)
        examples, _ = refresh_labels(high, settings)
        self.assertEqual(examples.refresh_needed.tolist(), [0])  # 20 km/h below the 30% threshold.

    def test_labels_do_not_bridge_missing_or_rejected_windows(self):
        for windows in [aggregate_windows(self.window_points([30, 30, 10], missing=(1,)), self.settings),
                        aggregate_windows(self.window_points([30, 30, 10]), self.settings)]:
            windows.loc[windows.window_start_utc.eq(pd.Timestamp("2018-01-01T08:15Z")), "supported"] = False
            examples, _ = refresh_labels(windows, self.settings)
            self.assertTrue(examples.empty)

    def test_target_changes_do_not_enter_features_and_offsets_share_one_weight(self):
        unchanged = aggregate_windows(self.window_points([30, 30, 30]), self.settings)
        changed = aggregate_windows(self.window_points([30, 30, 10]), self.settings)
        baseline, _ = refresh_labels(unchanged, self.settings)
        result, _ = refresh_labels(changed, self.settings)
        target = result.decision_at_utc.max()
        pd.testing.assert_frame_equal(baseline.loc[baseline.decision_at_utc.eq(target), CORE + WEATHER].reset_index(drop=True),
                                      result.loc[result.decision_at_utc.eq(target), CORE + WEATHER].reset_index(drop=True))
        self.assertTrue(np.allclose(result.groupby("target_id").sample_weight.sum(), 1))
        self.assertTrue((result.cached_window_end_utc <= result.target_window_start_utc).all())
        self.assertTrue((result.age_minutes > 0).all())

    def test_weather_is_rejoined_at_decision_and_never_uses_a_later_hour(self):
        windows = aggregate_windows(self.window_points([30, 10]), self.settings)
        weather = pd.DataFrame({"rain_previous_hour": [0, 1], "rain_onset_previous_hour": [0, 1]},
            index=pd.to_datetime(["2018-01-01T08:00Z", "2018-01-01T09:00Z"]))
        result, _ = refresh_labels(windows, self.settings, weather)
        self.assertEqual(result.rain_condition.tolist(), [0])
        self.assertEqual(result.weather_age_minutes.tolist(), [30])

    def test_completed_export_deduplicates_across_chunks_and_keeps_unknown_windows(self):
        imported = self.root / "imported"
        imported.mkdir()
        (imported / "region.geojson").write_text(json.dumps(self.region))
        records = [self.point(row.observed_at_utc, speed=row.speed_kmh)
                   for row in self.window_points([30, 10]).itertuples()]
        records.append(records[0].copy())
        pd.DataFrame(records).to_csv(imported / "traffic_points.csv", index=False)
        (imported / "report.json").write_text(json.dumps({"counts": {"retained_rows": len(records)},
            "source_files": {"streets": {"path": str(self.street_path), "sha256": file_hash(self.street_path)}}}))
        output = self.root / "prepared"
        report = prepare(imported, output, settings=self.settings, chunksize=2)
        self.assertEqual(report["point_counts"]["exact_duplicate_points"], 1)
        self.assertEqual(report["supported_windows"], 2)
        self.assertEqual(report["examples"], 1)
        self.assertEqual(report["label_counts"], {"1": 1})
        self.assertFalse(report["historical_traffic_available_at_verified"])
        self.assertFalse(report["trained_model"])
        frame = pd.read_csv(output / "refresh_examples.csv")
        self.assertNotIn("available_at", frame.columns)
        self.assertNotIn("speed_level", frame.columns)
        with self.assertRaisesRegex(ValueError, "Output exists"):
            prepare(imported, output)

    def test_invalid_settings_are_rejected(self):
        for settings in [replace(self.settings, cache_offsets=(0,)), replace(self.settings, window_minutes=17),
                         replace(self.settings, maximum_angle_degrees=90), replace(self.settings, relative_change=1)]:
            with self.assertRaises(ValueError):
                settings.validate()

    def test_empty_labels_are_a_completed_result_not_fabricated_negatives(self):
        imported = self.root / "sparse_import"
        imported.mkdir()
        (imported / "region.geojson").write_text(json.dumps(self.region))
        pd.DataFrame([self.point("2018-01-01T08:13:00Z")]).to_csv(imported / "traffic_points.csv", index=False)
        (imported / "report.json").write_text(json.dumps({"counts": {"retained_rows": 1},
            "source_files": {"streets": {"path": str(self.street_path), "sha256": file_hash(self.street_path)}}}))
        output = self.root / "sparse_result"
        report = prepare(imported, output, settings=self.settings)
        self.assertEqual(report["examples"], 0)
        self.assertEqual(report["supported_windows"], 0)
        self.assertFalse(report["both_label_classes_present"])
        self.assertEqual(report["label_counts"], {})
        self.assertTrue(pd.read_csv(output / "refresh_examples.csv").empty)


if __name__ == "__main__":
    unittest.main()
