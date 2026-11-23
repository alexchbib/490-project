import csv
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

import pandas as pd

from traffic_sensing.import_tari2ak import import_dataset


class TariakImportTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.csv = self.root / "velocities.csv"
        self.streets = self.root / "streets.geojson"
        self.region = self.root / "region.geojson"
        self.output = self.root / "filtered"
        self.region.write_text(json.dumps({"type": "FeatureCollection", "features": [{
            "type": "Feature", "properties": {"role": "monitoring_extent"}, "geometry": {
                "type": "Polygon", "coordinates": [[[35, 33], [36, 33], [35, 34], [35, 33]]]}}]}))
        self.streets.write_text(json.dumps({"type": "FeatureCollection", "features": [{
            "type": "Feature", "id": "way/1", "properties": {"@id": "way/1"},
            "geometry": {"type": "LineString", "coordinates": [[34.9, 33.2], [35.5, 33.2]]}}]}))

    def write_rows(self, rows, documented_header=False):
        with self.csv.open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["Date", "Time", "Coordinate (Lon, Lat)" if documented_header else "Coordinate\t (Lon, Lat)",
                             "Course", "Velocity", "StreetID" if documented_header else "OSM ID"])
            writer.writerows(rows)

    def run_import(self, **options):
        return import_dataset(self.csv, self.streets, self.output, self.region, **options)

    def test_polygon_units_unknown_heading_and_coverage_across_chunks(self):
        self.write_rows([
            ["2015-03-20", "10:00:00", "35.2,33.2", "-1", "10", "way/1"],
            ["2015-03-20", "10:01:00", "35.8,33.8", "90", "20", "way/1"],  # In bbox, outside triangle.
            ["2015-03-21", "10:00:00", "35.0,33.2", "360", "0", "way/1"],  # Polygon boundary.
            ["2015-03-21", "10:01:00", "35.2,33.2", "90", "5", "way/2"],
        ])
        digest = hashlib.sha256(self.csv.read_bytes()).hexdigest()
        report = self.run_import(chunksize=1, expected_sha256=digest)
        self.assertEqual(report["counts"]["retained_rows"], 3)
        self.assertEqual(report["counts"]["outside_region"], 1)
        self.assertEqual(report["counts"]["retained_unknown_course"], 1)
        self.assertEqual(report["observed_streets"], 2)
        self.assertEqual(report["observed_days"], 2)
        self.assertEqual(report["referenced_streets_missing_geometry"], ["way/2"])
        points = pd.read_csv(self.output / "traffic_points.csv")
        self.assertEqual(points.speed_kmh.tolist(), [36, 0, 18])
        self.assertEqual(points.source_record_number.tolist(), [2, 4, 5])
        self.assertTrue(points.course_degrees.isna().iloc[0])
        self.assertEqual(points.observed_at_utc.iloc[0], "2015-03-20 08:00:00+00:00")
        roads = pd.read_csv(self.output / "coverage_by_street.csv").set_index("source_street_id")
        self.assertEqual(roads.loc["way/1", "observed_days"], 2)
        self.assertEqual(roads.loc["way/1", "sample_count"], 2)
        clipped = json.loads((self.output / "streets.geojson").read_text())
        self.assertEqual(clipped["features"][0]["geometry"]["coordinates"][0], [35, 33.2])
        self.assertFalse(report["trained_model"])
        self.assertFalse(report["historical_traffic_available_at_verified"])

    def test_dst_and_malformed_records_are_rejected_without_guessing(self):
        self.write_rows([
            ["2015-03-29", "00:30:00", "35.2,33.2", "90", "10", "way/1"],  # Nonexistent.
            ["2015-10-24", "23:30:00", "35.2,33.2", "90", "10", "way/1"],  # Ambiguous.
            ["bad-date", "12:30:00", "35.2,33.2", "90", "10", "way/1"],
            ["2015-03-20", "12:30:00", "35.2,33.2", "90", "-5", "way/1"],
            ["2015-03-20", "12:30:00", "35.2,33.2,7", "90", "10", "way/1"],
            ["2015-03-20", "12:30:00", "nan,33.2", "90", "10", "way/1"],
            ["2015-03-20", "12:30:00", "35.2,33.2", "90", "10", "way/1"],
        ], documented_header=True)
        report = self.run_import()
        counts = report["counts"]
        self.assertEqual(counts["ambiguous_or_nonexistent_local_time"], 2)
        self.assertEqual(counts["invalid_local_timestamp"], 1)
        self.assertEqual(counts["invalid_speed_or_missing_street"], 1)
        self.assertEqual(counts["invalid_coordinates"], 2)
        self.assertEqual(counts["retained_rows"], 1)
        self.assertEqual(counts["input_rows"], sum(counts[k] for k in ["ambiguous_or_nonexistent_local_time",
            "invalid_local_timestamp", "invalid_speed_or_missing_street", "invalid_coordinates", "outside_region", "retained_rows"]))

    def test_weather_uses_completed_hour_and_preserves_missing_hours(self):
        self.write_rows([
            ["2015-03-20", "10:45:00", "35.2,33.2", "90", "10", "way/1"],
            ["2015-03-20", "12:45:00", "35.2,33.2", "90", "10", "way/1"],
        ])
        weather = self.root / "weather.csv"
        weather.write_text("valid_at_utc,precipitation_mm_previous_hour,rain_previous_hour,rain_onset_previous_hour\n"
                           "2015-03-20T08:00:00Z,0,0,0\n2015-03-20T09:00:00Z,4,1,1\n")
        report = self.run_import(weather=weather)
        points = pd.read_csv(self.output / "traffic_points.csv")
        self.assertEqual(points.rain_previous_hour.iloc[0], 0)
        self.assertEqual(points.weather_age_minutes.iloc[0], 45)
        self.assertTrue(points.rain_previous_hour.isna().iloc[1])
        self.assertEqual(report["counts"]["retained_without_weather_hour"], 1)
        self.assertIn("retrospective", report["weather_join"])
        self.assertFalse(report["historical_weather_available_at_verified"])
        self.assertNotIn("available_at", points.columns)

    def test_refuses_lfs_pointer_bad_checksum_and_existing_outputs(self):
        self.csv.write_text("version https://git-lfs.github.com/spec/v1\n")
        with self.assertRaisesRegex(ValueError, "Git LFS pointer"):
            self.run_import()
        self.write_rows([["2015-03-20", "10:00:00", "35.2,33.2", "90", "10", "way/1"]])
        with self.assertRaisesRegex(ValueError, "checksum"):
            self.run_import(expected_sha256="0" * 64)
        self.assertFalse(self.output.exists())
        self.run_import()
        with self.assertRaisesRegex(ValueError, "already exists"):
            self.run_import()

    def test_empty_regional_selection_is_exported_and_reported(self):
        self.write_rows([["2015-03-20", "10:00:00", "36.2,34.2", "90", "10", "way/1"]])
        report = self.run_import()
        self.assertEqual(report["counts"]["retained_rows"], 0)
        self.assertIsNone(report["first_local_timestamp"])
        self.assertTrue(pd.read_csv(self.output / "traffic_points.csv").empty)


if __name__ == "__main__":
    unittest.main()
