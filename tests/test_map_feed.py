from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from traffic_sensing.apify_fetch import main as fetch_main
from traffic_sensing.map_feed import build_feed, publish_latest


def capture(directory, name, time, latitude="33.89", coordinates=None):
    path = Path(directory) / f"{name}.json"
    data = [{"type": "FeatureCollection", "features": [{"type": "Feature",
        "geometry": {"type": "LineString", "coordinates": coordinates or [[35.5, 33.89], [35.51, 33.90]]},
        "properties": {"speed_level": 4}}]}]
    metadata = {"actor": "romy~google-maps-traffic-scraper", "status": "SUCCEEDED",
        "input": {"lat": latitude, "lon": "35.5", "zoom": 17, "radius": 0, "seconds": -1},
        "request_started_at": time, "response_received_at": time}
    path.write_text(json.dumps(data))
    path.with_suffix(".metadata.json").write_text(json.dumps(metadata))
    return path


class MapFeedTests(unittest.TestCase):
    def test_latest_area_snapshot_replaces_disappeared_geometry_but_preserves_other_areas(self):
        with tempfile.TemporaryDirectory() as directory:
            capture(directory, "old", "2026-10-25T09:00:00Z")
            capture(directory, "new", "2026-10-25T10:00:00Z", coordinates=[[35.52, 33.89], [35.53, 33.90]])
            capture(directory, "other_area", "2026-10-25T09:00:00Z", latitude="33.88",
                    coordinates=[[35.54, 33.89], [35.55, 33.90]])
            feed = build_feed(directory)
            self.assertEqual(len(feed["features"]), 2)
            self.assertEqual(feed["metadata"]["area_count"], 2)
            self.assertNotIn([35.5, 33.89], [f["geometry"]["coordinates"][0] for f in feed["features"]])
            self.assertFalse(feed["metadata"]["provider_observation_time_verified"])
            self.assertTrue(all("observed_at" not in f["properties"] for f in feed["features"]))

    def test_partial_capture_does_not_destroy_last_usable_snapshot(self):
        with tempfile.TemporaryDirectory() as directory:
            capture(directory, "good", "2026-10-25T09:00:00Z")
            broken = capture(directory, "broken", "2026-10-25T10:00:00Z")
            broken.write_text("{incomplete")
            feed = build_feed(directory)
            self.assertEqual(len(feed["features"]), 1)
            self.assertEqual(feed["features"][0]["properties"]["collected_at"], "2026-10-25T09:00:00+00:00")
            self.assertEqual(len(feed["metadata"]["skipped_captures"]), 1)

    def test_unchanged_capture_keeps_revision_and_published_file(self):
        with tempfile.TemporaryDirectory() as directory:
            capture(directory, "good", "2026-10-25T09:00:00Z")
            output = Path(directory) / "feed.geojson"
            one = publish_latest(directory, output)
            original = output.read_bytes()
            two = publish_latest(directory, output)
            self.assertEqual(one["metadata"]["revision"], two["metadata"]["revision"])
            self.assertEqual(original, output.read_bytes())

    def test_no_usable_capture_does_not_overwrite_existing_feed(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "feed.geojson"
            output.write_text("previous feed")
            with self.assertRaises(ValueError):
                publish_latest(directory, output)
            self.assertEqual(output.read_text(), "previous feed")

    def test_map_publication_failure_does_not_report_collection_as_failed_or_retry_it(self):
        with patch("sys.argv", ["fetch", "--execute", "--output", "outputs/captures/test.json"]), \
             patch.dict("os.environ", {"APIFY_TOKEN": "test-secret"}), \
             patch("traffic_sensing.apify_fetch.run_dataset", return_value={"dataset_items": 1}) as run, \
             patch("traffic_sensing.map_feed.publish_latest", side_effect=OSError("cannot write feed")) as publish:
            stdout = StringIO()
            with redirect_stdout(stdout):
                fetch_main()
            self.assertEqual(run.call_count, 1)
            self.assertEqual(publish.call_count, 1)
            self.assertIn("Capture succeeded", stdout.getvalue())
            self.assertNotIn("test-secret", stdout.getvalue())


if __name__ == "__main__":
    unittest.main()
