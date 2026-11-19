from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
from traffic_sensing.apify_fetch import main as fetch_main
from traffic_sensing.region import candidate_tiles, contains, intersects_tile, landmark, load_region, tile_bounds, tile_xy


class RegionTests(unittest.TestCase):
    def test_tile_math_matches_the_actual_pilot_capture(self):
        self.assertEqual(tile_xy(33.8938, 35.5018, 17), (78461, 52405))
        west, south, east, north = tile_bounds(78461, 52405, 17)
        self.assertTrue(west <= 35.5018 <= east and south <= 33.8938 <= north)

    def test_target_contains_all_requested_landmarks_and_pilot_tiles(self):
        data = load_region()
        ring = data["features"][0]["geometry"]["coordinates"][0]
        tiles = candidate_tiles(data)
        ids = {t["tile_id"] for t in tiles}
        self.assertEqual(len(ids), len(tiles))
        self.assertEqual({f["id"] for f in data["features"][1:]},
                         {"ain-el-mreisseh", "khalde", "dbayeh", "hazmieh", "baabda", "sin-el-fil"})
        self.assertFalse(contains((35.59806, 33.95639), ring))  # Old Nahr el Kalb endpoint is excluded.
        for feature in data["features"][1:]:
            lon, lat = feature["geometry"]["coordinates"]
            self.assertTrue(contains((lon, lat), ring), feature["id"])
            x, y = tile_xy(lat, lon, 17)
            self.assertIn(f"17/{x}/{y}", ids)

    def test_polygon_crossing_tile_is_retained_even_when_no_vertices_are_inside(self):
        strip = [(-1, .4), (2, .4), (2, .6), (-1, .6), (-1, .4)]
        self.assertTrue(intersects_tile((0, 0, 1, 1), strip))
        self.assertFalse(intersects_tile((4, 4, 5, 5), strip))

    def test_named_area_is_a_single_tile_dry_run(self):
        with patch("sys.argv", ["fetch", "--area", "khalde"]), \
             patch("traffic_sensing.apify_fetch.run_dataset") as run:
            text = StringIO()
            with redirect_stdout(text):
                fetch_main()
            self.assertFalse(run.called)
            payload = text.getvalue()
            self.assertIn('"lat": "33.78176"', payload)
            self.assertIn('"expected_tiles": 1', payload)
        self.assertEqual(landmark("khalde"), (33.78176, 35.48572))

    def test_plan_is_local_only_and_writes_separate_boundary_and_candidates(self):
        with tempfile.TemporaryDirectory() as directory:
            output, viewer = Path(directory) / "plan", Path(directory) / "region.geojson"
            run = subprocess.run([sys.executable, "-m", "traffic_sensing.plan_region", "--output", str(output),
                                  "--viewer-region", str(viewer)], capture_output=True, text=True)
            self.assertEqual(run.returncode, 0, run.stderr)
            data = json.loads((output / "plan.json").read_text())
            self.assertFalse(data["executed"])
            self.assertEqual(data["landmark_seed_tiles"], 6)
            self.assertEqual(data["full_grid_sweep_tile_units"], data["candidate_tile_count"])
            self.assertTrue(viewer.exists())
            self.assertEqual(len((output / "candidate_tiles.csv").read_text().splitlines()), data["candidate_tile_count"] + 1)


if __name__ == "__main__":
    unittest.main()
