import json
from pathlib import Path
import tempfile
import unittest
import pandas as pd

from traffic_sensing.audit_coverage import compare, covered, geometry_intersects_region, load_actions


class CoverageAuditTests(unittest.TestCase):
    def test_lines_crossing_or_touching_boundary_are_kept_without_inside_vertices(self):
        ring = [[0, 0], [1, 0], [1, 1], [0, 1], [0, 0]]
        for coordinates in [[[-1, .5], [2, .5]], [[-1, 1], [2, 1]]]:
            self.assertTrue(geometry_intersects_region({"type": "LineString", "coordinates": coordinates}, ring))
        self.assertFalse(geometry_intersects_region({"type": "LineString", "coordinates": [[-1, 2], [2, 2]]}, ring))

    def test_latest_area_snapshot_and_one_zoom_define_a_fixed_observed_target(self):
        region = {"features": [{"properties": {"role": "monitoring_extent"}, "geometry": {
            "type": "Polygon", "coordinates": [[[0, 0], [1, 0], [1, 1], [0, 1], [0, 0]]]}}]}
        rows = []
        for interval, hour, zoom, geometry in [("old", 9, 16, [[.1, .1], [.2, .2]]),
                                               ("new", 10, 16, [[.3, .3], [.4, .4]]),
                                               ("other_zoom", 11, 17, [[.5, .5], [.6, .6]]),
                                               ("outside", 10, 16, [[2, 2], [3, 3]])]:
            rows.append({"action_id": "a" if zoom == 16 else "b", "interval_id": interval,
                "actor_input": json.dumps({"zoom": zoom, "radius": 0}), "expected_tiles": 1,
                "capture_at": f"2026-10-25T{hour:02d}:00:00Z",
                "geometry": json.dumps({"type": "LineString", "coordinates": geometry})})
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "intervals.csv"
            pd.DataFrame(rows).to_csv(path, index=False)
            actions = load_actions(path, region)
        self.assertEqual(len(actions), 1)
        self.assertEqual(actions[0]["intervals"], ["new"])

    def test_coverage_counts_overlap_once_and_respects_allowance(self):
        actions = [{"action_id": "a", "expected_tiles": 1, "intervals": ["1", "2"]},
                   {"action_id": "b", "expected_tiles": 1, "intervals": ["1", "2"]},
                   {"action_id": "c", "expected_tiles": 1, "intervals": ["3"]}]
        rows, selections = compare(actions, [0, 1, 2, 3], trials=20)
        self.assertEqual(rows[2]["greedy_geometry_count"], 3)
        self.assertEqual(rows[3]["greedy_tiles"], 2)  # Zero extra value need not spend the allowance.
        self.assertEqual(len(covered(actions)), 3)
        for row in rows:
            self.assertLessEqual(row["greedy_tiles"], row["allowed_tiles"])
            self.assertLessEqual(row["capture_order_tiles"], row["allowed_tiles"])
            self.assertLessEqual(row["random_mean_tiles"], row["allowed_tiles"])
            self.assertLessEqual(row["greedy_known_geometry_fraction"], 1.)
        self.assertEqual([a["action_id"] for a in selections["2"]], ["a", "c"])
        self.assertEqual(compare(actions, [2], trials=20), compare(actions, [2], trials=20))

    def test_empty_reference_or_invalid_allowance_cannot_generate_successful_coverage(self):
        with self.assertRaises(ValueError):
            compare([], [25])
        with self.assertRaises(ValueError):
            compare([{"action_id": "a", "expected_tiles": 1, "intervals": ["1"]}], [-1])


if __name__ == "__main__":
    unittest.main()
