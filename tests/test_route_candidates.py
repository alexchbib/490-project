import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import networkx as nx

from test_road_graph import fixture_graph, fixture_region
from traffic_sensing.road_graph import load_road_graph
from traffic_sensing.route_candidates import choose_anchors, export_candidates, generate_candidates


class RouteCandidateTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.path = Path(self.directory.name) / "roads.graphml"
        graph = fixture_graph()
        graph.edges[0, 1, 7].update(length_m="150", free_flow_time_sec="9")
        nx.write_graphml(graph, self.path)
        self.network = load_road_graph(self.path)
        self.region = fixture_region()

    def generate(self, **kwargs):
        return generate_candidates(self.network, self.region, anchor_count=2, min_spacing_m=0, **kwargs)

    def test_ordered_paths_preserve_parallel_identity_and_weight_choice(self):
        result = self.generate()
        routes = {(q["origin_node"], q["destination_node"]): q for q in result["routes"]}
        self.assertEqual(set(routes), {(0, 1), (1, 0)})
        self.assertEqual(routes[(0, 1)]["expected_edge_ids"], [1])  # Faster, despite longer geometry.
        self.assertEqual(routes[(1, 0)]["expected_edge_ids"], [2])
        self.assertEqual(routes[(0, 1)]["distance_m"], 150.)
        self.assertEqual(routes[(0, 1)]["static_travel_time_sec"], 9.)
        shortest = self.generate(weight="length_m")
        outbound = next(q for q in shortest["routes"] if q["origin_node"] == 0)
        self.assertEqual(outbound["expected_edge_ids"], [0])
        self.assertNotEqual(shortest["summary"]["query_version"], result["summary"]["query_version"])
        self.assertEqual(self.network.graph.number_of_edges(), 5)  # The original multigraph stays intact.

    def test_uncovered_roads_remain_in_the_denominator_and_no_observations_are_invented(self):
        result = self.generate()
        report = result["summary"]
        self.assertEqual(report["target_edges"], 4)
        self.assertEqual(report["candidate_covered_target_edges"], 2)
        self.assertEqual(report["uncovered_target_edges"], 2)  # Unchosen parallel road and self-loop.
        self.assertAlmostEqual(report["candidate_target_length_fraction"], 250 / 450)
        self.assertFalse(report["traffic_observed"])
        self.assertEqual(report["network_requests"], 0)
        self.assertTrue(all(q["acquisition_cost"] is None for q in result["routes"]))

    def test_sampling_is_deterministic_and_cannot_snap_a_missing_landmark_far_away(self):
        a, report_a = choose_anchors(self.network, self.region, count=2, min_spacing_m=0)
        b, report_b = choose_anchors(self.network, self.region, count=2, min_spacing_m=0)
        self.assertEqual((a, report_a), (b, report_b))
        self.assertEqual({anchor["node_id"] for anchor in a}, {0, 1})
        missing = next(item for item in report_a["landmarks"] if item["id"] == "far-north")
        self.assertEqual(missing["status"], "outside_snap_radius")
        self.assertNotIn("anchor_node", missing)
        self.assertEqual(self.generate()["summary"]["query_version"], self.generate()["summary"]["query_version"])

    def test_disconnected_components_and_one_way_pairs_are_reported_as_unreachable(self):
        region = fixture_region()
        region["features"][0]["geometry"]["coordinates"] = [
            [[35.49, 33.89], [35.62, 33.89], [35.62, 34.02], [35.49, 34.02], [35.49, 33.89]]]
        result = generate_candidates(self.network, region, anchor_count=4, min_spacing_m=0)
        self.assertEqual({a["node_id"] for a in result["anchors"]}, {0, 1, 3, 4})  # Isolates are excluded.
        self.assertEqual(result["summary"]["ordered_pairs"], 12)
        self.assertEqual(result["summary"]["reachable_pairs"], 3)
        self.assertEqual(result["summary"]["unreachable_pairs"], 9)
        self.assertTrue(any(q["origin_node"] == 3 and q["destination_node"] == 4 for q in result["routes"]))
        self.assertTrue(any(q["origin_node"] == 4 and q["destination_node"] == 3 for q in result["unreachable"]))

    def test_invalid_sampling_settings_and_missing_weights_fail_explicitly(self):
        for kwargs in [{"count": 1}, {"count": 101}, {"min_spacing_m": float("nan")},
                       {"landmark_radius_m": 0}, {"min_spacing_m": 100000}]:
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                choose_anchors(self.network, self.region, **kwargs)
        graph = fixture_graph()
        del graph.edges[0, 1, 7]["free_flow_time_sec"]
        nx.write_graphml(graph, self.path)
        network = load_road_graph(self.path)
        with self.assertRaisesRegex(ValueError, "free_flow_time_sec"):
            generate_candidates(network, self.region, anchor_count=2, min_spacing_m=0)
        self.assertTrue(generate_candidates(network, self.region, anchor_count=2, min_spacing_m=0, weight="length_m")["routes"])

    def test_exports_are_reproducible_planning_files_and_keep_uncovered_edges(self):
        result = self.generate()
        directory = Path(self.directory.name) / "plan"
        export_candidates(self.network, self.region, result, directory, plot=False)
        candidates = json.loads((directory / "candidates.json").read_text())
        self.assertEqual(len(candidates["queries"]), 2)
        self.assertEqual(candidates["graph_version"], self.network.graph_version)
        self.assertEqual(candidates["region_version"], result["summary"]["region_version"])
        self.assertTrue(candidates["expected_coverage_only"])
        edges = json.loads((directory / "edge_coverage.geojson").read_text())
        self.assertEqual(len(edges["features"]), 5)
        self.assertTrue(all("speed_level" not in f["properties"] for f in edges["features"]))
        self.assertEqual(len((directory / "uncovered_edges.csv").read_text().splitlines()), 3)
        first = (directory / "candidates.json").read_bytes()
        export_candidates(self.network, self.region, self.generate(), directory, plot=False)
        self.assertEqual(first, (directory / "candidates.json").read_bytes())

    def test_cli_is_offline_and_preserves_source_graph(self):
        region = Path(self.directory.name) / "region.geojson"
        region.write_text(json.dumps(self.region))
        directory = Path(self.directory.name) / "cli"
        original = self.path.read_bytes()
        run = subprocess.run([sys.executable, "-m", "traffic_sensing.route_candidates", "--graph", str(self.path),
            "--region", str(region), "--anchors", "2", "--min-spacing-m", "0", "--output", str(directory), "--no-plot"],
            capture_output=True, text=True)
        self.assertEqual(run.returncode, 0, run.stderr)
        self.assertEqual(original, self.path.read_bytes())
        self.assertEqual(json.loads((directory / "summary.json").read_text())["reachable_pairs"], 2)


if __name__ == "__main__":
    unittest.main()
