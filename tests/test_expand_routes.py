from copy import deepcopy
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import networkx as nx

from test_road_graph import fixture_region
from traffic_sensing.expand_routes import compare_pools, expand_candidates
from traffic_sensing.optimize_routes import coverage, load_pool
from traffic_sensing.road_graph import load_road_graph
from traffic_sensing.route_candidates import export_candidates, generate_candidates


class RouteExpansionTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        self.graph_path = self.root / "roads.graphml"
        graph = nx.MultiDiGraph(crs="EPSG:4326")
        for node in range(6):
            graph.add_node(node, x=35.5 + node * .001, y=33.9)
        edges = [(0, 1, 100, 1), (1, 0, 100, 1), (1, 2, 150, 1), (2, 1, 150, 1),
                 (2, 3, 180, 1), (3, 2, 180, 1), (1, 3, 1000, 100),
                 (0, 1, 110, 2), (2, 2, 50, 1), (4, 5, 200, 2)]
        for edge_id, (u, v, length, cost) in enumerate(edges):
            a, b = graph.nodes[u], graph.nodes[v]
            middle = f", {a['x'] + .00001} {a['y'] + .00001}" if u == v else ""
            graph.add_edge(u, v, edge_id=edge_id, length_m=length, free_flow_time_sec=cost,
                geometry=f"LINESTRING ({a['x']} {a['y']}{middle}, {b['x']} {b['y']})")
        nx.write_graphml(graph, self.graph_path)
        self.network = load_road_graph(self.graph_path)
        self.region = fixture_region()
        self.region["features"][2]["geometry"]["coordinates"] = [35.501, 33.9]
        self.region_path = self.root / "region.geojson"
        self.region_path.write_text(json.dumps(self.region))
        generated = generate_candidates(self.network, self.region, anchor_count=2, min_spacing_m=0)
        self.baseline_dir = self.root / "baseline"
        export_candidates(self.network, self.region, generated, self.baseline_dir, plot=False)
        self.baseline, self.weights = load_pool(self.baseline_dir / "candidates.json", self.network, self.region)
        self.summary = generated["summary"]

    def expand(self, **kwargs):
        return expand_candidates(self.network, self.region, self.baseline, self.summary, self.weights,
                                 target_fraction=1., **kwargs)

    def test_added_shortest_paths_cover_focus_roads_and_preserve_every_parent_query(self):
        original = deepcopy(self.baseline)
        result = self.expand()
        self.assertEqual(self.baseline, original)
        self.assertEqual(result["routes"][:len(original["queries"])], original["queries"])
        self.assertTrue(coverage(original["queries"]) < coverage(result["routes"]))
        self.assertEqual(coverage(result["routes"]), {0, 1, 2, 3, 4, 5, 9})
        self.assertEqual(len({q["query_id"] for q in result["routes"]}), len(result["routes"]))
        projection = nx.DiGraph()
        for u, v, data in self.network.graph.edges(data=True):
            if not projection.has_edge(u, v) or data["free_flow_time_sec"] < projection[u][v]["cost"]:
                projection.add_edge(u, v, cost=data["free_flow_time_sec"])
        for query in result["routes"][len(original["queries"]):]:
            self.assertIn(query["focus_edge_id"], query["expected_edge_ids"])
            self.assertEqual(query["path_weight_value"], nx.shortest_path_length(projection,
                query["origin_node"], query["destination_node"], weight="cost"))
        self.assertTrue(all(a["whole_target_length_fraction"] <= b["whole_target_length_fraction"]
                            for a, b in zip(result["growth"], result["growth"][1:])))

    def test_bypasses_parallel_roads_and_loops_are_not_fabricated_into_paths(self):
        result = self.expand()
        outcomes = {row["focus_edge_id"]: row["status"] for row in result["focus_outcomes"]}
        self.assertEqual(outcomes[6], "lower_cost_bypass_under_current_static_weight")
        self.assertEqual(outcomes[7], "parallel_edge_omitted_by_static_routing_projection")
        self.assertEqual(outcomes[8], "self_loop_not_a_distinct_endpoint_shortest_path")
        self.assertEqual(result["summary"]["target_edges"], 10)
        self.assertFalse(result["summary"]["expansion"]["target_fraction_reached"])
        self.assertLess(result["summary"]["candidate_target_length_fraction"], 1.)

    def test_work_limits_and_stopping_goal_are_explicit(self):
        limited = self.expand(max_added=1)
        self.assertEqual(limited["summary"]["expansion"]["added_routes"], 1)
        self.assertEqual(limited["summary"]["expansion"]["stop_reason"], "max_added_routes")
        none = self.expand(max_added=0)
        self.assertEqual(none["routes"], self.baseline["queries"])
        self.assertEqual(none["summary"]["expansion"]["shortest_path_searches"], 0)
        focused = self.expand(max_focus=1)
        self.assertEqual(focused["summary"]["expansion"]["stop_reason"], "max_focus_roads")
        achieved = expand_candidates(self.network, self.region, self.baseline, self.summary, self.weights,
                                    target_fraction=.01)
        self.assertEqual(achieved["summary"]["expansion"]["stop_reason"], "target_fraction_reached")
        self.assertEqual(achieved["summary"]["expansion"]["shortest_path_searches"], 0)

    def test_expanded_pool_round_trips_with_directed_paths_and_unreachable_pairs(self):
        result = self.expand()
        output = self.root / "expanded"
        export_candidates(self.network, self.region, result, output, plot=False)
        pool, weights = load_pool(output / "candidates.json", self.network, self.region)
        self.assertEqual(weights, self.weights)
        self.assertNotEqual(pool["query_version"], self.baseline["query_version"])
        self.assertTrue(any(q["origin_node"] == 4 and q["destination_node"] == 5 for q in pool["queries"]))
        self.assertTrue(any(q["origin_node"] == 4 and q["destination_node"] == 0 for q in pool["unreachable_pairs"]))
        self.assertEqual(result["summary"]["query_version"], self.expand()["summary"]["query_version"])

    def test_equal_allowance_comparison_keeps_target_and_cost_assumptions_fixed(self):
        result = self.expand()
        output = self.root / "expanded"
        export_candidates(self.network, self.region, result, output, plot=False)
        pool, weights = load_pool(output / "candidates.json", self.network, self.region)
        report = compare_pools(self.network, self.region, self.baseline, pool, weights,
                               self.root / "comparison", [1, 2], trials=5, plot=False)
        self.assertTrue(report["same_fixed_target"])
        self.assertFalse(report["executed"])
        self.assertTrue(all(row["expanded_used_units"] <= row["allowed_hypothetical_route_requests"]
                            for row in report["results"]))
        self.assertGreater(report["results"][0]["expanded_whole_target_fraction"],
                           report["results"][0]["baseline_whole_target_fraction"])

    def test_cli_preserves_baseline_files_and_refuses_overwriting_them(self):
        originals = {name: (self.baseline_dir / name).read_bytes() for name in ["candidates.json", "summary.json"]}
        command = [sys.executable, "-m", "traffic_sensing.expand_routes", "--graph", str(self.graph_path),
            "--region", str(self.region_path), "--baseline", str(self.baseline_dir), "--no-plot"]
        run = subprocess.run(command + ["--output", str(self.baseline_dir)], capture_output=True, text=True)
        self.assertNotEqual(run.returncode, 0)
        run = subprocess.run(command + ["--output", str(self.root / "cli"), "--max-added", "1"], capture_output=True, text=True)
        self.assertEqual(run.returncode, 0, run.stderr)
        self.assertIn("No source graph changes", run.stdout)
        for name, original in originals.items():
            self.assertEqual((self.baseline_dir / name).read_bytes(), original)

    def test_invalid_limits_fail_without_collecting_or_mutating_the_parent(self):
        for kwargs in [{"max_added": -1}, {"max_added": True}, {"max_focus": -1},
                       {"target_fraction": float("nan")}, {"target_fraction": 1.1}, {"min_new_length_m": -1}]:
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                expand_candidates(self.network, self.region, self.baseline, self.summary, self.weights, **kwargs)


if __name__ == "__main__":
    unittest.main()
