import csv
import json
from pathlib import Path
import random
import tempfile
import unittest
from unittest.mock import patch

import networkx as nx

from test_road_graph import fixture_graph
from traffic_sensing.optimize_routes import choose_routes
from traffic_sensing.road_graph import load_road_graph
from traffic_sensing.route_candidates import routing_projection
from traffic_sensing.spatial_coverage_benchmark import (
    FIXED_PAIR_STRATEGY, PATH_WEIGHT, edge_priorities, generate_corridors, main, measure, run_benchmark,
)
from traffic_sensing.spatial_coverage_waypoints import (
    INTERMEDIATE_WAYPOINTS, generate_waypoint_variant, load_configured_corridors, verify_waypoint_order,
)


class SpatialCoverageBenchmarkTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.path = self.root / "roads.graphml"
        graph = fixture_graph()
        graph.edges[0, 1, 0].update(length_m="120", highway="motorway_link")
        graph.edges[0, 1, 7].update(length_m="900", highway="residential")
        graph.edges[1, 0, 0].update(length_m="170", highway="primary")
        graph.edges[3, 4, 0].update(length_m="400", highway="secondary_link", routing_allowed="False")
        nx.write_graphml(graph, self.path)
        self.network = load_road_graph(self.path)

    def write_config(self, first_edges=(0, 2, 1), second_edges=(2, 1)):
        corridors = []
        for query_id, edges in (("c1", first_edges), ("c2", second_edges)):
            checkpoints = []
            for index, edge in enumerate(edges):
                geometry = self.network.graph.edges[self.network.edge_index[edge]]["geometry"]
                point = geometry.interpolate(.5, normalized=True)
                checkpoints.append({"edge_id": edge, "checkpoint_index": index, "lon": point.x, "lat": point.y})
            legs = [{"leg_index": i, "start_checkpoint": i, "end_checkpoint": i + 1, "edge_ids": [a, b]}
                    for i, (a, b) in enumerate(zip(edges, edges[1:]))]
            corridors.append({"corridor_id": query_id, "checkpoints": checkpoints, "legs": legs,
                              "checkpoint_count": len(checkpoints), "leg_count": len(legs)})
        config = {"schema_version": 1, "graph_version": self.network.graph_version, "corridor_count": len(corridors),
                  "total_legs": sum(corridor["leg_count"] for corridor in corridors), "corridors": corridors}
        path = self.root / "corridors.json"
        path.write_text(json.dumps(config), encoding="utf-8")
        return path, config

    def test_overlap_uses_actual_directed_lengths_and_full_arterial_denominator(self):
        lengths, priorities, arterials = edge_priorities(self.network)
        self.assertEqual(arterials, {0, 2, 4})
        self.assertEqual(priorities, {0: 480, 1: 900, 2: 510, 3: 100, 4: 800})
        routes = [{"target_edge_ids": [0, 2]}, {"target_edge_ids": [0, 1]}]
        result = measure(routes, lengths, priorities, arterials, 690)
        self.assertAlmostEqual(result["unique_km"], 1.19)
        self.assertAlmostEqual(result["weighted_km"], 1.89)
        self.assertAlmostEqual(result["arterial_coverage_pct"], 100 * 290 / 690)
        self.assertAlmostEqual(result["km_per_call"], .595)
        self.assertAlmostEqual(result["redundant_km"], .12)
        self.assertAlmostEqual(result["traversed_km"], 1.31)
        self.assertAlmostEqual(result["selected_mean_route_km"], .655)
        self.assertAlmostEqual(result["redundant_pct"], 100 * 120 / 1310)
        repeated = measure([{"target_edge_ids": [0, 2, 0]}], lengths, priorities, arterials, 690)
        self.assertAlmostEqual(repeated["unique_km"], .29)
        self.assertAlmostEqual(repeated["redundant_km"], .12)
        self.assertTrue(all(value == 0 for value in measure([], lengths, priorities, arterials, 690).values()))

    def test_greedy_prefers_arterial_weight_and_skips_already_covered_routes(self):
        lengths, priorities, _ = edge_priorities(self.network)
        routes = [{"query_id": "arterial", "target_edge_ids": [0, 2]},
                  {"query_id": "local", "target_edge_ids": [1]},
                  {"query_id": "repeat", "target_edge_ids": [0]}]
        costs = {route["query_id"]: 1 for route in routes}
        by_length, _ = choose_routes(routes, lengths, costs, 1)
        self.assertEqual(by_length[0]["query_id"], "local")
        chosen, left = choose_routes(routes, priorities, costs, 3)
        self.assertEqual([route["query_id"] for route in chosen], ["arterial", "local"])
        self.assertEqual(left, 1)

    def test_generator_enforces_length_limits_and_distinct_ordered_pairs(self):
        lengths, _, _ = edge_priorities(self.network)
        graph = routing_projection(self.network, PATH_WEIGHT)
        routes = generate_corridors(graph, [0, 1], lengths, 2, 120, 170, random.Random(7))
        self.assertEqual({route["query_id"]: (route["target_edge_ids"], route["distance_m"]) for route in routes},
                         {"od:0:1": ([0], 120.), "od:1:0": ([2], 170.)})
        with self.assertRaisesRegex(ValueError, "Generated 1 of 2"):
            generate_corridors(graph, [0, 1], lengths, 2, 120, 120, random.Random(7))

    def test_seeded_factorial_comparison_reuses_pools_and_accounts_for_unused_calls(self):
        rows, target = run_benchmark(self.network, [0, 1, 5], [9, 4], 2, 120, 170)
        self.assertEqual((rows, target), run_benchmark(self.network, [5, 0, 1], [4, 9], 2, 120, 170))
        self.assertEqual(target["arterial_km"], .69)
        self.assertEqual(len(rows), 30)
        self.assertTrue(all(0 <= row["calls_used"] <= row["budget_calls"] for row in rows))
        for seed in (4, 9):
            matched = {(row["pool"], row["strategy"]): row for row in rows
                       if row["seed"] == seed and row["budget_calls"] == 5}
            for pool in ("uniform_endpoints", "arterial_endpoints"):
                control, greedy = matched[pool, "random_corridor"], matched[pool, "greedy_corridor"]
                for result in (control, greedy):
                    self.assertEqual(result["calls_used"], 2)
                    self.assertEqual(result["pool_size"], 2)
                    self.assertAlmostEqual(result["unique_km"], .29)
                    self.assertAlmostEqual(result["pool_arterial_coverage_pct"], 100 * 290 / 690)
            single = matched["single_edges", "naive_single_edge"]
            self.assertEqual(single["calls_used"], 4)
            self.assertEqual(single["redundant_km"], 0)

    def test_cli_exports_results_without_opening_network_connections(self):
        output = self.root / "benchmark"
        argv = ["benchmark", "--graph", str(self.path), "--output", str(output), "--budgets", "1", "2",
                "--seeds", "7", "--pool-size", "2", "--min-route-km", ".12", "--max-route-km", ".17",
                "--zero-waypoint-only"]
        with patch("sys.argv", argv), patch("socket.socket.connect", side_effect=AssertionError("network access")):
            main()
        with (output / "coverage_by_budget.csv").open(newline="") as file:
            rows = list(csv.DictReader(file))
        self.assertEqual(len(rows), 10)
        self.assertEqual({row["budget_calls"] for row in rows}, {"1", "2"})
        for filename in ("coverage_by_budget.png", "efficiency_by_budget.png"):
            self.assertTrue((output / filename).read_bytes().startswith(b"\x89PNG\r\n\x1a\n"))
        report = (output / "report.md").read_text(encoding="utf-8")
        self.assertIn("expected graph coverage", report)
        self.assertIn("Actual traffic coverage", report)
        self.assertIn(self.network.source_sha256, report)

    def test_waypoint_variant_keeps_endpoints_and_visits_its_guide_in_order(self):
        graph = nx.DiGraph()
        graph.add_edges_from([(0, 1, {"cost": 1, "edge_id": 0}), (1, 2, {"cost": 1, "edge_id": 1}),
                              (1, 3, {"cost": 1, "edge_id": 2}), (3, 2, {"cost": 1, "edge_id": 3})])
        lengths = {0: 100., 1: 100., 2: 50., 3: 80.}
        direct = {"query_id": "od:0:2", "node_ids": [0, 1, 2], "target_edge_ids": [0, 1], "distance_m": 200.}
        variant = generate_waypoint_variant(graph, direct, lengths, 150., 250., random.Random(7))
        self.assertTrue(variant["rerouted"])
        self.assertEqual(variant["node_ids"], [0, 1, 3, 2])
        self.assertEqual(variant["target_edge_ids"], [0, 2, 3])
        self.assertEqual(variant["distance_m"], 230.)
        self.assertEqual(variant["query_id"], direct["query_id"])
        self.assertEqual(len(variant["waypoints"]), INTERMEDIATE_WAYPOINTS)
        self.assertIn((3, 0.), variant["waypoints"])
        verify_waypoint_order(variant["target_edge_ids"], variant["waypoints"])
        with self.assertRaisesRegex(ValueError, "strictly increasing"):
            verify_waypoint_order(variant["target_edge_ids"], list(reversed(variant["waypoints"])))
        fallback = generate_waypoint_variant(graph, direct, lengths, 150., 220., random.Random(7))
        self.assertFalse(fallback["rerouted"])
        self.assertEqual(fallback["target_edge_ids"], direct["target_edge_ids"])
        self.assertEqual(len(fallback["waypoints"]), INTERMEDIATE_WAYPOINTS)

    def test_waypoint_choice_reproduces_with_multiple_eligible_guides(self):
        graph = nx.DiGraph()
        for edge, (u, v) in enumerate(((0, 1), (1, 2), (1, 3), (3, 2), (1, 4), (4, 2))):
            graph.add_edge(u, v, cost=1, edge_id=edge)
        lengths = dict.fromkeys(range(6), 100.)
        direct = {"query_id": "od:0:2", "node_ids": [0, 1, 2], "target_edge_ids": [0, 1], "distance_m": 200.}
        guide_nodes = set()
        for seed in range(10):
            first = generate_waypoint_variant(graph, direct, lengths, 150., 350., random.Random(seed))
            again = generate_waypoint_variant(graph, direct, lengths, 150., 350., random.Random(seed))
            self.assertEqual(first, again)
            self.assertTrue(first["rerouted"])
            guide_nodes.add(first["node_ids"][-2])
        self.assertEqual(guide_nodes, {3, 4})

    def test_fixed_pair_variant_reuses_direct_greedy_selection(self):
        # The longer parallel edge makes waypoint greedy prefer a different pair.
        direct = [{"query_id": "od:0:1", "target_edge_ids": [0], "distance_m": 120.},
                  {"query_id": "od:1:0", "target_edge_ids": [2], "distance_m": 170.}]
        variants = [{**direct[0], "target_edge_ids": [1], "distance_m": 900.}, direct[1]]
        module = "traffic_sensing.spatial_coverage_benchmark"
        with (patch(f"{module}.generate_corridors", return_value=direct),
              patch(f"{module}.generate_waypoint_variant", side_effect=variants * 2),
              patch(f"{module}.choose_routes", wraps=choose_routes) as selector):
            rows, _ = run_benchmark(self.network, [1], [7], 2, 120, 900, waypoints=True)
        uniform = {(row["pool"], row["strategy"]): row for row in rows if row["pool"].startswith("uniform_")}
        self.assertEqual(selector.call_count, 4)
        self.assertEqual(uniform["uniform_endpoints", "greedy_corridor"]["unique_km"], .17)
        self.assertEqual(uniform["uniform_waypoints", FIXED_PAIR_STRATEGY]["unique_km"], .17)
        self.assertEqual(uniform["uniform_waypoints", "greedy_corridor"]["unique_km"], .9)

    def test_complementary_halves_cover_one_directed_edge_without_overlap(self):
        path, _ = self.write_config((2, 0), (0, 3))
        configured, _ = load_configured_corridors(path, self.network)
        self.assertEqual([route["target_edge_ids"] for route in configured], [[5, 0], [1, 6]])
        rows, _ = run_benchmark(self.network, [2], [7], 2, 120, 170, configured=configured)
        for row in rows:
            if row["pool"] == "configured_corridors":
                self.assertAlmostEqual(row["unique_km"], .255)
                self.assertAlmostEqual(row["traversed_km"], .255)
                self.assertEqual(row["redundant_km"], 0.)

    def test_config_validates_identity_and_directed_leg_order_and_stitches_checkpoint_edges(self):
        path, config = self.write_config()
        routes, info = load_configured_corridors(path, self.network)
        self.assertEqual(info["legs"], 3)
        self.assertEqual(routes[0]["target_edge_ids"], [1, 4, 5, 2])
        self.assertEqual(routes[0]["distance_m"], 680.)
        self.assertEqual(routes[1]["target_edge_ids"], [5, 2])
        self.assertEqual(routes[1]["distance_m"], 535.)

        crlf = self.root / "crlf.graphml"
        crlf.write_bytes(self.path.read_bytes().replace(b"\n", b"\r\n"))
        normalized_routes, normalized_info = load_configured_corridors(path, load_road_graph(crlf))
        self.assertTrue(normalized_info["normalized_line_endings"])
        self.assertEqual(routes, normalized_routes)

        config["corridors"][1]["legs"][0]["edge_ids"] = [2, 0, 1]
        path.write_text(json.dumps(config), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "Disconnected directed leg"):
            load_configured_corridors(path, self.network)
        config["corridors"][1]["legs"][0]["edge_ids"] = [1, 2]
        path.write_text(json.dumps(config), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "Waypoint order mismatch"):
            load_configured_corridors(path, self.network)
        config["graph_version"] = "road-graph-different"
        path.write_text(json.dumps(config), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "graph version mismatch"):
            load_configured_corridors(path, self.network)

    def test_extended_cli_keeps_original_series_and_limits_production_to_its_capacity(self):
        path, _ = self.write_config()
        original_config = path.read_bytes()
        output = self.root / "extended"
        argv = ["benchmark", "--graph", str(self.path), "--output", str(output), "--budgets", "1", "2", "5",
                "--seeds", "7", "--pool-size", "2", "--min-route-km", ".12", "--max-route-km", ".17",
                "--corridors-config", str(path)]
        with patch("sys.argv", argv), patch("socket.socket.connect", side_effect=AssertionError("network access")):
            main()
        with (output / "coverage_by_budget.csv").open(newline="") as file:
            rows = list(csv.DictReader(file))
        self.assertEqual(len(rows), 39)
        original, _ = run_benchmark(self.network, [1, 2, 5], [7], 2, 120, 170)
        original_pools = {row["pool"] for row in original}
        self.assertEqual([row for row in rows if row["pool"] in original_pools],
                         [{key: str(value) for key, value in row.items()} for row in original])
        production = [row for row in rows if row["pool"] == "configured_corridors"]
        self.assertEqual({row["budget_calls"] for row in production}, {"1", "2"})
        full = [row for row in production if row["strategy"] == "configured_order" and row["budget_calls"] == "2"][0]
        self.assertAlmostEqual(float(full["unique_km"]), .680)
        self.assertAlmostEqual(float(full["redundant_km"]), .535)
        self.assertEqual(path.read_bytes(), original_config)
        report = (output / "report.md").read_text(encoding="utf-8")
        for heading in ("Greedy selection within the same pool", "Arterial endpoint bias with the same selector",
                        "Isolated rerouting on the same selected endpoint pairs",
                        "Combined generator-and-selection effect with greedy reselection"):
            self.assertIn(heading, report)


if __name__ == "__main__":
    unittest.main()
