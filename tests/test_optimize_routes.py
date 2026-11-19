import csv
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import networkx as nx

from test_road_graph import fixture_graph, fixture_region
from traffic_sensing.optimize_routes import (benchmark, choose_routes, coverage, export_optimization,
    load_costs, load_pool, selection_metrics)
from traffic_sensing.road_graph import load_road_graph
from traffic_sensing.route_candidates import candidate_version, export_candidates, generate_candidates


class RouteSelectionTests(unittest.TestCase):
    def setUp(self):
        self.routes = [{"query_id": "a", "target_edge_ids": [1, 2, 2]},
                       {"query_id": "b", "target_edge_ids": [1, 2]},
                       {"query_id": "c", "target_edge_ids": [3]}]
        self.weights = {1: 1., 2: 1., 3: 1., 99: 97.}  # Edge 99 is unreachable by every query.
        self.costs = {"a": 1, "b": 1, "c": 1}

    def test_overlap_and_directional_edge_ids_are_counted_separately_without_double_counting(self):
        selected, left = choose_routes(self.routes, self.weights, self.costs, 2)
        self.assertEqual([q["query_id"] for q in selected], ["a", "c"])
        self.assertEqual(left, 0)
        self.assertEqual(coverage(selected), {1, 2, 3})
        stats = selection_metrics(selected, self.weights, coverage(self.routes), self.costs, 2)
        self.assertEqual(stats["whole_target_length_fraction"], .03)
        self.assertEqual(stats["candidate_coverable_length_fraction"], 1.)
        self.assertEqual(stats["covered_target_edges"], 3)

    def test_best_single_query_guard_avoids_the_integer_budget_trap(self):
        routes = [{"query_id": "cheap", "target_edge_ids": [1]}, {"query_id": "large", "target_edge_ids": [2]}]
        chosen, left = choose_routes(routes, {1: 6., 2: 50.}, {"cheap": 1, "large": 9}, 9)
        self.assertEqual([q["query_id"] for q in chosen], ["large"])
        self.assertEqual(left, 0)

    def test_selection_uses_road_length_instead_of_fragment_count_and_stops_at_zero_gain(self):
        chosen, _ = choose_routes(self.routes, {1: 1., 2: 1., 3: 100.}, self.costs, 1)
        self.assertEqual(chosen[0]["query_id"], "c")
        chosen, remaining = choose_routes(self.routes, self.weights, self.costs, 10)
        self.assertEqual(len(chosen), 2)
        self.assertEqual(remaining, 8)
        self.assertEqual(choose_routes(self.routes, self.weights, self.costs, 0), ([], 0))

    def test_allowances_costs_and_target_weights_are_validated(self):
        cases = [(self.weights, self.costs, -1), (self.weights, self.costs, 1.5),
                 (self.weights, self.costs, True), ({**self.weights, 3: float("nan")}, self.costs, 2),
                 ({**self.weights, 3: -1}, self.costs, 2), (self.weights, {"a": 0, "b": 1, "c": 1}, 2),
                 (self.weights, {"a": 1.5, "b": 1, "c": 1}, 2), (self.weights, {"a": 1}, 2),
                 ({1: 1.}, self.costs, 2)]
        for weights, costs, budget in cases:
            with self.subTest(weights=weights, costs=costs, budget=budget), self.assertRaises(ValueError):
                choose_routes(self.routes, weights, costs, budget)

    def test_seeded_comparison_records_actual_spending_and_the_fixed_target(self):
        rows, selections = benchmark(self.routes, self.weights, self.costs, [0, 1, 2, 3], trials=20)
        self.assertEqual((rows, selections), benchmark(self.routes, self.weights, self.costs, [0, 1, 2, 3], trials=20))
        self.assertEqual(rows[3]["used_units"], 2)
        self.assertEqual(rows[3]["random_mean_used_units"], 3.)
        self.assertEqual(rows[3]["whole_target_length_fraction"], .03)
        for row in rows:
            self.assertLessEqual(row["used_units"], row["allowed_units"])
            self.assertLessEqual(row["random_mean_used_units"], row["allowed_units"])
            self.assertLessEqual(row["whole_target_length_fraction"], .03)
        with self.assertRaises(ValueError):
            benchmark(self.routes, self.weights, self.costs, [], trials=20)


class RouteOptimizationIntegrationTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        self.graph_path = self.root / "roads.graphml"
        nx.write_graphml(fixture_graph(), self.graph_path)
        self.network = load_road_graph(self.graph_path)
        self.region = fixture_region()
        self.region_path = self.root / "region.geojson"
        self.region_path.write_text(json.dumps(self.region))
        self.generated = generate_candidates(self.network, self.region, anchor_count=2, min_spacing_m=0)
        export_candidates(self.network, self.region, self.generated, self.root / "pool", plot=False)
        self.pool_path = self.root / "pool/candidates.json"

    def test_pool_versions_content_and_directed_topology_are_checked(self):
        pool, weights = load_pool(self.pool_path, self.network, self.region)
        self.assertEqual(len(weights), 4)
        altered = json.loads(self.pool_path.read_text())
        altered["queries"][0]["expected_edge_ids"] = [3]  # A self-loop cannot be this A→B path.
        self.pool_path.write_text(json.dumps(altered))
        with self.assertRaisesRegex(ValueError, "content/version"):
            load_pool(self.pool_path, self.network, self.region)
        altered["query_version"] = candidate_version(altered["graph_version"], altered["region_version"],
            altered["settings"], altered["anchors"], altered["queries"], altered["unreachable_pairs"])
        self.pool_path.write_text(json.dumps(altered))
        with self.assertRaisesRegex(ValueError, "topology"):
            load_pool(self.pool_path, self.network, self.region)
        self.pool_path.write_text(json.dumps(pool))
        region = fixture_region()
        region["features"][0]["geometry"]["coordinates"][0][1][0] += .01
        with self.assertRaisesRegex(ValueError, "version mismatch"):
            load_pool(self.pool_path, self.network, region)

    def test_hypothetical_costs_and_custom_units_cannot_silently_become_dollars(self):
        routes = self.generated["routes"]
        costs, model = load_costs(routes)
        self.assertEqual(set(costs.values()), {1})
        self.assertEqual(model["mode"], "unit_query_assumption")
        with self.assertRaises(ValueError):
            load_costs(routes, unit="USD")
        path = self.root / "costs.csv"
        with path.open("w", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=["query_id", "cost_units"])
            writer.writeheader()
            writer.writerows({"query_id": q["query_id"], "cost_units": 2} for q in routes)
        with self.assertRaises(ValueError):
            load_costs(routes, path)
        costs, model = load_costs(routes, path, "estimated_events")
        self.assertEqual(model["mode"], "provided_additive_cost_units")
        chosen, remaining = choose_routes(routes, {0: 100., 1: 100., 2: 100., 3: 100.}, costs, 3)
        self.assertEqual(len(chosen), 1)
        self.assertEqual(remaining, 1)

    def test_export_is_a_static_plan_with_a_fixed_target_and_explicit_pool_ceiling(self):
        pool, weights = load_pool(self.pool_path, self.network, self.region)
        costs, model = load_costs(pool["queries"])
        rows, selections = benchmark(pool["queries"], weights, costs, [0, 1, 2], trials=5)
        directory = self.root / "selection"
        report = export_optimization(self.network, self.region, pool, weights, costs, model, rows, selections,
                                     directory, 2, 5, 42, plot=False)
        self.assertEqual(report["pool_length_ceiling_fraction"], .5)
        self.assertEqual(report["results"][-1]["whole_target_length_fraction"], .5)
        self.assertEqual(report["results"][-1]["candidate_coverable_length_fraction"], 1.)
        self.assertFalse(report["executed"])
        self.assertFalse(report["traffic_observed"])
        geojson = json.loads((directory / "selection_coverage.geojson").read_text())
        statuses = {feature["properties"]["planning_status"] for feature in geojson["features"]}
        self.assertIn("outside_candidate_pool", statuses)
        self.assertEqual(len(geojson["features"]), 5)
        details = json.loads((directory / "selected_routes.json").read_text())
        self.assertEqual(sum(q["cost_units"] for q in details["selections"]["2"]), 2)

    def test_cli_preserves_the_candidate_file_and_never_executes_collection(self):
        original = self.pool_path.read_bytes()
        run = subprocess.run([sys.executable, "-m", "traffic_sensing.optimize_routes", "--graph", str(self.graph_path),
            "--region", str(self.region_path), "--candidates", str(self.pool_path), "--budgets", "0", "1", "2",
            "--random-trials", "5", "--output", str(self.root / "cli"), "--no-plot"], capture_output=True, text=True)
        self.assertEqual(run.returncode, 0, run.stderr)
        self.assertEqual(original, self.pool_path.read_bytes())
        self.assertIn("hypothetical_route_requests", run.stdout)
        self.assertIn("No collection", run.stdout)


if __name__ == "__main__":
    unittest.main()
