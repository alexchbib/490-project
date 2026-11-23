from copy import deepcopy
import json
from pathlib import Path
import subprocess
import sys
import unittest

from shapely.geometry import LineString

import test_route_acquisition as fixtures
from traffic_sensing.acquisition_patches import build_patch_catalog, fractions_in_box, range_size
from traffic_sensing.optimize_patches import choose_shared_patches, optimize
from traffic_sensing.route_acquisition import build_corridor_plan


class SharedPatchTests(unittest.TestCase):
    def problem(self):
        routes = [{"query_id": key} for key in "abc"]
        patches = {key: {"tile_units": 25, "expected_support": {edge: [(0., 1.)]}}
                   for edge, key in enumerate(["p1", "p2", "p3", "p4", "p5"])}
        mapping = {"a": {"p1", "p2"}, "b": {"p2", "p3"}, "c": {"p4", "p5"}}
        return routes, patches, mapping, {0: 100., 1: 100., 2: 100., 3: 60., 4: 60.}

    def test_shared_bundle_cost_changes_the_next_choice(self):
        routes, patches, mapping, weights = self.problem()
        result = choose_shared_patches(routes, patches, mapping, weights, 75)
        self.assertEqual([row["query_id"] for row in result["choices"]], ["a", "b"])
        self.assertEqual([row["marginal_cost_units"] for row in result["choices"]], [50, 25])
        self.assertEqual(result["expected_covered_length_m"], 300.)
        self.assertEqual(result["patch_ids"], ["p1", "p2", "p3"])

    def test_zero_cost_aliases_and_partial_overlap_never_count_twice(self):
        routes, patches, mapping, weights = self.problem()
        routes = routes[:2]
        del mapping["c"]
        routes.append({"query_id": "alias"})
        mapping["alias"] = set(mapping["a"])
        patches["p2"]["expected_support"] = {0: [(0., .5)]}
        result = choose_shared_patches(routes, patches, mapping, weights, 75)
        self.assertIn("alias", result["supported_query_ids"])
        self.assertEqual(result["expected_covered_length_m"], 200.)
        self.assertEqual(sum(row["marginal_cost_units"] for row in result["choices"]), result["used_cost_units"])
        self.assertEqual(len({p for row in result["choices"] for p in row["new_patch_ids"]}), len(result["patch_ids"]))

    def test_budget_cost_validation_and_nonuniform_patch_costs(self):
        problem = self.problem()
        original = deepcopy(problem)
        self.assertEqual(choose_shared_patches(*problem, 0)["patch_ids"], [])
        costs = {key: 10 for key in problem[1]}
        result = choose_shared_patches(*problem, 30, costs)
        self.assertEqual(result["used_cost_units"], 30)
        self.assertEqual(problem, original)
        for budget in (-1, True, 1.5):
            with self.assertRaises(ValueError):
                choose_shared_patches(*problem, budget)
        costs["p1"] = 0
        with self.assertRaises(ValueError):
            choose_shared_patches(*problem, 30, costs)

    def test_partial_coverage_and_looping_boundary_geometry(self):
        line = LineString([(0, 0), (2, 0), (0, 0)])
        pieces = fractions_in_box(line, (.5, -.1, 1.5, .1))
        self.assertEqual(pieces, [(.125, .375), (.625, .875)])
        self.assertAlmostEqual(range_size(pieces), .5)
        boundary = fractions_in_box(LineString([(0, 0), (2, 0)]), (0, 0, 1, 1))
        self.assertAlmostEqual(range_size(boundary), .5)

    def fixture(self):
        value = fixtures.RouteAcquisitionTests()
        value.setUp()
        self.addCleanup(value.doCleanups)
        return value

    def test_catalog_includes_partial_off_route_roads_and_keeps_full_corridor_cost(self):
        value = self.fixture()
        edge = value.pool["queries"][0]["expected_edge_ids"][0]
        route = dict(value.pool["queries"][0], expected_edge_ids=[edge])
        weights = {key: road["length_m"] for key, location in value.network.edge_index.items()
                   for road in [value.network.graph.edges[location]]}
        patches, _ = build_patch_catalog(value.network, [route], weights)
        support = {key for patch in patches.values() for key in patch["expected_support"]}
        self.assertTrue(support - {edge})
        self.assertTrue(any(0 < range_size(ranges) < 1 for patch in patches.values()
                            for ranges in patch["expected_support"].values()))
        self.assertTrue(all(p["tile_units"] == 25 for p in patches.values()))

    def test_selection_roundtrips_to_exact_acquisition_grid_without_requests(self):
        value = self.fixture()
        weights = {key: value.network.graph.edges[location]["length_m"]
                   for key, location in value.network.edge_index.items() if key in {0, 1, 2, 3, 4, 5}}
        output = value.root / "shared"
        payload = optimize(value.network, value.region, value.pool, weights, [0, 100], output)
        plan = build_corridor_plan(value.network, value.pool, payload, allowance=100, max_tiles=100)
        result = payload["patch_selection_results"]["100"]
        self.assertEqual(sorted(p["patch_id"] for p in plan["requests"]), result["patch_ids"])
        self.assertEqual(plan["planned_tile_units"], result["used_cost_units"])
        expected_standalone = sum(len(payload["selections"]["100"][i]["requested_patch_ids"]) * 25
                                  for i in range(len(result["choices"])))
        self.assertEqual(plan["sum_standalone_corridor_tile_units"], expected_standalone)
        self.assertEqual(plan["purchase_bundle_count"], len(result["choices"]))
        self.assertFalse(plan["executed"])
        with self.assertRaisesRegex(ValueError, "grid differs"):
            build_corridor_plan(value.network, value.pool, payload, allowance=100, radius=0)
        changed = deepcopy(payload)
        changed["patch_selection_results"]["100"]["planned_tile_units"] += 25
        with self.assertRaisesRegex(ValueError, "disagree"):
            build_corridor_plan(value.network, value.pool, changed, allowance=100)

    def test_cli_exports_compatible_selection_and_refuses_overwrite(self):
        value = self.fixture()
        output = value.root / "shared-cli"
        command = [sys.executable, "-m", "traffic_sensing.optimize_patches", "--graph", str(value.graph_path),
                   "--region", str(value.region_path), "--candidates", str(value.pool_dir / "candidates.json"),
                   "--budgets", "0", "100", "--output", str(output)]
        run = subprocess.run(command, capture_output=True, text=True)
        self.assertEqual(run.returncode, 0, run.stderr)
        self.assertIn("no provider requests", run.stdout)
        payload = json.loads((output / "selected_routes.json").read_text())
        self.assertFalse(payload["executed"])
        self.assertEqual(subprocess.run(command, capture_output=True).returncode, 1)


if __name__ == "__main__":
    unittest.main()
