from copy import deepcopy
from datetime import timedelta
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import networkx as nx

from test_road_graph import fixture_graph, fixture_region
from traffic_sensing.graph_replay import (Cache, content_hash, evaluate, load_dataset, partition,
                                          replay, select_actions, utc)
from traffic_sensing.replay_graph import demo_dataset, export_replay
from traffic_sensing.road_graph import load_road_graph
from traffic_sensing.route_candidates import export_candidates, generate_candidates
from traffic_sensing.optimize_routes import load_pool


class GraphReplayTests(unittest.TestCase):
    def test_section_observations_cannot_be_silently_reused_as_directed_labels(self):
        from traffic_sensing.graph_replay import validate_dataset
        raw = self.raw()
        raw["observation_unit"] = "road_section"
        with self.assertRaisesRegex(ValueError, "section-aware"):
            validate_dataset(self.network, self.region, raw)
        raw.pop("observation_unit")
        raw["responses"][0]["observations"][0]["section_id"] = 1
        with self.assertRaisesRegex(ValueError, "directed replay labels"):
            validate_dataset(self.network, self.region, raw)

    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.graph_path = self.root / "graph.graphml"
        nx.write_graphml(fixture_graph(), self.graph_path)
        self.network = load_road_graph(self.graph_path)
        self.region = fixture_region()
        self.region_path = self.root / "region.geojson"
        self.region_path.write_text(json.dumps(self.region))
        self.at = utc("2026-11-09T09:00:00Z")

    def observation(self, edge=0, level=1, start=0., end=1., minutes=0, delay=0):
        collected = self.at + timedelta(minutes=minutes)
        return {"edge_id": edge, "raw_speed_level": level, "start_fraction": start, "end_fraction": end,
                "collected_at": collected.isoformat(), "available_at": (collected + timedelta(minutes=delay)).isoformat()}

    def raw(self, actions=None, rounds=3):
        decisions = [self.at + timedelta(minutes=10 * step) for step in range(rounds)]
        actions = actions or [
            {"query_id": "a", "kind": "route", "origin_node": 0, "destination_node": 1, "expected_edge_ids": [0], "cost_units": 1},
            {"query_id": "b", "kind": "route", "origin_node": 1, "destination_node": 0, "expected_edge_ids": [2], "cost_units": 1}]
        responses, references = [], []
        for step, at in enumerate(decisions):
            for action in actions:
                responses.append({"query_id": action["query_id"], "requested_at": at.isoformat(),
                    "available_at": (at + timedelta(minutes=1)).isoformat(), "status": "SUCCEEDED",
                    "reported_cost_units": action["cost_units"], "observations": [self.observation(edge, minutes=10 * step, delay=1)
                        for edge in action["expected_edge_ids"]]})
            checkpoint = at + timedelta(minutes=2)
            references.append({"at": checkpoint.isoformat(), "observations": [self.observation(edge, minutes=10 * step + 2)
                                                                                 for edge in [0, 1, 2, 3]]})
        return {"schema_version": 1, "data_mode": "synthetic_fixture", "graph_version": self.network.graph_version,
            "region_version": "region-" + content_hash(self.region), "query_version": "fixture-actions-v1",
            "cost_unit": "fixture_attempt_units", "decision_times": [at.isoformat() for at in decisions],
            "actions": actions, "responses": responses, "reference_checkpoints": references,
            "reference_acquisition_expense": {"usd": 0, "note": "fixture"}}

    def load(self, raw):
        path = self.root / "events.json"
        path.write_text(json.dumps(raw))
        return load_dataset(self.network, self.region, path)

    def test_zero_budget_keeps_entire_target_unknown_and_reference_hidden(self):
        dataset = self.load(self.raw())
        for policy in ("fixed_rotation", "oldest_first"):
            result = replay(dataset, 0, policy)
            self.assertEqual(result["events"], [])
            self.assertEqual(result["final_cache"], {})
            self.assertEqual(result["summary"]["reserved_units"], 0)
            self.assertEqual(result["summary"]["mean_policy_unknown_fraction"], 1.)
            self.assertEqual(result["summary"]["reference_conditioned_unknown_or_disagree_fraction"], 1.)
            self.assertEqual(len(dataset["weights"]), 4)

    def test_each_policy_has_independent_budget_pacing_and_no_input_mutation(self):
        dataset = self.load(self.raw())
        original = deepcopy(dataset)
        for budget in [0, 1, 2, 5, 20]:
            for policy in ("fixed_rotation", "oldest_first"):
                result = replay(dataset, budget, policy)
                self.assertLessEqual(result["summary"]["reserved_units"], budget)
                self.assertTrue(all(event["cumulative_reserved_units"] <= event["earned_units"] <= budget for event in result["events"]))
                self.assertEqual(result["summary"]["reserved_units"], sum(event["reserved_units"] for event in result["events"]))
        self.assertEqual(dataset, original)
        self.assertEqual(replay(dataset, 3, "oldest_first"), replay(dataset, 3, "oldest_first"))

    def test_delays_prevent_early_reveal_and_pending_action_is_not_queried_again(self):
        raw = self.raw(actions=self.raw()["actions"][:1])
        first = raw["responses"][0]
        first["available_at"] = (self.at + timedelta(minutes=15)).isoformat()
        first["observations"][0]["available_at"] = first["available_at"]
        result = replay(self.load(raw), 3, "fixed_rotation")
        self.assertEqual([row["policy_unknown_fraction"] for row in result["metrics"]], [1., 1., .75])
        self.assertEqual([event["requested_at"] for event in result["events"]], [raw["decision_times"][0], raw["decision_times"][2]])
        self.assertEqual(result["events"][0]["available_at"], first["available_at"])

    def test_only_returned_partial_and_bonus_edges_update_cache(self):
        raw = self.raw(actions=self.raw()["actions"][:1], rounds=1)
        raw["responses"][0]["observations"] = [self.observation(2, start=.25, end=.75, delay=1)]
        result = replay(self.load(raw), 1, "fixed_rotation")
        self.assertEqual(set(result["final_cache"]), {"2"})
        self.assertEqual(result["metrics"][0]["policy_unknown_fraction"], .875)
        self.assertEqual(result["final_cache"]["2"][0]["raw_speed_level"], None)
        self.assertEqual(result["final_cache"]["2"][1]["raw_speed_level"], 1)
        self.assertNotIn("0", result["final_cache"])

    def test_failures_missing_responses_and_unfinished_runs_keep_reservations(self):
        raw = self.raw(actions=self.raw()["actions"][:1])
        raw["responses"][0].update(status="FAILED", observations=[], reported_cost_units=0)
        raw["responses"].pop(1)
        raw["responses"][1]["available_at"] = (self.at + timedelta(hours=2)).isoformat()
        raw["responses"][1]["observations"][0]["available_at"] = raw["responses"][1]["available_at"]
        result = replay(self.load(raw), 3, "fixed_rotation")
        self.assertEqual(result["summary"]["reserved_units"], 3)
        self.assertEqual([event["status"] for event in result["events"]], ["FAILED", "MISSING_RECORDED_RESPONSE", "PENDING"])
        self.assertEqual(result["final_cache"], {})
        self.assertEqual(result["summary"]["attempts_without_reported_cost"], 2)
        self.assertEqual(result["summary"]["known_reported_cost_units"], 0)

    def test_unselected_and_future_reference_values_cannot_change_policy_choices_or_cache(self):
        raw = self.raw(rounds=1)
        dataset = self.load(raw)
        for policy in ("fixed_rotation", "oldest_first"):
            original = replay(dataset, 1, policy)
            selected = original["events"][0]["query_id"]
            changed = deepcopy(raw)
            for response in changed["responses"]:
                if response["query_id"] != selected:
                    response["observations"][0]["raw_speed_level"] = 4
            for row in changed["reference_checkpoints"][0]["observations"]:
                row["raw_speed_level"] = 3
            altered = replay(self.load(changed), 1, policy)
            self.assertEqual(original["events"], altered["events"])
            self.assertEqual(original["final_cache"], altered["final_cache"])
            self.assertNotEqual(original["metrics"], altered["metrics"])

    def test_old_arrivals_do_not_rollback_newer_overlapping_cache_and_conflicts_are_unknown(self):
        cache = Cache({0: 100.})
        data = self.load(self.raw())
        old = data["responses"][(self.at, "a")]["observations"][0]
        newer = dict(old, raw_speed_level=4, start_fraction=.25, end_fraction=.75,
                     collected_at=self.at + timedelta(minutes=10), available_at=self.at + timedelta(minutes=11))
        at = self.at + timedelta(minutes=20)
        cache.reveal([newer], at)
        cache.reveal([old], at)
        self.assertEqual([row[2] for row in cache.ranges(0)], [1, 4, 1])
        conflicting = dict(newer, raw_speed_level=2)
        cache.reveal([conflicting], at)
        self.assertEqual([row[2] for row in cache.ranges(0)], [1, None, 1])
        with self.assertRaisesRegex(ValueError, "Unavailable"):
            Cache({0: 100.}).reveal([newer], self.at)

    def test_reference_gaps_are_not_filled_and_full_target_bounds_stay_honest(self):
        raw = self.raw(actions=self.raw()["actions"][:1], rounds=1)
        raw["reference_checkpoints"][0]["observations"] = []
        result = replay(self.load(raw), 1, "fixed_rotation")
        row = result["metrics"][0]
        self.assertEqual(row["reference_gap_fraction"], 1.)
        self.assertIsNone(row["reference_conditioned_unknown_or_disagree_fraction"])
        self.assertEqual(row["whole_target_unknown_or_disagree_lower_fraction"], .75)
        self.assertEqual(row["whole_target_unknown_or_disagree_upper_fraction"], 1.)
        self.assertEqual(row["policy_unknown_fraction"], .75)
        raw = self.raw(rounds=2)
        raw["reference_checkpoints"][1]["observations"] = []
        result = replay(self.load(raw), 0, "oldest_first")
        self.assertEqual(result["metrics"][1]["reference_supported_fraction"], 0.)
        self.assertIsNone(result["metrics"][1]["reference_conditioned_unknown_or_disagree_fraction"])

    def test_age_priority_counts_overlap_once_and_prefers_unknown_actual_support(self):
        cache = Cache({0: 100., 2: 100.})
        actions = self.raw()["actions"]
        duplicate = dict(actions[0], query_id="a-copy")
        selected, _ = select_actions([actions[0], duplicate, actions[1]], cache, self.at, {}, 2, "oldest_first", 0, 60)
        self.assertEqual({row["query_id"] for row in selected}, {"a", "b"})
        observed = self.load(self.raw())["responses"][(self.at, "a")]["observations"]
        at = self.at + timedelta(minutes=2)
        cache.reveal(observed, at)
        chosen, _ = select_actions(actions, cache, at, {}, 1, "oldest_first", 0, 60)
        self.assertEqual(chosen[0]["query_id"], "b")
        self.assertEqual(select_actions(actions, cache, at, {}, 0, "fixed_rotation", 0, 60), ([], 0))

    def test_variable_costs_roll_over_and_infeasible_actions_do_not_overspend(self):
        actions = self.raw()["actions"][:1]
        actions[0]["cost_units"] = 2
        raw = self.raw(actions=actions, rounds=3)
        for policy in ("fixed_rotation", "oldest_first"):
            result = replay(self.load(raw), 3, policy)
            self.assertEqual(result["summary"]["reserved_units"], 2)
            self.assertEqual(result["events"][0]["requested_at"], raw["decision_times"][1])
            self.assertEqual(replay(self.load(raw), 1, policy)["events"], [])

    def test_invalid_identity_cost_time_support_and_unreviewed_real_data_are_refused(self):
        cases = []
        for field in ["graph_version", "region_version"]:
            raw = self.raw(); raw[field] = "wrong"; cases.append(raw)
        raw = self.raw(); raw["actions"][0]["cost_units"] = 0; cases.append(raw)
        raw = self.raw(); raw["responses"][0]["reported_cost_units"] = 2; cases.append(raw)
        raw = self.raw(); raw["responses"][0]["observations"][0]["end_fraction"] = 1.1; cases.append(raw)
        raw = self.raw(); raw["responses"][0]["observations"][0]["edge_id"] = 999; cases.append(raw)
        raw = self.raw(); raw["responses"][0]["observations"][0]["available_at"] = self.at.isoformat(); cases.append(raw)
        raw = self.raw(); raw["reference_checkpoints"][0]["observations"][0]["collected_at"] = self.at.isoformat(); cases.append(raw)
        raw = self.raw(); raw["data_mode"] = "recorded_reviewed"; cases.append(raw)
        for index, raw in enumerate(cases):
            with self.subTest(case=index), self.assertRaises(ValueError):
                self.load(raw)

    def test_demo_export_and_cli_are_labeled_deterministic_and_preserve_inputs(self):
        generated = generate_candidates(self.network, self.region, anchor_count=2, min_spacing_m=0)
        pool_dir = self.root / "pool"
        export_candidates(self.network, self.region, generated, pool_dir, plot=False)
        pool, weights = load_pool(pool_dir / "candidates.json", self.network, self.region)
        raw = demo_dataset(self.network, self.region, pool, weights, action_count=2)
        self.assertEqual(raw, demo_dataset(self.network, self.region, pool, weights, action_count=2))
        self.assertEqual(raw["data_mode"], "synthetic_fixture")
        dataset = self.load(raw)
        results = [replay(dataset, budget, policy) for budget in [0, 8] for policy in ["fixed_rotation", "oldest_first"]]
        output = self.root / "export"
        output.mkdir()
        report = export_replay(dataset, results, output, plot=False)
        self.assertEqual(report["fixed_target_directed_edges"], 4)
        self.assertFalse(report["learned_refresh_model_used"])
        original = self.graph_path.read_bytes()
        command = [sys.executable, "-m", "traffic_sensing.replay_graph", "--demo", "--graph", str(self.graph_path),
            "--region", str(self.region_path), "--candidates", str(pool_dir / "candidates.json"), "--demo-actions", "2",
            "--budgets", "0", "4", "--no-plot", "--output", str(self.root / "cli")]
        run = subprocess.run(command, capture_output=True, text=True)
        self.assertEqual(run.returncode, 0, run.stderr)
        self.assertIn("synthetic_fixture", run.stdout)
        self.assertEqual(original, self.graph_path.read_bytes())
        replayed = subprocess.run([sys.executable, "-m", "traffic_sensing.replay_graph", "--dataset",
            str(self.root / "cli/input_dataset.json"), "--graph", str(self.graph_path), "--region", str(self.region_path),
            "--budgets", "0", "4", "--no-plot", "--output", str(self.root / "replayed")], capture_output=True, text=True)
        self.assertEqual(replayed.returncode, 0, replayed.stderr)
        first_report = json.loads((self.root / "cli/report.json").read_text())
        second_report = json.loads((self.root / "replayed/report.json").read_text())
        self.assertEqual(first_report, second_report)
        repeated = subprocess.run(command, capture_output=True, text=True)
        self.assertNotEqual(repeated.returncode, 0)


if __name__ == "__main__":
    unittest.main()
