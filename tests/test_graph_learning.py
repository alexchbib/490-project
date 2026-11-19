from copy import deepcopy
from datetime import timedelta
import json
from pathlib import Path
import unittest

from joblib import load
import pandas as pd

import test_graph_replay as replay_fixtures
from traffic_sensing.course_study import choose_operating_point, phase_dataset, run_study
from traffic_sensing.graph_features import FEATURE_SETS, build_examples, cell_records, features
from traffic_sensing.graph_model import RefreshPriorities
from traffic_sensing.graph_replay import Cache, replay, utc, validate_dataset
from traffic_sensing.optimize_routes import load_pool
from traffic_sensing.prepare_graph import prepare
from traffic_sensing.replay_graph import demo_dataset
from traffic_sensing.route_candidates import export_candidates, generate_candidates
from traffic_sensing.train_graph import train


class GraphLearningTests(unittest.TestCase):
    def setUp(self):
        # Reuse the event fixture without re-running its tests.
        self.fixture = replay_fixtures.GraphReplayTests("test_zero_budget_keeps_entire_target_unknown_and_reference_hidden")
        self.fixture.setUp()
        self.addCleanup(self.fixture.doCleanups)
        self.root = self.fixture.root
        self.dataset = self.fixture.load(self.fixture.raw(rounds=6))

    def long_dataset(self):
        f = self.fixture
        generated = generate_candidates(f.network, f.region, anchor_count=2, min_spacing_m=0)
        directory = self.root / "pool"
        export_candidates(f.network, f.region, generated, directory, plot=False)
        pool, weights = load_pool(directory / "candidates.json", f.network, f.region)
        raw = demo_dataset(f.network, f.region, pool, weights, action_count=2, days=14, rounds_per_day=8, random_trials=1)
        return validate_dataset(f.network, f.region, raw)

    def test_partial_missing_mixed_and_conflicting_cells_are_not_fabricated_labels(self):
        at = self.fixture.at
        row = {"edge_id": 0, "start_fraction": 0., "end_fraction": .5, "raw_speed_level": 1,
               "collected_at": at, "available_at": at}
        records, report = cell_records([row, row], "g", 1)
        self.assertEqual(records, [])
        records, _ = cell_records([row, row], "g", 4)
        self.assertEqual(len(records), 2)
        mixed = dict(row, start_fraction=.5, end_fraction=1., raw_speed_level=4)
        self.assertEqual(cell_records([row, mixed], "g", 1)[0], [])
        conflict = dict(row, raw_speed_level=2)
        self.assertEqual(cell_records([row, conflict], "g", 4)[0], [])

    def test_variants_share_target_weight_and_graph_identifiers_are_not_features(self):
        rows, report = build_examples(self.dataset)
        self.assertTrue(rows)
        totals = pd.DataFrame(rows).groupby(["interval_id", "decision_at"]).sample_weight.sum()
        self.assertTrue((totals == 1).all())
        self.assertEqual([len(FEATURE_SETS[name]) for name in ["core", "history", "weather"]], [6, 9, 13])
        self.assertNotIn("edge_id", FEATURE_SETS["weather"])
        self.assertNotIn("interval_id", FEATURE_SETS["weather"])

    def test_future_target_categories_change_labels_without_changing_features(self):
        original, _ = build_examples(self.dataset)
        modified = deepcopy(self.dataset)
        at = max(modified["checkpoints"])
        for row in modified["checkpoints"][at]:
            row["raw_speed_level"] = 4
        changed, _ = build_examples(modified)
        first = [row for row in original if row["decision_at"] == at.isoformat()]
        second = [row for row in changed if row["decision_at"] == at.isoformat()]
        self.assertEqual([[row[name] for name in FEATURE_SETS["weather"]] for row in first],
                         [[row[name] for name in FEATURE_SETS["weather"]] for row in second])
        self.assertNotEqual([row["refresh_needed"] for row in first], [row["refresh_needed"] for row in second])

    def test_delayed_history_and_future_or_stale_weather_cannot_enter_features(self):
        records, _ = cell_records([row for group in self.dataset["checkpoints"].values() for row in group], "g")
        group = [row for row in records if row["edge_id"] == 0]
        cached, at = group[0], group[-1]["capture_at"]
        context = [{"valid_at": at.isoformat(), "available_at": (at + timedelta(minutes=1)).isoformat(), "rain_condition": 1}]
        before = features(group, cached, at, context)
        self.assertEqual(before["weather_missing"], 1)
        altered = deepcopy(group)
        for row in altered[1:]:
            row["speed_level"] = 4
        self.assertEqual(before, features(altered, cached, at, context))
        stale = [{"valid_at": (at - timedelta(hours=3)).isoformat(), "available_at": (at - timedelta(hours=2)).isoformat(), "rain_condition": 1}]
        self.assertEqual(features(group, cached, at, stale)["weather_missing"], 1)
        self.assertEqual(before["history_support_days"], 0)

    def test_sparse_data_selects_constant_and_does_not_score_test_before_freeze(self):
        frame, preparation = prepare(self.dataset, self.root / "features")
        artifact, report = train(frame, preparation, "2026-11-09T09:25:00Z", "2026-11-09T09:45:00Z",
                                 self.root / "model", evaluate_test=False)
        self.assertEqual(artifact["candidate"], "constant_baseline")
        self.assertFalse(report["data_sufficient_for_selection"])
        self.assertNotIn("selected_test", report)
        changed = frame.copy()
        mask = pd.to_datetime(changed.decision_at, utc=True) >= pd.Timestamp("2026-11-09T09:45:00Z")
        changed.loc[mask, "refresh_needed"] = 1 - changed.loc[mask, "refresh_needed"]
        _, second = train(changed, preparation, "2026-11-09T09:25:00Z", "2026-11-09T09:45:00Z",
                          self.root / "model2", evaluate_test=False)
        self.assertEqual(report["selected_candidate"], second["selected_candidate"])
        self.assertEqual(report["candidates"], second["candidates"])

    def test_selected_policy_respects_costs_and_future_hidden_reference_is_irrelevant(self):
        frame, preparation = prepare(self.dataset, self.root / "features")
        artifact, _ = train(frame, preparation, "2026-11-09T09:25:00Z", "2026-11-09T09:45:00Z", self.root / "model")
        subset = phase_dataset(self.dataset, utc("2026-11-09T09:45:00Z"))
        result = replay(subset, 2, "learned", RefreshPriorities(artifact, subset))
        self.assertLessEqual(result["summary"]["reserved_units"], 2)
        self.assertTrue(any(event["selection_reason"] == "budgeted_oldest_sentinel" for event in result["events"]))
        altered = deepcopy(subset)
        for group in altered["checkpoints"].values():
            for row in group:
                row["raw_speed_level"] = 4
        second = replay(altered, 2, "learned", RefreshPriorities(artifact, altered))
        self.assertEqual(result["events"], second["events"])
        self.assertEqual(result["final_cache"], second["final_cache"])
        wrong = dict(artifact, data_mode="recorded_reviewed")
        with self.assertRaisesRegex(ValueError, "mode mismatch"):
            RefreshPriorities(wrong, subset)

    def test_final_test_rows_cannot_choose_operating_budget(self):
        rows = [{"phase": "test", "pool": "optimized", "policy": "learned", "allowance_per_day_equivalent": 1,
                 "mean_policy_unknown_fraction": 0., "reference_conditioned_unknown_or_disagree_fraction": 0.}]
        self.assertIsNone(choose_operating_point(rows)["selected_allowance_per_day_equivalent"])
        rows.append(dict(rows[0], phase="validation", allowance_per_day_equivalent=4))
        self.assertEqual(choose_operating_point(rows)["selected_allowance_per_day_equivalent"], 4)

    def test_long_fixture_completes_training_experiment_map_and_report_with_shared_reference(self):
        dataset = self.long_dataset()
        output = self.root / "study"
        report = run_study(self.fixture.network, self.fixture.region, dataset, output,
            "2026-11-16T00:00:00+02:00", "2026-11-19T00:00:00+02:00", budgets=[0, 4], cells_per_edge=2, plot=False)
        self.assertTrue(report["model"]["data_sufficient_for_selection"])
        self.assertEqual(report["model"]["candidates"]["core"]["model_type"], "regularized_random_forest")
        self.assertEqual(report["model"]["heldout_evaluation"], "completed_after_selection")
        self.assertTrue((output / "COURSE_REPORT.md").exists())
        study = json.loads((output / "map/study.json").read_text())
        self.assertEqual(study["data_mode"], "synthetic_fixture")
        self.assertEqual(len(study["roads"]["features"]), len(dataset["weights"]))
        self.assertTrue(all("speed_level" not in feature["properties"] for feature in study["roads"]["features"]))
        for row in report["results"]:
            self.assertLessEqual(row["reserved_units"], row["budget_units"])
        supported = [row["mean_reference_supported_fraction"] for row in report["results"] if row["phase"] == "test"]
        self.assertLess(max(supported) - min(supported), 1e-10)


if __name__ == "__main__":
    unittest.main()
