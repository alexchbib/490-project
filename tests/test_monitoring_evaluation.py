from datetime import timedelta
import csv
import json
import unittest

import test_graph_replay as fixtures
from traffic_sensing.graph_replay import Cache, evaluate, replay, utc
from traffic_sensing.monitoring_evaluation import evaluate_detection, reference_changes
from traffic_sensing.replay_graph import export_replay


class MonitoringEvaluationTests(unittest.TestCase):
    def setUp(self):
        self.at = utc("2026-11-12T09:00:00Z")

    def observation(self, level, collected, available=None, start=0., end=1.):
        return {"edge_id": 0, "raw_speed_level": level, "start_fraction": start, "end_fraction": end,
                "collected_at": self.at + timedelta(minutes=collected),
                "available_at": self.at + timedelta(minutes=available if available is not None else collected)}

    def dataset(self, levels=(1, 4, 4, 1), minutes=(0, 10, 20, 30), end=40):
        return {"weights": {0: 100., 1: 100.}, "decisions": [self.at, self.at + timedelta(minutes=end)],
                "checkpoints": {self.at + timedelta(minutes=minute): [] if level is None else [self.observation(level, minute)]
                                for minute, level in zip(minutes, levels)}}

    def test_delays_use_availability_and_length_weighting_not_collection_time(self):
        dataset = self.dataset()
        reference = reference_changes(dataset)
        summary, rows = evaluate_detection(reference, [self.observation(4, 12, 15), self.observation(1, 31, 35)], dataset["weights"])
        self.assertEqual(summary["reference_change_count"], 2)
        self.assertEqual(summary["fully_detected_change_count"], 2)
        self.assertEqual(summary["mean_detection_delay_minutes"], 5)
        self.assertEqual(summary["p95_detection_delay_minutes"], 5)
        self.assertEqual(summary["detected_change_length_fraction"], 1)
        self.assertEqual(rows[0]["status"], "detected")

    def test_missing_gaps_cold_start_and_same_source_contradictions_do_not_invent_events(self):
        for dataset in (self.dataset((1, None, 4), (0, 10, 20)), self.dataset((1, 4), (0, 120), end=130),
                        self.dataset((4, 4), (0, 10))):
            self.assertEqual(reference_changes(dataset)["events"], [])
        dataset = self.dataset((1, 4), (0, 10))
        for rows in dataset["checkpoints"].values():
            rows[0].update(source_observed_at=(self.at - timedelta(minutes=5)).isoformat(),
                           source_observation_time_verified=True, source_time_evidence="Synthetic same source sample")
        self.assertEqual(reference_changes(dataset)["events"], [])

    def test_missed_and_right_censored_changes_are_separate_not_zero_delay(self):
        dataset = self.dataset()
        summary, rows = evaluate_detection(reference_changes(dataset), [], dataset["weights"])
        self.assertEqual(summary["missed_before_next_change_length_m"], 100.)
        self.assertEqual(summary["right_censored_undetected_length_m"], 100.)
        self.assertEqual(summary["undetected_change_count"], 2)
        self.assertIsNone(summary["mean_detection_delay_minutes"])
        self.assertIsNone(summary["p95_detection_delay_minutes"])
        self.assertEqual(summary["detected_change_length_fraction"], 0.)
        self.assertEqual({row["status"] for row in rows}, {"missed_before_next_change", "right_censored_undetected"})

    def test_partial_detection_preserves_common_reference_event_denominator(self):
        dataset = self.dataset((1, 4), (0, 10))
        reference = reference_changes(dataset)
        summary, rows = evaluate_detection(reference, [self.observation(4, 12, 13, end=.25)], dataset["weights"])
        self.assertEqual(summary["reference_change_count"], 1)
        self.assertEqual(summary["partly_detected_change_count"], 1)
        self.assertEqual(summary["detected_changed_length_m"], 25.)
        self.assertEqual(summary["right_censored_undetected_length_m"], 75.)
        self.assertEqual(len({row["event_id"] for row in rows}), 1)

    def test_early_detection_is_reported_without_negative_delay_and_old_matching_cache_does_not_detect(self):
        dataset = self.dataset((1, 4), (0, 10))
        reference = reference_changes(dataset)
        summary, rows = evaluate_detection(reference, [self.observation(4, 8, 9)], dataset["weights"])
        self.assertEqual(summary["observed_before_reference_length_m"], 100.)
        self.assertEqual(rows[0]["status"], "observed_before_reference")
        self.assertIsNone(rows[0]["delay_from_first_reference_minutes"])
        summary, _ = evaluate_detection(reference, [self.observation(4, -10, -9)], dataset["weights"])
        self.assertEqual(summary["detected_changed_length_m"], 0.)

    def test_conflicting_batch_old_arrivals_and_post_episode_data_do_not_create_detection(self):
        dataset = self.dataset()
        reference = reference_changes(dataset)
        readings = [self.observation(4, 12, 15), self.observation(1, 12, 15), self.observation(4, 11, 20),
                    self.observation(4, 35, 36)]
        summary, _ = evaluate_detection(reference, readings, dataset["weights"])
        self.assertEqual(summary["detected_changed_length_m"], 0.)

    def test_no_changes_and_zero_followup_are_handled_without_fabricated_success(self):
        dataset = self.dataset((1, 1), (0, 10))
        summary, rows = evaluate_detection(reference_changes(dataset), [], dataset["weights"])
        self.assertEqual(rows, [])
        self.assertIsNone(summary["detected_change_length_fraction"])
        dataset = self.dataset((1, 4), (0, 10), end=10)
        summary, _ = evaluate_detection(reference_changes(dataset), [self.observation(4, 10, 10)], dataset["weights"])
        self.assertEqual(summary["mean_detection_delay_minutes"], 0.)

    def test_freshness_window_keeps_unknown_roads_in_denominator_and_separates_verified_source(self):
        cache = Cache({0: 100., 1: 100.})
        row = self.observation(1, 0)
        cache.reveal([row], self.at)
        result = evaluate(cache, [], self.at + timedelta(minutes=20), freshness_minutes=15)
        self.assertEqual(result["fresh_target_fraction"], 0.)
        result = evaluate(cache, [], self.at + timedelta(minutes=20), freshness_minutes=30)
        self.assertEqual(result["fresh_target_fraction"], .5)
        self.assertEqual(result["source_fresh_target_fraction"], 0.)
        for value in (0, -1, float("nan")):
            with self.assertRaises(ValueError):
                evaluate(cache, [], self.at, value)

    def test_replay_exports_quality_cost_detection_and_unreconciled_status(self):
        fixture = fixtures.GraphReplayTests()
        fixture.setUp()
        self.addCleanup(fixture.doCleanups)
        raw = fixture.raw(rounds=3)
        for index, checkpoint in enumerate(raw["reference_checkpoints"]):
            checkpoint["observations"][0]["raw_speed_level"] = 4 if index == 1 else 1
        dataset = fixture.load(raw)
        results = [replay(dataset, 0, "oldest_first"), replay(dataset, 2, "fixed_rotation")]
        output = fixture.root / "evaluation"
        output.mkdir()
        export_replay(dataset, results, output, plot=False)
        with (output / "quality_vs_cost.csv").open() as file:
            rows = list(csv.DictReader(file))
        self.assertEqual(rows[0]["reconciled_selected_gross_usd"], "")
        self.assertEqual(rows[0]["cost_evaluation_mode"], "synthetic_units_only")
        self.assertTrue((output / "detection_events.csv").exists())
        self.assertTrue((output / "policy_expenses.csv").exists())
        self.assertGreater(results[0]["summary"]["reference_change_count"], 0)
        self.assertEqual(results[0]["summary"]["detected_change_length_fraction"], 0)


if __name__ == "__main__":
    unittest.main()
