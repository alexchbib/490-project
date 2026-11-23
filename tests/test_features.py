import unittest
import numpy as np
import pandas as pd
from traffic_sensing.history import historical_features
from traffic_sensing.prepare_collected import BASE_FEATURES, REAL_FEATURES, decision_features
from traffic_sensing.train_collected import select_candidate, target_weights
from traffic_sensing.recommend_collected import choose_areas


def reading(day, hour, level, available=None):
    captured = pd.Timestamp(f"2026-10-{day:02d}T{hour}:00+03:00")
    return {"capture_at": captured.isoformat(),
            "available_at": available or (captured + pd.Timedelta(minutes=1)).isoformat(),
            "speed_level": level, "interval_id": "road-1"}


class FeatureTests(unittest.TestCase):
    def setUp(self):
        self.records = [reading(day, hour, value) for day in [19, 20, 21]
                        for hour, value in [("08:00", 1), ("08:30", 4)]]
        self.cached = reading(22, "08:00", 1)
        self.decision = pd.Timestamp("2026-10-22T08:15:00+03:00")

    def test_profile_is_bounded_and_depends_on_observation_age(self):
        profile = historical_features(self.records, self.cached, self.decision)
        later = historical_features(self.records, self.cached, self.decision + pd.Timedelta(minutes=15))
        self.assertEqual(profile["history_support_days"], 3)
        self.assertGreaterEqual(profile["historical_busy_rate"], 0)
        self.assertLessEqual(profile["historical_busy_rate"], 1)
        self.assertGreater(later["historical_change_risk"], profile["historical_change_risk"])

    def test_profiles_ignore_target_future_and_post_cache_reference_data(self):
        expected = historical_features(self.records, self.cached, self.decision)
        hidden = [reading(22, "08:05", 6), reading(22, "08:15", 4),
                  reading(23, "08:00", 6),
                  reading(21, "08:45", 6, "2026-10-22T08:10:00+03:00")]
        actual = historical_features(self.records + hidden, self.cached, self.decision)
        self.assertEqual(actual, expected)

    def test_one_densely_sampled_day_does_not_count_as_many_days(self):
        profile = historical_features(self.records[:2] * 50, self.cached, self.decision)
        self.assertEqual(profile["history_support_days"], 0)
        self.assertTrue(np.isnan(profile["historical_change_risk"]))

    def test_long_unobserved_gaps_are_not_counted_as_stable_transitions(self):
        sparse = [reading(day, "08:00", 1) for day in [19, 20, 21]]
        profile = historical_features(sparse, self.cached, self.decision)
        self.assertTrue(np.isnan(profile["historical_change_risk"]))

    def test_same_feature_builder_for_training_and_inference_and_small_schema(self):
        profile = historical_features(self.records, self.cached, self.decision)
        features = decision_features(self.cached, None, self.decision, {}, profile)
        self.assertEqual(len(REAL_FEATURES), 13)
        self.assertEqual(len(BASE_FEATURES), 6)
        self.assertTrue(set(profile) <= set(features))
        self.assertNotIn("interval_id", REAL_FEATURES)
        self.assertNotIn("temperature_c", REAL_FEATURES)
        self.assertNotIn("humidity_percent", REAL_FEATURES)
        self.assertNotIn("wind_speed_metric", REAL_FEATURES)

    def test_selection_prefers_simpler_within_daily_validation_uncertainty(self):
        def candidate(score, count, error=0., eligible=True):
            return {"eligible": eligible, "effective_feature_count": count,
                    "validation": {"brier_score": score, "daily_standard_error": error}}
        candidates = {"baseline": candidate(.25, 0), "core": candidate(.108, 6),
                      "history": candidate(.105, 9), "rain": candidate(.10, 13, .01)}
        selected, _ = select_candidate(candidates)
        self.assertEqual(selected, "core")
        candidates["unsupported"] = candidate(.001, 99, eligible=False)
        self.assertEqual(select_candidate(candidates)[0], "core")

    def test_cache_variants_have_one_total_weight_per_observed_target(self):
        frame = pd.DataFrame({"interval_id": ["a", "a", "a", "b"],
                              "decision_at": ["t"] * 4, "refresh_needed": [0, 1, 1, 0]})
        weights = target_weights(frame)
        self.assertAlmostEqual(weights[:3].sum(), 1.)
        self.assertEqual(weights[3], 1.)

    def test_selection_never_exceeds_budget_for_any_valid_probabilities(self):
        actions = [{"action_id": str(i), "expected_tiles": cost,
                    "intervals": [str(i), str(i + 1), str(i)]}
                   for i, cost in enumerate([1, 9, 25, 1, 9])]
        rng = np.random.default_rng(42)
        for budget in [0, 1, 8, 9, 10, 25, 45]:
            for _ in range(10):
                probabilities = {str(i): float(rng.random()) for i in range(6)}
                selected, remaining = choose_areas(actions, probabilities, budget)
                spent = sum(a["expected_tiles"] for a in selected)
                self.assertLessEqual(spent, budget)
                self.assertEqual(spent + remaining, budget)
                covered = set()
                for selected_action in selected:
                    fresh = set(selected_action["intervals"]) - covered
                    self.assertAlmostEqual(selected_action["expected_refresh_value"],
                                           sum(probabilities[i] for i in fresh))
                    covered.update(fresh)

    def test_invalid_costs_and_probabilities_fail_closed(self):
        for cost in [0, -1, .5]:
            with self.assertRaises(ValueError):
                choose_areas([{"action_id": "a", "expected_tiles": cost, "intervals": ["x"]}], {"x": .5}, 9)
        with self.assertRaises(ValueError):
            choose_areas([], {"x": float("nan")}, 9)


if __name__ == "__main__":
    unittest.main()
