import unittest
import numpy as np
import pandas as pd

from traffic_sensing.core import Monitor, Query, allowance, coverage_pool, query_priorities
from traffic_sensing.data import ReplayCollector
from traffic_sensing.experiment import simulate


class CoreTests(unittest.TestCase):
    def test_pacing_spends_exact_budget_without_early_overspend(self):
        for budget in [1, 47, 96, 101, 192]:
            spent = 0
            for step in range(96):
                quota = allowance(step, budget, 96)
                self.assertGreaterEqual(quota, 0)
                spent += quota
                self.assertEqual(spent, (step + 1) * budget // 96)
            self.assertEqual(spent, budget)

    def test_spatial_selection_avoids_redundant_coverage(self):
        queries = [Query("long", 0, 3, (0, 1, 2)), Query("overlap", 1, 3, (1, 2)),
                   Query("other", 4, 6, (3, 4))]
        selected = coverage_pool(queries, 2, np.ones(5))
        self.assertEqual([q.id for q in selected], ["long", "other"])
        selected = query_priorities(queries, np.ones(5), 2)
        self.assertEqual([q.id for q in selected], ["long", "other"])

    def test_replay_returns_only_requested_edges(self):
        collector = ReplayCollector(np.array([[2, 1, 0]]))
        self.assertEqual(collector.collect(Query("one", 0, 1, (1,)), 0), {1: 1})

    def test_features_depend_on_collected_history_only(self):
        monitor = Monitor(3)
        monitor.reveal(0, {0: 1})
        row = monitor.features(4, pd.Timestamp("2026-09-07T08:00:00Z"), 0,
                               [[1, 2], [0], [0]])
        self.assertEqual(row[0, 0], 4)
        self.assertEqual(row[0, 1], 1)
        self.assertEqual(row[1, 1], -1)
        self.assertEqual(row[0, -1], -1)  # Neighbor values remain unknown.

    def test_future_reference_cannot_change_earlier_adaptive_decisions(self):
        class Model:
            classes_ = np.array([0, 1])

            def predict_proba(self, features):
                p = np.minimum(features[:, 0] / 10, .95)
                return np.column_stack([1 - p, p])

        times = pd.date_range("2026-09-07", periods=12, freq="15min")
        pool = [Query("a", 0, 1, (0,)), Query("b", 1, 2, (1,))]
        a = np.zeros((12, 2), dtype=int)
        b = a.copy()
        b[6:] = 2
        def decisions(reference):
            return [[q.id for q in chosen] for _, chosen, _, _ in simulate(
                times, np.zeros(12), ReplayCollector(reference), 2, pool,
                [[1], [0]], 96, True, Model(), 42)]
        self.assertEqual(decisions(a)[:6], decisions(b)[:6])

    def test_full_observation_reproduces_reference(self):
        times = pd.date_range("2026-09-07", periods=4, freq="15min")
        reference = np.array([[0, 2], [1, 0], [2, 1], [0, 0]])
        pool = [Query("a", 0, 1, (0,)), Query("b", 1, 2, (1,))]
        for step, _, cached, _ in simulate(times, np.zeros(4), ReplayCollector(reference),
                                            2, pool, [[1], [0]], 192):
            np.testing.assert_array_equal(cached, reference[step])


if __name__ == "__main__":
    unittest.main()
