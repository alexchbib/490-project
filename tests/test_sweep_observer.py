"""The replay's optional per-sweep observer: read-only, and its per-sweep terms add up to the published row."""

import unittest

import pandas as pd
from sklearn.dummy import DummyClassifier

from traffic_sensing.corridor_study import replay_corridor_policies
from traffic_sensing.sweep_picker import TERMS, aggregate_from_sweeps, paired_bootstrap, sweep_terms

POLICIES = ("optimized_fixed", "optimized_oldest_first", "optimized_ml")


def _replay(**observers):
    start = pd.Timestamp("2026-11-25T06:00:00+02:00").tz_convert("UTC")
    records = []
    for slot in range(12):
        at = start + pd.Timedelta(minutes=30 * slot)
        for cid, base in (("a", 100.0), ("b", 200.0), ("c", 150.0)):
            for leg in (1, 2):
                if cid == "c" and leg == 2 and slot == 4:
                    continue  # one missing reference reading
                duration = base * leg * (1.0 + 0.3 * ((slot + leg) % 3))
                records.append({
                    "snapshot_id": f"s{slot}", "corridor_id": cid, "leg_id": f"{cid}{leg}", "req_ts": at,
                    "avail_ts": at + pd.Timedelta(minutes=2 if slot % 4 else 0, seconds=20),
                    "detour_flag": cid == "b" and slot == 7, "duration_sec": duration,
                    "delay_ratio": duration / (base * leg), "tier": 0 if (slot + leg) % 3 == 0 else 2,
                    "live_speed_kph": 30.0, "local_date": at.tz_convert("Asia/Beirut").date(),
                })
    config = {"corridors": [
        {"corridor_id": cid, "legs": [{"leg_id": f"{cid}{leg}", "edge_ids": [10 * i + leg],
                                       "expected_distance_m": 100.0 * leg + 10 * i} for leg in (1, 2)]}
        for i, cid in enumerate(("a", "b", "c"))
    ]}
    est = DummyClassifier(strategy="prior").fit(pd.DataFrame({"age_minutes": [0.0, 1.0]}), [0, 1])
    return replay_corridor_policies(
        config, pd.DataFrame(records), [], {"estimator": est, "features": ["age_minutes"]}, start,
        budget_fractions=(0.35, 0.5, 1.0), policies=POLICIES, **observers,
    )


def rebuild_row(sweeps):
    """The replay's row formulas applied to sums of the observed per-sweep terms."""
    return aggregate_from_sweeps([{"calls": s["calls"], "peak_hour": s["peak_hour"], "terms": sweep_terms(s["legs"])}
                                  for s in sweeps])


class SweepObserverTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.sweeps = []
        cls.rows_observed, cls.meta = _replay(sweep_observer=cls.sweeps.append)
        cls.rows_plain, _ = _replay()

    def test_observer_does_not_change_the_replay(self):
        self.assertEqual(self.rows_observed, self.rows_plain)

    def test_called_once_per_policy_budget_and_sweep(self):
        keys = [(s["policy"], s["budget_fraction"], s["sweep_index"]) for s in self.sweeps]
        self.assertEqual(len(keys), len(set(keys)))
        self.assertEqual(len(keys), len(POLICIES) * 3 * self.meta["test_snapshots"])

    def test_per_sweep_terms_reproduce_every_row(self):
        for row in self.rows_plain:
            sweeps = [s for s in self.sweeps
                      if s["policy"] == row["policy"] and round(s["budget_fraction"], 2) == row["budget_fraction"]]
            rebuilt = rebuild_row(sweeps)
            self.assertEqual(rebuilt, {key: row[key] for key in rebuilt}, (row["policy"], row["budget_fraction"]))

    def test_terms_are_consistent_per_leg(self):
        for sweep in self.sweeps:
            self.assertEqual(sweep["calls"], len(sweep["selected"]))
            for lid, parts in sweep["legs"].items():
                interval = parts["supported"]
                self.assertAlmostEqual(parts["known"] + parts["unknown"], interval, places=6)
                self.assertLessEqual(parts["outdated"], interval + 1e-6)
                self.assertGreaterEqual(parts["outdated"], parts["unknown"] - 1e-9)
            for obs in sweep["pre_decision_cache"].values():
                self.assertLessEqual(obs["avail_ts"], sweep["decision_at"])


class PairedBootstrapTest(unittest.TestCase):
    @staticmethod
    def terms(outdated, supported, eta_err, known):
        return {"supported": supported, "outdated": outdated, "unknown": 0.0, "fresh60": 0.0,
                "eta_err": eta_err, "eta_pct_err": 0.0, "known": known}

    def test_identical_policies_give_a_zero_interval(self):
        rows = [self.terms(o, 10.0, 3.0 * o, 9.0) for o in (1.0, 2.0, 5.0, 0.0)]
        result = paired_bootstrap(rows, rows, resamples=500)["metrics"]
        for metric in result.values():
            self.assertEqual(metric["difference_ml_minus_fixed"], 0.0)
            self.assertEqual(metric["ci95"], [0.0, 0.0])
            self.assertEqual(metric["sweeps_tied"], 4)

    def test_point_estimate_is_the_ratio_of_sums_and_inside_the_interval(self):
        ml = [self.terms(1.0, 10.0, 2.0, 10.0), self.terms(3.0, 30.0, 9.0, 30.0)]
        fixed = [self.terms(2.0, 10.0, 4.0, 10.0), self.terms(3.0, 30.0, 6.0, 30.0)]
        result = paired_bootstrap(ml, fixed, resamples=2000)
        outdated = result["metrics"]["time_weighted_outdated_rate_pct"]
        self.assertEqual(outdated["optimized_ml"], 10.0)    # 4 / 40
        self.assertEqual(outdated["optimized_fixed"], 12.5)  # 5 / 40
        self.assertEqual(outdated["difference_ml_minus_fixed"], -2.5)
        self.assertLessEqual(outdated["ci95"][0], -2.5)
        self.assertGreaterEqual(outdated["ci95"][1], -2.5)
        self.assertEqual((outdated["sweeps_ml_lower"], outdated["sweeps_fixed_lower"]), (1, 0))
        self.assertEqual(result["metrics"]["eta_mae_sec"]["difference_ml_minus_fixed"], round(11 / 40 - 10 / 40, 4))

    def test_refuses_unpaired_input(self):
        with self.assertRaises(ValueError):
            paired_bootstrap([self.terms(1, 1, 1, 1)], [], resamples=10)


if __name__ == "__main__":
    unittest.main()
