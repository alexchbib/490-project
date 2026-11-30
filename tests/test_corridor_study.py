import csv
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd
from shapely.geometry import LineString
from sklearn.dummy import DummyClassifier

from traffic_sensing.corridor_audit import _compare_leg

from traffic_sensing.beirut_corridors import DEFAULT_CORRIDORS_PATH
from traffic_sensing.corridor_map_export import export_corridor_map
from traffic_sensing.corridor_study import (
    _budgets_meeting_limits,
    _daily_quotas,
    apply_training_free_flow_baseline,
    build_supervised_examples,
    build_weather_lookup,
    causal_weather_at,
    fit_historical_change_weights,
    is_material_change,
    load_corridor_dataset,
    replay_corridor_policies,
    run_corridor_study,
)
from traffic_sensing.corridor_collector import OBS_CSV_FIELDS, WEATHER_CSV_FIELDS


def _make_synthetic_corridor_csvs(
    target_dir: Path,
    config: dict,
    days: int = 5,
    seed: int = 42,
    non_uniform: bool = False,
) -> None:
    """Create a realistic multi-day Beirut corridor dataset (rush hours, weekends, rain, detours)."""
    rng = np.random.default_rng(seed)
    target_dir.mkdir(parents=True, exist_ok=True)
    # 2026-11-16 is a Monday; 5 days = Mon..Fri, or 7 days = Mon..Sun
    start = pd.Timestamp("2026-11-16T01:00:00+00:00")  # 03:00 Beirut

    # Realistic non-uniform slot schedule (minutes from 03:00 Beirut)
    beirut_hours = (
        [3, 7, 8, 8.5, 9, 10, 12, 14, 16, 17, 17.5, 18, 19, 21, 23]
        if non_uniform
        else [3 + i for i in range(0, 22)]
    )

    obs_rows = []
    weather_rows = []
    corridors = config["corridors"]

    # Assign per-leg rush sensitivity & directional peak
    leg_meta = {}
    for c_idx, c in enumerate(corridors):
        for leg in c["legs"]:
            leg_meta[leg["leg_id"]] = {
                "corridor_id": c["corridor_id"],
                "leg_index": leg["leg_index"],
                "sector": c["sector"],
                "direction": c["direction"],
                "highway": leg["dominant_highway"],
                "ff_sec": max(15.0, float(leg["expected_free_flow_sec"])),
                "dist_m": float(leg["expected_distance_m"]),
                "is_inbound": c["direction"] in ("inbound", "westbound", "northbound"),
                "rush_amp": 1.15 if c_idx < 8 else 0.45,
            }

    for day in range(days):
        is_rain_day = (day % 3 == 1)
        for h_idx, b_hour in enumerate(beirut_hours):
            req_utc = start + pd.Timedelta(days=day, hours=float(b_hour) - 3.0)
            avail_utc = req_utc + pd.Timedelta(seconds=5)
            snap_id = req_utc.strftime("%Y%m%dT%H%M%SZ")
            is_weekend = (req_utc.tz_convert("Asia/Beirut").weekday() >= 5)
            rain_now = 1 if (is_rain_day and 14.0 <= b_hour <= 20.0) else 0

            weather_rows.append(
                {
                    "snapshot_id": snap_id,
                    "captured_at": req_utc.isoformat(),
                    "weather_valid_at": req_utc.isoformat(),
                    "temperature_c": 20.0 - 3.0 * rain_now,
                    "humidity_pct": 80 if rain_now else 55,
                    "precipitation_mm": 1.8 if rain_now else 0.0,
                    "rain_mm": 1.8 if rain_now else 0.0,
                    "weather_code": 61 if rain_now else 1,
                    "wind_speed_kph": 14.0,
                    "rain_condition": rain_now,
                    "weather_missing": 0,
                    "source": "synthetic-open-meteo",
                }
            )

            for lid, meta in leg_meta.items():
                # Morning inbound peak around 8.5, evening outbound peak around 17.5
                m_peak = math_exp_bump(b_hour, 8.5, 1.4) * (1.2 if meta["is_inbound"] else 0.35)
                e_peak = math_exp_bump(b_hour, 17.5, 1.6) * (0.45 if meta["is_inbound"] else 1.25)
                peak = (m_peak + e_peak) * (0.45 if is_weekend else 1.0)
                ratio = 1.0 + meta["rush_amp"] * peak + 0.35 * rain_now + float(rng.normal(0.0, 0.04))
                ratio = max(0.92, ratio)

                dist = meta["dist_m"]
                detour_flag = False
                # Inject one explicit detour anomaly on leg 0 of corridor 0 on day 1 midday
                if day == 1 and h_idx == 5 and lid == corridors[0]["legs"][0]["leg_id"]:
                    dist = meta["dist_m"] * 1.35
                    detour_flag = True

                dur = round(meta["ff_sec"] * ratio, 2)
                speed_kph = round((dist / 1000.0) / (dur / 3600.0), 2)
                obs_rows.append(
                    {
                        "snapshot_id": snap_id,
                        "provider": "mapbox",
                        "corridors_version": config["corridors_version"],
                        "corridor_id": meta["corridor_id"],
                        "leg_id": lid,
                        "leg_index": meta["leg_index"],
                        "sector": meta["sector"],
                        "direction": meta["direction"],
                        "dominant_highway": meta["highway"],
                        "request_started_at": req_utc.isoformat(),
                        "available_at": avail_utc.isoformat(),
                        "duration_sec": dur,
                        "typical_duration_sec": dur,
                        "expected_free_flow_sec": meta["ff_sec"],
                        "distance_m": round(dist, 1),
                        "expected_distance_m": meta["dist_m"],
                        "detour_pct": round((dist - meta["dist_m"]) / meta["dist_m"], 4),
                        "detour_flag": detour_flag,
                        "live_speed_kph": speed_kph,
                        "live_probe_pct": 0.6,
                        "cong_low": 5,
                        "cong_moderate": 2 if ratio > 1.2 else 0,
                        "cong_heavy": 2 if ratio > 1.55 else 0,
                        "cong_severe": 0,
                        "cong_unknown": 4,
                        "mean_congestion_numeric": 35.0,
                        "bearing_fallback": False,
                        "cost_units": 1,
                        "status": "SUCCEEDED",
                    }
                )

    with (target_dir / "observations.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=OBS_CSV_FIELDS)
        w.writeheader()
        w.writerows(obs_rows)
    with (target_dir / "weather.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=WEATHER_CSV_FIELDS)
        w.writeheader()
        w.writerows(weather_rows)


def math_exp_bump(x: float, mu: float, sigma: float) -> float:
    return float(np.exp(-(((x - mu) / sigma) ** 2)))


class CorridorStudyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.config = json.loads(DEFAULT_CORRIDORS_PATH.read_text(encoding="utf-8"))

    def test_route_audit_distinguishes_reverse_and_equal_length_alternative(self):
        expected = LineString([(0, 0), (100, 100), (200, 0)])
        aligned = LineString([(0, 0), (101, 98), (200, 0)])
        reverse = LineString(list(expected.coords)[::-1])
        different = LineString([(0, 0), (100, -100), (200, 0)])
        self.assertEqual(_compare_leg(expected, aligned)["route_status"], "usable")
        self.assertEqual(_compare_leg(expected, reverse)["route_status"], "diverted")
        self.assertEqual(different.length, expected.length)
        self.assertEqual(_compare_leg(expected, different)["route_status"], "diverted")

    def test_replay_keeps_old_reading_until_response_arrives(self):
        start = pd.Timestamp("2026-11-25T07:59:00+02:00").tz_convert("UTC")
        records = []
        for index, (minute, duration, lag) in enumerate(((0, 100, 0), (1, 160, 2), (2, 160, 2), (4, 160, 0))):
            at = start + pd.Timedelta(minutes=minute)
            records.append({
                "snapshot_id": str(index), "corridor_id": "c", "leg_id": "l",
                "req_ts": at, "avail_ts": at + pd.Timedelta(minutes=lag), "detour_flag": False,
                "duration_sec": duration, "delay_ratio": duration / 100, "tier": 0 if duration == 100 else 2,
                "live_speed_kph": 30.0, "local_date": at.date(),
            })
        config = {"corridors": [{"corridor_id": "c", "legs": [
            {"leg_id": "l", "edge_ids": [1], "expected_distance_m": 100},
        ]}]}
        est = DummyClassifier().fit(pd.DataFrame({"age_minutes": [0]}), [0])
        rows, _ = replay_corridor_policies(
            config, pd.DataFrame(records), [], {"estimator": est, "features": ["age_minutes"]},
            start, budget_fractions=(1.0,), random_seeds=(42,),
        )
        fixed = next(row for row in rows if row["policy"] == "optimized_fixed")
        self.assertEqual(fixed["actual_api_calls"], 4)
        self.assertEqual(fixed["time_weighted_outdated_rate"], 0.4)
        self.assertEqual(fixed["eta_mae_sec"], 24.0)
        self.assertEqual(fixed["mean_detection_delay_min"], 2.0)

    def test_peak_hour_redistributes_a_shared_budget_on_each_local_day(self):
        times = [pd.Timestamp(f"2026-11-{day}T{hour:02d}:00:00+02:00")
                 for day in (25, 26) for hour in (6, 8, 14, 17)]
        for fraction in (0.5, 0.9, 1.0):
            fixed, fixed_daily = _daily_quotas(times, 10, fraction, peak_weighted=False)
            peak, peak_daily = _daily_quotas(times, 10, fraction, peak_weighted=True)
            self.assertEqual(peak_daily, fixed_daily)
            for start in (0, 4):
                self.assertEqual(sum(peak[start:start + 4]), sum(fixed[start:start + 4]))
                self.assertTrue(all(0 <= n <= 10 for n in peak[start:start + 4]))
                peak_calls = peak[start + 1] + peak[start + 3]
                fixed_peak_calls = fixed[start + 1] + fixed[start + 3]
                if fraction < 1:
                    self.assertGreater(peak_calls, fixed_peak_calls)
                else:
                    self.assertEqual(peak_calls, fixed_peak_calls)

    def test_cache_query_has_only_valid_returns_available_one_minute_after_dispatch(self):
        at = pd.Timestamp("2026-11-29T10:00:00Z")
        rows = []
        for slot, (lag, reject) in enumerate([(61, False), (0, True), (60, False)]):
            req = at + pd.Timedelta(minutes=30 * slot)
            rows.append(dict(snapshot_id=str(slot), corridor_id="c", leg_id="l", req_ts=req,
                             avail_ts=req + pd.Timedelta(seconds=lag), detour_flag=reject,
                             duration_sec=100, delay_ratio=1, tier=0))
        config = {"corridors": [{"corridor_id": "c", "legs": [
            {"leg_id": "l", "edge_ids": [1], "expected_distance_m": 100}]}]}
        seen = []
        def observe(policy, budget, sid, query_at, cache):
            seen.append([obs["snapshot_id"] for obs in cache.values()])
            self.assertTrue(all(obs["avail_ts"] <= query_at for obs in cache.values()))
        result, _ = replay_corridor_policies(config, pd.DataFrame(rows), [], {"estimator": None, "features": []},
            at, budget_fractions=(1.,), policies=("optimized_fixed",), cache_observer=observe)
        self.assertEqual(seen, [[], ["0"], ["2"]])
        self.assertEqual(result[0]["actual_api_calls"], 3)

    def test_historical_policy_uses_only_available_training_history(self):
        records = []
        for day in (23, 24):
            for cid in ("stable", "volatile"):
                at = pd.Timestamp(f"2026-11-{day}T08:10:00+02:00")
                for index, minute in enumerate((0, 30, 60)):
                    when = at + pd.Timedelta(minutes=minute)
                    duration = 180 if cid == "volatile" and index == 1 else 100
                    records.append({
                        "corridor_id": cid, "leg_id": cid, "req_ts": when, "avail_ts": when,
                        "detour_flag": False, "local_date": when.date(), "duration_sec": duration,
                        "delay_ratio": duration / 100, "tier": int(duration > 100),
                    })
        cutoff = pd.Timestamp("2026-11-25T00:00:00+02:00")
        weights, diagnostics = fit_historical_change_weights(pd.DataFrame(records), cutoff)
        self.assertGreater(weights[("volatile", 2)], 1)
        self.assertLess(weights[("stable", 2)], 1)
        self.assertEqual(diagnostics["training_pairs"], 8)

        last = records[-1]
        extra = [
            {**last, "req_ts": last["req_ts"] + pd.Timedelta(minutes=30),
             "avail_ts": cutoff + pd.Timedelta(minutes=5), "duration_sec": 500},
            {**last, "req_ts": cutoff, "avail_ts": cutoff, "local_date": cutoff.date()},
        ]
        self.assertEqual(fit_historical_change_weights(pd.DataFrame(records + extra), cutoff),
                         (weights, diagnostics))

        decision = cutoff + pd.Timedelta(hours=9)
        test_rows = [{**rec, "req_ts": decision, "avail_ts": decision, "local_date": decision.date(),
                      "snapshot_id": "test"} for rec in (records[0], records[3])]
        config = {"corridors": [
            {"corridor_id": rec["corridor_id"], "legs": [
                {"leg_id": rec["leg_id"], "edge_ids": [i], "expected_distance_m": length}
            ]}
            for i, (rec, length) in enumerate(zip(test_rows, (100, 90)))
        ]}
        rows, _ = replay_corridor_policies(
            config, pd.DataFrame(test_rows), [], {"estimator": None, "features": []},
            decision, budget_fractions=(0.5,), random_seeds=(42,),
            historical_change_weights=weights,
        )
        by_policy = {r["policy"]: r for r in rows}
        oldest, historical = by_policy["optimized_oldest_first"], by_policy["historical_change"]
        self.assertEqual(oldest["actual_api_calls"], historical["actual_api_calls"])
        # Oldest-first measures the longer stable leg; the weighted policy selects the volatile one.
        self.assertAlmostEqual(oldest["time_weighted_unknown_rate"], 90 / 190, places=4)
        self.assertAlmostEqual(historical["time_weighted_unknown_rate"], 100 / 190, places=4)

    def test_lowest_tested_budget_requires_both_quality_limits_and_known_eta(self):
        def row(policy, calls, outdated, mae):
            return {
                "policy": policy, "actual_api_calls": calls, "time_weighted_outdated_rate": outdated,
                "eta_mae_sec": mae, "budget_fraction": calls / 100,
            }

        costs = _budgets_meeting_limits([
            row("fixed", 40, 0.25, 30),
            row("fixed", 10, 0.05, None),
            row("fixed", 20, 0.40, 8),
            row("history", 20, 0.10, 65),
            row("history", 30, 0.15, 30),
            row("history", 60, 0.10, 20),
            row("ml", 40, 0.20, 35),
            row("hindsight_oracle", 5, 0.01, 2),
        ], max_outdated_rate=0.2, max_eta_mae_sec=35)
        self.assertIsNone(costs["lowest_tested_by_policy"]["fixed"])
        self.assertEqual(costs["lowest_tested_by_policy"]["history"]["actual_api_calls"], 30)
        self.assertEqual(costs["lowest_tested_by_policy"]["hindsight_oracle"]["actual_api_calls"], 5)
        self.assertEqual(costs["lowest_tested_overall"]["policy"], "history")

    def test_hybrid_hysteresis_and_leakage_free_baseline(self):
        # Tiny jitter crossing 1.20 boundary (1.19 -> 1.21) must NOT trigger refresh_needed
        self.assertEqual(is_material_change(100.0, 1.19, 0, 102.0, 1.21, 1), 0)
        # Clear numerical shift (>=20% and >=15s) or large tier jump DOES trigger
        self.assertEqual(is_material_change(100.0, 1.10, 0, 125.0, 1.38, 1), 1)
        # Short street under 15s absolute shift is suppressed even at 25% relative change
        self.assertEqual(is_material_change(20.0, 1.00, 0, 25.0, 1.25, 1), 0)

        with tempfile.TemporaryDirectory() as tmp:
            data_dir = Path(tmp) / "data"
            _make_synthetic_corridor_csvs(data_dir, self.config, days=4, seed=7)
            _, obs_df, weather_df = load_corridor_dataset(DEFAULT_CORRIDORS_PATH, data_dir=data_dir)

            # Corrupt test-period duration dramatically: training baseline MUST stay completely invariant
            train_before = pd.Timestamp("2026-11-18T00:00:00+02:00").tz_convert("UTC")
            df_clean, base_clean = apply_training_free_flow_baseline(obs_df, train_before)
            obs_mutated = obs_df.copy()
            obs_mutated.loc[obs_mutated["req_ts"] >= train_before, "duration_sec"] = 5.0
            _, base_mutated = apply_training_free_flow_baseline(obs_mutated, train_before)
            self.assertEqual(base_clean, base_mutated)

            # Detour row injected in synthetic generator must be excluded from supervised targets
            w_recs = build_weather_lookup(weather_df)
            ex_df, prep = build_supervised_examples(df_clean, w_recs)
            self.assertGreaterEqual(prep["excluded_detour_rows"], 1)
            self.assertFalse(ex_df.empty)

            # Future weather cannot leak into earlier decision timestamps
            first_ts = obs_df["req_ts"].min() - pd.Timedelta(minutes=1)
            ctx = causal_weather_at(w_recs, first_ts)
            self.assertEqual(ctx["weather_missing"], 1.0)

    def test_day4_study_pipeline_corridor_budget_and_ml_beats_random(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            data_dir = tmp_path / "data"
            out_dir = tmp_path / "study"
            _make_synthetic_corridor_csvs(data_dir, self.config, days=4, seed=11, non_uniform=True)

            report = run_corridor_study(
                config_path=DEFAULT_CORRIDORS_PATH,
                data_dir=data_dir,
                output_dir=out_dir,
                min_train_days=2,
                min_val_days=1,
                min_train_targets=100,
                min_val_targets=30,
                budget_fractions=(0.15, 0.35, 1.00),
                compute_learning_curve=True,
                plot=True,
                max_outdated_rate=1.0,
                max_eta_mae_sec=1000.0,
            )

            self.assertTrue(report["training"]["data_sufficient_for_ml"])
            self.assertGreaterEqual(len(report["models"]), 10)
            self.assertEqual(len(report["learning_curve"]), 2)
            self.assertGreater(report["historical_change_policy"]["supported_corridor_bands"], 0)
            self.assertIsNotNone(report["quality_limits"]["lowest_tested_by_policy"]["historical_change"])

            # Verify outputs written
            for fname in (
                "report.json",
                "model_comparison.csv",
                "policy_comparison.csv",
                "calibration_bins.csv",
                "learning_curve.csv",
                "budget_tradeoff.png",
                "model_calibration.png",
                "learning_curve.png",
                "selected_model.joblib",
                "STUDY_SUMMARY.md",
            ):
                self.assertTrue((out_dir / fname).exists(), f"Missing output {fname}")

            # Verify exact budget compliance & ML advantage over random_fixed at 35% budget
            pol_rows = report["policies"]
            for row in pol_rows:
                self.assertLessEqual(row["actual_api_calls"], row["allowed_calls"])
            ml_35 = next(r for r in pol_rows if r["budget_fraction"] == 0.35 and r["policy"] == "optimized_ml")
            peak_35 = next(r for r in pol_rows if r["budget_fraction"] == 0.35 and r["policy"] == "peak_hour")
            rand_35 = next(r for r in pol_rows if r["budget_fraction"] == 0.35 and r["policy"] == "random_fixed")
            oracle_35 = next(r for r in pol_rows if r["budget_fraction"] == 0.35 and r["policy"] == "hindsight_oracle")
            self.assertEqual(ml_35["actual_api_calls"], peak_35["actual_api_calls"])
            self.assertLess(ml_35["time_weighted_outdated_rate"], rand_35["time_weighted_outdated_rate"])
            self.assertLessEqual(oracle_35["time_weighted_outdated_rate"], rand_35["time_weighted_outdated_rate"])
            self.assertLessEqual(oracle_35["time_weighted_outdated_rate"], ml_35["time_weighted_outdated_rate"])

            # Verify map export works on the dataset
            map_dir = tmp_path / "map"
            map_res = export_corridor_map(
                config_path=DEFAULT_CORRIDORS_PATH,
                data_dir=data_dir,
                output_dir=map_dir,
            )
            self.assertEqual(map_res["features"], int(self.config["total_legs"]))
            self.assertGreater(map_res["unmonitored_features"], 1000)
            self.assertEqual(map_res["baseline_mode"], "overnight_03am")
            self.assertTrue((map_dir / "index.html").exists())
            self.assertTrue((map_dir / "snapshots.json").exists())
            self.assertTrue((map_dir / "latest_corridors.geojson").exists())
            self.assertTrue((map_dir / "unmonitored_roads.geojson").exists())

            snaps_payload = json.loads((map_dir / "snapshots.json").read_text(encoding="utf-8"))
            self.assertEqual(snaps_payload["baseline_summary"]["mode"], "overnight_03am")
            self.assertEqual(snaps_payload["snapshots"][0]["weather"]["weather_missing"], 0)
            self.assertIsNotNone(snaps_payload["snapshots"][0]["weather"]["temperature_c"])
            html_text = (map_dir / "index.html").read_text(encoding="utf-8")
            self.assertIn("tile.openstreetmap.org", html_text)
            self.assertNotIn("cartocdn.com", html_text)


if __name__ == "__main__":
    unittest.main()
