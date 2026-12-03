import json
import math
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

import joblib
import pandas as pd
from sklearn.dummy import DummyClassifier

from test_corridor_study import _make_synthetic_corridor_csvs
from traffic_sensing.beirut_corridors import DEFAULT_CORRIDORS_PATH
from traffic_sensing.corridor_map_export import export_corridor_map
from traffic_sensing.corridor_study import replay_corridor_policies, run_corridor_study
from traffic_sensing.scheduling_decision import DECISION_POLICIES, export_scheduling_decision

BUDGETS = (0.35, 1.0)
DECISION_AT = "2026-11-19T17:00:00+02:00"
NODE_HARNESS = r"""
const fs = require("fs");
const [htmlPath, decisionPath, snapsPath, geoPath, budget] = process.argv.slice(2);
const html = fs.readFileSync(htmlPath, "utf8");
const logic = html.match(/<script id="decision-logic">([\s\S]*?)<\/script>/)[1];
const decisionLegStates = new Function(logic + "; return decisionLegStates;")();
const decisionFile = JSON.parse(fs.readFileSync(decisionPath, "utf8"));
const snaps = JSON.parse(fs.readFileSync(snapsPath, "utf8"));
const geo = JSON.parse(fs.readFileSync(geoPath, "utf8"));
const sidIndex = {};
snaps.snapshots.forEach((s, i) => { sidIndex[s.snapshot_id] = i; });
const legCorridor = {};
geo.features.forEach(f => { legCorridor[f.properties.leg_id] = f.properties.corridor_id; });
const lookup = (sid, lid) => sidIndex[sid] == null ? null : (snaps.snapshots[sidIndex[sid]].legs[lid] || null);
const out = {};
for (const [policy, decision] of Object.entries(decisionFile.decisions[budget])) {
  out[policy] = decisionLegStates(decision, legCorridor, lookup, Date.parse(decisionFile.decision_at));
}
process.stdout.write(JSON.stringify(out));
"""


def _two_corridor_replay(observer=None):
    start = pd.Timestamp("2026-11-25T08:00:00+02:00").tz_convert("UTC")
    records = []
    for slot in range(6):
        at = start + pd.Timedelta(minutes=30 * slot)
        for cid, base in (("a", 100.0), ("b", 200.0)):
            duration = base * (1.0 + 0.3 * (slot % 3))
            records.append({
                "snapshot_id": f"s{slot}", "corridor_id": cid, "leg_id": f"{cid}1", "req_ts": at,
                "avail_ts": at + pd.Timedelta(seconds=20), "detour_flag": False, "duration_sec": duration,
                "delay_ratio": duration / base, "tier": 0 if slot % 3 == 0 else 2, "live_speed_kph": 30.0,
                "local_date": at.tz_convert("Asia/Beirut").date(),
            })
    config = {"corridors": [
        {"corridor_id": cid, "legs": [{"leg_id": f"{cid}1", "edge_ids": [i], "expected_distance_m": 100.0}]}
        for i, cid in enumerate(("a", "b"))
    ]}
    est = DummyClassifier(strategy="prior").fit(pd.DataFrame({"age_minutes": [0.0, 1.0]}), [0, 1])
    return replay_corridor_policies(
        config, pd.DataFrame(records), [], {"estimator": est, "features": ["age_minutes"]}, start,
        budget_fractions=(0.5,), policies=("optimized_fixed", "optimized_oldest_first", "optimized_ml"),
        decision_observer=observer,
    )


class DecisionObserverTests(unittest.TestCase):
    def test_observer_reports_real_choices_without_changing_replay_results(self):
        seen = []
        rows_observed, _ = _two_corridor_replay(seen.append)
        rows_plain, _ = _two_corridor_replay()
        self.assertEqual(rows_observed, rows_plain)

        for record in seen:
            self.assertLessEqual(len(record["selected"]), record["quota"])
            self.assertEqual(len(set(record["selected"])), len(record["selected"]))
            self.assertTrue(set(record["selected"]) <= {"a", "b"})
            self.assertTrue(all(obs["avail_ts"] <= record["decision_at"] for obs in record["cache"].values()))
        ml = [r for r in seen if r["policy"] == "optimized_ml" and r["quota"] > 0]
        self.assertTrue(ml)
        for record in ml:
            self.assertEqual(set(record["corridor_scores"]), {"a", "b"})
            self.assertEqual(set(record["leg_probabilities"]), set(record["cache"]))

    def test_deferred_corridors_keep_their_cached_reading_and_age(self):
        seen = []
        _two_corridor_replay(seen.append)
        for policy in ("optimized_fixed", "optimized_oldest_first", "optimized_ml"):
            records = [r for r in seen if r["policy"] == policy]
            for now, after in zip(records, records[1:]):
                for cid in {"a", "b"} - set(now["selected"]):
                    lid = f"{cid}1"
                    if lid in now["cache"]:
                        self.assertIs(after["cache"][lid], now["cache"][lid])
                        self.assertGreater(after["decision_at"], now["decision_at"])


class ArchivedDecisionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.TemporaryDirectory()
        cls.root = Path(cls._tmp.name)
        cls.config = json.loads(DEFAULT_CORRIDORS_PATH.read_text(encoding="utf-8"))
        cls.corridor_ids = [c["corridor_id"] for c in cls.config["corridors"]]
        cls.data_dir = cls.root / "data"
        _make_synthetic_corridor_csvs(cls.data_dir, cls.config, days=4, seed=11, non_uniform=True)
        cls.study_dir = cls.root / "study"
        run_corridor_study(config_path=DEFAULT_CORRIDORS_PATH, data_dir=cls.data_dir, output_dir=cls.study_dir,
                           budget_fractions=BUDGETS, plot=False)
        cls.kwargs = dict(
            config_path=DEFAULT_CORRIDORS_PATH, data_dir=cls.data_dir,
            model_path=cls.study_dir / "selected_model.joblib",
            published_policy_comparison=cls.study_dir / "policy_comparison.csv",
            decision_at=DECISION_AT, budget_fractions=BUDGETS,
        )
        cls.decision_path = cls.root / "decision.json"
        cls.decision = export_scheduling_decision(**cls.kwargs, output_path=cls.decision_path)
        cls.decision_at = pd.Timestamp(cls.decision["decision_at"])

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()

    def test_every_operating_policy_reproduces_its_published_aggregate(self):
        found = self.decision["decisions"]["0.35"]
        self.assertEqual(set(found), set(DECISION_POLICIES))
        self.assertTrue(all(d["aggregate_check"]["status"] == "matches_published" for d in found.values()))
        self.assertEqual(set(self.decision["unavailable"]["0.35"]), {"random_fixed"})
        self.assertEqual(self.decision["decision_at_beirut"], "2026-11-19 17:00")
        self.assertEqual((self.decision["default_budget"], self.decision["default_policy"]), ("0.35", "optimized_ml"))

    def test_decision_partitions_corridors_within_the_slot_quota(self):
        for key, by_policy in self.decision["decisions"].items():
            for decision in by_policy.values():
                selected, deferred = decision["selected_to_poll"], decision["deferred_to_cache"]
                self.assertLessEqual(len(selected), decision["quota"])
                self.assertEqual(len(set(selected)), len(selected))
                self.assertFalse(set(selected) & set(deferred))
                self.assertEqual(sorted(selected + deferred), sorted(self.corridor_ids))
                if key == "1.0":
                    self.assertEqual(deferred, [])
        self.assertLess(len(self.decision["decisions"]["0.35"]["optimized_ml"]["selected_to_poll"]),
                        len(self.corridor_ids))

    def test_cache_precedes_decision_and_fresh_readings_belong_to_polled_corridors(self):
        legs_of = {c["corridor_id"]: {leg["leg_id"] for leg in c["legs"]} for c in self.config["corridors"]}
        for by_policy in self.decision["decisions"].values():
            for decision in by_policy.values():
                for reading in decision["pre_decision_cache"].values():
                    self.assertLess(pd.Timestamp(reading["observed_at"]), self.decision_at)
                    self.assertLessEqual(pd.Timestamp(reading["available_at"]), self.decision_at)
                polled_legs = set().union(*(legs_of[c] for c in decision["selected_to_poll"]))
                self.assertTrue(set(decision["returned_readings"]) <= polled_legs)
                self.assertEqual(set(decision["returned_readings"]) | set(decision["rejected_returns"]), polled_legs)
                for reading in decision["returned_readings"].values():
                    self.assertEqual(reading["snapshot_id"], self.decision["decision_snapshot_id"])

    def test_api_reproduces_the_archived_ml_decision(self):
        from fastapi.testclient import TestClient
        from traffic_sensing import api
        from traffic_sensing.corridor_study import _predict_pos_prob

        service = api.TrafficInferenceService(
            model_path=self.study_dir / "selected_model.joblib", config_path=DEFAULT_CORRIDORS_PATH,
            spatial_report_path=self.root / "none.json", external_val_path=self.root / "none.json",
            map_dir=self.root / "no_map",
        )
        previous = api._service_holder["instance"]
        api._service_holder["instance"] = service
        self.addCleanup(api._service_holder.__setitem__, "instance", previous)
        client = TestClient(api.app)
        for key in (api_key for api_key in self.decision["decisions"]):
            decision = self.decision["decisions"][key]["optimized_ml"]
            self.assertEqual(decision["api_parity"]["status"], "api_selection_matches_replay")
            request = decision["api_request"]
            self.assertEqual(request["budget_calls"], decision["quota"])
            self.assertEqual(pd.Timestamp(request["decision_at"]), self.decision_at)
            if request["last_sentinel_at"] is not None:
                self.assertLess(pd.Timestamp(request["last_sentinel_at"]), self.decision_at)
            self.assertEqual({leg["leg_id"] for leg in request["legs"]}, set(decision["pre_decision_cache"]))

            response = client.post("/predict/schedule", json=request)  # over HTTP, through JSON
            self.assertEqual(response.status_code, 200, response.text)
            body = response.json()
            self.assertEqual([r["corridor_id"] for r in body["selected_to_poll"]], decision["selected_to_poll"])
            self.assertEqual(sorted(r["corridor_id"] for r in body["deferred_to_cache"]),
                             sorted(decision["deferred_to_cache"]))
            self.assertEqual(body["sentinel_selected"], decision["sentinel"])
            self.assertEqual(body["calendar_features"]["source"], "decision_at")

            # Per-leg probabilities from the API's own feature rows equal the replay's.
            calendar = api.beirut_calendar(pd.Timestamp(request["decision_at"]))
            items = [api.LegScheduleItem.model_validate(leg) for leg in request["legs"]]
            frame = pd.DataFrame([service._build_feature_row(item, calendar) for item in items],
                                 columns=service.model_features)
            probs = _predict_pos_prob(service.estimator, frame)
            for item, prob in zip(items, probs):
                self.assertEqual(round(float(prob), 4), decision["leg_change_probability"][item.leg_id])

    def test_repeated_export_gives_identical_decisions(self):
        self.assertEqual(export_scheduling_decision(**self.kwargs), self.decision)

    def test_stale_model_and_unreproduced_aggregate_are_not_shown(self):
        bundle = joblib.load(self.study_dir / "selected_model.joblib")
        bundle["test_from"] = "2000-01-01T00:00:00+00:00"
        stale_model = self.root / "stale.joblib"
        joblib.dump(bundle, stale_model)
        published = pd.read_csv(self.study_dir / "policy_comparison.csv")
        tampered = (published["policy"] == "optimized_fixed") & (published["budget_fraction"] == 0.35)
        published.loc[tampered, "eta_mae_sec"] += 1.0
        tampered_csv = self.root / "tampered.csv"
        published.to_csv(tampered_csv, index=False)

        result = export_scheduling_decision(**{
            **self.kwargs, "model_path": stale_model, "published_policy_comparison": tampered_csv,
            "budget_fractions": (0.35,), "policies": ("optimized_ml", "optimized_fixed", "peak_hour"),
        })
        self.assertEqual(set(result["decisions"]["0.35"]), {"peak_hour"})
        reasons = result["unavailable"]["0.35"]
        self.assertIn("different archive or split", reasons["optimized_ml"])
        self.assertIn("eta_mae_sec", reasons["optimized_fixed"])

    def test_decision_time_without_a_nearby_held_out_sweep_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "No held-out sweep"):
            export_scheduling_decision(**{**self.kwargs, "decision_at": "2026-11-19T05:00:00+02:00",
                                          "policies": ("optimized_fixed",)})

    @unittest.skipIf(shutil.which("node") is None, "Node.js is required to run the map's decision logic")
    def test_map_shows_exactly_the_scheduler_choice_and_never_fabricates_one(self):
        map_dir = self.root / "map"
        export_corridor_map(config_path=DEFAULT_CORRIDORS_PATH, data_dir=self.data_dir, output_dir=map_dir,
                            policy_comparison=self.study_dir / "policy_comparison.csv",
                            scheduling_decision=self.decision_path)
        html = (map_dir / "index.html").read_text(encoding="utf-8")
        self.assertNotIn("simulatedActiveCorridorSet", html)
        self.assertNotIn("Simulation: Deferred", html)
        self.assertIn("Per-corridor scheduling decision unavailable for this archived snapshot", html)
        self.assertEqual(json.loads((map_dir / "scheduling_decision.json").read_text(encoding="utf-8")),
                         self.decision)

        harness = self.root / "harness.js"
        harness.write_text(NODE_HARNESS, encoding="utf-8")
        shown = json.loads(subprocess.run(
            ["node", str(harness), str(map_dir / "index.html"), str(map_dir / "scheduling_decision.json"),
             str(map_dir / "snapshots.json"), str(map_dir / "latest_corridors.geojson"), "0.35"],
            capture_output=True, text=True, check=True,
        ).stdout)
        corridor_of = {leg["leg_id"]: c["corridor_id"] for c in self.config["corridors"] for leg in c["legs"]}
        for policy, decision in self.decision["decisions"]["0.35"].items():
            selected = set(decision["selected_to_poll"])
            for lid, view in shown[policy].items():
                polled = corridor_of[lid] in selected
                self.assertEqual(view["corridorSelected"], polled)
                fresh = decision["returned_readings"].get(lid) if polled else None
                cached = decision["pre_decision_cache"].get(lid)
                if fresh:
                    self.assertEqual(view["state"], "observed")
                    self.assertEqual(view["rec"]["duration_sec"], fresh["duration_sec"])
                elif cached:
                    self.assertEqual(view["state"], "cached")
                    self.assertEqual(view["reading"], cached)
                    self.assertEqual(view["rec"]["duration_sec"], cached["duration_sec"])
                    age = (self.decision_at - pd.Timestamp(cached["observed_at"])).total_seconds() / 60
                    self.assertEqual(view["ageMin"], math.floor(age + 0.5))
                else:
                    self.assertEqual(view["state"], "unknown")
                    self.assertIsNone(view["rec"])

        tampered = json.loads(json.dumps(self.decision))
        entry = tampered["decisions"]["0.35"]["optimized_fixed"]
        next(iter(entry["pre_decision_cache"].values()))["duration_sec"] += 7.0
        tampered_path = self.root / "tampered_decision.json"
        tampered_path.write_text(json.dumps(tampered), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "differs from this map's data"):
            export_corridor_map(config_path=DEFAULT_CORRIDORS_PATH, data_dir=self.data_dir, output_dir=map_dir,
                                scheduling_decision=tampered_path)
        export_corridor_map(config_path=DEFAULT_CORRIDORS_PATH, data_dir=self.data_dir, output_dir=map_dir)
        self.assertFalse((map_dir / "scheduling_decision.json").exists())


SPATIAL_HARNESS = r"""
const html = require("fs").readFileSync(process.argv[2], "utf8");
const logic = html.match(/<script id="decision-logic">([\s\S]*?)<\/script>/)[1];
const fns = new Function(logic + "; return { classifySpatialResponse, operatorSpatialInputs };")();
const at = Date.parse("2026-12-02T06:07:00.000Z");
const reading = (iso) => ({ observed_at: iso });
const legView = {
  fresh: { reading: reading("2026-12-02T06:07:30.000Z"), rec: { static_delay_ratio: 1.4, detour_flag: false } },
  cached: { reading: reading("2026-12-02T04:07:00.000Z"), rec: { static_delay_ratio: 2.0, detour_flag: false } },
  detour: { reading: reading("2026-12-02T06:00:00.000Z"), rec: { static_delay_ratio: 1.1, detour_flag: true } },
  unknown: { reading: null, rec: null },
};
process.stdout.write(JSON.stringify({
  ok_inferred: fns.classifySpatialResponse(true, 200, { status: "INFERRED" }),
  ok_refusals: ["UNSUPPORTED_LOCAL_STREET", "OUTSIDE_SEARCH_RADIUS", "NO_USABLE_PROBES"]
    .map(s => fns.classifySpatialResponse(true, 200, { status: s })),
  http_422: fns.classifySpatialResponse(false, 422, { detail: [{ msg: "bad lat" }] }),
  http_503: fns.classifySpatialResponse(false, 503, { detail: "No snapshot delay data loaded" }),
  http_500_unreadable: fns.classifySpatialResponse(false, 500, null),
  ok_unreadable: fns.classifySpatialResponse(true, 200, null),
  ok_unknown_status: fns.classifySpatialResponse(true, 200, { status: "SOMETHING_ELSE" }),
  inputs: fns.operatorSpatialInputs(legView, at),
}));
"""


class MapSpatialProvenanceTests(unittest.TestCase):
    @unittest.skipIf(shutil.which("node") is None, "Node.js is required to run the map's logic")
    def test_failures_are_not_reported_as_refusals_and_operator_inputs_carry_ages(self):
        from traffic_sensing.corridor_map_export import _build_html_page

        with tempfile.TemporaryDirectory() as tmp:
            page, harness = Path(tmp) / "index.html", Path(tmp) / "harness.js"
            page.write_text(_build_html_page(has_local_vendor=False), encoding="utf-8")
            harness.write_text(SPATIAL_HARNESS, encoding="utf-8")
            out = json.loads(subprocess.run(["node", str(harness), str(page)],
                                            capture_output=True, text=True, check=True).stdout)
        self.assertEqual(out["ok_inferred"]["kind"], "inferred")
        self.assertEqual([r["kind"] for r in out["ok_refusals"]], ["refusal"] * 3)
        for key in ("http_422", "http_503", "http_500_unreadable", "ok_unreadable", "ok_unknown_status"):
            self.assertEqual(out[key]["kind"], "failure", key)
        self.assertIn("HTTP 422", out["http_422"]["title"])
        self.assertIn("No snapshot delay data loaded", out["http_503"]["detail"])
        self.assertEqual(out["inputs"]["live_leg_delays"], {"fresh": 1.4, "cached": 2.0})
        self.assertEqual(out["inputs"]["leg_ages_minutes"], {"fresh": 0, "cached": 120})


if __name__ == "__main__":
    unittest.main()
