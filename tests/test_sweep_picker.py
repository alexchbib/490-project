"""Held-out sweep picker: export checks, agreement with an independent replay, the shipped file, refusals."""

import csv
import json
import os
from pathlib import Path
import random
import re
import shutil
import subprocess
import sys
import tempfile
import time
import unittest
from urllib.error import HTTPError
import urllib.parse

from fastapi import HTTPException
import pandas as pd

from test_api_server import _free_port, _http_json
from test_corridor_study import _make_synthetic_corridor_csvs
from traffic_sensing.api import SweepPicker, TrafficInferenceService
from traffic_sensing.beirut_corridors import DEFAULT_CORRIDORS_PATH
from traffic_sensing.corridor_study import (
    apply_training_free_flow_baseline, build_weather_lookup, fit_historical_change_weights, load_corridor_dataset,
    replay_corridor_policies, resolve_chronological_splits, run_corridor_study,
)
from traffic_sensing.scheduling_decision import _published_rows, aggregate_mismatches
from traffic_sensing.sweep_picker import SWEEP_COLUMNS, SWEEP_POLICIES, aggregate_from_sweeps, export_sweep_picker

ROOT = Path(__file__).resolve().parent.parent
SHIPPED = ROOT / "serving" / "sweep_picker.json"
BUDGETS = (0.35, 1.0)


def _service(model_path: Path, root: Path) -> TrafficInferenceService:
    unused = root / "__unused__"
    return TrafficInferenceService(model_path=model_path, config_path=DEFAULT_CORRIDORS_PATH,
                                   spatial_report_path=unused / "r.json", external_val_path=unused / "v.json",
                                   map_dir=unused)


def _status(callable_, *args) -> tuple[int, dict]:
    try:
        callable_(*args)
    except HTTPException as error:
        return error.status_code, error.detail
    raise AssertionError("expected a refusal")


class SyntheticPickerTests(unittest.TestCase):
    """Synthetic archive: the export's own checks, and agreement with an independent replay."""

    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.TemporaryDirectory()
        cls.root = Path(cls._tmp.name)
        cls.data_dir = cls.root / "data"
        config = json.loads(DEFAULT_CORRIDORS_PATH.read_text(encoding="utf-8"))
        _make_synthetic_corridor_csvs(cls.data_dir, config, days=4, seed=11, non_uniform=True)
        cls.study = cls.root / "study"
        run_corridor_study(config_path=DEFAULT_CORRIDORS_PATH, data_dir=cls.data_dir, output_dir=cls.study,
                           budget_fractions=BUDGETS, plot=False)
        cls.model = cls.study / "selected_model.joblib"
        cls.published = cls.study / "policy_comparison.csv"
        cls.path = cls.root / "sweep_picker.json"
        cls.payload = export_sweep_picker(config_path=DEFAULT_CORRIDORS_PATH, data_dir=cls.data_dir,
                                          model_path=cls.model, published_policy_comparison=cls.published,
                                          budget_fractions=BUDGETS, output_path=cls.path, resamples=200)
        cls.picker = SweepPicker(cls.path, _service(cls.model, cls.root))

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()

    def test_export_reproduced_published_rows_and_api_selection(self):
        for budget in ("0.35", "1.0"):
            self.assertEqual(set(self.payload["aggregate_check"][budget]), set(SWEEP_POLICIES))
        parity = self.payload["api_parity"]
        self.assertGreater(parity["checked"], 0)
        self.assertEqual(parity["matches"] + parity["not_applicable"], parity["checked"])
        self.assertGreater(parity["matches"], 0)

    def test_random_sweeps_match_an_independent_replay(self):
        config, obs_df, weather_df = load_corridor_dataset(DEFAULT_CORRIDORS_PATH, self.data_dir, None)
        train_before, test_from, _ = resolve_chronological_splits(obs_df.loc[~obs_df["detour_flag"]])
        obs_df, _ = apply_training_free_flow_baseline(obs_df, train_before)
        weights, _ = fit_historical_change_weights(obs_df, train_before)
        import joblib
        seen = {}
        replay_corridor_policies(
            config, obs_df, build_weather_lookup(weather_df), joblib.load(self.model), test_from,
            budget_fractions=BUDGETS, historical_change_weights=weights, policies=SWEEP_POLICIES,
            decision_observer=lambda r: seen.__setitem__(
                (str(float(r["budget_fraction"])), r["policy"], str(r["snapshot_id"])), (r["selected"], r["sentinel"])),
        )
        rng = random.Random(490)
        sweeps = self.payload["sweeps"]
        for _ in range(10):
            index, budget = rng.randrange(len(sweeps)), rng.choice(("0.35", "1.0"))
            at = pd.Timestamp(sweeps[index]["decision_at"]) + pd.Timedelta(minutes=rng.uniform(-14, 14))
            response = self.picker.decision(at, float(budget))
            got = response["sweep"]["snapshot_id"]
            for policy in SWEEP_POLICIES:
                view = response["policies"][policy]
                selected, sentinel = seen[(budget, policy, got)]
                self.assertEqual([c["corridor_id"] for c in view["selected_to_poll"]], selected)
                self.assertEqual(view["sentinel"], sentinel)
                self.assertEqual(len(view["selected_to_poll"]) + len(view["deferred_to_cache"]), 61)

    def test_refuses_times_outside_the_held_out_sweeps_and_unknown_budgets(self):
        first = pd.Timestamp(self.payload["sweeps"][0]["decision_at"])
        last = pd.Timestamp(self.payload["sweeps"][-1]["decision_at"])
        test_from = pd.Timestamp(self.payload["split"]["test_from"])
        code, detail = _status(self.picker.decision, test_from - pd.Timedelta(hours=1), 0.35)
        self.assertEqual((code, detail["status"]), (422, "TRAINING_PERIOD"))
        code, detail = _status(self.picker.decision, last + pd.Timedelta(minutes=16), 0.35)
        self.assertEqual((code, detail["status"]), (422, "OUTSIDE_HELD_OUT_PERIOD"))
        code, detail = _status(self.picker.decision, first, 0.42)
        self.assertEqual((code, detail["status"]), (422, "UNSUPPORTED_BUDGET"))
        self.assertEqual(self.picker.decision(last + pd.Timedelta(minutes=15), 1.0)["sweep"]["index"],
                         len(self.payload["sweeps"]) - 1)

    def test_refuses_a_file_built_for_another_model_or_missing(self):
        shipped_model = ROOT / "models" / "selected_model.joblib"
        other = SweepPicker(self.path, _service(shipped_model, self.root))
        code, detail = _status(other.decision, pd.Timestamp(self.payload["sweeps"][0]["decision_at"]), 0.35)
        self.assertEqual((code, detail["status"]), (503, "SWEEP_PICKER_UNAVAILABLE"))
        self.assertIn("stage_b_model.sha256", detail["message"])
        self.assertFalse(other.summary()["available"])
        missing = SweepPicker(self.root / "absent.json", self.picker_service())
        self.assertEqual(_status(missing.decision, pd.Timestamp.now(tz="UTC"), 0.35)[0], 503)

    def picker_service(self):
        return _service(self.model, self.root)

    def test_export_refuses_when_the_published_reference_differs(self):
        tampered = self.root / "tampered.csv"
        with self.published.open(newline="", encoding="utf-8") as stream:
            rows = list(csv.DictReader(stream))
        for row in rows:
            if row["policy"] == "optimized_ml" and row["budget_fraction"].startswith("0.35"):
                row["time_weighted_outdated_rate"] = str(float(row["time_weighted_outdated_rate"]) + 0.01)
        with tampered.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        target = self.root / "refused.json"
        with self.assertRaises(ValueError):
            export_sweep_picker(config_path=DEFAULT_CORRIDORS_PATH, data_dir=self.data_dir, model_path=self.model,
                                published_policy_comparison=tampered, budget_fractions=BUDGETS,
                                output_path=target, resamples=50)
        self.assertFalse(target.exists())


@unittest.skipUnless(SHIPPED.is_file(), "serving/sweep_picker.json not built")
class ShippedPickerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = json.loads(SHIPPED.read_text(encoding="utf-8"))
        cls.manifest = json.loads((ROOT / "models" / "selected_model.json").read_text(encoding="utf-8"))

    def test_covers_the_52_held_out_sweeps_of_1_and_2_december(self):
        sweeps = self.data["sweeps"]
        self.assertEqual(len(sweeps), 52)
        test_from = pd.Timestamp(self.data["split"]["test_from"])
        self.assertEqual(test_from, pd.Timestamp(self.manifest["test_from"]))
        self.assertTrue(all(pd.Timestamp(s["decision_at"]) >= test_from for s in sweeps))
        self.assertEqual({s["decision_at_beirut"][:10] for s in sweeps}, {"2026-12-01", "2026-12-02"})
        self.assertEqual(self.data["stage_b_model"]["sha256"], self.manifest["sha256"])

    def test_per_sweep_sums_reproduce_the_published_stage_b_aggregates(self):
        published = _published_rows(ROOT / "results" / "stage_b" / "policy_comparison.csv")
        for budget in self.data["budgets"]:
            for policy in SWEEP_POLICIES:
                rebuilt = aggregate_from_sweeps([
                    {**entry, "peak_hour": sweep["peak_hour"]}
                    for entry, sweep in zip(self.data["entries"][budget][policy], self.data["sweeps"])
                ])
                reference = {column: published[(budget, policy)][column] for column in SWEEP_COLUMNS}
                self.assertEqual(aggregate_mismatches(rebuilt, reference), [], (budget, policy))

    def test_every_ml_decision_matched_the_api_when_built(self):
        statuses = {e.get("api_parity") for b in self.data["entries"].values() for e in b["optimized_ml"]}
        self.assertLessEqual(statuses, {"api_selection_matches_replay", "not_applicable"})
        self.assertIn("api_selection_matches_replay", statuses)
        self.assertEqual(self.data["api_parity"]["matches"] + self.data["api_parity"]["not_applicable"],
                         self.data["api_parity"]["checked"])

    def test_agrees_with_the_archived_map_decision(self):
        archived = json.loads((ROOT / "serving" / "beirut_corridor_map" / "scheduling_decision.json")
                              .read_text(encoding="utf-8"))
        index = [s["snapshot_id"] for s in self.data["sweeps"]].index(archived["decision_snapshot_id"])
        for budget, by_policy in archived["decisions"].items():
            for policy in SWEEP_POLICIES:
                entry = self.data["entries"][budget][policy][index]
                self.assertEqual(entry["selected"], by_policy[policy]["selected_to_poll"], (budget, policy))
                self.assertEqual(entry["sentinel"], by_policy[policy]["sentinel"], (budget, policy))

    def test_docs_table_is_generated_from_the_shipped_file(self):
        from traffic_sensing.sweep_picker import markdown_summary
        doc = (ROOT / "docs" / "SWEEP_PICKER.md").read_text(encoding="utf-8").replace("\r\n", "\n")
        self.assertEqual(doc.rstrip("\n"), markdown_summary(self.data).rstrip("\n"))

    def test_bootstrap_point_estimates_match_the_published_difference(self):
        published = _published_rows(ROOT / "results" / "stage_b" / "policy_comparison.csv")
        for budget, result in self.data["bootstrap"]["by_budget"].items():
            ml, fixed = published[(budget, "optimized_ml")], published[(budget, "optimized_fixed")]
            outdated = result["metrics"]["time_weighted_outdated_rate_pct"]
            self.assertAlmostEqual(outdated["optimized_ml"] / 100, float(ml["time_weighted_outdated_rate"]), delta=5e-5)
            self.assertAlmostEqual(outdated["optimized_fixed"] / 100, float(fixed["time_weighted_outdated_rate"]),
                                   delta=5e-5)
            eta = result["metrics"]["eta_mae_sec"]
            self.assertAlmostEqual(eta["optimized_ml"], float(ml["eta_mae_sec"]), delta=5e-3)
            self.assertLessEqual(outdated["ci95"][0], outdated["difference_ml_minus_fixed"])
            self.assertGreaterEqual(outdated["ci95"][1], outdated["difference_ml_minus_fixed"])
            self.assertEqual(result["n_sweeps"], 52)


@unittest.skipUnless(SHIPPED.is_file(), "serving/sweep_picker.json not built")
class PickerHttpTests(unittest.TestCase):
    """The real API process with the shipped model and file: answers, and refusals as HTTP errors."""

    @classmethod
    def setUpClass(cls):
        cls.port = _free_port()
        cls.base = f"http://127.0.0.1:{cls.port}"
        env = {k: v for k, v in os.environ.items()
               if k not in ("MODEL_PATH", "MAP_DIR", "SPATIAL_REPORT_PATH", "SWEEP_PICKER_PATH")}
        cls.server = subprocess.Popen(
            [sys.executable, "-m", "uvicorn", "traffic_sensing.api:app", "--host", "127.0.0.1",
             "--port", str(cls.port), "--log-level", "warning"], env=env, cwd=ROOT)
        cls.addClassCleanup(cls.stop)
        deadline = time.time() + 60.0
        while time.time() < deadline:
            try:
                if _http_json(f"{cls.base}/health")[0] == 200:
                    return
            except Exception:
                time.sleep(0.2)
        raise RuntimeError("API did not start within 60s")

    @classmethod
    def stop(cls):
        cls.server.terminate()
        cls.server.wait(timeout=10)

    def get(self, at: str, budget: float = 0.35) -> tuple[int, dict]:
        query = urllib.parse.urlencode({"at": at, "budget": budget})
        try:
            return _http_json(f"{self.base}/sweeps/decision?{query}")
        except HTTPError as error:
            return error.code, json.loads(error.read().decode("utf-8"))

    def test_summary_lists_the_held_out_sweeps(self):
        status, body = _http_json(f"{self.base}/sweeps")
        self.assertEqual(status, 200)
        self.assertTrue(body["available"])
        self.assertEqual(body["held_out_period"]["sweep_count"], 52)

    def test_snaps_to_the_archived_decision_sweep(self):
        status, body = self.get("2026-12-02T08:10:00+02:00")
        self.assertEqual(status, 200)
        self.assertEqual(body["sweep"]["decision_at_beirut"], "2026-12-02 08:07")
        self.assertEqual(set(body["policies"]), set(SWEEP_POLICIES))
        for view in body["policies"].values():
            self.assertIsNotNone(view["ground_truth"]["outdated_rate_pct"])

    @unittest.skipUnless(shutil.which("node"), "node is not installed")
    def test_map_panel_renders_answers_refusals_and_failures(self):
        from traffic_sensing.corridor_map_export import _build_html_page
        html = _build_html_page(True)
        logic = re.search(r'<script id="sweep-picker-logic">([\s\S]*?)</script>', html).group(1)
        _, answer = self.get("2026-12-01T17:30:00+02:00")
        _, refusal = self.get("2026-11-29T12:00:00+02:00")
        harness = logic + """
const fs = require("fs");
const [answer, refusal] = JSON.parse(fs.readFileSync(process.argv[2], "utf8"));
process.stdout.write(JSON.stringify({
  time: sweepQueryTime("2026-12-01T17:30"), bad: sweepQueryTime(""),
  ok: sweepResultHtml(true, 200, answer), refused: sweepResultHtml(false, 422, refusal),
  failed: sweepResultHtml(false, 500, null),
}));
"""
        with tempfile.TemporaryDirectory() as tmp:
            script, data = Path(tmp) / "h.js", Path(tmp) / "d.json"
            script.write_text(harness, encoding="utf-8")
            data.write_text(json.dumps([answer, refusal]), encoding="utf-8")
            out = json.loads(subprocess.run(["node", str(script), str(data)], capture_output=True, text=True,
                                            check=True).stdout)
        self.assertEqual(out["time"], "2026-12-01T17:30:00+02:00")
        self.assertIsNone(out["bad"])
        self.assertEqual(out["ok"]["kind"], "ok")
        self.assertEqual(out["ok"]["snapshotId"], answer["sweep"]["snapshot_id"])
        self.assertIn(answer["sweep"]["decision_at_beirut"], out["ok"]["html"])
        ml = answer["policies"]["optimized_ml"]["ground_truth"]["outdated_rate_pct"]
        self.assertIn(f"{ml:.1f}%", out["ok"]["html"])
        self.assertEqual(out["refused"]["kind"], "refusal")
        self.assertIn("TRAINING_PERIOD", out["refused"]["html"])
        self.assertEqual(out["failed"]["kind"], "failure")

    def test_refusals(self):
        cases = {
            "2026-11-29T12:00:00+02:00": "TRAINING_PERIOD",
            "2026-12-03T12:00:00+02:00": "OUTSIDE_HELD_OUT_PERIOD",
            "2026-12-02T01:30:00+02:00": "NO_SWEEP_NEARBY",  # night sweeps at 00:07 and 03:07 only
        }
        for at, expected in cases.items():
            status, body = self.get(at)
            self.assertEqual((status, body["detail"]["status"]), (422, expected), at)
        status, body = self.get("2026-12-02T08:07:00+02:00", 0.42)
        self.assertEqual((status, body["detail"]["status"]), (422, "UNSUPPORTED_BUDGET"))
        status, _ = self.get("2026-12-02T08:07:00")  # no UTC offset
        self.assertEqual(status, 422)
        status, _ = self.get("not-a-time")
        self.assertEqual(status, 422)


if __name__ == "__main__":
    unittest.main()
