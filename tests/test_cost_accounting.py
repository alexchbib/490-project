from copy import deepcopy
import csv
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import test_graph_replay as fixtures
from traffic_sensing.cost_accounting import capture_manifest, expense_report, totals, validate_manifest
from traffic_sensing.graph_replay import replay
from traffic_sensing.course_study import choose_operating_point, phase_dataset
from traffic_sensing.reconcile_costs import reconcile


def expense(key="traffic-1", kind="traffic", purpose="operating", final="0.03", at="2026-11-09T09:00:00Z"):
    return {"expense_id": key, "provider": "apify", "run_id": key, "kind": kind, "purpose": purpose,
            "incurred_at": at, "status": "SUCCEEDED", "reserved_usd": "0.05", "reported_usd": "0.02",
            "final_usd": final, "final_evidence": "Synthetic invoice fixture" if final is not None else None,
            "includes_all_components": final is not None, "credits_usd": "0"}


def manifest(rows=None, complete=True):
    return {"schema_version": 1, "currency": "USD", "data_mode": "recorded_expenses",
            "coverage_complete": complete, "expenses": [expense()] if rows is None else rows}


class CostAccountingTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)

    def fixture(self):
        value = fixtures.GraphReplayTests()
        value.setUp()
        self.addCleanup(value.doCleanups)
        return value

    def recorded(self, value, rounds=2):
        raw = value.raw(rounds=rounds)
        raw["data_mode"] = "recorded_reviewed"
        expenses = []
        for index, response in enumerate(raw["responses"]):
            key = f"traffic-{index}"
            response.update(expense_id=key, provider="apify", provider_run_id=key)
            expenses.append(expense(key, at=response["requested_at"]))
        for rows in [row["observations"] for row in raw["responses"]] + [row["observations"] for row in raw["reference_checkpoints"]]:
            for row in rows:
                row.update(direction_evidence="Synthetic reviewed event fixture", source_payload_sha256="fixture-payload")
        expenses += [expense("weather", "weather", "reference", "0.01"), expense("reference", purpose="reference", final="0.20")]
        raw["expense_manifest"] = manifest(expenses)
        raw["shared_expense_ids"] = ["weather"]
        return raw

    def test_decimal_gross_credits_and_reservations_are_separate(self):
        rows = [expense("a", final="0.1"), expense("b", final="0.2")]
        rows[0]["credits_usd"] = "0.04"
        report = expense_report(manifest(rows))["all_expenses"]
        self.assertEqual(report["reconciled_gross_usd"], "0.3")
        self.assertEqual(report["reconciled_net_paid_usd"], "0.26")
        self.assertEqual(report["known_reserved_usd"], "0.10")
        self.assertEqual(report["reservation_breaches"], ["a", "b"])

    def test_missing_failed_pending_and_partial_component_costs_are_not_free(self):
        rows = [expense("failed", final=None), expense("pending", final=None), expense("partial")]
        rows[0]["status"], rows[1]["status"] = "FAILED", "RUNNING"
        rows[2]["includes_all_components"] = False
        report = expense_report(manifest(rows))["all_expenses"]
        self.assertIsNone(report["reconciled_gross_usd"])
        self.assertEqual(report["unreconciled_expense_count"], 3)
        self.assertEqual(report["known_reserved_usd"], "0.15")
        self.assertIsNone(expense_report(manifest(complete=False))["all_expenses"]["reconciled_gross_usd"])

    def test_reference_and_unassigned_purposes_are_explicit(self):
        rows = [expense(), expense("reference", purpose="reference", final="0.70"), expense("unknown", purpose="unassigned")]
        report = expense_report(manifest(rows))
        self.assertEqual(report["by_purpose"]["reference"]["known_final_gross_subtotal_usd"], "0.70")
        self.assertIsNone(report["by_purpose"]["operating"]["reconciled_gross_usd"])
        self.assertEqual(report["unassigned_expense_count"], 1)

    def test_invalid_amount_currency_duplicate_run_and_unsupported_final_are_rejected(self):
        for field, bad in [("final_usd", "NaN"), ("reserved_usd", "-1"), ("reported_usd", "Infinity"),
                           ("credits_usd", "1"), ("final_evidence", ""), ("includes_all_components", "true")]:
            edited = manifest()
            edited["expenses"][0][field] = bad
            with self.subTest(field=field), self.assertRaises(ValueError):
                validate_manifest(edited)
        edited = manifest(); edited["currency"] = "EUR"
        with self.assertRaises(ValueError):
            validate_manifest(edited)
        edited = manifest([expense(), dict(expense(), expense_id="copy")])
        with self.assertRaisesRegex(ValueError, "aggregate"):
            validate_manifest(edited)
        edited = manifest(); edited["expenses"][0]["status"] = "RUNNING"
        with self.assertRaisesRegex(ValueError, "running/uncertain"):
            validate_manifest(edited)

    def test_sidecars_deduplicate_runs_and_never_copy_credentials_or_claim_final_cost(self):
        meta = {"actor": "romy~google-maps-traffic-scraper", "run_id": "r1", "status": "SUCCEEDED",
                "request_started_at": "2026-11-09T09:00:00Z", "max_charge_usd": ".05", "reported_usage_usd": ".02",
                "input": {"token": "secret-do-not-export"}}
        for name in ("first", "copy"):
            (self.root / f"{name}.metadata.json").write_text(json.dumps(meta))
        result = capture_manifest(self.root)
        self.assertEqual(len(result["expenses"]), 1)
        self.assertEqual(result["expenses"][0]["purpose"], "unassigned")
        self.assertNotIn("secret-do-not-export", json.dumps(result))
        self.assertIsNone(result["expenses"][0]["final_usd"])
        meta["reported_usage_usd"] = ".03"
        (self.root / "copy.metadata.json").write_text(json.dumps(meta))
        with self.assertRaisesRegex(ValueError, "Conflicting"):
            capture_manifest(self.root)

    def test_charge_template_and_cli_reconciliation_leave_sources_unchanged(self):
        source = manifest([expense(final=None)], complete=False)
        source_path = self.root / "input.json"
        source_path.write_text(json.dumps(source))
        command = [sys.executable, "-m", "traffic_sensing.reconcile_costs", "--manifest", str(source_path), "--output", str(self.root / "preview")]
        result = subprocess.run(command, capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        charges = self.root / "preview/final_charges_template.csv"
        with charges.open() as file:
            rows = list(csv.DictReader(file))
        rows[0].update(final_usd="0.025", includes_all_components="true", final_evidence="Synthetic final invoice")
        with charges.open("w", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=rows[0]); writer.writeheader(); writer.writerows(rows)
        original = source_path.read_bytes()
        report = reconcile(source, self.root / "final", charges=charges, coverage_complete=True)
        self.assertEqual(report["all_expenses"]["reconciled_gross_usd"], "0.025")
        self.assertEqual(source_path.read_bytes(), original)
        self.assertEqual(subprocess.run(command, capture_output=True).returncode, 2)

    def test_replay_charges_only_selected_actions_plus_shared_weather_once(self):
        value = self.fixture()
        raw = self.recorded(value)
        dataset = value.load(raw)
        result = replay(dataset, 1, "fixed_rotation")
        self.assertEqual(result["summary"]["reconciled_selected_gross_usd"], "0.04")
        self.assertEqual(len(result["expense_rows"]), 2)
        self.assertEqual(result["summary"]["reserved_units"], 1)
        self.assertEqual(result["summary"]["cost_evaluation_mode"], "counterfactual_replay_of_recorded_charges")
        original = deepcopy(result["events"])
        selected = dataset["responses"][(fixtures.utc(original[0]["requested_at"]), original[0]["query_id"])]["expense_id"]
        next(row for row in raw["expense_manifest"]["expenses"] if row["expense_id"] == selected)["final_usd"] = "0.04"
        changed = replay(value.load(raw), 1, "fixed_rotation")
        self.assertEqual(original, changed["events"])
        self.assertEqual(changed["summary"]["reconciled_selected_gross_usd"], "0.05")

    def test_duplicate_wrong_provider_and_unlinked_attempt_costs_are_not_accepted(self):
        value = self.fixture()
        raw = self.recorded(value)
        raw["responses"][1]["expense_id"] = raw["responses"][0]["expense_id"]
        with self.assertRaises(ValueError):
            value.load(raw)
        raw = self.recorded(value)
        raw["responses"][0]["provider_run_id"] = "other"
        with self.assertRaisesRegex(ValueError, "provider_run_id"):
            value.load(raw)
        raw = self.recorded(value)
        raw["responses"] = []
        result = replay(value.load(raw), 1, "fixed_rotation")
        self.assertIsNone(result["summary"]["reconciled_selected_gross_usd"])
        self.assertEqual(result["summary"]["reserved_units"], 1)
        self.assertEqual(result["summary"]["selected_expenses_unreconciled"], 1)

    def test_synthetic_usd_attachment_is_rejected_and_phase_shared_costs_are_filtered(self):
        value = self.fixture()
        raw = value.raw(); raw["expense_manifest"] = manifest()
        with self.assertRaisesRegex(ValueError, "Synthetic"):
            value.load(raw)
        raw = self.recorded(value)
        subset = phase_dataset(value.load(raw), value.at.replace(minute=10))
        self.assertEqual(subset["shared_expense_ids"], [])

    def test_operating_point_uses_validation_gross_cost_before_credits_and_can_require_reconciliation(self):
        rows = [{"phase": "validation", "pool": "optimized", "policy": "learned", "allowance_per_day_equivalent": units,
                 "mean_policy_unknown_fraction": .05, "reference_conditioned_unknown_or_disagree_fraction": .1,
                 "mean_fresh_target_fraction": .95, "expense_reconciliation_complete": True,
                 "reconciled_selected_gross_usd": cost} for units, cost in [(1, ".20"), (2, ".10")]]
        point = choose_operating_point(rows, minimum_fresh_fraction=.9, require_reconciled_cost=True)
        self.assertEqual(point["selected_allowance_per_day_equivalent"], 2)
        rows[1]["phase"] = "test"
        self.assertEqual(choose_operating_point(rows)["selected_allowance_per_day_equivalent"], 1)
        rows[0]["expense_reconciliation_complete"] = False
        self.assertIsNone(choose_operating_point(rows, require_reconciled_cost=True)["selected_allowance_per_day_equivalent"])


if __name__ == "__main__":
    unittest.main()
