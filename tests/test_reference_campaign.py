from copy import deepcopy
from datetime import timedelta
from decimal import Decimal
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import networkx as nx

from test_road_graph import fixture_graph, fixture_region
from traffic_sensing.collected import timestamp
from traffic_sensing.apify_runtime import run_dataset
from traffic_sensing.reference_campaign import (build_campaign, capture_path, export_campaign, load_campaign,
    load_journal, recover_local, run_due, save_campaign, watch_due)
from traffic_sensing.road_graph import load_road_graph


class ReferenceCampaignTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.path = self.root / "graph.graphml"
        nx.write_graphml(fixture_graph(), self.path)
        self.network = load_road_graph(self.path)
        self.region = fixture_region()
        self.region_path = self.root / "region.geojson"
        self.region_path.write_text(json.dumps(self.region))
        self.at = timestamp("2026-11-14T06:00:15Z").to_pydatetime()  # 08:00 Beirut.

    def plan(self, **changes):
        settings = {"days": 1, "traffic_times": ["08:00"], "weather_times": ["07:55"],
                    "max_tiles_per_round": 25, "total_cap": "1"}
        settings.update(changes)
        return build_campaign(self.region, self.network.graph_version, "2026-11-14", **settings)

    def save(self, plan=None):
        directory = self.root / "campaign"
        save_campaign(plan or self.plan(), directory)
        return directory

    def provider(self, actor, payload, output, token, cap, timeout, context):
        output = Path(output)
        output.parent.mkdir(parents=True, exist_ok=True)
        at = self.at.isoformat()
        if actor.startswith("romy"):
            lon, lat = float(payload["lon"]), float(payload["lat"])
            raw = [{"type": "FeatureCollection", "metadata": {"center_lat": lat, "center_lon": lon,
                "zoom": payload["zoom"], "tile_radius": payload["radius"], "seconds_in_week": -1,
                "tiles_fetched": (2 * payload["radius"] + 1) ** 2}, "features": [{"type": "Feature",
                "geometry": {"type": "LineString", "coordinates": [[lon, lat], [lon + .0001, lat]]},
                "properties": {"speed_level": 4}}]}]
        else:
            raw = [{"city": "Beirut", "country": "Lebanon", "time": at,
                    "temperature": 20, "humidity": 75, "windSpeed": 5, "forecast": "Rain"}]
        metadata = {"actor": actor, "input": payload, "request_started_at": at, "response_received_at": at,
                    "available_at": at, "run_id": "fixture-" + context["campaign_job_id"], "status": "SUCCEEDED",
                    "max_charge_usd": cap, "reported_usage_usd": .001, **context}
        output.write_text(json.dumps(raw))
        output.with_suffix(".metadata.json").write_text(json.dumps(metadata))
        return metadata

    def test_plan_is_fixed_timezone_aware_and_reserves_the_whole_campaign(self):
        plan = self.plan(days=14)
        self.assertEqual(len(plan["jobs"]), 28)
        self.assertEqual(plan["planned_traffic_tile_units"], 350)
        self.assertEqual(plan["planned_weather_requests"], 14)
        self.assertLessEqual(sum(Decimal(row["max_charge_usd"]) for row in plan["jobs"]), Decimal("1"))
        self.assertEqual(plan["jobs"][0]["scheduled_at"], "2026-11-14T05:55:00+00:00")
        self.assertTrue(all(row["actor_input"].get("seconds", -1) == -1 for row in plan["jobs"]))
        self.assertEqual(self.plan(days=14), plan)
        self.assertFalse(plan["source_direction_verified"])

    def test_missing_cap_disables_execution_and_dry_due_audit_makes_no_files_or_calls(self):
        plan = self.plan(total_cap=None)
        directory = self.save(plan)
        with patch("traffic_sensing.reference_campaign.run_dataset") as provider:
            audit = run_due(directory, clock=lambda: self.at)
            self.assertEqual(audit["due_jobs"], 2)
            self.assertFalse(audit["execution_enabled"])
            with self.assertRaisesRegex(ValueError, "disabled"):
                run_due(directory, "token", execute=True, clock=lambda: self.at)
        provider.assert_not_called()
        self.assertFalse((directory / "execution.json").exists())

    def test_successful_jobs_keep_current_observations_provenance_and_resume_without_duplicates(self):
        directory = self.save()
        with patch("traffic_sensing.reference_campaign.run_dataset", side_effect=self.provider) as provider:
            first = run_due(directory, "token", execute=True, max_jobs=1, clock=lambda: self.at)
            self.assertEqual(provider.call_count, 1)
            self.assertEqual(first["attempt_status_counts"], {"SUCCEEDED": 1})
            run_due(directory, "token", execute=True, clock=lambda: self.at)
            run_due(directory, "token", execute=True, clock=lambda: self.at)
            self.assertEqual(provider.call_count, 2)
        journal = load_journal(directory, load_campaign(directory))
        self.assertEqual(journal["reserved_attempt_caps_usd"], "1.000000")
        output = self.root / "export"
        report = export_campaign(directory, output)
        self.assertEqual(report["traffic_intervals"], 1)
        self.assertEqual(report["weather_observations"], 1)
        self.assertEqual(report["confirmed_directed_observations"], 0)
        feature = json.loads((output / "intervals.geojson").read_text())["features"][0]
        self.assertIsNone(feature["properties"]["edge_id"])
        self.assertIsNone(feature["properties"]["source_observed_at"])
        expenses = json.loads((output / "expenses.json").read_text())
        self.assertEqual({row["purpose"] for row in expenses["expenses"]}, {"reference"})

    def test_expired_slots_are_missed_not_backfilled_with_live_current_traffic(self):
        directory = self.save()
        with patch("traffic_sensing.reference_campaign.run_dataset") as provider:
            report = run_due(directory, "token", execute=True, clock=lambda: self.at + timedelta(days=1))
        provider.assert_not_called()
        self.assertEqual(report["missed_jobs"], 2)
        self.assertEqual(report["reserved_attempt_caps_usd"], "0")

    def test_uncertain_start_retains_reservation_blocks_retries_and_redacts_token(self):
        directory = self.save()
        with patch("traffic_sensing.reference_campaign.run_dataset", side_effect=TimeoutError("secret-token")) as provider:
            with self.assertRaisesRegex(RuntimeError, "No automatic retry"):
                run_due(directory, "secret-token", execute=True, clock=lambda: self.at)
            with self.assertRaisesRegex(ValueError, "uncertain/rejected"):
                run_due(directory, "secret-token", execute=True, clock=lambda: self.at)
            self.assertEqual(provider.call_count, 1)
        text = (directory / "execution.json").read_text()
        self.assertNotIn("secret-token", text)
        self.assertEqual(json.loads(text)["reserved_attempt_caps_usd"], "0.500000")
        self.assertEqual(json.loads(text)["attempts"][0]["status"], "ERROR_OR_UNCERTAIN")

    def test_local_recovery_audits_existing_capture_and_never_starts_a_provider_run(self):
        plan = self.plan()
        directory = self.save(plan)
        with patch("traffic_sensing.reference_campaign.run_dataset", side_effect=TimeoutError):
            with self.assertRaises(RuntimeError):
                run_due(directory, "token", execute=True, clock=lambda: self.at)
        job = plan["jobs"][0]
        self.provider(job["actor"], job["actor_input"], capture_path(directory, job), "token", float(job["max_charge_usd"]), 120,
            {"cost_purpose": "reference", "campaign_version": plan["plan_version"], "campaign_job_id": job["job_id"],
             "scheduled_at": job["scheduled_at"]})
        with patch("traffic_sensing.reference_campaign.run_dataset") as provider:
            result = recover_local(directory, job["job_id"])
        provider.assert_not_called()
        self.assertEqual(result["provider_requests"], 0)
        self.assertEqual(load_journal(directory, plan)["reserved_attempt_caps_usd"], "0.500000")

    def test_known_terminal_failure_keeps_cap_and_later_jobs_can_continue(self):
        directory = self.save()
        def failed(*args, **kwargs):
            meta = self.provider(*args, **kwargs)
            meta["status"] = "FAILED"
            Path(args[2]).with_suffix(".metadata.json").write_text(json.dumps(meta))
            raise RuntimeError("Actor failed")
        with patch("traffic_sensing.reference_campaign.run_dataset", side_effect=failed):
            with self.assertRaises(RuntimeError):
                run_due(directory, "token", execute=True, clock=lambda: self.at)
        with patch("traffic_sensing.reference_campaign.run_dataset", side_effect=self.provider) as provider:
            result = run_due(directory, "token", execute=True, clock=lambda: self.at)
        self.assertEqual(provider.call_count, 1)
        self.assertEqual(result["attempt_status_counts"], {"FAILED": 1, "SUCCEEDED": 1})
        self.assertEqual(result["reserved_attempt_caps_usd"], "1.000000")

    def test_wrong_location_weather_and_weekly_traffic_are_rejected_without_fake_observations(self):
        directory = self.save()
        def wrong_city(*args, **kwargs):
            metadata = self.provider(*args, **kwargs)
            output = Path(args[2])
            raw = json.loads(output.read_text())
            raw[0]["city"] = "Boston"
            output.write_text(json.dumps(raw))
            return metadata
        with patch("traffic_sensing.reference_campaign.run_dataset", side_effect=wrong_city):
            with self.assertRaises(RuntimeError):
                run_due(directory, "token", execute=True, clock=lambda: self.at)
        journal = load_journal(directory, load_campaign(directory))
        self.assertEqual(journal["attempts"][0]["status"], "SOURCE_REJECTED")
        report = export_campaign(directory, self.root / "rejected-export")
        self.assertEqual(report["weather_observations"], 0)
        self.assertEqual(report["traffic_intervals"], 0)

    def test_plan_and_successful_capture_edits_are_refused_before_more_collection(self):
        directory = self.save()
        with patch("traffic_sensing.reference_campaign.run_dataset", side_effect=self.provider):
            run_due(directory, "token", execute=True, max_jobs=1, clock=lambda: self.at)
        plan = load_campaign(directory)
        path = capture_path(directory, plan["jobs"][0]).with_suffix(".metadata.json")
        meta = json.loads(path.read_text()); meta["run_id"] = "changed"
        path.write_text(json.dumps(meta))
        with self.assertRaisesRegex(ValueError, "run ID"):
            run_due(directory, "token", execute=True, clock=lambda: self.at)
        plan["days"] = 20
        (directory / "plan.json").write_text(json.dumps(plan))
        with self.assertRaisesRegex(ValueError, "version mismatch"):
            load_campaign(directory)

    def test_limits_and_cli_preview_are_local_only(self):
        for settings in ({"total_cap": "NaN"}, {"total_cap": "0"}, {"total_cap": ".0000001"},
                         {"traffic_run_cap": "2"}, {"days": 0}, {"traffic_times": ["25:00"]}):
            with self.subTest(settings=settings), self.assertRaises(ValueError):
                self.plan(**settings)
        command = [sys.executable, "-m", "traffic_sensing.reference_campaign", "plan", "--start-date", "2026-11-14",
                   "--graph", str(self.path), "--region", str(self.region_path), "--days", "1", "--output", str(self.root / "cli")]
        result = subprocess.run(command, capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertFalse(json.loads(result.stdout)["execution_enabled"])
        self.assertFalse((self.root / "cli/execution.json").exists())
        self.assertNotEqual(subprocess.run(command, capture_output=True).returncode, 0)

    def test_capture_context_is_persisted_before_provider_errors_and_rejects_overrides(self):
        output = self.root / "context.json"
        with patch("traffic_sensing.apify_runtime.api_request", side_effect=TimeoutError) as provider:
            with self.assertRaises(RuntimeError):
                run_dataset("fixture~actor", {}, output, "secret", context={"cost_purpose": "reference",
                    "campaign_version": "campaign-fixture", "campaign_job_id": "job-fixture", "scheduled_at": self.at.isoformat()})
        self.assertEqual(provider.call_count, 1)
        meta = json.loads(output.with_suffix(".metadata.json").read_text())
        self.assertEqual(meta["cost_purpose"], "reference")
        self.assertEqual(meta["campaign_job_id"], "job-fixture")
        self.assertNotIn("secret", json.dumps(meta))
        with patch("traffic_sensing.apify_runtime.api_request") as provider:
            with self.assertRaises(ValueError):
                run_dataset("fixture~actor", {}, self.root / "override.json", "secret", context={"max_charge_usd": "100"})
        provider.assert_not_called()

    def test_watch_waits_for_future_slots_then_stops_without_duplicate_requests(self):
        directory = self.save()
        self.at -= timedelta(minutes=6)
        elapsed, progress = [0.], []
        def wait(seconds):
            elapsed[0] += seconds
            self.at += timedelta(seconds=seconds)
        with patch("traffic_sensing.reference_campaign.run_dataset", side_effect=self.provider) as provider:
            result = watch_due(directory, "token", clock=lambda: self.at, wait=wait,
                               elapsed_clock=lambda: elapsed[0], on_progress=progress.append)
        self.assertEqual(provider.call_count, 2)
        self.assertTrue(result["campaign_complete"])
        self.assertFalse(result["watch_timeout"])
        self.assertEqual(result["missed_jobs"], 0)
        self.assertEqual(result["reserved_attempt_caps_usd"], "1.000000")
        self.assertEqual(len(progress), 3)

    def test_watch_deadline_never_starts_future_jobs(self):
        directory = self.save()
        self.at -= timedelta(minutes=20)
        elapsed = [0.]
        def wait(seconds):
            elapsed[0] += seconds
            self.at += timedelta(seconds=seconds)
        with patch("traffic_sensing.reference_campaign.run_dataset") as provider:
            result = watch_due(directory, "token", maximum_watch_minutes=1, clock=lambda: self.at,
                               wait=wait, elapsed_clock=lambda: elapsed[0])
        provider.assert_not_called()
        self.assertTrue(result["watch_timeout"])
        self.assertFalse(result["campaign_complete"])
        self.assertEqual(result["reserved_attempt_caps_usd"], "0")

    def test_watch_stops_at_first_provider_error_without_automatic_retry(self):
        directory = self.save()
        with patch("traffic_sensing.reference_campaign.run_dataset", side_effect=TimeoutError) as provider:
            with self.assertRaises(RuntimeError):
                watch_due(directory, "token", clock=lambda: self.at, wait=lambda _: self.fail("Must stop on error"))
        self.assertEqual(provider.call_count, 1)


if __name__ == "__main__":
    unittest.main()
