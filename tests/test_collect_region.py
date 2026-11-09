from contextlib import redirect_stdout
from decimal import Decimal
from io import StringIO
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from traffic_sensing.collect_region import build_plan, check_capture, execute_plan, inspect_footprint, load_resume, main
from traffic_sensing.map_feed import publish_latest
from traffic_sensing.region import candidate_tiles, load_region, tile_xy


def save_success(actor, payload, output, token, cap, timeout):
    """Offline provider fixture with the actual chunked metadata shape."""
    x, y = tile_xy(float(payload["lat"]), float(payload["lon"]), payload["zoom"])
    lat, lon = float(payload["lat"]), float(payload["lon"])
    provider_metadata = {"center_lat": lat, "center_lon": lon, "zoom": payload["zoom"],
        "tile_radius": payload["radius"], "seconds_in_week": -1,
        "tiles_fetched": (2 * payload["radius"] + 1) ** 2}
    feature = {"type": "Feature", "geometry": {"type": "LineString", "coordinates": [[lon, lat], [lon + .0001, lat]]},
               "properties": {"speed_level": 4, "tile_x": x, "tile_y": y}}
    raw = [{"type": "FeatureCollection", "metadata": provider_metadata, "features": [feature]}]
    metadata = {"actor": actor, "input": payload, "status": "SUCCEEDED", "run_id": f"run-{x}-{y}",
        "request_started_at": "2026-10-25T09:00:00Z", "response_received_at": "2026-10-25T09:01:00Z",
        "max_charge_usd": cap, "reported_usage_usd": .001}
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(raw))
    output.with_suffix(".metadata.json").write_text(json.dumps(metadata))
    return metadata


class RegionalCollectionTests(unittest.TestCase):
    def test_full_sweep_covers_every_target_without_duplicate_fetched_tiles(self):
        plan = build_plan(load_region())
        fetched, targets = set(), set()
        for request in plan["requests"]:
            payload = request["actor_input"]
            x, y = tile_xy(float(payload["lat"]), float(payload["lon"]), payload["zoom"])
            self.assertEqual([x, y], request["center_tile"])
            cells = {(i, j) for i in range(x - 2, x + 3) for j in range(y - 2, y + 3)}
            self.assertFalse(fetched & cells)
            fetched.update(cells)
            targets.update(request["target_tiles"])
            self.assertEqual(payload["seconds"], -1)
        expected = {tile["tile_id"] for tile in candidate_tiles(load_region(), 16)}
        self.assertEqual(targets, expected)
        self.assertTrue(plan["full_extent_planned"])
        self.assertEqual(len(fetched), plan["planned_tile_units"])
        self.assertLessEqual(len(fetched), plan["max_tiles"])
        self.assertEqual(len(fetched), 825)
        self.assertEqual(len(plan["requests"]), 33)
        self.assertEqual({name for r in plan["requests"] for name in r["landmarks"]},
                         {"ain-el-mreisseh", "khalde", "nahr-el-kalb", "hazmieh", "baabda", "sin-el-fil"})

    def test_partial_plan_is_spread_and_caps_sum_without_rounding_up(self):
        plan = build_plan(load_region(), max_tiles=151, max_total_charge_usd="0.10")
        self.assertEqual(plan["request_count"], 6)
        self.assertEqual(plan["planned_tile_units"], 150)
        self.assertFalse(plan["full_extent_planned"])
        caps = sum(Decimal(str(r["max_charge_usd"])) for r in plan["requests"])
        self.assertLessEqual(caps, Decimal("0.10"))
        self.assertEqual(caps, Decimal(plan["sum_requested_run_caps_usd"]))
        self.assertEqual({name for r in plan["requests"] for name in r["landmarks"]},
                         {"ain-el-mreisseh", "khalde", "nahr-el-kalb", "hazmieh", "baabda", "sin-el-fil"})
        latitudes = [float(r["actor_input"]["lat"]) for r in plan["requests"]]
        self.assertGreater(max(latitudes) - min(latitudes), .15)

    def test_bad_caps_are_rejected_before_provider_calls(self):
        for amount in ("nan", "inf", "-1", "0", "invalid", "0.00000001"):
            with self.subTest(amount=amount), self.assertRaises(ValueError):
                build_plan(load_region(), max_total_charge_usd=amount)
        with self.assertRaises(ValueError):
            build_plan(load_region(), radius=2, max_tiles=24)

    def test_dry_run_writes_plan_without_collection_or_feed_mutation(self):
        with tempfile.TemporaryDirectory() as directory, \
             patch("sys.argv", ["collect_region", "--max-total-charge-usd", "2", "--output", str(Path(directory) / "preview")]), \
             patch("traffic_sensing.collect_region.run_dataset") as run, \
             patch("traffic_sensing.collect_region.publish_latest") as publish:
            with redirect_stdout(StringIO()) as text:
                main()
            output = Path(directory) / "preview"
            self.assertFalse(run.called)
            self.assertFalse(publish.called)
            self.assertFalse((output / "execution.json").exists())
            self.assertTrue(json.loads((output / "plan.json").read_text())["full_extent_planned"])
            self.assertEqual(len(json.loads((output / "planned_patches.geojson").read_text())["features"]), 33)
            self.assertIn("Dry run only", text.getvalue())

    def test_failure_stops_remaining_requests_and_preserves_all_reservations(self):
        plan = build_plan(load_region(), max_tiles=75, max_total_charge_usd="0.30")
        with tempfile.TemporaryDirectory() as directory, \
             patch("traffic_sensing.collect_region.run_dataset", side_effect=[
                 {"run_id": "one", "reported_usage_usd": .01}, RuntimeError("poll timed out")]) as run, \
             patch("traffic_sensing.collect_region.inspect_footprint", return_value={"features_outside_requested_tile_square": False, "incomplete_reported_fetch": False}), \
             patch("traffic_sensing.collect_region.publish_latest", return_value={"features": []}) as publish, \
             redirect_stdout(StringIO()):
            with self.assertRaisesRegex(RuntimeError, "poll timed out"):
                execute_plan(plan, directory, Path(directory) / "captures", "private-token")
            journal = json.loads((Path(directory) / "execution.json").read_text())
            self.assertEqual(run.call_count, 2)
            self.assertEqual(publish.call_count, 1)
            self.assertEqual(journal["status"], "STOPPED")
            self.assertEqual(journal["completed_requests"], 1)
            self.assertEqual(Decimal(journal["reserved_cap_usd"]), Decimal(".30"))
            self.assertEqual(journal["reserved_tile_units"], 75)
            self.assertNotIn("private-token", json.dumps(journal))
            with self.assertRaises(FileExistsError):
                execute_plan(plan, directory, Path(directory) / "captures", "private-token")
            self.assertEqual(run.call_count, 2)

    def test_publication_failure_never_retries_paid_capture_and_other_captures_continue(self):
        plan = build_plan(load_region(), max_tiles=50, max_total_charge_usd=".20")
        with tempfile.TemporaryDirectory() as directory, \
             patch("traffic_sensing.collect_region.run_dataset", return_value={"reported_usage_usd": .01}) as run, \
             patch("traffic_sensing.collect_region.inspect_footprint", return_value={"features_outside_requested_tile_square": False, "incomplete_reported_fetch": False}), \
             patch("traffic_sensing.collect_region.publish_latest", side_effect=OSError("read only")) as publish, \
             redirect_stdout(StringIO()):
            journal = execute_plan(plan, directory, Path(directory) / "captures", "private-token")
            self.assertEqual(journal["status"], "COMPLETED")
            self.assertEqual(run.call_count, 2)
            self.assertEqual(publish.call_count, 2)
            self.assertTrue(all("map_publication_error" in r for r in journal["attempts"]))

    def test_reported_charge_over_cap_stops_batch_before_next_request(self):
        plan = build_plan(load_region(), max_tiles=50, max_total_charge_usd=".20")
        with tempfile.TemporaryDirectory() as directory, \
             patch("traffic_sensing.collect_region.run_dataset", return_value={"reported_usage_usd": .11}) as run, \
             patch("traffic_sensing.collect_region.inspect_footprint", return_value={"features_outside_requested_tile_square": False, "incomplete_reported_fetch": False}), \
             patch("traffic_sensing.collect_region.publish_latest", return_value={"features": []}), \
             redirect_stdout(StringIO()):
            with self.assertRaisesRegex(RuntimeError, "exceeded"):
                execute_plan(plan, directory, Path(directory) / "captures", "private-token")
            self.assertEqual(run.call_count, 1)

    def test_incomplete_or_wrong_place_capture_is_detected_without_counting_empty_tiles_as_missing(self):
        request = build_plan(load_region(), max_tiles=25)["requests"][0]
        x, y = request["center_tile"]
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "capture.json"
            raw = [{"type": "FeatureCollection", "metadata": {"tiles_fetched": 25}, "features": [
                {"properties": {"tile_x": x, "tile_y": y}}]}]
            output.write_text(json.dumps(raw))
            footprint = inspect_footprint(output, request)
            self.assertEqual(footprint["tiles_with_returned_features"], 1)
            self.assertFalse(footprint["incomplete_reported_fetch"])
            raw[0]["metadata"]["tiles_fetched"] = 1
            raw[0]["features"][0]["properties"]["tile_y"] = y + 100
            output.write_text(json.dumps(raw))
            footprint = inspect_footprint(output, request)
            self.assertTrue(footprint["incomplete_reported_fetch"])
            self.assertTrue(footprint["features_outside_requested_tile_square"])

    def test_batch_captures_normalize_and_merge_into_real_local_map_feed(self):
        plan = build_plan(load_region(), max_tiles=50)
        with tempfile.TemporaryDirectory() as directory:
            captures, viewer = Path(directory) / "captures", Path(directory) / "latest.geojson"

            def fake_provider(actor, payload, output, token, cap, timeout):
                # Exercise the actual on-disk capture -> normalization -> publication path.
                x, y = tile_xy(float(payload["lat"]), float(payload["lon"]), payload["zoom"])
                lat, lon = float(payload["lat"]), float(payload["lon"])
                raw = [{"type": "FeatureCollection", "metadata": {"tiles_fetched": 25}, "features": [
                    {"type": "Feature", "geometry": {"type": "LineString", "coordinates": [[lon, lat], [lon + .0001, lat]]},
                     "properties": {"speed_level": 4, "tile_x": x, "tile_y": y}}]}]
                metadata = {"actor": actor, "input": payload, "status": "SUCCEEDED",
                    "request_started_at": "2026-10-25T09:00:00Z", "response_received_at": "2026-10-25T09:01:00Z",
                    "reported_usage_usd": .001}
                output.parent.mkdir(parents=True, exist_ok=True)
                output.write_text(json.dumps(raw))
                output.with_suffix(".metadata.json").write_text(json.dumps(metadata))
                return metadata

            with patch("traffic_sensing.collect_region.run_dataset", side_effect=fake_provider) as run, \
                 patch("traffic_sensing.collect_region.publish_latest", side_effect=lambda folder: publish_latest(folder, viewer)), \
                 redirect_stdout(StringIO()):
                journal = execute_plan(plan, directory, captures, "private-token")
            feed = json.loads(viewer.read_text())
            self.assertEqual(journal["status"], "COMPLETED")
            self.assertEqual(run.call_count, 2)
            self.assertEqual(feed["metadata"]["area_count"], 2)
            self.assertEqual(len(feed["features"]), 2)
            latitudes = [f["geometry"]["coordinates"][0][1] for f in feed["features"]]
            self.assertGreater(max(latitudes) - min(latitudes), .10)

    def test_chunked_metadata_and_extra_feature_tiles_do_not_create_false_fetch_failure(self):
        plan = build_plan(load_region(), max_tiles=25)
        request = plan["requests"][0]
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "capture.json"
            metadata = save_success(plan["actor"], request["actor_input"], output, "", request["max_charge_usd"], 240)
            raw = json.loads(output.read_text())
            extra = json.loads(json.dumps(raw[0]))
            extra["features"][0]["properties"]["tile_x"] += 9
            raw.extend([extra] * 14)
            output.write_text(json.dumps(raw))
            footprint = inspect_footprint(output, request)
            self.assertEqual(footprint["provider_reported_tiles_fetched"], 25)
            self.assertEqual(footprint["metadata_chunk_count"], 15)
            self.assertEqual(footprint["feature_tiles_outside_requested_square"], 1)
            self.assertFalse(footprint["incomplete_reported_fetch"])
            check_capture(metadata, footprint, request)  # The old implementation stopped here.
            raw[0]["metadata"]["tiles_fetched"] = 1
            output.write_text(json.dumps(raw))
            with self.assertRaisesRegex(RuntimeError, "does not match"):
                check_capture(metadata, inspect_footprint(output, request), request)

    def test_wrong_request_metadata_or_disjoint_geometry_still_stops_collection(self):
        plan = build_plan(load_region(), max_tiles=25)
        request = plan["requests"][0]
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "capture.json"
            metadata = save_success(plan["actor"], request["actor_input"], output, "", request["max_charge_usd"], 240)
            raw = json.loads(output.read_text())
            raw[0]["metadata"]["zoom"] = 17
            output.write_text(json.dumps(raw))
            footprint = inspect_footprint(output, request)
            self.assertEqual(footprint["request_metadata_mismatches"], ["zoom"])
            with self.assertRaises(RuntimeError):
                check_capture(metadata, footprint, request)
            raw[0]["metadata"]["zoom"] = 16
            raw[0]["features"][0]["geometry"]["coordinates"] = [[0, 0], [.001, .001]]
            output.write_text(json.dumps(raw))
            footprint = inspect_footprint(output, request)
            self.assertTrue(footprint["geometry_disjoint_from_requested_patch"])
            with self.assertRaises(RuntimeError):
                check_capture(metadata, footprint, request)

    def test_nearby_only_coastal_output_requires_complete_matching_metadata(self):
        plan = build_plan(load_region(), max_tiles=25)
        request = plan["requests"][0]
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "capture.json"
            metadata = save_success(plan["actor"], request["actor_input"], output, "", request["max_charge_usd"], 240)
            raw = json.loads(output.read_text())
            west, south, east, north = request["bounds"]
            height = north - south
            raw[0]["features"][0]["geometry"]["coordinates"] = [
                [(west + east) / 2, south - height / 2], [(west + east) / 2 + .0001, south - height / 2]]
            output.write_text(json.dumps(raw))
            footprint = inspect_footprint(output, request)
            self.assertTrue(footprint["geometry_disjoint_from_requested_patch"])
            self.assertTrue(footprint["context_only_geometry"])
            self.assertEqual(footprint["raw_feature_bounds_intersecting_requested_patch"], 0)
            check_capture(metadata, footprint, request)
            del raw[0]["metadata"]["center_lat"]
            output.write_text(json.dumps(raw))
            with self.assertRaisesRegex(RuntimeError, "complete matching request metadata"):
                check_capture(metadata, inspect_footprint(output, request), request)
            raw[0]["metadata"]["center_lat"] = float(request["actor_input"]["lat"])
            raw[0]["metadata"]["tiles_fetched"] = 1
            output.write_text(json.dumps(raw))
            with self.assertRaisesRegex(RuntimeError, "provider reported 1 of 25"):
                check_capture(metadata, inspect_footprint(output, request), request)

    def test_invalid_geometry_is_saved_but_not_published_before_batch_stops(self):
        plan = build_plan(load_region(), max_tiles=50)
        with tempfile.TemporaryDirectory() as directory:
            def wrong_location(*args):
                metadata = save_success(*args)
                output = args[2]
                raw = json.loads(output.read_text())
                raw[0]["features"][0]["geometry"]["coordinates"] = [[0, 0], [.001, .001]]
                output.write_text(json.dumps(raw))
                return metadata
            with patch("traffic_sensing.collect_region.run_dataset", side_effect=wrong_location) as run, \
                 patch("traffic_sensing.collect_region.publish_latest") as publish, \
                 redirect_stdout(StringIO()):
                with self.assertRaisesRegex(RuntimeError, "outside its nearby context envelope"):
                    execute_plan(plan, directory, Path(directory) / "captures", "private-token")
            self.assertEqual(run.call_count, 1)
            publish.assert_not_called()
            journal = json.loads((Path(directory) / "execution.json").read_text())
            self.assertEqual(journal["completed_requests"], 1)
            self.assertEqual(journal["status"], "STOPPED")

    def test_manual_resume_reuses_successful_capture_and_original_caps(self):
        plan = build_plan(load_region(), max_tiles=50, max_total_charge_usd=".20")
        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            (directory / "plan.json").write_text(json.dumps(plan))
            captures = directory / "captures"
            with patch("traffic_sensing.collect_region.run_dataset", side_effect=save_success), \
                 patch("traffic_sensing.collect_region.publish_latest", return_value={"features": []}), \
                 patch("traffic_sensing.collect_region.check_capture", side_effect=RuntimeError("old footprint check")), \
                 redirect_stdout(StringIO()):
                with self.assertRaises(RuntimeError):
                    execute_plan(plan, directory, captures, "private-token")
            original_journal = (directory / "execution.json").read_bytes()
            saved_plan, journal, saved_captures, audits = load_resume(directory)
            self.assertEqual(journal["completed_requests"], 1)
            self.assertEqual(len(audits), 1)
            self.assertEqual(original_journal, (directory / "execution.json").read_bytes())
            with patch("traffic_sensing.collect_region.run_dataset", side_effect=save_success) as run, \
                 patch("traffic_sensing.collect_region.publish_latest", return_value={"features": []}), \
                 redirect_stdout(StringIO()):
                resumed = execute_plan(saved_plan, directory, saved_captures, "private-token", resume=True)
            self.assertEqual(run.call_count, 1)
            self.assertEqual(run.call_args.args[1], plan["requests"][1]["actor_input"])
            self.assertEqual(run.call_args.args[4], plan["requests"][1]["max_charge_usd"])
            self.assertEqual(resumed["status"], "COMPLETED")
            self.assertEqual(resumed["completed_requests"], 2)
            self.assertEqual(resumed["reserved_cap_usd"], "0.200000")
            self.assertEqual(len(resumed["resume_events"]), 1)
            # Completed-batch audit remains safe and never plans a repeated request.
            self.assertEqual(load_resume(directory)[1]["completed_requests"], 2)

    def test_resume_refuses_uncertain_attempt_or_active_execution_lock(self):
        plan = build_plan(load_region(), max_tiles=50)
        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            (directory / "plan.json").write_text(json.dumps(plan))
            with patch("traffic_sensing.collect_region.run_dataset", side_effect=RuntimeError("poll failed")), \
                 redirect_stdout(StringIO()):
                with self.assertRaises(RuntimeError):
                    execute_plan(plan, directory, directory / "captures", "private-token")
            with self.assertRaisesRegex(ValueError, "uncertain"):
                load_resume(directory)
            (directory / ".execution.lock").mkdir()
            with patch("traffic_sensing.collect_region.run_dataset") as run:
                with self.assertRaisesRegex(ValueError, "lock"):
                    execute_plan(plan, directory, directory / "captures", "private-token", resume=True)
                run.assert_not_called()


if __name__ == "__main__":
    unittest.main()
