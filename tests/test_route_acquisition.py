from contextlib import redirect_stdout
from copy import deepcopy
from decimal import Decimal
from io import StringIO
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import networkx as nx
from shapely.geometry import LineString

from test_road_graph import fixture_region
from traffic_sensing.collect_region import execute_plan, load_resume
from traffic_sensing.optimize_routes import load_pool
from traffic_sensing.region import tile_bounds
from traffic_sensing.road_graph import load_road_graph
from traffic_sensing.route_acquisition import (build_corridor_plan, line_tiles, load_plan,
                                              normalize_batch, selected_queries)
from traffic_sensing.route_candidates import export_candidates, generate_candidates


class RouteAcquisitionTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.graph_path = self.root / "graph.graphml"
        graph = nx.MultiDiGraph(crs="EPSG:4326")
        for node, lon in enumerate([35.5, 35.52, 35.525, 35.505]):
            graph.add_node(node, x=lon, y=33.9)
        for edge_id, (u, v) in enumerate([(0, 1), (1, 2), (2, 3), (3, 2), (2, 1), (1, 0)]):
            a, b = graph.nodes[u], graph.nodes[v]
            graph.add_edge(u, v, edge_id=edge_id, length_m=500, free_flow_time_sec=30,
                geometry=f"LINESTRING ({a['x']} {a['y']}, {b['x']} {b['y']})")
        nx.write_graphml(graph, self.graph_path)
        self.network = load_road_graph(self.graph_path)
        self.region = fixture_region()
        self.region_path = self.root / "region.geojson"
        self.region_path.write_text(json.dumps(self.region))
        generated = generate_candidates(self.network, self.region, anchor_count=2, min_spacing_m=0)
        self.pool_dir = self.root / "candidates"
        export_candidates(self.network, self.region, generated, self.pool_dir, plot=False)
        self.pool, _ = load_pool(self.pool_dir / "candidates.json", self.network, self.region)
        self.selection = {"graph_version": self.pool["graph_version"], "query_version": self.pool["query_version"],
            "cost_model": {"mode": "unit_query_assumption", "unit": "hypothetical_route_requests"},
            "selections": {"20": deepcopy(self.pool["queries"]), "0": []}}

    def plan(self, **kwargs):
        return build_corridor_plan(self.network, self.pool, self.selection, **kwargs)

    def save_plan(self, plan):
        directory = self.root / "batch"
        directory.mkdir()
        (directory / "plan.json").write_text(json.dumps(plan))
        return directory

    def capture(self, plan, directory, index=0, status="SUCCEEDED", level=4, wrong_place=False):
        request = plan["requests"][index]
        payload = request["actor_input"]
        lat, lon = float(payload["lat"]), float(payload["lon"])
        if wrong_place:
            lon, lat = -73.9, 40.7
        raw = [{"type": "FeatureCollection", "metadata": {
            "center_lat": float(payload["lat"]), "center_lon": float(payload["lon"]),
            "zoom": payload["zoom"], "tile_radius": payload["radius"], "seconds_in_week": -1,
            "tiles_fetched": request["tile_units"]}, "features": [{"type": "Feature", "properties": {
                "speed_level": level}, "geometry": {"type": "LineString", "coordinates": [
                    [lon, lat], [lon + .0001, lat]]}}]}]
        output = directory / f"capture-{index}.json"
        metadata = {"actor": plan["actor"], "input": payload, "status": status, "run_id": f"run-{index}",
            "max_charge_usd": request["max_charge_usd"], "request_started_at": "2026-11-09T09:00:00Z",
            "response_received_at": "2026-11-09T09:02:00Z", "reported_usage_usd": .001,
            "charged_event_counts": {"tile": request["tile_units"]}}
        output.write_text(json.dumps(raw))
        output.with_suffix(".metadata.json").write_text(json.dumps(metadata))
        attempt = {"index": index + 1, "patch_id": request["patch_id"], "output": str(output),
            "status": status, "run_id": f"run-{index}", "max_charge_usd": request["max_charge_usd"]}
        return output, metadata, attempt

    def journal(self, directory, attempts):
        plan = load_plan(directory)
        (directory / "execution.json").write_text(json.dumps({"status": "STOPPED", "attempts": attempts,
            "reserved_cap_usd": plan["sum_requested_run_caps_usd"], "reserved_tile_units": plan["planned_tile_units"]}))

    def test_segment_intersection_finds_crossed_tiles_and_avoids_bbox_overfetch(self):
        def center(x, y):
            w, s, e, n = tile_bounds(x, y, 16)
            return (w + e) / 2, (s + n) / 2
        start, end = center(39200, 26200), center(39204, 26204)
        tiles = line_tiles(LineString([start, end]), 16)
        self.assertIn((39202, 26202), tiles)
        self.assertNotIn((39204, 26200), tiles)
        self.assertIn((39200, 26200), tiles)
        self.assertIn((39204, 26204), tiles)
        self.assertEqual(tiles, line_tiles(LineString([end, start]), 16))
        # A road on a tile boundary conservatively intersects both sides.
        w, s, e, n = tile_bounds(39200, 26200, 16)
        boundary = line_tiles(LineString([[e, s + (n-s)/4], [e, n - (n-s)/4]]), 16)
        self.assertIn((39200, 26200), boundary)
        self.assertIn((39201, 26200), boundary)

    def test_opposing_and_overlapping_queries_share_one_patch_with_all_intents_retained(self):
        plan = self.plan()
        self.assertEqual(plan["selected_query_count"], len(self.pool["queries"]))
        self.assertEqual(len(set(row["patch_id"] for row in plan["requests"])), plan["request_count"])
        self.assertGreater(plan["shared_tile_units_saved"], 0)
        self.assertEqual(plan["planned_tile_units"], plan["request_count"] * 25)
        self.assertGreaterEqual(plan["planned_tile_units"], plan["corridor_unique_tile_count"])
        for query in plan["queries"]:
            requests = [row for row in plan["requests"] if query["query_id"] in row["query_ids"]]
            self.assertEqual([row["patch_id"] for row in requests], query["requested_patch_ids"])
            self.assertEqual(query["intended_origin"]["node_id"], query["origin_node"])
        self.assertTrue(any(len(row["query_ids"]) > 1 for row in plan["requests"]))
        # Out-of-target path segments still cost tiles.
        self.assertTrue(any(set(query["expected_edge_ids"]) - set(query["target_edge_ids"]) for query in plan["queries"]))
        self.assertFalse(plan["executed"])

    def test_caps_are_shared_and_insufficient_tile_allowance_rejects_whole_selection(self):
        plan = self.plan(max_total_charge_usd=".100001")
        self.assertLessEqual(sum(Decimal(str(row["max_charge_usd"])) for row in plan["requests"]), Decimal(".100001"))
        self.assertEqual(sum(Decimal(str(row["max_charge_usd"])) for row in plan["requests"]),
                         Decimal(plan["sum_requested_run_caps_usd"]))
        with self.assertRaisesRegex(ValueError, "Complete selected corridors"):
            self.plan(max_tiles=1)
        for kwargs in [{"radius": True}, {"zoom": 19}, {"max_tiles": -1},
                       {"max_total_charge_usd": "NaN"}, {"max_total_charge_usd": "0"},
                       {"max_total_charge_usd": "0.000000001"}, {"max_total_charge_usd": "1e999"}]:
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                self.plan(**kwargs)
        empty = self.plan(allowance=0, max_tiles=0)
        self.assertEqual(empty["requests"], [])
        self.assertEqual(empty["sum_requested_run_caps_usd"], "0")

    def test_version_or_selected_path_edits_are_rejected_before_collection(self):
        for field in ("query_version", "graph_version"):
            edited = deepcopy(self.selection)
            edited[field] = "wrong-version"
            with self.assertRaisesRegex(ValueError, "versions differ"):
                selected_queries(self.pool, edited, 20)
        edited = deepcopy(self.selection)
        edited["selections"]["20"][0]["expected_edge_ids"] = [999]
        with self.assertRaisesRegex(ValueError, "path/endpoints"):
            selected_queries(self.pool, edited, 20)
        edited = deepcopy(self.selection)
        edited["selections"]["20"].append(edited["selections"]["20"][0])
        with self.assertRaisesRegex(ValueError, "duplicate"):
            selected_queries(self.pool, edited, 20)
        directory = self.save_plan(self.plan())
        content = json.loads((directory / "plan.json").read_text())
        content["requests"][0]["actor_input"]["seconds"] = 0
        (directory / "plan.json").write_text(json.dumps(content))
        with self.assertRaisesRegex(ValueError, "content/version"):
            load_plan(directory)

    def test_success_keeps_actual_geometry_and_availability_without_fabricating_edge_matches(self):
        plan = self.plan()
        directory = self.save_plan(plan)
        output, metadata, attempt = self.capture(plan, directory)
        self.journal(directory, [attempt])
        original = output.read_bytes()
        report = normalize_batch(directory)
        first = report["attempts"][0]
        self.assertEqual(first["status"], "SUCCEEDED")
        self.assertEqual(first["available_at"], "2026-11-09T09:02:00+00:00")
        self.assertEqual(first["reported_usage_usd"], "0.001")
        self.assertEqual(first["charged_event_counts"], metadata["charged_event_counts"])
        self.assertIsNone(first["source_observed_at"])
        self.assertIsNone(first["actual_graph_edge_ids"])
        self.assertEqual(report["returned_interval_count"], 1)
        self.assertEqual(report["confirmed_graph_edge_count"], 0)
        feature = json.loads((directory / "normalized/intervals.geojson").read_text())["features"][0]
        self.assertEqual(feature["properties"]["raw_speed_level"], 4)
        self.assertIsNone(feature["properties"]["edge_id"])
        self.assertEqual(feature["properties"]["direction"], "unverified")
        self.assertEqual(output.read_bytes(), original)
        self.assertEqual(report["reserved_tile_units"], plan["planned_tile_units"])

    def test_missing_failed_and_uncertain_captures_never_become_free_flow(self):
        plan = self.plan(radius=0)
        directory = self.save_plan(plan)
        _, _, failed = self.capture(plan, directory, status="FAILED")
        self.journal(directory, [failed])
        report = normalize_batch(directory)
        self.assertEqual(report["returned_interval_count"], 0)
        self.assertEqual(report["attempts"][0]["status"], "ERROR_OR_UNCERTAIN")
        self.assertEqual(report["attempts"][1]["status"], "NOT_ATTEMPTED")
        self.assertEqual(report["reserved_cap_usd"], plan["sum_requested_run_caps_usd"])
        self.assertEqual(report["known_reported_usage_usd"], "0.001")
        failed["status"] = "ERROR_OR_UNCERTAIN"
        Path(failed["output"]).with_suffix(".metadata.json").unlink()
        self.journal(directory, [failed])
        report = normalize_batch(directory)
        self.assertEqual(report["attempted_requests_without_usage"], 1)
        self.assertEqual(report["returned_interval_count"], 0)

    def test_weekly_mode_wrong_request_wrong_city_and_bad_availability_are_rejected(self):
        plan = self.plan()
        directory = self.save_plan(plan)
        for change in ("weekly", "input", "wrong_city", "availability", "cap_exceeded"):
            with self.subTest(change=change):
                output, metadata, attempt = self.capture(plan, directory, wrong_place=change == "wrong_city")
                if change == "weekly":
                    raw = json.loads(output.read_text())
                    raw[0]["metadata"]["seconds_in_week"] = 0
                    output.write_text(json.dumps(raw))
                if change == "input":
                    metadata["input"] = {**metadata["input"], "lat": "34.9"}
                if change == "availability":
                    metadata["response_received_at"] = "2026-11-09T08:00:00Z"
                if change == "cap_exceeded":
                    metadata["reported_usage_usd"] = 100
                output.with_suffix(".metadata.json").write_text(json.dumps(metadata))
                self.journal(directory, [attempt])
                report = normalize_batch(directory)
                self.assertEqual(report["attempts"][0]["status"], "REJECTED_CAPTURE")
                self.assertEqual(report["returned_interval_count"], 0)

    def test_empty_and_conflicting_output_remain_no_observation_and_are_diagnosed(self):
        plan = self.plan()
        directory = self.save_plan(plan)
        output, _, attempt = self.capture(plan, directory)
        self.journal(directory, [attempt])
        raw = json.loads(output.read_text())
        second = deepcopy(raw[0]["features"][0])
        second["properties"]["speed_level"] = 1
        raw[0]["features"].append(second)
        output.write_text(json.dumps(raw))
        report = normalize_batch(directory)
        self.assertEqual(report["returned_interval_count"], 0)
        self.assertEqual(report["attempts"][0]["status"], "SUCCEEDED_EMPTY")
        self.assertEqual(report["attempts"][0]["normalization"]["conflicting_intervals"], 1)
        output.write_text("[]")
        report = normalize_batch(directory)
        self.assertEqual(report["attempts"][0]["status"], "SUCCEEDED_EMPTY")

    def test_mixed_wrong_city_geometry_is_filtered_and_reservation_edits_rejected(self):
        plan = self.plan()
        directory = self.save_plan(plan)
        output, _, attempt = self.capture(plan, directory)
        self.journal(directory, [attempt])
        raw = json.loads(output.read_text())
        extra = deepcopy(raw[0]["features"][0])
        extra["geometry"]["coordinates"] = [[-73.9, 40.7], [-73.8, 40.7]]
        raw[0]["features"].append(extra)
        output.write_text(json.dumps(raw))
        report = normalize_batch(directory)
        self.assertEqual(report["returned_interval_count"], 1)
        self.assertEqual(report["attempts"][0]["normalization"]["outside_context_intervals"], 1)
        journal = json.loads((directory / "execution.json").read_text())
        journal["reserved_tile_units"] += 1
        (directory / "execution.json").write_text(json.dumps(journal))
        with self.assertRaisesRegex(ValueError, "reservations disagree"):
            normalize_batch(directory)

    def test_shared_executor_fixture_exercises_saved_plan_resume_and_actual_adapter(self):
        plan = self.plan(radius=0)
        directory = self.save_plan(plan)
        captures = self.root / "captures"
        counter = [0]
        def provider(actor, payload, output, token, cap, timeout):
            i = counter[0]
            counter[0] += 1
            source, metadata, _ = self.capture(plan, directory, i)
            output.parent.mkdir(exist_ok=True)
            output.write_bytes(source.read_bytes())
            output.with_suffix(".metadata.json").write_text(json.dumps(metadata))
            return metadata
        with patch("traffic_sensing.collect_region.run_dataset", side_effect=provider) as run, \
             patch("traffic_sensing.collect_region.publish_latest", return_value={"features": []}), \
             redirect_stdout(StringIO()):
            journal = execute_plan(plan, directory, captures, "not-a-real-token")
        self.assertEqual(journal["status"], "COMPLETED")
        self.assertEqual(run.call_count, plan["request_count"])
        saved, journal, _, audits = load_resume(directory)
        self.assertEqual(saved, plan)
        self.assertEqual(len(audits), plan["request_count"])
        report = normalize_batch(directory)
        self.assertEqual(report["returned_interval_count"], plan["request_count"])
        self.assertEqual(report["attempted_requests_without_usage"], 0)
        self.assertNotIn("not-a-real-token", (directory / "normalized/acquisitions.json").read_text())

    def test_cli_previews_and_normalizes_without_calling_provider_or_overwriting_batches(self):
        selection = self.root / "selected.json"
        selection.write_text(json.dumps(self.selection))
        directory = self.root / "cli"
        command = [sys.executable, "-m", "traffic_sensing.route_acquisition", "--selection", str(selection),
            "--candidates", str(self.pool_dir / "candidates.json"), "--graph", str(self.graph_path),
            "--region", str(self.region_path), "--max-total-charge-usd", ".1", "--output", str(directory)]
        run = subprocess.run(command, capture_output=True, text=True)
        self.assertEqual(run.returncode, 0, run.stderr)
        self.assertIn("Dry run only", run.stdout)
        self.assertFalse((directory / "execution.json").exists())
        repeat = subprocess.run(command, capture_output=True, text=True)
        self.assertNotEqual(repeat.returncode, 0)
        normalized = subprocess.run([sys.executable, "-m", "traffic_sensing.route_acquisition",
            "--normalize-batch", str(directory)], capture_output=True, text=True)
        self.assertEqual(normalized.returncode, 0, normalized.stderr)
        report = json.loads((directory / "normalized/acquisitions.json").read_text())
        self.assertEqual(report["execution_status"], "NOT_EXECUTED")
        self.assertTrue(all(row["status"] == "NOT_ATTEMPTED" for row in report["attempts"]))


if __name__ == "__main__":
    unittest.main()
