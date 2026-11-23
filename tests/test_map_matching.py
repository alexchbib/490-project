from copy import deepcopy
import csv
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import networkx as nx

from test_road_graph import fixture_region
from traffic_sensing.map_matching import GeometryMatcher, LocalMetres, MatchSettings, union_length
from traffic_sensing.match_traffic import (REVIEW_FIELDS, apply_reviews, capture_features, export_matches,
    load_records, match_records, summarize)
from traffic_sensing.road_graph import load_road_graph


class MapMatchingTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.metric = LocalMetres(35.5, 33.9)
        self.path = self.root / "graph.graphml"
        self.region = fixture_region()
        self.region_path = self.root / "region.geojson"
        self.region_path.write_text(json.dumps(self.region))

    def network(self, edges=None, reverse_geometry=False):
        points = {0: (0, 0), 1: (100, 0), 2: (200, 0), 3: (50, -50), 4: (50, 50)}
        graph = nx.MultiDiGraph(crs="EPSG:4326")
        for node, point in points.items():
            lon, lat = self.metric.lonlat(point)
            graph.add_node(node, x=lon, y=lat)
        if edges is None:
            edges = [(0, 1), (1, 0), (1, 2), (3, 4)]
        for edge_id, (u, v) in enumerate(edges):
            coordinates = [points[u], points[v]]
            if u == v:
                coordinates = [points[u], (10, 10), (20, 0), points[u]]
            if reverse_geometry:
                coordinates.reverse()
            coordinates = [self.metric.lonlat(point) for point in coordinates]
            wkt = "LINESTRING (" + ", ".join(f"{x} {y}" for x, y in coordinates) + ")"
            graph.add_edge(u, v, edge_id=edge_id, length_m=100, free_flow_time_sec=10, geometry=wkt)
        nx.write_graphml(graph, self.path)
        return load_road_graph(self.path)

    def geometry(self, points):
        return {"type": "LineString", "coordinates": [self.metric.lonlat(point) for point in points]}

    def record(self, points, identifier="first", level=4):
        return {"record_id": identifier, "geometry": self.geometry(points), "interval_id": "fixture-interval",
            "run_id": "fixture-run", "source": "research-fixture", "raw_speed_level": level,
            "collection_started_at": "2026-11-09T09:00:00+00:00", "available_at": "2026-11-09T09:02:00+00:00",
            "source_observed_at": None, "direction": "unverified"}

    def review(self, version, segments, edge_id=0, decision="accept", evidence="Synthetic fixture independently defines forward traffic"):
        path = self.root / "reviews.csv"
        with path.open("w", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=REVIEW_FIELDS)
            writer.writeheader()
            for row in segments:
                writer.writerow({"match_version": version, "segment_id": row["segment_id"], "decision": decision,
                    "edge_id": edge_id, "reviewer": "fixture-reviewer", "direction_evidence": evidence})
        return path

    def test_opposing_flows_remain_direction_ambiguous_regardless_of_coordinate_order(self):
        matcher = GeometryMatcher(self.network(edges=[(0, 1), (1, 0)]))
        forward = matcher.match(self.geometry([(20, 0), (80, 0)]))
        backward = matcher.match(self.geometry([(80, 0), (20, 0)]))
        for row in forward + backward:
            self.assertEqual(row["spatial_status"], "ambiguous_direction")
            self.assertEqual(set(row["near_candidate_edge_ids"]), {0, 1})
            self.assertIsNone(row["edge_id"])
            self.assertFalse(row["usable_directed_observation"])

    def test_single_candidate_still_requires_direction_evidence(self):
        matcher = GeometryMatcher(self.network(edges=[(0, 1)]))
        rows = matcher.match(self.geometry([(20, 0), (80, 0)]))
        self.assertTrue(all(row["spatial_status"] == "spatial_candidate_direction_unverified" for row in rows))
        self.assertTrue(all(not row["usable_directed_observation"] for row in rows))

    def test_parallel_edges_are_preserved_and_crossing_roads_fail_alignment(self):
        parallel = GeometryMatcher(self.network(edges=[(0, 1), (0, 1)]))
        rows = parallel.match(self.geometry([(30, 0), (70, 0)]))
        self.assertTrue(all(row["spatial_status"] == "ambiguous_parallel_edges" for row in rows))
        matcher = GeometryMatcher(self.network())
        rows = matcher.match(self.geometry([(30, 0), (70, 0)]))
        self.assertTrue(all(3 not in [c["edge_id"] for c in row["candidates"]] for row in rows))
        self.assertTrue(all({c["edge_id"] for c in row["candidates"]} == {0, 1} for row in rows))

    def test_spanning_intervals_split_across_edges_and_partial_ranges_stay_partial(self):
        matcher = GeometryMatcher(self.network(edges=[(0, 1), (1, 2)]))
        rows = matcher.match(self.geometry([(40, 0), (160, 0)]))
        self.assertEqual(set(c["edge_id"] for row in rows for c in row["candidates"]), {0, 1})
        self.assertAlmostEqual(sum(row["source_length_m"] for row in rows), 120, places=3)
        partial = matcher.match(self.geometry([(35, 0), (65, 0)]))
        ranges = [(row["candidates"][0]["edge_start_m"], row["candidates"][0]["edge_end_m"]) for row in partial]
        self.assertAlmostEqual(union_length(ranges), 30, places=3)
        self.assertGreater(min(start for start, _ in ranges), 34.9)
        self.assertLess(max(end for _, end in ranges), 65.1)

    def test_reversed_graph_geometry_is_diagnosed_and_loops_cannot_be_accepted(self):
        matcher = GeometryMatcher(self.network(edges=[(0, 1)], reverse_geometry=True))
        rows = matcher.match(self.geometry([(20, 0), (40, 0)]))
        self.assertEqual(rows[0]["candidates"][0]["topology_orientation"], "reversed_to_u_to_v")
        self.assertAlmostEqual(rows[0]["candidates"][0]["edge_start_m"], 20, places=3)
        loop = GeometryMatcher(self.network(edges=[(0, 0)]))
        version, rows, _ = match_records(loop, [self.record([(2, 2), (8, 8)])])
        self.assertEqual(rows[0]["candidates"][0]["topology_orientation"], "topology_orientation_unverified")
        with self.assertRaisesRegex(ValueError, "eligible candidate"):
            apply_reviews(rows, version, self.review(version, rows))

    def test_wrong_city_and_invalid_parts_reject_whole_observation(self):
        matcher = GeometryMatcher(self.network())
        invalid = self.record([(20, 0), (40, 0)])
        invalid["geometry"] = {"type": "MultiLineString", "coordinates": [invalid["geometry"]["coordinates"],
            [[-73.9, 40.7], [-73.8, 40.7]]]}
        _, rows, rejected = match_records(matcher, [invalid])
        self.assertEqual(rows, [])
        self.assertIn("100 km", rejected[0]["reason"])
        for geometry in [self.geometry([(0, 0), (0, 0)]), {"type": "Point", "coordinates": [35.5, 33.9]}]:
            with self.assertRaises(ValueError):
                matcher.match(geometry)

    def test_review_is_version_bound_and_cannot_invent_edge_or_direction(self):
        matcher = GeometryMatcher(self.network())
        version, rows, _ = match_records(matcher, [self.record([(20, 0), (40, 0)])])
        original = deepcopy(rows)
        with self.assertRaisesRegex(ValueError, "version differs"):
            apply_reviews(rows, version, self.review("old-version", rows))
        with self.assertRaisesRegex(ValueError, "eligible candidate"):
            apply_reviews(rows, version, self.review(version, rows, edge_id=999))
        with self.assertRaisesRegex(ValueError, "traffic-direction evidence"):
            apply_reviews(rows, version, self.review(version, rows, evidence=""))
        self.assertEqual(rows, original)
        accepted = apply_reviews(rows, version, self.review(version, rows))
        self.assertTrue(all(row["edge_id"] == 0 and row["usable_directed_observation"] for row in accepted))
        rejected = apply_reviews(rows, version, self.review(version, rows, decision="reject"))
        self.assertTrue(all(not row["usable_directed_observation"] and row["review_status"] == "reject" for row in rejected))
        uncertain = apply_reviews(rows, version, self.review(version, rows, decision="uncertain"))
        self.assertTrue(all(not row["usable_directed_observation"] and row["review_status"] == "uncertain" for row in uncertain))
        changed, _, _ = match_records(GeometryMatcher(matcher.network, MatchSettings(distance_m=10)), [self.record([(20, 0), (40, 0)])])
        self.assertNotEqual(version, changed)

    def test_conflicting_simultaneous_reviewed_categories_are_withheld(self):
        matcher = GeometryMatcher(self.network())
        version, rows, _ = match_records(matcher, [self.record([(20, 0), (50, 0)], "a", 4),
                                                   self.record([(20, 0), (50, 0)], "b", 1)])
        reviewed = apply_reviews(rows, version, self.review(version, rows))
        self.assertTrue(all(not row["usable_directed_observation"] for row in reviewed))
        self.assertTrue(all(row["review_status"] == "conflicting_categories" for row in reviewed))

    def capture(self, status="SUCCEEDED"):
        path = self.root / "traffic.json"
        geometry = self.geometry([(20, 0), (80, 0)])
        metadata = {"actor": "romy~google-maps-traffic-scraper", "input": {
            "lat": "33.9", "lon": "35.5", "zoom": 16, "radius": 0, "seconds": -1}, "status": status,
            "run_id": "fixture-run", "max_charge_usd": .1, "reported_usage_usd": .001,
            "request_started_at": "2026-11-09T09:00:00Z", "response_received_at": "2026-11-09T09:02:00Z"}
        path.write_text(json.dumps([{"type": "FeatureCollection", "metadata": {"tiles_fetched": 1},
            "features": [{"type": "Feature", "geometry": geometry, "properties": {"speed_level": 4}}]}]))
        path.with_suffix(".metadata.json").write_text(json.dumps(metadata))
        return path

    def test_real_capture_contract_keeps_times_categories_and_deduplicates_exact_imports(self):
        network = self.network()
        path = self.capture()
        features, _ = capture_features(path)
        self.assertEqual(features[0]["properties"]["raw_speed_level"], 4)
        records, report = load_records(network, [path, path])
        self.assertEqual(len(records), 1)
        self.assertEqual(report["duplicate_observations_removed"], 1)
        self.assertEqual(records[0]["available_at"], "2026-11-09T09:02:00+00:00")
        self.assertEqual(records[0]["direction"], "unverified")
        self.capture(status="FAILED")
        records, report = load_records(network, [path])
        self.assertEqual(records, [])
        self.assertIn("skipped", report["sources"][0])

    def test_normalized_input_graph_version_must_match(self):
        network = self.network()
        path = self.root / "normalized.geojson"
        path.write_text(json.dumps({"type": "FeatureCollection", "metadata": {"graph_version": "wrong"}, "features": []}))
        with self.assertRaisesRegex(ValueError, "exact graph version"):
            load_records(network, intervals=path)
        path.write_text(json.dumps({"type": "FeatureCollection", "metadata": {"graph_version": network.graph_version}, "features": []}))
        records, _ = load_records(network, intervals=path)
        self.assertEqual(records, [])

    def test_reports_and_cli_keep_full_target_and_default_confirmed_observations_empty(self):
        network = self.network()
        matcher = GeometryMatcher(network)
        records, inputs = load_records(network, [self.capture()])
        version, rows, rejected = match_records(matcher, records)
        report = summarize(network, self.region, matcher.settings, version, rows, rejected, inputs)
        output = self.root / "export"
        export_matches(network, self.region, matcher, report, rows, output, plot=False)
        self.assertEqual(report["fixed_target_directed_edge_count"], len(network.edge_index))
        self.assertEqual(report["confirmed_directed_fragments"], 0)
        self.assertEqual(json.loads((output / "directed_observations.json").read_text())["observations"], [])
        original = self.path.read_bytes()
        command = [sys.executable, "-m", "traffic_sensing.match_traffic", "--capture", str(self.root / "traffic.json"),
            "--graph", str(self.path), "--region", str(self.region_path), "--output", str(self.root / "cli"), "--no-plot"]
        run = subprocess.run(command, capture_output=True, text=True)
        self.assertEqual(run.returncode, 0, run.stderr)
        self.assertIn("No provider requests", run.stdout)
        self.assertEqual(self.path.read_bytes(), original)
        run = subprocess.run(command, capture_output=True, text=True)
        self.assertNotEqual(run.returncode, 0)

    def test_settings_and_overlap_union(self):
        for settings in [MatchSettings(distance_m=0), MatchSettings(angle_degrees=90), MatchSettings(segment_m=-1),
                         MatchSettings(distance_m=float("nan")), MatchSettings(ambiguity_margin_m=30)]:
            with self.assertRaises(ValueError):
                settings.validate()
        self.assertEqual(union_length([(0, 10), (5, 15), (3, 4), (20, 30)]), 25)

    def test_multiline_keeps_parts_separate_and_does_not_invent_a_connecting_road(self):
        matcher = GeometryMatcher(self.network(edges=[(0, 1), (1, 2)]))
        geometry = {"type": "MultiLineString", "coordinates": [
            self.geometry([(10, 0), (20, 0)])["coordinates"], self.geometry([(180, 0), (190, 0)])["coordinates"]]}
        rows = matcher.match(geometry)
        self.assertEqual({row["part_index"] for row in rows}, {0, 1})
        self.assertAlmostEqual(sum(row["source_length_m"] for row in rows), 20., places=3)

    def test_reviewed_export_keeps_fragment_scope_and_source_provenance(self):
        network = self.network()
        matcher = GeometryMatcher(network)
        records, inputs = load_records(network, [self.capture()])
        version, rows, rejected = match_records(matcher, records)
        rows = apply_reviews(rows, version, self.review(version, rows))
        report = summarize(network, self.region, matcher.settings, version, rows, rejected, inputs)
        output = self.root / "reviewed"
        export_matches(network, self.region, matcher, report, rows, output, plot=False)
        observations = json.loads((output / "directed_observations.json").read_text())["observations"]
        self.assertTrue(observations)
        self.assertTrue(all(row["scope"] == "partial_edge_fragment" for row in observations))
        self.assertTrue(all(row["source_payload_sha256"] for row in observations))
        self.assertLess(union_length([(row["edge_start_m"], row["edge_end_m"]) for row in observations]), 61)


if __name__ == "__main__":
    unittest.main()
