import csv
import json
from pathlib import Path
import tempfile
import unittest

import networkx as nx
from shapely.geometry import LineString

from traffic_sensing.map_matching import GeometryMatcher, LocalMetres, SectionMatcher, union_length
from traffic_sensing.match_traffic import REVIEW_FIELDS, apply_reviews, export_matches, match_records, summarize
from traffic_sensing.monitoring_graph import network_from_cache, export_osmnx_snapshots, write_snapshots
from traffic_sensing.road_graph import load_road_graph, routing_view
from traffic_sensing.route_candidates import routing_projection
from traffic_sensing.review_map import build_review
from test_road_graph import fixture_region


class MonitoringSectionsTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.metric = LocalMetres(35.5, 33.9)

    def payload(self):
        coords = {1: (0, 0), 2: (50, 4), 3: (100, 0), 4: (50, -50), 5: (50, 50),
                  6: (200, 0), 7: (220, 0), 8: (300, 0), 9: (320, 0)}
        nodes = [{"type": "node", "id": n, "lon": self.metric.lonlat(p)[0], "lat": self.metric.lonlat(p)[1]}
                 for n, p in coords.items()]
        ways = [{"type": "way", "id": w, "nodes": chain, "tags": {"highway": "tertiary", **tags}}
            for w, chain, tags in [(10, [1, 2, 3], {}), (11, [1, 3], {}),
                (12, [4, 5], {"bridge": "yes", "layer": "1"}),
                (13, [6, 7], {"oneway": "-1"}), (14, [8, 9], {"oneway": "alternating"})]]
        return {"elements": nodes + ways}

    def build(self, payload=None):
        graph, sections, source = network_from_cache(payload or self.payload())
        output = self.root / "snapshot"
        report = write_snapshots(graph, sections, output, source)
        return load_road_graph(output / "monitoring.graphml"), report, output

    def record(self, points, identifier="a", level=2):
        return {"record_id": identifier, "geometry": {"type": "LineString", "coordinates": [self.metric.lonlat(p) for p in points]},
            "interval_id": "interval", "run_id": "fixture-run", "source": "fixture", "raw_speed_level": level,
            "collection_started_at": "2026-11-17T07:00:00+00:00", "available_at": "2026-11-17T07:01:00+00:00",
            "source_observed_at": None, "direction": "unverified", "source_payload_sha256": "fixture-hash"}

    def review(self, version, rows, section_id, evidence="Original source aligns to the curved road, distinct from the parallel road"):
        path = self.root / "reviews.csv"
        with path.open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=REVIEW_FIELDS)
            w.writeheader()
            for row in rows:
                w.writerow({"match_version": version, "segment_id": row["segment_id"], "decision": "accept",
                    "section_id": section_id, "reviewer": "fixture reviewer", "match_evidence": evidence})
        return path

    def test_original_geometry_parallel_roads_components_and_source_ids_survive(self):
        network, report, output = self.build()
        self.assertEqual(report["road_sections"], 5)
        self.assertEqual(report["monitoring_directed_edges"], 9)
        self.assertEqual(report["weak_components"], 4)
        self.assertEqual(report["intermediate_shape_nodes_in_geometry"], 1)
        self.assertNotIn(2, network.graph)  # A shape vertex stays in geometry, not as an isolated junction.
        attrs = network.graph.edges[network.edge_index[0]]
        self.assertEqual(list(attrs["geometry"].coords), [tuple(self.metric.lonlat(p)) for p in [(0, 0), (50, 4), (100, 0)]])
        self.assertEqual(json.loads(attrs["source_node_ids"]), [1, 2, 3])
        self.assertEqual(json.loads(attrs["osm_way_ids"]), [10])
        self.assertNotEqual(attrs["section_id"], network.graph.edges[network.edge_index[2]]["section_id"])
        self.assertFalse(network.graph.has_edge(1, 4))  # A grade-separated coordinate crossing is not a junction.
        with self.assertRaisesRegex(ValueError, "Output exists"):
            graph, sections, source = network_from_cache(self.payload())
            write_snapshots(graph, sections, output, source)

    def test_directed_routing_retains_reverse_oneway_and_excludes_dynamic_access(self):
        network, report, output = self.build()
        routing = load_road_graph(output / "routing.graphml")
        self.assertTrue(routing.graph.has_edge(7, 6))
        self.assertFalse(routing.graph.has_edge(6, 7))
        self.assertFalse(routing.graph.has_edge(8, 9))
        self.assertTrue(network.graph.has_edge(8, 9))  # Retained as monitoring geometry.
        self.assertFalse(routing_view(network).has_edge(8, 9))
        self.assertFalse(routing_projection(network, "length_m").has_edge(8, 9))
        self.assertNotEqual(report["monitoring_graph_version"], report["routing_graph_version"])

    def test_shared_osm_node_splits_sections_without_moving_shape(self):
        payload = self.payload()
        payload["elements"].append({"type": "way", "id": 15, "nodes": [2, 5], "tags": {"highway": "residential"}})
        graph, sections, _ = network_from_cache(payload)
        self.assertIn(2, graph)
        curved_parts = [s for s in sections if s["osm_way_ids"] == [10]]
        self.assertEqual(len(curved_parts), 2)
        self.assertEqual([s["source_node_ids"] for s in curved_parts], [[1, 2], [2, 3]])
        self.assertEqual([tuple(p) for s in curved_parts for p in s["geometry"].coords][1], tuple(self.metric.lonlat((50, 4))))

    def test_missing_node_refuses_a_fabricated_connecting_road(self):
        payload = self.payload()
        payload["elements"] = [e for e in payload["elements"] if not(e["type"] == "node" and e["id"] == 2)]
        with self.assertRaisesRegex(ValueError, "Incomplete OSM way"):
            network_from_cache(payload)

    def test_opposing_arcs_share_one_section_but_distinct_parallel_roads_stay_ambiguous(self):
        network, _, _ = self.build()
        matcher = SectionMatcher(network)
        forward = self.record([(20, 1.6), (40, 3.2)])
        _, rows, _ = match_records(matcher, [forward])
        self.assertTrue(all(r["spatial_status"] == "ambiguous_sections" for r in rows))
        for row in rows:
            self.assertEqual(len(row["candidates"]), 2)  # Two roads, not four directed arcs.
            self.assertTrue(all(len(c["member_edge_ids"]) == 2 for c in row["candidates"]))
            self.assertEqual(row["direction"], "unspecified")
            self.assertFalse(row["usable_directed_observation"])
        reverse = self.record([(40, 3.2), (20, 1.6)])
        _, reversed_rows, _ = match_records(matcher, [reverse])
        self.assertEqual({c["section_id"] for c in rows[0]["candidates"]},
                         {c["section_id"] for c in reversed_rows[0]["candidates"]})
        directed_version, _, _ = match_records(GeometryMatcher(network), [forward])
        section_version, _, _ = match_records(matcher, [forward])
        self.assertNotEqual(directed_version, section_version)

    def test_section_accept_requires_spatial_evidence_and_never_emits_directed_labels(self):
        network, _, _ = self.build()
        matcher = SectionMatcher(network)
        version, rows, rejected = match_records(matcher, [self.record([(20, 1.6), (40, 3.2)])])
        with self.assertRaisesRegex(ValueError, "spatial match evidence"):
            apply_reviews(rows, version, self.review(version, rows, 0, evidence=""))
        with self.assertRaisesRegex(ValueError, "eligible spatial candidate"):
            apply_reviews(rows, version, self.review(version, rows, 999))
        reviewed = apply_reviews(rows, version, self.review(version, rows, 0))
        self.assertTrue(all(r["usable_section_observation"] and not r["usable_directed_observation"] and r["edge_id"] is None for r in reviewed))
        report = summarize(network, fixture_region(), matcher.settings, version, reviewed, rejected, {})
        output = self.root / "matched"
        export_matches(network, fixture_region(), matcher, report, reviewed, output, plot=False)
        self.assertEqual(json.loads((output / "directed_observations.json").read_text())["observations"], [])
        observations = json.loads((output / "section_observations.json").read_text())["observations"]
        self.assertTrue(observations)
        self.assertTrue(all(o["direction"] == "unspecified" and "edge_id" not in o for o in observations))
        self.assertLess(union_length([(o["section_start_m"], o["section_end_m"]) for o in observations]), 21)
        map_output = self.root / "review-map"
        build_review(output, map_output, graph=network.source_path)
        map_data = json.loads((map_output / "data.json").read_text())
        self.assertEqual(map_data["summary"]["observation_unit"], "road_section")
        self.assertTrue(all(r["properties"]["topology_orientation"] == "not_applicable_undirected_section" for r in map_data["roads"]))

    def test_simultaneous_conflicting_section_categories_are_withheld(self):
        network, _, _ = self.build()
        matcher = SectionMatcher(network)
        version, rows, _ = match_records(matcher, [self.record([(20, 1.6), (40, 3.2)], "a", 1),
                                                  self.record([(20, 1.6), (40, 3.2)], "b", 4)])
        reviewed = apply_reviews(rows, version, self.review(version, rows, 0))
        self.assertTrue(all(r["review_status"] == "conflicting_categories" and not r["usable_section_observation"] for r in reviewed))

    def test_osmnx_adapter_pairs_only_exact_opposing_arcs_and_retains_loops(self):
        graph = nx.MultiDiGraph(crs="EPSG:4326")
        a, b = self.metric.lonlat((0, 0)), self.metric.lonlat((100, 0))
        graph.add_node(1, x=a[0], y=a[1]); graph.add_node(3, x=b[0], y=b[1])
        shape = LineString([a, self.metric.lonlat((50, 4)), b])
        for u, v, geom in [(1, 3, shape), (3, 1, LineString(list(shape.coords)[::-1])), (1, 3, shape)]:
            graph.add_edge(u, v, osmid=10, highway="tertiary", geometry=geom, oneway=False)
        graph.add_edge(1, 1, osmid=11, highway="residential", oneway=True,
                       geometry=LineString([a, self.metric.lonlat((0, 10)), self.metric.lonlat((10, 10)), a]))
        report = export_osmnx_snapshots(graph, self.root / "osmnx")
        self.assertEqual(report["monitoring_directed_edges"], 4)
        self.assertEqual(report["road_sections"], 3)
        self.assertEqual(report["self_loop_edges"], 1)
        self.assertEqual(graph.number_of_edges(), 4)


if __name__ == "__main__":
    unittest.main()
