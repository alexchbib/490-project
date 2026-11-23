import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import networkx as nx

from traffic_sensing.audit_graph import audit_network, export_audit
from traffic_sensing.road_graph import load_road_graph, routing_view


def fixture_graph():
    graph = nx.MultiDiGraph(crs="EPSG:4326")
    points = {0: (35.5, 33.9), 1: (35.501, 33.9), 2: (35.502, 33.9),
              3: (35.6, 34.), 4: (35.601, 34.), 5: (35.602, 34.)}
    for node, (lon, lat) in points.items():
        graph.add_node(node, x=str(lon), y=str(lat))
    for edge_id, (u, v, key) in enumerate([(0, 1, 0), (0, 1, 7), (1, 0, 0), (1, 1, 4), (3, 4, 0)]):
        a, b = points[u], points[v]
        geometry = (f"LINESTRING ({a[0]} {a[1]}, {a[0] + .00005} {a[1] + .00005}, {b[0]} {b[1]})"
                    if u == v else f"LINESTRING ({a[0]} {a[1]}, {b[0]} {b[1]})")
        graph.add_edge(u, v, key=key, edge_id=str(edge_id), u=str(u), v=str(v), length_m="100",
            free_flow_speed_kph="20", free_flow_time_sec="18", geometry=geometry,
            highway="residential", is_bridge="False", is_tunnel="False")
    return graph


def fixture_region():
    return {"type": "FeatureCollection", "features": [
        {"type": "Feature", "properties": {"role": "monitoring_extent"}, "geometry": {
            "type": "Polygon", "coordinates": [[[35.49, 33.89], [35.51, 33.89],
                [35.51, 33.91], [35.49, 33.91], [35.49, 33.89]]]}},
        {"type": "Feature", "id": "near", "properties": {"role": "landmark"},
         "geometry": {"type": "Point", "coordinates": [35.5, 33.9]}},
        {"type": "Feature", "id": "far-north", "properties": {"role": "landmark"},
         "geometry": {"type": "Point", "coordinates": [35.5, 34.1]}}]}


class RoadGraphTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.path = Path(self.directory.name) / "roads.graphml"
        nx.write_graphml(fixture_graph(), self.path)

    def test_loader_preserves_parallel_roads_loops_isolates_and_directions(self):
        network = load_road_graph(self.path)
        graph = network.graph
        self.assertTrue(graph.is_directed())
        self.assertTrue(graph.is_multigraph())
        self.assertEqual((graph.number_of_nodes(), graph.number_of_edges()), (6, 5))
        self.assertEqual(set(graph[0][1]), {0, 7})
        self.assertTrue(graph.has_edge(1, 1, 4))
        self.assertTrue(graph.has_edge(3, 4))
        self.assertFalse(graph.has_edge(4, 3))
        self.assertFalse(graph.edges[0, 1, 0]["is_bridge"])  # bool("False") would be wrong.
        self.assertEqual(graph.edges[0, 1, 0]["free_flow_time_sec"], 18.)
        with self.assertRaises(nx.NetworkXError):
            graph.remove_node(0)

    def test_routing_core_does_not_remove_any_monitoring_target(self):
        network = load_road_graph(self.path)
        core = routing_view(network, largest_strong_component=True)
        self.assertEqual(set(core.nodes), {0, 1})
        self.assertEqual(network.graph.number_of_edges(), 5)
        self.assertEqual(network.graph.number_of_nodes(), 6)
        report, rows = audit_network(network, fixture_region())
        self.assertEqual(report["self_loop_edges"], 1)
        self.assertEqual(report["parallel_endpoint_pairs"], 1)
        self.assertEqual(report["additional_parallel_edges"], 1)
        self.assertEqual(report["isolated_nodes"], 2)
        self.assertEqual(report["target_intersecting_edges"], 4)
        self.assertEqual(report["fully_outside_target_edges"], 1)
        self.assertEqual(report["edges_outside_largest_routing_component"], 1)
        self.assertEqual(len(rows), 5)
        self.assertEqual(report["preservation"]["edges_removed_by_loader"], 0)
        self.assertIsNone(report["preservation"]["upstream_removed_edges"])
        self.assertFalse(report["landmarks"][1]["nearby_node_within_radius"])

    def test_graph_hash_and_reference_guard_detect_rebuilds_reusing_ids(self):
        first = load_road_graph(self.path)
        self.assertEqual(first.graph_version, load_road_graph(self.path).graph_version)
        self.assertEqual(first.edge_location(first.graph_version, 1), (0, 1, 7))
        graph = fixture_graph()
        graph.edges[0, 1, 7]["length_m"] = "101"
        nx.write_graphml(graph, self.path)
        second = load_road_graph(self.path)
        self.assertNotEqual(first.graph_version, second.graph_version)
        with self.assertRaisesRegex(ValueError, "version mismatch"):
            load_road_graph(self.path, expected_version=first.graph_version)
        with self.assertRaisesRegex(ValueError, "version mismatch"):
            second.edge_location(first.graph_version, 1)

    def test_invalid_identity_units_geometry_and_topology_fail_before_export(self):
        for field, value in [("edge_id", "1"), ("edge_id", "-1"), ("length_m", "nan"),
                             ("length_m", "0"), ("geometry", "POINT (35.5 33.9)"),
                             ("geometry", "not WKT"), ("v", "999"), ("is_bridge", "maybe")]:
            with self.subTest(field=field, value=value):
                graph = fixture_graph()
                graph.edges[0, 1, 0][field] = value
                nx.write_graphml(graph, self.path)
                with self.assertRaises(ValueError):
                    load_road_graph(self.path)
        graph = fixture_graph()
        graph.graph["crs"] = "EPSG:32636"
        nx.write_graphml(graph, self.path)
        with self.assertRaisesRegex(ValueError, "EPSG:4326"):
            load_road_graph(self.path)
        nx.write_graphml(nx.Graph(graph), self.path)
        with self.assertRaisesRegex(ValueError, "directed"):
            load_road_graph(self.path)

    def test_export_keeps_outside_roads_and_never_invents_traffic(self):
        network = load_road_graph(self.path)
        region = fixture_region()
        report, rows = audit_network(network, region)
        directory = Path(self.directory.name) / "audit"
        export_audit(network, region, report, rows, directory, plot=False)
        exported = json.loads((directory / "roads.geojson").read_text())
        self.assertEqual(len(exported["features"]), 5)
        self.assertEqual(len({f["id"] for f in exported["features"]}), 5)
        self.assertTrue(all(f["properties"]["traffic_category"] is None for f in exported["features"]))
        manifest = json.loads((directory / "manifest.json").read_text())
        self.assertEqual(manifest["graph_version"], network.graph_version)
        self.assertEqual(manifest["edge_reference_fields"], ["graph_version", "edge_id"])

    def test_offline_cli_leaves_its_source_unchanged_and_reports_boundary_gap(self):
        region = Path(self.directory.name) / "region.geojson"
        region.write_text(json.dumps(fixture_region()))
        original = self.path.read_bytes()
        directory = Path(self.directory.name) / "cli"
        run = subprocess.run([sys.executable, "-m", "traffic_sensing.audit_graph", "--graph", str(self.path),
            "--region", str(region), "--output", str(directory), "--no-plot"], capture_output=True, text=True)
        self.assertEqual(run.returncode, 0, run.stderr)
        self.assertEqual(self.path.read_bytes(), original)
        report = json.loads((directory / "report.json").read_text())
        self.assertEqual(report["network_requests"], 0)
        self.assertTrue(any("far-north" in warning for warning in report["warnings"]))
        with self.assertRaisesRegex(ValueError, "positive"):
            audit_network(load_road_graph(self.path), fixture_region(), landmark_radius_m=float("nan"))


if __name__ == "__main__":
    unittest.main()
