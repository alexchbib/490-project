"""Audit the local real road graph and export a static planning map; no HTTP."""
import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
import math
from pathlib import Path

import networkx as nx
from shapely.geometry import Polygon, mapping

from .region import DEFAULT_REGION, load_region
from .road_graph import DEFAULT_GRAPH, GRAPH_SCHEMA_VERSION, haversine_m, load_road_graph


def audit_network(network, region, landmark_radius_m=1000):
    if not math.isfinite(landmark_radius_m) or landmark_radius_m <= 0:
        raise ValueError("Landmark radius must be finite and positive")
    ring = next(f["geometry"]["coordinates"][0] for f in region["features"]
                if f.get("properties", {}).get("role") == "monitoring_extent")
    polygon = Polygon(ring)
    if not polygon.is_valid or polygon.is_empty or polygon.area <= 0:
        raise ValueError("Monitoring polygon must be valid and have positive area")
    graph = network.graph
    components = sorted(nx.strongly_connected_components(graph), key=lambda group: (-len(group), min(group)))
    largest = components[0]
    weak_sizes = sorted((len(c) for c in nx.weakly_connected_components(graph)), reverse=True)
    pairs = Counter((u, v) for u, v, _ in graph.edges(keys=True))
    rows, class_counts, endpoint_outliers = [], defaultdict(lambda: {"edges": 0, "length_m": 0.}), []
    for edge_id, (u, v, key) in sorted(network.edge_index.items()):
        data = graph.edges[u, v, key]
        geometry = data["geometry"]
        in_target = polygon.intersects(geometry)
        within = polygon.covers(geometry)
        in_core = u in largest and v in largest
        start, end = geometry.coords[0], geometry.coords[-1]
        u_point, v_point = (graph.nodes[u]["lon"], graph.nodes[u]["lat"]), (graph.nodes[v]["lon"], graph.nodes[v]["lat"])
        endpoint_gap = max(haversine_m(start, u_point), haversine_m(end, v_point))
        if endpoint_gap > 30:
            endpoint_outliers.append(edge_id)
        rows.append({"edge_id": edge_id, "u": u, "v": v, "key": key,
            "graph_version": network.graph_version, "name": data.get("name", ""),
            "highway": data.get("highway", "unknown"), "length_m": data["length_m"],
            "free_flow_time_sec": data.get("free_flow_time_sec"),
            "in_target": in_target, "crosses_target_boundary": in_target and not within,
            "in_largest_routing_component": in_core})
        count = class_counts[str(data.get("highway", "unknown"))]
        count["edges"] += 1
        count["length_m"] += data["length_m"]
    all_bounds = [graph.edges[network.edge_index[row["edge_id"]]]["geometry"].bounds for row in rows]
    bounds = [min(b[0] for b in all_bounds), min(b[1] for b in all_bounds),
              max(b[2] for b in all_bounds), max(b[3] for b in all_bounds)]
    landmarks = []
    for feature in region["features"]:
        if feature.get("properties", {}).get("role") != "landmark":
            continue
        point = feature["geometry"]["coordinates"]
        nearest, distance = min(((node, haversine_m(point, (data["lon"], data["lat"])))
                                 for node, data in graph.nodes(data=True)), key=lambda item: (item[1], item[0]))
        landmarks.append({"id": feature["id"], "coordinates": point, "nearest_node_id": nearest,
            "nearest_node_distance_m": round(distance, 1),
            "nearby_node_within_radius": distance <= landmark_radius_m,
            "inside_graph_geometry_bounds": bounds[0] <= point[0] <= bounds[2] and bounds[1] <= point[1] <= bounds[3]})
    target_rows = [row for row in rows if row["in_target"]]
    warnings = ["The input is an already-cleaned export. Roads removed upstream cannot be recovered or counted from this snapshot alone.",
                "Static road speeds and free-flow times are assumptions/source attributes, not collected traffic.",
                "Landmark proximity and bounding boxes are diagnostics, not proof of complete road coverage."]
    missing = [item["id"] for item in landmarks if not item["nearby_node_within_radius"]]
    if missing:
        warnings.append("No graph node within the configured landmark radius: " + ", ".join(missing))
    if endpoint_outliers:
        warnings.append("Some geometry endpoints are over 30 m from their directed topology endpoints; inspect before matching traffic.")
    if len(largest) != graph.number_of_nodes():
        warnings.append("Routing through the largest strongly connected component alone would omit other monitoring roads/nodes.")
    region_digest = hashlib.sha256(json.dumps(region, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    report = {"schema_version": GRAPH_SCHEMA_VERSION, "graph_version": network.graph_version,
        "region_version": "region-" + region_digest, "source_sha256": network.source_sha256,
        "source_path": str(network.source_path), "crs": "EPSG:4326", "length_unit": "metres",
        "nodes": graph.number_of_nodes(), "directed_edges": graph.number_of_edges(),
        "graph_geometry_bounds": bounds, "target_bounds": list(polygon.bounds),
        "target_intersecting_edges": len(target_rows),
        "fully_outside_target_edges": len(rows) - len(target_rows),
        "boundary_crossing_edges": sum(row["crosses_target_boundary"] for row in rows),
        "source_directed_edge_length_m": sum(row["length_m"] for row in rows),
        "target_intersecting_edge_full_length_m": sum(row["length_m"] for row in target_rows),
        "length_note": "Directed full-edge lengths; boundary-crossing edges are not clipped and opposing flows count separately.",
        "strong_component_count": len(components), "strong_component_top_sizes": [len(c) for c in components[:10]],
        "weak_component_count": len(weak_sizes), "weak_component_top_sizes": weak_sizes[:10],
        "largest_routing_component_nodes": len(largest),
        "edges_outside_largest_routing_component": sum(not row["in_largest_routing_component"] for row in rows),
        "isolated_nodes": nx.number_of_isolates(graph), "self_loop_edges": nx.number_of_selfloops(graph),
        "parallel_endpoint_pairs": sum(count > 1 for count in pairs.values()),
        "additional_parallel_edges": sum(count - 1 for count in pairs.values()),
        "edges_without_reverse_endpoint_pair": sum(count for (u, v), count in pairs.items() if (v, u) not in pairs),
        "road_classes": dict(sorted(class_counts.items())),
        "geometry_endpoint_gap_over_30m_count": len(endpoint_outliers),
        "geometry_endpoint_gap_over_30m_edge_ids": endpoint_outliers[:100],
        "landmark_radius_m": landmark_radius_m, "landmarks": landmarks,
        "preservation": {"nodes_removed_by_loader": 0, "edges_removed_by_loader": 0,
                         "upstream_removed_edges": None},
        "traffic_observations_joined": False, "network_requests": 0, "warnings": warnings}
    return report, rows


def export_audit(network, region, report, rows, directory, plot=True):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "report.json").write_text(json.dumps(report, indent=2))
    manifest = {"schema_version": GRAPH_SCHEMA_VERSION, "graph_version": network.graph_version,
        "source_path": str(network.source_path), "source_sha256": network.source_sha256,
        "region_version": report["region_version"], "edge_reference_fields": ["graph_version", "edge_id"],
        "report": "report.json", "edges": "edges.csv", "geometry": "roads.geojson",
        "plot": "graph_overview.png" if plot else None}
    (directory / "manifest.json").write_text(json.dumps(manifest, indent=2))
    with (directory / "edges.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    features = []
    for row in rows:
        data = network.graph.edges[network.edge_index[row["edge_id"]]]
        features.append({"type": "Feature", "id": f"{network.graph_version}:{row['edge_id']}",
            "geometry": mapping(data["geometry"]), "properties": {**row,
                "traffic_category": None, "observation_status": "not_linked"}})
    (directory / "roads.geojson").write_text(json.dumps({"type": "FeatureCollection",
        "metadata": {"graph_version": network.graph_version, "traffic_observations_joined": False},
        "features": features}, separators=(",", ":")))
    if plot:
        draw_map(network, region, report, rows, directory / "graph_overview.png")


def draw_map(network, region, report, rows, path):
    import os
    os.environ.setdefault("MPLCONFIGDIR", "/tmp/traffic-sensing-matplotlib")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.collections import LineCollection
    from matplotlib.lines import Line2D

    figure, axis = plt.subplots(figsize=(10, 10))
    colors = {"outside": "#c7cdd1", "target": "#325d88", "non_core": "#e49d3c"}
    groups = defaultdict(list)
    for row in rows:
        category = ("outside" if not row["in_target"] else
                    "target" if row["in_largest_routing_component"] else "non_core")
        data = network.graph.edges[network.edge_index[row["edge_id"]]]
        groups[category].append(list(data["geometry"].coords))
    for category in ("outside", "target", "non_core"):
        axis.add_collection(LineCollection(groups[category], colors=colors[category], linewidths=.35))
    ring = next(f["geometry"]["coordinates"][0] for f in region["features"]
                if f.get("properties", {}).get("role") == "monitoring_extent")
    axis.plot([p[0] for p in ring], [p[1] for p in ring], color="#16a5a5", linestyle="--", linewidth=1.5)
    for index, landmark in enumerate(report["landmarks"]):
        x, y = landmark["coordinates"]
        color = "#25663d" if landmark["nearby_node_within_radius"] else "#a32828"
        axis.scatter([x], [y], color=color, marker="o" if landmark["nearby_node_within_radius"] else "x", s=28, zorder=5)
        axis.annotate(landmark["id"], (x, y), xytext=(6, 6 if index % 2 == 0 else -12),
                      textcoords="offset points", fontsize=8, color=color)
    axis.autoscale()
    axis.set_aspect(1 / math.cos(math.radians(sum(p[1] for p in ring) / len(ring))))
    axis.set(xlabel="Longitude", ylabel="Latitude", title="Frozen Beirut road graph and target extent\nStatic network audit — no traffic conditions shown")
    axis.legend(handles=[Line2D([0], [0], color=colors["target"], label="Target roads in routing core"),
        Line2D([0], [0], color=colors["outside"], label="Source roads outside target"),
        Line2D([0], [0], color=colors["non_core"], label="Target roads outside routing core"),
        Line2D([0], [0], color="#16a5a5", linestyle="--", label="Draft monitoring boundary")], loc="lower right", fontsize=8)
    figure.tight_layout()
    figure.savefig(path, dpi=160)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--graph", type=Path, default=DEFAULT_GRAPH)
    parser.add_argument("--region", type=Path, default=DEFAULT_REGION)
    parser.add_argument("--expected-version", help="Reject a source changed since an earlier manifest")
    parser.add_argument("--landmark-radius-m", type=float, default=1000.)
    parser.add_argument("--output", type=Path, default=Path("outputs/graph_foundation"))
    parser.add_argument("--no-plot", action="store_true")
    args = parser.parse_args()
    try:
        network = load_road_graph(args.graph, args.expected_version)
        region = load_region(args.region)
        report, rows = audit_network(network, region, args.landmark_radius_m)
        export_audit(network, region, report, rows, args.output, not args.no_plot)
    except (ValueError, OSError) as error:
        parser.exit(1, f"Graph audit failed: {error}\n")
    print(f"Loaded {report['nodes']:,} nodes and {report['directed_edges']:,} directed edges; no roads removed by loader.")
    print(f"Target intersects {report['target_intersecting_edges']:,} edges; {report['fully_outside_target_edges']:,} source edges remain outside the target.")
    print(f"Graph version: {network.graph_version}")
    for warning in report["warnings"]:
        print("Note: " + warning)
    print(f"Audit files: {args.output.resolve()}. No network requests or traffic collection.")


if __name__ == "__main__":
    main()
