"""Generate distributed A→B candidates on the frozen real graph. Offline only."""
import argparse
from collections import Counter
import csv
import hashlib
import json
import math
from pathlib import Path

import networkx as nx
from shapely.geometry import Point, Polygon, mapping

from .region import DEFAULT_REGION, load_region
from .road_graph import DEFAULT_GRAPH, haversine_m, load_road_graph

QUERY_SCHEMA_VERSION = 1
PATH_WEIGHTS = ("free_flow_time_sec", "length_m")


def candidate_version(graph_version, region_version, settings, anchors, routes, unreachable):
    value = {"graph_version": graph_version, "region_version": region_version,
             "settings": settings, "anchors": anchors, "routes": routes, "unreachable": unreachable}
    return "route-candidates-" + hashlib.sha256(json.dumps(value, sort_keys=True,
                                                           separators=(",", ":")).encode()).hexdigest()


def target_polygon(region):
    polygon = Polygon(next(feature["geometry"]["coordinates"][0] for feature in region["features"]
                           if feature.get("properties", {}).get("role") == "monitoring_extent"))
    if polygon.is_empty or not polygon.is_valid or polygon.area <= 0:
        raise ValueError("Monitoring polygon must be valid and have positive area")
    return polygon


def choose_anchors(network, region, count=30, min_spacing_m=250., landmark_radius_m=1000.):
    """Landmark seeds followed by deterministic farthest-first junction sampling.

    Prefer nodes with at least three distinct neighbors (in either direction).
    If too few exist, include other incident nodes. Isolates cannot be endpoints.
    A landmark beyond the snap radius is reported, never silently relocated.
    """
    if not isinstance(count, int) or not 2 <= count <= 100:
        raise ValueError("Anchor count must be an integer between 2 and 100")
    if not math.isfinite(min_spacing_m) or min_spacing_m < 0:
        raise ValueError("Minimum spacing must be finite and nonnegative")
    if not math.isfinite(landmark_radius_m) or landmark_radius_m <= 0:
        raise ValueError("Landmark snap radius must be finite and positive")
    graph, polygon = network.graph, target_polygon(region)
    incident, junctions = [], []
    for node in sorted(graph.nodes):
        data = graph.nodes[node]
        if not polygon.covers(Point(data["lon"], data["lat"])):
            continue
        neighbors = (set(graph.predecessors(node)) | set(graph.successors(node))) - {node}
        if neighbors:
            incident.append(node)
        if len(neighbors) >= 3:
            junctions.append(node)
    pool = junctions if len(junctions) >= count else incident
    if len(pool) < 2:
        raise ValueError("The target needs at least two non-isolated endpoint nodes")
    points = {node: (graph.nodes[node]["lon"], graph.nodes[node]["lat"]) for node in pool}
    selected, reasons, landmark_status = [], {}, []

    def add(node, reason):
        selected.append(node)
        reasons[node] = reason

    for feature in region["features"]:
        if feature.get("properties", {}).get("role") != "landmark":
            continue
        coordinates = feature["geometry"]["coordinates"]
        nearest = min(pool, key=lambda node: (haversine_m(coordinates, points[node]), node))
        distance = haversine_m(coordinates, points[nearest])
        status = {"id": feature["id"], "coordinates": coordinates, "nearest_eligible_node": nearest,
                  "nearest_eligible_node_distance_m": round(distance, 1)}
        if distance > landmark_radius_m:
            status["status"] = "outside_snap_radius"
        elif nearest in selected:
            status["status"] = "shares_anchor"
            status["anchor_node"] = nearest
        elif len(selected) >= count:
            status["status"] = "not_selected_capacity"
        else:
            close = [node for node in selected if haversine_m(points[nearest], points[node]) < min_spacing_m]
            if close:
                status["status"] = "near_existing_anchor"
                status["anchor_node"] = min(close, key=lambda node: (haversine_m(coordinates, points[node]), node))
            else:
                add(nearest, "landmark:" + feature["id"])
                status.update(status="selected", anchor_node=nearest)
        landmark_status.append(status)
    if not selected:
        center = (polygon.centroid.x, polygon.centroid.y)
        add(min(pool, key=lambda node: (haversine_m(center, points[node]), node)), "central_seed")
    distances = {node: min(haversine_m(points[node], points[chosen]) for chosen in selected)
                 for node in pool if node not in selected}
    while distances and len(selected) < count:
        chosen = max(distances, key=lambda node: (distances[node], -node))
        if distances[chosen] < min_spacing_m:
            break
        add(chosen, "farthest_first")
        del distances[chosen]
        for node in distances:
            distances[node] = min(distances[node], haversine_m(points[node], points[chosen]))
    if len(selected) < 2:
        raise ValueError("Spacing leaves fewer than two endpoints; reduce --min-spacing-m")
    anchors = [{"anchor_id": index, "node_id": node, "longitude": points[node][0],
                "latitude": points[node][1], "selection_reason": reasons[node]}
               for index, node in enumerate(selected, 1)]
    return anchors, {"eligible_incident_nodes": len(incident), "eligible_junction_nodes": len(junctions),
        "endpoint_pool": "junctions" if pool is junctions else "incident_nodes_fallback",
        "eligible_endpoint_nodes": len(pool), "requested_anchors": count, "selected_anchors": len(anchors),
        "landmarks": landmark_status}


def routing_projection(network, weight):
    """Choose the cheapest parallel edge deterministically for each endpoint pair.

    This projection is for expected routing only; never prune the monitoring graph.
    Missing weights must not become NetworkX's implicit unit edge weights.
    """
    if weight not in PATH_WEIGHTS:
        raise ValueError("Unsupported static path weight")
    graph = nx.DiGraph()
    graph.add_nodes_from(sorted(network.graph.nodes))
    for edge_id, (u, v, _) in sorted(network.edge_index.items()):
        data = network.graph.edges[network.edge_index[edge_id]]
        if not data.get("routing_allowed", True):
            continue
        value = data.get(weight)
        if value is None or not math.isfinite(value) or value <= 0:
            raise ValueError(f"Edge {edge_id} lacks a finite positive {weight}; choose another path weight")
        if not graph.has_edge(u, v) or (value, edge_id) < (graph[u][v]["cost"], graph[u][v]["edge_id"]):
            graph.add_edge(u, v, cost=value, edge_id=edge_id)
    return graph


def route_record(network, graph, start, end, nodes, path_cost, target_ids, origin_anchor, destination_anchor):
    edge_ids = [graph[u][v]["edge_id"] for u, v in zip(nodes, nodes[1:])]
    source_edges = [network.graph.edges[network.edge_index[edge_id]] for edge_id in edge_ids]
    return {"query_id": f"od:{start}:{end}", "origin_node": start, "destination_node": end,
        "origin_anchor": origin_anchor, "destination_anchor": destination_anchor,
        "expected_edge_ids": edge_ids, "target_edge_ids": sorted(set(edge_ids) & target_ids),
        "distance_m": sum(data["length_m"] for data in source_edges),
        "static_travel_time_sec": (sum(data["free_flow_time_sec"] for data in source_edges)
            if all("free_flow_time_sec" in data for data in source_edges) else None),
        "path_weight_value": path_cost, "acquisition_cost": None}


def generate_candidates(network, region, anchor_count=30, min_spacing_m=250., landmark_radius_m=1000.,
                        weight="free_flow_time_sec"):
    anchors, anchor_report = choose_anchors(network, region, anchor_count, min_spacing_m, landmark_radius_m)
    graph = routing_projection(network, weight)
    polygon = target_polygon(region)
    target_ids = {edge_id for edge_id, location in network.edge_index.items()
                  if polygon.intersects(network.graph.edges[location]["geometry"])}
    routes, unreachable = [], []
    for origin in anchors:
        distances, paths = nx.single_source_dijkstra(graph, origin["node_id"], weight="cost")
        for destination in anchors:
            start, end = origin["node_id"], destination["node_id"]
            if start == end:
                continue
            query_id = f"od:{start}:{end}"
            if end not in paths:
                unreachable.append({"query_id": query_id, "origin_node": start, "destination_node": end,
                                    "reason": "no_directed_path"})
                continue
            nodes = paths[end]
            routes.append(route_record(network, graph, start, end, nodes, distances[end], target_ids,
                                       origin["anchor_id"], destination["anchor_id"]))
    settings = {"schema_version": QUERY_SCHEMA_VERSION, "anchor_count": anchor_count,
        "min_spacing_m": min_spacing_m, "landmark_radius_m": landmark_radius_m, "path_weight": weight}
    return package_candidates(network, region, anchors, anchor_report, routes, unreachable, settings, target_ids)


def package_candidates(network, region, anchors, anchor_report, routes, unreachable, settings, target_ids):
    """Share versioning/coverage accounting between initial and expanded pools."""
    region_digest = hashlib.sha256(json.dumps(region, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    version = candidate_version(network.graph_version, "region-" + region_digest, settings, anchors, routes, unreachable)
    counts = Counter(edge_id for route in routes for edge_id in set(route["expected_edge_ids"]))
    covered = target_ids & set(counts)
    target_length = sum(network.graph.edges[network.edge_index[edge_id]]["length_m"] for edge_id in target_ids)
    covered_length = sum(network.graph.edges[network.edge_index[edge_id]]["length_m"] for edge_id in covered)
    class_coverage = {}
    for edge_id in sorted(target_ids):
        data = network.graph.edges[network.edge_index[edge_id]]
        values = class_coverage.setdefault(str(data.get("highway", "unknown")),
            {"target_edges": 0, "covered_edges": 0, "target_length_m": 0., "covered_length_m": 0.})
        values["target_edges"] += 1
        values["target_length_m"] += data["length_m"]
        if edge_id in covered:
            values["covered_edges"] += 1
            values["covered_length_m"] += data["length_m"]
    for values in class_coverage.values():
        values["length_fraction"] = values["covered_length_m"] / values["target_length_m"]
    warnings = []
    missing_landmarks = [item["id"] for item in anchor_report["landmarks"] if item["status"] == "outside_snap_radius"]
    if missing_landmarks:
        warnings.append("No eligible endpoint within landmark snap radius: " + ", ".join(missing_landmarks))
    if len(anchors) < settings["anchor_count"]:
        warnings.append("Endpoint count is below requested count because of pool size or spacing")
    if target_ids - covered:
        warnings.append("Some target roads occur in no candidate shortest path; more/different endpoints or alternate paths are needed")
    summary = {"schema_version": QUERY_SCHEMA_VERSION, "query_version": version,
        "graph_version": network.graph_version, "region_version": "region-" + region_digest,
        "settings": settings, "anchor_selection": anchor_report,
        "ordered_pairs": len(routes) + len(unreachable), "reachable_pairs": len(routes),
        "unreachable_pairs": len(unreachable), "target_edges": len(target_ids),
        "candidate_covered_target_edges": len(covered), "uncovered_target_edges": len(target_ids - covered),
        "target_directed_full_edge_length_m": target_length,
        "candidate_covered_target_directed_full_edge_length_m": covered_length,
        "candidate_target_edge_fraction": len(covered) / len(target_ids) if target_ids else 0.,
        "candidate_target_length_fraction": covered_length / target_length if target_length else 0.,
        "road_class_coverage": class_coverage,
        "network_requests": 0, "traffic_observed": False, "warnings": warnings,
        "limitations": ["Candidate generation is not endpoint budget optimization or a learned refresh schedule",
            "Paths use static source weights, not current traffic or provider-confirmed geometry",
            "Coverage is the union of expected candidate paths, not observed traffic coverage",
            "The fixed exported graph may omit roads, including the known northern-boundary gap",
            "Directed full-edge lengths include boundary-crossing portions and opposing flows separately",
            "One shortest path per pair may omit parallel roads and alternate corridors",
            "Acquisition costs remain unset until a backend is validated; no route/tile equivalence is assumed"]}
    return {"summary": summary, "anchors": anchors, "routes": routes, "unreachable": unreachable,
            "edge_route_counts": counts, "target_edge_ids": target_ids}


def write_csv(path, fields, rows):
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def export_candidates(network, region, result, directory, plot=True):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    summary = result["summary"]
    version = summary["query_version"]
    (directory / "summary.json").write_text(json.dumps(summary, indent=2))
    (directory / "candidates.json").write_text(json.dumps({"schema_version": QUERY_SCHEMA_VERSION,
        "query_version": version, "region_version": summary["region_version"],
        "graph_version": network.graph_version, "expected_coverage_only": True,
        "settings": summary["settings"], "anchors": result["anchors"], "queries": result["routes"],
        "unreachable_pairs": result["unreachable"]}, separators=(",", ":")))
    write_csv(directory / "routes.csv", ["query_id", "origin_node", "destination_node", "distance_m",
        "static_travel_time_sec", "path_weight_value", "expected_edge_ids", "target_edge_ids"],
        ({**route, "expected_edge_ids": " ".join(map(str, route["expected_edge_ids"])),
          "target_edge_ids": " ".join(map(str, route["target_edge_ids"]))} for route in result["routes"]))
    write_csv(directory / "unreachable_pairs.csv", ["query_id", "origin_node", "destination_node", "reason"], result["unreachable"])
    features, uncovered = [], []
    for edge_id, location in sorted(network.edge_index.items()):
        data = network.graph.edges[location]
        count = result["edge_route_counts"][edge_id]
        in_target = edge_id in result["target_edge_ids"]
        properties = {"graph_version": network.graph_version, "edge_id": edge_id,
            "u": location[0], "v": location[1], "key": location[2], "length_m": data["length_m"],
            "name": data.get("name", ""), "highway": data.get("highway", "unknown"),
            "in_target": in_target, "candidate_route_count": count}
        features.append({"type": "Feature", "id": f"{network.graph_version}:{edge_id}",
            "geometry": mapping(data["geometry"]), "properties": properties})
        if in_target and not count:
            uncovered.append({**properties, "reason": "no_candidate_shortest_path"})
    write_csv(directory / "uncovered_edges.csv", ["graph_version", "edge_id", "u", "v", "key", "name", "highway", "length_m", "reason"], uncovered)
    (directory / "edge_coverage.geojson").write_text(json.dumps({"type": "FeatureCollection",
        "metadata": {"query_version": version, "expected_coverage_only": True}, "features": features}, separators=(",", ":")))
    (directory / "anchors.geojson").write_text(json.dumps({"type": "FeatureCollection", "features": [
        {"type": "Feature", "id": anchor["anchor_id"], "geometry": {"type": "Point",
         "coordinates": [anchor["longitude"], anchor["latitude"]]}, "properties": anchor}
        for anchor in result["anchors"]]}, indent=2))
    if plot:
        draw_candidates(network, region, result, directory / "candidate_overview.png")


def draw_candidates(network, region, result, path):
    import os
    os.environ.setdefault("MPLCONFIGDIR", "/tmp/traffic-sensing-matplotlib")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.collections import LineCollection
    from matplotlib.lines import Line2D
    import numpy as np

    figure, (axis, matrix_axis) = plt.subplots(1, 2, figsize=(15, 9), gridspec_kw={"width_ratios": [1.4, 1]})
    lines, colors, values, covered_lines = [], [], [], []
    for edge_id, location in sorted(network.edge_index.items()):
        data = network.graph.edges[location]
        count = result["edge_route_counts"][edge_id]
        if edge_id in result["target_edge_ids"] and count:
            covered_lines.append(list(data["geometry"].coords))
            values.append(count)
        else:
            lines.append(list(data["geometry"].coords))
            colors.append("#adbac4" if edge_id in result["target_edge_ids"] else "#e0e3e6")
    axis.add_collection(LineCollection(lines, colors=colors, linewidths=.4))
    collection = LineCollection(covered_lines, cmap="viridis", linewidths=1.)
    collection.set_array(np.array(values))
    axis.add_collection(collection)
    figure.colorbar(collection, ax=axis, shrink=.5, label="Expected candidate paths per target edge")
    polygon = target_polygon(region)
    x, y = polygon.exterior.xy
    axis.plot(x, y, "--", color="#1e9fa6", linewidth=1.2)
    for anchor in result["anchors"]:
        axis.scatter(anchor["longitude"], anchor["latitude"], c="#ce573d", s=15, zorder=5)
        axis.annotate(str(anchor["anchor_id"]), (anchor["longitude"], anchor["latitude"]),
                      xytext=(3, 3), textcoords="offset points", fontsize=7)
    for landmark in result["summary"]["anchor_selection"]["landmarks"]:
        if landmark["status"] == "outside_snap_radius":
            x, y = landmark["coordinates"]
            axis.scatter(x, y, marker="x", color="#a32828", s=35)
            axis.annotate(landmark["id"] + " (gap)", (x, y), xytext=(3, 5), textcoords="offset points", fontsize=8)
    axis.autoscale()
    axis.set_aspect(1 / math.cos(math.radians(polygon.centroid.y)))
    axis.set(xlabel="Longitude", ylabel="Latitude", title="Distributed endpoints and expected route coverage")
    axis.legend(handles=[Line2D([0], [0], color="#adbac4", label="Target road with no candidate path"),
                         Line2D([0], [0], color="#e0e3e6", label="Source road outside target")], fontsize=7, loc="lower right")
    count = len(result["anchors"])
    matrix = np.zeros((count, count))
    for route in result["routes"]:
        matrix[route["origin_anchor"] - 1, route["destination_anchor"] - 1] = route["distance_m"] / 1000
    masked = np.ma.masked_where(matrix == 0, matrix)
    im = matrix_axis.imshow(masked, cmap="Blues", interpolation="nearest")
    positions = {a["node_id"]: a["anchor_id"] - 1 for a in result["anchors"]}
    for failed in result["unreachable"]:
        matrix_axis.scatter(positions[failed["destination_node"]], positions[failed["origin_node"]], marker="x", color="#a32828", s=12)
    figure.colorbar(im, ax=matrix_axis, shrink=.6, label="Static path distance (km)")
    matrix_axis.set(xlabel="Destination anchor", ylabel="Origin anchor", title="Ordered A→B candidates\nBlank diagonal: same endpoint; red ×: unreachable")
    ticks = list(range(0, count, max(1, count // 10)))
    matrix_axis.set_xticks(ticks, [i + 1 for i in ticks])
    matrix_axis.set_yticks(ticks, [i + 1 for i in ticks])
    figure.suptitle("Offline route candidates — expected paths, no collected traffic")
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--graph", type=Path, default=DEFAULT_GRAPH)
    parser.add_argument("--region", type=Path, default=DEFAULT_REGION)
    parser.add_argument("--expected-version", help="Expected frozen graph version")
    parser.add_argument("--anchors", type=int, default=30)
    parser.add_argument("--min-spacing-m", type=float, default=250.)
    parser.add_argument("--landmark-radius-m", type=float, default=1000.)
    parser.add_argument("--weight", choices=PATH_WEIGHTS, default="free_flow_time_sec")
    parser.add_argument("--output", type=Path, default=Path("outputs/route_candidates"))
    parser.add_argument("--no-plot", action="store_true")
    args = parser.parse_args()
    try:
        network = load_road_graph(args.graph, args.expected_version)
        region = load_region(args.region)
        result = generate_candidates(network, region, args.anchors, args.min_spacing_m, args.landmark_radius_m, args.weight)
        export_candidates(network, region, result, args.output, not args.no_plot)
    except (OSError, ValueError) as error:
        parser.exit(1, f"Candidate generation failed: {error}\n")
    report = result["summary"]
    print(f"Generated {report['anchor_selection']['selected_anchors']} endpoints: {report['reachable_pairs']} reachable "
          f"and {report['unreachable_pairs']} unreachable ordered pairs.")
    print(f"Candidate union covers {report['candidate_covered_target_edges']:,}/{report['target_edges']:,} exported target edges "
          f"({report['candidate_target_length_fraction']:.1%} of their directed full-edge length).")
    for warning in report["warnings"]:
        print("Note: " + warning)
    print(f"Files: {args.output.resolve()}. No network requests, collection or trained-model use.")


if __name__ == "__main__":
    main()
