"""Build and validate offline waypoint routes for the spatial benchmark."""

from bisect import bisect_right
from collections import Counter
import hashlib
from itertools import accumulate
import json
import math
from pathlib import Path

import networkx as nx

from .road_graph import haversine_m

DEFAULT_CORRIDORS = Path(__file__).resolve().parent.parent / "config" / "beirut_corridors.json"
INTERMEDIATE_WAYPOINTS = 6
GUIDE_RADIUS_M = 750


def route_edges(graph, nodes):
    return [graph[u][v]["edge_id"] for u, v in zip(nodes, nodes[1:])]


def waypoint_positions(edges, lengths, guide_index):
    """Return six ordered (edge ID, fraction) checkpoints, including the guide if used."""
    boundaries = list(accumulate((lengths[edge] for edge in edges), initial=0.))
    stops = [boundaries[-1] * i / (INTERMEDIATE_WAYPOINTS + 1) for i in range(1, INTERMEDIATE_WAYPOINTS + 1)]
    if guide_index is not None:
        guide = boundaries[guide_index]
        stops.remove(min(stops, key=lambda stop: abs(stop - guide)))
        stops.append(guide)
    positions = []
    for stop in sorted(stops):
        index = bisect_right(boundaries, stop) - 1
        edge = edges[index]
        positions.append((edge, (stop - boundaries[index]) / lengths[edge]))
    return positions


def verify_waypoint_order(edges, waypoints):
    # Generated routes are simple paths, so each directed edge has one position.
    indices = {edge: index for index, edge in enumerate(edges)}
    if any(edge not in indices or not 0 <= fraction < 1 for edge, fraction in waypoints):
        raise ValueError("Waypoint lies outside the directed path")
    locations = [(indices[edge], fraction) for edge, fraction in waypoints]
    if any(a >= b for a, b in zip(locations, locations[1:])):
        raise ValueError("Waypoints must appear in strictly increasing route order")


def generate_waypoint_variant(graph, direct, lengths, min_m, max_m, rng):
    """Keep A/B fixed and try a local off-path guide, then place checkpoints in route order."""
    original = direct["node_ids"]
    nodes, edges, distance = original, direct["target_edge_ids"], direct["distance_m"]
    guide_index = None
    middle = bisect_right(list(accumulate((lengths[e] for e in edges), initial=0.)), distance / 2) - 1
    neighborhood = nx.single_source_dijkstra_path_length(
        graph, original[middle], cutoff=GUIDE_RADIUS_M, weight=lambda u, v, data: lengths[data["edge_id"]])
    off_path = sorted(neighborhood.keys() - set(original))
    for guide in rng.sample(off_path, min(2, len(off_path))):
        _, first = nx.bidirectional_dijkstra(graph, original[0], guide, weight="cost")
        _, second = nx.bidirectional_dijkstra(graph, guide, original[-1], weight="cost")
        path = first + second[1:]
        if len(set(path)) != len(path):
            continue
        path_edges = route_edges(graph, path)
        path_distance = math.fsum(lengths[edge] for edge in path_edges)
        if min_m <= path_distance <= max_m:
            nodes, edges, distance = path, path_edges, path_distance
            guide_index = len(first) - 1
            break
    waypoints = waypoint_positions(edges, lengths, guide_index)
    verify_waypoint_order(edges, waypoints)
    return {**direct, "node_ids": nodes, "target_edge_ids": edges, "distance_m": distance,
            "waypoints": waypoints, "rerouted": guide_index is not None}


def load_configured_corridors(path, network):
    """Validate graph identity, checkpoint order and the stored directed paths."""
    path = Path(path)
    config = json.loads(path.read_bytes())
    if config.get("schema_version") != 1:
        raise ValueError("Unsupported corridor configuration schema")
    version = config.get("graph_version")
    normalized = version != network.graph_version
    if normalized:
        raw = network.source_path.read_bytes()
        if (hashlib.sha256(raw).hexdigest() != network.source_sha256
                or version != "road-graph-" + hashlib.sha256(raw.replace(b"\r\n", b"\n")).hexdigest()):
            raise ValueError("Corridor configuration graph version mismatch")

    routes = []
    waypoint_counts = []
    corridors = config["corridors"]
    if not corridors or len(corridors) != config.get("corridor_count"):
        raise ValueError("Invalid configured corridor count")
    query_ids = set()
    for corridor in corridors:
        query_id = corridor["corridor_id"]
        checkpoints, legs = corridor["checkpoints"], corridor["legs"]
        if query_id in query_ids:
            raise ValueError(f"Duplicate configured corridor ID {query_id}")
        query_ids.add(query_id)
        if (len(checkpoints) != corridor["checkpoint_count"] or len(legs) != corridor["leg_count"]
                or not legs or len(legs) + 1 != len(checkpoints)):
            raise ValueError(f"Invalid checkpoint or leg count for {query_id}")
        checkpoint_edges = {cp["edge_id"] for cp in checkpoints}
        if len(checkpoint_edges) != len(checkpoints):
            raise ValueError(f"Duplicate checkpoint edge in {query_id}")
        for index, cp in enumerate(checkpoints):
            location = network.edge_index.get(cp["edge_id"])
            if cp["checkpoint_index"] != index or location is None:
                raise ValueError(f"Invalid checkpoint order or edge in {query_id} at index {index}")
            midpoint = network.graph.edges[location]["geometry"].interpolate(.5, normalized=True)
            if not haversine_m((cp["lon"], cp["lat"]), (midpoint.x, midpoint.y)) <= 1.:
                raise ValueError(f"Checkpoint midpoint mismatch in {query_id} at index {index}")

        edges = []
        for index, leg in enumerate(legs):
            start, end = (cp["edge_id"] for cp in checkpoints[index:index + 2])
            leg_edges = leg["edge_ids"]
            if ((leg["leg_index"], leg["start_checkpoint"], leg["end_checkpoint"]) != (index, index, index + 1)
                    or not leg_edges or (leg_edges[0], leg_edges[-1]) != (start, end)
                    or set(leg_edges[1:-1]) & checkpoint_edges):
                raise ValueError(f"Waypoint order mismatch in {query_id} at leg {index}")
            locations = [network.edge_index.get(edge) for edge in leg_edges]
            if any(loc is None or not network.graph.edges[loc].get("routing_allowed", True) for loc in locations):
                raise ValueError(f"Invalid directed edge in {query_id} at leg {index}")
            if any(a[1] != b[0] for a, b in zip(locations, locations[1:])):
                raise ValueError(f"Disconnected directed leg in {query_id} at leg {index}")
            # Neighboring legs share one checkpoint edge. Stitch them before counting traversal.
            edges.extend(leg_edges[1:] if index else leg_edges)

        # 2e is the first half of edge e in its travel direction. 2e+1 is the second half.
        halves = [half for e in edges for half in (2 * e, 2 * e + 1)][1:-1]
        distance = math.fsum(network.graph.edges[network.edge_index[half // 2]]["length_m"] / 2 for half in halves)
        routes.append({"query_id": query_id, "target_edge_ids": halves, "distance_m": distance})
        waypoint_counts.append(len(checkpoints) - 2)

    leg_count = sum(count + 1 for count in waypoint_counts)
    if leg_count != config["total_legs"]:
        raise ValueError("Configured total leg count mismatch")
    return routes, {"filename": path.name, "graph_version": version, "normalized_line_endings": normalized,
                    "legs": leg_count, "waypoint_counts": Counter(waypoint_counts)}
