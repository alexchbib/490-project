"""B14: saved graph/replay map layers, with source traffic distinct from expected paths."""
import json
from pathlib import Path

from shapely.geometry import LineString, mapping
from shapely.ops import substring

from .road_graph import haversine_m
from .observation_time import CLOCK_FIELDS
from .monitoring_units import support_catalog


def export_study_map(network, region, dataset, result, report, output):
    roads, observations, routes, endpoints = [], [], [], []
    as_of = max(dataset["checkpoints"])
    unit = dataset.get("observation_unit", "directed_edge")
    catalog = dataset.get("support_catalog") or support_catalog(network, unit)
    for edge, length in sorted(dataset["weights"].items()):
        road = catalog[edge]
        properties = {("section_id" if unit == "road_section" else "edge_id"): edge,
            "observation_unit": unit, "direction": "unspecified" if unit == "road_section" else "source-reviewed directed",
            "graph_version": network.graph_version, "name": road.get("name", ""), "state": "unknown unless overlaid by an actual retained observation"}
        roads.append({"type": "Feature", "geometry": mapping(road["geometry"]), "properties": properties})
        geometry = road["geometry"]
        if unit == "directed_edge":
            u = network.graph.nodes[network.edge_index[edge][0]]
            if haversine_m(geometry.coords[-1], (u["lon"], u["lat"])) < haversine_m(geometry.coords[0], (u["lon"], u["lat"])):
                geometry = LineString(list(geometry.coords)[::-1])
        for piece in result["final_cache"].get(str(edge), []):
            if piece["raw_speed_level"] is None:
                continue
            fragment = substring(geometry, piece["start_fraction"], piece["end_fraction"], normalized=True)
            observations.append({"type": "Feature", "geometry": mapping(fragment), "properties": {
                **properties, "speed_level": piece["raw_speed_level"], "collected_at": piece["collected_at"],
                **{key: piece.get(key) for key in CLOCK_FIELDS},
                "freshness_basis": piece.get("freshness_basis", "collection_proxy"),
                "state": "retained source observation", "data_mode": report["data_mode"]}})
    action_lookup = {row["query_id"]: row for row in dataset["actions"]}
    for query_id in dict.fromkeys(event["query_id"] for event in result["events"]):
        action = action_lookup[query_id]
        if action.get("bounds"):
            w, s, e, n = action["bounds"]
            action_geometry = {"type": "LineString", "coordinates": [[w,s],[e,s],[e,n],[w,n],[w,s]]}
        else:
            action_geometry = {"type": "MultiLineString", "coordinates": [
                list(network.graph.edges[network.edge_index[edge]]["geometry"].coords) for edge in action["expected_edge_ids"]]}
        routes.append({"type": "Feature", "geometry": action_geometry,
            "properties": {"query_id": query_id, "graph_version": network.graph_version, "state": "expected path, not confirmed observed coverage"}})
        for role, field in (("A", "origin_node"), ("B", "destination_node")):
            if field in action:
                node = network.graph.nodes[action[field]]
                endpoints.append({"type": "Feature", "geometry": {"type": "Point", "coordinates": [node["lon"], node["lat"]]},
                    "properties": {"role": role, "query_id": query_id, "node_id": action[field], "graph_version": network.graph_version}})
    payload = {"schema_version": 1, "data_mode": report["data_mode"], "graph_version": network.graph_version,
        "observation_unit": unit,
        "as_of": as_of.isoformat(), "cost_unit": report["cost_unit"], "model_candidate": report["model"]["selected_candidate"],
        "usage": result["summary"], "snapshot_metrics": result["metrics"][-1],
        "roads": {"type": "FeatureCollection", "features": roads},
        "observations": {"type": "FeatureCollection", "features": observations},
        "routes": {"type": "FeatureCollection", "features": routes},
        "endpoints": {"type": "FeatureCollection", "features": endpoints},
        "note": "Replay snapshot, not live traffic. Unknown roads remain grey; categories come from retained source observations. "
                "Real direction/source validation and northern graph coverage remain pending."}
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    (output / "study.json").write_text(json.dumps(payload, separators=(",", ":")))
