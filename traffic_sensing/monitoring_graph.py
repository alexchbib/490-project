"""Preserve original OSM geometry for monitoring; derive a separate directed routing snapshot.

The cache importer works offline without OSMnx. It splits ways only at shared OSM
nodes, retaining all intermediate shape coordinates, parallel ways and components.
It does not join roads at coordinate crossings or consolidate intersections.
"""
import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import re

import networkx as nx
from shapely.geometry import LineString, mapping

from .road_graph import haversine_m, load_road_graph

DRIVE_CLASSES = {"motorway", "motorway_link", "trunk", "trunk_link", "primary", "primary_link",
                 "secondary", "secondary_link", "tertiary", "tertiary_link", "residential",
                 "unclassified", "living_street", "service", "road"}
SPEEDS = {"motorway": 80, "trunk": 65, "primary": 50, "secondary": 40, "tertiary": 30}


def road_direction(tags):
    value = str(tags.get("oneway", "")).lower().strip()
    if value in {"yes", "true", "1"}:
        return "forward"
    if value in {"-1", "reverse"}:
        return "reverse"
    if value in {"no", "false", "0"}:
        return "both"
    if value:
        return "dynamic_or_unknown"
    return "forward" if tags.get("junction") == "roundabout" or tags.get("highway") == "motorway" else "both"


def routing_permission(tags):
    """Conservative static car access; raw tags remain available for later review."""
    highways = tags.get("highway", "")
    highways = highways if isinstance(highways, (list, tuple, set)) else [highways]
    if not highways or any(h not in DRIVE_CLASSES for h in highways) or road_direction(tags) == "dynamic_or_unknown":
        return False
    if any(key in tags for key in ("oneway:conditional", "access:conditional", "motor_vehicle:conditional", "motorcar:conditional")):
        return False
    # A more specific mode can override general access (e.g. access=no, motor_vehicle=yes).
    access = next((str(tags[k]).lower() for k in ("motorcar", "motor_vehicle", "vehicle", "access") if k in tags), "yes")
    return access in {"yes", "permissive", "designated"}


def speed_estimate(tags):
    raw = str(tags.get("maxspeed", ""))
    found = re.fullmatch(r"\s*(\d+(?:\.\d+)?)\s*(mph|km/h|kph)?\s*", raw)
    if found and float(found[1]) > 0:
        return float(found[1]) * (1.609344 if found[2] == "mph" else 1), "osm_maxspeed"
    return float(SPEEDS.get(str(tags.get("highway", "")).replace("_link", ""), 20)), "class_default"


def network_from_cache(payload):
    elements = payload["elements"]
    nodes, ways = {}, {}
    for item in elements:
        if item.get("type") == "node":
            coordinate = (float(item["lon"]), float(item["lat"]))
            if not all(math.isfinite(x) for x in coordinate) or not -180 <= coordinate[0] <= 180 or not -90 <= coordinate[1] <= 90:
                raise ValueError("Invalid OSM node coordinates")
            if item["id"] in nodes and nodes[item["id"]] != coordinate:
                raise ValueError("Conflicting duplicate OSM node")
            nodes[item["id"]] = coordinate
        elif item.get("type") == "way" and item.get("tags", {}).get("highway"):
            if item["id"] in ways and ways[item["id"]] != item:
                raise ValueError("Conflicting duplicate OSM way")
            ways[item["id"]] = item
    if not ways:
        raise ValueError("Cache has no highway ways")
    usage = Counter(node for way in ways.values() for node in way["nodes"])
    graph = nx.MultiDiGraph(crs="EPSG:4326", monitoring_schema_version=1,
        geometry_policy="original_osm_shape_no_consolidation", source_kind="overpass_cache")
    for node, (lon, lat) in sorted(nodes.items()):
        graph.add_node(node, x=lon, y=lat, lon=lon, lat=lat, osmid_original=node)
    sections, skipped_zero_length = [], 0
    for way_id, way in sorted(ways.items()):
        chain, tags = way["nodes"], way["tags"]
        if len(chain) < 2 or any(node not in nodes for node in chain):
            raise ValueError(f"Incomplete OSM way {way_id}; refusing to invent connecting geometry")
        cuts = sorted({0, len(chain) - 1} | {i for i, node in enumerate(chain) if usage[node] > 1})
        for start, end in zip(cuts, cuts[1:]):
            coordinates = [nodes[n] for n in chain[start:end + 1]]
            length = sum(haversine_m(a, b) for a, b in zip(coordinates, coordinates[1:]))
            if length <= 0:
                skipped_zero_length += 1
                continue
            sections.append({"section_key": f"osm-way-{way_id}:{start}:{end}", "osm_way_ids": [way_id],
                "u": chain[start], "v": chain[end], "geometry": LineString(coordinates),
                "length_m": length, "tags": tags, "source_node_ids": chain[start:end + 1]})
    endpoints = {s[k] for s in sections for k in ("u", "v")}
    shape_only = {node for node in nodes if usage[node] and node not in endpoints}
    graph.remove_nodes_from(shape_only)
    return graph, sections, {"input_osm_nodes": len(nodes), "input_highway_ways": len(ways),
        "intermediate_shape_nodes_in_geometry": len(shape_only),
        "zero_length_parts_skipped": skipped_zero_length}


def network_from_osmnx(raw):
    """Adapt a pre-consolidation WGS84 OSMnx graph without pruning it.

    Opposing arcs are paired only with matching OSM provenance, endpoints and
    exact reversed geometry. Repeated identical parallel ways remain separate.
    """
    if str(raw.graph.get("crs", "")).upper() != "EPSG:4326" or not raw.is_directed():
        raise ValueError("Raw OSMnx graph must be directed EPSG:4326")
    graph = nx.MultiDiGraph(crs="EPSG:4326", monitoring_schema_version=1,
        geometry_policy="original_osm_shape_no_consolidation", source_kind="osmnx_raw")
    for node, data in sorted(raw.nodes(data=True)):
        graph.add_node(int(node), x=float(data["x"]), y=float(data["y"]), lon=float(data["x"]),
                       lat=float(data["y"]), osmid_original=int(node))
    sections, groups = [], {}
    for u, v, key, data in sorted(raw.edges(keys=True, data=True), key=lambda e: (e[0], e[1], str(e[2]))):
        geom = data.get("geometry")
        if geom is None:
            geom = LineString([(raw.nodes[u]["x"], raw.nodes[u]["y"]), (raw.nodes[v]["x"], raw.nodes[v]["y"])])
        points = tuple(tuple(p) for p in geom.coords)
        canonical = min(points, points[::-1])
        osm_ids = data.get("osmid")
        if osm_ids is None:
            raise ValueError("Original OSM way provenance is required")
        osm_ids = sorted(map(int, osm_ids if isinstance(osm_ids, (list, tuple, set)) else [osm_ids]))
        token = (tuple(osm_ids), min(u, v), max(u, v), canonical)
        # One arc per direction per section. Do not collapse same-direction parallels.
        section = next((s for s in groups.get(token, []) if u != v and (u, v) not in s["arc_directions"]), None)
        if section is None:
            section = {"section_key": "osm-edge-" + hashlib.sha256(repr((token, len(groups.get(token, [])))).encode()).hexdigest(),
                "osm_way_ids": osm_ids, "u": u, "v": v, "geometry": geom,
                "length_m": sum(haversine_m(a, b) for a, b in zip(points, points[1:])),
                "tags": {k: value for k, value in data.items() if k not in {"geometry", "length"}},
                "source_node_ids": [u, v], "arcs": [], "arc_directions": set()}
            sections.append(section)
            groups.setdefault(token, []).append(section)
        section["arcs"].append((u, v, geom))
        section["arc_directions"].add((u, v))
    return graph, sections, {"input_osmnx_edges": raw.number_of_edges(), "input_osmnx_nodes": raw.number_of_nodes()}


def write_snapshots(graph, sections, output, source):
    output = Path(output)
    if output.exists():
        raise ValueError("Output exists; choose a fresh directory to preserve graph versions and reviews")
    if not sections:
        raise ValueError("No positive-length road sections")
    section_features, edge_count = [], 0
    for section_id, section in enumerate(sections):
        tags, geom = section["tags"], section["geometry"]
        speed, speed_source = speed_estimate(tags)
        attrs = {"section_id": section_id, "section_key": section["section_key"],
            "osm_way_ids": json.dumps(section["osm_way_ids"]), "section_geometry": geom.wkt,
            "osm_tags": json.dumps(tags, sort_keys=True, default=str),
            "source_node_ids": json.dumps(section["source_node_ids"]),
            "name": str(tags.get("name", "Unnamed Road")), "highway": str(tags.get("highway", "road")),
            "length_m": section["length_m"], "length": section["length_m"],
            "free_flow_speed_kph": speed, "free_flow_time_sec": section["length_m"] / (speed / 3.6),
            "speed_source": speed_source, "routing_allowed": routing_permission(tags),
            "osm_direction": road_direction(tags), "source_oneway": str(tags.get("oneway", "")),
            "bridge": str(tags.get("bridge", "")), "tunnel": str(tags.get("tunnel", "")), "layer": str(tags.get("layer", "0"))}
        if "arcs" in section:
            arcs = section["arcs"]
        else:
            u, v = section["u"], section["v"]
            reverse = LineString(list(geom.coords)[::-1])
            direction = road_direction(tags)
            arcs = ([(u, v, geom)] if direction == "forward" else [(v, u, reverse)] if direction == "reverse"
                    else [(u, v, geom), (v, u, reverse)])
        members = []
        for u, v, oriented in arcs:
            edge_id = edge_count
            edge_count += 1
            graph.add_edge(int(u), int(v), edge_id=edge_id, u=int(u), v=int(v), geometry=oriented.wkt, **attrs)
            members.append(edge_id)
        section_features.append({"type": "Feature", "geometry": mapping(geom), "properties": {
            "section_id": section_id, "section_key": section["section_key"], "osm_way_ids": section["osm_way_ids"],
            "member_edge_ids": members, "length_m": section["length_m"], "direction": "unspecified",
            "name": attrs["name"], "highway": attrs["highway"], "routing_allowed": attrs["routing_allowed"]}})
    routing = graph.copy()
    routing.remove_edges_from([(u, v, k) for u, v, k, a in routing.edges(keys=True, data=True) if not a["routing_allowed"]])
    routing.graph["snapshot_role"] = "directed_routing"
    graph.graph["snapshot_role"] = "monitoring"
    output.mkdir(parents=True)
    nx.write_graphml(graph, output / "monitoring.graphml")
    nx.write_graphml(routing, output / "routing.graphml")
    monitoring_version = "road-graph-" + hashlib.sha256((output / "monitoring.graphml").read_bytes()).hexdigest()
    routing_version = "road-graph-" + hashlib.sha256((output / "routing.graphml").read_bytes()).hexdigest()
    (output / "sections.geojson").write_text(json.dumps({"type": "FeatureCollection", "metadata": {
        "graph_version": monitoring_version, "observation_unit": "road_section",
        "direction": "unspecified", "routing_graph_version": routing_version}, "features": section_features}, separators=(",", ":")))
    report = {"schema_version": 1, **source, "monitoring_graph_version": monitoring_version,
        "routing_graph_version": routing_version, "nodes": graph.number_of_nodes(),
        "monitoring_directed_edges": graph.number_of_edges(), "road_sections": len(sections),
        "routing_directed_edges": routing.number_of_edges(), "weak_components": nx.number_weakly_connected_components(graph),
        "self_loop_edges": nx.number_of_selfloops(graph), "network_requests": 0,
        "limitations": ["Original source coverage only: absent northern/eastern roads are not invented.",
            "Section categories describe source observations with unspecified direction; never both directed flows.",
            "Static routing uses source one-way/access tags; conditional/dynamic access is excluded, turn restrictions are not modeled.",
            "Free-flow speeds are static estimates, not observed current traffic."]}
    (output / "report.json").write_text(json.dumps(report, indent=2))
    return report


def export_osmnx_snapshots(raw, output):
    graph, sections, source = network_from_osmnx(raw)
    return write_snapshots(graph, sections, output, source)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--osm-cache", type=Path, required=True, help="Existing Overpass JSON; no downloads")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        raw = args.osm_cache.read_bytes()
        payload = json.loads(raw)
        graph, sections, source = network_from_cache(payload)
        report = write_snapshots(graph, sections, args.output, {**source, "source_cache": str(args.osm_cache),
            "source_cache_sha256": hashlib.sha256(raw).hexdigest(), "osm_timestamp": payload.get("osm3s", {}).get("timestamp_osm_base")})
        load_road_graph(args.output / "monitoring.graphml", expected_version=report["monitoring_graph_version"])
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.exit(1, f"Monitoring graph build failed: {error}\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
