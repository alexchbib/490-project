"""
Greater Beirut Road Network Builder (Step 1)
============================================
Downloads, preserves original monitoring geometry, cleans, enriches, validates, and exports the drivable
road network of Greater Beirut, Lebanon using OSMnx (v2.0+) and NetworkX.

Model-agnostic geospatial pipeline:
1. Extracts all drivable roads (`network_type="drive"`) within the Greater Beirut
   polygon covering Central Beirut, Dbayeh/Antelias (North), Khalde/Airport (South),
   and Hazmieh/Baabda/Mkalles (East).
2. Projects to metric UTM Zone 36N (`EPSG:32636`) and consolidates complex multi-node
   intersections (`15m` tolerance) while protecting grade-separated structures
   (`bridge=yes`, `tunnel=yes`, or `layer != 0`) with `0m` tolerance.
3. Saves original monitoring geometry/provenance first, then for the legacy routing preview
   retains only the largest strongly connected component (`nx.strongly_connected_components`)
   and deduplicates parallel directed edges into a clean directed graph (`DiGraph` structure).
4. Computes standardized street attributes (`edge_id`, `u`, `v`, `name`, `highway`,
   `length_m`, `lanes`, `free_flow_speed_kph`, `free_flow_time_sec`, `is_bridge`, `is_tunnel`).
5. Saves tabular (`CSV`, `Parquet`), geospatial (`GeoJSON`), network (`GraphML`), and
   interactive visualization (`Folium HTML`) outputs to `output/`.
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any

import folium
import geopandas as gpd
import networkx as nx
import numpy as np
import osmnx as ox
import pandas as pd
from shapely.geometry import LineString, Point, Polygon, mapping

from traffic_sensing.monitoring_graph import export_osmnx_snapshots
from traffic_sensing.region import load_region

# ---------------------------------------------------------------------------
# 1. Configuration & Constants
# ---------------------------------------------------------------------------

OUTPUT_DIR = Path("output")
UTM_CRS = "EPSG:32636"  # WGS 84 / UTM zone 36N (meters, Lebanon)
WGS84_CRS = "EPSG:4326"  # Standard lon/lat

# The graph download and traffic planner share one editable monitoring boundary.
GREATER_BEIRUT_POLYGON_COORDS: list[tuple[float, float]] = [
    tuple(p) for p in next(f for f in load_region()["features"]
                          if f.get("properties", {}).get("role") == "monitoring_extent")["geometry"]["coordinates"][0]
]

# Intersection consolidation tolerance in meters
DEFAULT_CONSOLIDATION_TOLERANCE_M: float = 15.0
PROTECTED_CONSOLIDATION_TOLERANCE_M: float = 0.0

# Hierarchy order for normalizing list-valued `highway` tags
HIGHWAY_HIERARCHY: list[str] = [
    "motorway",
    "motorway_link",
    "trunk",
    "trunk_link",
    "primary",
    "primary_link",
    "secondary",
    "secondary_link",
    "tertiary",
    "tertiary_link",
    "unclassified",
    "residential",
    "living_street",
    "service",
    "road",
]

# Default number of lanes by normalized road class
DEFAULT_LANES_BY_HIGHWAY: dict[str, int] = {
    "motorway": 3,
    "motorway_link": 2,
    "trunk": 3,
    "trunk_link": 2,
    "primary": 2,
    "primary_link": 2,
    "secondary": 2,
    "secondary_link": 2,
    "tertiary": 1,
    "tertiary_link": 1,
    "residential": 1,
    "living_street": 1,
    "unclassified": 1,
    "service": 1,
    "road": 1,
}

# Default free-flow speed (km/h) by normalized road class
DEFAULT_SPEED_KPH_BY_HIGHWAY: dict[str, float] = {
    "motorway": 80.0,
    "motorway_link": 65.0,
    "trunk": 65.0,
    "trunk_link": 55.0,
    "primary": 50.0,
    "primary_link": 45.0,
    "secondary": 40.0,
    "secondary_link": 35.0,
    "tertiary": 30.0,
    "tertiary_link": 25.0,
    "residential": 20.0,
    "living_street": 20.0,
    "unclassified": 20.0,
    "service": 20.0,
    "road": 20.0,
}

# Color palette for Folium preview map by road category
HIGHWAY_COLORS: dict[str, str] = {
    "motorway": "#e31a1c",       # Crimson red
    "motorway_link": "#fc4e2a",  # Red-orange
    "trunk": "#ff7f00",          # Dark orange
    "trunk_link": "#fd8d3c",     # Light orange
    "primary": "#f1c40f",        # Gold / amber
    "primary_link": "#f39c12",   # Warm yellow-orange
    "secondary": "#2ecc71",      # Emerald green
    "secondary_link": "#27ae60", # Green
    "tertiary": "#3498db",       # Bright blue
    "tertiary_link": "#2980b9",  # Medium blue
    "residential": "#8e9eab",    # Slate grey
    "living_street": "#95a5a6",  # Muted grey
    "unclassified": "#7f8c8d",   # Charcoal grey
}

HIGHWAY_LINE_WEIGHTS: dict[str, float] = {
    "motorway": 4.2,
    "motorway_link": 3.2,
    "trunk": 3.8,
    "trunk_link": 2.8,
    "primary": 3.2,
    "primary_link": 2.5,
    "secondary": 2.6,
    "secondary_link": 2.2,
    "tertiary": 2.0,
    "tertiary_link": 1.8,
    "residential": 1.3,
    "living_street": 1.2,
    "unclassified": 1.3,
}

# Sample origin-destination pairs (name, origin (lat, lon), destination (lat, lon), color)
SAMPLE_ROUTES: list[dict[str, Any]] = [
    {
        "name": "Route 1: Dbayeh to Downtown Beirut (Martyrs' Sq)",
        "origin_name": "Dbayeh Highway",
        "origin_latlon": (33.9320, 35.5880),
        "dest_name": "Downtown Beirut (Martyrs' Square)",
        "dest_latlon": (33.8962, 35.5073),
        "color": "#ff0055",
    },
    {
        "name": "Route 2: Khalde / Airport to Hamra",
        "origin_name": "Khalde (South Approach)",
        "origin_latlon": (33.7950, 35.4835),
        "dest_name": "Hamra Street",
        "dest_latlon": (33.8968, 35.4820),
        "color": "#00e5ff",
    },
    {
        "name": "Route 3: Baabda to Achrafieh (Sassine Square)",
        "origin_name": "Baabda",
        "origin_latlon": (33.8355, 35.5425),
        "dest_name": "Achrafieh (Sassine Square)",
        "dest_latlon": (33.8883, 35.5206),
        "color": "#76ff03",
    },
    {
        "name": "Route 4: Mkalles / Hazmieh to Raouche",
        "origin_name": "Mkalles Roundabout",
        "origin_latlon": (33.8685, 35.5595),
        "dest_name": "Raouche (Pigeon Rocks)",
        "dest_latlon": (33.8898, 35.4718),
        "color": "#d500f9",
    },
]


# ---------------------------------------------------------------------------
# 2. Helper Functions for Tag Parsing & Grade-Separation Detection
# ---------------------------------------------------------------------------

def _iter_tag_values(val: Any) -> list[str]:
    """Flatten a scalar or list/set/tuple OSM attribute into clean non-empty strings."""
    if val is None:
        return []
    if isinstance(val, (list, tuple, set, np.ndarray)):
        out: list[str] = []
        for item in val:
            out.extend(_iter_tag_values(item))
        return out
    if isinstance(val, float) and math.isnan(val):
        return []
    s = str(val).strip()
    if not s or s.lower() == "nan" or s.lower() == "none":
        return []
    return [s]


def is_truthy_structure_tag(val: Any) -> bool:
    """Return True if an OSM `bridge` or `tunnel` tag indicates a structure."""
    if isinstance(val, bool):
        return val
    tokens = _iter_tag_values(val)
    if not tokens:
        return False
    falsy = {"no", "false", "0", "none", "nan", ""}
    return any(tok.lower() not in falsy for tok in tokens)


def has_nonzero_layer(val: Any) -> bool:
    """Return True if an OSM `layer` tag is present and not equal to 0."""
    tokens = _iter_tag_values(val)
    for tok in tokens:
        for part in tok.replace(",", ";").split(";"):
            part = part.strip()
            if not part:
                continue
            try:
                if float(part) != 0.0:
                    return True
            except ValueError:
                if part != "0":
                    return True
    return False


def is_grade_separated_edge(edge_data: dict[str, Any]) -> bool:
    """Check if an edge has `bridge=yes`, `tunnel=yes`, or `layer != 0`."""
    return (
        is_truthy_structure_tag(edge_data.get("bridge"))
        or is_truthy_structure_tag(edge_data.get("tunnel"))
        or has_nonzero_layer(edge_data.get("layer"))
    )


def normalize_highway_tag(val: Any) -> str:
    """Normalize OSM `highway` attribute (scalar or list) to a single canonical string."""
    tokens = [t.lower().strip() for t in _iter_tag_values(val)]
    if not tokens:
        return "residential"
    for h_type in HIGHWAY_HIERARCHY:
        if h_type in tokens:
            return h_type
    return tokens[0]


def normalize_street_name(val: Any) -> str:
    """Normalize OSM `name` attribute into a clean string."""
    tokens = _iter_tag_values(val)
    if not tokens:
        return "Unnamed Road"
    seen: list[str] = []
    for t in tokens:
        if t not in seen:
            seen.append(t)
    return " / ".join(seen)


def parse_lanes(val: Any, highway_class: str) -> int:
    """
    Parse OSM `lanes` tag or fall back to road-type defaults:
    3 for motorway/trunk, 2 for primary/secondary, 1 for residential/tertiary.
    """
    base_hw = highway_class.replace("_link", "")
    default_lanes = DEFAULT_LANES_BY_HIGHWAY.get(
        base_hw, DEFAULT_LANES_BY_HIGHWAY.get(highway_class, 1)
    )
    tokens = _iter_tag_values(val)
    parsed_nums: list[float] = []
    for tok in tokens:
        for part in tok.replace(",", ";").split(";"):
            part = part.strip()
            try:
                num = float(part)
                if 1.0 <= num <= 8.0:
                    parsed_nums.append(num)
            except ValueError:
                continue
    if not parsed_nums:
        return int(default_lanes)
    return max(1, int(round(float(np.mean(parsed_nums)))))


def parse_free_flow_speed_kph(val: Any, highway_class: str) -> float:
    """
    Parse OSM `maxspeed` tag or fall back to road-type defaults:
    80 for motorway, 65 for trunk, 50 for primary, 40 for secondary,
    30 for tertiary, 20 for residential.
    """
    base_hw = highway_class.replace("_link", "")
    default_speed = DEFAULT_SPEED_KPH_BY_HIGHWAY.get(
        base_hw, DEFAULT_SPEED_KPH_BY_HIGHWAY.get(highway_class, 20.0)
    )
    tokens = _iter_tag_values(val)
    parsed_speeds: list[float] = []
    for tok in tokens:
        for part in tok.replace(",", ";").split(";"):
            part_clean = part.lower().strip()
            is_mph = "mph" in part_clean
            numeric_chars = "".join(
                ch for ch in part_clean if ch.isdigit() or ch == "."
            )
            if not numeric_chars:
                continue
            try:
                spd = float(numeric_chars)
                if is_mph:
                    spd *= 1.60934
                if 5.0 <= spd <= 140.0:
                    parsed_speeds.append(spd)
            except ValueError:
                continue
    if not parsed_speeds:
        return float(default_speed)
    return round(float(np.mean(parsed_speeds)), 2)


# ---------------------------------------------------------------------------
# 3. Core Pipeline Steps
# ---------------------------------------------------------------------------

def download_beirut_drive_network(
    polygon_coords: list[tuple[float, float]] = GREATER_BEIRUT_POLYGON_COORDS,
) -> tuple[nx.MultiDiGraph, Polygon]:
    """
    Step 1: Download the complete drivable road network of Greater Beirut
    preserving directionality (`MultiDiGraph`) and bridge/tunnel/layer tags.
    """
    ox.settings.use_cache = True
    ox.settings.log_console = False

    # Ensure OSMnx preserves `layer`, `bridge`, `tunnel`, `lanes`, `maxspeed`, `name`, `highway`
    required_way_tags = [
        "bridge",
        "tunnel",
        "layer",
        "oneway",
        "lanes",
        "name",
        "highway",
        "maxspeed",
        "junction",
    ]
    for tag in required_way_tags:
        if tag not in ox.settings.useful_tags_way:
            ox.settings.useful_tags_way.append(tag)

    polygon = Polygon(polygon_coords)
    print("[1/5] Downloading Greater Beirut drivable road network from OpenStreetMap...")
    G_raw = ox.graph_from_polygon(
        polygon,
        network_type="drive",
        simplify=True,
        retain_all=True,
        truncate_by_edge=True,
    )
    print(
        f"      Raw extracted graph: {G_raw.number_of_nodes():,} nodes, "
        f"{G_raw.number_of_edges():,} directed edges."
    )
    return G_raw, polygon


def consolidate_intersections_preserving_bridges(
    G_raw: nx.MultiDiGraph,
    default_tolerance_m: float = DEFAULT_CONSOLIDATION_TOLERANCE_M,
    protected_tolerance_m: float = PROTECTED_CONSOLIDATION_TOLERANCE_M,
) -> nx.MultiDiGraph:
    """
    Step 2 (Rule 1): Project graph to `EPSG:32636` (UTM 36N) and consolidate
    multi-node intersections with a 15m tolerance while giving nodes touching
    `bridge=yes`, `tunnel=yes`, or `layer != 0` edges a 0m tolerance so elevated
    bridges/tunnels never merge with surface streets underneath them.
    """
    print(f"[2/5] Projecting graph to metric UTM ({UTM_CRS}) & checking bridge/tunnel nodes...")
    G_proj = ox.project_graph(G_raw, to_crs=UTM_CRS)

    # Identify all nodes incident to any bridge, tunnel, or non-zero layer edge
    protected_nodes: set[Any] = set()
    for u, v, data in G_proj.edges(data=True):
        if is_grade_separated_edge(data):
            protected_nodes.add(u)
            protected_nodes.add(v)

    node_tolerances: dict[Any, float] = {
        node: (
            protected_tolerance_m
            if node in protected_nodes
            else default_tolerance_m
        )
        for node in G_proj.nodes()
    }

    num_protected = len(protected_nodes)
    num_regular = len(node_tolerances) - num_protected
    print(
        f"      Tolerance assignment: {num_protected:,} bridge/tunnel/layer!=0 nodes -> "
        f"{protected_tolerance_m:.0f}m | {num_regular:,} surface nodes -> {default_tolerance_m:.0f}m."
    )

    # In OSMnx 2.x, `gdf_nodes.buffer(0)` produces `POLYGON EMPTY`, which fails in
    # `sjoin(..., predicate="within")` and would also allow a nearby 15m surface buffer
    # to engulf a 0m bridge node. We wrap `_merge_nodes_geometric` so 0-tolerance nodes
    # stay strictly isolated singleton geometries and are carved out of 15m buffers.
    orig_merge_fn = ox.simplification._merge_nodes_geometric

    def _safe_merge_nodes_geometric(
        G: nx.MultiDiGraph,
        tolerance: float | dict[Any, float],
    ) -> gpd.GeoSeries:
        if not isinstance(tolerance, dict):
            return orig_merge_fn(G, tolerance)

        gdf_nodes = ox.convert.graph_to_gdfs(G, edges=False)
        tols = pd.Series(tolerance).reindex(gdf_nodes.index).fillna(0.0)
        zero_mask = tols <= 0.0
        pos_nodes = gdf_nodes[~zero_mask]
        zero_nodes = gdf_nodes[zero_mask]

        cluster_geoms: list[Any] = []
        if len(pos_nodes) > 0:
            merged_pos = pos_nodes.buffer(tols[~zero_mask]).union_all()
            if (
                len(zero_nodes) > 0
                and merged_pos is not None
                and not merged_pos.is_empty
            ):
                # Carve out a 2mm exclusion zone around every 0-tolerance node
                # so no 15m surface buffer can absorb a bridge/tunnel node
                exclusion = zero_nodes.buffer(2e-3).union_all()
                merged_pos = merged_pos.difference(exclusion)
            if merged_pos is not None and not merged_pos.is_empty:
                if hasattr(merged_pos, "geoms"):
                    cluster_geoms.extend(list(merged_pos.geoms))
                else:
                    cluster_geoms.append(merged_pos)

        if len(zero_nodes) > 0:
            # Give each 0-tolerance node a tiny 1mm singleton polygon so `within`
            # spatial join maps each protected node strictly to its own cluster
            cluster_geoms.extend(list(zero_nodes.buffer(1e-3).geometry))

        return gpd.GeoSeries(cluster_geoms, crs=G.graph["crs"])

    ox.simplification._merge_nodes_geometric = _safe_merge_nodes_geometric
    try:
        G_cons = ox.simplification.consolidate_intersections(
            G_proj,
            tolerance=node_tolerances,
            rebuild_graph=True,
            dead_ends=True,
            reconnect_edges=True,
        )
    finally:
        ox.simplification._merge_nodes_geometric = orig_merge_fn

    print(
        f"      Consolidated graph: {G_cons.number_of_nodes():,} intersections, "
        f"{G_cons.number_of_edges():,} directed edges."
    )
    return G_cons


def keep_largest_scc_and_clean_digraph(
    G_cons: nx.MultiDiGraph,
) -> nx.MultiDiGraph:
    """
    Step 3 (Rule 2):
    - Remove self-loops created by consolidation.
    - Keep only the largest strongly connected component (`nx.strongly_connected_components`)
      so every intersection can reach every other intersection without dead-end traps.
    - Deduplicate parallel edges between identical `(u, v)` pairs (keeping the shortest
      edge) so `(u, v)` uniquely defines a directed street segment (`DiGraph` topology).
    """
    print("[3/5] Filtering to largest Strongly Connected Component & cleaning directed edges...")
    G = G_cons.copy()

    # Remove self-loops (u == v)
    self_loops = list(nx.selfloop_edges(G, keys=True))
    if self_loops:
        G.remove_edges_from(self_loops)

    # Keep largest strongly connected component
    sccs = list(nx.strongly_connected_components(G))
    if not sccs:
        raise RuntimeError("Graph has no strongly connected components!")
    largest_scc = max(sccs, key=len)
    G_scc = G.subgraph(largest_scc).copy()

    # Deduplicate parallel edges between any (u, v) pair by keeping minimum length
    # so the graph has strict DiGraph topology (at most one edge A -> B, separate from B -> A)
    G_clean = nx.MultiDiGraph()
    G_clean.graph.update(G_scc.graph)

    # Relabel node IDs to clean contiguous integers 0 .. M-1 or preserve clean integer IDs
    sorted_nodes = sorted(G_scc.nodes())
    for n in sorted_nodes:
        G_clean.add_node(int(n), **G_scc.nodes[n])

    best_edges: dict[tuple[int, int], dict[str, Any]] = {}
    for u, v, _k, data in G_scc.edges(keys=True, data=True):
        u_int, v_int = int(u), int(v)
        if u_int == v_int:
            continue
        geom = data.get("geometry")
        length_val = float(geom.length) if geom is not None else float(data.get("length", 0.0))
        pair = (u_int, v_int)
        if pair not in best_edges or length_val < best_edges[pair]["_sort_len"]:
            edge_copy = dict(data)
            edge_copy["_sort_len"] = length_val
            best_edges[pair] = edge_copy

    for (u_int, v_int), edge_attr in sorted(best_edges.items()):
        edge_attr.pop("_sort_len", None)
        G_clean.add_edge(u_int, v_int, key=0, **edge_attr)

    # Verify strongly connected after deduplication
    sccs_after = list(nx.strongly_connected_components(G_clean))
    if len(sccs_after) > 1:
        largest_after = max(sccs_after, key=len)
        G_clean = G_clean.subgraph(largest_after).copy()

    assert nx.is_strongly_connected(G_clean), "Cleaned graph must be strongly connected!"
    print(
        f"      Largest SCC retained: {G_clean.number_of_nodes():,} intersections, "
        f"{G_clean.number_of_edges():,} unique directed street segments."
    )
    return G_clean


def enrich_network_features(
    G_utm: nx.MultiDiGraph,
) -> tuple[nx.MultiDiGraph, gpd.GeoDataFrame, gpd.GeoDataFrame]:
    """
    Step 4 (Rule 3): Add standardized street segment features and node coordinates.
    Edge features:
      - `edge_id` (0 to N-1)
      - `u` (start node), `v` (end node)
      - `name` (street name)
      - `highway` (road type: motorway, trunk, primary, secondary, tertiary, residential, etc.)
      - `length_m` (length in meters, computed in EPSG:32636)
      - `lanes` (integer lane count with road-class defaults)
      - `free_flow_speed_kph` (speed in km/h with road-class defaults)
      - `free_flow_time_sec` (`length_m / (free_flow_speed_kph / 3.6)`)
      - `is_bridge` (bool) and `is_tunnel` (bool)
    """
    print("[4/5] Computing standardized road segment features and WGS84/UTM geometries...")

    # Project a copy to WGS84 (EPSG:4326) so we have lon/lat geometries for GeoJSON & Folium
    G_wgs84 = ox.project_graph(G_utm, to_crs=WGS84_CRS)

    # Build clean Nodes GeoDataFrame
    node_records: list[dict[str, Any]] = []
    for node_id in sorted(G_wgs84.nodes()):
        n_wgs = G_wgs84.nodes[node_id]
        n_utm = G_utm.nodes[node_id]
        lon = round(float(n_wgs["x"]), 7)
        lat = round(float(n_wgs["y"]), 7)
        x_utm = round(float(n_utm["x"]), 3)
        y_utm = round(float(n_utm["y"]), 3)
        street_count = int(n_wgs.get("street_count", G_wgs84.degree(node_id)))
        osmid_orig = str(n_wgs.get("osmid_original", node_id))

        # Update graph node attributes to clean serializable scalars
        G_wgs84.nodes[node_id].clear()
        G_wgs84.nodes[node_id].update(
            {
                "x": lon,
                "y": lat,
                "lon": lon,
                "lat": lat,
                "x_utm": x_utm,
                "y_utm": y_utm,
                "street_count": street_count,
                "osmid_original": osmid_orig,
            }
        )

        node_records.append(
            {
                "node_id": int(node_id),
                "lon": lon,
                "lat": lat,
                "x_utm": x_utm,
                "y_utm": y_utm,
                "street_count": street_count,
                "osmid_original": osmid_orig,
                "geometry": Point(lon, lat),
            }
        )

    nodes_gdf = gpd.GeoDataFrame(node_records, geometry="geometry", crs=WGS84_CRS)

    # Build clean Edges GeoDataFrame and update graph edges
    edge_records: list[dict[str, Any]] = []
    sorted_edges = sorted(G_wgs84.edges(keys=True), key=lambda e: (int(e[0]), int(e[1])))

    for edge_id, (u, v, k) in enumerate(sorted_edges):
        raw_wgs = dict(G_wgs84.edges[u, v, k])
        raw_utm = dict(G_utm.edges[u, v, k])

        # Metric length from UTM geometry or attribute
        utm_geom = raw_utm.get("geometry")
        if utm_geom is not None and not utm_geom.is_empty:
            length_m = float(utm_geom.length)
        else:
            length_m = float(raw_utm.get("length", 1.0))
        length_m = max(0.1, round(length_m, 3))

        # WGS84 LineString geometry
        wgs_geom = raw_wgs.get("geometry")
        if wgs_geom is None or wgs_geom.is_empty:
            u_pt = (G_wgs84.nodes[u]["x"], G_wgs84.nodes[u]["y"])
            v_pt = (G_wgs84.nodes[v]["x"], G_wgs84.nodes[v]["y"])
            wgs_geom = LineString([u_pt, v_pt])

        highway_cls = normalize_highway_tag(raw_wgs.get("highway"))
        street_name = normalize_street_name(raw_wgs.get("name"))
        lanes = parse_lanes(raw_wgs.get("lanes"), highway_cls)
        free_flow_speed_kph = parse_free_flow_speed_kph(
            raw_wgs.get("maxspeed"), highway_cls
        )
        speed_mps = free_flow_speed_kph / 3.6
        free_flow_time_sec = round(length_m / speed_mps, 3)

        is_bridge = bool(is_truthy_structure_tag(raw_wgs.get("bridge")))
        is_tunnel = bool(is_truthy_structure_tag(raw_wgs.get("tunnel")))

        clean_edge_attrs = {
            "edge_id": int(edge_id),
            "u": int(u),
            "v": int(v),
            "name": street_name,
            "highway": highway_cls,
            "length": length_m,
            "length_m": length_m,
            "lanes": int(lanes),
            "free_flow_speed_kph": float(free_flow_speed_kph),
            "free_flow_time_sec": float(free_flow_time_sec),
            "is_bridge": is_bridge,
            "is_tunnel": is_tunnel,
            "geometry": wgs_geom,
            "osm_way_ids": json.dumps(raw_wgs.get("osmid", [])),
            "source_oneway": str(raw_wgs.get("oneway", "")),
            "source_layer": str(raw_wgs.get("layer", "0")),
        }

        G_wgs84.edges[u, v, k].clear()
        G_wgs84.edges[u, v, k].update(clean_edge_attrs)

        edge_records.append(clean_edge_attrs)

    edges_gdf = gpd.GeoDataFrame(edge_records, geometry="geometry", crs=WGS84_CRS)
    return G_wgs84, nodes_gdf, edges_gdf


# ---------------------------------------------------------------------------
# 4. Saving Outputs & Interactive Folium Map
# ---------------------------------------------------------------------------

def compute_sample_routes(
    G: nx.MultiDiGraph,
    routes_spec: list[dict[str, Any]] = SAMPLE_ROUTES,
) -> list[dict[str, Any]]:
    """
    Compute shortest-time routes (`weight="free_flow_time_sec"`) across Greater Beirut
    to verify routing connectivity and display on the interactive map.
    """
    computed_routes: list[dict[str, Any]] = []
    for spec in routes_spec:
        orig_lat, orig_lon = spec["origin_latlon"]
        dest_lat, dest_lon = spec["dest_latlon"]

        orig_node = int(ox.distance.nearest_nodes(G, X=orig_lon, Y=orig_lat))
        dest_node = int(ox.distance.nearest_nodes(G, X=dest_lon, Y=dest_lat))

        node_path = nx.shortest_path(
            G, source=orig_node, target=dest_node, weight="free_flow_time_sec"
        )

        total_length_m = 0.0
        total_time_sec = 0.0
        route_coords_latlon: list[tuple[float, float]] = []
        edge_ids: list[int] = []

        for idx in range(len(node_path) - 1):
            u_node = node_path[idx]
            v_node = node_path[idx + 1]
            edge_data = G.edges[u_node, v_node, 0]
            total_length_m += float(edge_data["length_m"])
            total_time_sec += float(edge_data["free_flow_time_sec"])
            edge_ids.append(int(edge_data["edge_id"]))

            geom: LineString = edge_data["geometry"]
            seg_latlon = [( float(lat), float(lon) ) for lon, lat in geom.coords]
            if route_coords_latlon and seg_latlon[0] == route_coords_latlon[-1]:
                route_coords_latlon.extend(seg_latlon[1:])
            else:
                route_coords_latlon.extend(seg_latlon)

        computed_routes.append(
            {
                **spec,
                "orig_node": orig_node,
                "dest_node": dest_node,
                "num_nodes": len(node_path),
                "num_segments": len(edge_ids),
                "distance_km": round(total_length_m / 1000.0, 2),
                "travel_time_min": round(total_time_sec / 60.0, 1),
                "coords_latlon": route_coords_latlon,
            }
        )
    return computed_routes


def build_folium_preview_map(
    edges_gdf: gpd.GeoDataFrame,
    polygon: Polygon,
    sample_routes: list[dict[str, Any]],
    output_html_path: Path,
) -> None:
    """
    Create an interactive Folium map (`beirut_map_preview.html`) with:
    - All streets color-coded by `highway` class
    - Clickable popups & hover tooltips showing `edge_id`, `name`, `highway`,
      `free_flow_speed_kph`, `lanes`, `length_m`, `free_flow_time_sec`, `is_bridge`, `is_tunnel`
    - 4 sample shortest-path routes overlaid with markers and metrics
    """
    center_lat = 33.8750
    center_lon = 35.5250
    fmap = folium.Map(
        location=[center_lat, center_lon],
        zoom_start=12,
        tiles=None,
        control_scale=True,
        prefer_canvas=True,
    )
    folium.TileLayer(
        tiles="https://{s}.basemaps.cartocdn.com/dark_all/{z}/{x}/{y}{r}.png",
        attr='&copy; <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a> contributors &copy; <a href="https://carto.com/attributions">CARTO</a>',
        name="Dark Map (CARTO)",
        subdomains="abcd",
        max_zoom=20,
    ).add_to(fmap)
    folium.TileLayer(
        tiles="https://{s}.basemaps.cartocdn.com/light_all/{z}/{x}/{y}{r}.png",
        attr='&copy; <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a> contributors &copy; <a href="https://carto.com/attributions">CARTO</a>',
        name="Light Map (CARTO)",
        subdomains="abcd",
        max_zoom=20,
    ).add_to(fmap)
    folium.TileLayer("OpenStreetMap", name="OpenStreetMap").add_to(fmap)

    # 1. Greater Beirut Polygon Boundary
    poly_latlon = [(lat, lon) for lon, lat in polygon.exterior.coords]
    boundary_group = folium.FeatureGroup(name="Greater Beirut Boundary", show=True)
    folium.Polygon(
        locations=poly_latlon,
        color="#00bcd4",
        weight=2.0,
        dash_array="6, 6",
        fill=False,
        tooltip="Greater Beirut Extraction Polygon",
    ).add_to(boundary_group)
    boundary_group.add_to(fmap)

    # 2. Group edges into logical road layers so the browser stays fast and organized
    layer_groups_spec = [
        ("Highways & Trunks (Motorway / Trunk)", {"motorway", "motorway_link", "trunk", "trunk_link"}, True),
        ("Primary & Secondary Arteries", {"primary", "primary_link", "secondary", "secondary_link"}, True),
        ("Tertiary Collector Streets", {"tertiary", "tertiary_link"}, True),
        ("Residential & Local Streets", {"residential", "living_street", "unclassified", "service", "road"}, True),
    ]

    popup_fields = [
        "edge_id",
        "name",
        "highway",
        "free_flow_speed_kph",
        "lanes",
        "length_m",
        "free_flow_time_sec",
        "is_bridge",
        "is_tunnel",
        "u",
        "v",
    ]
    popup_aliases = [
        "Edge ID:",
        "Street Name:",
        "Road Class:",
        "Free-Flow Speed (km/h):",
        "Lanes:",
        "Length (m):",
        "Free-Flow Time (s):",
        "Bridge:",
        "Tunnel:",
        "Start Node (u):",
        "End Node (v):",
    ]

    for layer_title, hw_set, show_default in layer_groups_spec:
        subset = edges_gdf[edges_gdf["highway"].isin(hw_set)].copy()
        if subset.empty:
            continue

        # Simplify geometry slightly (tolerance ~2m = 0.00002 deg) only for HTML rendering size/speed
        subset["geometry"] = subset["geometry"].simplify(0.000015, preserve_topology=True)

        features: list[dict[str, Any]] = []
        for row in subset.itertuples(index=False):
            hw = str(row.highway)
            color = HIGHWAY_COLORS.get(hw, "#8e9eab")
            weight = HIGHWAY_LINE_WEIGHTS.get(hw, 1.3)
            features.append(
                {
                    "type": "Feature",
                    "geometry": mapping(row.geometry),
                    "properties": {
                        "edge_id": int(row.edge_id),
                        "name": str(row.name),
                        "highway": hw,
                        "free_flow_speed_kph": float(row.free_flow_speed_kph),
                        "lanes": int(row.lanes),
                        "length_m": round(float(row.length_m), 1),
                        "free_flow_time_sec": round(float(row.free_flow_time_sec), 1),
                        "is_bridge": bool(row.is_bridge),
                        "is_tunnel": bool(row.is_tunnel),
                        "u": int(row.u),
                        "v": int(row.v),
                        "_color": color,
                        "_weight": weight,
                    },
                }
            )

        geojson_collection = {"type": "FeatureCollection", "features": features}
        fg = folium.FeatureGroup(name=f"{layer_title} ({len(features):,})", show=show_default)
        folium.GeoJson(
            geojson_collection,
            style_function=lambda feat: {
                "color": feat["properties"]["_color"],
                "weight": feat["properties"]["_weight"],
                "opacity": 0.82,
            },
            highlight_function=lambda _feat: {
                "color": "#ffffff",
                "weight": 5.0,
                "opacity": 1.0,
            },
            tooltip=folium.GeoJsonTooltip(
                fields=["name", "highway", "free_flow_speed_kph", "edge_id"],
                aliases=["Street:", "Type:", "Speed (km/h):", "Edge ID:"],
                localize=True,
                sticky=False,
            ),
            popup=folium.GeoJsonPopup(
                fields=popup_fields,
                aliases=popup_aliases,
                localize=True,
                labels=True,
            ),
        ).add_to(fg)
        fg.add_to(fmap)

    # 3. Plot Sample Shortest-Path Routes
    routes_fg = folium.FeatureGroup(name="Sample Shortest-Path Routes (4)", show=True)
    for route in sample_routes:
        route_label = (
            f"<b>{route['name']}</b><br>"
            f"Distance: {route['distance_km']} km<br>"
            f"Free-Flow Time: {route['travel_time_min']} min<br>"
            f"Segments: {route['num_segments']} edges"
        )
        # Halo line for contrast
        folium.PolyLine(
            locations=route["coords_latlon"],
            color="#000000",
            weight=8.0,
            opacity=0.65,
        ).add_to(routes_fg)
        # Main colored route line
        folium.PolyLine(
            locations=route["coords_latlon"],
            color=route["color"],
            weight=4.8,
            opacity=0.98,
            tooltip=f"{route['name']} ({route['distance_km']} km, {route['travel_time_min']} min)",
            popup=folium.Popup(route_label, max_width=320),
        ).add_to(routes_fg)

        # Start & End Markers
        start_lat, start_lon = route["coords_latlon"][0]
        end_lat, end_lon = route["coords_latlon"][-1]
        folium.CircleMarker(
            location=[start_lat, start_lon],
            radius=6,
            color="#ffffff",
            weight=2,
            fill=True,
            fill_color=route["color"],
            fill_opacity=1.0,
            tooltip=f"START: {route['origin_name']} (Node {route['orig_node']})",
        ).add_to(routes_fg)
        folium.CircleMarker(
            location=[end_lat, end_lon],
            radius=6,
            color="#000000",
            weight=2,
            fill=True,
            fill_color=route["color"],
            fill_opacity=1.0,
            tooltip=f"END: {route['dest_name']} (Node {route['dest_node']})",
        ).add_to(routes_fg)

    routes_fg.add_to(fmap)
    folium.LayerControl(collapsed=False).add_to(fmap)

    # 4. Add a floating legend
    legend_html = """
    <div style="
        position: fixed;
        bottom: 28px;
        left: 28px;
        z-index: 9999;
        background: rgba(18, 22, 28, 0.92);
        color: #f1f5f9;
        padding: 14px 16px;
        border-radius: 8px;
        border: 1px solid rgba(255,255,255,0.18);
        font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
        font-size: 12px;
        line-height: 1.5;
        box-shadow: 0 4px 14px rgba(0,0,0,0.45);
        max-width: 310px;
    ">
        <div style="font-weight: 700; font-size: 13px; margin-bottom: 6px; color: #38bdf8;">
            Greater Beirut Road Network
        </div>
        <div style="margin-bottom: 8px; color: #cbd5e1; font-size: 11px;">
            Click any street segment for <code>edge_id</code>, speed, lanes &amp; travel time.
        </div>
        <div><span style="display:inline-block;width:14px;height:3px;background:#e31a1c;margin-right:6px;vertical-align:middle;"></span>Motorway (80 km/h)</div>
        <div><span style="display:inline-block;width:14px;height:3px;background:#ff7f00;margin-right:6px;vertical-align:middle;"></span>Trunk (65 km/h)</div>
        <div><span style="display:inline-block;width:14px;height:3px;background:#f1c40f;margin-right:6px;vertical-align:middle;"></span>Primary (50 km/h)</div>
        <div><span style="display:inline-block;width:14px;height:3px;background:#2ecc71;margin-right:6px;vertical-align:middle;"></span>Secondary (40 km/h)</div>
        <div><span style="display:inline-block;width:14px;height:3px;background:#3498db;margin-right:6px;vertical-align:middle;"></span>Tertiary (30 km/h)</div>
        <div><span style="display:inline-block;width:14px;height:3px;background:#8e9eab;margin-right:6px;vertical-align:middle;"></span>Residential / Local (20 km/h)</div>
        <hr style="border:0;border-top:1px solid rgba(255,255,255,0.15);margin:8px 0;">
        <div style="font-weight: 600; margin-bottom: 4px; color: #f8fafc;">Sample Shortest-Time Routes:</div>
        <div><span style="display:inline-block;width:14px;height:3px;background:#ff0055;margin-right:6px;vertical-align:middle;"></span>Dbayeh &rarr; Downtown</div>
        <div><span style="display:inline-block;width:14px;height:3px;background:#00e5ff;margin-right:6px;vertical-align:middle;"></span>Khalde &rarr; Hamra</div>
        <div><span style="display:inline-block;width:14px;height:3px;background:#76ff03;margin-right:6px;vertical-align:middle;"></span>Baabda &rarr; Achrafieh</div>
        <div><span style="display:inline-block;width:14px;height:3px;background:#d500f9;margin-right:6px;vertical-align:middle;"></span>Mkalles &rarr; Raouche</div>
    </div>
    """
    fmap.get_root().html.add_child(folium.Element(legend_html))
    fmap.save(str(output_html_path))


def save_all_outputs(
    G: nx.MultiDiGraph,
    nodes_gdf: gpd.GeoDataFrame,
    edges_gdf: gpd.GeoDataFrame,
    polygon: Polygon,
    sample_routes: list[dict[str, Any]],
    output_dir: Path = OUTPUT_DIR,
) -> dict[str, Path]:
    """
    Step 5: Save all tabular, geospatial, GraphML, and interactive HTML outputs.
    """
    print(f"[5/5] Saving all outputs to `{output_dir.resolve()}`...")
    output_dir.mkdir(parents=True, exist_ok=True)

    # Required edge columns order
    edge_cols = [
        "edge_id",
        "u",
        "v",
        "name",
        "highway",
        "length_m",
        "lanes",
        "free_flow_speed_kph",
        "free_flow_time_sec",
        "is_bridge",
        "is_tunnel",
    ]
    node_cols = [
        "node_id",
        "lon",
        "lat",
        "x_utm",
        "y_utm",
        "street_count",
        "osmid_original",
    ]

    nodes_csv_path = output_dir / "beirut_nodes.csv"
    edges_csv_path = output_dir / "beirut_edges.csv"
    nodes_parquet_path = output_dir / "beirut_nodes.parquet"
    edges_parquet_path = output_dir / "beirut_edges.parquet"
    nodes_geojson_path = output_dir / "beirut_nodes.geojson"
    edges_geojson_path = output_dir / "beirut_edges.geojson"
    graphml_path = output_dir / "beirut_graph.graphml"
    html_map_path = output_dir / "beirut_map_preview.html"

    # 1. CSVs (with WKT geometry column included for convenience alongside tabular columns)
    nodes_df = pd.DataFrame(nodes_gdf[node_cols])
    edges_df = pd.DataFrame(edges_gdf[edge_cols])
    nodes_df.to_csv(nodes_csv_path, index=False, encoding="utf-8")
    edges_df.to_csv(edges_csv_path, index=False, encoding="utf-8")

    # 2. Parquet (GeoParquet via GeoDataFrame)
    nodes_gdf[node_cols + ["geometry"]].to_parquet(nodes_parquet_path, index=False)
    edges_gdf[edge_cols + ["geometry"]].to_parquet(edges_parquet_path, index=False)

    # 3. GeoJSON
    nodes_gdf[node_cols + ["geometry"]].to_file(nodes_geojson_path, driver="GeoJSON")
    edges_gdf[edge_cols + ["geometry"]].to_file(edges_geojson_path, driver="GeoJSON")

    # 4. GraphML (compatible with both ox.load_graphml and nx.read_graphml)
    ox.save_graphml(G, filepath=graphml_path)

    # 5. Interactive Folium HTML Map
    build_folium_preview_map(
        edges_gdf=edges_gdf,
        polygon=polygon,
        sample_routes=sample_routes,
        output_html_path=html_map_path,
    )

    return {
        "nodes_csv": nodes_csv_path,
        "edges_csv": edges_csv_path,
        "nodes_parquet": nodes_parquet_path,
        "edges_parquet": edges_parquet_path,
        "nodes_geojson": nodes_geojson_path,
        "edges_geojson": edges_geojson_path,
        "graphml": graphml_path,
        "html_map": html_map_path,
    }


def print_summary(
    nodes_gdf: gpd.GeoDataFrame,
    edges_gdf: gpd.GeoDataFrame,
    sample_routes: list[dict[str, Any]],
    saved_paths: dict[str, Path],
    elapsed_sec: float,
) -> None:
    """Print a comprehensive summary of the extracted Greater Beirut road network."""
    total_nodes = len(nodes_gdf)
    total_edges = len(edges_gdf)
    total_km = edges_gdf["length_m"].sum() / 1000.0
    num_bridges = int(edges_gdf["is_bridge"].sum())
    num_tunnels = int(edges_gdf["is_tunnel"].sum())

    print("\n" + "=" * 72)
    print(" GREATER BEIRUT ROAD NETWORK SUMMARY (STEP 1 COMPLETE)")
    print("=" * 72)
    print(f"  Total Intersections (Nodes)          : {total_nodes:,}")
    print(f"  Total Directed Street Segments       : {total_edges:,}")
    print(f"  Total Directed Road Length           : {total_km:,.2f} km")
    print(f"  Bridge Segments (`is_bridge=True`)   : {num_bridges:,}")
    print(f"  Tunnel Segments (`is_tunnel=True`)   : {num_tunnels:,}")
    print(f"  Processing Time                      : {elapsed_sec:.1f} sec")
    print("-" * 72)
    print("  Breakdown by Road Type (`highway`):")
    hw_summary = (
        edges_gdf.groupby("highway")
        .agg(
            segments=("edge_id", "count"),
            length_km=("length_m", lambda s: s.sum() / 1000.0),
            avg_speed_kph=("free_flow_speed_kph", "mean"),
            avg_lanes=("lanes", "mean"),
        )
        .sort_values("length_km", ascending=False)
    )
    for hw_name, row in hw_summary.iterrows():
        print(
            f"    - {str(hw_name):<16}: {int(row['segments']):>6,} segments | "
            f"{row['length_km']:>7.2f} km | "
            f"avg {row['avg_speed_kph']:>4.1f} km/h | "
            f"avg {row['avg_lanes']:>3.1f} lanes"
        )
    print("-" * 72)
    print("  Verified Sample Shortest-Path Routes (by Free-Flow Travel Time):")
    for r in sample_routes:
        print(
            f"    * {r['name']}\n"
            f"      Node {r['orig_node']} -> Node {r['dest_node']} | "
            f"{r['distance_km']:.2f} km | {r['travel_time_min']:.1f} min | "
            f"{r['num_segments']} street segments"
        )
    print("-" * 72)
    print("  Saved Output Files:")
    for label, path in saved_paths.items():
        size_mb = path.stat().st_size / (1024 * 1024)
        print(f"    - {label:<15}: {path} ({size_mb:.2f} MB)")
    print("=" * 72 + "\n")


def main() -> None:
    start_ts = time.perf_counter()

    # 1. Download raw drivable road network for Greater Beirut
    G_raw, polygon = download_beirut_drive_network()

    # Save complete original geometry/provenance before any routing-only cleanup.
    # Use a versioned directory so old graph IDs/reviews are never overwritten.
    raw_output = OUTPUT_DIR / ("monitoring_" + time.strftime("%Y%m%dT%H%M%S"))
    export_osmnx_snapshots(G_raw, raw_output)
    print(f"Original monitoring geometry and directed routing snapshot: {raw_output}")

    # 2. Project to UTM (EPSG:32636) and consolidate intersections (15m, 0m for bridges/tunnels)
    G_cons = consolidate_intersections_preserving_bridges(G_raw)

    # 3. Filter to largest strongly connected component & deduplicate parallel edges
    G_clean_utm = keep_largest_scc_and_clean_digraph(G_cons)

    # 4. Compute standardized edge & node features
    G_final, nodes_gdf, edges_gdf = enrich_network_features(G_clean_utm)

    # 5. Compute sample shortest-path routes & save all artifacts
    sample_routes = compute_sample_routes(G_final)
    saved_paths = save_all_outputs(
        G=G_final,
        nodes_gdf=nodes_gdf,
        edges_gdf=edges_gdf,
        polygon=polygon,
        sample_routes=sample_routes,
    )

    elapsed = time.perf_counter() - start_ts
    print_summary(
        nodes_gdf=nodes_gdf,
        edges_gdf=edges_gdf,
        sample_routes=sample_routes,
        saved_paths=saved_paths,
        elapsed_sec=elapsed,
    )


if __name__ == "__main__":
    main()

