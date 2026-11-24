"""Build Greater Beirut directed corridors: 30 backbone spines + Stratified Greedy coverage.

Retains all 15 bidirectional core corridors (`c01`–`c15`, 30 directed routes) unchanged and
adds stratified greedy weighted maximum-coverage corridors across uncovered Beirut arteries
(`motorway`/`trunk`/`primary`/`secondary`) and high-density urban `tertiary` connectors, while
blacklisting residential alleys. Checkpoints sit at directed edge midpoints with exact compass
bearings (0-359 deg) so routing APIs snap cleanly to the intended carriageway.

Run:
    python -m traffic_sensing.beirut_corridors
"""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import math
import os
from pathlib import Path
from typing import Any

os.environ.setdefault("MPLCONFIGDIR", "/tmp/traffic-sensing-matplotlib")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx

from .road_graph import DEFAULT_GRAPH, haversine_m, load_road_graph
from .route_candidates import routing_projection

DEFAULT_CORRIDORS_PATH = Path(__file__).resolve().parent.parent / "config" / "beirut_corridors.json"
DEFAULT_OUTPUT_DIR = Path(__file__).resolve().parent.parent / "outputs" / "beirut_corridors"

# 10 major Greater Beirut highway/arterial spines, routed in BOTH directions (20 total)
# Guide coordinates are (lat, lon) strictly inside the frozen Greater Beirut graph extent.
BEIRUT_SPINE_SPECS: list[dict[str, Any]] = [
    {
        "spine_id": "c01_north_coastal",
        "name": "North Coastal Highway (Dbayeh <-> Charles Helou)",
        "sector": "north_corridor",
        "target_checkpoints": 9,
        "forward_dir": "inbound",
        "reverse_dir": "outbound",
        "guides": [
            (33.9365, 35.5915),
            (33.9165, 35.5865),
            (33.9035, 35.5750),
            (33.8955, 35.5495),
            (33.8985, 35.5150),
        ],
    },
    {
        "spine_id": "c02_south_airport",
        "name": "South / Airport Highway (Khalde <-> Salim Salam)",
        "sector": "south_airport",
        "target_checkpoints": 9,
        "forward_dir": "inbound",
        "reverse_dir": "outbound",
        "guides": [
            (33.7860, 35.4835),
            (33.8190, 35.4885),
            (33.8440, 35.4950),
            (33.8715, 35.5025),
            (33.8880, 35.5045),
        ],
    },
    {
        "spine_id": "c03_ring_hamra",
        "name": "Central Ring & Hamra Spine (Downtown <-> Raouche)",
        "sector": "central_coast",
        "target_checkpoints": 8,
        "forward_dir": "westbound",
        "reverse_dir": "eastbound",
        "guides": [
            (33.8962, 35.5073),
            (33.8935, 35.4995),
            (33.8965, 35.4860),
            (33.8905, 35.4725),
        ],
    },
    {
        "spine_id": "c04_corniche_seaside",
        "name": "Beirut Seaside Corniche (Ain el Mreisseh <-> Ouzai)",
        "sector": "central_coast",
        "target_checkpoints": 9,
        "forward_dir": "southbound",
        "reverse_dir": "northbound",
        "guides": [
            (33.9005, 35.4895),
            (33.8985, 35.4745),
            (33.8860, 35.4740),
            (33.8730, 35.4820),
            (33.8495, 35.4840),
        ],
    },
    {
        "spine_id": "c05_damascus_rd",
        "name": "Damascus Road Artery (Sodeco <-> Hazmieh <-> Baabda)",
        "sector": "east_suburbs",
        "target_checkpoints": 9,
        "forward_dir": "eastbound",
        "reverse_dir": "westbound",
        "guides": [
            (33.8930, 35.5085),
            (33.8805, 35.5145),
            (33.8710, 35.5235),
            (33.8540, 35.5390),
            (33.8355, 35.5435),
        ],
    },
    {
        "spine_id": "c06_achrafieh",
        "name": "Achrafieh / Sassine Corridor (Charles Helou <-> Sin el Fil)",
        "sector": "central_coast",
        "target_checkpoints": 8,
        "forward_dir": "eastbound",
        "reverse_dir": "westbound",
        "guides": [
            (33.8965, 35.5175),
            (33.8883, 35.5206),
            (33.8810, 35.5270),
            (33.8715, 35.5380),
        ],
    },
    {
        "spine_id": "c07_mkalles",
        "name": "Dora - Sin el Fil - Mkalles - Hazmieh Spine",
        "sector": "east_suburbs",
        "target_checkpoints": 8,
        "forward_dir": "southbound",
        "reverse_dir": "northbound",
        "guides": [
            (33.8950, 35.5495),
            (33.8800, 35.5425),
            (33.8685, 35.5540),
            (33.8545, 35.5445),
        ],
    },
    {
        "spine_id": "c08_mazraa",
        "name": "Corniche El Mazraa Cross-Town (UNESCO <-> Tayouneh)",
        "sector": "central_coast",
        "target_checkpoints": 8,
        "forward_dir": "eastbound",
        "reverse_dir": "westbound",
        "guides": [
            (33.8835, 35.4835),
            (33.8795, 35.4955),
            (33.8770, 35.5065),
            (33.8725, 35.5155),
        ],
    },
    {
        "spine_id": "c09_inland_south",
        "name": "Inland Southern Corridor (Tayouneh <-> Hadath <-> Khalde)",
        "sector": "south_airport",
        "target_checkpoints": 9,
        "forward_dir": "southbound",
        "reverse_dir": "northbound",
        "guides": [
            (33.8705, 35.5150),
            (33.8445, 35.5240),
            (33.8165, 35.5150),
            (33.7885, 35.4890),
        ],
    },
    {
        "spine_id": "c10_inland_northeast",
        "name": "Inland Metn Corridor (Antelias <-> Jdeideh <-> Sin el Fil)",
        "sector": "east_suburbs",
        "target_checkpoints": 9,
        "forward_dir": "inbound",
        "reverse_dir": "outbound",
        "guides": [
            (33.9280, 35.5960),
            (33.9045, 35.5815),
            (33.8905, 35.5585),
            (33.8725, 35.5370),
        ],
    },
    {
        "spine_id": "c11_emile_lahoud",
        "name": "Emile Lahoud & Pierre Gemayel Highway (Karantina <-> Hazmieh)",
        "sector": "east_suburbs",
        "target_checkpoints": 9,
        "forward_dir": "southbound",
        "reverse_dir": "northbound",
        "guides": [
            (33.8980, 35.5335),
            (33.8895, 35.5325),
            (33.8760, 35.5370),
            (33.8615, 35.5390),
            (33.8490, 35.5520),
        ],
    },
    {
        "spine_id": "c12_metn_express",
        "name": "Metn Express & Mansourieh Corridor (Nahr el Mot <-> Mansourieh <-> Broummana)",
        "sector": "east_suburbs",
        "target_checkpoints": 9,
        "forward_dir": "eastbound",
        "reverse_dir": "westbound",
        "guides": [
            (33.8975, 35.5625),
            (33.8920, 35.5800),
            (33.8760, 35.5815),
            (33.8610, 35.5875),
            (33.8540, 35.5660),
        ],
    },
    {
        "spine_id": "c13_hadi_nasrallah",
        "name": "Hadi Nasrallah & Ghobeiry Spine (Cola <-> Haret Hreik <-> Choueifat)",
        "sector": "south_airport",
        "target_checkpoints": 9,
        "forward_dir": "southbound",
        "reverse_dir": "northbound",
        "guides": [
            (33.8775, 35.4985),
            (33.8625, 35.5050),
            (33.8465, 35.5145),
            (33.8295, 35.5125),
            (33.8125, 35.4980),
        ],
    },
    {
        "spine_id": "c14_verdun_badaro",
        "name": "Verdun - Sports City - Badaro - Adlieh Cross-Town",
        "sector": "central_coast",
        "target_checkpoints": 8,
        "forward_dir": "eastbound",
        "reverse_dir": "westbound",
        "guides": [
            (33.8855, 35.4795),
            (33.8715, 35.4910),
            (33.8665, 35.5060),
            (33.8755, 35.5190),
            (33.8825, 35.5295),
        ],
    },
    {
        "spine_id": "c15_sea_rd_bikfaya",
        "name": "Sea Road & Antelias-Bikfaya Parallel (Bourj Hammoud <-> Jal el Dib <-> Bikfaya Rd)",
        "sector": "north_corridor",
        "target_checkpoints": 9,
        "forward_dir": "outbound",
        "reverse_dir": "inbound",
        "guides": [
            (33.8935, 35.5415),
            (33.8990, 35.5615),
            (33.9110, 35.5815),
            (33.9200, 35.6010),
            (33.9265, 35.6165),
        ],
    },
]

MAJOR_HIGHWAY_TYPES = {
    "motorway",
    "motorway_link",
    "trunk",
    "trunk_link",
    "primary",
    "primary_link",
    "secondary",
    "secondary_link",
}

STRATUM1_HIGHWAYS = frozenset(MAJOR_HIGHWAY_TYPES)
STRATUM2_HIGHWAYS = frozenset({"tertiary", "tertiary_link"})
BLACKLIST_HIGHWAYS = frozenset({"residential", "unclassified", "living_street", "service", "track", "road"})
STRATUM1_WEIGHTS: dict[str, float] = {
    "motorway": 1.6,
    "trunk": 1.5,
    "primary": 1.4,
    "secondary": 1.3,
    "motorway_link": 0.6,
    "trunk_link": 0.6,
    "primary_link": 0.6,
    "secondary_link": 0.6,
}
STRATUM2_WEIGHTS: dict[str, float] = {
    "tertiary": 1.0,
    "tertiary_link": 0.8,
}
URBAN_TERTIARY_BOX = (33.835, 33.912, 35.470, 35.585)  # (min_lat, max_lat, min_lon, max_lon)
# Greedy candidates pruned after live evening rush-hour probe-coverage audit (<15% probe on tertiary, <5% on arterial)
PRUNED_GREEDY_CORRIDOR_IDS: frozenset[str] = frozenset(
    {
        "g20_art_northbound",
        "g21_art_eastbound",
        "g25_art_eastbound",
        "g26_tert_westbound",
        "g27_tert_westbound",
        "g28_tert_eastbound",
        "g29_tert_northbound",
        "g31_tert_southbound",
        "g35_tert_eastbound",
        "g40_tert_southbound",
        "g42_tert_westbound",
        "g43_tert_westbound",
    }
)


def classify_road_class(highway: str) -> str:
    """Map an OSM highway string into coarse modeling tiers (`arterial`, `tertiary`, `local`)."""
    hw = str(highway).lower()
    if hw in STRATUM1_HIGHWAYS:
        return "arterial"
    if hw in STRATUM2_HIGHWAYS:
        return "tertiary"
    return "local"


def compute_edge_midpoint_and_bearing(geometry) -> tuple[float, float, int]:
    """Return (lat, lon, bearing_deg) at the exact midpoint along a LineString."""
    midpoint = geometry.interpolate(0.5, normalized=True)
    p1 = geometry.interpolate(0.45, normalized=True)
    p2 = geometry.interpolate(0.55, normalized=True)
    if p1.x == p2.x and p1.y == p2.y:
        coords = list(geometry.coords)
        lon1, lat1 = coords[0]
        lon2, lat2 = coords[-1]
    else:
        lon1, lat1 = p1.x, p1.y
        lon2, lat2 = p2.x, p2.y

    dlon = math.radians(lon2 - lon1)
    r_lat1, r_lat2 = math.radians(lat1), math.radians(lat2)
    y = math.sin(dlon) * math.cos(r_lat2)
    x = math.cos(r_lat1) * math.sin(r_lat2) - math.sin(r_lat1) * math.cos(r_lat2) * math.cos(dlon)
    bearing = int(round(math.degrees(math.atan2(y, x))) % 360)
    return round(float(midpoint.y), 6), round(float(midpoint.x), 6), bearing


def _candidate_nodes_near(
    route_graph: nx.DiGraph,
    network_graph,
    lat: float,
    lon: float,
    k: int = 12,
    radius_m: float = 650.0,
) -> list[tuple[int, float]]:
    """Return top-k routable nodes near (lat, lon), preferring major highway/arterial nodes."""
    scored: list[tuple[float, float, int]] = []
    for nid in route_graph.nodes:
        if route_graph.out_degree(nid) == 0 or route_graph.in_degree(nid) == 0:
            continue
        ndata = network_graph.nodes[nid]
        dist = haversine_m((lon, lat), (ndata["lon"], ndata["lat"]))
        if dist <= radius_m:
            is_major = any(
                str(d.get("highway", "")) in MAJOR_HIGHWAY_TYPES
                for _, _, d in list(network_graph.out_edges(nid, data=True))
                + list(network_graph.in_edges(nid, data=True))
            )
            penalty = 0.0 if is_major else 160.0
            scored.append((dist + penalty, dist, nid))
    if len(scored) < 3:
        scored = []
        for nid in route_graph.nodes:
            if route_graph.out_degree(nid) == 0 or route_graph.in_degree(nid) == 0:
                continue
            ndata = network_graph.nodes[nid]
            dist = haversine_m((lon, lat), (ndata["lon"], ndata["lat"]))
            scored.append((dist, dist, nid))
    scored.sort(key=lambda item: (item[0], item[2]))
    return [(nid, dist) for _, dist, nid in scored[:k]]


def _route_through_guides(
    route_graph: nx.DiGraph,
    network_graph,
    guides: list[tuple[float, float]],
) -> list[int]:
    """Use Viterbi shortest-path DP over top-k candidate nodes per guide stop.

    Evaluating multiple candidate nodes near each guide coordinate prevents divided-highway
    snapping from landing on the opposite carriageway and introducing U-turn loops.
    """
    layers = [_candidate_nodes_near(route_graph, network_graph, lat, lon, k=12) for lat, lon in guides]
    # dp state: node_id -> (total_cost, accumulated_edge_ids)
    dp: dict[int, tuple[float, list[int]]] = {
        nid: (dist / 8.0, []) for nid, dist in layers[0]
    }

    for layer_idx in range(1, len(layers)):
        next_dp: dict[int, tuple[float, list[int]]] = {}
        dest_nodes = {nid: dist for nid, dist in layers[layer_idx]}
        for src_node, (src_cost, prev_edges) in dp.items():
            dists, paths = nx.single_source_dijkstra(route_graph, source=src_node, weight="cost")
            prev_set = set(prev_edges)
            for dst_node, dst_snap_dist in dest_nodes.items():
                if dst_node not in dists:
                    continue
                node_path = paths[dst_node]
                seg_edges = [int(route_graph[u][v]["edge_id"]) for u, v in zip(node_path, node_path[1:])]
                overlap_penalty = 45.0 * len(prev_set & set(seg_edges))
                total_cost = src_cost + float(dists[dst_node]) + (dst_snap_dist / 8.0) + overlap_penalty
                if dst_node not in next_dp or total_cost < next_dp[dst_node][0]:
                    next_dp[dst_node] = (total_cost, prev_edges + seg_edges)
        if not next_dp:
            raise ValueError(f"Disconnected guide layer {layer_idx} while routing corridor")
        dp = next_dp

    _, best_edges = min(dp.values(), key=lambda item: item[0])
    if len(best_edges) < 4:
        raise ValueError(f"Routed spine only produced {len(best_edges)} edges; expected >= 4")
    return best_edges


def _pick_mid_segment_checkpoints(
    network,
    spine_edge_ids: list[int],
    target_checkpoints: int,
    min_edge_length_m: float = 60.0,
    avoid_highways: frozenset[str] | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Pick evenly spaced mid-segment checkpoints (>= 30m from junctions where possible) and build legs."""
    num_edges = len(spine_edge_ids)
    if not 4 <= target_checkpoints <= 10:
        raise ValueError("target_checkpoints must be between 4 and 10 (compatible with both Mapbox & Apify)")

    cum_dist = [0.0]
    edge_objs = []
    for eid in spine_edge_ids:
        data = network.graph.edges[network.edge_index[eid]]
        edge_objs.append(data)
        cum_dist.append(cum_dist[-1] + float(data["length_m"]))
    total_dist = cum_dist[-1]

    # Pick unique edge indices spaced along cumulative distance
    chosen_indices: list[int] = []
    for k in range(target_checkpoints):
        if k == 0:
            target_d = min(total_dist * 0.03, 150.0)
        elif k == target_checkpoints - 1:
            target_d = max(total_dist * 0.97, total_dist - 150.0)
        else:
            frac = k / (target_checkpoints - 1)
            target_d = frac * total_dist

        # Search nearby window for an edge with length_m >= min_edge_length_m (so midpoint >= 30m from junctions)
        best_idx = None
        best_score = float("inf")
        min_allowed = chosen_indices[-1] + 1 if chosen_indices else 0
        max_allowed = num_edges - (target_checkpoints - k)
        if min_allowed > max_allowed:
            min_allowed = min(chosen_indices[-1] + 1 if chosen_indices else 0, num_edges - 1)
            max_allowed = num_edges - 1

        for idx in range(min_allowed, max_allowed + 1):
            mid_d = 0.5 * (cum_dist[idx] + cum_dist[idx + 1])
            length_m = float(edge_objs[idx]["length_m"])
            # Strongly prefer edges >= 60m (or >= 45m) so midpoint sits safely away from intersections
            short_penalty = 0.0 if length_m >= min_edge_length_m else (min_edge_length_m - length_m) * 40.0
            hw = str(edge_objs[idx].get("highway", "")).lower()
            avoid_penalty = 50_000.0 if (avoid_highways and hw in avoid_highways) else 0.0
            score = abs(mid_d - target_d) + short_penalty + avoid_penalty
            if score < best_score:
                best_score = score
                best_idx = idx

        if best_idx is None:
            raise ValueError("Failed to place non-overlapping mid-segment checkpoints")
        chosen_indices.append(best_idx)

    checkpoints: list[dict[str, Any]] = []
    for cp_idx, edge_pos in enumerate(chosen_indices):
        eid = spine_edge_ids[edge_pos]
        edata = edge_objs[edge_pos]
        lat, lon, bearing = compute_edge_midpoint_and_bearing(edata["geometry"])
        u, v, _ = network.edge_index[eid]
        u_pt = (network.graph.nodes[u]["lon"], network.graph.nodes[u]["lat"])
        v_pt = (network.graph.nodes[v]["lon"], network.graph.nodes[v]["lat"])
        min_junc_dist = min(haversine_m((lon, lat), u_pt), haversine_m((lon, lat), v_pt))
        checkpoints.append(
            {
                "checkpoint_index": cp_idx,
                "edge_id": int(eid),
                "edge_name": str(edata.get("name", "")),
                "highway": str(edata.get("highway", "unknown")),
                "edge_length_m": round(float(edata["length_m"]), 2),
                "min_junction_clearance_m": round(float(min_junc_dist), 2),
                "lat": lat,
                "lon": lon,
                "bearing_deg": bearing,
            }
        )

    legs: list[dict[str, Any]] = []
    for i in range(len(chosen_indices) - 1):
        start_pos = chosen_indices[i]
        end_pos = chosen_indices[i + 1]
        leg_slice = spine_edge_ids[start_pos : end_pos + 1]
        # Half of start & end edges + full interior edges
        leg_dist = 0.0
        leg_ff_sec = 0.0
        hw_counts: Counter[str] = Counter()
        for pos in range(start_pos, end_pos + 1):
            factor = 0.5 if pos in (start_pos, end_pos) else 1.0
            d = edge_objs[pos]
            leg_dist += factor * float(d["length_m"])
            leg_ff_sec += factor * float(d.get("free_flow_time_sec", d["length_m"] / 8.33))
            hw_counts[str(d.get("highway", "unknown"))] += float(d["length_m"])

        dom_hw = hw_counts.most_common(1)[0][0] if hw_counts else "unknown"
        cp_a = checkpoints[i]
        cp_b = checkpoints[i + 1]
        legs.append(
            {
                "leg_index": i,
                "start_checkpoint": i,
                "end_checkpoint": i + 1,
                "start_lat": cp_a["lat"],
                "start_lon": cp_a["lon"],
                "start_bearing": cp_a["bearing_deg"],
                "end_lat": cp_b["lat"],
                "end_lon": cp_b["lon"],
                "end_bearing": cp_b["bearing_deg"],
                "expected_distance_m": round(leg_dist, 1),
                "expected_free_flow_sec": round(leg_ff_sec, 1),
                "dominant_highway": dom_hw,
                "road_class": classify_road_class(dom_hw),
                "edge_ids": leg_slice,
            }
        )

    return checkpoints, legs


def _infer_cardinal_direction(lat1: float, lon1: float, lat2: float, lon2: float) -> str:
    """Infer primary cardinal flow direction between corridor endpoints."""
    dlon = math.radians(lon2 - lon1)
    r_lat1, r_lat2 = math.radians(lat1), math.radians(lat2)
    y = math.sin(dlon) * math.cos(r_lat2)
    x = math.cos(r_lat1) * math.sin(r_lat2) - math.sin(r_lat1) * math.cos(r_lat2) * math.cos(dlon)
    deg = math.degrees(math.atan2(y, x)) % 360.0
    if 45.0 <= deg < 135.0:
        return "eastbound"
    if 135.0 <= deg < 225.0:
        return "southbound"
    if 225.0 <= deg < 315.0:
        return "westbound"
    return "northbound"


def _infer_sector(lat: float, lon: float) -> str:
    """Map a centroid (lat, lon) to one of Greater Beirut's four geographic sectors."""
    if lat >= 33.902 or (lat >= 33.893 and lon >= 35.560):
        return "north_corridor"
    if lat < 33.855:
        return "south_airport"
    if lon >= 35.528:
        return "east_suburbs"
    return "central_coast"


def _make_stratified_route_graph(network, allowed_hw: frozenset[str], blacklist_penalty: float = 12.0) -> nx.DiGraph:
    """Build a directed graph favoring allowed road classes and penalizing blacklisted local streets."""
    rg = nx.DiGraph()
    for u, v, _key, d in network.graph.edges(keys=True, data=True):
        hw = str(d.get("highway", "")).lower()
        base_cost = max(0.5, float(d.get("free_flow_time_sec", d["length_m"] / 8.33)))
        if hw in BLACKLIST_HIGHWAYS:
            cost = base_cost * blacklist_penalty
        elif hw in allowed_hw:
            cost = base_cost
        else:
            cost = base_cost * 2.5
        if not rg.has_edge(u, v) or cost < rg[u][v]["cost"]:
            rg.add_edge(u, v, cost=cost, edge_id=int(d["edge_id"]), length_m=float(d["length_m"]), highway=hw)
    return rg


def _pick_uncovered_anchors(
    G,
    covered_edges: set[int],
    target_hw: frozenset[str],
    min_spacing_m: float,
    urban_box: tuple[float, float, float, float] | None = None,
    max_anchors: int = 85,
) -> list[int]:
    """Select well-spaced graph nodes touching the most uncovered target-stratum road length."""
    scores: list[tuple[float, int, float, float]] = []
    for n in G.nodes:
        nd = G.nodes[n]
        lat, lon = float(nd["lat"]), float(nd["lon"])
        if urban_box and not (urban_box[0] <= lat <= urban_box[1] and urban_box[2] <= lon <= urban_box[3]):
            continue
        inc = 0.0
        for _, _, d in list(G.out_edges(n, data=True)) + list(G.in_edges(n, data=True)):
            if int(d["edge_id"]) not in covered_edges and str(d.get("highway", "")).lower() in target_hw:
                inc += float(d["length_m"])
        if inc > 0.0:
            scores.append((inc, int(n), lat, lon))
    scores.sort(key=lambda item: (-item[0], item[1]))
    chosen: list[int] = []
    for _, nid, lat, lon in scores:
        if all(haversine_m((lon, lat), (G.nodes[c]["lon"], G.nodes[c]["lat"])) >= min_spacing_m for c in chosen):
            chosen.append(nid)
            if len(chosen) >= max_anchors:
                break
    return chosen


def _select_greedy_stratum_corridors(
    network,
    covered_edges: set[int],
    target_hw: frozenset[str],
    allowed_hw: frozenset[str],
    weights: dict[str, float],
    k_target: int,
    min_len_m: float,
    max_len_m: float,
    min_new_m: float,
    min_spacing_m: float,
    stratum_name: str,
    prefix_tag: str,
    start_num: int,
    urban_box: tuple[float, float, float, float] | None = None,
) -> list[dict[str, Any]]:
    """Run Stratified Greedy Weighted Maximum Coverage to select uncovered directed corridors."""
    G = network.graph
    rg = _make_stratified_route_graph(network, allowed_hw)
    anchors = _pick_uncovered_anchors(G, covered_edges, target_hw, min_spacing_m=min_spacing_m, urban_box=urban_box)

    cands: list[tuple[int, int, list[int], float]] = []
    for src in anchors:
        if src not in rg:
            continue
        s_lat, s_lon = float(G.nodes[src]["lat"]), float(G.nodes[src]["lon"])
        _, paths = nx.single_source_dijkstra(rg, src, weight="cost")
        for dst in anchors:
            if dst == src or dst not in paths:
                continue
            d_lat, d_lon = float(G.nodes[dst]["lat"]), float(G.nodes[dst]["lon"])
            crow = haversine_m((s_lon, s_lat), (d_lon, d_lat))
            if not (min_len_m * 0.45 <= crow <= max_len_m * 0.95):
                continue
            nodes = paths[dst]
            eids = [int(rg[u][v]["edge_id"]) for u, v in zip(nodes, nodes[1:])]
            if len(eids) < 6 or len(set(eids)) != len(eids):
                continue
            tot_len = sum(float(G.edges[network.edge_index[e]]["length_m"]) for e in eids)
            if not (min_len_m <= tot_len <= max_len_m):
                continue
            if tot_len / max(1.0, crow) > 2.25:
                continue
            bl_len = sum(
                float(G.edges[network.edge_index[e]]["length_m"])
                for e in eids
                if str(G.edges[network.edge_index[e]].get("highway", "")).lower() in BLACKLIST_HIGHWAYS
            )
            if bl_len / tot_len > 0.08:
                continue
            cands.append((src, dst, eids, tot_len))

    selected: list[dict[str, Any]] = []
    for idx_offset in range(k_target):
        best = None
        best_gain = 0.0
        for src, dst, eids, tot_len in cands:
            new_m = 0.0
            gain = 0.0
            for e in eids:
                if e not in covered_edges:
                    d = G.edges[network.edge_index[e]]
                    w = weights.get(str(d.get("highway", "")).lower(), 0.0)
                    if w > 0.0:
                        lm = float(d["length_m"])
                        new_m += lm
                        gain += w * lm
            if new_m >= min_new_m and (new_m / tot_len) >= 0.42 and gain > best_gain:
                best_gain = gain
                best = (src, dst, eids, tot_len)
        if best is None:
            break
        src, dst, eids, tot_len = best
        covered_edges.update(eids)
        s_lat, s_lon = float(G.nodes[src]["lat"]), float(G.nodes[src]["lon"])
        d_lat, d_lon = float(G.nodes[dst]["lat"]), float(G.nodes[dst]["lon"])
        direction = _infer_cardinal_direction(s_lat, s_lon, d_lat, d_lon)
        mid_edge = G.edges[network.edge_index[eids[len(eids) // 2]]]
        mid_pt = mid_edge["geometry"].interpolate(0.5, normalized=True)
        sector = _infer_sector(float(mid_pt.y), float(mid_pt.x))
        names = [
            str(G.edges[network.edge_index[e]].get("name", "")).strip()
            for e in eids
            if str(G.edges[network.edge_index[e]].get("name", "")).strip() not in ("", "Unnamed Road", "nan")
        ]
        road_label = Counter(names).most_common(1)[0][0] if names else f"{sector} {prefix_tag}"
        num = start_num + idx_offset
        selected.append(
            {
                "corridor_id": f"g{num:02d}_{prefix_tag}_{direction}",
                "spine_id": f"g{num:02d}_{prefix_tag}",
                "name": f"Greedy {prefix_tag.upper()} #{num:02d}: {road_label} ({direction})",
                "direction": direction,
                "sector": sector,
                "stratum": stratum_name,
                "target_checkpoints": min(8, max(5, int(round(tot_len / 1100.0)) + 1)),
                "edge_ids": eids,
            }
        )
    return selected


def build_beirut_corridors(
    graph_path: Path = DEFAULT_GRAPH,
    specs: list[dict[str, Any]] = BEIRUT_SPINE_SPECS,
    include_greedy: bool = True,
    arterial_target: int = 25,
    tertiary_target: int = 18,
    excluded_ids: frozenset[str] = PRUNED_GREEDY_CORRIDOR_IDS,
) -> dict[str, Any]:
    """Generate Greater Beirut directed corridors (`backbone_v1` + Stratified Greedy Coverage)."""
    network = load_road_graph(graph_path)
    route_graph = routing_projection(network, "free_flow_time_sec")

    corridors: list[dict[str, Any]] = []
    selection_edges_covered: set[int] = set()
    kept_edges_covered: set[int] = set()
    total_legs = 0
    junction_clearances: list[float] = []

    def _emit_corridor(
        *,
        corridor_id: str,
        spine_id: str,
        name: str,
        direction: str,
        sector: str,
        stratum: str,
        spine_edges: list[int],
        target_checkpoints: int,
        avoid_hw: frozenset[str] | None,
    ) -> None:
        nonlocal total_legs
        checkpoints, legs = _pick_mid_segment_checkpoints(
            network, spine_edges, target_checkpoints=target_checkpoints, avoid_highways=avoid_hw
        )
        for leg_i, leg in enumerate(legs):
            leg["leg_id"] = f"{corridor_id}__L{leg_i:02d}"
            leg["corridor_id"] = corridor_id
            leg["sector"] = sector
            leg["stratum"] = stratum
            total_legs += 1
        for cp in checkpoints:
            junction_clearances.append(float(cp["min_junction_clearance_m"]))
        kept_edges_covered.update(spine_edges)
        total_dist_m = sum(leg["expected_distance_m"] for leg in legs)
        total_ff_sec = sum(leg["expected_free_flow_sec"] for leg in legs)
        corridors.append(
            {
                "corridor_id": corridor_id,
                "spine_id": spine_id,
                "name": name,
                "direction": direction,
                "sector": sector,
                "stratum": stratum,
                "checkpoint_count": len(checkpoints),
                "leg_count": len(legs),
                "expected_distance_m": round(total_dist_m, 1),
                "expected_free_flow_sec": round(total_ff_sec, 1),
                "checkpoints": checkpoints,
                "legs": legs,
            }
        )

    for spec in specs:
        for direction_label, guides in (
            (spec["forward_dir"], spec["guides"]),
            (spec["reverse_dir"], list(reversed(spec["guides"]))),
        ):
            corridor_id = f"{spec['spine_id']}_{direction_label}"
            spine_edges = _route_through_guides(route_graph, network.graph, guides)
            selection_edges_covered.update(spine_edges)
            _emit_corridor(
                corridor_id=corridor_id,
                spine_id=spec["spine_id"],
                name=f"{spec['name']} ({direction_label})",
                direction=direction_label,
                sector=spec["sector"],
                stratum="backbone_v1",
                spine_edges=spine_edges,
                target_checkpoints=int(spec["target_checkpoints"]),
                avoid_hw=None,
            )

    if include_greedy:
        stratum1 = _select_greedy_stratum_corridors(
            network,
            selection_edges_covered,
            target_hw=STRATUM1_HIGHWAYS,
            allowed_hw=STRATUM1_HIGHWAYS,
            weights=STRATUM1_WEIGHTS,
            k_target=arterial_target,
            min_len_m=3200.0,
            max_len_m=10500.0,
            min_new_m=1800.0,
            min_spacing_m=550.0,
            stratum_name="arterial_greedy",
            prefix_tag="art",
            start_num=1,
        )
        stratum2 = _select_greedy_stratum_corridors(
            network,
            selection_edges_covered,
            target_hw=STRATUM2_HIGHWAYS,
            allowed_hw=STRATUM1_HIGHWAYS | STRATUM2_HIGHWAYS,
            weights=STRATUM2_WEIGHTS,
            k_target=tertiary_target,
            min_len_m=2600.0,
            max_len_m=8000.0,
            min_new_m=1500.0,
            min_spacing_m=480.0,
            stratum_name="tertiary_greedy",
            prefix_tag="tert",
            start_num=len(stratum1) + 1,
            urban_box=URBAN_TERTIARY_BOX,
        )
        for item in stratum1 + stratum2:
            if item["corridor_id"] in excluded_ids:
                continue
            _emit_corridor(
                corridor_id=item["corridor_id"],
                spine_id=item["spine_id"],
                name=item["name"],
                direction=item["direction"],
                sector=item["sector"],
                stratum=item["stratum"],
                spine_edges=item["edge_ids"],
                target_checkpoints=min(int(item["target_checkpoints"]), len(item["edge_ids"])),
                avoid_hw=BLACKLIST_HIGHWAYS,
            )

    covered_length_km = sum(
        float(network.graph.edges[network.edge_index[eid]]["length_m"])
        for eid in kept_edges_covered
    ) / 1000.0
    stratum_counts = Counter(c["stratum"] for c in corridors)

    payload: dict[str, Any] = {
        "schema_version": 1,
        "graph_version": network.graph_version,
        "corridor_count": len(corridors),
        "total_legs": total_legs,
        "stratum_counts": dict(stratum_counts),
        "unique_directed_edges_covered": len(kept_edges_covered),
        "unique_directed_length_km": round(covered_length_km, 2),
        "median_checkpoint_junction_clearance_m": round(
            sorted(junction_clearances)[len(junction_clearances) // 2], 1
        )
        if junction_clearances
        else 0.0,
        "corridors": corridors,
    }
    digest = hashlib.sha256(
        json.dumps(corridors, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    payload["corridors_version"] = f"beirut-corridors-v1-{digest[:12]}"
    return payload


def render_corridors_map(
    graph_path: Path,
    corridors_payload: dict[str, Any],
    output_png: Path,
) -> None:
    """Render an offline verification map of all directed spines & mid-segment checkpoints."""
    network = load_road_graph(graph_path)
    G = network.graph

    fig, ax = plt.subplots(figsize=(10, 10))
    # Faint road background
    for _, _, _, data in G.edges(keys=True, data=True):
        xs, ys = data["geometry"].xy
        hw = str(data.get("highway", ""))
        is_maj = hw in MAJOR_HIGHWAY_TYPES
        ax.plot(
            xs,
            ys,
            color="#94a3b8" if is_maj else "#e2e8f0",
            linewidth=0.75 if is_maj else 0.3,
            alpha=0.7 if is_maj else 0.5,
        )

    palette = [
        "#dc2626", "#2563eb", "#059669", "#d97706", "#7c3aed",
        "#db2777", "#0891b2", "#65a30d", "#ea580c", "#4f46e5",
        "#0d9488", "#be123c", "#1d4ed8", "#15803d", "#9333ea",
    ]
    spine_colors: dict[str, str] = {}
    for corridor in corridors_payload["corridors"]:
        sid = corridor["spine_id"]
        if sid not in spine_colors:
            spine_colors[sid] = palette[len(spine_colors) % len(palette)]
        color = spine_colors[sid]
        # Only plot outbound slightly thinner/dashed so both directions are visible
        is_rev = corridor["direction"] in {"outbound", "eastbound", "northbound", "westbound"} and corridor is not None
        edge_ids = []
        for leg in corridor["legs"]:
            edge_ids.extend(leg["edge_ids"])
        for eid in edge_ids:
            geom = G.edges[network.edge_index[eid]]["geometry"]
            xs, ys = geom.xy
            ax.plot(xs, ys, color=color, linewidth=1.8, alpha=0.75)

        cp_lons = [cp["lon"] for cp in corridor["checkpoints"]]
        cp_lats = [cp["lat"] for cp in corridor["checkpoints"]]
        ax.scatter(
            cp_lons,
            cp_lats,
            c=color,
            s=18,
            zorder=5,
            edgecolors="white",
            linewidths=0.5,
        )

    ax.set_title(
        f"Greater Beirut {corridors_payload['corridor_count']} Directed Corridor Spines ({corridors_payload['corridors_version']})\n"
        f"{corridors_payload['corridor_count']} directed routes | "
        f"{corridors_payload['total_legs']} junction-to-junction legs | "
        f"{corridors_payload['unique_directed_length_km']} directed km",
        fontsize=11,
    )
    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")
    ax.grid(alpha=0.2)
    output_png.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(output_png, dpi=160)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--graph", type=Path, default=DEFAULT_GRAPH)
    parser.add_argument("--output-config", type=Path, default=DEFAULT_CORRIDORS_PATH)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--no-plot", action="store_true")
    args = parser.parse_args()

    payload = build_beirut_corridors(args.graph)
    args.output_config.parent.mkdir(parents=True, exist_ok=True)
    args.output_config.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    if not args.no_plot:
        render_corridors_map(args.graph, payload, args.output_dir / "corridors_map.png")

    print(
        f"Built {payload['corridor_count']} directed Beirut corridors "
        f"({payload['total_legs']} legs, {payload['unique_directed_edges_covered']} edges, "
        f"{payload['unique_directed_length_km']} km)."
    )
    print(
        f"Median checkpoint clearance from nearest intersection: "
        f"{payload['median_checkpoint_junction_clearance_m']} m"
    )
    print(f"Saved config: {args.output_config.resolve()}")


if __name__ == "__main__":
    main()
