"""Build 30 mid-segment directed Greater Beirut corridor spines on the frozen road graph.

Each of the 15 major Beirut corridors is modeled in BOTH directions (30 directed routes)
with 8 to 10 checkpoints placed at midpoints of directed graph edges (>= 30m from
intersections where available) along with forward compass bearings (0-359 deg) so routing
APIs snap cleanly to the intended carriageway without cross-street loops.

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
            score = abs(mid_d - target_d) + short_penalty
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
                "dominant_highway": hw_counts.most_common(1)[0][0] if hw_counts else "unknown",
                "edge_ids": leg_slice,
            }
        )

    return checkpoints, legs


def build_beirut_corridors(
    graph_path: Path = DEFAULT_GRAPH,
    specs: list[dict[str, Any]] = BEIRUT_SPINE_SPECS,
) -> dict[str, Any]:
    """Generate mid-segment directed Greater Beirut corridors for all configured spines."""
    network = load_road_graph(graph_path)
    route_graph = routing_projection(network, "free_flow_time_sec")

    corridors: list[dict[str, Any]] = []
    all_edge_ids_covered: set[int] = set()
    total_legs = 0
    junction_clearances: list[float] = []

    for spec in specs:
        for direction_label, guides in (
            (spec["forward_dir"], spec["guides"]),
            (spec["reverse_dir"], list(reversed(spec["guides"]))),
        ):
            corridor_id = f"{spec['spine_id']}_{direction_label}"
            spine_edges = _route_through_guides(route_graph, network.graph, guides)
            checkpoints, legs = _pick_mid_segment_checkpoints(
                network, spine_edges, target_checkpoints=int(spec["target_checkpoints"])
            )
            for leg_i, leg in enumerate(legs):
                leg["leg_id"] = f"{corridor_id}__L{leg_i:02d}"
                leg["corridor_id"] = corridor_id
                leg["sector"] = spec["sector"]
                total_legs += 1
            for cp in checkpoints:
                junction_clearances.append(float(cp["min_junction_clearance_m"]))
            all_edge_ids_covered.update(spine_edges)

            total_dist_m = sum(leg["expected_distance_m"] for leg in legs)
            total_ff_sec = sum(leg["expected_free_flow_sec"] for leg in legs)
            corridors.append(
                {
                    "corridor_id": corridor_id,
                    "spine_id": spec["spine_id"],
                    "name": f"{spec['name']} ({direction_label})",
                    "direction": direction_label,
                    "sector": spec["sector"],
                    "checkpoint_count": len(checkpoints),
                    "leg_count": len(legs),
                    "expected_distance_m": round(total_dist_m, 1),
                    "expected_free_flow_sec": round(total_ff_sec, 1),
                    "checkpoints": checkpoints,
                    "legs": legs,
                }
            )

    covered_length_km = sum(
        float(network.graph.edges[network.edge_index[eid]]["length_m"])
        for eid in all_edge_ids_covered
    ) / 1000.0

    payload: dict[str, Any] = {
        "schema_version": 1,
        "graph_version": network.graph_version,
        "corridor_count": len(corridors),
        "total_legs": total_legs,
        "unique_directed_edges_covered": len(all_edge_ids_covered),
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
