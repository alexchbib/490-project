"""Stage C: Validated Spatial Traffic Inference (Leave-Spines-Out & Calibrated Virtual Sensors).

Evaluates how accurately monitored corridors can infer live delay ratios and speeds on held-out
("pretend-unmonitored") corridors via:
  1. Zero-shot 5-fold Leave-Spines-Out CV with directed upstream/downstream shockwaves, static
     Beirut CBD topology, and residual HistGradientBoosting over Graph-IDW.
  2. Calibrated Virtual Sensor Transfer (1-2 day initial probe, then $0 ongoing cost predicted
     strictly from permanent backbone sensors on held-out future days).

Zero provider API calls are made; operates strictly offline on collected observations + frozen graph.

Example:
    python -m traffic_sensing.spatial_inference --git-ref origin/data-collection \
        --route-audit outputs/corridor_study_interim/route_audit.csv \
        --output outputs/spatial_inference
"""

from __future__ import annotations

import argparse
from collections import defaultdict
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
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import f1_score, precision_score, r2_score, recall_score
from sklearn.model_selection import GroupKFold

from .corridor_study import LOCAL_TZ, classify_tier, load_corridor_dataset
from .road_graph import DEFAULT_GRAPH, haversine_m, load_road_graph

DEFAULT_CORRIDORS_CONFIG = Path(__file__).resolve().parent.parent / "config" / "beirut_corridors.json"
DEFAULT_OUTPUT_DIR = Path(__file__).resolve().parent.parent / "outputs" / "spatial_inference"
BEIRUT_CBD_LON_LAT = (35.5048, 33.8968)
API_SPATIAL_ESTIMATOR = "midpoint_top3"
API_SPATIAL_RADIUS_M = 750.0

ARTERIAL_HIGHWAYS = frozenset(
    {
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
    }
)

HIGHWAY_RANK: dict[str, float] = {
    "motorway": 5.0,
    "motorway_link": 4.5,
    "trunk": 4.0,
    "trunk_link": 3.5,
    "primary": 3.0,
    "primary_link": 2.5,
    "secondary": 2.0,
    "secondary_link": 1.5,
    "tertiary": 1.0,
    "tertiary_link": 0.8,
}

FEATURE_COLUMNS = [
    "graph_idw_base",
    "idw_delay_600m",
    "idw_delay_1500m",
    "downstream_idw_delay",
    "upstream_idw_delay",
    "downstream_min_dist_m",
    "upstream_min_dist_m",
    "nearest_graph_dist_m",
    "nearest_delay_ratio",
    "nearest_same_dir_delay",
    "nearest_same_class_delay",
    "monitored_count_1000m",
    "city_mean_delay",
    "city_std_delay",
    "class_mean_delay",
    "target_highway_rank",
    "dist_to_cbd_km",
    "inbound_to_cbd_align",
    "expected_free_flow_kph",
    "junction_density_per_km",
    "leg_length_km",
    "hour_sin",
    "hour_cos",
    "is_weekend",
]

DISTANCE_BUCKETS: list[tuple[str, float, float]] = [
    ("0-250m", 0.0, 250.0),
    ("250-750m", 250.0, 750.0),
    ("750-1500m", 750.0, 1500.0),
    (">1500m", 1500.0, float("inf")),
]


def norm_highway(raw: Any) -> str:
    """Normalize an OSM highway attribute (scalar or list-like string) to lowercase text."""
    if isinstance(raw, (list, tuple, set)):
        return str(next(iter(raw), "unclassified")).lower()
    text = str(raw or "unclassified").strip()
    if text.startswith("[") and text.endswith("]"):
        text = text.strip("[]").split(",")[0].strip(" '\"")
    return text.lower() or "unclassified"


def highway_rank(hw: Any) -> float:
    return HIGHWAY_RANK.get(norm_highway(hw), 0.5)


def _coords_bearing_deg(lon1: float, lat1: float, lon2: float, lat2: float) -> float:
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    dlon = math.radians(lon2 - lon1)
    y = math.sin(dlon) * math.cos(phi2)
    x = math.cos(phi1) * math.sin(phi2) - math.sin(phi1) * math.cos(phi2) * math.cos(dlon)
    return (math.degrees(math.atan2(y, x)) + 360.0) % 360.0


def _circular_mean_deg(a_deg: float, b_deg: float) -> float:
    ra, rb = math.radians(a_deg), math.radians(b_deg)
    s = math.sin(ra) + math.sin(rb)
    c = math.cos(ra) + math.cos(rb)
    if abs(s) < 1e-12 and abs(c) < 1e-12:
        return a_deg % 360.0
    return (math.degrees(math.atan2(s, c)) + 360.0) % 360.0


def build_undirected_distance_graph(network) -> nx.Graph:
    """Build an undirected shortest-distance graph keeping minimum length_m per node pair."""
    g_undir = nx.Graph()
    for node, attrs in network.graph.nodes(data=True):
        g_undir.add_node(int(node), **attrs)
    for u, v, _key, data in network.graph.edges(keys=True, data=True):
        iu, iv = int(u), int(v)
        if iu == iv:
            continue
        length = float(data["length_m"])
        existing = g_undir.get_edge_data(iu, iv)
        if existing is None or length < float(existing["length_m"]):
            g_undir.add_edge(iu, iv, length_m=length)
    return g_undir


def build_directed_distance_graph(network) -> nx.DiGraph:
    """Build a directed shortest-distance graph keeping minimum length_m per directed (u, v)."""
    g_dir = nx.DiGraph()
    for node, attrs in network.graph.nodes(data=True):
        g_dir.add_node(int(node), **attrs)
    for u, v, _key, data in network.graph.edges(keys=True, data=True):
        iu, iv = int(u), int(v)
        if iu == iv:
            continue
        length = float(data["length_m"])
        existing = g_dir.get_edge_data(iu, iv)
        if existing is None or length < float(existing["length_m"]):
            g_dir.add_edge(iu, iv, length_m=length)
    return g_dir


def extract_leg_metadata(config: dict[str, Any], network) -> dict[str, dict[str, Any]]:
    """Extract road hierarchy, Beirut CBD topology, bearing, spine group, and anchor nodes per leg."""
    meta: dict[str, dict[str, Any]] = {}
    for corridor in config["corridors"]:
        cid = str(corridor["corridor_id"])
        spine_id = str(corridor.get("spine_id") or cid)
        sector = str(corridor.get("sector", "unknown"))
        for leg in corridor["legs"]:
            lid = str(leg["leg_id"])
            start_lat = float(leg["start_lat"])
            start_lon = float(leg["start_lon"])
            end_lat = float(leg["end_lat"])
            end_lon = float(leg["end_lon"])
            sb = leg.get("start_bearing")
            eb = leg.get("end_bearing")
            if sb is not None and eb is not None:
                bearing = _circular_mean_deg(float(sb), float(eb))
            else:
                bearing = _coords_bearing_deg(start_lon, start_lat, end_lon, end_lat)

            edge_ids = [int(eid) for eid in leg.get("edge_ids", []) if int(eid) in network.edge_index]
            anchors: set[int] = set()
            leg_nodes: set[int] = set()
            if edge_ids:
                sample_eids = (edge_ids[0], edge_ids[len(edge_ids) // 2], edge_ids[-1])
                for eid in sample_eids:
                    u, v, _k = network.edge_index[eid]
                    anchors.add(int(u))
                    anchors.add(int(v))
                for eid in edge_ids:
                    u, v, _k = network.edge_index[eid]
                    leg_nodes.add(int(u))
                    leg_nodes.add(int(v))

            mid_lat = 0.5 * (start_lat + end_lat)
            mid_lon = 0.5 * (start_lon + end_lon)
            exp_dist_m = float(leg.get("expected_distance_m", 100.0))
            exp_ff_sec = max(1.0, float(leg.get("expected_free_flow_sec", 30.0)))
            leg_len_km = max(0.05, exp_dist_m / 1000.0)
            dist_to_cbd_km = float(haversine_m((mid_lon, mid_lat), BEIRUT_CBD_LON_LAT) / 1000.0)
            cbd_bearing = _coords_bearing_deg(mid_lon, mid_lat, BEIRUT_CBD_LON_LAT[0], BEIRUT_CBD_LON_LAT[1])
            inbound_align = math.cos(math.radians(bearing - cbd_bearing))
            n_junctions = sum(1 for n in leg_nodes if n in network.graph and network.graph.degree(n) >= 3)

            hw = norm_highway(leg.get("dominant_highway"))
            meta[lid] = {
                "leg_id": lid,
                "corridor_id": cid,
                "spine_id": spine_id,
                "sector": sector,
                "dominant_highway": hw,
                "highway_rank": highway_rank(hw),
                "mid_lat": mid_lat,
                "mid_lon": mid_lon,
                "bearing_deg": bearing,
                "anchor_nodes": anchors,
                "edge_ids": frozenset(edge_ids),
                "expected_distance_m": exp_dist_m,
                "expected_free_flow_kph": exp_dist_m / exp_ff_sec * 3.6,
                "leg_length_km": leg_len_km,
                "dist_to_cbd_km": dist_to_cbd_km,
                "inbound_to_cbd_align": inbound_align,
                "junction_density_per_km": n_junctions / max(0.1, leg_len_km),
            }
    return meta


def compute_leg_graph_distances(
    g_undir: nx.Graph,
    leg_meta: dict[str, dict[str, Any]],
    cutoff_m: float = 3500.0,
) -> dict[str, dict[int, float]]:
    """Run one multi-source Dijkstra per monitored leg up to `cutoff_m`."""
    dist_by_leg: dict[str, dict[int, float]] = {}
    for lid, info in leg_meta.items():
        sources = [n for n in info["anchor_nodes"] if n in g_undir]
        dist_by_leg[lid] = (
            nx.multi_source_dijkstra_path_length(g_undir, sources, cutoff=cutoff_m, weight="length_m")
            if sources
            else {}
        )
    return dist_by_leg


def compute_directed_leg_distances(
    g_dir: nx.DiGraph,
    leg_meta: dict[str, dict[str, Any]],
    cutoff_m: float = 2500.0,
) -> tuple[dict[str, dict[int, float]], dict[str, dict[int, float]]]:
    """Compute forward (downstream) and backward (upstream) directed Dijkstra distances per leg."""
    g_rev = g_dir.reverse(copy=False)
    downstream_by_leg: dict[str, dict[int, float]] = {}
    upstream_by_leg: dict[str, dict[int, float]] = {}
    for lid, info in leg_meta.items():
        sources = [n for n in info["anchor_nodes"] if n in g_dir]
        if not sources:
            downstream_by_leg[lid] = {}
            upstream_by_leg[lid] = {}
        else:
            downstream_by_leg[lid] = nx.multi_source_dijkstra_path_length(
                g_dir, sources, cutoff=cutoff_m, weight="length_m"
            )
            upstream_by_leg[lid] = nx.multi_source_dijkstra_path_length(
                g_rev, sources, cutoff=cutoff_m, weight="length_m"
            )
    return downstream_by_leg, upstream_by_leg


def compute_pairwise_leg_spatial(
    leg_meta: dict[str, dict[str, Any]],
    dist_by_leg: dict[str, dict[int, float]],
    cutoff_m: float = 3500.0,
) -> dict[str, dict[str, dict[str, Any]]]:
    """Compute directed pairwise spatial attributes (graph distance, haversine, alignment, class match)."""
    pairwise: dict[str, dict[str, dict[str, Any]]] = {}
    leg_ids = list(leg_meta.keys())
    for tid in leg_ids:
        tinfo = leg_meta[tid]
        t_anchors = tinfo["anchor_nodes"]
        t_pt = (tinfo["mid_lon"], tinfo["mid_lat"])
        entry: dict[str, dict[str, Any]] = {}
        for sid in leg_ids:
            if sid == tid:
                continue
            sinfo = leg_meta[sid]
            s_dists = dist_by_leg.get(sid, {})
            min_d: float | None = None
            for node in t_anchors:
                d = s_dists.get(node)
                if d is not None and (min_d is None or d < min_d):
                    min_d = float(d)
            if min_d is not None and min_d > cutoff_m:
                min_d = None
            hav = float(haversine_m(t_pt, (sinfo["mid_lon"], sinfo["mid_lat"])))
            align = math.cos(math.radians(tinfo["bearing_deg"] - sinfo["bearing_deg"]))
            same_cls = 1.0 if abs(tinfo["highway_rank"] - sinfo["highway_rank"]) <= 1.0 else 0.0
            exact_cls = 1.0 if abs(tinfo["highway_rank"] - sinfo["highway_rank"]) <= 0.5 else 0.0
            entry[sid] = {
                "graph_dist_m": min_d,
                "haversine_m": hav,
                "bearing_align": align,
                "same_class": same_cls,
                "exact_class": exact_cls,
            }
        pairwise[tid] = entry
    return pairwise


def kernel_weight(
    graph_dist_m: float,
    bearing_align: float,
    same_class: float,
    length_scale_m: float = 600.0,
    use_abs_bearing: bool = False,
) -> float:
    """Graph-distance + direction + road-class spatial affinity weight."""
    align_term = abs(bearing_align) if use_abs_bearing else max(0.0, bearing_align)
    return (
        math.exp(-max(0.0, graph_dist_m) / max(1.0, length_scale_m))
        * (1.0 + 0.5 * align_term)
        * (1.0 + 0.75 * same_class)
    )


def midpoint_catalog(config: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {
        str(leg["leg_id"]): {
            "corridor_id": str(corridor["corridor_id"]),
            "point": (
                (float(leg["start_lon"]) + float(leg["end_lon"])) / 2,
                (float(leg["start_lat"]) + float(leg["end_lat"])) / 2,
            ),
            "bearing": float(leg.get("start_bearing") or 0.0),
            "highway": norm_highway(leg.get("dominant_highway")),
            "highway_rank": highway_rank(leg.get("dominant_highway")),
            "expected_free_flow_sec": max(1.0, float(leg.get("expected_free_flow_sec", 30.0))),
        }
        for corridor in config["corridors"]
        for leg in corridor["legs"]
    }


def rank_midpoint_probes(point, highway, bearing, catalog):
    """Rank in-radius candidates using the same weights for serving and evaluation."""
    rank = highway_rank(highway)
    candidates = []
    for leg_id, leg in catalog.items():
        distance = haversine_m(point, leg["point"])
        if distance <= API_SPATIAL_RADIUS_M:
            alignment = 1.0 if bearing is None else math.cos(math.radians(bearing - leg["bearing"]))
            weight = kernel_weight(distance, alignment, abs(rank - leg["highway_rank"]) <= 1,
                                   use_abs_bearing=True)
            candidates.append((weight, distance, leg_id))
    return sorted(candidates, key=lambda item: (-item[0], item[1], item[2]))


def estimate_midpoint_delay(candidates, delays):
    """Use the three best available probes or abstain if all are missing."""
    probes = []
    for weight, distance, leg_id in candidates:
        delay = delays.get(leg_id)
        if delay is not None and math.isfinite(delay) and delay > 0:
            probes.append((weight, distance, leg_id, delay))
            if len(probes) == 3:
                break
    if not probes:
        return None, []
    return sum(w * delay for w, _, _, delay in probes) / sum(p[0] for p in probes), probes


def build_unmonitored_edge_inference_refs(
    network,
    config: dict[str, Any],
    max_radius_m: float = 750.0,
    top_k: int = 3,
    length_scale_m: float = 600.0,
) -> tuple[list[str], dict[tuple[int, int, str], dict[str, Any]]]:
    """Map nearby unmonitored arterial edges to top-K weighted monitored corridor legs."""
    covered_edges: set[int] = set()
    for corridor in config["corridors"]:
        for leg in corridor["legs"]:
            covered_edges.update(int(eid) for eid in leg["edge_ids"])

    leg_meta = extract_leg_metadata(config, network)
    leg_id_list = sorted(leg_meta.keys())
    leg_idx_map = {lid: i for i, lid in enumerate(leg_id_list)}

    if max_radius_m <= 0 or not leg_id_list:
        return leg_id_list, {}

    g_undir = build_undirected_distance_graph(network)
    dist_by_leg = compute_leg_graph_distances(g_undir, leg_meta, cutoff_m=float(max_radius_m))

    node_to_legs: dict[int, list[tuple[str, float]]] = defaultdict(list)
    for lid in leg_id_list:
        for node, d in dist_by_leg[lid].items():
            node_to_legs[int(node)].append((lid, float(d)))

    refs_by_pair: dict[tuple[int, int, str], dict[str, Any]] = {}
    seen_pairs: set[tuple[int, int, str]] = set()
    for u, v, _key, data in network.graph.edges(keys=True, data=True):
        eid = int(data["edge_id"])
        if eid in covered_edges:
            continue
        hw = norm_highway(data.get("highway"))
        if hw not in ARTERIAL_HIGHWAYS:
            continue
        iu, iv = int(u), int(v)
        pair_key = (min(iu, iv), max(iu, iv), hw)
        if pair_key in seen_pairs:
            continue
        seen_pairs.add(pair_key)

        geom = data.get("geometry")
        if geom is None or len(geom.coords) < 2:
            continue
        coords = list(geom.coords)
        edge_bearing = _coords_bearing_deg(coords[0][0], coords[0][1], coords[-1][0], coords[-1][1])
        edge_rank = highway_rank(hw)

        cand_dists: dict[str, float] = {}
        for node in (iu, iv):
            for lid, d in node_to_legs.get(node, ()):
                prev = cand_dists.get(lid)
                if prev is None or d < prev:
                    cand_dists[lid] = d
        if not cand_dists:
            continue

        scored: list[tuple[float, float, int]] = []
        min_edge_dist = float("inf")
        for lid, d in cand_dists.items():
            if d > max_radius_m:
                continue
            if d < min_edge_dist:
                min_edge_dist = d
            linfo = leg_meta[lid]
            align = math.cos(math.radians(edge_bearing - linfo["bearing_deg"]))
            same_cls = 1.0 if abs(edge_rank - linfo["highway_rank"]) <= 1.0 else 0.0
            w = kernel_weight(d, align, same_cls, length_scale_m=length_scale_m, use_abs_bearing=True)
            if w > 0:
                scored.append((w, d, leg_idx_map[lid]))

        if not scored:
            continue
        scored.sort(key=lambda item: (-item[0], item[1], item[2]))
        top_items = scored[:top_k]
        w_sum = sum(item[0] for item in top_items)
        if w_sum <= 0:
            continue
        norm_refs = [[idx, round(w / w_sum, 4)] for w, _d, idx in top_items]
        if norm_refs:
            adj = round(1.0 - sum(r[1] for r in norm_refs[:-1]), 4)
            norm_refs[-1][1] = max(0.0, adj)
        refs_by_pair[pair_key] = {
            "nearest_dist_m": round(min_edge_dist, 1),
            "refs": norm_refs,
        }

    return leg_id_list, refs_by_pair


def fit_calibration_free_flow(usable: pd.DataFrame, test_start: pd.Timestamp) -> dict[str, float]:
    """Fit overnight medians from observations already available before the test."""
    overnight = usable.loc[
        (usable["beirut_dt"].dt.hour < 5)
        & (usable["req_ts"] < test_start)
        & (usable["avail_ts"] < test_start)
    ]
    return overnight.groupby("leg_id")["duration_sec"].median().clip(lower=1.0).to_dict()


def prepare_spatial_observations(
    config: dict[str, Any],
    obs_df: pd.DataFrame,
    leg_meta: dict[str, dict[str, Any]],
) -> pd.DataFrame:
    """Normalize unseen-road outcomes using static configured free-flow times."""
    usable = obs_df[~obs_df["detour_flag"]].copy()
    if usable.empty:
        raise ValueError("Zero usable (non-detour) observations available for spatial inference")

    usable["leg_id"] = usable["leg_id"].astype(str)
    usable = usable[usable["leg_id"].isin(leg_meta)].copy()
    ff_by_leg = {lid: leg["expected_free_flow_sec"] for lid, leg in midpoint_catalog(config).items()}
    usable["baseline_ff_sec"] = usable["leg_id"].map(ff_by_leg)
    usable["expected_distance_m"] = pd.to_numeric(usable["expected_distance_m"], errors="coerce")
    usable["baseline_speed_kph"] = usable["expected_distance_m"] / usable["baseline_ff_sec"] * 3.6
    usable["delay_ratio"] = np.clip(usable["duration_sec"] / usable["baseline_ff_sec"], 0.5, 6.0)
    usable["tier"] = usable["delay_ratio"].map(classify_tier).astype(int)
    usable["congested"] = (usable["delay_ratio"] >= 1.55).astype(int)

    computed_speed = usable["distance_m"] / np.maximum(1.0, usable["duration_sec"]) * 3.6
    usable["obs_speed_kph"] = np.where(usable["live_speed_kph"].notna(), usable["live_speed_kph"], computed_speed)

    usable["spine_id"] = usable["leg_id"].map(lambda lid: leg_meta[lid]["spine_id"])
    usable["local_date_str"] = usable["beirut_dt"].dt.strftime("%Y-%m-%d")
    hour_frac = usable["beirut_dt"].dt.hour + usable["beirut_dt"].dt.minute / 60.0
    usable["hour_sin"] = np.sin(2.0 * math.pi * hour_frac / 24.0)
    usable["hour_cos"] = np.cos(2.0 * math.pi * hour_frac / 24.0)
    usable["is_weekend"] = usable["beirut_dt"].dt.day_of_week.isin([5, 6]).astype(float)
    return usable.reset_index(drop=True)


def _precompute_spatial_matrices(
    leg_ids: list[str],
    leg_meta: dict[str, dict[str, Any]],
    pairwise: dict[str, dict[str, dict[str, Any]]],
    downstream_by_leg: dict[str, dict[int, float]],
    upstream_by_leg: dict[str, dict[int, float]],
    directed_cutoff_m: float = 2500.0,
) -> dict[str, np.ndarray]:
    """Pack undirected + directed pairwise leg geometry into (L, L) matrices."""
    n_legs = len(leg_ids)
    dist_mat = np.full((n_legs, n_legs), np.inf, dtype=np.float64)
    down_dist_mat = np.full((n_legs, n_legs), np.inf, dtype=np.float64)
    up_dist_mat = np.full((n_legs, n_legs), np.inf, dtype=np.float64)
    hav_mat = np.full((n_legs, n_legs), np.inf, dtype=np.float64)
    align_mat = np.zeros((n_legs, n_legs), dtype=np.float64)
    same_class_mat = np.zeros((n_legs, n_legs), dtype=np.float64)
    exact_class_mat = np.zeros((n_legs, n_legs), dtype=np.float64)
    same_spine_mat = np.zeros((n_legs, n_legs), dtype=bool)
    w_600_mat = np.zeros((n_legs, n_legs), dtype=np.float64)
    w_1500_mat = np.zeros((n_legs, n_legs), dtype=np.float64)
    w_down_mat = np.zeros((n_legs, n_legs), dtype=np.float64)
    w_up_mat = np.zeros((n_legs, n_legs), dtype=np.float64)
    w_hav_mat = np.zeros((n_legs, n_legs), dtype=np.float64)

    for ti, tid in enumerate(leg_ids):
        t_spine = leg_meta[tid]["spine_id"]
        row_pw = pairwise[tid]
        t_down = downstream_by_leg.get(tid, {})
        t_up = upstream_by_leg.get(tid, {})
        for si, sid in enumerate(leg_ids):
            if ti == si:
                same_spine_mat[ti, si] = True
                continue
            same_spine_mat[ti, si] = leg_meta[sid]["spine_id"] == t_spine
            rec = row_pw[sid]
            hav = float(rec["haversine_m"])
            hav_mat[ti, si] = hav
            align = float(rec["bearing_align"])
            align_mat[ti, si] = align
            same_cls = float(rec["same_class"])
            same_class_mat[ti, si] = same_cls
            exact_class_mat[ti, si] = float(rec["exact_class"])
            gd = rec["graph_dist_m"]
            w_hav_mat[ti, si] = kernel_weight(hav, align, same_cls, length_scale_m=600.0, use_abs_bearing=False)
            if gd is not None:
                fgd = float(gd)
                dist_mat[ti, si] = fgd
                if fgd <= 2500.0:
                    w_600_mat[ti, si] = kernel_weight(fgd, align, same_cls, length_scale_m=600.0, use_abs_bearing=False)
                if fgd <= 3500.0:
                    w_1500_mat[ti, si] = kernel_weight(fgd, align, same_cls, length_scale_m=1500.0, use_abs_bearing=False)

            s_anchors = leg_meta[sid]["anchor_nodes"]
            if t_down and s_anchors:
                dd_vals = [t_down[n] for n in s_anchors if n in t_down]
                if dd_vals:
                    dd = float(min(dd_vals))
                    if dd <= directed_cutoff_m:
                        down_dist_mat[ti, si] = dd
                        w_down_mat[ti, si] = math.exp(-dd / 800.0)
            if t_up and s_anchors:
                ud_vals = [t_up[n] for n in s_anchors if n in t_up]
                if ud_vals:
                    ud = float(min(ud_vals))
                    if ud <= directed_cutoff_m:
                        up_dist_mat[ti, si] = ud
                        w_up_mat[ti, si] = math.exp(-ud / 800.0)

    return {
        "dist_mat": dist_mat,
        "down_dist_mat": down_dist_mat,
        "up_dist_mat": up_dist_mat,
        "hav_mat": hav_mat,
        "align_mat": align_mat,
        "exact_class_mat": exact_class_mat,
        "same_spine_mat": same_spine_mat,
        "w_600_mat": w_600_mat,
        "w_1500_mat": w_1500_mat,
        "w_down_mat": w_down_mat,
        "w_up_mat": w_up_mat,
        "w_hav_mat": w_hav_mat,
    }


def _compute_snapshot_features_for_rows(
    snap_delays: np.ndarray,
    snap_obs_mask: np.ndarray,
    mats: dict[str, np.ndarray],
    static_arrays: dict[str, np.ndarray],
    allowed_source_mask: np.ndarray,
    target_indices: np.ndarray,
    exclude_same_spine: bool,
    hour_sin: float,
    hour_cos: float,
    is_weekend: float,
) -> dict[str, np.ndarray]:
    """Vectorized directed + undirected neighbor aggregation for one snapshot."""
    n_targets = len(target_indices)
    src_mask = snap_obs_mask & allowed_source_mask

    dist_sub = mats["dist_mat"][target_indices]
    down_dist_sub = mats["down_dist_mat"][target_indices]
    up_dist_sub = mats["up_dist_mat"][target_indices]
    hav_sub = mats["hav_mat"][target_indices]
    align_sub = mats["align_mat"][target_indices]
    exact_cls_sub = mats["exact_class_mat"][target_indices]
    w_600_sub = mats["w_600_mat"][target_indices]
    w_1500_sub = mats["w_1500_mat"][target_indices]
    w_down_sub = mats["w_down_mat"][target_indices]
    w_up_sub = mats["w_up_mat"][target_indices]
    w_hav_sub = mats["w_hav_mat"][target_indices]

    valid = np.broadcast_to(src_mask, (n_targets, len(src_mask))).copy()
    if exclude_same_spine:
        valid &= ~mats["same_spine_mat"][target_indices]

    safe_delays = np.where(src_mask, snap_delays, 0.0)
    valid_counts = valid.sum(axis=1)
    safe_counts = np.maximum(1, valid_counts)
    city_mean = (valid * safe_delays).sum(axis=1) / safe_counts
    diff_sq = np.where(valid, (safe_delays - city_mean[:, None]) ** 2, 0.0)
    city_std = np.sqrt(diff_sq.sum(axis=1) / safe_counts)

    cls_valid = valid & (exact_cls_sub > 0.5)
    cls_cnt = cls_valid.sum(axis=1)
    class_mean = np.where(
        cls_cnt > 0,
        (cls_valid * safe_delays).sum(axis=1) / np.maximum(1, cls_cnt),
        city_mean,
    )

    row_arange = np.arange(n_targets)
    masked_dist = np.where(valid, dist_sub, np.inf)
    nearest_idx = np.argmin(masked_dist, axis=1)
    nearest_dist = masked_dist[row_arange, nearest_idx]
    has_graph_neighbor = np.isfinite(nearest_dist) & (nearest_dist <= 3500.0)
    nearest_delay = np.where(has_graph_neighbor, snap_delays[nearest_idx], np.nan)
    nearest_graph_dist_capped = np.minimum(nearest_dist, 4000.0)

    # Directed downstream & upstream neighbor summaries
    down_valid_dist = np.where(valid, down_dist_sub, np.inf)
    down_min_dist = np.minimum(np.min(down_valid_dist, axis=1), 3000.0)
    wdown = np.where(valid, w_down_sub, 0.0)
    wdown_sum = wdown.sum(axis=1)
    downstream_idw = np.where(wdown_sum > 0, (wdown * safe_delays).sum(axis=1) / np.maximum(1e-12, wdown_sum), np.nan)

    up_valid_dist = np.where(valid, up_dist_sub, np.inf)
    up_min_dist = np.minimum(np.min(up_valid_dist, axis=1), 3000.0)
    wup = np.where(valid, w_up_sub, 0.0)
    wup_sum = wup.sum(axis=1)
    upstream_idw = np.where(wup_sum > 0, (wup * safe_delays).sum(axis=1) / np.maximum(1e-12, wup_sum), np.nan)

    same_dir_dist = np.where(valid & (align_sub >= 0.5) & (dist_sub <= 3500.0), dist_sub, np.inf)
    sd_idx = np.argmin(same_dir_dist, axis=1)
    sd_ok = np.isfinite(same_dir_dist[row_arange, sd_idx])
    nearest_same_dir_delay = np.where(sd_ok, snap_delays[sd_idx], np.nan)

    same_cls_dist = np.where(cls_valid & (dist_sub <= 3500.0), dist_sub, np.inf)
    sc_idx = np.argmin(same_cls_dist, axis=1)
    sc_ok = np.isfinite(same_cls_dist[row_arange, sc_idx])
    nearest_same_class_delay = np.where(sc_ok, snap_delays[sc_idx], np.nan)

    w600 = np.where(valid, w_600_sub, 0.0)
    w600_sum = w600.sum(axis=1)
    idw_600_strict = np.where(w600_sum > 0, (w600 * safe_delays).sum(axis=1) / np.maximum(1e-12, w600_sum), np.nan)

    w1500 = np.where(valid, w_1500_sub, 0.0)
    w1500_sum = w1500.sum(axis=1)
    idw_1500 = np.where(w1500_sum > 0, (w1500 * safe_delays).sum(axis=1) / np.maximum(1e-12, w1500_sum), np.nan)

    graph_idw_pred = idw_600_strict.copy()
    missing_mask = ~np.isfinite(graph_idw_pred)
    if np.any(missing_mask):
        for r in np.flatnonzero(missing_mask):
            avail_cols = np.flatnonzero(valid[r])
            if len(avail_cols) == 0:
                graph_idw_pred[r] = city_mean[r]
                continue
            h_vals = hav_sub[r, avail_cols]
            top_cols = avail_cols[np.argsort(h_vals)[:5]]
            kw = w_hav_sub[r, top_cols]
            kw_sum = kw.sum()
            graph_idw_pred[r] = (
                float((kw * snap_delays[top_cols]).sum() / kw_sum) if kw_sum > 0 else city_mean[r]
            )

    monitored_1000m = (valid & (dist_sub <= 1000.0)).sum(axis=1).astype(np.float64)

    feats = np.column_stack(
        [
            graph_idw_pred,
            idw_600_strict,
            idw_1500,
            downstream_idw,
            upstream_idw,
            down_min_dist,
            up_min_dist,
            nearest_graph_dist_capped,
            nearest_delay,
            nearest_same_dir_delay,
            nearest_same_class_delay,
            monitored_1000m,
            city_mean,
            city_std,
            class_mean,
            static_arrays["highway_rank"][target_indices],
            static_arrays["dist_to_cbd_km"][target_indices],
            static_arrays["inbound_to_cbd_align"][target_indices],
            static_arrays["expected_free_flow_kph"][target_indices],
            static_arrays["junction_density_per_km"][target_indices],
            static_arrays["leg_length_km"][target_indices],
            np.full(n_targets, hour_sin, dtype=np.float64),
            np.full(n_targets, hour_cos, dtype=np.float64),
            np.full(n_targets, is_weekend, dtype=np.float64),
        ]
    )
    return {
        "features": feats,
        "citywide_mean": city_mean,
        "class_mean": class_mean,
        "graph_idw": graph_idw_pred,
        "nearest_graph_dist_m": nearest_dist,
    }


def _evaluate_predictions(
    y_ratio: np.ndarray,
    y_speed: np.ndarray,
    base_speed: np.ndarray,
    pred_ratio: np.ndarray,
) -> dict[str, Any]:
    pred_ratio = np.clip(pred_ratio, 0.5, 6.0)
    err = pred_ratio - y_ratio
    mae = float(np.mean(np.abs(err)))
    rmse = float(np.sqrt(np.mean(err ** 2)))
    r2 = float(r2_score(y_ratio, pred_ratio)) if len(y_ratio) >= 2 and np.std(y_ratio) > 1e-9 else 0.0

    pred_speed = base_speed / np.maximum(0.5, pred_ratio)
    speed_mae = float(np.mean(np.abs(pred_speed - y_speed)))

    y_tier = np.array([classify_tier(v) for v in y_ratio], dtype=int)
    p_tier = np.array([classify_tier(v) for v in pred_ratio], dtype=int)
    tier_exact = float(np.mean(y_tier == p_tier))
    tier_within1 = float(np.mean(np.abs(y_tier - p_tier) <= 1))

    y_cong = (y_ratio >= 1.55).astype(int)
    p_cong = (pred_ratio >= 1.55).astype(int)
    cong_f1 = float(f1_score(y_cong, p_cong, zero_division=0))
    cong_prec = float(precision_score(y_cong, p_cong, zero_division=0))
    cong_rec = float(recall_score(y_cong, p_cong, zero_division=0))

    return {
        "n_obs": int(len(y_ratio)),
        "delay_ratio_mae": round(mae, 4),
        "delay_ratio_rmse": round(rmse, 4),
        "delay_ratio_r2": round(r2, 4),
        "speed_mae_kph": round(speed_mae, 2),
        "tier_exact_acc": round(tier_exact, 4),
        "tier_within1_acc": round(tier_within1, 4),
        "congested_f1": round(cong_f1, 4),
        "congested_precision": round(cong_prec, 4),
        "congested_recall": round(cong_rec, 4),
    }


def _fit_residual_gbdt(X_tr: np.ndarray, y_tr: np.ndarray) -> HistGradientBoostingRegressor:
    """Fit a residual GBDT, zero-filling any all-NaN column that breaks quantile binning."""
    gbdt = HistGradientBoostingRegressor(
        max_depth=4,
        max_iter=150,
        learning_rate=0.05,
        min_samples_leaf=min(50, max(5, len(y_tr) // 20)),
        l2_regularization=2.0,
        random_state=42,
    )
    all_nan = np.all(np.isnan(X_tr), axis=0)
    X_fit = X_tr.copy() if np.any(all_nan) else X_tr
    if np.any(all_nan):
        X_fit[:, all_nan] = 0.0
    gbdt.fit(X_fit, y_tr - X_tr[:, 0])
    return gbdt


def _determine_validated_radius(distance_decay_rows: list[dict[str, Any]], best_model: str) -> float:
    best_by_bucket = {r["bucket"]: r for r in distance_decay_rows if r["model"] == best_model}
    city_by_bucket = {r["bucket"]: r for r in distance_decay_rows if r["model"] == "citywide_mean"}
    validated = 0.0
    for b_label, _lo, hi in DISTANCE_BUCKETS[:-1]:
        b_best = best_by_bucket.get(b_label)
        b_city = city_by_bucket.get(b_label)
        if not b_best or not b_city or b_best["n_obs"] == 0:
            continue
        beats_city = b_best["delay_ratio_mae"] < b_city["delay_ratio_mae"]
        good_tier = b_best["tier_within1_acc"] >= 0.85 if hi > 250.0 else True
        if beats_city and good_tier:
            validated = min(1000.0, hi)
        else:
            break
    return validated


def _run_virtual_sensor_benchmark(
    snap_records: list[dict[str, Any]],
    usable: pd.DataFrame,
    leg_ids: list[str],
    leg_spines: np.ndarray,
    mats: dict[str, np.ndarray],
    static_arrays: dict[str, np.ndarray],
    folds: list[tuple[np.ndarray, np.ndarray]],
) -> dict[str, Any] | None:
    """Evaluate 1-2 day calibrated virtual sensors vs. zero-shot models on held-out future day(s)."""
    unique_dates = sorted({srec["local_date"] for srec in snap_records})
    if len(unique_dates) < 2:
        return None
    n_cal_days = min(2, len(unique_dates) - 1)
    cal_dates = unique_dates[:n_cal_days]
    test_dates = unique_dates[n_cal_days:]
    test_start = pd.Timestamp(test_dates[0], tz=LOCAL_TZ).tz_convert("UTC")
    fitted = fit_calibration_free_flow(usable, test_start)
    static_baselines = usable.groupby("leg_id")["baseline_ff_sec"].first().to_dict()
    factors = np.ones(len(leg_ids))
    for index, lid in enumerate(leg_ids):
        if lid in fitted:
            factors[index] = fitted[lid] / static_baselines[lid]
    calibrated = [
        {
            **s,
            "calibrated_target_delays": np.clip(s["raw_static_delays"] / factors, 0.5, 6.0),
            "obs_mask": s["obs_mask"] & (
                s["observable_before_test"] if s["local_date"] in cal_dates else True
            ),
        }
        for s in snap_records
    ]
    cal_snaps = [s for s in calibrated if s["local_date"] in cal_dates]
    test_snaps = [s for s in calibrated if s["local_date"] in test_dates]
    if not cal_snaps or not test_snaps:
        return None

    eval_ys: list[np.ndarray] = []
    eval_spds: list[np.ndarray] = []
    eval_bsps: list[np.ndarray] = []
    pred_buckets: dict[str, list[np.ndarray]] = {
        "zero_shot_citywide": [],
        "zero_shot_graph_idw": [],
        "zero_shot_spatial_gbdt": [],
        "calibrated_time_only": [],
        "calibrated_bias_idw": [],
        "calibrated_sensors_only_ridge": [],
        "calibrated_virtual_sensor_ridge": [],
    }

    for train_leg_arr, test_leg_arr in folds:
        monitored_mask = np.zeros(len(leg_ids), dtype=bool)
        monitored_mask[train_leg_arr] = True
        test_mask = np.zeros(len(leg_ids), dtype=bool)
        test_mask[test_leg_arr] = True

        # Fit strictly on permanent corridors during calibration days for zero-shot GBDT baseline
        X_tr_parts, y_tr_parts = [], []
        for srec in cal_snaps:
            tr_targets = np.flatnonzero(srec["obs_mask"] & monitored_mask)
            if len(tr_targets) >= 2:
                out = _compute_snapshot_features_for_rows(
                    srec["delays"],
                    srec["obs_mask"],
                    mats,
                    static_arrays,
                    monitored_mask,
                    tr_targets,
                    exclude_same_spine=True,
                    hour_sin=srec["hour_sin"],
                    hour_cos=srec["hour_cos"],
                    is_weekend=srec["is_weekend"],
                )
                X_tr_parts.append(out["features"])
                y_tr_parts.append(srec["delays"][tr_targets])
        gbdt = _fit_residual_gbdt(np.vstack(X_tr_parts), np.concatenate(y_tr_parts)) if X_tr_parts else None

        # Precompute spatial context on calibration and test snapshots for all retired legs in fold
        def _collect_context(snaps_subset: list[dict[str, Any]]) -> dict[int, dict[str, np.ndarray]]:
            ctx: dict[int, dict[str, np.ndarray]] = {}
            for s_idx, srec in enumerate(snaps_subset):
                te_targets = np.flatnonzero(srec["obs_mask"] & test_mask)
                if len(te_targets) == 0:
                    continue
                out = _compute_snapshot_features_for_rows(
                    srec["delays"],
                    srec["obs_mask"],
                    mats,
                    static_arrays,
                    monitored_mask,
                    te_targets,
                    exclude_same_spine=True,
                    hour_sin=srec["hour_sin"],
                    hour_cos=srec["hour_cos"],
                    is_weekend=srec["is_weekend"],
                )
                ctx[s_idx] = {
                    "leg_pos": {int(lid_idx): pos for pos, lid_idx in enumerate(te_targets)},
                    "out": out,
                }
            return ctx

        cal_ctx = _collect_context(cal_snaps)
        test_ctx = _collect_context(test_snaps)

        # Fit per-retired-leg Ridge calibration using K nearest permanent corridor legs during calibration days
        k_sensors = min(15, len(train_leg_arr))
        for t_idx in test_leg_arr:
            ti = int(t_idx)
            # Rank monitored legs by (graph_dist, haversine)
            mon_order = sorted(
                train_leg_arr.tolist(),
                key=lambda s: (
                    float(mats["dist_mat"][ti, int(s)]) if np.isfinite(mats["dist_mat"][ti, int(s)]) else 1e9,
                    float(mats["hav_mat"][ti, int(s)]),
                ),
            )[:k_sensors]
            mon_cols = np.array(mon_order, dtype=int)

            def _build_leg_matrix(snaps_subset: list[dict[str, Any]], ctx: dict[int, dict[str, Any]]):
                rows_x, rows_sens, rows_time, rows_idw, rows_city, rows_feat, ys, spds, bsps = (
                    [],
                    [],
                    [],
                    [],
                    [],
                    [],
                    [],
                    [],
                    [],
                )
                for s_idx, srec in enumerate(snaps_subset):
                    c = ctx.get(s_idx)
                    if c is None or ti not in c["leg_pos"]:
                        continue
                    pos = c["leg_pos"][ti]
                    out = c["out"]
                    idw_val = float(out["graph_idw"][pos])
                    city_val = float(out["citywide_mean"][pos])
                    sensor_vals = srec["delays"][mon_cols]
                    sensor_vals = np.where(srec["obs_mask"][mon_cols], sensor_vals, idw_val)
                    hs, hc = float(srec["hour_sin"]), float(srec["hour_cos"])
                    hs2 = 2.0 * hs * hc
                    hc2 = hc * hc - hs * hs
                    x_sens = np.concatenate([sensor_vals, np.array([idw_val, city_val])])
                    x_time = np.array([hs, hc, hs2, hc2], dtype=np.float64)
                    x_vec = np.concatenate([x_sens, np.array([hs, hc])])
                    rows_x.append(x_vec)
                    rows_sens.append(x_sens)
                    rows_time.append(x_time)
                    rows_idw.append(idw_val)
                    rows_city.append(city_val)
                    rows_feat.append(out["features"][pos])
                    ys.append(float(srec["calibrated_target_delays"][ti]))
                    spds.append(float(srec["speeds"][ti]))
                    bsps.append(float(srec["base_speeds"][ti]))
                if not rows_x:
                    return None
                return {
                    "X": np.vstack(rows_x),
                    "X_sens": np.vstack(rows_sens),
                    "X_time": np.vstack(rows_time),
                    "idw": np.array(rows_idw, dtype=np.float64),
                    "city": np.array(rows_city, dtype=np.float64),
                    "feats": np.vstack(rows_feat),
                    "y": np.array(ys, dtype=np.float64),
                    "spd": np.array(spds, dtype=np.float64),
                    "bsp": np.array(bsps, dtype=np.float64),
                }

            cal_data = _build_leg_matrix(cal_snaps, cal_ctx)
            te_data = _build_leg_matrix(test_snaps, test_ctx)
            if te_data is None:
                continue

            if cal_data is not None and len(cal_data["y"]) >= 4:
                time_model = Ridge(alpha=5.0)
                time_model.fit(cal_data["X_time"], cal_data["y"])
                pred_time = np.clip(time_model.predict(te_data["X_time"]), 0.5, 6.0)

                bias_model = Ridge(alpha=5.0)
                bias_model.fit(cal_data["idw"][:, None], cal_data["y"])
                pred_bias = np.clip(bias_model.predict(te_data["idw"][:, None]), 0.5, 6.0)

                sens_model = Ridge(alpha=15.0)
                sens_model.fit(cal_data["X_sens"], cal_data["y"])
                pred_sens = np.clip(sens_model.predict(te_data["X_sens"]), 0.5, 6.0)

                ridge_model = Ridge(alpha=15.0)
                ridge_model.fit(cal_data["X"], cal_data["y"])
                pred_ridge = np.clip(ridge_model.predict(te_data["X"]), 0.5, 6.0)
            else:
                pred_time = (
                    np.full_like(te_data["city"], float(np.mean(cal_data["y"])))
                    if (cal_data is not None and len(cal_data["y"]) >= 1)
                    else te_data["city"]
                )
                pred_bias = te_data["idw"]
                pred_sens = te_data["idw"]
                pred_ridge = te_data["idw"]

            pred_gbdt = (
                np.clip(te_data["feats"][:, 0] + gbdt.predict(te_data["feats"]), 0.5, 6.0)
                if gbdt is not None
                else te_data["idw"]
            )

            # Score every model against the same static target reference. Only
            # the calibrated models may translate via a retired target's fitted baseline.
            static_target = np.array([
                s["delays"][ti] for i, s in enumerate(test_snaps)
                if i in test_ctx and ti in test_ctx[i]["leg_pos"]
            ])
            eval_ys.append(static_target)
            eval_spds.append(te_data["spd"])
            eval_bsps.append(te_data["bsp"])
            pred_buckets["zero_shot_citywide"].append(te_data["city"])
            pred_buckets["zero_shot_graph_idw"].append(te_data["idw"])
            pred_buckets["zero_shot_spatial_gbdt"].append(pred_gbdt)
            for name, pred in (
                ("calibrated_time_only", pred_time),
                ("calibrated_bias_idw", pred_bias),
                ("calibrated_sensors_only_ridge", pred_sens),
                ("calibrated_virtual_sensor_ridge", pred_ridge),
            ):
                pred_buckets[name].append(np.clip(pred * factors[ti], 0.5, 6.0))

    if not eval_ys:
        return None

    y_all = np.concatenate(eval_ys)
    spd_all = np.concatenate(eval_spds)
    bsp_all = np.concatenate(eval_bsps)
    models_out = []
    for m_name in (
        "zero_shot_citywide",
        "zero_shot_graph_idw",
        "zero_shot_spatial_gbdt",
        "calibrated_time_only",
        "calibrated_bias_idw",
        "calibrated_sensors_only_ridge",
        "calibrated_virtual_sensor_ridge",
    ):
        metrics = _evaluate_predictions(y_all, spd_all, bsp_all, np.concatenate(pred_buckets[m_name]))
        models_out.append({"model": m_name, **metrics})

    return {
        "calibration_dates": cal_dates,
        "test_dates": test_dates,
        "calibration_snapshots": len(cal_snaps),
        "test_snapshots": len(test_snaps),
        "calibration_cutoff_utc": test_start.isoformat(),
        "legs_with_calibrated_free_flow": len(fitted),
        "scoring_baseline": "static_graph_free_flow",
        "models": models_out,
    }


def without_held_edges(train_indices, test_indices, edges_by_leg):
    """Remove whole source legs that traverse a held-out directed edge."""
    held = set().union(*(edges_by_leg[i] for i in test_indices))
    return np.array([i for i in train_indices if held.isdisjoint(edges_by_leg[i])], dtype=int)


def _evaluate_midpoint_estimator(config, leg_ids, snap_records, folds):
    catalog = midpoint_catalog(config)
    targets = []
    for train_indices, test_indices in folds:
        sources = {leg_ids[i]: catalog[leg_ids[i]] for i in train_indices}
        candidates = {}
        for i in test_indices:
            target = catalog[leg_ids[i]]
            if target["highway"] in ARTERIAL_HIGHWAYS:
                candidates[i] = rank_midpoint_probes(
                    target["point"], target["highway"], target["bearing"], sources
                )
        targets.append((train_indices, candidates))
    truth, speed, free_flow, estimates, baseline = [], [], [], [], []
    eligible = 0
    for train_indices, candidates in targets:
        for snapshot in snap_records:
            delays = {leg_ids[i]: snapshot["delays"][i] for i in train_indices if snapshot["obs_mask"][i]}
            city_mean = sum(delays.values()) / len(delays) if delays else None
            for i, probes in candidates.items():
                if not snapshot["obs_mask"][i]:
                    continue
                eligible += 1
                estimate, _ = estimate_midpoint_delay(probes, delays)
                if estimate is None:
                    continue
                estimates.append(estimate)
                truth.append(snapshot["delays"][i])
                speed.append(snapshot["speeds"][i])
                free_flow.append(snapshot["base_speeds"][i])
                baseline.append(city_mean)
    arrays = [np.array(values) for values in (truth, speed, free_flow)]
    return {
        "estimator": API_SPATIAL_ESTIMATOR,
        "radius_m": API_SPATIAL_RADIUS_M,
        "validation_design": "leave_spines_out_same_sweep",
        "eligible_observations": eligible,
        "estimated_observations": len(estimates),
        "coverage_fraction": len(estimates) / eligible if eligible else None,
        "metrics": _evaluate_predictions(*arrays, np.array(estimates)) if estimates else None,
        "citywide_mean_same_subset": _evaluate_predictions(*arrays, np.array(baseline)) if estimates else None,
    }


def _plot_spatial_inference(
    model_rows: list[dict[str, Any]],
    decay_rows: list[dict[str, Any]],
    best_model: str,
    virtual_sensor: dict[str, Any] | None,
    out_path: Path,
) -> None:
    ncols = 3 if virtual_sensor and virtual_sensor.get("models") else 2
    fig, axes = plt.subplots(1, ncols, figsize=(6.1 * ncols, 4.8))

    ax0 = axes[0]
    labels = [r["model"] for r in model_rows]
    maes = [r["delay_ratio_mae"] for r in model_rows]
    colors = ["#64748b" if m != best_model else "#0284c7" for m in labels]
    bars = ax0.bar(labels, maes, color=colors, width=0.55)
    for bar, val in zip(bars, maes):
        ax0.text(bar.get_x() + bar.get_width() / 2.0, val + 0.005, f"{val:.3f}", ha="center", va="bottom", fontsize=9)
    ax0.set_title("5-Fold Zero-Shot Leave-Spines-Out")
    ax0.set_ylabel("Delay Ratio MAE")
    ax0.tick_params(axis="x", rotation=15)
    ax0.grid(axis="y", alpha=0.25)

    ax1 = axes[1]
    bucket_names = [b[0] for b in DISTANCE_BUCKETS]
    x = np.arange(len(bucket_names))
    plot_models = [("graph_idw", "#16a34a", "o-"), ("spatial_gbdt", "#0284c7", "s-"), ("citywide_mean", "#dc2626", "--")]
    for m_name, color, style in plot_models:
        by_b = {r["bucket"]: r["delay_ratio_mae"] for r in decay_rows if r["model"] == m_name}
        vals = [by_b.get(b, np.nan) for b in bucket_names]
        ax1.plot(x, vals, style, color=color, linewidth=2.0, markersize=6, label=m_name)
    ax1.set_xticks(x)
    ax1.set_xticklabels(bucket_names)
    ax1.set_title("Spatial Accuracy vs. Graph Distance")
    ax1.set_xlabel("Distance to Nearest Monitored Probe")
    ax1.set_ylabel("Delay Ratio MAE")
    ax1.grid(alpha=0.25)
    ax1.legend()

    if ncols == 3 and virtual_sensor:
        ax2 = axes[2]
        vs_models = virtual_sensor["models"]
        v_labels = [
            m["model"]
            .replace("zero_shot_", "ZS: ")
            .replace("calibrated_virtual_sensor_ridge", "Cal: Ridge+Time")
            .replace("calibrated_sensors_only_ridge", "Cal: SensorsOnly")
            .replace("calibrated_bias_idw", "Cal: Bias-IDW")
            .replace("calibrated_time_only", "Cal: TimeOnly")
            for m in vs_models
        ]
        v_maes = [m["delay_ratio_mae"] for m in vs_models]
        v_colors = [
            "#64748b"
            if m["model"].startswith("zero_shot")
            else ("#f59e0b" if m["model"] == "calibrated_time_only" else "#16a34a")
            for m in vs_models
        ]
        v_bars = ax2.bar(v_labels, v_maes, color=v_colors, width=0.58)
        for bar, val in zip(v_bars, v_maes):
            ax2.text(bar.get_x() + bar.get_width() / 2.0, val + 0.005, f"{val:.3f}", ha="center", va="bottom", fontsize=9)
        ax2.set_title(f"Future Test ({', '.join(virtual_sensor['test_dates'])})")
        ax2.set_ylabel("Delay Ratio MAE")
        ax2.tick_params(axis="x", rotation=18)
        ax2.grid(axis="y", alpha=0.25)

    plt.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def run_spatial_inference(
    config_path: Path = DEFAULT_CORRIDORS_CONFIG,
    graph_path: Path = DEFAULT_GRAPH,
    data_dir: Path | None = None,
    git_ref: str | None = None,
    route_audit_path: Path | None = None,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    n_folds: int = 5,
    max_cutoff_m: float = 3500.0,
) -> dict[str, Any]:
    """Run Leave-Spines-Out + Virtual Sensor spatial traffic inference validation and export artifacts."""
    config, obs_df, _weather_df = load_corridor_dataset(
        config_path=config_path,
        data_dir=data_dir,
        git_ref=git_ref,
        route_audit=route_audit_path,
    )
    network = load_road_graph(graph_path, expected_version=config.get("graph_version"))
    leg_meta = extract_leg_metadata(config, network)
    usable_df = prepare_spatial_observations(config, obs_df, leg_meta)

    leg_ids = sorted(leg_meta.keys())
    leg_to_idx = {lid: i for i, lid in enumerate(leg_ids)}
    static_arrays = {
        "highway_rank": np.array([leg_meta[lid]["highway_rank"] for lid in leg_ids], dtype=np.float64),
        "dist_to_cbd_km": np.array([leg_meta[lid]["dist_to_cbd_km"] for lid in leg_ids], dtype=np.float64),
        "inbound_to_cbd_align": np.array([leg_meta[lid]["inbound_to_cbd_align"] for lid in leg_ids], dtype=np.float64),
        "expected_free_flow_kph": np.array([leg_meta[lid]["expected_free_flow_kph"] for lid in leg_ids], dtype=np.float64),
        "junction_density_per_km": np.array([leg_meta[lid]["junction_density_per_km"] for lid in leg_ids], dtype=np.float64),
        "leg_length_km": np.array([leg_meta[lid]["leg_length_km"] for lid in leg_ids], dtype=np.float64),
    }
    leg_spines = np.array([leg_meta[lid]["spine_id"] for lid in leg_ids])
    unique_spines = sorted(set(leg_spines))
    actual_folds = min(int(n_folds), len(unique_spines))
    if actual_folds < 2:
        raise ValueError("Need at least 2 distinct spine_id groups for Leave-Spines-Out validation")

    g_undir = build_undirected_distance_graph(network)
    dist_by_leg = compute_leg_graph_distances(g_undir, leg_meta, cutoff_m=max_cutoff_m)
    pairwise = compute_pairwise_leg_spatial(leg_meta, dist_by_leg, cutoff_m=max_cutoff_m)

    g_dir = build_directed_distance_graph(network)
    downstream_by_leg, upstream_by_leg = compute_directed_leg_distances(g_dir, leg_meta, cutoff_m=2500.0)
    mats = _precompute_spatial_matrices(leg_ids, leg_meta, pairwise, downstream_by_leg, upstream_by_leg)

    usable_df["leg_idx"] = usable_df["leg_id"].map(leg_to_idx)
    dates = sorted(usable_df["local_date_str"].unique())
    test_start = (
        pd.Timestamp(dates[min(2, len(dates) - 1)], tz=LOCAL_TZ).tz_convert("UTC")
        if len(dates) >= 2 else None
    )
    snap_records: list[dict[str, Any]] = []
    for sid, grp in usable_df.groupby("snapshot_id", sort=False):
        delays = np.full(len(leg_ids), np.nan, dtype=np.float64)
        speeds = np.full(len(leg_ids), np.nan, dtype=np.float64)
        base_speeds = np.full(len(leg_ids), np.nan, dtype=np.float64)
        obs_mask = np.zeros(len(leg_ids), dtype=bool)
        raw_static_delays = delays.copy()
        observable_before_test = obs_mask.copy()
        idx_arr = grp["leg_idx"].to_numpy(dtype=int)
        delays[idx_arr] = grp["delay_ratio"].to_numpy(dtype=np.float64)
        speeds[idx_arr] = grp["obs_speed_kph"].to_numpy(dtype=np.float64)
        base_speeds[idx_arr] = grp["baseline_speed_kph"].to_numpy(dtype=np.float64)
        obs_mask[idx_arr] = True
        raw_static_delays[idx_arr] = (grp["duration_sec"] / grp["baseline_ff_sec"]).to_numpy()
        if test_start is not None:
            observable_before_test[idx_arr] = (grp["avail_ts"] < test_start).to_numpy()
        first_row = grp.iloc[0]
        snap_records.append(
            {
                "snapshot_id": str(sid),
                "local_date": str(first_row["local_date_str"]),
                "delays": delays,
                "raw_static_delays": raw_static_delays,
                "observable_before_test": observable_before_test,
                "speeds": speeds,
                "base_speeds": base_speeds,
                "obs_mask": obs_mask,
                "hour_sin": float(first_row["hour_sin"]),
                "hour_cos": float(first_row["hour_cos"]),
                "is_weekend": float(first_row["is_weekend"]),
            }
        )

    # Equal-sized groups in GroupKFold are ordered by NumPy's unstable argsort.
    # Preserve the original published split across CPU dispatch implementations.
    manifest = json.loads((DEFAULT_CORRIDORS_CONFIG.parent / "spatial_benchmark_folds.json").read_text())
    if (config["corridors_version"] == manifest["corridors_version"] and
            actual_folds == len(manifest["held_spines"])):
        held = manifest["held_spines"]
        if (sorted(s for group in held for s in group) != unique_spines
                or config["graph_version"] != manifest["graph_version"]):
            raise ValueError("Frozen spatial folds disagree with the configured graph or spines")
        masks = [np.isin(leg_spines, group) for group in held]
        partitions = [(np.flatnonzero(~mask), np.flatnonzero(mask)) for mask in masks]
    else:
        partitions = GroupKFold(actual_folds).split(leg_ids, groups=leg_spines)
    edges_by_leg = [leg_meta[lid]["edge_ids"] for lid in leg_ids]
    folds = [
        (without_held_edges(train, test, edges_by_leg), test)
        for train, test in partitions
    ]
    if any(len(train) == 0 for train, _ in folds):
        raise ValueError("No non-overlapping source legs in a held-out fold")

    oof_y_ratio: list[np.ndarray] = []
    oof_y_speed: list[np.ndarray] = []
    oof_base_speed: list[np.ndarray] = []
    oof_nearest_dist: list[np.ndarray] = []
    oof_preds: dict[str, list[np.ndarray]] = {
        "citywide_mean": [],
        "class_mean": [],
        "graph_idw": [],
        "spatial_gbdt": [],
    }

    for fold_idx, (train_leg_arr, test_leg_arr) in enumerate(folds):
        if set(leg_spines[train_leg_arr]) & set(leg_spines[test_leg_arr]):
            raise AssertionError(f"Spine leakage detected in fold {fold_idx}")

        monitored_mask = np.zeros(len(leg_ids), dtype=bool)
        monitored_mask[train_leg_arr] = True
        test_mask = np.zeros(len(leg_ids), dtype=bool)
        test_mask[test_leg_arr] = True

        X_train_parts, y_train_parts, X_test_parts = [], [], []
        for srec in snap_records:
            obs_mask = srec["obs_mask"]
            delays = srec["delays"]

            train_targets = np.flatnonzero(obs_mask & monitored_mask)
            if len(train_targets) >= 2:
                tr_out = _compute_snapshot_features_for_rows(
                    delays,
                    obs_mask,
                    mats,
                    static_arrays,
                    monitored_mask,
                    train_targets,
                    exclude_same_spine=True,
                    hour_sin=srec["hour_sin"],
                    hour_cos=srec["hour_cos"],
                    is_weekend=srec["is_weekend"],
                )
                X_train_parts.append(tr_out["features"])
                y_train_parts.append(delays[train_targets])

            test_targets = np.flatnonzero(obs_mask & test_mask)
            if len(test_targets) >= 1:
                te_out = _compute_snapshot_features_for_rows(
                    delays,
                    obs_mask,
                    mats,
                    static_arrays,
                    monitored_mask,
                    test_targets,
                    exclude_same_spine=True,
                    hour_sin=srec["hour_sin"],
                    hour_cos=srec["hour_cos"],
                    is_weekend=srec["is_weekend"],
                )
                X_test_parts.append(te_out["features"])
                oof_y_ratio.append(delays[test_targets])
                oof_y_speed.append(srec["speeds"][test_targets])
                oof_base_speed.append(srec["base_speeds"][test_targets])
                oof_nearest_dist.append(te_out["nearest_graph_dist_m"])
                oof_preds["citywide_mean"].append(te_out["citywide_mean"])
                oof_preds["class_mean"].append(te_out["class_mean"])
                oof_preds["graph_idw"].append(te_out["graph_idw"])

        if X_test_parts:
            X_tr = np.vstack(X_train_parts)
            y_tr = np.concatenate(y_train_parts)
            X_te = np.vstack(X_test_parts)
            gbdt = _fit_residual_gbdt(X_tr, y_tr)
            # Residual prediction over graph_idw_base guarantees graceful behavior at >1500m
            res_pred = np.clip(X_te[:, 0] + gbdt.predict(X_te), 0.5, 6.0)
            oof_preds["spatial_gbdt"].append(res_pred)

    all_y_ratio = np.concatenate(oof_y_ratio)
    all_y_speed = np.concatenate(oof_y_speed)
    all_base_speed = np.concatenate(oof_base_speed)
    all_nearest_dist = np.concatenate(oof_nearest_dist)
    all_preds = {m: np.concatenate(parts) for m, parts in oof_preds.items()}

    model_rows: list[dict[str, Any]] = []
    for m_name in ("citywide_mean", "class_mean", "graph_idw", "spatial_gbdt"):
        metrics = _evaluate_predictions(all_y_ratio, all_y_speed, all_base_speed, all_preds[m_name])
        model_rows.append({"model": m_name, **metrics})

    best_model_row = min(model_rows, key=lambda r: (r["delay_ratio_mae"], r["delay_ratio_rmse"]))
    best_model = str(best_model_row["model"])

    decay_rows: list[dict[str, Any]] = []
    for b_label, lo, hi in DISTANCE_BUCKETS:
        if math.isinf(hi):
            b_mask = (~np.isfinite(all_nearest_dist)) | (all_nearest_dist >= lo)
        else:
            b_mask = np.isfinite(all_nearest_dist) & (all_nearest_dist >= lo) & (all_nearest_dist < hi)
        if not np.any(b_mask):
            continue
        for m_name in ("citywide_mean", "class_mean", "graph_idw", "spatial_gbdt"):
            bm = _evaluate_predictions(
                all_y_ratio[b_mask],
                all_y_speed[b_mask],
                all_base_speed[b_mask],
                all_preds[m_name][b_mask],
            )
            decay_rows.append({"bucket": b_label, "model": m_name, **bm})

    validated_radius_m = _determine_validated_radius(decay_rows, best_model)

    ablation_rows: list[dict[str, Any]] = []
    for frac in (0.25, 0.50, 0.75, 0.80):
        n_keep = max(1, min(len(unique_spines) - 1, int(round(frac * len(unique_spines)))))
        seed_maes_idw, seed_maes_city, seed_sp_idw, seed_f1_idw, seed_tier1_idw = [], [], [], [], []
        for seed in (11, 22, 33):
            rng = np.random.default_rng(seed)
            kept_spines = set(rng.choice(unique_spines, size=n_keep, replace=False))
            mon_mask = np.array([sp in kept_spines for sp in leg_spines], dtype=bool)
            tst_mask = ~mon_mask
            sources = without_held_edges(np.flatnonzero(mon_mask), np.flatnonzero(tst_mask), edges_by_leg)
            mon_mask[:] = False
            mon_mask[sources] = True
            if not len(sources):
                continue
            ys, spds, bsps, p_idw, p_city = [], [], [], [], []
            for srec in snap_records:
                tst_targets = np.flatnonzero(srec["obs_mask"] & tst_mask)
                if len(tst_targets) == 0:
                    continue
                out = _compute_snapshot_features_for_rows(
                    srec["delays"],
                    srec["obs_mask"],
                    mats,
                    static_arrays,
                    mon_mask,
                    tst_targets,
                    exclude_same_spine=False,
                    hour_sin=srec["hour_sin"],
                    hour_cos=srec["hour_cos"],
                    is_weekend=srec["is_weekend"],
                )
                ys.append(srec["delays"][tst_targets])
                spds.append(srec["speeds"][tst_targets])
                bsps.append(srec["base_speeds"][tst_targets])
                p_idw.append(out["graph_idw"])
                p_city.append(out["citywide_mean"])
            if ys:
                m_idw = _evaluate_predictions(np.concatenate(ys), np.concatenate(spds), np.concatenate(bsps), np.concatenate(p_idw))
                m_city = _evaluate_predictions(np.concatenate(ys), np.concatenate(spds), np.concatenate(bsps), np.concatenate(p_city))
                seed_maes_idw.append(m_idw["delay_ratio_mae"])
                seed_maes_city.append(m_city["delay_ratio_mae"])
                seed_sp_idw.append(m_idw["speed_mae_kph"])
                seed_f1_idw.append(m_idw["congested_f1"])
                seed_tier1_idw.append(m_idw["tier_within1_acc"])
        if seed_maes_idw:
            ablation_rows.append(
                {
                    "monitored_spine_fraction": frac,
                    "monitored_spines": n_keep,
                    "graph_idw_delay_mae": round(float(np.mean(seed_maes_idw)), 4),
                    "citywide_delay_mae": round(float(np.mean(seed_maes_city)), 4),
                    "graph_idw_speed_mae_kph": round(float(np.mean(seed_sp_idw)), 2),
                    "graph_idw_tier_within1_acc": round(float(np.mean(seed_tier1_idw)), 4),
                    "graph_idw_congested_f1": round(float(np.mean(seed_f1_idw)), 4),
                }
            )

    virtual_sensor = _run_virtual_sensor_benchmark(
        snap_records=snap_records,
        usable=usable_df,
        leg_ids=leg_ids,
        leg_spines=leg_spines,
        mats=mats,
        static_arrays=static_arrays,
        folds=folds,
    )
    serving = _evaluate_midpoint_estimator(config, leg_ids, snap_records, folds)

    # The viewer uses its own graph-neighbor interpolation with a fixed search radius.
    effective_radius = 750.0
    _, unmon_refs = build_unmonitored_edge_inference_refs(network, config, max_radius_m=effective_radius)
    total_arterial_km = 0.0
    covered_arterial_km = 0.0
    inferred_edge_km = 0.0
    covered_edges = {int(eid) for c in config["corridors"] for l in c["legs"] for eid in l["edge_ids"]}
    seen_pairs: set[tuple[int, int, str]] = set()
    for u, v, _key, data in network.graph.edges(keys=True, data=True):
        hw = norm_highway(data.get("highway"))
        if hw not in ARTERIAL_HIGHWAYS:
            continue
        length_km = float(data["length_m"]) / 1000.0
        total_arterial_km += length_km
        eid = int(data["edge_id"])
        if eid in covered_edges:
            covered_arterial_km += length_km
        else:
            pk = (min(int(u), int(v)), max(int(u), int(v)), hw)
            if pk in unmon_refs and pk not in seen_pairs:
                seen_pairs.add(pk)
                inferred_edge_km += length_km

    network_extension = {
        "effective_radius_m": effective_radius,
        "total_arterial_directed_km": round(total_arterial_km, 2),
        "directly_monitored_arterial_directed_km": round(covered_arterial_km, 2),
        "inferred_unmonitored_arterial_pairs": len(unmon_refs),
        "inferred_unmonitored_arterial_centerline_km": round(inferred_edge_km, 2),
    }

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(model_rows).to_csv(out_dir / "model_comparison.csv", index=False)
    pd.DataFrame(decay_rows).to_csv(out_dir / "distance_decay.csv", index=False)
    pd.DataFrame(ablation_rows).to_csv(out_dir / "density_ablation.csv", index=False)
    if virtual_sensor and virtual_sensor.get("models"):
        pd.DataFrame(virtual_sensor["models"]).to_csv(out_dir / "virtual_sensor_comparison.csv", index=False)
    _plot_spatial_inference(
        model_rows,
        decay_rows,
        best_model,
        virtual_sensor,
        out_dir / "spatial_inference_comparison.png",
    )

    report = {
        "data_ref": git_ref,
        "corridors_version": config["corridors_version"],
        "graph_version": config["graph_version"],
        "snapshots": len(snap_records),
        "usable_observations": int(len(all_y_ratio)),
        "unique_legs_evaluated": int(usable_df["leg_id"].nunique()),
        "unique_spines_evaluated": int(len(unique_spines)),
        "cv_folds": actual_folds,
        "spatial_cv_dates": dates,
        "spatial_cv_design": "hold out entire spines within the same observation dates",
        "source_leg_exclusion": "exclude source legs that share a directed edge with a held-out leg",
        "fold_source_leg_counts": [len(train) for train, _ in folds],
        "zero_shot_baseline": "static_graph_free_flow",
        "route_geometry_audited": route_audit_path is not None,
        "excluded_detour_rows": int(obs_df["detour_flag"].sum()),
        "api_midpoint_estimator": serving,
        "best_model": best_model,
        "validated_radius_m": validated_radius_m,
        "best_model_metrics": best_model_row,
        "models": model_rows,
        "distance_decay": decay_rows,
        "density_ablation": ablation_rows,
        "virtual_sensor": virtual_sensor,
        "network_extension": network_extension,
    }
    (out_dir / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    lines = [
        "# Stage C: Greater Beirut Spatial Traffic Inference (Leave-Spines-Out & Virtual Sensors)",
        "",
        f"- **Corridors Version:** `{config['corridors_version']}` ({len(unique_spines)} spines, {usable_df['leg_id'].nunique()} active legs)",
        f"- **Data Scope:** `{len(snap_records)}` snapshots, `{len(all_y_ratio):,}` usable observations (`{actual_folds}`-fold Leave-Spines-Out CV)",
        f"- **Best Zero-Shot Model:** `{best_model}` (Delay Ratio MAE: `{best_model_row['delay_ratio_mae']}`, Speed MAE: `{best_model_row['speed_mae_kph']} km/h`, Tier +/-1: `{best_model_row['tier_within1_acc']:.1%}`)",
        f"- **Exploratory graph-model distance threshold:** `{validated_radius_m:.0f} m`",
        "- Spatial folds use static graph free-flow times and share dates. Source legs that share a directed edge with a withheld leg are excluded. Only the virtual-sensor test measures later-date generalization.",
        f"- The API midpoint estimator returned `{serving['estimated_observations']:,}/{serving['eligible_observations']:,}` estimates at its fixed `{API_SPATIAL_RADIUS_M:.0f} m` search radius. See `api_midpoint_estimator` in report.json for its own scores and a matched baseline.",
        "",
        "## 1. Zero-Shot Leave-Spines-Out Comparison (Never Probed Once)",
        "",
        "| Model | Delay Ratio MAE | RMSE | R^2 | Speed MAE (km/h) | Tier Exact | Tier +/-1 | Congested F1 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in model_rows:
        lines.append(
            f"| {r['model']} | {r['delay_ratio_mae']:.4f} | {r['delay_ratio_rmse']:.4f} | "
            f"{r['delay_ratio_r2']:.4f} | {r['speed_mae_kph']:.2f} | "
            f"{r['tier_exact_acc']:.1%} | {r['tier_within1_acc']:.1%} | {r['congested_f1']:.3f} |"
        )
    lines.extend(
        [
            "",
            "## 2. Error Decay vs. Graph Distance to Nearest Monitored Corridor",
            "",
            "| Distance Bucket | Model | Obs | Delay Ratio MAE | Speed MAE (km/h) | Tier +/-1 | Congested F1 |",
            "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for r in decay_rows:
        if r["model"] in ("citywide_mean", "graph_idw", "spatial_gbdt"):
            lines.append(
                f"| {r['bucket']} | {r['model']} | {r['n_obs']} | {r['delay_ratio_mae']:.4f} | "
                f"{r['speed_mae_kph']:.2f} | {r['tier_within1_acc']:.1%} | {r['congested_f1']:.3f} |"
            )

    if virtual_sensor and virtual_sensor.get("models"):
        lines.extend(
            [
                "",
                "## 3. Zero-Shot vs. Calibrated Virtual Sensor (Held-Out Future Day)",
                "",
                f"Calibrated on `{', '.join(virtual_sensor['calibration_dates'])}` (`{virtual_sensor['calibration_snapshots']}` snaps), then **retired** ($0 ongoing calls) and evaluated on `{', '.join(virtual_sensor['test_dates'])}` (`{virtual_sensor['test_snapshots']}` snaps):",
                "",
                "| Approach | Delay Ratio MAE | RMSE | R^2 | Speed MAE (km/h) | Tier Exact | Tier +/-1 | Congested F1 |",
                "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for r in virtual_sensor["models"]:
            lines.append(
                f"| {r['model']} | {r['delay_ratio_mae']:.4f} | {r['delay_ratio_rmse']:.4f} | "
                f"{r['delay_ratio_r2']:.4f} | {r['speed_mae_kph']:.2f} | "
                f"{r['tier_exact_acc']:.1%} | {r['tier_within1_acc']:.1%} | {r['congested_f1']:.3f} |"
            )

    lines.extend(
        [
            "",
            "## 4. Monitoring Density Ablation (3 Seeds)",
            "",
            "| Monitored Spines % | Spines Kept | Graph-IDW MAE | Citywide MAE | Speed MAE (km/h) | Tier +/-1 |",
            "| ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for r in ablation_rows:
        lines.append(
            f"| {r['monitored_spine_fraction']:.0%} | {r['monitored_spines']} | "
            f"{r['graph_idw_delay_mae']:.4f} | {r['citywide_delay_mae']:.4f} | "
            f"{r['graph_idw_speed_mae_kph']:.2f} | {r['graph_idw_tier_within1_acc']:.1%} |"
        )
    lines.extend(
        [
            "",
            "## 5. Network Coverage Extension (Zero Extra API Calls)",
            "",
            f"- **Directly monitored arterial/tertiary coverage:** `{covered_arterial_km:.2f} km` across `{total_arterial_km:.2f} km` directed arterial graph edges.",
            f"- **Nearby unmonitored arterial/tertiary segments inside `{effective_radius:.0f} m` radius:** `{len(unmon_refs):,}` road segments (`{inferred_edge_km:.2f} km` centerline).",
        ]
    )
    (out_dir / "SPATIAL_INFERENCE_SUMMARY.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument("--data-dir", type=Path)
    src.add_argument("--git-ref")
    parser.add_argument("--config", type=Path, default=DEFAULT_CORRIDORS_CONFIG)
    parser.add_argument("--graph", type=Path, default=DEFAULT_GRAPH)
    parser.add_argument("--route-audit", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--folds", type=int, default=5)
    args = parser.parse_args()

    res = run_spatial_inference(
        config_path=args.config,
        graph_path=args.graph,
        data_dir=args.data_dir,
        git_ref=args.git_ref,
        route_audit_path=args.route_audit,
        output_dir=args.output,
        n_folds=args.folds,
    )
    print(
        json.dumps(
            {
                "best_model": res["best_model"],
                "validated_radius_m": res["validated_radius_m"],
                "best_model_metrics": res["best_model_metrics"],
                "virtual_sensor": res.get("virtual_sensor"),
                "network_extension": res["network_extension"],
                "output_dir": str(Path(args.output).resolve()),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
