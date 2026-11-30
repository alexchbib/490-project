import json
from pathlib import Path
import sys
import tempfile
import unittest

import networkx as nx
import pandas as pd
from sklearn.model_selection import GroupKFold

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from traffic_sensing.corridor_collector import OBS_CSV_FIELDS
from traffic_sensing.corridor_map_export import export_corridor_map
from traffic_sensing.corridor_study import load_corridor_dataset
from traffic_sensing.road_graph import load_road_graph
from traffic_sensing.spatial_inference import (
    estimate_midpoint_delay, extract_leg_metadata, fit_calibration_free_flow, midpoint_catalog,
    prepare_spatial_observations, rank_midpoint_probes, run_spatial_inference, without_held_edges,
)


def _synthetic_city_fixture(root: Path) -> tuple[Path, Path, Path]:
    """Create a 6-spine synthetic city grid (2 directions/spine) + nearby & distant unmonitored roads."""
    graph = nx.MultiDiGraph(crs="EPSG:4326")
    # Build 6 horizontal corridors at different latitudes (y_idx=0..5), each with 2 spines (fwd/rev)
    # Plus an unmonitored parallel arterial (node 900->901) near y_idx=0, and a far residential road (950->951)
    edge_id = 0
    nodes: dict[int, tuple[float, float]] = {}
    for row in range(6):
        lat = 33.85 + row * 0.005  # ~555 m spacing between corridors
        for col in range(4):
            nid = row * 10 + col
            lon = 35.48 + col * 0.004  # ~370 m per hop
            nodes[nid] = (lon, lat)
            graph.add_node(nid, x=str(lon), y=str(lat))

    # Connect horizontal spines + vertical cross-connectors for graph routing
    corridors = []
    for row in range(6):
        for col in range(3):
            u, v = row * 10 + col, row * 10 + col + 1
            for a, b in ((u, v), (v, u)):
                p1, p2 = nodes[a], nodes[b]
                geom = f"LINESTRING ({p1[0]} {p1[1]}, {p2[0]} {p2[1]})"
                graph.add_edge(
                    a,
                    b,
                    key=0,
                    edge_id=str(edge_id),
                    u=str(a),
                    v=str(b),
                    length_m="370.0",
                    free_flow_speed_kph="50.0",
                    free_flow_time_sec="26.64",
                    geometry=geom,
                    highway="primary",
                    is_bridge="False",
                    is_tunnel="False",
                )
                edge_id += 1
        if row < 5:
            for col in range(4):
                u, v = row * 10 + col, (row + 1) * 10 + col
                for a, b in ((u, v), (v, u)):
                    p1, p2 = nodes[a], nodes[b]
                    geom = f"LINESTRING ({p1[0]} {p1[1]}, {p2[0]} {p2[1]})"
                    graph.add_edge(
                        a,
                        b,
                        key=0,
                        edge_id=str(edge_id),
                        u=str(a),
                        v=str(b),
                        length_m="555.0",
                        free_flow_speed_kph="40.0",
                        free_flow_time_sec="49.95",
                        geometry=geom,
                        highway="secondary",
                        is_bridge="False",
                        is_tunnel="False",
                    )
                    edge_id += 1

    # Nearby unmonitored secondary parallel road attached at node 0..1 (~100m away)
    graph.add_node(900, x="35.480", y="33.851")
    graph.add_node(901, x="35.484", y="33.851")
    for a, b, hw, dist in (
        (0, 900, "secondary", "110.0"),
        (900, 901, "secondary", "370.0"),
        (901, 1, "secondary", "110.0"),
    ):
        lon1 = float(graph.nodes[a]["x"])
        lat1 = float(graph.nodes[a]["y"])
        lon2 = float(graph.nodes[b]["x"])
        lat2 = float(graph.nodes[b]["y"])
        graph.add_edge(
            a,
            b,
            key=0,
            edge_id=str(edge_id),
            u=str(a),
            v=str(b),
            length_m=dist,
            free_flow_speed_kph="40.0",
            free_flow_time_sec="20.0",
            geometry=f"LINESTRING ({lon1} {lat1}, {lon2} {lat2})",
            highway=hw,
            is_bridge="False",
            is_tunnel="False",
        )
        edge_id += 1

    # Nearby residential road (should NOT receive infer_refs) + far detached arterial (>2km away)
    graph.add_node(920, x="35.481", y="33.8505")
    graph.add_edge(
        0,
        920,
        key=0,
        edge_id=str(edge_id),
        u="0",
        v="920",
        length_m="90.0",
        free_flow_speed_kph="25.0",
        free_flow_time_sec="12.96",
        geometry="LINESTRING (35.48 33.85, 35.481 33.8505)",
        highway="residential",
        is_bridge="False",
        is_tunnel="False",
    )
    edge_id += 1

    graph.add_node(950, x="35.560", y="33.920")
    graph.add_node(951, x="35.564", y="33.920")
    graph.add_edge(
        950,
        951,
        key=0,
        edge_id=str(edge_id),
        u="950",
        v="951",
        length_m="370.0",
        free_flow_speed_kph="45.0",
        free_flow_time_sec="29.6",
        geometry="LINESTRING (35.560 33.920, 35.564 33.920)",
        highway="secondary",
        is_bridge="False",
        is_tunnel="False",
    )

    graph_path = root / "synthetic.graphml"
    nx.write_graphml(graph, graph_path)

    # Map edges back for corridor config
    edge_lookup = {(u, v): int(data["edge_id"]) for u, v, _k, data in graph.edges(keys=True, data=True)}
    for row in range(6):
        lat = 33.85 + row * 0.005
        spine_id = f"spine_{row}"
        for direction, col_seq, bearing in (
            ("eastbound", [0, 1, 2, 3], 90),
            ("westbound", [3, 2, 1, 0], 270),
        ):
            cid = f"{spine_id}_{direction}"
            legs = []
            for li in range(3):
                u = row * 10 + col_seq[li]
                v = row * 10 + col_seq[li + 1]
                eid = edge_lookup[(u, v)]
                lon_u, lat_u = nodes[u]
                lon_v, lat_v = nodes[v]
                legs.append(
                    {
                        "leg_index": li,
                        "start_checkpoint": li,
                        "end_checkpoint": li + 1,
                        "start_lat": lat_u,
                        "start_lon": lon_u,
                        "start_bearing": bearing,
                        "end_lat": lat_v,
                        "end_lon": lon_v,
                        "end_bearing": bearing,
                        "expected_distance_m": 370.0,
                        "expected_free_flow_sec": 26.64,
                        "dominant_highway": "primary",
                        "road_class": "arterial",
                        "edge_ids": [eid],
                        "leg_id": f"{cid}__L{li:02d}",
                        "corridor_id": cid,
                        "sector": f"sec_{row // 2}",
                        "stratum": "backbone_v1",
                    }
                )
            corridors.append(
                {
                    "corridor_id": cid,
                    "spine_id": spine_id,
                    "name": cid,
                    "direction": direction,
                    "sector": f"sec_{row // 2}",
                    "stratum": "backbone_v1",
                    "checkpoint_count": 4,
                    "leg_count": 3,
                    "expected_distance_m": 1110.0,
                    "expected_free_flow_sec": 79.92,
                    "checkpoints": [],
                    "legs": legs,
                }
            )

    from traffic_sensing.road_graph import load_road_graph

    net = load_road_graph(graph_path)
    config = {
        "schema_version": 1,
        "graph_version": net.graph_version,
        "corridors_version": "synthetic-v1",
        "corridor_count": len(corridors),
        "total_legs": len(corridors) * 3,
        "corridors": corridors,
    }
    config_path = root / "corridors.json"
    config_path.write_text(json.dumps(config, indent=2), encoding="utf-8")

    # Create observations with strong North-South spatial gradient:
    # row 0..5 delay factor increases linearly from 1.05x (south free flow) to 2.80x (north jam)
    data_dir = root / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    obs_rows = [",".join(OBS_CSV_FIELDS)]
    timestamps = [
        ("20261124T010700Z", "2026-11-24T01:07:00+00:00", True),   # 03:07 Beirut overnight baseline
        ("20261124T063000Z", "2026-11-24T06:30:00+00:00", False),  # 08:30 Beirut peak
        ("20261124T113000Z", "2026-11-24T11:30:00+00:00", False),
        ("20261124T153000Z", "2026-11-24T15:30:00+00:00", False),
        ("20261125T063000Z", "2026-11-25T06:30:00+00:00", False),
        ("20261125T153000Z", "2026-11-25T15:30:00+00:00", False),
    ]
    for snap_idx, (sid, ts_iso, is_night) in enumerate(timestamps):
        for c in corridors:
            row_idx = int(c["spine_id"].split("_")[1])
            for leg in c["legs"]:
                # Smooth spatial gradient in daytime, ~1.0 at 03:07 Beirut
                ratio = 1.0 if is_night else (1.05 + 0.35 * row_idx + 0.04 * (snap_idx % 2))
                dur = 26.64 * ratio
                spd = 370.0 / dur * 3.6
                vals = {
                    "snapshot_id": sid,
                    "provider": "mapbox",
                    "corridors_version": "synthetic-v1",
                    "corridor_id": c["corridor_id"],
                    "leg_id": leg["leg_id"],
                    "leg_index": str(leg["leg_index"]),
                    "sector": c["sector"],
                    "direction": c["direction"],
                    "dominant_highway": "primary",
                    "request_started_at": ts_iso,
                    "available_at": ts_iso,
                    "duration_sec": f"{dur:.2f}",
                    "typical_duration_sec": "26.64",
                    "expected_free_flow_sec": "26.64",
                    "distance_m": "370.0",
                    "expected_distance_m": "370.0",
                    "detour_pct": "0.0",
                    "detour_flag": "False",
                    "live_speed_kph": f"{spd:.2f}",
                    "live_probe_pct": "0.60",
                    "cong_low": "0.5",
                    "cong_moderate": "0.5",
                    "cong_heavy": "0.0",
                    "cong_severe": "0.0",
                    "cong_unknown": "0.0",
                    "mean_congestion_numeric": "25.0",
                    "bearing_fallback": "False",
                    "cost_units": "1",
                    "status": "SUCCEEDED",
                }
                obs_rows.append(",".join(vals[f] for f in OBS_CSV_FIELDS))
    (data_dir / "observations.csv").write_text("\n".join(obs_rows) + "\n", encoding="utf-8")
    (data_dir / "weather.csv").write_text("snapshot_id,captured_at,temperature_c,rain_condition,weather_missing\n", encoding="utf-8")
    return config_path, graph_path, data_dir


class SpatialInferenceTests(unittest.TestCase):
    def test_holdout_removes_other_spines_on_the_same_directed_edge(self):
        edges = [{2, 3}, {4}, {1, 2}, {5}]
        self.assertEqual(without_held_edges([0, 1, 3], [2], edges).tolist(), [1, 3])

    def test_future_and_withheld_outcomes_do_not_fit_preprocessing(self):
        with tempfile.TemporaryDirectory() as td:
            config_path, graph_path, data_dir = _synthetic_city_fixture(Path(td))
            config, observations, _ = load_corridor_dataset(config_path=config_path, data_dir=data_dir)
            metadata = extract_leg_metadata(config, load_road_graph(graph_path))
            cutoff = pd.Timestamp("2026-11-24T22:00:00Z")
            before = prepare_spatial_observations(config, observations, metadata)
            changed = observations.copy()
            changed.loc[changed["req_ts"] >= cutoff, "duration_sec"] *= 3
            after = prepare_spatial_observations(config, changed, metadata)
            pd.testing.assert_series_equal(before["baseline_ff_sec"], after["baseline_ff_sec"])
            fitted = fit_calibration_free_flow(before, cutoff)
            self.assertEqual(fitted, fit_calibration_free_flow(after, cutoff))
            available_late = before.copy()
            available_late.loc[available_late["beirut_dt"].dt.hour < 5, "avail_ts"] = cutoff
            self.assertEqual(fit_calibration_free_flow(available_late, cutoff), {})

            catalog = midpoint_catalog(config)
            target_id, target = next(iter(catalog.items()))
            probes = {lid: row for lid, row in catalog.items()
                      if metadata[lid]["spine_id"] != metadata[target_id]["spine_id"]}
            ranked = rank_midpoint_probes(target["point"], target["highway"], target["bearing"], probes)
            snapshot = dict.fromkeys(catalog, 1.5)
            prediction, _ = estimate_midpoint_delay(ranked, snapshot)
            self.assertIsNotNone(prediction)
            snapshot[target_id] = 5.0
            self.assertEqual(prediction, estimate_midpoint_delay(ranked, snapshot)[0])

    def test_spatial_inference_recovers_gradient_and_exports_map(self):
        with tempfile.TemporaryDirectory() as td:
            tmp_path = Path(td)
            config_path, graph_path, data_dir = _synthetic_city_fixture(tmp_path)
            out_dir = tmp_path / "spatial_out"
            report = run_spatial_inference(
                config_path=config_path,
                graph_path=graph_path,
                data_dir=data_dir,
                output_dir=out_dir,
                n_folds=3,
            )

            self.assertTrue((out_dir / "model_comparison.csv").exists())
            self.assertTrue((out_dir / "distance_decay.csv").exists())
            self.assertTrue((out_dir / "density_ablation.csv").exists())
            self.assertTrue((out_dir / "virtual_sensor_comparison.csv").exists())
            self.assertTrue((out_dir / "SPATIAL_INFERENCE_SUMMARY.md").exists())
            self.assertTrue((out_dir / "spatial_inference_comparison.png").exists())

            by_model = {r["model"]: r for r in report["models"]}
            # On a strong North-South spatial gradient, local graph interpolation beats citywide mean cleanly
            self.assertLess(by_model["graph_idw"]["delay_ratio_mae"], by_model["citywide_mean"]["delay_ratio_mae"])
            self.assertGreater(report["validated_radius_m"], 0)
            self.assertEqual(report["zero_shot_baseline"], "static_graph_free_flow")
            self.assertEqual(report["api_midpoint_estimator"]["estimator"], "midpoint_top3")
            vs = report.get("virtual_sensor")
            self.assertIsNotNone(vs)
            vs_by_model = {r["model"]: r for r in vs["models"]}
            self.assertIn("calibrated_time_only", vs_by_model)
            self.assertIn("calibrated_sensors_only_ridge", vs_by_model)
            self.assertIn("calibrated_virtual_sensor_ridge", vs_by_model)
            self.assertLess(
                vs_by_model["calibrated_virtual_sensor_ridge"]["delay_ratio_mae"],
                vs_by_model["zero_shot_citywide"]["delay_ratio_mae"],
            )

            # Check map export attaches infer_refs ONLY to nearby unmonitored arterials, not residential or far edges
            map_dir = tmp_path / "map_out"
            map_summary = export_corridor_map(
                config_path=config_path,
                graph_path=graph_path,
                data_dir=data_dir,
                output_dir=map_dir,
                spatial_report=out_dir / "report.json",
            )
            self.assertGreater(map_summary["inferred_features"], 0)
            snapshots = json.loads((map_dir / "snapshots.json").read_text())
            self.assertEqual(snapshots["spatial_inference"]["estimator"], "graph_neighbor_top3")
            self.assertNotIn("delay_ratio_mae", snapshots["spatial_inference"])
            unmon = json.loads((map_dir / "unmonitored_roads.geojson").read_text(encoding="utf-8"))
            self.assertIn("infer_leg_ids", unmon)
            near_sec = [f for f in unmon["features"] if f["properties"].get("highway") == "secondary" and "infer_refs" in f["properties"]]
            res_with_refs = [f for f in unmon["features"] if f["properties"].get("highway") == "residential" and "infer_refs" in f["properties"]]
            far_sec_with_refs = [
                f for f in unmon["features"]
                if f["properties"].get("highway") == "secondary"
                and f["geometry"]["coordinates"][0][0] >= 35.55
                and "infer_refs" in f["properties"]
            ]
            self.assertGreaterEqual(len(near_sec), 2)
            self.assertEqual(len(res_with_refs), 0)
            self.assertEqual(len(far_sec_with_refs), 0)

    def test_leave_spines_out_zero_bidirectional_leakage(self):
        with tempfile.TemporaryDirectory() as td:
            tmp_path = Path(td)
            config_path, graph_path, data_dir = _synthetic_city_fixture(tmp_path)
            config, _, _ = load_corridor_dataset(config_path=config_path, data_dir=data_dir)
            network = load_road_graph(graph_path)
            leg_meta = extract_leg_metadata(config, network)
            leg_ids = sorted(leg_meta.keys())
            spines = [leg_meta[lid]["spine_id"] for lid in leg_ids]

            gkf = GroupKFold(n_splits=3)
            for train_idx, test_idx in gkf.split(leg_ids, groups=spines):
                train_spines = {spines[i] for i in train_idx}
                test_spines = {spines[i] for i in test_idx}
                # Opposing eastbound/westbound corridors share a spine_id and must never cross folds
                self.assertTrue(train_spines.isdisjoint(test_spines))


if __name__ == "__main__":
    unittest.main()
