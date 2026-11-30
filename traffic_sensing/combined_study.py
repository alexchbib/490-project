"""Offline source-only scheduler replay with a geographically withheld inference target fleet."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from shapely.ops import unary_union

from . import corridor_study as polling
from . import spatial_inference as spatial
from .corridor_audit import _expected_leg
from .prepare_demo import DEMO_DATA_REF
from .road_graph import DEFAULT_GRAPH, load_road_graph


BUDGETS = (.20, .35, .50, .75, 1.0)
POLICIES = ("optimized_fixed", "optimized_ml")
METHODS = ("citywide_mean", "class_mean", "graph_idw", "spatial_gbdt", "midpoint_top3", "graph_neighbor_top3")


def spatial_partition(config, network, withheld):
    """Partition complete callable corridors using only static geometry."""
    targets = [leg for c in config["corridors"] if c["spine_id"] in withheld for leg in c["legs"]]
    target_edges = {eid for leg in targets for eid in leg["edge_ids"]}
    def node_pair(eid):
        return frozenset(network.edge_index[eid][:2])
    physical = {node_pair(eid) for eid in target_edges}
    near = unary_union([_expected_leg(network, leg).buffer(25) for leg in targets])
    sources, exclusions = [], {}
    for c in config["corridors"]:
        edges = {eid for leg in c["legs"] for eid in leg["edge_ids"]}
        if c["spine_id"] in withheld:
            reason = "target_spine"
        elif edges & target_edges:
            reason = "shared_directed_edge"
        elif any(node_pair(e) in physical for e in edges):
            reason = "shared_undirected_node_pair"
        elif any(_expected_leg(network, leg).intersection(near).length >= 50 for leg in c["legs"]):
            reason = "at_least_50m_inside_25m_buffer"
        else:
            sources.append(c)
            continue
        exclusions[c["corridor_id"]] = reason
    return {**config, "corridors": sources}, targets, exclusions


def geometry_inputs(config, source_config, targets, network):
    meta = spatial.extract_leg_metadata(config, network)
    ids = sorted(meta)
    index = {lid: i for i, lid in enumerate(ids)}
    dist = spatial.compute_leg_graph_distances(spatial.build_undirected_distance_graph(network), meta, 3500.)
    pairwise = spatial.compute_pairwise_leg_spatial(meta, dist)
    directed = spatial.compute_directed_leg_distances(spatial.build_directed_distance_graph(network), meta)
    matrices = spatial._precompute_spatial_matrices(ids, meta, pairwise, *directed)
    static = {key: np.array([meta[lid][key] for lid in ids]) for key in (
        "highway_rank", "dist_to_cbd_km", "inbound_to_cbd_align", "expected_free_flow_kph",
        "junction_density_per_km", "leg_length_km")}
    catalog = spatial.midpoint_catalog(config)
    sources = spatial.midpoint_catalog(source_config)
    map_ids, refs = spatial.build_unmonitored_edge_inference_refs(network, source_config)
    midpoint, graph_refs = {}, {}
    for leg in targets:
        lid = leg["leg_id"]
        point = catalog[lid]
        if point["highway"] not in spatial.ARTERIAL_HIGHWAYS:
            continue
        midpoint[lid] = spatial.rank_midpoint_probes(point["point"], point["highway"], point["bearing"], sources)
        # The map predicts individual edges. The only reference label is a leg
        # aggregate, so sample the middle configured edge as an explicit proxy.
        u, v, key = network.edge_index[leg["edge_ids"][len(leg["edge_ids"]) // 2]]
        hw = spatial.norm_highway(network.graph.edges[u, v, key]["highway"])
        ref = refs.get((min(u, v), max(u, v), hw), {})
        graph_refs[lid] = [(map_ids[i], w) for i, w in ref.get("refs", [])]
    return meta, index, matrices, static, sources, midpoint, graph_refs


def context(ratios, targets, index, matrices, static, when):
    values = np.full(len(index), np.nan)
    for lid, ratio in ratios.items():
        values[index[lid]] = ratio
    known = np.isfinite(values)
    local = when.tz_convert(polling.LOCAL_TZ)
    angle = 2 * np.pi * (local.hour + local.minute / 60) / 24
    return spatial._compute_snapshot_features_for_rows(
        values, known, matrices, static, known, np.array([index[lid] for lid in targets]), True,
        np.sin(angle), np.cos(angle), float(local.weekday() >= 5))


def summarize(frame):
    answered = frame.dropna(subset=["prediction"])
    severe = frame.truth >= 2.1
    out = {"eligible": len(frame), "answered": len(answered), "unknown_rate": 1 - len(answered) / len(frame),
           "severe_cases": int(severe.sum()), "severe_detected": int((severe & (frame.prediction >= 2.1)).sum())}
    if len(answered):
        out.update(spatial._evaluate_predictions(*(answered[c].to_numpy() for c in
                                                   ("truth", "speed", "base_speed", "prediction"))))
        out["mean_neighbor_age_min"] = answered.age.mean()
        out["p90_neighbor_age_min"] = answered.age.quantile(.9)
        hard = answered[answered.truth >= 2.1]
        out["severe_ratio_mae"] = (hard.prediction - hard.truth).abs().mean()
    return out


def table(frame, groups):
    return pd.DataFrame([dict(zip(groups, key), **summarize(group))
                         for key, group in frame.groupby(groups)])


def run_holdout(config, obs, weather, net, withheld):
    fleet, targets, exclusions = spatial_partition(config, net, withheld)
    meta, index, matrices, static, sources, midpoint, graph_refs = geometry_inputs(config, fleet, targets, net)
    available = obs[obs.leg_id.isin(sources)].copy()
    train_end, test_start, split = polling.resolve_chronological_splits(available[~available.detour_flag], None, None)
    scheduler_data, _ = polling.apply_training_free_flow_baseline(available, train_end)
    wx = polling.build_weather_lookup(weather)
    examples, _ = polling.build_supervised_examples(scheduler_data, wx)
    selected, _, training = polling.train_and_select_models(examples, train_end, test_start)
    del examples
    print(f"{len(fleet['corridors'])} source corridors, {len(midpoint)} target legs, {selected['candidate_id']}", flush=True)

    spatial_rows = spatial.prepare_spatial_observations(config, obs, meta)
    fit_rows = spatial_rows[spatial_rows.leg_id.isin(sources) & (spatial_rows.avail_ts < train_end)]
    xs, ys = [], []
    for _, group in fit_rows.groupby("snapshot_id"):
        ratios = dict(zip(group.leg_id, group.delay_ratio))
        features = context(ratios, group.leg_id, index, matrices, static, group.req_ts.min())
        xs.append(features["features"])
        ys.append(group.delay_ratio.to_numpy())
    regressor = spatial._fit_residual_gbdt(np.vstack(xs), np.concatenate(ys))
    test = spatial_rows[spatial_rows.leg_id.isin(midpoint) & (spatial_rows.req_ts >= test_start)]
    labels = {sid: g for sid, g in test.groupby("snapshot_id")}
    predictions = []

    def observe(policy, budget, sid, at, cache):
        if sid not in labels:
            return
        group = labels[sid].loc[labels[sid].avail_ts <= at]
        if group.empty:
            return
        ages = {lid: (at - row["req_ts"]).total_seconds() / 60 for lid, row in cache.items()}
        ratios = {lid: np.clip(row["duration_sec"] / sources[lid]["expected_free_flow_sec"], .5, 6.)
                  for lid, row in cache.items()}
        fresh = {lid: val for lid, val in ratios.items() if ages[lid] <= 60}
        full_comparison = budget == 1 and policy == "optimized_fixed"
        alternatives = {}
        if full_comparison and fresh:
            ctx = context(fresh, group.leg_id, index, matrices, static, at)
            alternatives = {name: ctx[name] for name in METHODS[:3]}
            alternatives["spatial_gbdt"] = np.clip(ctx["graph_idw"] + regressor.predict(ctx["features"]), .5, 6.)
        for pos, row in enumerate(group.itertuples()):
            lid = row.leg_id
            record = dict(policy=policy, budget=budget, sid=sid, day=row.local_date_str, leg=lid,
                          spine=row.spine_id, sector=meta[lid]["sector"], truth=row.delay_ratio,
                          speed=row.obs_speed_kph, base_speed=row.baseline_speed_kph)
            for cap, values in [(60, fresh), (None, ratios)]:
                prediction, probes = spatial.estimate_midpoint_delay(midpoint[lid], values)
                age = np.average([ages[p[2]] for p in probes], weights=[p[0] for p in probes]) if probes else np.nan
                predictions.append(dict(record, method="midpoint_top3", cap=cap, prediction=prediction, age=age))
            if full_comparison:
                for name in METHODS[:4]:
                    value = alternatives[name][pos] if alternatives else np.nan
                    predictions.append(dict(record, method=name, cap=60, prediction=value, age=np.nan))
                refs = [(w, fresh[l]) for l, w in graph_refs[lid] if l in fresh and w > 0]
                # Mirror Math.round(x * 100) / 100 in the map renderer.
                ratio = np.average([v for _, v in refs], weights=[w for w, _ in refs]) if refs else np.nan
                predictions.append(dict(record, method="graph_neighbor_top3", cap=60,
                                        prediction=np.floor(ratio * 100 + .5) / 100, age=np.nan))

    replay, replay_meta = polling.replay_corridor_policies(fleet, scheduler_data, wx, selected, test_start,
        budget_fractions=BUDGETS, policies=POLICIES, cache_observer=observe)
    design = dict(held_spines=withheld, source_corridors=[c["corridor_id"] for c in fleet["corridors"]],
                  excluded_corridors=exclusions, model=selected["candidate_id"], selection=training["selection_rule"],
                  source_legs=len(sources), split=split, test_sweeps=replay_meta["test_snapshots"],
                  full_calls=replay_meta["daily_full_poll_calls"])
    return pd.DataFrame(predictions), pd.DataFrame(replay), design


def run(args):
    config, obs, weather = polling.load_corridor_dataset(data_dir=args.data_dir,
        git_ref=None if args.data_dir else DEMO_DATA_REF, route_audit=args.route_audit)
    net = load_road_graph(DEFAULT_GRAPH, expected_version=config["graph_version"])
    held = sorted({c["spine_id"] for c in config["corridors"]})[::8]
    groups = [held] if args.joint else [held[i:i+2] for i in range(0, len(held), 2)]
    frames, spends, designs = [], [], []
    for group in groups:
        frame, spend, design = run_holdout(config, obs, weather, net, group)
        frames.append(frame)
        spends.append(spend)
        designs.append(design)
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    data = pd.concat(frames, ignore_index=True)
    combined = data[(data.method == "midpoint_top3") & (data.cap == 60)].copy()
    keys = ["sid", "leg"]
    calls = (pd.concat(spends).rename(columns={"budget_fraction": "budget"})
             .groupby(["policy", "budget"], as_index=False).actual_api_calls.sum())
    budget_table = table(combined, ["policy", "budget"]).merge(calls, validate="one_to_one")
    budget_table.to_csv(out / "budget.csv", index=False)
    # At each allowance intersect the answered cases of both policies with full
    # polling. Each row carries the full-poll score on that same intersection.
    full = combined[(combined.policy == "optimized_fixed") & (combined.budget == 1)].dropna(subset=["prediction"])
    paired = []
    for budget, rows in combined.groupby("budget"):
        shared = rows.groupby(keys).prediction.transform("count") == len(POLICIES)
        matched_rows = rows[shared].merge(full[keys + ["prediction"]], on=keys, suffixes=("", "_full"),
                                          validate="many_to_one")
        for policy in POLICIES:
            subset = matched_rows[matched_rows.policy == policy]
            record = dict(policy=policy, budget=budget, answered=len(subset))
            if len(subset):
                record.update(summarize(subset))
                baseline = summarize(subset.assign(prediction=subset.prediction_full))
                record.update(full_speed_mae_kph=baseline["speed_mae_kph"], full_ratio_mae=baseline["delay_ratio_mae"])
            paired.append(record)
    paired = pd.DataFrame(paired)
    paired.to_csv(out / "matched_budget.csv", index=False)
    table(combined, ["policy", "budget", "day"]).to_csv(out / "days.csv", index=False)
    table(combined[combined.budget == .35], ["policy", "sector", "spine"]).to_csv(out / "spines_35.csv", index=False)
    table(data[data.cap.isna()], ["policy", "budget"]).to_csv(out / "unlimited_age.csv", index=False)
    race = data[(data.policy == "optimized_fixed") & (data.budget == 1) & (data.cap == 60)]
    matched = race.groupby(keys).prediction.transform("count") == len(METHODS)
    pd.concat([table(race, ["method"]).assign(subset="own"),
               table(race[matched], ["method"]).assign(subset="common")]).to_csv(out / "estimators.csv", index=False)
    quality = obs.groupby("sector").agg(readings=("leg_id", "size"), rejected=("detour_flag", "sum"))
    quality.to_csv(out / "sector_quality.csv")
    (out / "design.json").write_text(json.dumps(dict(
        input_revision=DEMO_DATA_REF if not args.data_dir else None, graph_version=config["graph_version"],
        corridors_version=config["corridors_version"], holdouts=designs,
        query_delay_minutes=1, maximum_observation_age_minutes=60), indent=2), encoding="utf-8")
    fig, axes = polling.plt.subplots(1, 2, figsize=(9, 3.8), constrained_layout=True)
    for name in POLICIES:
        rows = budget_table[budget_table.policy == name]
        axes[0].plot(100 * rows.budget, 100 * (1 - rows.unknown_rate), "o-", label=name)
        rows = paired[paired.policy == name]
        axes[1].plot(100 * rows.budget, rows.speed_mae_kph, "o-", label=name)
    for ax, ylabel in zip(axes, ["Eligible targets answered (%)", "Budget-matched speed MAE (km/h)"]):
        ax.set(xlabel="Source fleet call budget (%)", ylabel=ylabel)
        ax.grid(alpha=.25)
    axes[0].legend()
    fig.savefig(out / "cache_tradeoff.png", dpi=160)
    polling.plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, help="Authorized local copy; default reads the pinned Git revision")
    parser.add_argument("--route-audit", type=Path, default=Path("outputs/demo_audit/routes.csv"))
    parser.add_argument("--output", type=Path, default=Path("outputs/combined"))
    parser.add_argument("--joint", action="store_true", help="Withhold all six spines simultaneously (sparse fleet stress test)")
    run(parser.parse_args())
